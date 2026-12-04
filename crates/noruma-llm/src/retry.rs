//! Request establishment with transient retries, credential refresh/rotation, and Claude Code
//! version adoption.

use std::collections::HashSet;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use chrono::DateTime;
use http::HeaderMap;

use super::anthropic::adopt_required_claude_code_version;
use super::context::{Ctx, Error, HttpStatusError, Request, Response, errorf, sleep};
use super::credentials::{KeyAttempt, ResolvedKey, is_anthropic_oauth_token};
use super::provider::Core;

const MAX_CREDENTIAL_ATTEMPTS: usize = 8;

/// Built HTTP request material produced per attempt (URL, headers, body, and optional CC version sent).
pub(crate) struct BuiltRequest {
    pub url: String,
    pub headers: HeaderMap,
    pub body: Bytes,
    pub sent_cc_version: Option<String>,
}

/// Executes a POST request until a 2xx response arrives, handling:
/// - Credential resolution, refresh (`last_chance = false`), and rotation (`last_chance = true`)
///   on HTTP 401/403/429 or 400 containing `usage_limit` / `rate_limit` (never reusing a tried
///   token; up to 8 attempts total).
/// - Claude Code version adoption (`claude_code_version_too_old`) once per version.
/// - Transient retries on transport errors and 408/429/500/502/503/504 when not rotating keys.
/// - `observe_headers` callback on every 2xx response.
pub(crate) async fn do_stream<F>(
    ctx: &Ctx,
    core: &Core,
    provider_name: &str,
    session_id: &str,
    build_req: F,
    err_prefix: &str,
) -> Result<(Response, ResolvedKey), Error>
where
    F: Fn(&ResolvedKey) -> Result<BuiltRequest, Error> + Send + Sync,
{
    let (cfg, client) = (&core.cfg, &core.client);
    if let Some(l) = &core.limiter {
        l.wait(ctx).await?;
    }

    let creds = cfg.credentials.as_ref();
    let mut key = match creds {
        Some(resolver) => resolver
            .resolve(
                ctx,
                provider_name,
                &cfg.model,
                session_id,
                KeyAttempt::Initial,
            )
            .await?
            .ok_or_else(|| errorf(format!("{err_prefix}: no credentials available")))?,
        None => ResolvedKey {
            token: cfg.api_key.clone(),
            credential_id: None,
            account_id: None,
            oauth: is_anthropic_oauth_token(&cfg.api_key),
        },
    };

    let mut tried_tokens: HashSet<String> = HashSet::new();
    let mut refreshed_creds: HashSet<String> = HashSet::new();
    let mut adopted_version_retried = false;
    let mut cred_attempts: usize = 1;
    let mut transient_attempt: i64 = 0;
    let max_retries = cfg.retries();

    loop {
        let built = build_req(&key)?;
        let mut req = Request::new("POST", &built.url, built.body)?;
        req.header = built.headers;

        let res = client.do_request(ctx, req).await;
        match res {
            Ok(resp) if (200..300).contains(&resp.status) => {
                if let Some(resolver) = creds {
                    resolver.observe_headers(provider_name, key.credential_id, &resp.header);
                }
                return Ok((resp, key));
            }
            Ok(mut resp) => {
                let status = resp.status;
                let headers = resp.header.clone();
                let (data, _) = resp.read_all().await;
                let body_text = String::from_utf8_lossy(&data).trim().to_owned();

                // Claude Code version adoption: retry once when server names a newer required version.
                if !adopted_version_retried
                    && let Some(sent_ver) = &built.sent_cc_version
                    && adopt_required_claude_code_version(&body_text, sent_ver)
                {
                    adopted_version_retried = true;
                    continue;
                }

                let err: Error = Box::new(HttpStatusError {
                    status,
                    body: body_text.clone(),
                    headers: headers.clone(),
                    message: format!("{err_prefix}: status {status}: {body_text}"),
                });

                if let Some(resolver) = creds
                    && is_credential_failure(status, &body_text)
                {
                    tried_tokens.insert(key.token.clone());
                    if cred_attempts >= MAX_CREDENTIAL_ATTEMPTS {
                        return Err(err);
                    }

                    // Step 1: try in-place refresh at most once per credential, and only for auth
                    // rejections (401 or revoked/expired bearer 403), never on 429/usage limits.
                    let cred_key = key
                        .credential_id
                        .map_or_else(|| key.token.clone(), |id| format!("id:{id}"));
                    if !refreshed_creds.contains(&cred_key)
                        && should_try_refresh(status, &body_text)
                    {
                        refreshed_creds.insert(cred_key);
                        let refreshed = resolver
                            .resolve(
                                ctx,
                                provider_name,
                                &cfg.model,
                                session_id,
                                KeyAttempt::AfterFailure {
                                    error: &err,
                                    status: Some(status),
                                    headers: &headers,
                                    failed_token: &key.token,
                                    credential_id: key.credential_id,
                                    last_chance: false,
                                },
                            )
                            .await;
                        if ctx.err().is_some() {
                            return Err(ctx.err_boxed());
                        }
                        if let Ok(Some(next)) = refreshed
                            && !tried_tokens.contains(&next.token)
                        {
                            key = next;
                            cred_attempts += 1;
                            continue;
                        }
                    }

                    // Step 2: rotate to another account until None or attempt cap.
                    let rotated = resolver
                        .resolve(
                            ctx,
                            provider_name,
                            &cfg.model,
                            session_id,
                            KeyAttempt::AfterFailure {
                                error: &err,
                                status: Some(status),
                                headers: &headers,
                                failed_token: &key.token,
                                credential_id: key.credential_id,
                                last_chance: true,
                            },
                        )
                        .await;
                    if ctx.err().is_some() {
                        return Err(ctx.err_boxed());
                    }
                    if let Ok(Some(next)) = rotated
                        && !tried_tokens.contains(&next.token)
                    {
                        key = next;
                        cred_attempts += 1;
                        continue;
                    }

                    // Pool exhausted or single-account 429: fall through to transient backoff
                    // retry (honoring Retry-After / x-should-retry) instead of failing immediately.
                    if status == 429
                        && should_retry_header(&headers)
                        && transient_attempt < max_retries
                    {
                        let delay = retry_delay_with_headers(cfg, &headers, transient_attempt);
                        if !backoff_sleep(ctx, delay).await {
                            return Err(ctx.err_boxed());
                        }
                        transient_attempt += 1;
                        cred_attempts += 1;
                        continue;
                    }

                    return Err(err);
                }

                if transient_attempt < max_retries
                    && is_retryable_status(status)
                    && should_retry_header(&headers)
                {
                    let delay = retry_delay_with_headers(cfg, &headers, transient_attempt);
                    if !backoff_sleep(ctx, delay).await {
                        return Err(ctx.err_boxed());
                    }
                    transient_attempt += 1;
                    continue;
                }

                return Err(err);
            }
            Err(e) => {
                if transient_attempt < max_retries && ctx.err().is_none() {
                    if !backoff_sleep(ctx, cfg.retry_delay(transient_attempt)).await {
                        return Err(ctx.err_boxed());
                    }
                    transient_attempt += 1;
                    continue;
                }
                return Err(e);
            }
        }
    }
}

fn is_credential_failure(status: u16, body: &str) -> bool {
    if matches!(status, 401 | 402 | 403 | 429) {
        return true;
    }
    if status == 400 {
        let lower = body.to_lowercase();
        return lower.contains("usage_limit")
            || lower.contains("usage limit")
            || lower.contains("rate_limit")
            || lower.contains("rate limit")
            || lower.contains("quota")
            || lower.contains("limit_reached")
            || lower.contains("out of credits")
            || lower.contains("spending limit")
            || lower.contains("resource_exhausted");
    }
    false
}

fn should_try_refresh(status: u16, body: &str) -> bool {
    if status == 401 {
        return true;
    }
    if status == 403 {
        let lower = body.to_lowercase();
        return lower.contains("revoked")
            || lower.contains("token_expired")
            || lower.contains("invalid_token")
            || lower.contains("invalidated oauth token")
            || lower.contains("oauth token has been revoked");
    }
    false
}

fn is_retryable_status(code: u16) -> bool {
    matches!(code, 408 | 429 | 500 | 502 | 503 | 504 | 520..=524 | 529)
}

fn should_retry_header(headers: &HeaderMap) -> bool {
    !headers
        .get("x-should-retry")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("false"))
}

const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    if let Some(ms) = headers
        .get("retry-after-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        && ms.is_finite()
        && ms > 0.0
    {
        return Some(Duration::from_secs_f64(
            (ms / 1000.0).min(MAX_RETRY_AFTER.as_secs_f64()),
        ));
    }
    let raw = headers.get("retry-after")?.to_str().ok()?.trim();
    if let Ok(secs) = raw.parse::<f64>()
        && secs.is_finite()
        && secs > 0.0
    {
        return Some(Duration::from_secs_f64(
            secs.min(MAX_RETRY_AFTER.as_secs_f64()),
        ));
    }
    if let Ok(dt) = DateTime::parse_from_rfc2822(raw) {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let diff_ms = dt.timestamp_millis() - now_ms;
        if diff_ms > 0 {
            return Some(Duration::from_millis(diff_ms as u64).min(MAX_RETRY_AFTER));
        }
    }
    None
}

fn jitter_duration(base: Duration, attempt: i64) -> Duration {
    let base_ms = base.as_millis() as u64;
    if base_ms == 0 {
        return Duration::ZERO;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    // ±20% jitter in [0.80, 1.20].
    let spread = (base_ms / 5).max(1);
    let mix = nanos
        .wrapping_mul(6364136223846793005)
        .wrapping_add(attempt as u64);
    let offset = mix % (spread * 2 + 1);
    Duration::from_millis(base_ms.saturating_sub(spread).saturating_add(offset))
}

fn retry_delay_with_headers(
    cfg: &super::provider::Config,
    headers: &HeaderMap,
    attempt: i64,
) -> Duration {
    if let Some(d) = parse_retry_after(headers) {
        return d;
    }
    match cfg.retry_interval {
        Some(d) if !d.is_zero() => d,
        _ => jitter_duration(exp_backoff(attempt), attempt),
    }
}

/// Exponential backoff: 0.5s, 1s, 2s, … capped at 8s.
pub(crate) fn exp_backoff(attempt: i64) -> Duration {
    if attempt < 0 {
        return Duration::ZERO;
    }
    let shift = u32::try_from(attempt).unwrap_or(u32::MAX).min(10);
    let ms = 500u64.saturating_mul(1u64 << shift).min(8_000);
    Duration::from_millis(ms)
}

/// Sleeps for `d` unless `ctx` ends first; returns `false` when `ctx` is done.
pub(crate) async fn backoff_sleep(ctx: &Ctx, d: Duration) -> bool {
    if d.is_zero() {
        return ctx.err().is_none();
    }
    tokio::select! {
        () = ctx.done() => false,
        () = sleep(d) => true,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use futures::StreamExt as _;
    use futures::future::BoxFuture;

    use super::*;
    use crate::context::{HttpClient, Response, RoundTripper};
    use crate::credentials::CredentialResolver;
    use crate::provider::Config;

    #[test]
    fn backoff_ladder() {
        let ms = |a| exp_backoff(a).as_millis();
        assert_eq!(
            [ms(0), ms(1), ms(2), ms(3), ms(4), ms(5)],
            [500, 1000, 2000, 4000, 8000, 8000]
        );
        assert!(exp_backoff(40) <= Duration::from_secs(8));
        assert!(is_retryable_status(429) && !is_retryable_status(200) && !is_retryable_status(501));
    }

    #[test]
    fn credential_failure_classification() {
        for (status, body, want) in [
            (401, "", true),
            (403, "", true),
            (429, "", true),
            (400, "Usage_Limit reached", true),
            (400, "bad request", false),
            (500, "rate_limit", false),
            (200, "", false),
        ] {
            assert_eq!(
                is_credential_failure(status, body),
                want,
                "{status} {body:?}"
            );
        }
    }

    #[test]
    fn refresh_only_for_auth() {
        for (status, body, want) in [
            (401, "", true),
            (403, "OAuth token has been revoked", true),
            (403, "token_expired", true),
            (403, "forbidden", false),
            (429, "", false),
            (400, "usage_limit", false),
        ] {
            assert_eq!(should_try_refresh(status, body), want, "{status} {body:?}");
        }
    }

    #[test]
    fn retryable_set() {
        for code in [408, 429, 500, 502, 503, 504] {
            assert!(is_retryable_status(code), "{code} should be retryable");
        }
        for code in [400, 501, 505] {
            assert!(!is_retryable_status(code), "{code} should not be retryable");
        }
    }

    #[tokio::test]
    async fn backoff_edges() {
        assert_eq!(exp_backoff(-1), Duration::ZERO);
        assert!(backoff_sleep(&Ctx::background(), Duration::ZERO).await);
        let (ctx, cancel) = Ctx::background().with_cancel();
        cancel.cancel();
        assert!(!backoff_sleep(&ctx, Duration::ZERO).await);
        assert!(!backoff_sleep(&ctx, Duration::from_secs(60)).await);
    }

    struct Scripted {
        replies: Mutex<Vec<(u16, String)>>,
        calls: AtomicUsize,
        seen_tokens: Mutex<Vec<String>>,
    }

    impl RoundTripper for Scripted {
        fn round_trip<'a>(
            &'a self,
            _ctx: &'a Ctx,
            req: Request,
        ) -> BoxFuture<'a, Result<Response, Error>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let tok = req
                .header
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .to_owned();
            self.seen_tokens.lock().unwrap().push(tok);
            let (status, body) = self.replies.lock().unwrap().remove(0);
            let stream =
                futures::stream::once(async move { Ok(Bytes::from(body.into_bytes())) }).boxed();
            Box::pin(async move {
                Ok(Response {
                    status,
                    header: HeaderMap::new(),
                    body: stream,
                })
            })
        }
    }

    struct TestResolver {
        initial: ResolvedKey,
        refreshed: Mutex<Option<Result<Option<ResolvedKey>, String>>>,
        rotations: Mutex<Vec<ResolvedKey>>,
        refresh_calls: AtomicUsize,
        rotate_calls: AtomicUsize,
    }

    impl CredentialResolver for TestResolver {
        fn resolve<'a>(
            &'a self,
            _ctx: &'a Ctx,
            _provider: &'a str,
            _model: &'a str,
            _session_id: &'a str,
            attempt: KeyAttempt<'a>,
        ) -> BoxFuture<'a, Result<Option<ResolvedKey>, Error>> {
            let res = match attempt {
                KeyAttempt::Initial => Ok(Some(self.initial.clone())),
                KeyAttempt::AfterFailure {
                    last_chance: false, ..
                } => {
                    self.refresh_calls.fetch_add(1, Ordering::SeqCst);
                    match self.refreshed.lock().unwrap().take() {
                        Some(Ok(v)) => Ok(v),
                        Some(Err(e)) => Err(errorf(e)),
                        None => Ok(None),
                    }
                }
                KeyAttempt::AfterFailure {
                    last_chance: true, ..
                } => {
                    self.rotate_calls.fetch_add(1, Ordering::SeqCst);
                    let mut g = self.rotations.lock().unwrap();
                    Ok(if g.is_empty() {
                        None
                    } else {
                        Some(g.remove(0))
                    })
                }
            };
            Box::pin(async move { res })
        }

        fn observe_headers(
            &self,
            _provider: &str,
            _credential_id: Option<i64>,
            _headers: &HeaderMap,
        ) {
        }
    }

    fn key(tok: &str, id: i64) -> ResolvedKey {
        ResolvedKey {
            token: tok.to_owned(),
            credential_id: Some(id),
            account_id: None,
            oauth: true,
        }
    }

    fn build_fn(k: &ResolvedKey) -> Result<BuiltRequest, Error> {
        let mut h = HeaderMap::new();
        h.insert(
            http::header::AUTHORIZATION,
            http::HeaderValue::from_str(&format!("Bearer {}", k.token)).unwrap(),
        );
        Ok(BuiltRequest {
            url: "http://127.0.0.1/v1/messages".into(),
            headers: h,
            body: Bytes::from_static(b"{}"),
            sent_cc_version: None,
        })
    }

    #[tokio::test]
    async fn rate_limit_429_skips_refresh_and_caps_at_8_attempts() {
        let replies: Vec<(u16, String)> = (0..12).map(|_| (429, "rate_limit".into())).collect();
        let transport = Arc::new(Scripted {
            replies: Mutex::new(replies),
            calls: AtomicUsize::new(0),
            seen_tokens: Mutex::new(Vec::new()),
        });
        let resolver = Arc::new(TestResolver {
            initial: key("tok-0", 0),
            refreshed: Mutex::new(Some(Ok(Some(key("tok-refreshed", 0))))),
            rotations: Mutex::new((1..12).map(|i| key(&format!("tok-{i}"), i)).collect()),
            refresh_calls: AtomicUsize::new(0),
            rotate_calls: AtomicUsize::new(0),
        });
        let core = Core {
            cfg: Config {
                credentials: Some(resolver.clone()),
                max_retries: 3, // default retries must NOT extend past 8 credential attempts
                ..Config::default()
            },
            client: HttpClient::new(transport.clone()),
            limiter: None,
        };
        let err = do_stream(
            &Ctx::background(),
            &core,
            "anthropic",
            "s1",
            build_fn,
            "anthropic",
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("status 429"));
        assert_eq!(resolver.refresh_calls.load(Ordering::SeqCst), 0);
        assert_eq!(transport.calls.load(Ordering::SeqCst), 8);
    }

    #[tokio::test]
    async fn unauthorized_401_refreshes_once_and_falls_back_to_rotate_on_err() {
        let transport = Arc::new(Scripted {
            replies: Mutex::new(vec![
                (401, "unauthorized".into()),
                (401, "still bad".into()),
                (200, "ok".into()),
            ]),
            calls: AtomicUsize::new(0),
            seen_tokens: Mutex::new(Vec::new()),
        });
        let resolver = Arc::new(TestResolver {
            initial: key("tok-a", 1),
            refreshed: Mutex::new(Some(Err("refresh boom".into()))),
            rotations: Mutex::new(vec![key("tok-b", 2), key("tok-c", 3)]),
            refresh_calls: AtomicUsize::new(0),
            rotate_calls: AtomicUsize::new(0),
        });
        let core = Core {
            cfg: Config {
                credentials: Some(resolver.clone()),
                ..Config::default()
            },
            client: HttpClient::new(transport.clone()),
            limiter: None,
        };
        let (_resp, used) = do_stream(
            &Ctx::background(),
            &core,
            "anthropic",
            "s1",
            build_fn,
            "anthropic",
        )
        .await
        .unwrap();
        assert_eq!(used.token, "tok-c");
        // Refresh was attempted once per failing credential (tok-a and tok-b).
        assert_eq!(resolver.refresh_calls.load(Ordering::SeqCst), 2);
        assert_eq!(resolver.rotate_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn single_account_429_falls_back_to_transient_retry() {
        let transport = Arc::new(Scripted {
            replies: Mutex::new(vec![(429, "rate_limit".into()), (200, "ok".into())]),
            calls: AtomicUsize::new(0),
            seen_tokens: Mutex::new(Vec::new()),
        });
        let resolver = Arc::new(TestResolver {
            initial: key("tok-only", 1),
            refreshed: Mutex::new(None),
            rotations: Mutex::new(Vec::new()),
            refresh_calls: AtomicUsize::new(0),
            rotate_calls: AtomicUsize::new(0),
        });
        let core = Core {
            cfg: Config {
                credentials: Some(resolver.clone()),
                max_retries: 2,
                retry_interval: Some(Duration::from_millis(1)),
                ..Config::default()
            },
            client: HttpClient::new(transport.clone()),
            limiter: None,
        };
        let (_resp, used) = do_stream(
            &Ctx::background(),
            &core,
            "anthropic",
            "s1",
            build_fn,
            "anthropic",
        )
        .await
        .unwrap();
        assert_eq!(used.token, "tok-only");
        assert_eq!(transport.calls.load(Ordering::SeqCst), 2);
    }
}
