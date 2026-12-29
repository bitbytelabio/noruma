//! Request establishment with transient retries, credential refresh/rotation, and Claude Code
//! version adoption.

use std::collections::HashSet;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use chrono::DateTime;
use futures::StreamExt as _;
use http::HeaderMap;
use tokio::time::timeout;

use crate::anthropic::{adopt_required_claude_code_version, truncate};
use crate::context::{Body, Ctx, Request, Response, sleep};
use crate::credentials::{KeyAttempt, ResolvedKey, is_anthropic_oauth_token};
use crate::error::{HttpStatusError, LlmError, Result};
use crate::provider::{Core, ProviderConfig};
use crate::types::ProviderFormat;

const MAX_CREDENTIAL_ATTEMPTS: usize = 8;

/// How long an endpoint may send nothing unless [`crate::ProviderConfig::idle_timeout`] says
/// otherwise. Connections that stay open but go silent would hang a call for good. The official
/// SDKs of OpenAI and Anthropic wait as long; streams send events or keep-alives far more often.
pub(crate) const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_mins(10);

/// Built HTTP request material produced per attempt (URL, headers, body, and optional CC version sent).
pub(crate) struct BuiltRequest {
    pub url: String,
    pub headers: HeaderMap,
    pub body: Bytes,
    pub sent_cc_version: Option<String>,
}

/// Executes a POST request until a 2xx response arrives, handling credential resolution,
/// in-place refresh, account rotation, Claude Code version adoption, and transient backoff retries.
pub(crate) async fn do_stream<F>(
    ctx: &Ctx,
    core: &Core,
    provider_format: ProviderFormat,
    session_id: &str,
    build_req: F,
    err_prefix: &str,
) -> Result<(Response, ResolvedKey)>
where
    F: Fn(&ResolvedKey) -> Result<BuiltRequest> + Send + Sync,
{
    let (cfg, client) = (&core.cfg, &core.client);
    if let Some(l) = &core.limiter {
        l.wait(ctx).await?;
    }

    let idle = cfg.resolved_idle_timeout();
    let provider_name = provider_format.as_str();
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
            .ok_or_else(|| LlmError::NoCredentials {
                provider: err_prefix.to_owned(),
            })?,
        None => {
            let token = cfg.api_key_str().to_owned();
            let oauth = is_anthropic_oauth_token(&token);
            ResolvedKey {
                token,
                credential_id: None,
                account_id: None,
                oauth,
            }
        }
    };

    let mut tried_tokens: HashSet<String> = HashSet::new();
    let mut refreshed_creds: HashSet<String> = HashSet::new();
    let mut adopted_version_retried = false;
    let mut cred_attempts: usize = 1;
    let mut transient_attempt: u32 = 0;
    let max_retries = cfg.resolved_retries();

    loop {
        let built = build_req(&key)?;
        let mut req = Request::new("POST", &built.url, built.body)?;
        req.header = built.headers;

        let Ok(res) = timeout(idle, client.do_request(ctx, req)).await else {
            // Not retried here: another endpoint or a caller that knows the cost may be next.
            return Err(idle_error(err_prefix, idle));
        };
        let res = res.map(|mut resp| {
            resp.body = end_when_idle(resp.body, err_prefix.to_owned(), idle);
            resp
        });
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
                let data = resp.read_all_lossy().await;
                let body_text = String::from_utf8_lossy(&data).trim().to_owned();

                if !adopted_version_retried
                    && let Some(sent_ver) = &built.sent_cc_version
                    && adopt_required_claude_code_version(&body_text, sent_ver)
                {
                    adopted_version_retried = true;
                    continue;
                }

                let err = LlmError::HttpStatus(Box::new(HttpStatusError {
                    status,
                    body: body_text.clone(),
                    headers: headers.clone(),
                    message: format!("{err_prefix}: status {status}: {body_text}"),
                }));

                if let Some(resolver) = creds
                    && is_credential_failure(status, &body_text)
                {
                    tried_tokens.insert(key.token.clone());
                    if cred_attempts >= MAX_CREDENTIAL_ATTEMPTS {
                        return Err(err);
                    }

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
                            return Err(ctx.into_error());
                        }
                        if let Ok(Some(next)) = refreshed
                            && !tried_tokens.contains(&next.token)
                        {
                            key = next;
                            cred_attempts += 1;
                            continue;
                        }
                    }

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
                        return Err(ctx.into_error());
                    }
                    if let Ok(Some(next)) = rotated
                        && !tried_tokens.contains(&next.token)
                    {
                        key = next;
                        cred_attempts += 1;
                        continue;
                    }

                    if status == 429
                        && should_retry_header(&headers)
                        && transient_attempt < max_retries
                    {
                        let delay = retry_delay_with_headers(cfg, &headers, transient_attempt);
                        log_wait(cfg, provider_name, transient_attempt, delay, &err);
                        if !backoff_sleep(ctx, delay).await {
                            return Err(ctx.into_error());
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
                    log_wait(cfg, provider_name, transient_attempt, delay, &err);
                    if !backoff_sleep(ctx, delay).await {
                        return Err(ctx.into_error());
                    }
                    transient_attempt += 1;
                    continue;
                }

                return Err(err);
            }
            Err(e) => {
                if transient_attempt < max_retries && ctx.err().is_none() {
                    let delay = cfg.retry_delay(transient_attempt);
                    log_wait(cfg, provider_name, transient_attempt, delay, &e);
                    if !backoff_sleep(ctx, delay).await {
                        return Err(ctx.into_error());
                    }
                    transient_attempt += 1;
                    continue;
                }
                return Err(e);
            }
        }
    }
}

fn idle_error(provider: &str, idle: Duration) -> LlmError {
    let secs = idle.as_secs_f64();
    LlmError::provider(
        provider,
        format!("no data received for {secs} s (idle_timeout)"),
    )
}

/// `body`, ending in an error once nothing arrives for `idle`.
fn end_when_idle(mut body: Body, provider: String, idle: Duration) -> Body {
    Box::pin(async_stream::stream! {
        loop {
            match timeout(idle, body.next()).await {
                Ok(Some(chunk)) => yield chunk,
                Ok(None) => return,
                Err(_) => {
                    yield Err(idle_error(&provider, idle));
                    return;
                }
            }
        }
    })
}

fn contains_ascii_ci(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return n.is_empty();
    }
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

/// Whether a 400 is about the account, not the request: Anthropic reports a reached spend limit
/// or an empty balance that way, Gemini and others an invalid key.
pub(crate) fn is_account_rejection(status: u16, body: &str) -> bool {
    status == 400
        && [
            "api usage limits",
            "credit balance",
            "out of credits",
            "spending limit",
            "api key not valid",
            "api_key_invalid",
            "incorrect api key",
        ]
        .iter()
        .any(|needle| contains_ascii_ci(body, needle))
}

fn is_credential_failure(status: u16, body: &str) -> bool {
    if matches!(status, 401 | 402 | 403 | 429) || is_account_rejection(status, body) {
        return true;
    }
    if status == 400 {
        return [
            "usage_limit",
            "usage limit",
            "rate_limit",
            "rate limit",
            "quota",
            "limit_reached",
            "resource_exhausted",
        ]
        .iter()
        .any(|needle| contains_ascii_ci(body, needle));
    }
    false
}

fn should_try_refresh(status: u16, body: &str) -> bool {
    if status == 401 {
        return true;
    }
    if status == 403 {
        return [
            "revoked",
            "token_expired",
            "invalid_token",
            "invalidated oauth token",
            "oauth token has been revoked",
        ]
        .iter()
        .any(|needle| contains_ascii_ci(body, needle));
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

/// The server-requested wait from `retry-after-ms` / `retry-after` (seconds or HTTP date),
/// capped at `cap`; `None` when absent, unparsable, or not in the future.
pub(crate) fn parse_retry_after(headers: &HeaderMap, cap: Duration) -> Option<Duration> {
    if let Some(ms) = headers
        .get("retry-after-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        && ms.is_finite()
        && ms > 0.0
    {
        return Some(Duration::from_secs_f64(
            (ms / 1000.0).min(cap.as_secs_f64()),
        ));
    }
    let raw = headers.get("retry-after")?.to_str().ok()?.trim();
    if let Ok(secs) = raw.parse::<f64>()
        && secs.is_finite()
        && secs > 0.0
    {
        return Some(Duration::from_secs_f64(secs.min(cap.as_secs_f64())));
    }
    if let Ok(dt) = DateTime::parse_from_rfc2822(raw) {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let diff_ms = dt.timestamp_millis() - now_ms;
        if diff_ms > 0 {
            return Some(Duration::from_millis(diff_ms as u64).min(cap));
        }
    }
    None
}

fn jitter_duration(base: Duration, attempt: u32) -> Duration {
    let base_ms = base.as_millis() as u64;
    if base_ms == 0 {
        return Duration::ZERO;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::from(d.subsec_nanos()))
        .unwrap_or(0);
    let spread = (base_ms / 5).max(1);
    let mix = nanos
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(u64::from(attempt));
    let offset = mix % (spread * 2 + 1);
    Duration::from_millis(base_ms.saturating_sub(spread).saturating_add(offset))
}

fn retry_delay_with_headers(cfg: &ProviderConfig, headers: &HeaderMap, attempt: u32) -> Duration {
    if let Some(d) = parse_retry_after(headers, MAX_RETRY_AFTER) {
        return d;
    }
    match cfg.retry_interval {
        Some(d) if !d.is_zero() => d,
        _ => jitter_duration(exp_backoff(attempt), attempt),
    }
}

/// Logs why a call is about to wait and for how long, next to the wait the provider asked for,
/// which [`MAX_RETRY_AFTER`] may have cut.
fn log_wait(cfg: &ProviderConfig, provider: &str, attempt: u32, delay: Duration, err: &LlmError) {
    let http = err.as_http_status();
    let header = |name: &str| http.and_then(|h| h.headers.get(name)?.to_str().ok());
    tracing::warn!(
        provider,
        model = %cfg.model,
        status = http.map(|h| h.status),
        retry_after = header("retry-after"),
        retry_after_ms = header("retry-after-ms"),
        wait_ms = delay.as_millis() as u64,
        attempt = attempt + 1,
        max_retries = cfg.resolved_retries(),
        reason = truncate(&err.to_string(), 300),
        "[llm] waiting before a retry"
    );
}

/// Exponential backoff: 0.5s, 1s, 2s, … capped at 8s.
pub(crate) fn exp_backoff(attempt: u32) -> Duration {
    let shift = attempt.min(10);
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
    use std::fmt::Write as _;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use futures::future::BoxFuture;

    use super::*;
    use crate::context::{HttpClient, Response, RoundTripper};
    use crate::credentials::CredentialResolver;
    use crate::provider::{ProviderConfig, RetryPolicy};
    use crate::rejected::RejectedSignatures;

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
        assert!(backoff_sleep(&Ctx::background(), Duration::ZERO).await);
        let (ctx, cancel) = Ctx::background().with_cancel();
        cancel.cancel();
        assert!(!backoff_sleep(&ctx, Duration::ZERO).await);
        assert!(!backoff_sleep(&ctx, Duration::from_secs(60)).await);
    }

    struct Scripted {
        replies: Mutex<Vec<(u16, String)>>,
        headers: HeaderMap,
        calls: AtomicUsize,
        seen_tokens: Mutex<Vec<String>>,
    }

    impl RoundTripper for Scripted {
        fn round_trip<'a>(
            &'a self,
            _ctx: &'a Ctx,
            req: Request,
        ) -> BoxFuture<'a, Result<Response>> {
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
                    header: self.headers.clone(),
                    body: stream,
                })
            })
        }
    }

    struct TestResolver {
        initial: ResolvedKey,
        refreshed: Mutex<Option<std::result::Result<Option<ResolvedKey>, String>>>,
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
        ) -> BoxFuture<'a, Result<Option<ResolvedKey>>> {
            let res = match attempt {
                KeyAttempt::Initial => Ok(Some(self.initial.clone())),
                KeyAttempt::AfterFailure {
                    last_chance: false, ..
                } => {
                    self.refresh_calls.fetch_add(1, Ordering::SeqCst);
                    match self.refreshed.lock().unwrap().take() {
                        Some(Ok(v)) => Ok(v),
                        Some(Err(e)) => Err(LlmError::message(e)),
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

    #[allow(clippy::unnecessary_wraps)]
    fn build_fn(k: &ResolvedKey) -> Result<BuiltRequest> {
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
            headers: HeaderMap::new(),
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
            cfg: ProviderConfig {
                credentials: Some(resolver.clone()),
                retries: RetryPolicy::Count(3),
                ..ProviderConfig::default()
            },
            client: HttpClient::new(transport.clone()),
            limiter: None,
            rejected: RejectedSignatures::default(),
        };
        let err = do_stream(
            &Ctx::background(),
            &core,
            ProviderFormat::Anthropic,
            "s1",
            build_fn,
            "anthropic",
        )
        .await
        .unwrap_err();
        assert_eq!(err.as_http_status().map(|h| h.status), Some(429));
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
            headers: HeaderMap::new(),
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
            cfg: ProviderConfig {
                credentials: Some(resolver.clone()),
                ..ProviderConfig::default()
            },
            client: HttpClient::new(transport.clone()),
            limiter: None,
            rejected: RejectedSignatures::default(),
        };
        let (_resp, used) = do_stream(
            &Ctx::background(),
            &core,
            ProviderFormat::Anthropic,
            "s1",
            build_fn,
            "anthropic",
        )
        .await
        .unwrap();
        assert_eq!(used.token, "tok-c");
        assert_eq!(resolver.refresh_calls.load(Ordering::SeqCst), 2);
        assert_eq!(resolver.rotate_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn single_account_429_falls_back_to_transient_retry() {
        let transport = Arc::new(Scripted {
            replies: Mutex::new(vec![(429, "rate_limit".into()), (200, "ok".into())]),
            headers: HeaderMap::new(),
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
            cfg: ProviderConfig {
                credentials: Some(resolver.clone()),
                retries: RetryPolicy::Count(2),
                retry_interval: Some(Duration::from_millis(1)),
                ..ProviderConfig::default()
            },
            client: HttpClient::new(transport.clone()),
            limiter: None,
            rejected: RejectedSignatures::default(),
        };
        let (_resp, used) = do_stream(
            &Ctx::background(),
            &core,
            ProviderFormat::Anthropic,
            "s1",
            build_fn,
            "anthropic",
        )
        .await
        .unwrap();
        assert_eq!(used.token, "tok-only");
        assert_eq!(transport.calls.load(Ordering::SeqCst), 2);
    }

    /// Keeps the events of this crate, one `name=value` list each.
    #[derive(Clone, Default)]
    struct Events(Arc<Mutex<Vec<String>>>);

    impl tracing::Subscriber for Events {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            if event.metadata().target() != "noruma_llm::retry" {
                return;
            }
            let mut line = String::new();
            event.record(
                &mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                    let _ = write!(line, "{field}={value:?} ");
                },
            );
            self.0.lock().unwrap().push(line);
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    #[tokio::test(start_paused = true)]
    async fn a_wait_is_logged_with_its_reason_and_what_the_provider_asked_for() {
        let events = Events::default();
        // While only one subscriber exists, tracing asks the thread that logs first whether an
        // event is wanted, which can be the one of another test. A second one avoids that.
        let _second = tracing::Dispatch::new(events.clone());
        let _guard = tracing::subscriber::set_default(events.clone());
        let core = Core {
            cfg: ProviderConfig {
                model: "test-model".to_owned(),
                retries: RetryPolicy::Count(2),
                ..ProviderConfig::default()
            },
            client: HttpClient::new(Arc::new(Scripted {
                replies: Mutex::new(vec![(429, "slow down".into()), (200, "ok".into())]),
                headers: HeaderMap::from_iter([(
                    http::header::RETRY_AFTER,
                    http::HeaderValue::from_static("300"),
                )]),
                calls: AtomicUsize::new(0),
                seen_tokens: Mutex::new(Vec::new()),
            })),
            limiter: None,
            rejected: RejectedSignatures::default(),
        };
        do_stream(
            &Ctx::background(),
            &core,
            ProviderFormat::Anthropic,
            "s1",
            build_fn,
            "anthropic",
        )
        .await
        .unwrap();
        let events = events.0.lock().unwrap();
        assert_eq!(events.len(), 1, "{events:?}");
        for field in [
            "provider=\"anthropic\"",
            "model=test-model",
            "status=429",
            "retry_after=\"300\"",
            "wait_ms=60000",
            "attempt=1",
            "max_retries=2",
            "reason=\"anthropic: status 429: slow down\"",
        ] {
            assert!(events[0].contains(field), "{field} in {}", events[0]);
        }
    }
}
