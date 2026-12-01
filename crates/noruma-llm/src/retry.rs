//! Request establishment with transient retries, credential refresh/rotation, and Claude Code
//! version adoption.

use std::collections::HashSet;
use std::time::Duration;

use bytes::Bytes;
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
            .resolve(ctx, provider_name, &cfg.model, session_id, KeyAttempt::Initial)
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
    let mut refreshed_for_current = false;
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
                if let Some(sent_ver) = &built.sent_cc_version
                    && adopt_required_claude_code_version(&body_text, sent_ver)
                {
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
                    && cred_attempts < MAX_CREDENTIAL_ATTEMPTS
                {
                    tried_tokens.insert(key.token.clone());

                    // Step 1: try in-place refresh once for this credential.
                    if !refreshed_for_current {
                        refreshed_for_current = true;
                        if let Some(next) = resolver
                            .resolve(
                                ctx,
                                provider_name,
                                &cfg.model,
                                session_id,
                                KeyAttempt::AfterFailure {
                                    error: &err,
                                    status: Some(status),
                                    headers: &headers,
                                    last_chance: false,
                                },
                            )
                            .await?
                            && !tried_tokens.contains(&next.token)
                        {
                            key = next;
                            cred_attempts += 1;
                            continue;
                        }
                    }

                    // Step 2: rotate to another account until None or attempt cap.
                    if let Some(next) = resolver
                        .resolve(
                            ctx,
                            provider_name,
                            &cfg.model,
                            session_id,
                            KeyAttempt::AfterFailure {
                                error: &err,
                                status: Some(status),
                                headers: &headers,
                                last_chance: true,
                            },
                        )
                        .await?
                        && !tried_tokens.contains(&next.token)
                    {
                        key = next;
                        refreshed_for_current = false;
                        cred_attempts += 1;
                        continue;
                    }

                    return Err(err);
                }

                if transient_attempt < max_retries && is_retryable_status(status) {
                    if !backoff_sleep(ctx, cfg.retry_delay(transient_attempt)).await {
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
    if matches!(status, 401 | 403 | 429) {
        return true;
    }
    if status == 400 {
        let lower = body.to_lowercase();
        return lower.contains("usage_limit") || lower.contains("rate_limit");
    }
    false
}

fn is_retryable_status(code: u16) -> bool {
    matches!(code, 408 | 429 | 500 | 502 | 503 | 504)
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
    use super::*;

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
}
