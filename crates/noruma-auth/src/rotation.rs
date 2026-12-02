//! Rotation after a credential failure: block offending scope, extend from live usage, and rotate.

use std::collections::HashSet;
use std::sync::LazyLock;

use chrono::DateTime;
use regex::Regex;

use crate::Pool;
use crate::blocks::{self, SCOPE_AUTH};
use crate::rank;
use crate::store::now_ms;

/// Default request-scope block after a 429 or body usage-limit error.
const DEFAULT_RATE_LIMIT_MS: i64 = 60_000;
/// Block duration on 401 auth failure.
const AUTH_BLOCK_MS: i64 = 60_000;
/// Block duration on 403 model-policy denial.
const MODEL_POLICY_BLOCK_MS: i64 = 60_000;

static USAGE_LIMIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)usage_limit|rate_limit|quota|limit_reached").expect("static regex")
});

impl Pool {
    /// Handles a failed request: blocks the offending scope on the failed credential, clears the
    /// session pin, and resolves another credential excluding `failed_token`.
    #[allow(clippy::too_many_arguments)]
    pub async fn rotate(
        &self,
        provider: &str,
        session_id: &str,
        model: &str,
        failed_token: &str,
        status: Option<u16>,
        body: &str,
        headers: &http::HeaderMap,
    ) -> Option<noruma_llm::ResolvedKey> {
        let inner = &self.0;
        let store = &inner.store;
        let now = now_ms();

        let mut exclude = HashSet::new();
        if !failed_token.is_empty() {
            exclude.insert(failed_token.to_owned());
        }

        // Identify the offending credential by failed_token first, falling back to session pin.
        let mut failed_row = if !failed_token.is_empty() {
            store
                .list(provider)
                .await
                .ok()
                .and_then(|rows| rows.into_iter().find(|r| r.cred.access == failed_token))
        } else {
            None
        };
        if failed_row.is_none()
            && let Some(id) = inner
                .affinity
                .pinned(store, provider, session_id, now)
                .await
        {
            failed_row = store.get(id).await.ok().flatten();
        }

        let is_usage_limit = status == Some(429) || USAGE_LIMIT_RE.is_match(body);

        if let Some(row) = failed_row {
            exclude.insert(row.cred.access.clone());
            if is_usage_limit {
                let write_scope = blocks::rate_limit_write_scope(provider, model);
                let wait = retry_after_ms(headers, now).unwrap_or(DEFAULT_RATE_LIMIT_MS);
                inner
                    .blocks
                    .mark(store, row.id, provider, &write_scope, now + wait)
                    .await;

                // Fetch live usage and extend the block to the latest exhausted reset.
                if let Some(report) = self.fetch_usage(provider, row.id).await
                    && let Some(Some(latest_reset)) =
                        rank::scoped_exhausted_reset_ms(provider, model, &report, now)
                    && latest_reset > now
                {
                    inner
                        .blocks
                        .mark(store, row.id, provider, &write_scope, latest_reset)
                        .await;
                }
            } else if status == Some(401) {
                inner
                    .blocks
                    .mark(store, row.id, provider, SCOPE_AUTH, now + AUTH_BLOCK_MS)
                    .await;
            } else if status == Some(403) {
                if body.to_ascii_lowercase().contains("model") && !model.is_empty() {
                    inner
                        .blocks
                        .mark(
                            store,
                            row.id,
                            provider,
                            &format!("model-policy:{model}"),
                            now + MODEL_POLICY_BLOCK_MS,
                        )
                        .await;
                } else {
                    inner
                        .blocks
                        .mark(store, row.id, provider, SCOPE_AUTH, now + AUTH_BLOCK_MS)
                        .await;
                }
            }
        }

        inner.affinity.clear_pin(store, provider, session_id).await;

        let force_refresh = status == Some(401);
        self.resolve_inner(provider, model, session_id, force_refresh, &exclude, false)
            .await
    }
}

/// Computes the maximum positive retry delay across `retry-after-ms`, `retry-after` (seconds or
/// HTTP date), `x-ratelimit-reset-ms`, and `x-ratelimit-reset`.
pub fn retry_after_ms(headers: &http::HeaderMap, now: i64) -> Option<i64> {
    let mut best: Option<i64> = None;
    let mut consider = |ms: i64| {
        if ms > 0 {
            best = Some(best.map_or(ms, |cur| cur.max(ms)));
        }
    };

    if let Some(raw) = hdr(headers, "retry-after-ms")
        && let Ok(v) = raw.parse::<f64>()
        && v.is_finite()
        && v > 0.0
    {
        consider(v.ceil() as i64);
    }

    if let Some(raw) = hdr(headers, "retry-after") {
        if let Ok(secs) = raw.parse::<f64>()
            && secs.is_finite()
            && secs > 0.0
        {
            consider((secs * 1000.0).ceil() as i64);
        } else if let Ok(dt) = DateTime::parse_from_rfc2822(raw) {
            consider(dt.timestamp_millis() - now);
        }
    }

    if let Some(raw) = hdr(headers, "x-ratelimit-reset-ms")
        && let Ok(v) = raw.parse::<i64>()
    {
        // Either epoch ms (> 1e12) or relative ms.
        let delta = if v > 1_000_000_000_000 { v - now } else { v };
        consider(delta);
    }

    if let Some(raw) = hdr(headers, "x-ratelimit-reset") {
        if let Ok(v) = raw.parse::<f64>()
            && v.is_finite()
            && v > 0.0
        {
            let delta = if v > 1_000_000_000_000.0 {
                (v as i64) - now
            } else if v > 1_000_000_000.0 {
                (v as i64) * 1000 - now
            } else {
                (v * 1000.0).ceil() as i64
            };
            consider(delta);
        } else if let Ok(dt) = DateTime::parse_from_rfc3339(raw) {
            consider(dt.timestamp_millis() - now);
        }
    }

    best
}

fn hdr<'a>(headers: &'a http::HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}
