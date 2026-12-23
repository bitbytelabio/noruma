//! Rotation after a credential failure: block offending scope, extend from live usage, and rotate.

use std::collections::HashSet;
use std::sync::LazyLock;

use chrono::DateTime;
use regex::Regex;

use crate::Pool;
use crate::blocks::{self, SCOPE_AUTH, SCOPE_OAUTH_ORG_POLICY};
use crate::contains_ascii_ignore_case;
use crate::rank;
use crate::store::{AuthProvider, now_ms};

/// Default request-scope block after a 429 or body usage-limit error.
const DEFAULT_RATE_LIMIT_MS: i64 = 60_000;
/// Longest block a response header can ask for: no plan window is longer than a week.
const MAX_RATE_LIMIT_MS: i64 = 7 * 24 * 60 * 60 * 1000;
/// Block duration on 401 auth failure.
const AUTH_BLOCK_MS: i64 = 60_000;
/// Block duration on 403 model-policy denial.
const MODEL_POLICY_BLOCK_MS: i64 = 60_000;
/// Block duration on 403 organization-level OAuth policy denial (7 days).
const OAUTH_ORG_POLICY_BLOCK_MS: i64 = 7 * 24 * 60 * 60 * 1000;

static USAGE_LIMIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)usage[_ ]limit|rate[_ ]limit|quota|limit[_ ]reached|out of credits|spending[_ ]limit|insufficient_quota|resource_exhausted",
    )
    .expect("static regex")
});

impl Pool {
    /// Handles a failed request: blocks the offending scope on the failed credential, clears the
    /// session pin, and resolves another credential excluding `failed_token`.
    #[allow(clippy::too_many_arguments)]
    pub async fn rotate(
        &self,
        provider: AuthProvider,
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

        let is_usage_limit = matches!(status, Some(402 | 429)) || USAGE_LIMIT_RE.is_match(body);

        if let Some(row) = failed_row {
            exclude.insert(row.cred.access.clone());
            if is_usage_limit {
                let write_scope = blocks::rate_limit_write_scope(provider, model);
                let wait = retry_after_ms(headers, now)
                    .map_or(DEFAULT_RATE_LIMIT_MS, |ms| ms.min(MAX_RATE_LIMIT_MS));
                inner
                    .blocks
                    .mark(store, row.id, provider, write_scope, now + wait)
                    .await;

                // Fetch live usage and extend the block to the latest exhausted reset.
                if let Some(report) = self.fetch_usage(provider, row.id).await
                    && let Some(Some(latest_reset)) =
                        rank::scoped_exhausted_reset_ms(provider, model, &report, now)
                    && latest_reset > now
                {
                    inner
                        .blocks
                        .mark(store, row.id, provider, write_scope, latest_reset)
                        .await;
                }
            } else if status == Some(401) {
                inner
                    .blocks
                    .mark(store, row.id, provider, SCOPE_AUTH, now + AUTH_BLOCK_MS)
                    .await;
            } else if status == Some(403) {
                if contains_ascii_ignore_case(body, "oauth_not_allowed_for_organization")
                    || (contains_ascii_ignore_case(body, "organization")
                        && (contains_ascii_ignore_case(body, "oauth")
                            || contains_ascii_ignore_case(body, "not allowed")))
                {
                    inner
                        .blocks
                        .mark(
                            store,
                            row.id,
                            provider,
                            SCOPE_OAUTH_ORG_POLICY,
                            now + OAUTH_ORG_POLICY_BLOCK_MS,
                        )
                        .await;
                } else if contains_ascii_ignore_case(body, "model") && !model.is_empty() {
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

        // Do not force-refresh a healthy sibling account when rotating off a 401'd account,
        // and allow short (<=5s) sibling block waits during rotation.
        self.resolve_inner(provider, model, session_id, false, &exclude, true)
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

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: i64 = 1_700_000_000_000;

    fn headers(pairs: &[(&'static str, &str)]) -> http::HeaderMap {
        let mut h = http::HeaderMap::new();
        for (name, value) in pairs {
            h.insert(*name, value.parse().unwrap());
        }
        h
    }

    #[test]
    fn retry_after_ms_empty_and_non_positive_are_none() {
        assert_eq!(retry_after_ms(&http::HeaderMap::new(), NOW), None);
        for v in ["0", "-3", "abc", "   "] {
            assert_eq!(
                retry_after_ms(&headers(&[("retry-after", v)]), NOW),
                None,
                "{v:?}"
            );
        }
    }

    #[test]
    fn retry_after_seconds_fractional_ceil() {
        assert_eq!(
            retry_after_ms(&headers(&[("retry-after", "1.2")]), NOW),
            Some(1200)
        );
        assert_eq!(
            retry_after_ms(&headers(&[("retry-after", "0.0004")]), NOW),
            Some(1)
        );
    }

    #[test]
    fn retry_after_http_date() {
        // NOW is 2023-11-14T22:13:20Z.
        let future = headers(&[("retry-after", "Tue, 14 Nov 2023 22:14:50 GMT")]);
        assert_eq!(retry_after_ms(&future, NOW), Some(90_000));
        let past = headers(&[("retry-after", "Tue, 14 Nov 2023 22:00:00 GMT")]);
        assert_eq!(retry_after_ms(&past, NOW), None);
    }

    #[test]
    fn retry_after_ms_header_and_max_across_headers() {
        assert_eq!(
            retry_after_ms(&headers(&[("retry-after-ms", "250.2")]), NOW),
            Some(251)
        );
        let both = headers(&[("retry-after", "3"), ("retry-after-ms", "250")]);
        assert_eq!(retry_after_ms(&both, NOW), Some(3000));
    }

    #[test]
    fn x_ratelimit_reset_ms_epoch_vs_relative() {
        let epoch = (NOW + 5_000).to_string();
        assert_eq!(
            retry_after_ms(&headers(&[("x-ratelimit-reset-ms", &epoch)]), NOW),
            Some(5_000)
        );
        assert_eq!(
            retry_after_ms(&headers(&[("x-ratelimit-reset-ms", "750")]), NOW),
            Some(750)
        );
    }

    #[test]
    fn x_ratelimit_reset_units() {
        let h = |v: &str| retry_after_ms(&headers(&[("x-ratelimit-reset", v)]), NOW);
        assert_eq!(h("1700000100"), Some(100_000));
        assert_eq!(h("45"), Some(45_000));
        assert_eq!(h("45.2"), Some(45_200));
        assert_eq!(h("2023-11-14T22:13:30Z"), Some(10_000));
        assert_eq!(h("1699999000"), None);
    }

    #[test]
    fn usage_limit_regex() {
        for body in [
            "Usage_Limit_Reached",
            "usage limit exceeded",
            "rate_limit_exceeded",
            "rate limit reached",
            "Quota exceeded",
            "limit_reached",
            "out of credits",
            "spending limit reached",
        ] {
            assert!(USAGE_LIMIT_RE.is_match(body), "{body}");
        }
        for body in ["overloaded", "bad request"] {
            assert!(!USAGE_LIMIT_RE.is_match(body), "{body}");
        }
    }
}
