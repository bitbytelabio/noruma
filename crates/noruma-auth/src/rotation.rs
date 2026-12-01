//! Rotation after a credential failure: block, extend, and pick another account.

use std::collections::HashSet;

use crate::blocks::{self, SCOPE_AUTH};
use crate::store::now_ms;
use crate::usage::LimitStatus;
use crate::Pool;

/// Default request-scope block after a 429.
const DEFAULT_RATE_LIMIT_MS: i64 = 60_000;
/// Minimum block on a 401/403.
const AUTH_BLOCK_MS: i64 = 60_000;
/// Model-policy block after a 403.
const MODEL_POLICY_BLOCK_MS: i64 = 60_000;

impl Pool {
    /// Handles a failed request: blocks the offending scope, then resolves another credential.
    pub async fn rotate(
        &self,
        provider: &str,
        model: &str,
        session_id: &str,
        status: Option<u16>,
        headers: &http::HeaderMap,
    ) -> Option<noruma_llm::ResolvedKey> {
        let inner = &self.0;
        let store = &inner.store;
        let now = now_ms();
        let scopes = blocks::request_scopes(provider, model);

        let pinned = inner.affinity.pinned(store, provider, session_id, now);
        let mut exclude = HashSet::new();
        if let Some(row) = pinned.and_then(|id| store.get(id).ok().flatten()) {
            exclude.insert(row.cred.access.clone());
            match status {
                Some(401) => inner
                    .blocks
                    .mark(store, row.id, provider, SCOPE_AUTH, now + AUTH_BLOCK_MS),
                Some(403) => {
                    inner.blocks.mark(
                        store,
                        row.id,
                        provider,
                        &format!("model-policy:{model}"),
                        now + MODEL_POLICY_BLOCK_MS,
                    );
                }
                Some(429) => {
                    let wait = retry_after_ms(headers).unwrap_or(DEFAULT_RATE_LIMIT_MS);
                    for scope in &scopes {
                        inner.blocks.mark(store, row.id, provider, scope, now + wait);
                    }
                    if let Some(report) = self.fetch_usage(provider, row.id).await {
                        for scope in &scopes {
                            if let Some(until) = exhausted_until(&report, scope, provider) {
                                inner.blocks.mark(store, row.id, provider, scope, until);
                            }
                        }
                    }
                }
                _ => {}
            }
            inner.affinity.clear_pin(store, provider, session_id, now);
        }

        self.resolve_inner(provider, model, session_id, false, &exclude)
            .await
    }
}

/// Deadline of the exhausted window behind `scope`, if the report names one.
fn exhausted_until(report: &crate::usage::UsageReport, scope: &str, provider: &str) -> Option<i64> {
    let limit = report.limits.iter().find(|l| {
        l.status == LimitStatus::Exhausted
            && match scope {
                blocks::SCOPE_SPARK => l.id.contains(":spark"),
                blocks::SCOPE_CHAT => {
                    l.id == crate::usage::codex::ID_PRIMARY
                        || l.id == crate::usage::codex::ID_SECONDARY
                }
                other if other.starts_with("tier:") => {
                    l.tier.as_deref() == Some(&other[5..])
                }
                _ if provider == crate::store::PROVIDER_ANTHROPIC => {
                    l.id.starts_with(crate::usage::claude::ID_SEVEN_DAY)
                        || l.id == crate::usage::claude::ID_FIVE_HOUR
                }
                _ => true,
            }
    })?;
    limit.resets_at_ms
}

/// Parses `retry-after` (seconds) or `retry-after-ms`.
fn retry_after_ms(headers: &http::HeaderMap) -> Option<i64> {
    let read = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<i64>().ok())
    };
    read("retry-after-ms").or_else(|| read("retry-after").map(|s| s * 1000))
}
