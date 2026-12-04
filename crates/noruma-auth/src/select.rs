//! Candidate resolution: warm pins, parallel usage fetches, healing, ranking, and retries.

use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::time::Duration;

use futures::future::join_all;

use crate::Pool;
use crate::blocks::{self, SCOPE_AUTH};
use crate::error::{AuthError, Result};
use crate::rank::{self, Candidate};
use crate::store::{Account, AuthProvider, StoredCredential, now_ms};
use crate::usage::{UsageReport, cache};

/// How long an all-blocked pool waits for the earliest deadline.
const BLOCK_WAIT_MS: i64 = 5_000;
/// Total timeout budget for parallel usage fetches across candidates.
const USAGE_TIMEOUT: Duration = Duration::from_secs(15);
/// Anthropic prompt-cache warm pin window (1 hour).
const ANTHROPIC_WARM_PIN_MS: i64 = 60 * 60_000;
/// Default fallback block when an exhausted usage report omits `resets_at_ms`.
const EXHAUSTED_FALLBACK_BLOCK_MS: i64 = 60_000;

/// Deterministic 64-bit FxHash for session-based candidate ordering.
fn fxhash_str(s: &str) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut hash: u64 = 0;
    for &b in s.as_bytes() {
        hash = (hash.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
    }
    hash
}

impl Pool {
    /// Resolves a credential for `provider`, pinning the session to it.
    pub async fn resolve(
        &self,
        provider: AuthProvider,
        model: &str,
        session_id: &str,
        force_refresh: bool,
    ) -> Option<noruma_llm::ResolvedKey> {
        self.resolve_inner(
            provider,
            model,
            session_id,
            force_refresh,
            &HashSet::new(),
            true,
        )
        .await
    }

    pub(crate) async fn resolve_inner(
        &self,
        provider: AuthProvider,
        model: &str,
        session_id: &str,
        force_refresh: bool,
        exclude: &HashSet<String>,
        can_wait: bool,
    ) -> Option<noruma_llm::ResolvedKey> {
        let inner = &self.0;
        let store = &inner.store;
        if store.poll_external_changes().await {
            inner.affinity.clear_memory();
        }
        let now = now_ms();

        let mut rows = store.list(provider).await.ok()?;
        rows.retain(|r| r.disabled_cause.is_none() && !exclude.contains(&r.cred.access));
        if let Some(keys) = inner.affinity.allowed(provider, session_id) {
            rows.retain(|r| {
                let eff = Account::from(r).identity_key;
                keys.contains(&eff)
            });
        }
        if rows.is_empty() {
            return None;
        }

        let read_scopes = blocks::request_scopes(provider, model);
        let write_scope = blocks::rate_limit_write_scope(provider, model);

        // Warm-pin fast path: keep sticky session on its pinned account without re-ranking
        // when the pin is unblocked, not allowance-spent, and (for Anthropic) used within 1h.
        let pin_info = inner
            .affinity
            .pinned_info(store, provider, session_id, now)
            .await;
        if let Some(pin) = pin_info
            && let Some(pinned_row) = rows.iter().find(|r| r.id == pin.credential_id)
        {
            let blocked = inner
                .blocks
                .blocked_until(store, provider, pinned_row.id, &read_scopes)
                .await
                .is_some_and(|u| u > now);
            let cached = cache::report(store, provider, pinned_row.id, now).await;
            let spent = cached
                .as_ref()
                .is_some_and(|u| rank::is_allowance_spent(provider, model, u, now));
            let warm = provider != AuthProvider::Anthropic
                || (pin.last_used_ms > 0 && now - pin.last_used_ms <= ANTHROPIC_WARM_PIN_MS);
            if !blocked
                && !spent
                && warm
                && let Some(key) = self.try_account(provider, pinned_row, force_refresh).await
            {
                inner
                    .affinity
                    .set_pin(store, provider, session_id, pinned_row.id, now)
                    .await;
                return Some(key);
            }
        }

        // Order candidates deterministically by fxhash(session_id) % n, else round-robin.
        let len = rows.len();
        if len > 1 {
            let offset = if !session_id.is_empty() {
                (fxhash_str(session_id) as usize) % len
            } else {
                (inner.rotate_index.fetch_add(1, Ordering::Relaxed) as usize) % len
            };
            rows.rotate_left(offset);
        }

        let mut candidates: Vec<Candidate> = Vec::with_capacity(rows.len());
        for (pos, row) in rows.iter().enumerate() {
            let usage = cache::report(store, provider, row.id, now).await;
            let blocked_until = inner
                .blocks
                .blocked_until(store, provider, row.id, &read_scopes)
                .await;
            candidates.push(Candidate {
                account: Account::from(row),
                usage,
                order_pos: pos as i64,
                blocked_until,
                blocked_scope: None,
            });
        }

        // Fetch usage & heal blocks when ranking multiple candidates OR when the single
        // remaining candidate is currently blocked (so stale blocks can still self-heal).
        let single_blocked =
            candidates.len() == 1 && candidates[0].blocked_until.is_some_and(|until| until > now);
        if candidates.len() > 1 || single_blocked {
            self.refresh_candidates_parallel(provider, &mut candidates, now)
                .await;

            // Heal any stale blocks proven healthy by fresh usage reports, then mark exhausted
            // candidates blocked until their latest exhausted reset (or now + 60s).
            for candidate in &mut candidates {
                if let Some(ref report) = candidate.usage {
                    inner
                        .blocks
                        .heal(store, provider, candidate.account.id, report, now)
                        .await;
                    if let Some(reset_opt) =
                        rank::scoped_exhausted_reset_ms(provider, model, report, now)
                    {
                        let until = reset_opt
                            .filter(|&r| r > now)
                            .unwrap_or(now + EXHAUSTED_FALLBACK_BLOCK_MS);
                        inner
                            .blocks
                            .mark(store, candidate.account.id, provider, write_scope, until)
                            .await;
                    }
                }
                candidate.blocked_until = inner
                    .blocks
                    .blocked_until(store, provider, candidate.account.id, &read_scopes)
                    .await;
            }

            if candidates.len() > 1 {
                candidates = rank::rank(provider, model, candidates, now);
            }
        }

        // Ranked order puts unblocked candidates first; try each in turn.
        let mut earliest: Option<i64> = None;
        let mut earliest_id: Option<i64> = None;
        for candidate in &candidates {
            if let Some(until) = candidate.blocked_until
                && until > now
            {
                if earliest.is_none_or(|cur| until < cur) {
                    earliest = Some(until);
                    earliest_id = Some(candidate.account.id);
                }
                continue;
            }
            if let Some(row) = rows.iter().find(|r| r.id == candidate.account.id)
                && let Some(key) = self.try_account(provider, row, force_refresh).await
            {
                inner
                    .affinity
                    .set_pin(store, provider, session_id, row.id, now)
                    .await;
                return Some(key);
            }
        }

        // Everyone is blocked: wait out the earliest deadline if ≤ 5s and retry ONCE.
        let wait = earliest?.saturating_sub(now);
        if can_wait && wait <= BLOCK_WAIT_MS {
            tokio::time::sleep(Duration::from_millis(u64::try_from(wait).unwrap_or(0) + 50)).await;
            return Box::pin(self.resolve_inner(
                provider,
                model,
                session_id,
                force_refresh,
                exclude,
                false,
            ))
            .await;
        }

        // Initial resolve with all candidates blocked solely by rate-limit scopes: attempt the
        // earliest-resetting candidate as a last resort so callers see real 429 semantics instead
        // of a synthetic 502 "no credentials available".
        if exclude.is_empty()
            && let Some(id) = earliest_id
            && !inner
                .blocks
                .has_hard_block(store, provider, id, model, now)
                .await
            && let Some(row) = rows.iter().find(|r| r.id == id)
        {
            return self.try_account(provider, row, force_refresh).await;
        }
        None
    }

    /// Fetches missing/expired usage reports across all candidates in parallel (15s budget).
    async fn refresh_candidates_parallel(
        &self,
        provider: AuthProvider,
        candidates: &mut [Candidate],
        now: i64,
    ) {
        let store = &self.0.store;
        let mut ids_to_fetch: Vec<(usize, i64)> = Vec::new();
        for (idx, c) in candidates.iter().enumerate() {
            let id = c.account.id;
            let has_fresh = cache::fresh_report(store, provider, id, now)
                .await
                .is_some();
            if !has_fresh && !cache::failed_recently(store, provider, id, now).await {
                ids_to_fetch.push((idx, id));
            }
        }

        if ids_to_fetch.is_empty() {
            return;
        }

        let futs = ids_to_fetch
            .iter()
            .map(|&(_, id)| self.fetch_usage(provider, id));
        let results = tokio::time::timeout(USAGE_TIMEOUT, join_all(futs)).await;

        if let Ok(reports) = results {
            for ((idx, id), fetched) in ids_to_fetch.into_iter().zip(reports) {
                candidates[idx].usage = match fetched {
                    Some(rep) => Some(rep),
                    None => cache::last_good_report(store, provider, id, now).await,
                };
            }
        }
    }

    /// Fetches and caches a live usage report for one credential, refreshing expired tokens first.
    pub(crate) async fn fetch_usage(
        &self,
        provider: AuthProvider,
        credential_id: i64,
    ) -> Option<UsageReport> {
        self.fetch_usage_detailed(provider, credential_id)
            .await
            .ok()
            .flatten()
    }

    /// Fetches a live usage report, returning `Err(reason)` on auth rejection (401/403) and
    /// `Ok(None)` on transient/soft failures.
    pub(crate) async fn fetch_usage_detailed(
        &self,
        provider: AuthProvider,
        credential_id: i64,
    ) -> Result<Option<UsageReport>> {
        let inner = &self.0;
        let row = inner.store.get(credential_id).await?.ok_or_else(|| {
            AuthError::credential_not_found(format!("credential {credential_id} missing"))
        })?;
        if let Some(cause) = row.disabled_cause {
            return Err(AuthError::oauth(cause));
        }

        // Refresh expired tokens before probing `/usage` so healthy expired accounts don't 401.
        // Advisory mode ensures background usage probes never permanently disable credentials.
        let fresh_row = inner
            .refresher
            .ensure_fresh_with_options(
                &inner.store,
                &inner.blocks,
                &inner.http,
                &inner.opts.anthropic_api_base,
                &inner.opts.anthropic_oauth_base,
                &inner.opts.codex_auth_base,
                &row,
                false,
                true,
            )
            .await?;

        let now = now_ms();
        let fetched = tokio::time::timeout(USAGE_TIMEOUT, async {
            match provider {
                AuthProvider::Anthropic => {
                    crate::usage::claude::fetch(
                        &inner.http,
                        &inner.opts.anthropic_api_base,
                        &fresh_row.cred,
                    )
                    .await
                }
                AuthProvider::OpenAiCodex => {
                    crate::usage::codex::fetch(
                        &inner.http,
                        &inner.opts.codex_backend_base,
                        &fresh_row.cred,
                    )
                    .await
                }
            }
        })
        .await;

        match fetched {
            Ok(Ok(Some(report))) => {
                cache::put(
                    &inner.store,
                    provider,
                    credential_id,
                    &report,
                    report.fetched_at_ms,
                )
                .await;
                Ok(Some(report))
            }
            Ok(Ok(None)) => {
                cache::mark_failed(&inner.store, provider, credential_id, now).await;
                Ok(None)
            }
            Ok(Err(err)) => {
                tracing::debug!(%provider, credential_id, %err, "usage fetch rejected");
                cache::purge(&inner.store, provider, credential_id).await;
                inner
                    .blocks
                    .mark(
                        &inner.store,
                        credential_id,
                        provider,
                        SCOPE_AUTH,
                        now + 60_000,
                    )
                    .await;
                Err(err)
            }
            Err(_) => {
                cache::mark_failed(&inner.store, provider, credential_id, now).await;
                Ok(None)
            }
        }
    }

    /// Ensures a credential is fresh and turns it into a resolved key.
    async fn try_account(
        &self,
        provider: AuthProvider,
        row: &StoredCredential,
        force_refresh: bool,
    ) -> Option<noruma_llm::ResolvedKey> {
        let inner = &self.0;
        let fresh = match inner
            .refresher
            .ensure_fresh(
                &inner.store,
                &inner.blocks,
                &inner.http,
                &inner.opts.anthropic_api_base,
                &inner.opts.anthropic_oauth_base,
                &inner.opts.codex_auth_base,
                row,
                force_refresh,
            )
            .await
        {
            Ok(fresh) => fresh,
            Err(err) => {
                tracing::debug!(%provider, id = row.id, %err, "refresh failed");
                return None;
            }
        };
        Some(noruma_llm::ResolvedKey {
            token: fresh.cred.access,
            credential_id: Some(fresh.id),
            account_id: fresh.cred.account_id,
            oauth: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fxhash_str_is_stable_and_order_sensitive() {
        assert_eq!(fxhash_str(""), 0);
        assert_eq!(fxhash_str("a"), 97u64.wrapping_mul(0x517c_c1b7_2722_0a95));
        assert_ne!(fxhash_str("ab"), fxhash_str("ba"));
    }
}
