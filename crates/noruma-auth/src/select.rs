//! Candidate resolution: pins, live usage, ranking, and block-aware retries.

use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crate::blocks::{self, SCOPE_AUTH};
use crate::rank::{self, Candidate};
use crate::store::{Account, StoredCredential, now_ms};
use crate::usage::{UsageReport, cache};
use crate::{Pool, PROVIDER_ANTHROPIC};

/// How long an all-blocked pool waits for the earliest deadline.
const BLOCK_WAIT_MS: i64 = 5_000;
/// Per-account usage fetch budget.
const USAGE_TIMEOUT: Duration = Duration::from_secs(15);
/// A cached report younger than this is reused without a network call.
const FRESH_USAGE_MS: i64 = 60_000;

impl Pool {
    /// Resolves a credential for `provider`, pinning the session to it.
    pub async fn resolve(
        &self,
        provider: &str,
        model: &str,
        session_id: &str,
        force_refresh: bool,
    ) -> Option<noruma_llm::ResolvedKey> {
        self.resolve_inner(provider, model, session_id, force_refresh, &HashSet::new())
            .await
    }

    pub(crate) async fn resolve_inner(
        &self,
        provider: &str,
        model: &str,
        session_id: &str,
        force_refresh: bool,
        exclude: &HashSet<String>,
    ) -> Option<noruma_llm::ResolvedKey> {
        let inner = &self.0;
        let store = &inner.store;
        store.poll_external_changes();
        let now = now_ms();

        let mut rows = store.list(provider).ok()?;
        rows.retain(|r| r.disabled_cause.is_none() && !exclude.contains(&r.cred.access));
        if let Some(keys) = inner.affinity.allowed(session_id) {
            rows.retain(|r| {
                r.identity_key
                    .as_ref()
                    .is_some_and(|key| keys.contains(key))
            });
        }
        if rows.is_empty() {
            return None;
        }

        let scopes = blocks::request_scopes(provider, model);
        let pinned = inner
            .affinity
            .pinned(store, provider, session_id, now);
        let rotate = inner.rotate_index.fetch_add(1, Ordering::Relaxed) as usize;
        let mut candidates: Vec<Candidate> = rows
            .iter()
            .enumerate()
            .map(|(pos, row)| Candidate {
                account: Account::from(row),
                usage: cache::report(store, provider, row.id, now),
                order_pos: pos as i64,
                blocked_until: inner.blocks.blocked_until(store, provider, row.id, &scopes),
                blocked_scope: None,
            })
            .collect();

        if let Some(pin) = pinned
            && let Some(pos) = candidates.iter().position(|c| c.account.id == pin)
        {
            let candidate = candidates.remove(pos);
            candidates.insert(0, candidate);
        } else if candidates.len() > 1 {
            let len = candidates.len();
            candidates.rotate_left(rotate % len);
            for (pos, candidate) in candidates.iter_mut().enumerate() {
                candidate.order_pos = pos as i64;
            }
        }

        // A single usable account needs no extra usage round trip.
        if candidates.len() > 1 || !candidates.iter().any(|c| c.usage.is_some()) {
            self.refresh_candidates(provider, &mut candidates, now).await;
        }

        let mut ordered = if candidates.len() > 1 {
            rank::rank(provider, candidates, now)
        } else {
            candidates
        };

        // Ranked order already puts blocked candidates last; try each in turn.
        let mut earliest: Option<i64> = None;
        for candidate in &mut ordered {
            if let Some(until) = candidate.blocked_until
                && until > now
            {
                earliest = Some(earliest.map_or(until, |current: i64| current.min(until)));
                continue;
            }
            if let Some(row) = rows.iter().find(|r| r.id == candidate.account.id)
                && let Some(key) = self.try_account(provider, row, force_refresh, &scopes, now).await
            {
                inner
                    .affinity
                    .set_pin(store, provider, session_id, row.id, now);
                return Some(key);
            }
        }

        // Everyone is blocked: wait out the earliest deadline once, then retry.
        let wait = earliest?.saturating_sub(now);
        if wait > BLOCK_WAIT_MS {
            return None;
        }
        tokio::time::sleep(Duration::from_millis(u64::try_from(wait).unwrap_or(0) + 50)).await;
        // One retry after the earliest deadline; boxing breaks the async recursion cycle.
        Box::pin(self.resolve_inner(provider, model, session_id, force_refresh, exclude)).await
    }

    /// Refreshes usage for candidates that lack a fresh report and merges header snapshots.
    async fn refresh_candidates(&self, provider: &str, candidates: &mut [Candidate], now: i64) {
        let store = &self.0.store;
        for candidate in candidates.iter_mut() {
            let id = candidate.account.id;
            let fresh = candidate
                .usage
                .as_ref()
                .is_some_and(|u| now - u.fetched_at_ms <= FRESH_USAGE_MS);
            if !fresh && !cache::failed_recently(store, provider, id, now) {
                candidate.usage = self.fetch_usage(provider, id).await.or(candidate.usage.take());
            }
            let snapshot = cache::header_snapshot(store, provider, id, now);
            if !snapshot.is_empty() {
                let report = candidate.usage.get_or_insert_with(|| UsageReport {
                    fetched_at_ms: now,
                    ..UsageReport::default()
                });
                for limit in snapshot {
                    match report.limits.iter_mut().find(|l| l.id == limit.id) {
                        Some(existing) => *existing = limit,
                        None => report.limits.push(limit),
                    }
                }
            }
        }
    }

    /// Fetches and caches a live usage report for one credential.
    pub(crate) async fn fetch_usage(
        &self,
        provider: &str,
        credential_id: i64,
    ) -> Option<UsageReport> {
        let inner = &self.0;
        let row = inner.store.get(credential_id).ok().flatten()?;
        let now = now_ms();
        let fetched = tokio::time::timeout(USAGE_TIMEOUT, async {
            if provider == PROVIDER_ANTHROPIC {
                crate::usage::claude::fetch(
                    &inner.http,
                    &inner.opts.anthropic_api_base,
                    &row.cred,
                )
                .await
            } else {
                crate::usage::codex::fetch(
                    &inner.http,
                    &inner.opts.codex_backend_base,
                    &row.cred,
                )
                .await
            }
        })
        .await;
        match fetched {
            Ok(Ok(Some(report))) => {
                cache::put(&inner.store, provider, credential_id, &report, report.fetched_at_ms);
                Some(report)
            }
            Ok(Ok(None)) => {
                cache::mark_failed(&inner.store, provider, credential_id, now);
                None
            }
            Ok(Err(err)) => {
                tracing::debug!(provider, credential_id, %err, "usage fetch rejected");
                inner
                    .blocks
                    .mark(&inner.store, credential_id, provider, SCOPE_AUTH, now + 60_000);
                None
            }
            Err(_) => {
                cache::mark_failed(&inner.store, provider, credential_id, now);
                None
            }
        }
    }

    /// Ensures a credential is fresh and turns it into a resolved key.
    async fn try_account(
        &self,
        provider: &str,
        row: &StoredCredential,
        force_refresh: bool,
        scopes: &[String],
        now: i64,
    ) -> Option<noruma_llm::ResolvedKey> {
        let inner = &self.0;
        let fresh = match inner
            .refresher
            .ensure_fresh(
                &inner.store,
                &inner.blocks,
                &inner.http,
                &inner.opts.anthropic_oauth_base,
                &inner.opts.codex_auth_base,
                row,
                force_refresh,
            )
            .await
        {
            Ok(fresh) => fresh,
            Err(err) => {
                tracing::debug!(provider, id = row.id, %err, "refresh failed");
                return None;
            }
        };
        if let Some(report) = cache::report(&inner.store, provider, row.id, now) {
            inner
                .blocks
                .heal(&inner.store, provider, row.id, &report, scopes, now);
        }
        Some(noruma_llm::ResolvedKey {
            token: fresh.cred.access.clone(),
            credential_id: Some(fresh.id),
            account_id: fresh.cred.account_id.clone(),
            oauth: true,
        })
    }
}
