//! Single-flight, cross-process-leased OAuth token refresh with definitive/transient classification.

use std::sync::{Arc, LazyLock};
use std::time::Duration;

use dashmap::DashMap;
use regex::Regex;
use tokio::sync::Mutex;
use tokio::time::Instant;

use crate::blocks::{BlockStore, SCOPE_AUTH};
use crate::error::{AuthError, Result};
use crate::oauth;
use crate::store::{AuthProvider, OAuthCredential, Store, StoredCredential, now_ms};

/// Refresh window: renew when `expires <= now + 60_000`.
pub const REFRESH_WINDOW_MS: i64 = 60_000;
const LEASE_TTL_MS: i64 = 15_000;
const LEASE_POLL_INTERVAL_MS: u64 = 50;
const LEASE_POLL_MAX_MS: u64 = 10_000;
const TRANSIENT_AUTH_BLOCK_MS: i64 = 5 * 60_000;
/// How long a rotated credential the database does not take is tried again.
const STORE_ROTATED_FOR: Duration = Duration::from_mins(1);

static DEFINITIVE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)invalid_grant|invalid_token|unauthorized_client|\brevoked\b|refresh[\s_]?token.*expired",
    )
    .expect("static regex")
});

static ACCOUNT_ON_HOLD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)account_on_hold").expect("static regex"));

static STATUS_401_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b401\b").expect("static regex"));

static TRANSIENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)timeout|network|ECONN|ETIMEDOUT|ENOTFOUND|EAI_AGAIN|\b(408|425|429|5\d\d)\b|rate.?limit|too many requests|temporar|unavailable")
        .expect("static regex")
});

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefreshFailureKind {
    Definitive,
    Transient,
    Other,
}

/// Classifies a refresh error message into definitive (disable row) vs transient (block `auth` 5 min).
#[must_use]
pub fn classify_refresh_error(msg: &str) -> RefreshFailureKind {
    if ACCOUNT_ON_HOLD_RE.is_match(msg) {
        return RefreshFailureKind::Transient;
    }
    if DEFINITIVE_RE.is_match(msg) {
        return RefreshFailureKind::Definitive;
    }
    if TRANSIENT_RE.is_match(msg) {
        return RefreshFailureKind::Transient;
    }
    if STATUS_401_RE.is_match(msg) {
        return RefreshFailureKind::Definitive;
    }
    RefreshFailureKind::Other
}

fn classify_auth_error(err: &AuthError) -> RefreshFailureKind {
    if matches!(err, AuthError::Http(_)) {
        return RefreshFailureKind::Transient;
    }
    classify_refresh_error(&err.to_string())
}

/// RAII guard releasing the cross-process refresh lease explicitly on normal exit and via a
/// detached runtime task on cancellation or panic.
struct LeaseGuard {
    store: Store,
    credential_id: i64,
    owner: String,
    released: bool,
}

impl LeaseGuard {
    async fn release(mut self) {
        self.released = true;
        self.store
            .lease_release(self.credential_id, &self.owner)
            .await;
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        if !self.released
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            let store = self.store.clone();
            let credential_id = self.credential_id;
            let owner = self.owner.clone();
            handle.spawn(async move {
                store.lease_release(credential_id, &owner).await;
            });
        }
    }
}

/// Coordinates per-credential single-flight and cross-process refresh leases.
pub struct Refresher {
    locks: DashMap<i64, Arc<Mutex<()>>>,
    owner: String,
}

impl Default for Refresher {
    fn default() -> Self {
        Self::new()
    }
}

impl Refresher {
    pub fn new() -> Refresher {
        Refresher {
            locks: DashMap::new(),
            owner: format!("{}:{}", std::process::id(), uuid::Uuid::new_v4()),
        }
    }

    pub fn needs_refresh(cred: &OAuthCredential, now: i64) -> bool {
        cred.expires <= now + REFRESH_WINDOW_MS
    }

    /// Ensures `row` has a fresh access token, refreshing if expired or if `force` is true.
    #[allow(clippy::too_many_arguments)]
    pub async fn ensure_fresh(
        &self,
        store: &Store,
        blocks: &BlockStore,
        http: &reqwest::Client,
        anthropic_api_base: &str,
        anthropic_oauth_base: &str,
        codex_auth_base: &str,
        row: &StoredCredential,
        force: bool,
    ) -> Result<StoredCredential> {
        self.ensure_fresh_with_options(
            store,
            blocks,
            http,
            anthropic_api_base,
            anthropic_oauth_base,
            codex_auth_base,
            row,
            force,
            false,
        )
        .await
    }

    /// Ensures `row` has a fresh access token. When `advisory` is true (e.g., background usage
    /// probes), definitive refresh failures mark a transient auth block instead of permanently
    /// disabling the credential.
    #[allow(clippy::too_many_arguments)]
    pub async fn ensure_fresh_with_options(
        &self,
        store: &Store,
        blocks: &BlockStore,
        http: &reqwest::Client,
        anthropic_api_base: &str,
        anthropic_oauth_base: &str,
        codex_auth_base: &str,
        row: &StoredCredential,
        force: bool,
        advisory: bool,
    ) -> Result<StoredCredential> {
        let now = now_ms();
        if !force && !Self::needs_refresh(&row.cred, now) {
            return Ok(row.clone());
        }

        let lock = self
            .locks
            .entry(row.id)
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone();
        let guard = lock.lock_owned().await;

        // Re-read after acquiring single-flight lock: another task may have refreshed it already.
        let latest = store.get(row.id).await?.ok_or_else(|| {
            AuthError::credential_not_found(format!("credential {} was removed", row.id))
        })?;
        if latest.disabled_cause.is_some() {
            return Err(AuthError::oauth(format!(
                "credential {} is disabled",
                row.id
            )));
        }
        let now = now_ms();
        if (!force && !Self::needs_refresh(&latest.cred, now))
            || (force
                && latest.cred.access != row.cred.access
                && !Self::needs_refresh(&latest.cred, now))
        {
            return Ok(latest);
        }

        // The exchange spends a single-use refresh token. It runs on a task of its own, so a
        // caller that goes away meanwhile (a canceled call, a timeout) cannot lose the new one.
        let exchange = Exchange {
            store: store.clone(),
            blocks: *blocks,
            http: http.clone(),
            anthropic_api_base: anthropic_api_base.to_owned(),
            anthropic_oauth_base: anthropic_oauth_base.to_owned(),
            codex_auth_base: codex_auth_base.to_owned(),
            owner: self.owner.clone(),
            force,
            advisory,
        };
        let row = row.clone();
        tokio::spawn(async move {
            let _guard = guard;
            exchange.run(&row, latest).await
        })
        .await
        .map_err(|e| AuthError::message(format!("credential refresh died: {e}")))?
    }
}

/// One token exchange: everything it needs, so it can outlive the call that started it.
struct Exchange {
    store: Store,
    blocks: BlockStore,
    http: reqwest::Client,
    anthropic_api_base: String,
    anthropic_oauth_base: String,
    codex_auth_base: String,
    owner: String,
    force: bool,
    advisory: bool,
}

impl Exchange {
    /// Refreshes `latest`, the stored state of `row`, unless another process does so first.
    async fn run(
        &self,
        row: &StoredCredential,
        latest: StoredCredential,
    ) -> Result<StoredCredential> {
        let Self {
            store,
            blocks,
            http,
            anthropic_api_base,
            anthropic_oauth_base,
            codex_auth_base,
            force,
            advisory,
            ..
        } = self;
        let (force, advisory) = (*force, *advisory);
        let now = now_ms();
        // Cross-process lease acquisition: never execute a token exchange without holding the lease.
        let (mut acquired, mut taken_over) = store
            .lease_acquire_with_takeover(row.id, &self.owner, LEASE_TTL_MS, now)
            .await?;
        if !acquired {
            let mut waited = 0u64;
            while waited < LEASE_POLL_MAX_MS {
                tokio::time::sleep(Duration::from_millis(LEASE_POLL_INTERVAL_MS)).await;
                waited += LEASE_POLL_INTERVAL_MS;
                if let Some(updated) = store.get(row.id).await? {
                    if updated.disabled_cause.is_some() {
                        return Err(AuthError::oauth(format!(
                            "credential {} is disabled",
                            row.id
                        )));
                    }
                    if updated.cred.access != latest.cred.access
                        && !Refresher::needs_refresh(&updated.cred, now_ms())
                    {
                        return Ok(updated);
                    }
                }
                let (acq, stole) = store
                    .lease_acquire_with_takeover(row.id, &self.owner, LEASE_TTL_MS, now_ms())
                    .await?;
                if acq {
                    acquired = true;
                    taken_over = stole;
                    break;
                }
            }
            if !acquired {
                if let Some(updated) = store.get(row.id).await? {
                    if updated.disabled_cause.is_some() {
                        return Err(AuthError::oauth(format!(
                            "credential {} is disabled",
                            row.id
                        )));
                    }
                    if (!force || updated.cred.access != latest.cred.access)
                        && !Refresher::needs_refresh(&updated.cred, now_ms())
                    {
                        return Ok(updated);
                    }
                }
                return Err(AuthError::oauth(format!(
                    "timeout waiting for refresh lease on credential {}",
                    row.id
                )));
            }
        }

        // Guard releases the lease AFTER DB persistence (or on drop/cancellation).
        let lease_guard = LeaseGuard {
            store: store.clone(),
            credential_id: row.id,
            owner: self.owner.clone(),
            released: false,
        };

        let result = async {
            // Re-check DB after acquiring the lease in case the previous lease holder just committed.
            let latest = store.get(row.id).await?.ok_or_else(|| {
                AuthError::credential_not_found(format!("credential {} was removed", row.id))
            })?;
            if latest.disabled_cause.is_some() {
                return Err(AuthError::oauth(format!(
                    "credential {} is disabled",
                    row.id
                )));
            }
            let now = now_ms();
            if (!force && !Refresher::needs_refresh(&latest.cred, now))
                || (force
                    && latest.cred.access != row.cred.access
                    && !Refresher::needs_refresh(&latest.cred, now))
            {
                return Ok(latest);
            }

            // Renew lease mid-flight if the HTTP request takes >5s.
            let refresh_res = {
                let http_fut = async {
                    match latest.provider {
                        AuthProvider::Anthropic => {
                            oauth::anthropic::refresh(
                                http,
                                anthropic_api_base,
                                anthropic_oauth_base,
                                &latest.cred,
                            )
                            .await
                        }
                        AuthProvider::OpenAiCodex => {
                            oauth::codex::refresh(http, codex_auth_base, &latest.cred).await
                        }
                    }
                };
                let renew_fut = async {
                    let mut ticker = tokio::time::interval(Duration::from_secs(5));
                    ticker.tick().await;
                    loop {
                        ticker.tick().await;
                        store
                            .lease_renew(row.id, &self.owner, LEASE_TTL_MS, now_ms())
                            .await;
                    }
                };
                tokio::select! {
                    res = http_fut => res,
                    () = renew_fut => unreachable!(),
                }
            };

            match refresh_res {
                Ok(new_cred) => {
                    let swapped = self.store_rotated(&latest, &new_cred).await?;
                    if swapped {
                        blocks.clear_auth(store, latest.id, latest.provider).await;
                    } else if let Some(fresh) = store.get(latest.id).await? {
                        if fresh.disabled_cause.is_some() {
                            return Err(AuthError::oauth(format!(
                                "credential {} is disabled",
                                latest.id
                            )));
                        }
                        return Ok(fresh);
                    }
                    let mut updated = latest;
                    updated.cred = new_cred;
                    Ok(updated)
                }
                Err(err) => {
                    match classify_auth_error(&err) {
                        RefreshFailureKind::Definitive if !advisory && !taken_over => {
                            let _ = store
                                .try_disable_if_matches_fenced(
                                    latest.id,
                                    &latest.cred.access,
                                    &format!("refresh: {err}"),
                                    Some(&self.owner),
                                )
                                .await;
                        }
                        RefreshFailureKind::Definitive | RefreshFailureKind::Transient => {
                            blocks
                                .mark(
                                    store,
                                    latest.id,
                                    latest.provider,
                                    SCOPE_AUTH,
                                    now_ms() + TRANSIENT_AUTH_BLOCK_MS,
                                )
                                .await;
                        }
                        RefreshFailureKind::Other => {}
                    }
                    Err(err)
                }
            }
        }
        .await;

        lease_guard.release().await;
        result
    }

    /// Replaces `old` with the credential it was exchanged for, unless another one replaced it
    /// already. The old refresh token is spent and the new one is nowhere else, so neither a
    /// lease lost meanwhile nor a database that fails for a moment may drop it.
    async fn store_rotated(&self, old: &StoredCredential, new: &OAuthCredential) -> Result<bool> {
        let give_up = Instant::now() + STORE_ROTATED_FOR;
        let mut delay = Duration::from_millis(100);
        loop {
            match self
                .store
                .update_if_matches(old.id, &old.cred.access, new)
                .await
            {
                Err(err) if Instant::now() < give_up => {
                    tracing::warn!(id = old.id, %err, "storing a refreshed credential failed, trying again");
                    tokio::time::sleep(delay).await;
                    delay = (delay * 2).min(Duration::from_secs(5));
                }
                res => return res,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(msg: &str) -> RefreshFailureKind {
        classify_refresh_error(msg)
    }

    #[test]
    fn account_on_hold_wins_over_definitive() {
        assert_eq!(
            kind("invalid_grant account_on_hold"),
            RefreshFailureKind::Transient
        );
    }

    #[test]
    fn definitive_patterns() {
        for msg in [
            "HTTP 400: invalid_grant",
            "invalid_token",
            "unauthorized_client",
            "token revoked",
            "refresh_token has expired",
            "Refresh token expired",
        ] {
            assert_eq!(kind(msg), RefreshFailureKind::Definitive, "{msg}");
        }
        assert_eq!(kind("revoked_x"), RefreshFailureKind::Other);
    }

    #[test]
    fn transient_patterns() {
        for msg in [
            "timeout",
            "ECONNRESET",
            "HTTP 429: x",
            "HTTP 503",
            "HTTP 408",
            "too many requests",
            "rate limit",
            "temporarily unavailable",
        ] {
            assert_eq!(kind(msg), RefreshFailureKind::Transient, "{msg}");
        }
    }

    #[test]
    fn definitive_beats_transient_but_401_loses_to_transient() {
        assert_eq!(
            kind("invalid_grant timeout"),
            RefreshFailureKind::Definitive
        );
        assert_eq!(
            kind("HTTP 401: unauthorized"),
            RefreshFailureKind::Definitive
        );
        assert_eq!(
            kind("HTTP 401 network error"),
            RefreshFailureKind::Transient
        );
    }

    #[test]
    fn other_when_unrecognised() {
        assert_eq!(kind("HTTP 400: bad request"), RefreshFailureKind::Other);
        assert_eq!(kind(""), RefreshFailureKind::Other);
        assert_eq!(kind("HTTP 4010"), RefreshFailureKind::Other);
    }

    #[test]
    fn needs_refresh_boundary() {
        let now = 1_000_000;
        let cred = |expires| OAuthCredential {
            expires,
            ..Default::default()
        };
        assert!(Refresher::needs_refresh(&cred(now + 60_000), now));
        assert!(!Refresher::needs_refresh(&cred(now + 60_001), now));
        assert!(Refresher::needs_refresh(&cred(0), now));
    }
}
