//! Single-flight, cross-process-leased OAuth token refresh with definitive/transient classification.

use std::sync::{Arc, LazyLock};
use std::time::Duration;

use dashmap::DashMap;
use regex::Regex;
use tokio::sync::Mutex;

use crate::blocks::BlockStore;
use crate::oauth;
use crate::store::{
    OAuthCredential, PROVIDER_ANTHROPIC, PROVIDER_OPENAI_CODEX, Store, StoredCredential, now_ms,
};

/// Refresh window: renew when `expires <= now + 60_000`.
pub const REFRESH_WINDOW_MS: i64 = 60_000;
const LEASE_TTL_MS: i64 = 15_000;
const LEASE_POLL_INTERVAL_MS: u64 = 50;
const LEASE_POLL_MAX_MS: u64 = 250;
const TRANSIENT_AUTH_BLOCK_MS: i64 = 5 * 60_000;

static DEFINITIVE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)invalid_grant|invalid_token|unauthorized_client|\brevoked\b|refresh[\s_]?token.*expired")
        .expect("static regex")
});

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
pub fn classify_refresh_error(msg: &str) -> RefreshFailureKind {
    if DEFINITIVE_RE.is_match(msg) {
        return RefreshFailureKind::Definitive;
    }
    if TRANSIENT_RE.is_match(msg) {
        return RefreshFailureKind::Transient;
    }
    if msg.contains("401") {
        return RefreshFailureKind::Definitive;
    }
    RefreshFailureKind::Other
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
        cred.expires > 0 && cred.expires <= now + REFRESH_WINDOW_MS
    }

    /// Ensures `row` has a fresh access token, refreshing if expired or if `force` is true.
    #[allow(clippy::too_many_arguments)]
    pub async fn ensure_fresh(
        &self,
        store: &Store,
        blocks: &BlockStore,
        http: &reqwest::Client,
        anthropic_oauth_base: &str,
        codex_auth_base: &str,
        row: &StoredCredential,
        force: bool,
    ) -> Result<StoredCredential, String> {
        let now = now_ms();
        if !force && !Self::needs_refresh(&row.cred, now) {
            return Ok(row.clone());
        }

        let lock = self
            .locks
            .entry(row.id)
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone();
        let _guard = lock.lock().await;

        // Re-read after acquiring single-flight lock: another task may have refreshed it already.
        let latest = store
            .get(row.id)?
            .ok_or_else(|| format!("credential {} was removed", row.id))?;
        if latest.disabled_cause.is_some() {
            return Err(format!("credential {} is disabled", row.id));
        }
        let now = now_ms();
        if (!force && !Self::needs_refresh(&latest.cred, now))
            || (force && latest.cred.access != row.cred.access && !Self::needs_refresh(&latest.cred, now))
        {
            return Ok(latest);
        }

        // Cross-process lease acquisition.
        let mut acquired = store.lease_acquire(row.id, &self.owner, LEASE_TTL_MS, now)?;
        if !acquired {
            let mut waited = 0u64;
            while waited < LEASE_POLL_MAX_MS {
                tokio::time::sleep(Duration::from_millis(LEASE_POLL_INTERVAL_MS)).await;
                waited += LEASE_POLL_INTERVAL_MS;
                if let Some(updated) = store.get(row.id)?
                    && updated.cred.access != latest.cred.access
                {
                    return Ok(updated);
                }
                if store.lease_acquire(row.id, &self.owner, LEASE_TTL_MS, now_ms())? {
                    acquired = true;
                    break;
                }
            }
            if !acquired
                && let Some(updated) = store.get(row.id)?
                && (!Self::needs_refresh(&updated.cred, now_ms())
                    || updated.cred.access != latest.cred.access)
            {
                return Ok(updated);
            }
        }

        let refresh_res = match latest.provider.as_str() {
            PROVIDER_ANTHROPIC => {
                oauth::anthropic::refresh(http, anthropic_oauth_base, &latest.cred).await
            }
            PROVIDER_OPENAI_CODEX => {
                oauth::codex::refresh(http, codex_auth_base, &latest.cred).await
            }
            other => Err(format!("unsupported provider for refresh: {other}")),
        };

        if acquired {
            store.lease_release(row.id, &self.owner);
        }

        match refresh_res {
            Ok(new_cred) => {
                let swapped =
                    store.update_if_matches(latest.id, &latest.cred.access, &new_cred)?;
                if !swapped
                    && let Some(fresh) = store.get(latest.id)?
                {
                    return Ok(fresh);
                }
                let mut updated = latest;
                updated.cred = new_cred;
                Ok(updated)
            }
            Err(err_msg) => {
                match classify_refresh_error(&err_msg) {
                    RefreshFailureKind::Definitive => {
                        let _ = store.disable(latest.id, &format!("refresh: {err_msg}"));
                    }
                    RefreshFailureKind::Transient => {
                        blocks.mark(
                            store,
                            latest.id,
                            &latest.provider,
                            "auth",
                            now_ms() + TRANSIENT_AUTH_BLOCK_MS,
                        );
                    }
                    RefreshFailureKind::Other => {}
                }
                Err(err_msg)
            }
        }
    }
}
