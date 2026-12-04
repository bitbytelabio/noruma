//! Async SQLx-backed multi-account credential, block, refresh-lease, and cache store.
//!
//! Supports both SQLite (default standalone backend, auto-migrating legacy `cache` tables to
//! `auth_cache`) and PostgreSQL (compatible with Fujin's PostgreSQL 16 deployment, with optional
//! schema isolation and shared `PgPool` embedding).

#[cfg(not(any(feature = "sqlite", feature = "postgres")))]
compile_error!(
    "noruma-auth requires at least one database backend feature: `sqlite` or `postgres`"
);

#[cfg(feature = "postgres")]
mod postgres;
#[cfg(feature = "sqlite")]
mod sqlite;

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use noruma_llm::ProviderFormat;
use serde::{Deserialize, Serialize};

use crate::config::{DatabaseConfig, DbBackend, ResolvedDatabase};
use crate::error::{AuthError, Result};

/// Supported OAuth providers managed by [`crate::Pool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AuthProvider {
    /// Anthropic (Claude Pro/Max / Claude Code).
    #[serde(rename = "anthropic")]
    Anthropic,
    /// OpenAI Codex (ChatGPT Plus/Pro).
    #[serde(rename = "openai-codex")]
    OpenAiCodex,
}

impl AuthProvider {
    /// Canonical database and wire identifier (`"anthropic"` or `"openai-codex"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAiCodex => "openai-codex",
        }
    }

    /// Corresponding [`ProviderFormat`] for building an LLM provider.
    #[must_use]
    pub const fn to_llm_format(self) -> ProviderFormat {
        match self {
            Self::Anthropic => ProviderFormat::Anthropic,
            Self::OpenAiCodex => ProviderFormat::OpenAiCodex,
        }
    }

    /// Converts a [`ProviderFormat`] into an [`AuthProvider`] if it is OAuth-backed.
    #[must_use]
    pub const fn from_llm_format(format: ProviderFormat) -> Option<Self> {
        match format {
            ProviderFormat::Anthropic => Some(Self::Anthropic),
            ProviderFormat::OpenAiCodex => Some(Self::OpenAiCodex),
            _ => None,
        }
    }
}

impl fmt::Display for AuthProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AuthProvider {
    type Err = AuthError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim() {
            "anthropic" => Ok(Self::Anthropic),
            "openai-codex" => Ok(Self::OpenAiCodex),
            other => Err(AuthError::UnknownProvider(other.to_owned())),
        }
    }
}

/// OAuth credential payload stored as camelCase JSON in `auth_credentials.data`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct OAuthCredential {
    pub access: String,
    pub refresh: String,
    /// Expiry timestamp in milliseconds since Unix epoch.
    pub expires: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub account_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub org_name: Option<String>,
}

/// Stored row from `auth_credentials`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredCredential {
    pub id: i64,
    pub provider: AuthProvider,
    pub credential_type: String,
    pub cred: OAuthCredential,
    pub disabled_cause: Option<String>,
    pub identity_key: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

/// Public account summary (redacted of tokens).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Account {
    pub id: i64,
    pub provider: AuthProvider,
    pub identity_key: String,
    pub email: Option<String>,
    pub account_id: Option<String>,
    pub org_id: Option<String>,
    pub org_name: Option<String>,
    pub expires: i64,
    pub disabled_cause: Option<String>,
}

impl From<&StoredCredential> for Account {
    fn from(s: &StoredCredential) -> Self {
        Account {
            id: s.id,
            provider: s.provider,
            identity_key: s
                .identity_key
                .clone()
                .or_else(|| compute_identity_key(&s.cred))
                .unwrap_or_else(|| format!("id:{}", s.id)),
            email: s.cred.email.clone(),
            account_id: s.cred.account_id.clone(),
            org_id: s.cred.org_id.clone(),
            org_name: s.cred.org_name.clone(),
            expires: s.cred.expires,
            disabled_cause: s.disabled_cause.clone(),
        }
    }
}

/// Persisted block row from `auth_credential_blocks`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredBlock {
    pub credential_id: i64,
    pub provider_key: String,
    pub block_scope: String,
    pub blocked_until_ms: i64,
    pub updated_at: i64,
}

/// Computes the org-scoped identity key for an OAuth credential.
///
/// Base is `email:<lower>` if present, else `account:<id>`. If `org_id` is non-empty,
/// appends `|org:<org_id>`.
pub fn compute_identity_key(cred: &OAuthCredential) -> Option<String> {
    let base = cred
        .email
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|e| format!("email:{}", e.to_lowercase()))
        .or_else(|| {
            cred.account_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|a| format!("account:{a}"))
        });
    let org = cred
        .org_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match (base, org) {
        (Some(b), Some(o)) => Some(format!("{b}|org:{o}")),
        (Some(b), None) => Some(b),
        (None, Some(o)) => Some(format!("org:{o}")),
        (None, None) => None,
    }
}

pub(crate) fn identity_base(key: &str) -> &str {
    key.split_once("|org:").map_or(key, |(b, _)| b)
}

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

pub fn now_secs() -> i64 {
    now_ms() / 1000
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_cred_row(
    id: i64,
    provider: &str,
    credential_type: String,
    data: &str,
    disabled_cause: Option<String>,
    identity_key: Option<String>,
    created_at: i64,
    updated_at: i64,
) -> Option<StoredCredential> {
    let provider = provider.parse::<AuthProvider>().ok()?;
    let cred = serde_json::from_str::<OAuthCredential>(data).ok()?;
    Some(StoredCredential {
        id,
        provider,
        credential_type,
        cred,
        disabled_cause,
        identity_key,
        created_at,
        updated_at,
    })
}

#[derive(Clone)]
enum DbPool {
    #[cfg(feature = "sqlite")]
    Sqlite(sqlite::SqliteStore),
    #[cfg(feature = "postgres")]
    Postgres(postgres::PgStore),
}

/// Async, cheaply cloneable SQLx credential store supporting SQLite and PostgreSQL.
#[derive(Clone)]
pub struct Store {
    backend: DbBackend,
    pool: DbPool,
    db_path: Option<PathBuf>,
    display_target: String,
    last_change_revision: Arc<AtomicI64>,
}

impl Store {
    /// Opens or creates the default SQLite store at `$home/auth.db`.
    pub async fn open(home: &Path) -> Result<Store> {
        Self::connect(&DatabaseConfig::sqlite_in_home(home), home).await
    }

    /// Connects a store using [`DatabaseConfig`], resolving relative SQLite paths against `home`.
    pub async fn connect(cfg: &DatabaseConfig, home: &Path) -> Result<Store> {
        match cfg.resolve(home)? {
            ResolvedDatabase::Sqlite {
                path,
                url,
                max_connections,
                acquire_timeout,
                auto_migrate,
            } => {
                #[cfg(feature = "sqlite")]
                {
                    let (inner, db_path, display_target) = sqlite::SqliteStore::connect(
                        path.as_deref(),
                        url.as_deref(),
                        max_connections,
                        acquire_timeout,
                        auto_migrate,
                    )
                    .await?;
                    let rev = inner.read_change_revision().await.unwrap_or(0);
                    Ok(Store {
                        backend: DbBackend::Sqlite,
                        pool: DbPool::Sqlite(inner),
                        db_path,
                        display_target,
                        last_change_revision: Arc::new(AtomicI64::new(rev)),
                    })
                }
                #[cfg(not(feature = "sqlite"))]
                {
                    let _ = (path, url, max_connections, acquire_timeout, auto_migrate);
                    Err(AuthError::invalid_config(
                        "sqlite backend requested, but `noruma-auth` was compiled without the `sqlite` feature",
                    ))
                }
            }
            ResolvedDatabase::Postgres {
                dsn,
                redacted_dsn,
                schema,
                max_connections,
                acquire_timeout,
                auto_migrate,
            } => {
                #[cfg(feature = "postgres")]
                {
                    let inner = postgres::PgStore::connect(
                        &dsn,
                        &schema,
                        max_connections,
                        acquire_timeout,
                        auto_migrate,
                    )
                    .await?;
                    let rev = inner.read_change_revision().await.unwrap_or(0);
                    let display_target = if schema == crate::config::DEFAULT_POSTGRES_SCHEMA {
                        redacted_dsn
                    } else {
                        format!("{redacted_dsn} (schema={schema})")
                    };
                    Ok(Store {
                        backend: DbBackend::Postgres,
                        pool: DbPool::Postgres(inner),
                        db_path: None,
                        display_target,
                        last_change_revision: Arc::new(AtomicI64::new(rev)),
                    })
                }
                #[cfg(not(feature = "postgres"))]
                {
                    let _ = (
                        dsn,
                        redacted_dsn,
                        schema,
                        max_connections,
                        acquire_timeout,
                        auto_migrate,
                    );
                    Err(AuthError::invalid_config(
                        "postgres backend requested, but `noruma-auth` was compiled without the `postgres` feature",
                    ))
                }
            }
        }
    }

    /// Wraps an existing [`sqlx::SqlitePool`] into a [`Store`].
    #[cfg(feature = "sqlite")]
    pub async fn from_sqlite_pool(
        pool: sqlx::SqlitePool,
        path: Option<PathBuf>,
        auto_migrate: bool,
    ) -> Result<Store> {
        let inner = sqlite::SqliteStore::from_pool(pool, auto_migrate).await?;
        let rev = inner.read_change_revision().await.unwrap_or(0);
        let display_target = path.as_ref().map_or_else(
            || "sqlite (shared pool)".to_owned(),
            |p| p.display().to_string(),
        );
        Ok(Store {
            backend: DbBackend::Sqlite,
            pool: DbPool::Sqlite(inner),
            db_path: path,
            display_target,
            last_change_revision: Arc::new(AtomicI64::new(rev)),
        })
    }

    /// Wraps an existing [`sqlx::PgPool`] (e.g. shared from Fujin) into a [`Store`].
    ///
    /// Never modifies `search_path` on the shared pool; all queries qualify tables with `schema`
    /// (default `"public"`).
    #[cfg(feature = "postgres")]
    pub async fn from_pg_pool(
        pool: sqlx::PgPool,
        schema: Option<&str>,
        auto_migrate: bool,
    ) -> Result<Store> {
        let schema = match schema.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => crate::config::validate_pg_schema(s)?,
            None => crate::config::DEFAULT_POSTGRES_SCHEMA.to_owned(),
        };
        let inner = postgres::PgStore::from_pool(pool, &schema, auto_migrate).await?;
        let rev = inner.read_change_revision().await.unwrap_or(0);
        let display_target = format!("postgres (shared pool, schema={schema})");
        Ok(Store {
            backend: DbBackend::Postgres,
            pool: DbPool::Postgres(inner),
            db_path: None,
            display_target,
            last_change_revision: Arc::new(AtomicI64::new(rev)),
        })
    }

    /// Active database backend engine (`sqlite` or `postgres`).
    #[must_use]
    pub fn backend(&self) -> DbBackend {
        self.backend
    }

    /// Filesystem path of the SQLite database, or `None` for PostgreSQL / in-memory SQLite.
    #[must_use]
    pub fn db_path(&self) -> Option<&Path> {
        self.db_path.as_deref()
    }

    /// Log-safe display target (SQLite path or redacted PostgreSQL DSN).
    #[must_use]
    pub fn display_target(&self) -> &str {
        &self.display_target
    }

    async fn read_change_revision(&self) -> Option<i64> {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.read_change_revision().await,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.read_change_revision().await,
        }
    }

    async fn sync_local_revision(&self) {
        if let Some(rev) = self.read_change_revision().await {
            self.last_change_revision.store(rev, Ordering::Release);
        }
    }

    /// Checks whether another process modified credentials or blocks since last check.
    pub async fn poll_external_changes(&self) -> bool {
        let Some(rev) = self.read_change_revision().await else {
            return false;
        };
        let prev = self.last_change_revision.swap(rev, Ordering::AcqRel);
        rev != prev
    }

    /// Lists all credentials for `provider` (including disabled rows).
    pub async fn list(&self, provider: AuthProvider) -> Result<Vec<StoredCredential>> {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.list(provider).await,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.list(provider).await,
        }
    }

    /// Lists all credentials across all providers.
    pub async fn list_all(&self) -> Result<Vec<StoredCredential>> {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.list_all().await,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.list_all().await,
        }
    }

    /// Fetches one credential row by id.
    pub async fn get(&self, id: i64) -> Result<Option<StoredCredential>> {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.get(id).await,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.get(id).await,
        }
    }

    /// Upserts an OAuth credential; replaces an existing row with matching `(provider, identity_key)`
    /// (or upgrades a pre-org row whose bare identity key matches the new key's base).
    pub async fn upsert(&self, provider: AuthProvider, cred: &OAuthCredential) -> Result<i64> {
        let id = match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.upsert(provider, cred).await?,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.upsert(provider, cred).await?,
        };
        self.sync_local_revision().await;
        Ok(id)
    }

    /// Compare-and-swap update: updates active row `id` only if `disabled_cause IS NULL` and its
    /// current `access` matches `expected_access`.
    pub async fn update_if_matches(
        &self,
        id: i64,
        expected_access: &str,
        new_cred: &OAuthCredential,
    ) -> Result<bool> {
        self.update_if_matches_fenced(id, expected_access, new_cred, None)
            .await
    }

    /// Compare-and-swap update fenced by an optional refresh lease `lease_owner`.
    pub async fn update_if_matches_fenced(
        &self,
        id: i64,
        expected_access: &str,
        new_cred: &OAuthCredential,
        lease_owner: Option<&str>,
    ) -> Result<bool> {
        let updated = match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => {
                s.update_if_matches(id, expected_access, new_cred, lease_owner)
                    .await?
            }
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => {
                p.update_if_matches(id, expected_access, new_cred, lease_owner)
                    .await?
            }
        };
        if updated {
            self.sync_local_revision().await;
        }
        Ok(updated)
    }

    /// Compare-and-swap disable: disables row `id` only if its current `access` still matches
    /// `expected_access`, so a stale refresh failure never disables a concurrently rotated token.
    pub async fn try_disable_if_matches(
        &self,
        id: i64,
        expected_access: &str,
        cause: &str,
    ) -> Result<bool> {
        self.try_disable_if_matches_fenced(id, expected_access, cause, None)
            .await
    }

    /// Compare-and-swap disable fenced by an optional refresh lease `lease_owner`.
    pub async fn try_disable_if_matches_fenced(
        &self,
        id: i64,
        expected_access: &str,
        cause: &str,
        lease_owner: Option<&str>,
    ) -> Result<bool> {
        let disabled = match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => {
                s.try_disable_if_matches(id, expected_access, cause, lease_owner)
                    .await?
            }
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => {
                p.try_disable_if_matches(id, expected_access, cause, lease_owner)
                    .await?
            }
        };
        if disabled {
            self.sync_local_revision().await;
        }
        Ok(disabled)
    }

    /// Disables credential `id` with `cause`.
    pub async fn disable(&self, id: i64, cause: &str) -> Result<()> {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.disable(id, cause).await?,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.disable(id, cause).await?,
        }
        self.sync_local_revision().await;
        Ok(())
    }

    /// Deletes credential `id` and its blocks/leases.
    pub async fn remove(&self, id: i64) -> Result<bool> {
        let removed = match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.remove(id).await?,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.remove(id).await?,
        };
        if removed {
            self.sync_local_revision().await;
        }
        Ok(removed)
    }

    /// Removes a credential matching numeric id or `identity_key` (optionally scoped to `provider`).
    pub async fn remove_by_identity_or_id(
        &self,
        provider: Option<AuthProvider>,
        identity_or_id: &str,
    ) -> Result<bool> {
        let trimmed = identity_or_id.trim();
        let numeric = trimmed.trim_prefix("id:").parse::<i64>().ok();
        if let Some(id) = numeric {
            if let Some(p) = provider {
                if let Some(c) = self.get(id).await?
                    && c.provider == p
                {
                    return self.remove(id).await;
                }
                return Ok(false);
            }
            return self.remove(id).await;
        }
        let target = {
            let rows = match provider {
                Some(p) => self.list(p).await?,
                None => self.list_all().await?,
            };
            let mut keys = vec![trimmed.to_owned()];
            if !trimmed.contains(':') {
                keys.push(format!("email:{}", trimmed.to_lowercase()));
                keys.push(format!("account:{trimmed}"));
            }
            rows.into_iter()
                .find(|row| {
                    let eff = row
                        .identity_key
                        .clone()
                        .or_else(|| compute_identity_key(&row.cred))
                        .unwrap_or_else(|| format!("id:{}", row.id));
                    keys.iter().any(|key| {
                        eff == *key
                            || eff
                                .strip_prefix(key.as_str())
                                .is_some_and(|rest| rest.starts_with("|org:"))
                    })
                })
                .map(|row| row.id)
        };
        match target {
            Some(id) => self.remove(id).await,
            None => Ok(false),
        }
    }

    // ---------------------------------------------------------------- blocks

    pub async fn blocks_load(&self, provider_key: &str) -> Result<Vec<StoredBlock>> {
        let now = now_ms();
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.blocks_load(provider_key, now).await,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.blocks_load(provider_key, now).await,
        }
    }

    pub async fn blocks_upsert(
        &self,
        credential_id: i64,
        provider_key: &str,
        block_scope: &str,
        blocked_until_ms: i64,
    ) -> Result<()> {
        let now = now_secs();
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => {
                s.blocks_upsert(
                    credential_id,
                    provider_key,
                    block_scope,
                    blocked_until_ms,
                    now,
                )
                .await?
            }
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => {
                p.blocks_upsert(
                    credential_id,
                    provider_key,
                    block_scope,
                    blocked_until_ms,
                    now,
                )
                .await?
            }
        }
        self.sync_local_revision().await;
        Ok(())
    }

    pub async fn blocks_delete_scope(
        &self,
        credential_id: i64,
        provider_key: &str,
        block_scope: &str,
    ) -> Result<()> {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => {
                s.blocks_delete_scope(credential_id, provider_key, block_scope)
                    .await?
            }
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => {
                p.blocks_delete_scope(credential_id, provider_key, block_scope)
                    .await?
            }
        }
        self.sync_local_revision().await;
        Ok(())
    }

    pub async fn blocks_delete_for_credential(
        &self,
        credential_id: i64,
        provider_key: &str,
    ) -> Result<()> {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => {
                s.blocks_delete_for_credential(credential_id, provider_key)
                    .await?
            }
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => {
                p.blocks_delete_for_credential(credential_id, provider_key)
                    .await?
            }
        }
        self.sync_local_revision().await;
        Ok(())
    }

    pub async fn blocks_delete_expired(&self, now_ms: i64) -> Result<()> {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.blocks_delete_expired(now_ms).await?,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.blocks_delete_expired(now_ms).await?,
        }
        self.sync_local_revision().await;
        Ok(())
    }

    // ---------------------------------------------------------------- refresh leases

    pub async fn lease_acquire(
        &self,
        credential_id: i64,
        owner: &str,
        ttl_ms: i64,
        now_ms: i64,
    ) -> Result<bool> {
        Ok(self
            .lease_acquire_with_takeover(credential_id, owner, ttl_ms, now_ms)
            .await?
            .0)
    }

    /// Acquires the refresh lease and reports `(acquired, taken_over_from_other_owner)`.
    pub async fn lease_acquire_with_takeover(
        &self,
        credential_id: i64,
        owner: &str,
        ttl_ms: i64,
        now_ms: i64,
    ) -> Result<(bool, bool)> {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => {
                s.lease_acquire_with_takeover(credential_id, owner, ttl_ms, now_ms)
                    .await
            }
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => {
                p.lease_acquire_with_takeover(credential_id, owner, ttl_ms, now_ms)
                    .await
            }
        }
    }

    pub async fn lease_renew(&self, credential_id: i64, owner: &str, ttl_ms: i64, now_ms: i64) {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.lease_renew(credential_id, owner, ttl_ms, now_ms).await,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.lease_renew(credential_id, owner, ttl_ms, now_ms).await,
        }
    }

    pub async fn lease_release(&self, credential_id: i64, owner: &str) {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.lease_release(credential_id, owner).await,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.lease_release(credential_id, owner).await,
        }
    }

    // ---------------------------------------------------------------- cache

    pub async fn cache_get(&self, key: &str, now_ms: i64) -> Option<String> {
        self.cache_get_with_expiry(key, now_ms)
            .await
            .map(|(v, _)| v)
    }

    pub async fn cache_get_with_expiry(&self, key: &str, now_ms: i64) -> Option<(String, i64)> {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.cache_get_with_expiry(key, now_ms).await,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.cache_get_with_expiry(key, now_ms).await,
        }
    }

    pub async fn cache_set(&self, key: &str, value: &str, expires_at_ms: i64) {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.cache_set(key, value, expires_at_ms).await,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.cache_set(key, value, expires_at_ms).await,
        }
    }

    pub async fn cache_delete(&self, key: &str) {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.cache_delete(key).await,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.cache_delete(key).await,
        }
    }

    pub async fn cache_delete_expired(&self, now_ms: i64) {
        match &self.pool {
            #[cfg(feature = "sqlite")]
            DbPool::Sqlite(s) => s.cache_delete_expired(now_ms).await,
            #[cfg(feature = "postgres")]
            DbPool::Postgres(p) => p.cache_delete_expired(now_ms).await,
        }
    }

    // ---------------------------------------------------------------- omp import

    /// Imports non-disabled `anthropic` and `openai-codex` OAuth credentials from an omp SQLite DB.
    ///
    /// Works with both SQLite and PostgreSQL destination stores whenever the `sqlite` feature is
    /// enabled.
    pub async fn import_omp(&self, omp_db_path: &Path) -> Result<usize> {
        #[cfg(feature = "sqlite")]
        {
            let rows = sqlite::read_omp_credentials(omp_db_path).await?;
            let mut count = 0usize;
            for (provider, cred) in rows {
                self.upsert(provider, &cred).await?;
                count += 1;
            }
            Ok(count)
        }
        #[cfg(not(feature = "sqlite"))]
        {
            let _ = omp_db_path;
            Err(AuthError::invalid_config(
                "import_omp requires the `sqlite` feature of noruma-auth",
            ))
        }
    }
}
