//! SQLite SQLx backend implementation (WAL, `0700`/`0600` permissions, legacy `cache` migration).

use std::fs;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::str::FromStr as _;
use std::time::Duration;

use sqlx::sqlite::{
    SqliteConnectOptions, SqliteConnection, SqliteJournalMode, SqlitePool, SqlitePoolOptions,
    SqliteRow, SqliteSynchronous,
};
use sqlx::{Connection as _, Row as _};

use super::{
    OAuthCredential, StoredBlock, StoredCredential, compute_identity_key, identity_base, now_ms,
    now_secs, parse_cred_row,
};

const SQLITE_SCHEMA_SQL: &str = "
CREATE TABLE IF NOT EXISTS auth_schema_version (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL
);
INSERT OR IGNORE INTO auth_schema_version (id, version) VALUES (1, 2);
UPDATE auth_schema_version SET version = 2 WHERE id = 1 AND version < 2;

CREATE TABLE IF NOT EXISTS auth_credentials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    credential_type TEXT NOT NULL,
    data TEXT NOT NULL,
    disabled_cause TEXT DEFAULT NULL,
    identity_key TEXT DEFAULT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_auth_credentials_provider ON auth_credentials(provider);
CREATE INDEX IF NOT EXISTS idx_auth_credentials_identity ON auth_credentials(provider, identity_key);

CREATE TABLE IF NOT EXISTS auth_credential_blocks (
    credential_id INTEGER NOT NULL,
    provider_key TEXT NOT NULL,
    block_scope TEXT NOT NULL DEFAULT '',
    blocked_until_ms INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (credential_id, provider_key, block_scope)
);
CREATE INDEX IF NOT EXISTS idx_auth_credential_blocks_expires ON auth_credential_blocks(blocked_until_ms);

CREATE TABLE IF NOT EXISTS auth_credential_refresh_leases (
    credential_id INTEGER PRIMARY KEY,
    owner TEXT NOT NULL,
    expires_at_ms INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_auth_credential_refresh_leases_expires ON auth_credential_refresh_leases(expires_at_ms);

CREATE TABLE IF NOT EXISTS auth_change_revision (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    revision INTEGER NOT NULL
);
INSERT OR IGNORE INTO auth_change_revision (id, revision) VALUES (1, 0);

CREATE TRIGGER IF NOT EXISTS auth_change_revision_auth_credentials_insert
AFTER INSERT ON auth_credentials BEGIN
    UPDATE auth_change_revision SET revision = revision + 1 WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS auth_change_revision_auth_credentials_update
AFTER UPDATE ON auth_credentials BEGIN
    UPDATE auth_change_revision SET revision = revision + 1 WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS auth_change_revision_auth_credentials_delete
AFTER DELETE ON auth_credentials BEGIN
    UPDATE auth_change_revision SET revision = revision + 1 WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS auth_change_revision_auth_credential_blocks_insert
AFTER INSERT ON auth_credential_blocks BEGIN
    UPDATE auth_change_revision SET revision = revision + 1 WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS auth_change_revision_auth_credential_blocks_update
AFTER UPDATE ON auth_credential_blocks BEGIN
    UPDATE auth_change_revision SET revision = revision + 1 WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS auth_change_revision_auth_credential_blocks_delete
AFTER DELETE ON auth_credential_blocks BEGIN
    UPDATE auth_change_revision SET revision = revision + 1 WHERE id = 1;
END;

CREATE TABLE IF NOT EXISTS auth_cache (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    expires_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_auth_cache_expires ON auth_cache(expires_at);
";

#[derive(Clone)]
pub(crate) struct SqliteStore {
    pool: SqlitePool,
}

impl SqliteStore {
    pub(crate) async fn connect(
        path: Option<&Path>,
        url: Option<&str>,
        max_connections: u32,
        acquire_timeout: Duration,
        auto_migrate: bool,
    ) -> Result<(Self, Option<PathBuf>, String), String> {
        let mut opts = if let Some(raw_url) = url {
            SqliteConnectOptions::from_str(raw_url)
                .map_err(|e| format!("parse sqlite url {raw_url:?}: {e}"))?
        } else if let Some(p) = path {
            SqliteConnectOptions::new().filename(p)
        } else {
            SqliteConnectOptions::from_str("sqlite::memory:")
                .map_err(|e| format!("sqlite memory options: {e}"))?
        };

        if let Some(p) = path {
            prepare_sqlite_file(p)?;
        }

        opts = opts
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .synchronous(SqliteSynchronous::Normal)
            .busy_timeout(Duration::from_secs(5));

        let pool = SqlitePoolOptions::new()
            .max_connections(max_connections)
            .acquire_timeout(acquire_timeout)
            .connect_with(opts)
            .await
            .map_err(|e| {
                let target = path.map_or_else(
                    || url.unwrap_or("sqlite::memory:").to_owned(),
                    |p| p.display().to_string(),
                );
                format!("open sqlite {target}: {e}")
            })?;

        #[cfg(unix)]
        if let Some(p) = path {
            let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o600));
        }

        let store = Self::from_pool(pool, auto_migrate).await?;
        let display_target = path.map_or_else(
            || url.unwrap_or("sqlite::memory:").to_owned(),
            |p| p.display().to_string(),
        );
        Ok((store, path.map(Path::to_path_buf), display_target))
    }

    pub(crate) async fn from_pool(pool: SqlitePool, auto_migrate: bool) -> Result<Self, String> {
        let store = SqliteStore { pool };
        if auto_migrate {
            store.init_schema().await?;
        }
        Ok(store)
    }

    async fn init_schema(&self) -> Result<(), String> {
        let mut conn = self
            .pool
            .acquire()
            .await
            .map_err(|e| format!("acquire sqlite conn for schema: {e}"))?;

        // Auto-migrate legacy `cache` table -> `auth_cache` on existing `~/.noruma/auth.db` files.
        let has_legacy_cache: Option<i64> = sqlx::query_scalar(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'cache'",
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(|e| format!("inspect legacy sqlite cache table: {e}"))?;

        let has_auth_cache: Option<i64> = sqlx::query_scalar(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'auth_cache'",
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(|e| format!("inspect sqlite auth_cache table: {e}"))?;

        if has_legacy_cache.is_some() && has_auth_cache.is_none() {
            sqlx::raw_sql(
                "ALTER TABLE cache RENAME TO auth_cache;
                 DROP INDEX IF EXISTS idx_cache_expires;",
            )
            .execute(&mut *conn)
            .await
            .map_err(|e| format!("migrate legacy sqlite cache table: {e}"))?;
        }

        sqlx::raw_sql(SQLITE_SCHEMA_SQL)
            .execute(&mut *conn)
            .await
            .map_err(|e| format!("init sqlite schema: {e}"))?;

        let now = now_ms();
        let _ = sqlx::query("DELETE FROM auth_credential_blocks WHERE blocked_until_ms <= ?1")
            .bind(now)
            .execute(&mut *conn)
            .await;
        let _ = sqlx::query("DELETE FROM auth_cache WHERE expires_at <= ?1")
            .bind(now)
            .execute(&mut *conn)
            .await;

        Ok(())
    }

    pub(crate) async fn read_change_revision(&self) -> Option<i64> {
        sqlx::query_scalar::<_, i64>("SELECT revision FROM auth_change_revision WHERE id = 1")
            .fetch_optional(&self.pool)
            .await
            .ok()
            .flatten()
    }

    pub(crate) async fn list(&self, provider: &str) -> Result<Vec<StoredCredential>, String> {
        let rows = sqlx::query(
            "SELECT id, provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at
             FROM auth_credentials
             WHERE provider = ?1
             ORDER BY id ASC",
        )
        .bind(provider)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("query list: {e}"))?;

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            if let Some(c) = map_cred_row(&row).map_err(|e| format!("read list row: {e}"))? {
                out.push(c);
            }
        }
        Ok(out)
    }

    pub(crate) async fn list_all(&self) -> Result<Vec<StoredCredential>, String> {
        let rows = sqlx::query(
            "SELECT id, provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at
             FROM auth_credentials
             ORDER BY provider ASC, id ASC",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("query list_all: {e}"))?;

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            if let Some(c) = map_cred_row(&row).map_err(|e| format!("read list_all row: {e}"))? {
                out.push(c);
            }
        }
        Ok(out)
    }

    pub(crate) async fn get(&self, id: i64) -> Result<Option<StoredCredential>, String> {
        let row = sqlx::query(
            "SELECT id, provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at
             FROM auth_credentials
             WHERE id = ?1",
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| format!("get credential {id}: {e}"))?;

        match row {
            Some(r) => map_cred_row(&r).map_err(|e| format!("read credential {id}: {e}")),
            None => Ok(None),
        }
    }

    pub(crate) async fn upsert(
        &self,
        provider: &str,
        cred: &OAuthCredential,
    ) -> Result<i64, String> {
        let id_key = compute_identity_key(cred);
        let data = serde_json::to_string(cred).map_err(|e| format!("serialize cred: {e}"))?;
        let now = now_secs();

        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| format!("begin upsert tx: {e}"))?;

        let existing: Option<i64> = if let Some(ref key) = id_key {
            let exact: Option<i64> = sqlx::query_scalar(
                "SELECT id FROM auth_credentials
                 WHERE provider = ?1 AND identity_key = ?2
                 ORDER BY CASE WHEN disabled_cause IS NULL THEN 0 ELSE 1 END ASC, id ASC
                 LIMIT 1",
            )
            .bind(provider)
            .bind(key)
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| format!("lookup identity_key: {e}"))?;

            if exact.is_some() {
                exact
            } else {
                let base = identity_base(key);
                if base != key {
                    sqlx::query_scalar(
                        "SELECT id FROM auth_credentials
                         WHERE provider = ?1 AND identity_key = ?2
                         ORDER BY CASE WHEN disabled_cause IS NULL THEN 0 ELSE 1 END ASC, id ASC
                         LIMIT 1",
                    )
                    .bind(provider)
                    .bind(base)
                    .fetch_optional(&mut *tx)
                    .await
                    .map_err(|e| format!("lookup pre-org identity_key: {e}"))?
                } else {
                    None
                }
            }
        } else {
            None
        };

        let id = if let Some(id) = existing {
            sqlx::query(
                "UPDATE auth_credentials
                 SET credential_type = 'oauth', data = ?1, identity_key = ?2, disabled_cause = NULL, updated_at = ?3
                 WHERE id = ?4",
            )
            .bind(&data)
            .bind(&id_key)
            .bind(now)
            .bind(id)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("update credential {id}: {e}"))?;
            id
        } else {
            sqlx::query_scalar(
                "INSERT INTO auth_credentials (provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at)
                 VALUES (?1, 'oauth', ?2, NULL, ?3, ?4, ?4)
                 RETURNING id",
            )
            .bind(provider)
            .bind(&data)
            .bind(&id_key)
            .bind(now)
            .fetch_one(&mut *tx)
            .await
            .map_err(|e| format!("insert credential: {e}"))?
        };

        tx.commit()
            .await
            .map_err(|e| format!("upsert commit: {e}"))?;
        Ok(id)
    }

    pub(crate) async fn update_if_matches(
        &self,
        id: i64,
        expected_access: &str,
        new_cred: &OAuthCredential,
        lease_owner: Option<&str>,
    ) -> Result<bool, String> {
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| format!("begin cas tx: {e}"))?;

        if let Some(owner) = lease_owner {
            let held: Option<String> = sqlx::query_scalar(
                "SELECT owner FROM auth_credential_refresh_leases WHERE credential_id = ?1",
            )
            .bind(id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| format!("cas lease check {id}: {e}"))?;
            if held.as_deref() != Some(owner) {
                return Ok(false);
            }
        }

        let row = sqlx::query("SELECT data, disabled_cause FROM auth_credentials WHERE id = ?1")
            .bind(id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| format!("cas read {id}: {e}"))?;

        let Some(row) = row else {
            return Ok(false);
        };
        let raw: String = row
            .try_get(0)
            .map_err(|e| format!("cas decode data: {e}"))?;
        let disabled_cause: Option<String> = row
            .try_get(1)
            .map_err(|e| format!("cas decode disabled_cause: {e}"))?;
        if disabled_cause.is_some() {
            return Ok(false);
        }
        let current: OAuthCredential =
            serde_json::from_str(&raw).map_err(|e| format!("cas parse {id}: {e}"))?;
        if current.access != expected_access {
            return Ok(false);
        }

        let new_data =
            serde_json::to_string(new_cred).map_err(|e| format!("cas serialize: {e}"))?;
        let id_key = compute_identity_key(new_cred);
        let now = now_secs();
        sqlx::query(
            "UPDATE auth_credentials
             SET data = ?1, identity_key = COALESCE(?2, identity_key), updated_at = ?3
             WHERE id = ?4 AND disabled_cause IS NULL",
        )
        .bind(&new_data)
        .bind(&id_key)
        .bind(now)
        .bind(id)
        .execute(&mut *tx)
        .await
        .map_err(|e| format!("cas update {id}: {e}"))?;

        tx.commit().await.map_err(|e| format!("cas commit: {e}"))?;
        Ok(true)
    }

    pub(crate) async fn try_disable_if_matches(
        &self,
        id: i64,
        expected_access: &str,
        cause: &str,
        lease_owner: Option<&str>,
    ) -> Result<bool, String> {
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| format!("begin cas disable tx: {e}"))?;

        if let Some(owner) = lease_owner {
            let held: Option<String> = sqlx::query_scalar(
                "SELECT owner FROM auth_credential_refresh_leases WHERE credential_id = ?1",
            )
            .bind(id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| format!("cas disable lease check {id}: {e}"))?;
            if held.as_deref() != Some(owner) {
                return Ok(false);
            }
        }

        let row = sqlx::query("SELECT data, disabled_cause FROM auth_credentials WHERE id = ?1")
            .bind(id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| format!("cas disable read {id}: {e}"))?;

        let Some(row) = row else {
            return Ok(false);
        };
        let raw: String = row
            .try_get(0)
            .map_err(|e| format!("cas disable decode data: {e}"))?;
        let disabled_cause: Option<String> = row
            .try_get(1)
            .map_err(|e| format!("cas disable decode disabled_cause: {e}"))?;
        if disabled_cause.is_some() {
            return Ok(false);
        }
        let Ok(current) = serde_json::from_str::<OAuthCredential>(&raw) else {
            return Ok(false);
        };
        if current.access != expected_access {
            return Ok(false);
        }

        sqlx::query(
            "UPDATE auth_credentials SET disabled_cause = ?1, updated_at = ?2 WHERE id = ?3",
        )
        .bind(cause)
        .bind(now_secs())
        .bind(id)
        .execute(&mut *tx)
        .await
        .map_err(|e| format!("cas disable {id}: {e}"))?;

        tx.commit()
            .await
            .map_err(|e| format!("cas disable commit: {e}"))?;
        Ok(true)
    }

    pub(crate) async fn disable(&self, id: i64, cause: &str) -> Result<(), String> {
        sqlx::query(
            "UPDATE auth_credentials SET disabled_cause = ?1, updated_at = ?2 WHERE id = ?3",
        )
        .bind(cause)
        .bind(now_secs())
        .bind(id)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("disable {id}: {e}"))?;
        Ok(())
    }

    pub(crate) async fn remove(&self, id: i64) -> Result<bool, String> {
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| format!("begin remove tx {id}: {e}"))?;
        let _ = sqlx::query("DELETE FROM auth_credential_blocks WHERE credential_id = ?1")
            .bind(id)
            .execute(&mut *tx)
            .await;
        let _ = sqlx::query("DELETE FROM auth_credential_refresh_leases WHERE credential_id = ?1")
            .bind(id)
            .execute(&mut *tx)
            .await;
        let res = sqlx::query("DELETE FROM auth_credentials WHERE id = ?1")
            .bind(id)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("remove {id}: {e}"))?;
        tx.commit()
            .await
            .map_err(|e| format!("remove commit: {e}"))?;
        Ok(res.rows_affected() > 0)
    }

    // ---------------------------------------------------------------- blocks

    pub(crate) async fn blocks_load(
        &self,
        provider_key: &str,
        now_ms: i64,
    ) -> Result<Vec<StoredBlock>, String> {
        let rows = sqlx::query(
            "SELECT credential_id, provider_key, block_scope, blocked_until_ms, updated_at
             FROM auth_credential_blocks
             WHERE provider_key = ?1 AND blocked_until_ms > ?2",
        )
        .bind(provider_key)
        .bind(now_ms)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("blocks_load query: {e}"))?;

        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            out.push(StoredBlock {
                credential_id: r
                    .try_get(0)
                    .map_err(|e| format!("blocks_load col 0: {e}"))?,
                provider_key: r
                    .try_get(1)
                    .map_err(|e| format!("blocks_load col 1: {e}"))?,
                block_scope: r
                    .try_get(2)
                    .map_err(|e| format!("blocks_load col 2: {e}"))?,
                blocked_until_ms: r
                    .try_get(3)
                    .map_err(|e| format!("blocks_load col 3: {e}"))?,
                updated_at: r
                    .try_get(4)
                    .map_err(|e| format!("blocks_load col 4: {e}"))?,
            });
        }
        Ok(out)
    }

    pub(crate) async fn blocks_upsert(
        &self,
        credential_id: i64,
        provider_key: &str,
        block_scope: &str,
        blocked_until_ms: i64,
        now_secs: i64,
    ) -> Result<(), String> {
        sqlx::query(
            "INSERT INTO auth_credential_blocks (credential_id, provider_key, block_scope, blocked_until_ms, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(credential_id, provider_key, block_scope)
             DO UPDATE SET blocked_until_ms = MAX(blocked_until_ms, excluded.blocked_until_ms), updated_at = excluded.updated_at",
        )
        .bind(credential_id)
        .bind(provider_key)
        .bind(block_scope)
        .bind(blocked_until_ms)
        .bind(now_secs)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("blocks_upsert: {e}"))?;
        Ok(())
    }

    pub(crate) async fn blocks_delete_scope(
        &self,
        credential_id: i64,
        provider_key: &str,
        block_scope: &str,
    ) -> Result<(), String> {
        sqlx::query(
            "DELETE FROM auth_credential_blocks
             WHERE credential_id = ?1 AND provider_key = ?2 AND block_scope = ?3",
        )
        .bind(credential_id)
        .bind(provider_key)
        .bind(block_scope)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("blocks_delete_scope: {e}"))?;
        Ok(())
    }

    pub(crate) async fn blocks_delete_for_credential(
        &self,
        credential_id: i64,
        provider_key: &str,
    ) -> Result<(), String> {
        sqlx::query(
            "DELETE FROM auth_credential_blocks
             WHERE credential_id = ?1 AND provider_key = ?2",
        )
        .bind(credential_id)
        .bind(provider_key)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("blocks_delete_for_credential: {e}"))?;
        Ok(())
    }

    pub(crate) async fn blocks_delete_expired(&self, now_ms: i64) -> Result<(), String> {
        sqlx::query("DELETE FROM auth_credential_blocks WHERE blocked_until_ms <= ?1")
            .bind(now_ms)
            .execute(&self.pool)
            .await
            .map_err(|e| format!("blocks_delete_expired: {e}"))?;
        Ok(())
    }

    // ---------------------------------------------------------------- refresh leases

    pub(crate) async fn lease_acquire_with_takeover(
        &self,
        credential_id: i64,
        owner: &str,
        ttl_ms: i64,
        now_ms: i64,
    ) -> Result<(bool, bool), String> {
        let exp = now_ms + ttl_ms;
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| format!("lease acquire begin: {e}"))?;
        let existing: Option<(String, i64)> = sqlx::query_as(
            "SELECT owner, expires_at_ms FROM auth_credential_refresh_leases WHERE credential_id = ?1",
        )
        .bind(credential_id)
        .fetch_optional(&mut *tx)
        .await
        .map_err(|e| format!("lease acquire read: {e}"))?;
        let taken_over = matches!(
            existing.as_ref(),
            Some((prev_owner, prev_exp)) if prev_owner != owner && *prev_exp <= now_ms
        );
        let res = sqlx::query(
            "INSERT INTO auth_credential_refresh_leases (credential_id, owner, expires_at_ms, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(credential_id) DO UPDATE
                 SET owner = excluded.owner,
                     expires_at_ms = excluded.expires_at_ms,
                     updated_at = excluded.updated_at
             WHERE auth_credential_refresh_leases.expires_at_ms <= ?5
                OR auth_credential_refresh_leases.owner = ?2",
        )
        .bind(credential_id)
        .bind(owner)
        .bind(exp)
        .bind(now_ms / 1000)
        .bind(now_ms)
        .execute(&mut *tx)
        .await
        .map_err(|e| format!("lease acquire: {e}"))?;
        tx.commit()
            .await
            .map_err(|e| format!("lease acquire commit: {e}"))?;
        let acquired = res.rows_affected() > 0;
        Ok((acquired, acquired && taken_over))
    }

    pub(crate) async fn lease_renew(
        &self,
        credential_id: i64,
        owner: &str,
        ttl_ms: i64,
        now_ms: i64,
    ) {
        let exp = now_ms + ttl_ms;
        let _ = sqlx::query(
            "UPDATE auth_credential_refresh_leases
             SET expires_at_ms = ?1, updated_at = ?2
             WHERE credential_id = ?3 AND owner = ?4",
        )
        .bind(exp)
        .bind(now_ms / 1000)
        .bind(credential_id)
        .bind(owner)
        .execute(&self.pool)
        .await;
    }

    pub(crate) async fn lease_release(&self, credential_id: i64, owner: &str) {
        let _ = sqlx::query(
            "DELETE FROM auth_credential_refresh_leases WHERE credential_id = ?1 AND owner = ?2",
        )
        .bind(credential_id)
        .bind(owner)
        .execute(&self.pool)
        .await;
    }

    // ---------------------------------------------------------------- cache

    pub(crate) async fn cache_get_with_expiry(
        &self,
        key: &str,
        now_ms: i64,
    ) -> Option<(String, i64)> {
        let row = sqlx::query("SELECT value, expires_at FROM auth_cache WHERE key = ?1")
            .bind(key)
            .fetch_optional(&self.pool)
            .await
            .ok()??;
        let val: String = row.try_get(0).ok()?;
        let exp: i64 = row.try_get(1).ok()?;
        (exp > now_ms).then_some((val, exp))
    }

    pub(crate) async fn cache_set(&self, key: &str, value: &str, expires_at_ms: i64) {
        let _ = sqlx::query(
            "INSERT INTO auth_cache (key, value, expires_at) VALUES (?1, ?2, ?3)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value, expires_at = excluded.expires_at",
        )
        .bind(key)
        .bind(value)
        .bind(expires_at_ms)
        .execute(&self.pool)
        .await;
    }

    pub(crate) async fn cache_delete(&self, key: &str) {
        let _ = sqlx::query("DELETE FROM auth_cache WHERE key = ?1")
            .bind(key)
            .execute(&self.pool)
            .await;
    }

    pub(crate) async fn cache_delete_expired(&self, now_ms: i64) {
        let _ = sqlx::query("DELETE FROM auth_cache WHERE expires_at <= ?1")
            .bind(now_ms)
            .execute(&self.pool)
            .await;
    }
}

fn prepare_sqlite_file(db_path: &Path) -> Result<(), String> {
    if let Some(parent) = db_path.parent()
        && !parent.as_os_str().is_empty()
    {
        #[cfg(unix)]
        {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(parent)
                .map_err(|e| format!("create auth home {}: {e}", parent.display()))?;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
        #[cfg(not(unix))]
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create auth home {}: {e}", parent.display()))?;
        }
    }
    if !db_path.exists() {
        #[cfg(unix)]
        {
            let _ = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(db_path);
        }
        #[cfg(not(unix))]
        {
            let _ = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(db_path);
        }
    }
    Ok(())
}

fn map_cred_row(r: &SqliteRow) -> Result<Option<StoredCredential>, sqlx::Error> {
    Ok(parse_cred_row(
        r.try_get(0)?,
        r.try_get(1)?,
        r.try_get(2)?,
        r.try_get(3)?,
        r.try_get(4)?,
        r.try_get(5)?,
        r.try_get(6)?,
        r.try_get(7)?,
    ))
}

/// Reads non-disabled `anthropic` and `openai-codex` OAuth rows from an omp SQLite database.
pub(crate) async fn read_omp_credentials(
    omp_db_path: &Path,
) -> Result<Vec<(String, OAuthCredential)>, String> {
    let opts = SqliteConnectOptions::new()
        .filename(omp_db_path)
        .read_only(true);
    let mut src = SqliteConnection::connect_with(&opts)
        .await
        .map_err(|e| format!("open {}: {e}", omp_db_path.display()))?;

    let has_table: Option<i64> = sqlx::query_scalar(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'auth_credentials'",
    )
    .fetch_optional(&mut src)
    .await
    .map_err(|e| format!("inspect {}: {e}", omp_db_path.display()))?;

    if has_table.is_none() {
        let _ = src.close().await;
        return Err(format!(
            "no auth_credentials table in {}",
            omp_db_path.display()
        ));
    }

    let col_rows = sqlx::query("PRAGMA table_info(auth_credentials)")
        .fetch_all(&mut src)
        .await
        .map_err(|e| format!("inspect columns: {e}"))?;
    let has_salt_col = col_rows
        .iter()
        .any(|r| r.try_get::<String, _>(1).is_ok_and(|c| c == "salt"));

    let query = if has_salt_col {
        "SELECT provider, data, salt FROM auth_credentials
         WHERE provider IN ('anthropic', 'openai-codex')
           AND credential_type = 'oauth'
           AND disabled_cause IS NULL"
    } else {
        "SELECT provider, data, NULL FROM auth_credentials
         WHERE provider IN ('anthropic', 'openai-codex')
           AND credential_type = 'oauth'
           AND disabled_cause IS NULL"
    };

    let rows = sqlx::query(query)
        .fetch_all(&mut src)
        .await
        .map_err(|e| format!("query {}: {e}", omp_db_path.display()))?;
    let _ = src.close().await;

    let mut out = Vec::new();
    let mut sealed = 0usize;
    for row in rows {
        let provider: String = row.try_get(0).map_err(|e| format!("row error: {e}"))?;
        let data: String = row.try_get(1).map_err(|e| format!("row error: {e}"))?;
        let salt: Option<String> = row.try_get(2).map_err(|e| format!("row error: {e}"))?;
        if salt.as_deref().is_some_and(|s| !s.is_empty()) {
            sealed += 1;
            continue;
        }
        let Ok(cred) = serde_json::from_str::<OAuthCredential>(&data) else {
            continue;
        };
        if cred.access.is_empty() {
            continue;
        }
        out.push((provider, cred));
    }
    if out.is_empty() && sealed > 0 {
        return Err(format!(
            "{} contains {sealed} vault-encrypted credential(s) (non-null salt) that cannot be imported directly; re-login with `noruma-auth-gateway login`",
            omp_db_path.display()
        ));
    }
    Ok(out)
}
