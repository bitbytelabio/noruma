//! PostgreSQL SQLx backend implementation compatible with Fujin's PostgreSQL 16 deployment.
//!
//! Every query qualifies table names explicitly with the validated `schema` (default `"public"`),
//! so embedding a shared [`PgPool`] from Fujin never mutates `search_path` on pooled connections.

use std::str::FromStr as _;
use std::time::Duration;

use sha2::{Digest as _, Sha256};
use sqlx::postgres::{PgConnectOptions, PgPool, PgPoolOptions, PgRow, PgSslMode};
use sqlx::{AssertSqlSafe, Row as _};

use crate::config::{DEFAULT_POSTGRES_SCHEMA, redact_dsn};
use crate::error::{AuthError, Result};
use crate::starts_with_ascii_ignore_case;

use super::{
    AuthProvider, OAuthCredential, StoredBlock, StoredCredential, compute_identity_key,
    identity_base, now_ms, now_secs, parse_cred_row,
};

/// Advisory lock key for `noruma-auth` PostgreSQL schema initialization.
/// Deliberately distinct from Fujin's `7_337_741_001` migration lock key.
const PG_SCHEMA_LOCK_KEY: i64 = 0x4E4F_5255_4D41_0001;

#[derive(Clone)]
pub(crate) struct PgStore {
    pool: PgPool,
    /// Validated PostgreSQL identifier (`^[a-zA-Z_][a-zA-Z0-9_]{0,62}$`).
    schema: String,
}

impl PgStore {
    pub(crate) async fn connect(
        dsn: &str,
        schema: &str,
        max_connections: u32,
        acquire_timeout: Duration,
        auto_migrate: bool,
    ) -> Result<Self> {
        let opts = parse_pg_connect_options(dsn)?;
        let pool = PgPoolOptions::new()
            .max_connections(max_connections)
            .acquire_timeout(acquire_timeout)
            .connect_with(opts)
            .await
            .map_err(|e| {
                AuthError::database(format!("connect postgres ({}): {e}", redact_dsn(dsn)))
            })?;
        Self::from_pool(pool, schema, auto_migrate).await
    }

    pub(crate) async fn from_pool(pool: PgPool, schema: &str, auto_migrate: bool) -> Result<Self> {
        let store = PgStore {
            pool,
            schema: schema.to_owned(),
        };
        if auto_migrate {
            store.init_schema().await?;
        }
        Ok(store)
    }

    fn q(&self, table: &str) -> String {
        format!("\"{}\".{table}", self.schema)
    }

    async fn init_schema(&self) -> Result<()> {
        let mut conn = self.pool.acquire().await?;

        sqlx::query("SELECT pg_advisory_lock($1)")
            .bind(PG_SCHEMA_LOCK_KEY)
            .execute(&mut *conn)
            .await?;

        let init_res = self.apply_schema_locked(&mut conn).await;

        let unlock_res = sqlx::query("SELECT pg_advisory_unlock($1)")
            .bind(PG_SCHEMA_LOCK_KEY)
            .execute(&mut *conn)
            .await;

        if let Err(unlock_err) = unlock_res {
            // Never return a connection still holding a session advisory lock to the pool.
            let _ = conn.detach();
            if init_res.is_ok() {
                return Err(AuthError::Sqlx(unlock_err));
            }
        }

        init_res
    }

    async fn apply_schema_locked(&self, conn: &mut sqlx::PgConnection) -> Result<()> {
        let s = &self.schema;
        let create_schema = if s != DEFAULT_POSTGRES_SCHEMA {
            format!("CREATE SCHEMA IF NOT EXISTS \"{s}\";\n")
        } else {
            String::new()
        };

        let ddl = format!(
            "{create_schema}\
CREATE TABLE IF NOT EXISTS \"{s}\".auth_schema_version (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL
);
INSERT INTO \"{s}\".auth_schema_version (id, version) VALUES (1, 2)
    ON CONFLICT (id) DO NOTHING;
UPDATE \"{s}\".auth_schema_version SET version = 2 WHERE id = 1 AND version < 2;

CREATE TABLE IF NOT EXISTS \"{s}\".auth_credentials (
    id BIGSERIAL PRIMARY KEY,
    provider TEXT NOT NULL,
    credential_type TEXT NOT NULL,
    data TEXT NOT NULL,
    disabled_cause TEXT DEFAULT NULL,
    identity_key TEXT DEFAULT NULL,
    created_at BIGINT NOT NULL,
    updated_at BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_auth_credentials_provider
    ON \"{s}\".auth_credentials(provider);
CREATE INDEX IF NOT EXISTS idx_auth_credentials_identity
    ON \"{s}\".auth_credentials(provider, identity_key);

CREATE TABLE IF NOT EXISTS \"{s}\".auth_credential_blocks (
    credential_id BIGINT NOT NULL,
    provider_key TEXT NOT NULL,
    block_scope TEXT NOT NULL DEFAULT '',
    blocked_until_ms BIGINT NOT NULL,
    updated_at BIGINT NOT NULL,
    PRIMARY KEY (credential_id, provider_key, block_scope)
);
CREATE INDEX IF NOT EXISTS idx_auth_credential_blocks_expires
    ON \"{s}\".auth_credential_blocks(blocked_until_ms);

CREATE TABLE IF NOT EXISTS \"{s}\".auth_credential_refresh_leases (
    credential_id BIGINT PRIMARY KEY,
    owner TEXT NOT NULL,
    expires_at_ms BIGINT NOT NULL,
    updated_at BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_auth_credential_refresh_leases_expires
    ON \"{s}\".auth_credential_refresh_leases(expires_at_ms);

CREATE TABLE IF NOT EXISTS \"{s}\".auth_change_revision (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    revision BIGINT NOT NULL
);
INSERT INTO \"{s}\".auth_change_revision (id, revision) VALUES (1, 0)
    ON CONFLICT (id) DO NOTHING;

CREATE OR REPLACE FUNCTION \"{s}\".auth_bump_change_revision() RETURNS trigger AS $$
BEGIN
    UPDATE \"{s}\".auth_change_revision SET revision = revision + 1 WHERE id = 1;
    RETURN NULL;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS auth_change_revision_auth_credentials_trg ON \"{s}\".auth_credentials;
CREATE TRIGGER auth_change_revision_auth_credentials_trg
AFTER INSERT OR UPDATE OR DELETE ON \"{s}\".auth_credentials
FOR EACH STATEMENT EXECUTE FUNCTION \"{s}\".auth_bump_change_revision();

DROP TRIGGER IF EXISTS auth_change_revision_auth_credential_blocks_trg ON \"{s}\".auth_credential_blocks;
CREATE TRIGGER auth_change_revision_auth_credential_blocks_trg
AFTER INSERT OR UPDATE OR DELETE ON \"{s}\".auth_credential_blocks
FOR EACH STATEMENT EXECUTE FUNCTION \"{s}\".auth_bump_change_revision();

CREATE TABLE IF NOT EXISTS \"{s}\".auth_cache (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    expires_at BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_auth_cache_expires
    ON \"{s}\".auth_cache(expires_at);
"
        );

        sqlx::raw_sql(AssertSqlSafe(ddl))
            .execute(&mut *conn)
            .await?;

        let now = now_ms();
        let blocks = self.q("auth_credential_blocks");
        let cache = self.q("auth_cache");
        let _ = sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {blocks} WHERE blocked_until_ms <= $1"
        )))
        .bind(now)
        .execute(&mut *conn)
        .await;
        let _ = sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {cache} WHERE expires_at <= $1"
        )))
        .bind(now)
        .execute(&mut *conn)
        .await;

        Ok(())
    }

    pub(crate) async fn read_change_revision(&self) -> Option<i64> {
        let tbl = self.q("auth_change_revision");
        sqlx::query_scalar::<_, i64>(AssertSqlSafe(format!(
            "SELECT revision FROM {tbl} WHERE id = 1"
        )))
        .fetch_optional(&self.pool)
        .await
        .ok()
        .flatten()
    }

    pub(crate) async fn list(&self, provider: AuthProvider) -> Result<Vec<StoredCredential>> {
        let tbl = self.q("auth_credentials");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at
             FROM {tbl}
             WHERE provider = $1
             ORDER BY id ASC"
        )))
        .bind(provider.as_str())
        .fetch_all(&self.pool)
        .await?;

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            if let Some(c) = map_cred_row(&row)? {
                out.push(c);
            }
        }
        Ok(out)
    }

    pub(crate) async fn list_all(&self) -> Result<Vec<StoredCredential>> {
        let tbl = self.q("auth_credentials");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at
             FROM {tbl}
             ORDER BY provider ASC, id ASC"
        )))
        .fetch_all(&self.pool)
        .await?;

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            if let Some(c) = map_cred_row(&row)? {
                out.push(c);
            }
        }
        Ok(out)
    }

    pub(crate) async fn get(&self, id: i64) -> Result<Option<StoredCredential>> {
        let tbl = self.q("auth_credentials");
        let row = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at
             FROM {tbl}
             WHERE id = $1"
        )))
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;

        match row {
            Some(r) => Ok(map_cred_row(&r)?),
            None => Ok(None),
        }
    }

    pub(crate) async fn upsert(
        &self,
        provider: AuthProvider,
        cred: &OAuthCredential,
    ) -> Result<i64> {
        let provider_str = provider.as_str();
        let tbl = self.q("auth_credentials");
        let id_key = compute_identity_key(cred);
        let data = serde_json::to_string(cred)?;
        let now = now_secs();

        let mut tx = self.pool.begin().await?;

        // Serialize concurrent upserts for the same (schema, provider, identity_base) across
        // processes so two logins cannot both observe "missing" and insert duplicate rows.
        if let Some(ref key) = id_key {
            let lock_key = upsert_lock_key(&self.schema, provider_str, identity_base(key));
            sqlx::query("SELECT pg_advisory_xact_lock($1)")
                .bind(lock_key)
                .execute(&mut *tx)
                .await?;
        }

        let existing: Option<i64> = if let Some(ref key) = id_key {
            let exact: Option<i64> = sqlx::query_scalar(AssertSqlSafe(format!(
                "SELECT id FROM {tbl}
                 WHERE provider = $1 AND identity_key = $2
                 ORDER BY CASE WHEN disabled_cause IS NULL THEN 0 ELSE 1 END ASC, id ASC
                 LIMIT 1
                 FOR UPDATE"
            )))
            .bind(provider_str)
            .bind(key)
            .fetch_optional(&mut *tx)
            .await?;

            if exact.is_some() {
                exact
            } else {
                let base = identity_base(key);
                if base != key {
                    sqlx::query_scalar(AssertSqlSafe(format!(
                        "SELECT id FROM {tbl}
                         WHERE provider = $1 AND identity_key = $2
                         ORDER BY CASE WHEN disabled_cause IS NULL THEN 0 ELSE 1 END ASC, id ASC
                         LIMIT 1
                         FOR UPDATE"
                    )))
                    .bind(provider_str)
                    .bind(base)
                    .fetch_optional(&mut *tx)
                    .await?
                } else {
                    None
                }
            }
        } else {
            None
        };

        let id = if let Some(id) = existing {
            sqlx::query(AssertSqlSafe(format!(
                "UPDATE {tbl}
                 SET credential_type = 'oauth', data = $1, identity_key = $2, disabled_cause = NULL, updated_at = $3
                 WHERE id = $4"
            )))
            .bind(&data)
            .bind(&id_key)
            .bind(now)
            .bind(id)
            .execute(&mut *tx)
            .await?;
            id
        } else {
            sqlx::query_scalar(AssertSqlSafe(format!(
                "INSERT INTO {tbl} (provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at)
                 VALUES ($1, 'oauth', $2, NULL, $3, $4, $4)
                 RETURNING id"
            )))
            .bind(provider_str)
            .bind(&data)
            .bind(&id_key)
            .bind(now)
            .fetch_one(&mut *tx)
            .await?
        };

        tx.commit().await?;
        Ok(id)
    }

    pub(crate) async fn update_if_matches(
        &self,
        id: i64,
        expected_access: &str,
        new_cred: &OAuthCredential,
        lease_owner: Option<&str>,
    ) -> Result<bool> {
        let tbl = self.q("auth_credentials");
        let lease_tbl = self.q("auth_credential_refresh_leases");
        let mut tx = self.pool.begin().await?;

        if let Some(owner) = lease_owner {
            let held: Option<String> = sqlx::query_scalar(AssertSqlSafe(format!(
                "SELECT owner FROM {lease_tbl} WHERE credential_id = $1 FOR UPDATE"
            )))
            .bind(id)
            .fetch_optional(&mut *tx)
            .await?;
            if held.as_deref() != Some(owner) {
                return Ok(false);
            }
        }

        let row = sqlx::query(AssertSqlSafe(format!(
            "SELECT data, disabled_cause FROM {tbl} WHERE id = $1 FOR UPDATE"
        )))
        .bind(id)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(row) = row else {
            return Ok(false);
        };
        let raw: String = row.try_get(0)?;
        let disabled_cause: Option<String> = row.try_get(1)?;
        if disabled_cause.is_some() {
            return Ok(false);
        }
        let current: OAuthCredential = serde_json::from_str(&raw)?;
        if current.access != expected_access {
            return Ok(false);
        }

        let new_data = serde_json::to_string(new_cred)?;
        let id_key = compute_identity_key(new_cred);
        let now = now_secs();
        sqlx::query(AssertSqlSafe(format!(
            "UPDATE {tbl}
             SET data = $1, identity_key = COALESCE($2, identity_key), updated_at = $3
             WHERE id = $4 AND disabled_cause IS NULL"
        )))
        .bind(&new_data)
        .bind(&id_key)
        .bind(now)
        .bind(id)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(true)
    }

    pub(crate) async fn try_disable_if_matches(
        &self,
        id: i64,
        expected_access: &str,
        cause: &str,
        lease_owner: Option<&str>,
    ) -> Result<bool> {
        let tbl = self.q("auth_credentials");
        let lease_tbl = self.q("auth_credential_refresh_leases");
        let mut tx = self.pool.begin().await?;

        if let Some(owner) = lease_owner {
            let held: Option<String> = sqlx::query_scalar(AssertSqlSafe(format!(
                "SELECT owner FROM {lease_tbl} WHERE credential_id = $1 FOR UPDATE"
            )))
            .bind(id)
            .fetch_optional(&mut *tx)
            .await?;
            if held.as_deref() != Some(owner) {
                return Ok(false);
            }
        }

        let row = sqlx::query(AssertSqlSafe(format!(
            "SELECT data, disabled_cause FROM {tbl} WHERE id = $1 FOR UPDATE"
        )))
        .bind(id)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(row) = row else {
            return Ok(false);
        };
        let raw: String = row.try_get(0)?;
        let disabled_cause: Option<String> = row.try_get(1)?;
        if disabled_cause.is_some() {
            return Ok(false);
        }
        let Ok(current) = serde_json::from_str::<OAuthCredential>(&raw) else {
            return Ok(false);
        };
        if current.access != expected_access {
            return Ok(false);
        }

        sqlx::query(AssertSqlSafe(format!(
            "UPDATE {tbl} SET disabled_cause = $1, updated_at = $2 WHERE id = $3"
        )))
        .bind(cause)
        .bind(now_secs())
        .bind(id)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(true)
    }

    pub(crate) async fn disable(&self, id: i64, cause: &str) -> Result<()> {
        let tbl = self.q("auth_credentials");
        sqlx::query(AssertSqlSafe(format!(
            "UPDATE {tbl} SET disabled_cause = $1, updated_at = $2 WHERE id = $3"
        )))
        .bind(cause)
        .bind(now_secs())
        .bind(id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub(crate) async fn remove(&self, id: i64) -> Result<bool> {
        let creds = self.q("auth_credentials");
        let blocks = self.q("auth_credential_blocks");
        let leases = self.q("auth_credential_refresh_leases");

        let mut tx = self.pool.begin().await?;
        let _ = sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {blocks} WHERE credential_id = $1"
        )))
        .bind(id)
        .execute(&mut *tx)
        .await;
        let _ = sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {leases} WHERE credential_id = $1"
        )))
        .bind(id)
        .execute(&mut *tx)
        .await;
        let res = sqlx::query(AssertSqlSafe(format!("DELETE FROM {creds} WHERE id = $1")))
            .bind(id)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(res.rows_affected() > 0)
    }

    // ---------------------------------------------------------------- blocks

    pub(crate) async fn blocks_load(
        &self,
        provider_key: &str,
        now_ms: i64,
    ) -> Result<Vec<StoredBlock>> {
        let tbl = self.q("auth_credential_blocks");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT credential_id, provider_key, block_scope, blocked_until_ms, updated_at
             FROM {tbl}
             WHERE provider_key = $1 AND blocked_until_ms > $2"
        )))
        .bind(provider_key)
        .bind(now_ms)
        .fetch_all(&self.pool)
        .await?;

        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            out.push(StoredBlock {
                credential_id: r.try_get(0)?,
                provider_key: r.try_get(1)?,
                block_scope: r.try_get(2)?,
                blocked_until_ms: r.try_get(3)?,
                updated_at: r.try_get(4)?,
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
    ) -> Result<()> {
        let tbl = self.q("auth_credential_blocks");
        sqlx::query(AssertSqlSafe(format!(
            "INSERT INTO {tbl} (credential_id, provider_key, block_scope, blocked_until_ms, updated_at)
             VALUES ($1, $2, $3, $4, $5)
             ON CONFLICT (credential_id, provider_key, block_scope)
             DO UPDATE SET
                 blocked_until_ms = GREATEST({tbl}.blocked_until_ms, EXCLUDED.blocked_until_ms),
                 updated_at = EXCLUDED.updated_at"
        )))
        .bind(credential_id)
        .bind(provider_key)
        .bind(block_scope)
        .bind(blocked_until_ms)
        .bind(now_secs)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub(crate) async fn blocks_delete_scope(
        &self,
        credential_id: i64,
        provider_key: &str,
        block_scope: &str,
    ) -> Result<()> {
        let tbl = self.q("auth_credential_blocks");
        sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {tbl}
             WHERE credential_id = $1 AND provider_key = $2 AND block_scope = $3"
        )))
        .bind(credential_id)
        .bind(provider_key)
        .bind(block_scope)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub(crate) async fn blocks_delete_for_credential(
        &self,
        credential_id: i64,
        provider_key: &str,
    ) -> Result<()> {
        let tbl = self.q("auth_credential_blocks");
        sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {tbl} WHERE credential_id = $1 AND provider_key = $2"
        )))
        .bind(credential_id)
        .bind(provider_key)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub(crate) async fn blocks_delete_expired(&self, now_ms: i64) -> Result<()> {
        let tbl = self.q("auth_credential_blocks");
        sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {tbl} WHERE blocked_until_ms <= $1"
        )))
        .bind(now_ms)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    // ---------------------------------------------------------------- refresh leases

    pub(crate) async fn lease_acquire_with_takeover(
        &self,
        credential_id: i64,
        owner: &str,
        ttl_ms: i64,
        now_ms: i64,
    ) -> Result<(bool, bool)> {
        let tbl = self.q("auth_credential_refresh_leases");
        let exp = now_ms + ttl_ms;
        let mut tx = self.pool.begin().await?;
        let existing: Option<(String, i64)> = sqlx::query_as(AssertSqlSafe(format!(
            "SELECT owner, expires_at_ms FROM {tbl} WHERE credential_id = $1 FOR UPDATE"
        )))
        .bind(credential_id)
        .fetch_optional(&mut *tx)
        .await?;
        let taken_over = matches!(
            existing.as_ref(),
            Some((prev_owner, prev_exp)) if prev_owner != owner && *prev_exp <= now_ms
        );
        let res = sqlx::query(AssertSqlSafe(format!(
            "INSERT INTO {tbl} (credential_id, owner, expires_at_ms, updated_at)
             VALUES ($1, $2, $3, $4)
             ON CONFLICT (credential_id) DO UPDATE
                 SET owner = EXCLUDED.owner,
                     expires_at_ms = EXCLUDED.expires_at_ms,
                     updated_at = EXCLUDED.updated_at
             WHERE {tbl}.expires_at_ms <= $5
                OR {tbl}.owner = $2"
        )))
        .bind(credential_id)
        .bind(owner)
        .bind(exp)
        .bind(now_ms / 1000)
        .bind(now_ms)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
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
        let tbl = self.q("auth_credential_refresh_leases");
        let exp = now_ms + ttl_ms;
        let _ = sqlx::query(AssertSqlSafe(format!(
            "UPDATE {tbl}
             SET expires_at_ms = $1, updated_at = $2
             WHERE credential_id = $3 AND owner = $4"
        )))
        .bind(exp)
        .bind(now_ms / 1000)
        .bind(credential_id)
        .bind(owner)
        .execute(&self.pool)
        .await;
    }

    pub(crate) async fn lease_release(&self, credential_id: i64, owner: &str) {
        let tbl = self.q("auth_credential_refresh_leases");
        let _ = sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {tbl} WHERE credential_id = $1 AND owner = $2"
        )))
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
        let tbl = self.q("auth_cache");
        let row = sqlx::query(AssertSqlSafe(format!(
            "SELECT value, expires_at FROM {tbl} WHERE key = $1"
        )))
        .bind(key)
        .fetch_optional(&self.pool)
        .await
        .ok()??;
        let val: String = row.try_get(0).ok()?;
        let exp: i64 = row.try_get(1).ok()?;
        (exp > now_ms).then_some((val, exp))
    }

    pub(crate) async fn cache_set(&self, key: &str, value: &str, expires_at_ms: i64) {
        let tbl = self.q("auth_cache");
        let _ = sqlx::query(AssertSqlSafe(format!(
            "INSERT INTO {tbl} (key, value, expires_at) VALUES ($1, $2, $3)
             ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, expires_at = EXCLUDED.expires_at"
        )))
        .bind(key)
        .bind(value)
        .bind(expires_at_ms)
        .execute(&self.pool)
        .await;
    }

    pub(crate) async fn cache_delete(&self, key: &str) {
        let tbl = self.q("auth_cache");
        let _ = sqlx::query(AssertSqlSafe(format!("DELETE FROM {tbl} WHERE key = $1")))
            .bind(key)
            .execute(&self.pool)
            .await;
    }

    pub(crate) async fn cache_delete_expired(&self, now_ms: i64) {
        let tbl = self.q("auth_cache");
        let _ = sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {tbl} WHERE expires_at <= $1"
        )))
        .bind(now_ms)
        .execute(&self.pool)
        .await;
    }
}

fn map_cred_row(r: &PgRow) -> std::result::Result<Option<StoredCredential>, sqlx::Error> {
    let provider: String = r.try_get(1)?;
    let data: String = r.try_get(3)?;
    Ok(parse_cred_row(
        r.try_get(0)?,
        &provider,
        r.try_get(2)?,
        &data,
        r.try_get(4)?,
        r.try_get(5)?,
        r.try_get(6)?,
        r.try_get(7)?,
    ))
}

fn upsert_lock_key(schema: &str, provider: &str, identity_base: &str) -> i64 {
    let mut hasher = Sha256::new();
    hasher.update(b"noruma-auth:upsert:");
    hasher.update(schema.as_bytes());
    hasher.update(b"\0");
    hasher.update(provider.as_bytes());
    hasher.update(b"\0");
    hasher.update(identity_base.as_bytes());
    let digest = hasher.finalize();
    let bytes: [u8; 8] = digest[..8].try_into().expect("sha256 has 32 bytes");
    i64::from_be_bytes(bytes)
}

/// Parses either a `postgres://`/`postgresql://` URL or a libpq `key=value` DSN into
/// [`PgConnectOptions`].
fn parse_pg_connect_options(dsn: &str) -> Result<PgConnectOptions> {
    let trimmed = dsn.trim();
    if starts_with_ascii_ignore_case(trimmed, "postgres://")
        || starts_with_ascii_ignore_case(trimmed, "postgresql://")
    {
        return PgConnectOptions::from_str(trimmed).map_err(|e| {
            AuthError::invalid_config(format!("parse postgres url ({}): {e}", redact_dsn(trimmed)))
        });
    }

    let pairs = parse_libpq_kv(trimmed)?;
    if pairs.is_empty() {
        return Err(AuthError::invalid_config(format!(
            "invalid postgres DSN ({})",
            redact_dsn(trimmed)
        )));
    }
    let mut opts = PgConnectOptions::new();
    let mut extra_params: Vec<(String, String)> = Vec::new();
    for (k, v) in pairs {
        match k.to_ascii_lowercase().as_str() {
            "host" | "hostaddr" => opts = opts.host(&v),
            "port" => {
                let port = v.parse::<u16>().map_err(|_| {
                    AuthError::invalid_config(format!("invalid postgres port {v:?}"))
                })?;
                opts = opts.port(port);
            }
            "user" => opts = opts.username(&v),
            "password" => opts = opts.password(&v),
            "dbname" => opts = opts.database(&v),
            "sslmode" => opts = opts.ssl_mode(parse_ssl_mode(&v)?),
            "sslrootcert" => opts = opts.ssl_root_cert(v),
            "sslcert" => opts = opts.ssl_client_cert(v),
            "sslkey" => opts = opts.ssl_client_key(v),
            "application_name" => opts = opts.application_name(&v),
            other => {
                if !other.is_empty() {
                    extra_params.push((other.to_owned(), v));
                }
            }
        }
    }
    if !extra_params.is_empty() {
        opts = opts.options(extra_params);
    }
    Ok(opts)
}

fn parse_ssl_mode(raw: &str) -> Result<PgSslMode> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("disable") {
        Ok(PgSslMode::Disable)
    } else if trimmed.eq_ignore_ascii_case("allow") {
        Ok(PgSslMode::Allow)
    } else if trimmed.eq_ignore_ascii_case("prefer") {
        Ok(PgSslMode::Prefer)
    } else if trimmed.eq_ignore_ascii_case("require") {
        Ok(PgSslMode::Require)
    } else if trimmed.eq_ignore_ascii_case("verify-ca") {
        Ok(PgSslMode::VerifyCa)
    } else if trimmed.eq_ignore_ascii_case("verify-full") {
        Ok(PgSslMode::VerifyFull)
    } else {
        Err(AuthError::invalid_config(format!(
            "unsupported postgres sslmode {trimmed:?}"
        )))
    }
}

fn parse_libpq_kv(input: &str) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    let mut chars = input.chars().peekable();
    while let Some(&ch) = chars.peek() {
        if ch.is_ascii_whitespace() {
            chars.next();
            continue;
        }
        let mut key = String::new();
        while let Some(&c) = chars.peek() {
            if c == '=' || c.is_ascii_whitespace() {
                break;
            }
            key.push(c);
            chars.next();
        }
        while let Some(&c) = chars.peek() {
            if c.is_ascii_whitespace() {
                chars.next();
            } else {
                break;
            }
        }
        if chars.next() != Some('=') {
            return Err(AuthError::invalid_config(format!(
                "invalid libpq DSN near {key:?}"
            )));
        }
        while let Some(&c) = chars.peek() {
            if c.is_ascii_whitespace() {
                chars.next();
            } else {
                break;
            }
        }
        let mut val = String::new();
        match chars.peek().copied() {
            Some(q @ ('\'' | '"')) => {
                chars.next();
                let mut closed = false;
                while let Some(c) = chars.next() {
                    if c == '\\' {
                        if let Some(esc) = chars.next() {
                            val.push(esc);
                        }
                    } else if c == q {
                        closed = true;
                        break;
                    } else {
                        val.push(c);
                    }
                }
                if !closed {
                    return Err(AuthError::invalid_config(format!(
                        "unterminated quote in libpq DSN for key {key:?}"
                    )));
                }
            }
            Some(_) => {
                while let Some(&c) = chars.peek() {
                    if c.is_ascii_whitespace() {
                        break;
                    }
                    chars.next();
                    if c == '\\' {
                        if let Some(esc) = chars.next() {
                            val.push(esc);
                        }
                    } else {
                        val.push(c);
                    }
                }
            }
            None => {}
        }
        out.push((key, val));
    }
    Ok(out)
}
