//! SQLite-backed multi-account credential, block, refresh-lease, and cache store.
//!
//! Uses omp's table and column names so omp databases import cleanly.

use std::fs;
use std::os::unix::fs::{DirBuilderExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OpenFlags, OptionalExtension as _, params};
use serde::{Deserialize, Serialize};

pub const PROVIDER_ANTHROPIC: &str = "anthropic";
pub const PROVIDER_OPENAI_CODEX: &str = "openai-codex";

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
    pub provider: String,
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
    pub provider: String,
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
            provider: s.provider.clone(),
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
        })?;
    if let Some(org) = cred
        .org_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(format!("{base}|org:{org}"))
    } else {
        Some(base)
    }
}

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

pub fn now_secs() -> i64 {
    now_ms() / 1000
}

struct DbState {
    conn: Connection,
    last_data_version: i64,
    last_change_revision: i64,
}

/// Thread-safe SQLite credential store.
pub struct Store {
    path: PathBuf,
    state: Mutex<DbState>,
}

impl Store {
    /// Opens or creates `$home/auth.db` with mode 0700 (dir) and 0600 (file).
    pub fn open(home: &Path) -> Result<Store, String> {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(home)
            .map_err(|e| format!("create auth home {}: {e}", home.display()))?;
        let _ = fs::set_permissions(home, fs::Permissions::from_mode(0o700));

        let db_path = home.join("auth.db");
        let conn = Connection::open(&db_path)
            .map_err(|e| format!("open {}: {e}", db_path.display()))?;
        let _ = fs::set_permissions(&db_path, fs::Permissions::from_mode(0o600));

        conn.execute_batch(
            "PRAGMA busy_timeout = 5000;
             PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;",
        )
        .map_err(|e| format!("sqlite pragmas: {e}"))?;

        init_schema(&conn)?;

        let data_version: i64 = conn
            .query_row("PRAGMA data_version", [], |r| r.get(0))
            .unwrap_or(0);
        let change_rev: i64 = conn
            .query_row(
                "SELECT revision FROM auth_change_revision WHERE id = 1",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);

        Ok(Store {
            path: db_path,
            state: Mutex::new(DbState {
                conn,
                last_data_version: data_version,
                last_change_revision: change_rev,
            }),
        })
    }

    pub fn db_path(&self) -> &Path {
        &self.path
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, DbState> {
        self.state.lock().expect("auth store lock")
    }

    /// Checks whether another process modified credentials or blocks since last check.
    pub fn poll_external_changes(&self) -> bool {
        let mut st = self.lock();
        let dv: i64 = st
            .conn
            .query_row("PRAGMA data_version", [], |r| r.get(0))
            .unwrap_or(st.last_data_version);
        if dv == st.last_data_version {
            return false;
        }
        st.last_data_version = dv;
        let rev: i64 = st
            .conn
            .query_row(
                "SELECT revision FROM auth_change_revision WHERE id = 1",
                [],
                |r| r.get(0),
            )
            .unwrap_or(st.last_change_revision);
        if rev != st.last_change_revision {
            st.last_change_revision = rev;
            return true;
        }
        false
    }

    /// Lists all credentials for `provider` (including disabled rows).
    pub fn list(&self, provider: &str) -> Result<Vec<StoredCredential>, String> {
        let st = self.lock();
        let mut stmt = st
            .conn
            .prepare(
                "SELECT id, provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at
                 FROM auth_credentials
                 WHERE provider = ?1
                 ORDER BY id ASC",
            )
            .map_err(|e| format!("prepare list: {e}"))?;
        let rows = stmt
            .query_map(params![provider], map_cred_row)
            .map_err(|e| format!("query list: {e}"))?;
        let mut out = Vec::new();
        for row in rows {
            if let Ok(Some(c)) = row {
                out.push(c);
            }
        }
        Ok(out)
    }

    /// Lists all credentials across all providers.
    pub fn list_all(&self) -> Result<Vec<StoredCredential>, String> {
        let st = self.lock();
        let mut stmt = st
            .conn
            .prepare(
                "SELECT id, provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at
                 FROM auth_credentials
                 ORDER BY provider ASC, id ASC",
            )
            .map_err(|e| format!("prepare list_all: {e}"))?;
        let rows = stmt
            .query_map([], map_cred_row)
            .map_err(|e| format!("query list_all: {e}"))?;
        let mut out = Vec::new();
        for row in rows {
            if let Ok(Some(c)) = row {
                out.push(c);
            }
        }
        Ok(out)
    }

    /// Fetches one credential row by id.
    pub fn get(&self, id: i64) -> Result<Option<StoredCredential>, String> {
        let st = self.lock();
        let row = st
            .conn
            .query_row(
                "SELECT id, provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at
                 FROM auth_credentials
                 WHERE id = ?1",
                params![id],
                map_cred_row,
            )
            .optional()
            .map_err(|e| format!("get credential {id}: {e}"))?;
        Ok(row.flatten())
    }

    /// Upserts an OAuth credential; replaces an existing row with matching `(provider, identity_key)`.
    pub fn upsert(&self, provider: &str, cred: &OAuthCredential) -> Result<i64, String> {
        let st = self.lock();
        let id_key = compute_identity_key(cred);
        let data = serde_json::to_string(cred).map_err(|e| format!("serialize cred: {e}"))?;
        let now = now_secs();

        if let Some(ref key) = id_key {
            let existing: Option<i64> = st
                .conn
                .query_row(
                    "SELECT id FROM auth_credentials WHERE provider = ?1 AND identity_key = ?2 LIMIT 1",
                    params![provider, key],
                    |r| r.get(0),
                )
                .optional()
                .map_err(|e| format!("lookup identity_key: {e}"))?;

            if let Some(id) = existing {
                st.conn
                    .execute(
                        "UPDATE auth_credentials
                         SET credential_type = 'oauth', data = ?1, disabled_cause = NULL, updated_at = ?2
                         WHERE id = ?3",
                        params![data, now, id],
                    )
                    .map_err(|e| format!("update credential {id}: {e}"))?;
                return Ok(id);
            }
        }

        st.conn
            .execute(
                "INSERT INTO auth_credentials (provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at)
                 VALUES (?1, 'oauth', ?2, NULL, ?3, ?4, ?4)",
                params![provider, data, id_key, now],
            )
            .map_err(|e| format!("insert credential: {e}"))?;
        Ok(st.conn.last_insert_rowid())
    }

    /// Compare-and-swap update: updates row `id` only if its current `access` matches `expected_access`.
    pub fn update_if_matches(
        &self,
        id: i64,
        expected_access: &str,
        new_cred: &OAuthCredential,
    ) -> Result<bool, String> {
        let mut st = self.lock();
        let tx = st
            .conn
            .transaction()
            .map_err(|e| format!("begin cas tx: {e}"))?;
        let current_data: Option<String> = tx
            .query_row(
                "SELECT data FROM auth_credentials WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("cas read {id}: {e}"))?;
        let Some(raw) = current_data else {
            return Ok(false);
        };
        let current: OAuthCredential =
            serde_json::from_str(&raw).map_err(|e| format!("cas parse {id}: {e}"))?;
        if current.access != expected_access {
            return Ok(false);
        }
        let new_data =
            serde_json::to_string(new_cred).map_err(|e| format!("cas serialize: {e}"))?;
        let id_key = compute_identity_key(new_cred);
        let now = now_secs();
        tx.execute(
            "UPDATE auth_credentials
             SET data = ?1, identity_key = COALESCE(?2, identity_key), disabled_cause = NULL, updated_at = ?3
             WHERE id = ?4",
            params![new_data, id_key, now, id],
        )
        .map_err(|e| format!("cas update {id}: {e}"))?;
        tx.commit().map_err(|e| format!("cas commit: {e}"))?;
        Ok(true)
    }

    /// Disables credential `id` with `cause`.
    pub fn disable(&self, id: i64, cause: &str) -> Result<(), String> {
        let st = self.lock();
        st.conn
            .execute(
                "UPDATE auth_credentials SET disabled_cause = ?1, updated_at = ?2 WHERE id = ?3",
                params![cause, now_secs(), id],
            )
            .map_err(|e| format!("disable {id}: {e}"))?;
        Ok(())
    }

    /// Deletes credential `id` and its blocks/leases.
    pub fn remove(&self, id: i64) -> Result<bool, String> {
        let st = self.lock();
        let _ = st.conn.execute(
            "DELETE FROM auth_credential_blocks WHERE credential_id = ?1",
            params![id],
        );
        let _ = st.conn.execute(
            "DELETE FROM auth_credential_refresh_leases WHERE credential_id = ?1",
            params![id],
        );
        let n = st
            .conn
            .execute("DELETE FROM auth_credentials WHERE id = ?1", params![id])
            .map_err(|e| format!("remove {id}: {e}"))?;
        Ok(n > 0)
    }

    /// Removes a credential matching numeric id or `identity_key` (optionally scoped to `provider`).
    pub fn remove_by_identity_or_id(
        &self,
        provider: Option<&str>,
        identity_or_id: &str,
    ) -> Result<bool, String> {
        if let Ok(id) = identity_or_id.parse::<i64>() {
            if let Some(p) = provider {
                if let Some(c) = self.get(id)?
                    && c.provider == p
                {
                    return self.remove(id);
                }
                return Ok(false);
            }
            return self.remove(id);
        }
        let target = {
            let rows = match provider {
                Some(p) => self.list(p)?,
                None => self.list_all()?,
            };
            let mut keys = vec![identity_or_id.to_owned()];
            if !identity_or_id.contains(':') {
                keys.push(format!("email:{}", identity_or_id.to_lowercase()));
                keys.push(format!("account:{identity_or_id}"));
            }
            rows.into_iter()
                .find(|row| {
                    row.identity_key.as_deref().is_some_and(|identity| {
                        keys.iter()
                            .any(|key| identity == key || identity.starts_with(&format!("{key}|org:")))
                    })
                })
                .map(|row| row.id)
        };
        match target {
            Some(id) => self.remove(id),
            None => Ok(false),
        }
    }

    // ---------------------------------------------------------------- blocks

    pub fn blocks_load(&self, provider_key: &str) -> Result<Vec<StoredBlock>, String> {
        let st = self.lock();
        let now = now_ms();
        let mut stmt = st
            .conn
            .prepare(
                "SELECT credential_id, provider_key, block_scope, blocked_until_ms, updated_at
                 FROM auth_credential_blocks
                 WHERE provider_key = ?1 AND blocked_until_ms > ?2",
            )
            .map_err(|e| format!("blocks_load prepare: {e}"))?;
        let rows = stmt
            .query_map(params![provider_key, now], |r| {
                Ok(StoredBlock {
                    credential_id: r.get(0)?,
                    provider_key: r.get(1)?,
                    block_scope: r.get(2)?,
                    blocked_until_ms: r.get(3)?,
                    updated_at: r.get(4)?,
                })
            })
            .map_err(|e| format!("blocks_load query: {e}"))?;
        let mut out = Vec::new();
        out.extend(rows.into_iter().flatten());
        Ok(out)
    }

    pub fn blocks_upsert(
        &self,
        credential_id: i64,
        provider_key: &str,
        block_scope: &str,
        blocked_until_ms: i64,
    ) -> Result<(), String> {
        let st = self.lock();
        let now = now_secs();
        st.conn
            .execute(
                "INSERT INTO auth_credential_blocks (credential_id, provider_key, block_scope, blocked_until_ms, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(credential_id, provider_key, block_scope)
                 DO UPDATE SET blocked_until_ms = MAX(blocked_until_ms, excluded.blocked_until_ms), updated_at = excluded.updated_at",
                params![credential_id, provider_key, block_scope, blocked_until_ms, now],
            )
            .map_err(|e| format!("blocks_upsert: {e}"))?;
        Ok(())
    }

    pub fn blocks_delete_scope(
        &self,
        credential_id: i64,
        provider_key: &str,
        block_scope: &str,
    ) -> Result<(), String> {
        let st = self.lock();
        st.conn
            .execute(
                "DELETE FROM auth_credential_blocks
                 WHERE credential_id = ?1 AND provider_key = ?2 AND block_scope = ?3",
                params![credential_id, provider_key, block_scope],
            )
            .map_err(|e| format!("blocks_delete_scope: {e}"))?;
        Ok(())
    }

    pub fn blocks_delete_expired(&self, now_ms: i64) -> Result<(), String> {
        let st = self.lock();
        st.conn
            .execute(
                "DELETE FROM auth_credential_blocks WHERE blocked_until_ms <= ?1",
                params![now_ms],
            )
            .map_err(|e| format!("blocks_delete_expired: {e}"))?;
        Ok(())
    }

    // ---------------------------------------------------------------- refresh leases

    pub fn lease_acquire(
        &self,
        credential_id: i64,
        owner: &str,
        ttl_ms: i64,
        now_ms: i64,
    ) -> Result<bool, String> {
        let mut st = self.lock();
        let tx = st
            .conn
            .transaction()
            .map_err(|e| format!("lease tx: {e}"))?;
        let existing: Option<(String, i64)> = tx
            .query_row(
                "SELECT owner, expires_at_ms FROM auth_credential_refresh_leases WHERE credential_id = ?1",
                params![credential_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| format!("lease read: {e}"))?;
        if let Some((cur_owner, exp)) = existing
            && exp > now_ms
            && cur_owner != owner
        {
            return Ok(false);
        }
        let exp = now_ms + ttl_ms;
        tx.execute(
            "INSERT INTO auth_credential_refresh_leases (credential_id, owner, expires_at_ms, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(credential_id)
             DO UPDATE SET owner = excluded.owner, expires_at_ms = excluded.expires_at_ms, updated_at = excluded.updated_at",
            params![credential_id, owner, exp, now_ms / 1000],
        )
        .map_err(|e| format!("lease upsert: {e}"))?;
        tx.commit().map_err(|e| format!("lease commit: {e}"))?;
        Ok(true)
    }

    pub fn lease_release(&self, credential_id: i64, owner: &str) {
        let st = self.lock();
        let _ = st.conn.execute(
            "DELETE FROM auth_credential_refresh_leases WHERE credential_id = ?1 AND owner = ?2",
            params![credential_id, owner],
        );
    }

    // ---------------------------------------------------------------- cache

    pub fn cache_get(&self, key: &str, now_ms: i64) -> Option<String> {
        let st = self.lock();
        let row: Option<(String, i64)> = st
            .conn
            .query_row(
                "SELECT value, expires_at FROM cache WHERE key = ?1",
                params![key],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .ok()
            .flatten();
        match row {
            Some((val, exp)) if exp > now_ms => Some(val),
            _ => None,
        }
    }

    pub fn cache_set(&self, key: &str, value: &str, expires_at_ms: i64) {
        let st = self.lock();
        let _ = st.conn.execute(
            "INSERT INTO cache (key, value, expires_at) VALUES (?1, ?2, ?3)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value, expires_at = excluded.expires_at",
            params![key, value, expires_at_ms],
        );
    }

    pub fn cache_delete(&self, key: &str) {
        let st = self.lock();
        let _ = st.conn.execute("DELETE FROM cache WHERE key = ?1", params![key]);
    }

    // ---------------------------------------------------------------- omp import

    /// Imports non-disabled `anthropic` and `openai-codex` OAuth credentials from an omp SQLite DB.
    pub fn import_omp(&self, omp_db_path: &Path) -> Result<usize, String> {
        let src = Connection::open_with_flags(omp_db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
            .map_err(|e| format!("open {}: {e}", omp_db_path.display()))?;
        let has_table: bool = src
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'auth_credentials'",
                [],
                |_| Ok(true),
            )
            .optional()
            .map_err(|e| format!("inspect {}: {e}", omp_db_path.display()))?
            .unwrap_or(false);
        if !has_table {
            return Err(format!(
                "no auth_credentials table in {}",
                omp_db_path.display()
            ));
        }

        let mut stmt = src
            .prepare(
                "SELECT provider, data FROM auth_credentials
                 WHERE provider IN ('anthropic', 'openai-codex')
                   AND credential_type = 'oauth'
                   AND disabled_cause IS NULL",
            )
            .map_err(|e| format!("query {}: {e}", omp_db_path.display()))?;
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
            .map_err(|e| format!("read {}: {e}", omp_db_path.display()))?;

        let mut count = 0usize;
        for row in rows {
            let (provider, data) = row.map_err(|e| format!("row error: {e}"))?;
            let Ok(cred) = serde_json::from_str::<OAuthCredential>(&data) else {
                continue;
            };
            if cred.access.is_empty() {
                continue;
            }
            self.upsert(&provider, &cred)?;
            count += 1;
        }
        Ok(count)
    }
}

fn map_cred_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<Option<StoredCredential>> {
    let id: i64 = r.get(0)?;
    let provider: String = r.get(1)?;
    let credential_type: String = r.get(2)?;
    let data: String = r.get(3)?;
    let disabled_cause: Option<String> = r.get(4)?;
    let identity_key: Option<String> = r.get(5)?;
    let created_at: i64 = r.get(6)?;
    let updated_at: i64 = r.get(7)?;
    let Ok(cred) = serde_json::from_str::<OAuthCredential>(&data) else {
        return Ok(None);
    };
    Ok(Some(StoredCredential {
        id,
        provider,
        credential_type,
        cred,
        disabled_cause,
        identity_key,
        created_at,
        updated_at,
    }))
}

fn init_schema(conn: &Connection) -> Result<(), String> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS auth_schema_version (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            version INTEGER NOT NULL
        );
        INSERT OR IGNORE INTO auth_schema_version (id, version) VALUES (1, 1);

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

        CREATE TABLE IF NOT EXISTS cache (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            expires_at INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_cache_expires ON cache(expires_at);",
    )
    .map_err(|e| format!("init sqlite schema: {e}"))
}
