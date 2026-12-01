//! SQLite-backed multi-account credential, block, refresh-lease, and cache store.
//!
//! Uses omp's table and column names so omp databases import cleanly.

use std::fs;
use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OpenFlags, OptionalExtension as _, TransactionBehavior, params};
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

fn identity_base(key: &str) -> &str {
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

struct DbState {
    conn: Connection,
    last_data_version: i64,
    last_change_revision: i64,
}

impl DbState {
    fn sync_local_revision(&mut self) {
        if let Ok(rev) = self.conn.query_row(
            "SELECT revision FROM auth_change_revision WHERE id = 1",
            [],
            |r| r.get::<_, i64>(0),
        ) {
            self.last_change_revision = rev;
        }
    }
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
        if !db_path.exists() {
            let _ = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&db_path);
        }
        let conn =
            Connection::open(&db_path).map_err(|e| format!("open {}: {e}", db_path.display()))?;
        let _ = fs::set_permissions(&db_path, fs::Permissions::from_mode(0o600));

        conn.execute_batch(
            "PRAGMA busy_timeout = 5000;
             PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;",
        )
        .map_err(|e| format!("sqlite pragmas: {e}"))?;

        init_schema(&conn)?;

        let now = now_ms();
        let _ = conn.execute(
            "DELETE FROM auth_credential_blocks WHERE blocked_until_ms <= ?1",
            params![now],
        );
        let _ = conn.execute("DELETE FROM cache WHERE expires_at <= ?1", params![now]);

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
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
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
            if let Some(c) = row.map_err(|e| format!("read list row: {e}"))? {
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
            if let Some(c) = row.map_err(|e| format!("read list_all row: {e}"))? {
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

    /// Upserts an OAuth credential; replaces an existing row with matching `(provider, identity_key)`
    /// (or upgrades a pre-org row whose bare identity key matches the new key's base).
    pub fn upsert(&self, provider: &str, cred: &OAuthCredential) -> Result<i64, String> {
        let mut st = self.lock();
        let id_key = compute_identity_key(cred);
        let data = serde_json::to_string(cred).map_err(|e| format!("serialize cred: {e}"))?;
        let now = now_secs();

        let tx = st
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin upsert tx: {e}"))?;

        let existing: Option<i64> = if let Some(ref key) = id_key {
            let exact: Option<i64> = tx
                .query_row(
                    "SELECT id FROM auth_credentials
                     WHERE provider = ?1 AND identity_key = ?2
                     ORDER BY (disabled_cause IS NOT NULL) ASC, id ASC
                     LIMIT 1",
                    params![provider, key],
                    |r| r.get(0),
                )
                .optional()
                .map_err(|e| format!("lookup identity_key: {e}"))?;
            if exact.is_some() {
                exact
            } else {
                let base = identity_base(key);
                if base != key {
                    tx.query_row(
                        "SELECT id FROM auth_credentials
                         WHERE provider = ?1 AND identity_key = ?2
                         ORDER BY (disabled_cause IS NOT NULL) ASC, id ASC
                         LIMIT 1",
                        params![provider, base],
                        |r| r.get(0),
                    )
                    .optional()
                    .map_err(|e| format!("lookup pre-org identity_key: {e}"))?
                } else {
                    None
                }
            }
        } else {
            None
        };

        let id = if let Some(id) = existing {
            tx.execute(
                "UPDATE auth_credentials
                 SET credential_type = 'oauth', data = ?1, identity_key = ?2, disabled_cause = NULL, updated_at = ?3
                 WHERE id = ?4",
                params![data, id_key, now, id],
            )
            .map_err(|e| format!("update credential {id}: {e}"))?;
            id
        } else {
            tx.execute(
                "INSERT INTO auth_credentials (provider, credential_type, data, disabled_cause, identity_key, created_at, updated_at)
                 VALUES (?1, 'oauth', ?2, NULL, ?3, ?4, ?4)",
                params![provider, data, id_key, now],
            )
            .map_err(|e| format!("insert credential: {e}"))?;
            tx.last_insert_rowid()
        };

        tx.commit().map_err(|e| format!("upsert commit: {e}"))?;
        st.sync_local_revision();
        Ok(id)
    }

    /// Compare-and-swap update: updates active row `id` only if `disabled_cause IS NULL` and its
    /// current `access` matches `expected_access`.
    pub fn update_if_matches(
        &self,
        id: i64,
        expected_access: &str,
        new_cred: &OAuthCredential,
    ) -> Result<bool, String> {
        let mut st = self.lock();
        let tx = st
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin cas tx: {e}"))?;
        let current_row: Option<(String, Option<String>)> = tx
            .query_row(
                "SELECT data, disabled_cause FROM auth_credentials WHERE id = ?1",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| format!("cas read {id}: {e}"))?;
        let Some((raw, disabled_cause)) = current_row else {
            return Ok(false);
        };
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
        tx.execute(
            "UPDATE auth_credentials
             SET data = ?1, identity_key = COALESCE(?2, identity_key), updated_at = ?3
             WHERE id = ?4 AND disabled_cause IS NULL",
            params![new_data, id_key, now, id],
        )
        .map_err(|e| format!("cas update {id}: {e}"))?;
        tx.commit().map_err(|e| format!("cas commit: {e}"))?;
        st.sync_local_revision();
        Ok(true)
    }

    /// Compare-and-swap disable: disables row `id` only if its current `access` still matches
    /// `expected_access`, so a stale refresh failure never disables a concurrently rotated token.
    pub fn try_disable_if_matches(
        &self,
        id: i64,
        expected_access: &str,
        cause: &str,
    ) -> Result<bool, String> {
        let mut st = self.lock();
        let tx = st
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin cas disable tx: {e}"))?;
        let current_row: Option<(String, Option<String>)> = tx
            .query_row(
                "SELECT data, disabled_cause FROM auth_credentials WHERE id = ?1",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| format!("cas disable read {id}: {e}"))?;
        let Some((raw, disabled_cause)) = current_row else {
            return Ok(false);
        };
        if disabled_cause.is_some() {
            return Ok(false);
        }
        let Ok(current) = serde_json::from_str::<OAuthCredential>(&raw) else {
            return Ok(false);
        };
        if current.access != expected_access {
            return Ok(false);
        }
        tx.execute(
            "UPDATE auth_credentials SET disabled_cause = ?1, updated_at = ?2 WHERE id = ?3",
            params![cause, now_secs(), id],
        )
        .map_err(|e| format!("cas disable {id}: {e}"))?;
        tx.commit()
            .map_err(|e| format!("cas disable commit: {e}"))?;
        st.sync_local_revision();
        Ok(true)
    }

    /// Disables credential `id` with `cause`.
    pub fn disable(&self, id: i64, cause: &str) -> Result<(), String> {
        let mut st = self.lock();
        st.conn
            .execute(
                "UPDATE auth_credentials SET disabled_cause = ?1, updated_at = ?2 WHERE id = ?3",
                params![cause, now_secs(), id],
            )
            .map_err(|e| format!("disable {id}: {e}"))?;
        st.sync_local_revision();
        Ok(())
    }

    /// Deletes credential `id` and its blocks/leases.
    pub fn remove(&self, id: i64) -> Result<bool, String> {
        let mut st = self.lock();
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
        st.sync_local_revision();
        Ok(n > 0)
    }

    /// Removes a credential matching numeric id or `identity_key` (optionally scoped to `provider`).
    pub fn remove_by_identity_or_id(
        &self,
        provider: Option<&str>,
        identity_or_id: &str,
    ) -> Result<bool, String> {
        let trimmed = identity_or_id.trim();
        let numeric = trimmed
            .strip_prefix("id:")
            .unwrap_or(trimmed)
            .parse::<i64>()
            .ok();
        if let Some(id) = numeric {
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
                    keys.iter()
                        .any(|key| eff == *key || eff.starts_with(&format!("{key}|org:")))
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
        for row in rows {
            out.push(row.map_err(|e| format!("blocks_load row: {e}"))?);
        }
        Ok(out)
    }

    pub fn blocks_upsert(
        &self,
        credential_id: i64,
        provider_key: &str,
        block_scope: &str,
        blocked_until_ms: i64,
    ) -> Result<(), String> {
        let mut st = self.lock();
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
        st.sync_local_revision();
        Ok(())
    }

    pub fn blocks_delete_scope(
        &self,
        credential_id: i64,
        provider_key: &str,
        block_scope: &str,
    ) -> Result<(), String> {
        let mut st = self.lock();
        st.conn
            .execute(
                "DELETE FROM auth_credential_blocks
                 WHERE credential_id = ?1 AND provider_key = ?2 AND block_scope = ?3",
                params![credential_id, provider_key, block_scope],
            )
            .map_err(|e| format!("blocks_delete_scope: {e}"))?;
        st.sync_local_revision();
        Ok(())
    }

    pub fn blocks_delete_for_credential(
        &self,
        credential_id: i64,
        provider_key: &str,
    ) -> Result<(), String> {
        let mut st = self.lock();
        st.conn
            .execute(
                "DELETE FROM auth_credential_blocks
                 WHERE credential_id = ?1 AND provider_key = ?2",
                params![credential_id, provider_key],
            )
            .map_err(|e| format!("blocks_delete_for_credential: {e}"))?;
        st.sync_local_revision();
        Ok(())
    }

    pub fn blocks_delete_expired(&self, now_ms: i64) -> Result<(), String> {
        let mut st = self.lock();
        st.conn
            .execute(
                "DELETE FROM auth_credential_blocks WHERE blocked_until_ms <= ?1",
                params![now_ms],
            )
            .map_err(|e| format!("blocks_delete_expired: {e}"))?;
        st.sync_local_revision();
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
            .transaction_with_behavior(TransactionBehavior::Immediate)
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

    pub fn lease_renew(&self, credential_id: i64, owner: &str, ttl_ms: i64, now_ms: i64) {
        let st = self.lock();
        let exp = now_ms + ttl_ms;
        let _ = st.conn.execute(
            "UPDATE auth_credential_refresh_leases
             SET expires_at_ms = ?1, updated_at = ?2
             WHERE credential_id = ?3 AND owner = ?4",
            params![exp, now_ms / 1000, credential_id, owner],
        );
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
        self.cache_get_with_expiry(key, now_ms).map(|(v, _)| v)
    }

    pub fn cache_get_with_expiry(&self, key: &str, now_ms: i64) -> Option<(String, i64)> {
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
            Some((val, exp)) if exp > now_ms => Some((val, exp)),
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
        let _ = st
            .conn
            .execute("DELETE FROM cache WHERE key = ?1", params![key]);
    }

    pub fn cache_delete_expired(&self, now_ms: i64) {
        let st = self.lock();
        let _ = st
            .conn
            .execute("DELETE FROM cache WHERE expires_at <= ?1", params![now_ms]);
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

        let has_salt_col: bool = {
            let mut pragma = src
                .prepare("PRAGMA table_info(auth_credentials)")
                .map_err(|e| format!("inspect columns: {e}"))?;
            let cols = pragma
                .query_map([], |r| r.get::<_, String>(1))
                .map_err(|e| format!("read columns: {e}"))?;
            let mut found = false;
            for col in cols.flatten() {
                if col == "salt" {
                    found = true;
                    break;
                }
            }
            found
        };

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

        let mut stmt = src
            .prepare(query)
            .map_err(|e| format!("query {}: {e}", omp_db_path.display()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                ))
            })
            .map_err(|e| format!("read {}: {e}", omp_db_path.display()))?;

        let mut count = 0usize;
        let mut sealed = 0usize;
        for row in rows {
            let (provider, data, salt) = row.map_err(|e| format!("row error: {e}"))?;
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
            self.upsert(&provider, &cred)?;
            count += 1;
        }
        if count == 0 && sealed > 0 {
            return Err(format!(
                "{} contains {sealed} vault-encrypted credential(s) (non-null salt) that cannot be imported directly; re-login with `noruma-auth-gateway login`",
                omp_db_path.display()
            ));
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
