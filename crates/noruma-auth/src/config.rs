//! Database backend settings, environment resolution, schema validation, and DSN redaction.
//!
//! Supports both standalone SQLite (default under `$NORUMA_HOME/auth.db`) and PostgreSQL
//! (via URL/libpq DSN or Fujin-compatible `host`/`port`/`user`/`password`/`dbname`/`sslmode`
//! component fields, with optional PostgreSQL schema isolation).

use std::borrow::Cow;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::error::{AuthError, Result};
use crate::starts_with_ascii_ignore_case;

/// Default SQLite pool size (WAL allows concurrent readers alongside one writer).
pub const DEFAULT_SQLITE_MAX_CONNECTIONS: u32 = 5;
/// Default PostgreSQL pool size (sized conservatively alongside Fujin's 32-conn pool).
pub const DEFAULT_POSTGRES_MAX_CONNECTIONS: u32 = 16;
/// Default pool acquire timeout in seconds.
pub const DEFAULT_ACQUIRE_TIMEOUT_SECS: u64 = 10;
/// Default PostgreSQL schema name.
pub const DEFAULT_POSTGRES_SCHEMA: &str = "public";

static LIBPQ_SECRET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)\b((?:ssl)?password)\s*=\s*(?:'(?:\\.|[^'])*'|"(?:\\.|[^"])*"|\S+)"#)
        .expect("libpq secret regex")
});

static LIBPQ_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:host|hostaddr|port|dbname|user|password|sslmode)\s*=")
        .expect("libpq key regex")
});

/// Selected SQLx database backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DbBackend {
    #[default]
    Sqlite,
    #[serde(alias = "postgresql", alias = "pg")]
    Postgres,
}

impl DbBackend {
    /// Canonical lowercase backend name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            DbBackend::Sqlite => "sqlite",
            DbBackend::Postgres => "postgres",
        }
    }
}

impl fmt::Display for DbBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DbBackend {
    type Err = AuthError;

    fn from_str(s: &str) -> Result<Self> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("sqlite") || trimmed.eq_ignore_ascii_case("sqlite3") {
            Ok(DbBackend::Sqlite)
        } else if trimmed.eq_ignore_ascii_case("postgres")
            || trimmed.eq_ignore_ascii_case("postgresql")
            || trimmed.eq_ignore_ascii_case("pg")
        {
            Ok(DbBackend::Postgres)
        } else {
            Err(AuthError::invalid_config(format!(
                "unsupported database backend {trimmed:?} (expected \"sqlite\" or \"postgres\")"
            )))
        }
    }
}

/// Database backend configuration for [`crate::Store`] and [`crate::Pool`].
///
/// Designed to work both standalone (default SQLite under `$NORUMA_HOME/auth.db`) and embedded
/// inside Fujin (PostgreSQL via DSN or component fields, with optional schema isolation).
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DatabaseConfig {
    /// Backend engine: `"sqlite"` (default) or `"postgres"`.
    /// When omitted, inferred from `url`/`dsn` or PostgreSQL component fields.
    pub backend: Option<DbBackend>,

    /// Explicit connection URL or libpq DSN (`postgres://...`, `postgresql://...`, `sqlite:...`).
    /// Accepts `dsn` as a serde alias to match `fujin-config`'s `database.dsn`.
    #[serde(alias = "dsn")]
    pub url: Option<String>,

    /// Explicit SQLite database file path (relative paths resolve against `home`).
    pub path: Option<PathBuf>,

    /// PostgreSQL host (Fujin-compatible component field, used when `url` is unset).
    pub host: Option<String>,
    /// PostgreSQL TCP port (default 5432).
    pub port: Option<u16>,
    /// PostgreSQL username.
    pub user: Option<String>,
    /// PostgreSQL password (redacted in `Debug` and display outputs).
    pub password: Option<String>,
    /// PostgreSQL database name.
    pub dbname: Option<String>,
    /// PostgreSQL SSL mode (`disable`, `allow`, `prefer`, `require`, `verify-ca`, `verify-full`).
    pub sslmode: Option<String>,

    /// Optional PostgreSQL schema name (default `"public"`).
    /// Must match `^[a-zA-Z_][a-zA-Z0-9_]{0,62}$`.
    pub schema: Option<String>,

    /// Maximum connections in the SQLx pool.
    pub max_connections: Option<u32>,

    /// Connection acquire timeout in seconds (default 10).
    pub acquire_timeout_secs: Option<u64>,

    /// Automatically run idempotent schema init / migrations on connect (default `true`).
    pub auto_migrate: Option<bool>,
}

impl fmt::Debug for DatabaseConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DatabaseConfig")
            .field("backend", &self.backend)
            .field("url", &self.url.as_deref().map(redact_dsn))
            .field("path", &self.path)
            .field("host", &self.host)
            .field("port", &self.port)
            .field("user", &self.user)
            .field("password", &self.password.as_ref().map(|_| "****"))
            .field("dbname", &self.dbname)
            .field("sslmode", &self.sslmode)
            .field("schema", &self.schema)
            .field("max_connections", &self.max_connections)
            .field("acquire_timeout_secs", &self.acquire_timeout_secs)
            .field("auto_migrate", &self.auto_migrate)
            .finish()
    }
}

impl DatabaseConfig {
    /// Creates a SQLite config targeting an explicit file path.
    pub fn sqlite(path: impl Into<PathBuf>) -> Self {
        DatabaseConfig {
            backend: Some(DbBackend::Sqlite),
            path: Some(path.into()),
            ..DatabaseConfig::default()
        }
    }

    /// Creates a SQLite config targeting `$home/auth.db`.
    pub fn sqlite_in_home(home: &Path) -> Self {
        Self::sqlite(home.join("auth.db"))
    }

    /// Creates a PostgreSQL config from a connection URL or libpq DSN.
    pub fn postgres_url(url: impl Into<String>) -> Self {
        DatabaseConfig {
            backend: Some(DbBackend::Postgres),
            url: Some(url.into()),
            ..DatabaseConfig::default()
        }
    }

    /// Creates a PostgreSQL config from a connection URL/DSN with an explicit schema.
    pub fn postgres_url_with_schema(url: impl Into<String>, schema: impl Into<String>) -> Self {
        DatabaseConfig {
            backend: Some(DbBackend::Postgres),
            url: Some(url.into()),
            schema: Some(schema.into()),
            ..DatabaseConfig::default()
        }
    }

    /// Reads database overrides from `NORUMA_DB_*` and `NORUMA_PG_*` environment variables.
    ///
    /// Deliberately ignores generic `DATABASE_URL` so unrelated shell environments do not
    /// redirect a standalone `noruma-auth-gateway` invocation.
    pub fn from_env() -> Result<Self> {
        Self::from_env_with(|key| std::env::var(key).ok())
    }

    /// Same as [`Self::from_env`], reading from an injected environment lookup (for tests).
    pub fn from_env_with<F>(getenv: F) -> Result<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        let trimmed = |k: &str| -> Option<String> {
            getenv(k)
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
        };

        let backend = match trimmed("NORUMA_DB_BACKEND") {
            Some(raw) => Some(DbBackend::from_str(&raw)?),
            None => None,
        };
        let url = trimmed("NORUMA_DB_URL").or_else(|| trimmed("NORUMA_PG_DSN"));
        let path = trimmed("NORUMA_DB_PATH").map(PathBuf::from);
        let schema = trimmed("NORUMA_DB_SCHEMA");

        let max_connections = match trimmed("NORUMA_DB_MAX_CONNECTIONS") {
            Some(raw) => {
                let n = raw.parse::<u32>().map_err(|_| {
                    AuthError::invalid_config(format!(
                        "NORUMA_DB_MAX_CONNECTIONS {raw:?} is not a positive integer"
                    ))
                })?;
                if n == 0 {
                    return Err(AuthError::invalid_config(
                        "NORUMA_DB_MAX_CONNECTIONS must be >= 1",
                    ));
                }
                Some(n)
            }
            None => None,
        };

        let acquire_timeout_secs = match trimmed("NORUMA_DB_ACQUIRE_TIMEOUT_SECS") {
            Some(raw) => {
                let n = raw.parse::<u64>().map_err(|_| {
                    AuthError::invalid_config(format!(
                        "NORUMA_DB_ACQUIRE_TIMEOUT_SECS {raw:?} is not a positive integer"
                    ))
                })?;
                if n == 0 {
                    return Err(AuthError::invalid_config(
                        "NORUMA_DB_ACQUIRE_TIMEOUT_SECS must be >= 1",
                    ));
                }
                Some(n)
            }
            None => None,
        };

        let host = trimmed("NORUMA_PG_HOST");
        let port = match trimmed("NORUMA_PG_PORT") {
            Some(raw) => {
                let p = raw.parse::<u16>().map_err(|_| {
                    AuthError::invalid_config(format!(
                        "NORUMA_PG_PORT {raw:?} is not a valid TCP port"
                    ))
                })?;
                if p == 0 {
                    return Err(AuthError::invalid_config(format!(
                        "NORUMA_PG_PORT {raw:?} is not a valid TCP port"
                    )));
                }
                Some(p)
            }
            None => None,
        };
        let user = trimmed("NORUMA_PG_USER");
        // Do not trim password: leading/trailing spaces can be part of a valid password.
        let password = getenv("NORUMA_PG_PASSWORD").filter(|v| !v.is_empty());
        let dbname = trimmed("NORUMA_PG_DBNAME");
        let sslmode = trimmed("NORUMA_PG_SSLMODE");

        Ok(DatabaseConfig {
            backend,
            url,
            path,
            host,
            port,
            user,
            password,
            dbname,
            sslmode,
            schema,
            max_connections,
            acquire_timeout_secs,
            auto_migrate: None,
        })
    }

    fn has_pg_components(&self) -> bool {
        non_empty(self.host.as_deref()).is_some()
            || non_empty(self.dbname.as_deref()).is_some()
            || non_empty(self.user.as_deref()).is_some()
            || non_empty(self.password.as_deref()).is_some()
            || self.port.is_some()
            || non_empty(self.sslmode.as_deref()).is_some()
    }

    fn implied_backend(&self) -> Option<DbBackend> {
        if let Some(b) = self.backend {
            return Some(b);
        }
        if let Some(u) = non_empty(self.url.as_deref())
            && let Some(b) = infer_backend_from_url(u)
        {
            return Some(b);
        }
        if self.path.is_some() {
            return Some(DbBackend::Sqlite);
        }
        if self.has_pg_components() {
            return Some(DbBackend::Postgres);
        }
        None
    }

    /// Merges a higher-precedence `overlay` (e.g. Env over file, or CLI over Env) on top of `self`.
    ///
    /// When `overlay` switches backends (for example, CLI `--db-backend sqlite --db-path ...`
    /// overriding a PostgreSQL `gateway.toml`), conflicting connection fields from `self` are
    /// dropped cleanly so the override succeeds without false conflicts.
    pub fn merge_overlay(&self, overlay: &DatabaseConfig) -> DatabaseConfig {
        let mut out = self.clone();
        let overlay_backend = overlay.implied_backend();

        match overlay_backend {
            Some(DbBackend::Sqlite) => {
                if out
                    .url
                    .as_deref()
                    .and_then(infer_backend_from_url)
                    .is_some_and(|b| b == DbBackend::Postgres)
                {
                    out.url = None;
                }
                out.host = None;
                out.port = None;
                out.user = None;
                out.password = None;
                out.dbname = None;
                out.sslmode = None;
                out.schema = None;
                if out.backend == Some(DbBackend::Postgres) {
                    out.backend = Some(DbBackend::Sqlite);
                }
            }
            Some(DbBackend::Postgres) => {
                out.path = None;
                if out
                    .url
                    .as_deref()
                    .and_then(infer_backend_from_url)
                    .is_some_and(|b| b == DbBackend::Sqlite)
                {
                    out.url = None;
                }
                if non_empty(overlay.url.as_deref()).is_some() {
                    out.host = None;
                    out.port = None;
                    out.user = None;
                    out.password = None;
                    out.dbname = None;
                    out.sslmode = None;
                } else if overlay.has_pg_components() {
                    out.url = None;
                }
                if out.backend == Some(DbBackend::Sqlite) {
                    out.backend = Some(DbBackend::Postgres);
                }
            }
            None => {}
        }

        if overlay.backend.is_some() {
            out.backend = overlay.backend;
        }
        if non_empty(overlay.url.as_deref()).is_some() {
            out.url = overlay.url.clone();
        }
        if overlay.path.is_some() {
            out.path = overlay.path.clone();
        }
        if non_empty(overlay.host.as_deref()).is_some() {
            out.host = overlay.host.clone();
        }
        if overlay.port.is_some() {
            out.port = overlay.port;
        }
        if non_empty(overlay.user.as_deref()).is_some() {
            out.user = overlay.user.clone();
        }
        if overlay.password.as_deref().is_some_and(|p| !p.is_empty()) {
            out.password = overlay.password.clone();
        }
        if non_empty(overlay.dbname.as_deref()).is_some() {
            out.dbname = overlay.dbname.clone();
        }
        if non_empty(overlay.sslmode.as_deref()).is_some() {
            out.sslmode = overlay.sslmode.clone();
        }
        if non_empty(overlay.schema.as_deref()).is_some() {
            out.schema = overlay.schema.clone();
        }
        if overlay.max_connections.is_some() {
            out.max_connections = overlay.max_connections;
        }
        if overlay.acquire_timeout_secs.is_some() {
            out.acquire_timeout_secs = overlay.acquire_timeout_secs;
        }
        if overlay.auto_migrate.is_some() {
            out.auto_migrate = overlay.auto_migrate;
        }
        out
    }

    /// Resolves this config into a validated backend target ready to connect.
    pub(crate) fn resolve(&self, home: &Path) -> Result<ResolvedDatabase> {
        let url_trimmed = non_empty(self.url.as_deref());
        let url_backend = url_trimmed.and_then(infer_backend_from_url);

        let backend = match self.backend {
            Some(explicit) => {
                if let Some(inferred) = url_backend
                    && inferred != explicit
                {
                    return Err(AuthError::invalid_config(format!(
                        "database config mismatch: backend is {explicit} but url targets {inferred} ({})",
                        redact_dsn(url_trimmed.unwrap_or_default())
                    )));
                }
                explicit
            }
            None => {
                if let Some(inferred) = url_backend {
                    inferred
                } else if url_trimmed.is_some() {
                    return Err(AuthError::invalid_config(format!(
                        "cannot infer database backend from url {}; set backend = \"sqlite\" or \"postgres\"",
                        redact_dsn(url_trimmed.unwrap_or_default())
                    )));
                } else if self.path.is_some() {
                    DbBackend::Sqlite
                } else if self.has_pg_components() {
                    DbBackend::Postgres
                } else {
                    DbBackend::Sqlite
                }
            }
        };

        let acquire_timeout = Duration::from_secs(
            self.acquire_timeout_secs
                .unwrap_or(DEFAULT_ACQUIRE_TIMEOUT_SECS)
                .max(1),
        );
        let auto_migrate = self.auto_migrate.unwrap_or(true);

        match backend {
            DbBackend::Sqlite => {
                let max_connections = self
                    .max_connections
                    .unwrap_or(DEFAULT_SQLITE_MAX_CONNECTIONS)
                    .max(1);
                if let Some(raw_url) = url_trimmed {
                    let path = sqlite_path_from_url(raw_url);
                    return Ok(ResolvedDatabase::Sqlite {
                        path,
                        url: Some(raw_url.to_owned()),
                        max_connections,
                        acquire_timeout,
                        auto_migrate,
                    });
                }
                let path = match &self.path {
                    Some(p) if p.as_os_str() == ":memory:" => None,
                    Some(p) if p.is_relative() => Some(home.join(p)),
                    Some(p) => Some(p.clone()),
                    None => Some(home.join("auth.db")),
                };
                let url = if path.is_none() {
                    Some("sqlite::memory:".to_owned())
                } else {
                    None
                };
                Ok(ResolvedDatabase::Sqlite {
                    path,
                    url,
                    max_connections,
                    acquire_timeout,
                    auto_migrate,
                })
            }
            DbBackend::Postgres => {
                let max_connections = self
                    .max_connections
                    .unwrap_or(DEFAULT_POSTGRES_MAX_CONNECTIONS)
                    .max(1);
                let schema = match non_empty(self.schema.as_deref()) {
                    Some(s) => validate_pg_schema(s)?,
                    None => DEFAULT_POSTGRES_SCHEMA.to_owned(),
                };
                let dsn = if let Some(u) = url_trimmed {
                    u.to_owned()
                } else if self.has_pg_components() {
                    build_postgres_dsn_from_parts(
                        self.host.as_deref(),
                        self.port,
                        self.user.as_deref(),
                        self.password.as_deref(),
                        self.dbname.as_deref(),
                        self.sslmode.as_deref(),
                    )?
                } else {
                    return Err(AuthError::invalid_config(
                        "postgres backend configured without connection details: set database.url (or NORUMA_DB_URL) or host/user/dbname",
                    ));
                };
                let redacted_dsn = redact_dsn(&dsn);
                Ok(ResolvedDatabase::Postgres {
                    dsn,
                    redacted_dsn,
                    schema,
                    max_connections,
                    acquire_timeout,
                    auto_migrate,
                })
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum ResolvedDatabase {
    Sqlite {
        path: Option<PathBuf>,
        url: Option<String>,
        max_connections: u32,
        acquire_timeout: Duration,
        auto_migrate: bool,
    },
    Postgres {
        dsn: String,
        redacted_dsn: String,
        schema: String,
        max_connections: u32,
        acquire_timeout: Duration,
        auto_migrate: bool,
    },
}

fn non_empty(s: Option<&str>) -> Option<&str> {
    s.map(str::trim).filter(|v| !v.is_empty())
}

/// Infers backend from a connection URL or libpq keyword DSN.
#[must_use]
pub fn infer_backend_from_url(raw: &str) -> Option<DbBackend> {
    let trimmed = raw.trim();
    if starts_with_ascii_ignore_case(trimmed, "postgres://")
        || starts_with_ascii_ignore_case(trimmed, "postgresql://")
        || LIBPQ_KEY_RE.is_match(trimmed)
    {
        return Some(DbBackend::Postgres);
    }
    if starts_with_ascii_ignore_case(trimmed, "sqlite:") {
        return Some(DbBackend::Sqlite);
    }
    None
}

fn sqlite_path_from_url(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("sqlite::memory:")
        || trimmed.contains(":memory:")
        || trimmed.contains("mode=memory")
    {
        return None;
    }
    let without_scheme = trimmed
        .strip_prefix("sqlite://")
        .or_else(|| trimmed.strip_prefix("sqlite:"))?;
    let path_part = without_scheme
        .split_once('?')
        .map_or(without_scheme, |(p, _)| p);
    if path_part.is_empty() {
        None
    } else {
        Some(PathBuf::from(path_part))
    }
}

/// Validates a PostgreSQL schema identifier (`^[a-zA-Z_][a-zA-Z0-9_]{0,62}$`).
pub fn validate_pg_schema(schema: &str) -> Result<String> {
    let s = schema.trim();
    if s.is_empty() || s.len() > 63 {
        return Err(AuthError::invalid_config(format!(
            "invalid postgres schema {schema:?}: must be 1..=63 characters"
        )));
    }
    let mut bytes = s.bytes();
    let first = bytes.next().unwrap_or(0);
    if !(first.is_ascii_alphabetic() || first == b'_')
        || !bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(AuthError::invalid_config(format!(
            "invalid postgres schema {schema:?}: only ASCII letters, digits, and '_' are allowed (starting with a letter or '_')"
        )));
    }
    Ok(s.to_owned())
}

/// Assembles a `postgres://` URL from Fujin-compatible component fields.
pub fn build_postgres_dsn_from_parts(
    host: Option<&str>,
    port: Option<u16>,
    user: Option<&str>,
    password: Option<&str>,
    dbname: Option<&str>,
    sslmode: Option<&str>,
) -> Result<String> {
    let host = non_empty(host).unwrap_or("127.0.0.1");
    let port = port.unwrap_or(5432);
    let dbname = non_empty(dbname).unwrap_or_default();
    let sslmode = non_empty(sslmode).unwrap_or("disable");

    let host_bracketed = if host.contains(':') && !host.starts_with('[') {
        Cow::Owned(format!("[{host}]"))
    } else {
        Cow::Borrowed(host)
    };
    let mut url = Url::parse(&format!("postgres://{host_bracketed}:{port}/"))
        .map_err(|e| AuthError::invalid_config(format!("invalid postgres host {host:?}: {e}")))?;

    if let Some(u) = non_empty(user) {
        url.set_username(u)
            .map_err(|()| AuthError::invalid_config(format!("invalid postgres username {u:?}")))?;
        if let Some(p) = password.filter(|p| !p.is_empty()) {
            url.set_password(Some(p))
                .map_err(|()| AuthError::invalid_config("invalid postgres password"))?;
        }
    }
    if !dbname.is_empty() {
        url.set_path(&format!("/{dbname}"));
    }
    url.query_pairs_mut().append_pair("sslmode", sslmode);
    Ok(url.into())
}

/// Returns a log-safe view of a database DSN with passwords masked as `****`.
#[must_use]
pub fn redact_dsn(dsn: &str) -> String {
    let trimmed = dsn.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    if let Ok(mut u) = Url::parse(trimmed) {
        if u.scheme().eq_ignore_ascii_case("postgres")
            || u.scheme().eq_ignore_ascii_case("postgresql")
        {
            if u.password().is_some() {
                let _ = u.set_password(Some("****"));
            }
            let pairs: Vec<(String, String)> = u
                .query_pairs()
                .map(|(k, v)| {
                    if k.eq_ignore_ascii_case("password") || k.eq_ignore_ascii_case("sslpassword") {
                        (k.into_owned(), "****".to_owned())
                    } else {
                        (k.into_owned(), v.into_owned())
                    }
                })
                .collect();
            if !pairs.is_empty() {
                let mut q = u.query_pairs_mut();
                q.clear();
                for (k, v) in pairs {
                    q.append_pair(&k, &v);
                }
            }
            return u.into();
        }
        return trimmed.to_owned();
    }

    if starts_with_ascii_ignore_case(trimmed, "postgres://")
        || starts_with_ascii_ignore_case(trimmed, "postgresql://")
    {
        // Fail closed on malformed postgres URLs that could embed raw user:pass@.
        return "postgres://[redacted]".to_owned();
    }

    LIBPQ_SECRET_RE.replace_all(trimmed, "$1=****").into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> Result<DatabaseConfig> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        DatabaseConfig::from_env_with(|k| map.get(k).cloned())
    }

    fn home() -> PathBuf {
        PathBuf::from("/home/u/.noruma")
    }

    fn sqlite_resolved(
        cfg: &DatabaseConfig,
    ) -> (Option<PathBuf>, Option<String>, u32, Duration, bool) {
        match cfg.resolve(&home()).unwrap() {
            ResolvedDatabase::Sqlite {
                path,
                url,
                max_connections,
                acquire_timeout,
                auto_migrate,
            } => (path, url, max_connections, acquire_timeout, auto_migrate),
            other => panic!("expected sqlite, got {other:?}"),
        }
    }

    fn pg_resolved(cfg: &DatabaseConfig) -> (String, String, u32) {
        match cfg.resolve(&home()).unwrap() {
            ResolvedDatabase::Postgres {
                dsn,
                schema,
                max_connections,
                ..
            } => (dsn, schema, max_connections),
            other => panic!("expected postgres, got {other:?}"),
        }
    }

    #[test]
    fn backend_from_str_aliases() {
        assert_eq!(DbBackend::from_str(" SQLite3 ").unwrap(), DbBackend::Sqlite);
        assert_eq!(DbBackend::from_str("pg").unwrap(), DbBackend::Postgres);
        assert_eq!(
            DbBackend::from_str("PostgreSQL").unwrap(),
            DbBackend::Postgres
        );
        let err = DbBackend::from_str("mysql").unwrap_err();
        assert!(matches!(err, AuthError::InvalidConfig(_)));
        assert!(
            err.to_string()
                .contains("unsupported database backend \"mysql\""),
            "{err}"
        );
        assert_eq!(
            serde_json::from_str::<DbBackend>("\"pg\"").unwrap(),
            DbBackend::Postgres
        );
    }

    #[test]
    fn env_rejects_invalid_numbers() {
        assert_eq!(
            env(&[("NORUMA_DB_MAX_CONNECTIONS", "0")])
                .unwrap_err()
                .to_string(),
            "NORUMA_DB_MAX_CONNECTIONS must be >= 1"
        );
        let err = env(&[("NORUMA_DB_MAX_CONNECTIONS", "abc")])
            .unwrap_err()
            .to_string();
        assert!(err.contains("not a positive integer"), "{err}");
        assert!(env(&[("NORUMA_DB_ACQUIRE_TIMEOUT_SECS", "0")]).is_err());
        for port in ["0", "70000"] {
            let err = env(&[("NORUMA_PG_PORT", port)]).unwrap_err().to_string();
            assert!(err.contains("not a valid TCP port"), "{err}");
        }
        assert!(env(&[("NORUMA_DB_BACKEND", "x")]).is_err());
    }

    #[test]
    fn env_trims_all_but_password_and_url_precedence() {
        let cfg = env(&[
            ("NORUMA_PG_HOST", "   "),
            ("NORUMA_PG_USER", " bob "),
            ("NORUMA_PG_PASSWORD", " p "),
            ("NORUMA_DB_URL", " postgres://a/db "),
            ("NORUMA_PG_DSN", "postgres://b/db"),
        ])
        .unwrap();
        assert_eq!(cfg.host, None);
        assert_eq!(cfg.user.as_deref(), Some("bob"));
        assert_eq!(cfg.password.as_deref(), Some(" p "));
        assert_eq!(cfg.url.as_deref(), Some("postgres://a/db"));

        let cfg = env(&[
            ("NORUMA_PG_PASSWORD", ""),
            ("NORUMA_PG_DSN", "postgres://b/db"),
        ])
        .unwrap();
        assert_eq!(cfg.password, None);
        assert_eq!(cfg.url.as_deref(), Some("postgres://b/db"));
    }

    #[test]
    fn merge_cli_sqlite_over_pg_file_drops_pg_fields() {
        let file = DatabaseConfig {
            backend: Some(DbBackend::Postgres),
            url: Some("postgres://u:pw@h/db".to_owned()),
            host: Some("h".to_owned()),
            user: Some("u".to_owned()),
            password: Some("pw".to_owned()),
            schema: Some("s".to_owned()),
            ..DatabaseConfig::default()
        };
        let out = file.merge_overlay(&DatabaseConfig::sqlite("x.db"));
        assert_eq!(out.backend, Some(DbBackend::Sqlite));
        assert_eq!(out.url, None);
        assert_eq!(out.host, None);
        assert_eq!(out.user, None);
        assert_eq!(out.password, None);
        assert_eq!(out.schema, None);
        assert_eq!(out.path, Some(PathBuf::from("x.db")));
    }

    #[test]
    fn merge_pg_url_overlay_clears_components_and_path() {
        let base = DatabaseConfig {
            host: Some("h".to_owned()),
            port: Some(5433),
            path: Some(PathBuf::from("a.db")),
            ..DatabaseConfig::default()
        };
        let out = base.merge_overlay(&DatabaseConfig::postgres_url("postgres://x/db"));
        assert_eq!(out.host, None);
        assert_eq!(out.port, None);
        assert_eq!(out.path, None);
        assert_eq!(out.url.as_deref(), Some("postgres://x/db"));
        assert_eq!(out.backend, Some(DbBackend::Postgres));

        let with_url = DatabaseConfig::postgres_url("postgres://x/db");
        let overlay = DatabaseConfig {
            host: Some("h2".to_owned()),
            ..DatabaseConfig::default()
        };
        let out = with_url.merge_overlay(&overlay);
        assert_eq!(out.url, None);
        assert_eq!(out.host.as_deref(), Some("h2"));
    }

    #[test]
    fn merge_ignores_empty_overlay_strings() {
        let base = DatabaseConfig {
            host: Some("h".to_owned()),
            password: Some("pw".to_owned()),
            max_connections: Some(3),
            auto_migrate: Some(true),
            ..DatabaseConfig::default()
        };
        let overlay = DatabaseConfig {
            host: Some("  ".to_owned()),
            password: Some(String::new()),
            max_connections: Some(9),
            auto_migrate: Some(false),
            ..DatabaseConfig::default()
        };
        let out = base.merge_overlay(&overlay);
        assert_eq!(out.host.as_deref(), Some("h"));
        assert_eq!(out.password.as_deref(), Some("pw"));
        assert_eq!(out.max_connections, Some(9));
        assert_eq!(out.auto_migrate, Some(false));
    }

    #[test]
    fn resolve_backend_inference_and_errors() {
        let (path, url, max, timeout, migrate) = sqlite_resolved(&DatabaseConfig::default());
        assert_eq!(path, Some(home().join("auth.db")));
        assert_eq!(url, None);
        assert_eq!(max, 5);
        assert_eq!(timeout, Duration::from_secs(10));
        assert!(migrate);

        let mismatch = DatabaseConfig {
            backend: Some(DbBackend::Sqlite),
            url: Some("postgres://u:secret@h/db".to_owned()),
            ..DatabaseConfig::default()
        };
        let err = mismatch.resolve(&home()).unwrap_err().to_string();
        assert!(err.contains("database config mismatch"), "{err}");
        assert!(!err.contains("secret"), "{err}");

        let unknown = DatabaseConfig {
            url: Some("mysql://x".to_owned()),
            ..DatabaseConfig::default()
        };
        let err = unknown.resolve(&home()).unwrap_err().to_string();
        assert!(err.contains("cannot infer database backend"), "{err}");

        let host_only = DatabaseConfig {
            host: Some("db".to_owned()),
            ..DatabaseConfig::default()
        };
        let (dsn, schema, max) = pg_resolved(&host_only);
        assert_eq!(dsn, "postgres://db:5432/?sslmode=disable");
        assert_eq!(schema, "public");
        assert_eq!(max, 16);

        let bare_pg = DatabaseConfig {
            backend: Some(DbBackend::Postgres),
            ..DatabaseConfig::default()
        };
        let err = bare_pg.resolve(&home()).unwrap_err().to_string();
        assert!(err.contains("without connection details"), "{err}");
    }

    #[test]
    fn resolve_sqlite_paths() {
        let (path, ..) = sqlite_resolved(&DatabaseConfig::sqlite("rel/x.db"));
        assert_eq!(path, Some(home().join("rel/x.db")));
        let (path, ..) = sqlite_resolved(&DatabaseConfig::sqlite("/abs/x.db"));
        assert_eq!(path, Some(PathBuf::from("/abs/x.db")));
        let (path, url, ..) = sqlite_resolved(&DatabaseConfig::sqlite(":memory:"));
        assert_eq!(path, None);
        assert_eq!(url.as_deref(), Some("sqlite::memory:"));

        let by_url = |u: &str| {
            sqlite_resolved(&DatabaseConfig {
                url: Some(u.to_owned()),
                ..DatabaseConfig::default()
            })
        };
        let (path, url, ..) = by_url("sqlite://data/x.db?mode=rwc");
        assert_eq!(path, Some(PathBuf::from("data/x.db")));
        assert_eq!(url.as_deref(), Some("sqlite://data/x.db?mode=rwc"));
        assert_eq!(by_url("sqlite://?mode=memory").0, None);
        assert_eq!(by_url("sqlite:").0, None);
    }

    #[test]
    fn resolve_clamps_and_schema() {
        let cfg = DatabaseConfig {
            max_connections: Some(0),
            acquire_timeout_secs: Some(0),
            ..DatabaseConfig::default()
        };
        let (_, _, max, timeout, _) = sqlite_resolved(&cfg);
        assert_eq!(max, 1);
        assert_eq!(timeout, Duration::from_secs(1));

        let bad_schema = DatabaseConfig {
            schema: Some("bad-name".to_owned()),
            ..DatabaseConfig::postgres_url("postgres://h/db")
        };
        assert!(bad_schema.resolve(&home()).is_err());
    }

    #[test]
    fn infer_backend_from_url_cases() {
        assert_eq!(
            infer_backend_from_url("host=localhost dbname=x"),
            Some(DbBackend::Postgres)
        );
        assert_eq!(
            infer_backend_from_url("SQLITE:foo.db"),
            Some(DbBackend::Sqlite)
        );
        assert_eq!(
            infer_backend_from_url(" postgres://h "),
            Some(DbBackend::Postgres)
        );
        assert_eq!(infer_backend_from_url("mysql://x"), None);
    }

    #[test]
    fn validate_schema_edges() {
        assert!(validate_pg_schema(&"a".repeat(63)).is_ok());
        assert!(validate_pg_schema(&"a".repeat(64)).is_err());
        assert_eq!(validate_pg_schema(" abc ").unwrap(), "abc");
        assert!(validate_pg_schema("_x").is_ok());
        assert!(validate_pg_schema("a-b").is_err());
        assert!(validate_pg_schema("é").is_err());
    }

    #[test]
    fn build_dsn_defaults_and_ipv6() {
        assert_eq!(
            build_postgres_dsn_from_parts(None, None, None, None, None, None).unwrap(),
            "postgres://127.0.0.1:5432/?sslmode=disable"
        );
        assert_eq!(
            build_postgres_dsn_from_parts(Some("::1"), None, None, None, None, None).unwrap(),
            "postgres://[::1]:5432/?sslmode=disable"
        );
        let dsn = build_postgres_dsn_from_parts(None, None, None, Some("pw"), None, None).unwrap();
        assert!(!dsn.contains("pw"), "{dsn}");
        let err = build_postgres_dsn_from_parts(Some("bad host"), None, None, None, None, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("invalid postgres host"), "{err}");
    }

    #[test]
    fn redact_dsn_extra() {
        assert_eq!(redact_dsn("  "), "");
        assert_eq!(redact_dsn("sqlite:///x.db"), "sqlite:///x.db");
        assert_eq!(redact_dsn("postgres://u@h/db"), "postgres://u@h/db");
        assert_eq!(redact_dsn("PASSWORD=x host=h"), "PASSWORD=**** host=h");
        assert_eq!(
            redact_dsn(r#"password="a\"b c" host=h"#),
            "password=**** host=h"
        );
    }
}
