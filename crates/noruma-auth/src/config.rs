//! Database backend settings, environment resolution, schema validation, and DSN redaction.
//!
//! Supports both standalone SQLite (default under `$NORUMA_HOME/auth.db`) and PostgreSQL
//! (via URL/libpq DSN or Fujin-compatible `host`/`port`/`user`/`password`/`dbname`/`sslmode`
//! component fields, with optional PostgreSQL schema isolation).

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;
use serde::{Deserialize, Serialize};
use url::Url;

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
    pub fn as_str(self) -> &'static str {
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
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sqlite" | "sqlite3" => Ok(DbBackend::Sqlite),
            "postgres" | "postgresql" | "pg" => Ok(DbBackend::Postgres),
            other => Err(format!(
                "unsupported database backend {other:?} (expected \"sqlite\" or \"postgres\")"
            )),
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
    pub fn from_env() -> Result<Self, String> {
        Self::from_env_with(|key| std::env::var(key).ok())
    }

    /// Same as [`Self::from_env`], reading from an injected environment lookup (for tests).
    pub fn from_env_with<F>(getenv: F) -> Result<Self, String>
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
                    format!("NORUMA_DB_MAX_CONNECTIONS {raw:?} is not a positive integer")
                })?;
                if n == 0 {
                    return Err("NORUMA_DB_MAX_CONNECTIONS must be >= 1".to_owned());
                }
                Some(n)
            }
            None => None,
        };

        let acquire_timeout_secs = match trimmed("NORUMA_DB_ACQUIRE_TIMEOUT_SECS") {
            Some(raw) => {
                let n = raw.parse::<u64>().map_err(|_| {
                    format!("NORUMA_DB_ACQUIRE_TIMEOUT_SECS {raw:?} is not a positive integer")
                })?;
                if n == 0 {
                    return Err("NORUMA_DB_ACQUIRE_TIMEOUT_SECS must be >= 1".to_owned());
                }
                Some(n)
            }
            None => None,
        };

        let host = trimmed("NORUMA_PG_HOST");
        let port = match trimmed("NORUMA_PG_PORT") {
            Some(raw) => {
                let p = raw
                    .parse::<u16>()
                    .map_err(|_| format!("NORUMA_PG_PORT {raw:?} is not a valid TCP port"))?;
                if p == 0 {
                    return Err(format!("NORUMA_PG_PORT {raw:?} is not a valid TCP port"));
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
    pub(crate) fn resolve(&self, home: &Path) -> Result<ResolvedDatabase, String> {
        let url_trimmed = non_empty(self.url.as_deref());
        let url_backend = url_trimmed.and_then(infer_backend_from_url);

        let backend = match self.backend {
            Some(explicit) => {
                if let Some(inferred) = url_backend
                    && inferred != explicit
                {
                    return Err(format!(
                        "database config mismatch: backend is {explicit} but url targets {inferred} ({})",
                        redact_dsn(url_trimmed.unwrap_or_default())
                    ));
                }
                explicit
            }
            None => {
                if let Some(inferred) = url_backend {
                    inferred
                } else if url_trimmed.is_some() {
                    return Err(format!(
                        "cannot infer database backend from url {}; set backend = \"sqlite\" or \"postgres\"",
                        redact_dsn(url_trimmed.unwrap_or_default())
                    ));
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
                    return Err(
                        "postgres backend configured without connection details: set database.url (or NORUMA_DB_URL) or host/user/dbname".to_owned(),
                    );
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
pub fn infer_backend_from_url(raw: &str) -> Option<DbBackend> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("postgres://")
        || lower.starts_with("postgresql://")
        || LIBPQ_KEY_RE.is_match(trimmed)
    {
        return Some(DbBackend::Postgres);
    }
    if lower.starts_with("sqlite:") {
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
pub fn validate_pg_schema(schema: &str) -> Result<String, String> {
    let s = schema.trim();
    if s.is_empty() || s.len() > 63 {
        return Err(format!(
            "invalid postgres schema {schema:?}: must be 1..=63 characters"
        ));
    }
    let mut bytes = s.bytes();
    let first = bytes.next().unwrap_or(0);
    if !(first.is_ascii_alphabetic() || first == b'_')
        || !bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(format!(
            "invalid postgres schema {schema:?}: only ASCII letters, digits, and '_' are allowed (starting with a letter or '_')"
        ));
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
) -> Result<String, String> {
    let host = non_empty(host).unwrap_or("127.0.0.1");
    let port = port.unwrap_or(5432);
    let dbname = non_empty(dbname).unwrap_or_default();
    let sslmode = non_empty(sslmode).unwrap_or("disable");

    let host_bracketed = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    let mut url = Url::parse(&format!("postgres://{host_bracketed}:{port}/"))
        .map_err(|e| format!("invalid postgres host {host:?}: {e}"))?;

    if let Some(u) = non_empty(user) {
        url.set_username(u)
            .map_err(|()| format!("invalid postgres username {u:?}"))?;
        if let Some(p) = password.filter(|p| !p.is_empty()) {
            url.set_password(Some(p))
                .map_err(|()| "invalid postgres password".to_owned())?;
        }
    }
    if !dbname.is_empty() {
        url.set_path(&format!("/{dbname}"));
    }
    url.query_pairs_mut().append_pair("sslmode", sslmode);
    Ok(url.into())
}

/// Returns a log-safe view of a database DSN with passwords masked as `****`.
pub fn redact_dsn(dsn: &str) -> String {
    let trimmed = dsn.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    if let Ok(mut u) = Url::parse(trimmed) {
        let scheme = u.scheme().to_ascii_lowercase();
        if scheme == "postgres" || scheme == "postgresql" {
            if u.password().is_some() {
                let _ = u.set_password(Some("****"));
            }
            let pairs: Vec<(String, String)> = u
                .query_pairs()
                .map(|(k, v)| {
                    let kl = k.to_ascii_lowercase();
                    if kl == "password" || kl == "sslpassword" {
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

    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("postgres://") || lower.starts_with("postgresql://") {
        // Fail closed on malformed postgres URLs that could embed raw user:pass@.
        return "postgres://[redacted]".to_owned();
    }

    LIBPQ_SECRET_RE.replace_all(trimmed, "$1=****").into_owned()
}
