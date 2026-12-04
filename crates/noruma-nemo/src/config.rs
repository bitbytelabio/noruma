//! Configuration, database backend resolution, scoping, and dynamic recall weights for `noruma-nemo`.
//!
//! Environment variables prefer the `NEMO_*` prefix and fall back to `MNEMOPI_*` when unset.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::LazyLock;
use std::time::Duration;

use noruma_llm::noruma_home;
use regex::Regex;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::error::{NemoError, Result};

/// Default SQLite pool size (WAL supports concurrent readers alongside one writer).
pub const DEFAULT_SQLITE_MAX_CONNECTIONS: u32 = 5;
/// Default PostgreSQL pool size.
pub const DEFAULT_POSTGRES_MAX_CONNECTIONS: u32 = 16;
/// Default pool acquire timeout in seconds.
pub const DEFAULT_ACQUIRE_TIMEOUT_SECS: u64 = 10;
/// Default PostgreSQL schema name.
pub const DEFAULT_POSTGRES_SCHEMA: &str = "public";
/// Default bank name when unset.
pub const DEFAULT_BANK: &str = "default";
/// Default content preview character cap in recall results.
pub const DEFAULT_CONTENT_PREVIEW_CHARS: usize = 500;
/// Default English local embedding model.
pub const DEFAULT_EN_EMBEDDING_MODEL: &str = "BAAI/bge-base-en-v1.5";
/// Default multilingual local embedding model.
pub const DEFAULT_MULTILINGUAL_EMBEDDING_MODEL: &str = "intfloat/multilingual-e5-large";

static LIBPQ_SECRET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)\b((?:ssl)?password)\s*=\s*(?:'(?:\\.|[^'])*'|"(?:\\.|[^"])*"|\S+)"#)
        .expect("libpq secret regex")
});

static LIBPQ_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:host|hostaddr|port|dbname|user|password|sslmode)\s*=")
        .expect("libpq key regex")
});

static PG_SCHEMA_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}$").expect("pg schema identifier regex")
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
    type Err = NemoError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sqlite" | "sqlite3" => Ok(DbBackend::Sqlite),
            "postgres" | "postgresql" | "pg" => Ok(DbBackend::Postgres),
            other => Err(NemoError::unsupported_backend(format!(
                "unsupported nemo database backend {other:?} (expected \"sqlite\" or \"postgres\")"
            ))),
        }
    }
}

/// Database backend configuration mirroring `noruma-auth::DatabaseConfig`.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DatabaseConfig {
    pub backend: Option<DbBackend>,
    #[serde(alias = "dsn")]
    pub url: Option<String>,
    pub path: Option<PathBuf>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub user: Option<String>,
    pub password: Option<String>,
    pub dbname: Option<String>,
    pub sslmode: Option<String>,
    pub schema: Option<String>,
    pub max_connections: Option<u32>,
    pub acquire_timeout_secs: Option<u64>,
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

/// Concrete resolved database target.
#[derive(Clone, Debug)]
pub enum ResolvedDatabase {
    Sqlite {
        path: Option<PathBuf>,
        url: Option<String>,
        max_connections: u32,
        acquire_timeout: Duration,
        auto_migrate: bool,
    },
    Postgres {
        dsn: String,
        schema: String,
        max_connections: u32,
        acquire_timeout: Duration,
        auto_migrate: bool,
    },
}

/// Validates a PostgreSQL schema identifier against `^[a-zA-Z_][a-zA-Z0-9_]{0,62}$`.
pub fn validate_pg_schema(schema: &str) -> Result<String> {
    let trimmed = schema.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_POSTGRES_SCHEMA.to_owned());
    }
    if !PG_SCHEMA_RE.is_match(trimmed) {
        return Err(NemoError::invalid_config(format!(
            "invalid PostgreSQL schema {trimmed:?}: must match ^[a-zA-Z_][a-zA-Z0-9_]{{0,62}}$"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Redacts passwords in SQL URLs or libpq DSNs before logging or error formatting.
pub fn redact_dsn(raw: &str) -> String {
    if let Ok(mut u) = Url::parse(raw) {
        if u.password().is_some() {
            let _ = u.set_password(Some("****"));
        }
        return u.to_string();
    }
    if LIBPQ_KEY_RE.is_match(raw) {
        return LIBPQ_SECRET_RE.replace_all(raw, "$1=****").into_owned();
    }
    raw.to_owned()
}

/// Expands a leading `~` or `~/` path against the user's home directory.
pub fn expand_tilde(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if s == "~" {
        return dirs::home_dir().unwrap_or_else(|| path.to_path_buf());
    }
    if let Some(rest) = s.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    path.to_path_buf()
}

/// Default SQLite DB path: `$NORUMA_HOME/nemo/nemo.db`.
pub fn default_sqlite_path(home: &Path) -> PathBuf {
    home.join("nemo").join("nemo.db")
}

impl DatabaseConfig {
    /// Convenience builder for an in-memory SQLite database (tests / ephemeral sessions).
    pub fn sqlite_memory() -> Self {
        Self {
            backend: Some(DbBackend::Sqlite),
            url: Some("sqlite::memory:".to_owned()),
            max_connections: Some(1),
            ..Self::default()
        }
    }

    /// Convenience builder for a file-backed SQLite database.
    pub fn sqlite_path(path: impl Into<PathBuf>) -> Self {
        Self {
            backend: Some(DbBackend::Sqlite),
            path: Some(path.into()),
            ..Self::default()
        }
    }

    /// Convenience builder for a PostgreSQL database URL/DSN.
    pub fn postgres_url(url: impl Into<String>, schema: Option<String>) -> Self {
        Self {
            backend: Some(DbBackend::Postgres),
            url: Some(url.into()),
            schema,
            ..Self::default()
        }
    }

    /// Resolves this configuration against `home` (`$NORUMA_HOME`) and optional `NEMO_DB_*` env vars.
    pub fn resolve(&self, home: &Path, read_env: bool) -> Result<ResolvedDatabase> {
        let env_backend = if read_env {
            env_opt("NEMO_DB_BACKEND", None)
                .map(|v| DbBackend::from_str(&v))
                .transpose()?
        } else {
            None
        };
        let url = self
            .url
            .clone()
            .or_else(|| read_env.then(|| env_opt("NEMO_DB_URL", None)).flatten());
        let path = self.path.clone().or_else(|| {
            read_env
                .then(|| env_opt("NEMO_DB_PATH", Some("MNEMOPI_DB_PATH")))
                .flatten()
                .map(PathBuf::from)
        });
        let schema_raw = self
            .schema
            .clone()
            .or_else(|| read_env.then(|| env_opt("NEMO_DB_SCHEMA", None)).flatten());

        let has_pg_components = self.host.is_some() || self.dbname.is_some() || self.user.is_some();
        let inferred_backend = self.backend.or(env_backend).unwrap_or_else(|| {
            if let Some(u) = &url {
                let lower = u.trim().to_ascii_lowercase();
                if lower.starts_with("postgres://")
                    || lower.starts_with("postgresql://")
                    || LIBPQ_KEY_RE.is_match(u)
                {
                    return DbBackend::Postgres;
                }
            }
            if has_pg_components {
                DbBackend::Postgres
            } else {
                DbBackend::Sqlite
            }
        });

        let acquire_timeout = Duration::from_secs(
            self.acquire_timeout_secs
                .unwrap_or(DEFAULT_ACQUIRE_TIMEOUT_SECS)
                .max(1),
        );
        let auto_migrate = self.auto_migrate.unwrap_or(true);

        match inferred_backend {
            DbBackend::Sqlite => {
                let max_connections = self
                    .max_connections
                    .unwrap_or(DEFAULT_SQLITE_MAX_CONNECTIONS)
                    .max(1);
                if let Some(u) = url {
                    return Ok(ResolvedDatabase::Sqlite {
                        path: None,
                        url: Some(u),
                        max_connections,
                        acquire_timeout,
                        auto_migrate,
                    });
                }
                let resolved_path = match path {
                    Some(p) => {
                        let expanded = expand_tilde(&p);
                        if expanded.is_absolute() {
                            expanded
                        } else {
                            home.join(expanded)
                        }
                    }
                    None => default_sqlite_path(home),
                };
                Ok(ResolvedDatabase::Sqlite {
                    path: Some(resolved_path),
                    url: None,
                    max_connections,
                    acquire_timeout,
                    auto_migrate,
                })
            }
            DbBackend::Postgres => {
                let schema =
                    validate_pg_schema(schema_raw.as_deref().unwrap_or(DEFAULT_POSTGRES_SCHEMA))?;
                let max_connections = self
                    .max_connections
                    .unwrap_or(DEFAULT_POSTGRES_MAX_CONNECTIONS)
                    .max(1);
                let dsn = match url {
                    Some(u) => u,
                    None => build_pg_dsn_from_components(self)?,
                };
                Ok(ResolvedDatabase::Postgres {
                    dsn,
                    schema,
                    max_connections,
                    acquire_timeout,
                    auto_migrate,
                })
            }
        }
    }
}

fn libpq_quote(val: &str) -> Result<String> {
    if val.contains('\0') {
        return Err(NemoError::invalid_config(
            "postgres DSN component must not contain NUL bytes",
        ));
    }
    let mut out = String::with_capacity(val.len() + 2);
    out.push('\'');
    for ch in val.chars() {
        if ch == '\\' || ch == '\'' {
            out.push('\\');
        }
        out.push(ch);
    }
    out.push('\'');
    Ok(out)
}

fn build_pg_dsn_from_components(cfg: &DatabaseConfig) -> Result<String> {
    let host = cfg
        .host
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| NemoError::invalid_config("postgres backend requires `url` or `host`"))?;
    let mut parts = vec![format!("host={}", libpq_quote(host)?)];
    if let Some(port) = cfg.port {
        parts.push(format!("port={port}"));
    }
    if let Some(user) = &cfg.user
        && !user.is_empty()
    {
        parts.push(format!("user={}", libpq_quote(user)?));
    }
    if let Some(pass) = &cfg.password
        && !pass.is_empty()
    {
        parts.push(format!("password={}", libpq_quote(pass)?));
    }
    if let Some(dbname) = &cfg.dbname
        && !dbname.is_empty()
    {
        parts.push(format!("dbname={}", libpq_quote(dbname)?));
    }
    if let Some(sslmode) = &cfg.sslmode
        && !sslmode.is_empty()
    {
        parts.push(format!("sslmode={}", libpq_quote(sslmode)?));
    }
    Ok(parts.join(" "))
}

/// Bank isolation mode matching OMP's `mnemopi.scoping`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Scoping {
    Global,
    #[default]
    PerProject,
    PerProjectTagged,
}

impl Scoping {
    pub fn supports_global_scope(self) -> bool {
        matches!(self, Scoping::Global | Scoping::PerProjectTagged)
    }
}

/// Built-in local embedding model family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EmbeddingVariant {
    #[default]
    En,
    Multilingual,
}

impl EmbeddingVariant {
    pub fn default_model(self) -> &'static str {
        match self {
            EmbeddingVariant::En => DEFAULT_EN_EMBEDDING_MODEL,
            EmbeddingVariant::Multilingual => DEFAULT_MULTILINGUAL_EMBEDDING_MODEL,
        }
    }
}

/// LLM execution mode for fact extraction and consolidation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LlmMode {
    /// Use the host-supplied `noruma_llm::Provider` or async callback (falls back to heuristics when unset).
    #[default]
    Host,
    /// Call an OpenAI-compatible remote chat completions endpoint.
    Remote,
    /// Disable LLM calls; use deterministic heuristics only.
    None,
}

/// Auto-recall candidate judge mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RecallRelevanceMode {
    #[default]
    Off,
    Auto,
    On,
}

/// Veracity and episodic degradation tier multipliers applied during standard hybrid recall.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeightsConfig {
    pub stated: f64,
    pub unknown: f64,
    pub inferred: f64,
    pub imported: f64,
    pub tool: f64,
    pub tier1: f64,
    pub tier2: f64,
    pub tier3: f64,
}

impl Default for WeightsConfig {
    fn default() -> Self {
        Self {
            stated: 1.0,
            unknown: 0.8,
            inferred: 0.7,
            imported: 0.6,
            tool: 0.5,
            tier1: 1.0,
            tier2: 0.85,
            tier3: 0.7,
        }
    }
}

impl WeightsConfig {
    /// Reads live multipliers from `NEMO_*_WEIGHT` (falling back to `MNEMOPI_*_WEIGHT`, then defaults).
    pub fn from_env_with_defaults(base: WeightsConfig) -> Self {
        Self {
            stated: env_f64("NEMO_STATED_WEIGHT", Some("MNEMOPI_STATED_WEIGHT"))
                .unwrap_or(base.stated),
            unknown: env_f64("NEMO_UNKNOWN_WEIGHT", Some("MNEMOPI_UNKNOWN_WEIGHT"))
                .unwrap_or(base.unknown),
            inferred: env_f64("NEMO_INFERRED_WEIGHT", Some("MNEMOPI_INFERRED_WEIGHT"))
                .unwrap_or(base.inferred),
            imported: env_f64("NEMO_IMPORTED_WEIGHT", Some("MNEMOPI_IMPORTED_WEIGHT"))
                .unwrap_or(base.imported),
            tool: env_f64("NEMO_TOOL_WEIGHT", Some("MNEMOPI_TOOL_WEIGHT")).unwrap_or(base.tool),
            tier1: env_f64("NEMO_TIER1_WEIGHT", Some("MNEMOPI_TIER1_WEIGHT")).unwrap_or(base.tier1),
            tier2: env_f64("NEMO_TIER2_WEIGHT", Some("MNEMOPI_TIER2_WEIGHT")).unwrap_or(base.tier2),
            tier3: env_f64("NEMO_TIER3_WEIGHT", Some("MNEMOPI_TIER3_WEIGHT")).unwrap_or(base.tier3),
        }
    }

    pub fn tier_weight(&self, tier: i32) -> f64 {
        match tier {
            ..=1 => self.tier1,
            2 => self.tier2,
            _ => self.tier3,
        }
    }
}

/// Complete runtime configuration for `noruma-nemo`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct NemoConfig {
    pub database: DatabaseConfig,
    /// Shared base bank name (defaults to `"default"`).
    pub bank: String,
    /// Bank scoping policy (`global` | `per-project` | `per-project-tagged`).
    pub scoping: Scoping,
    /// Project working directory used to derive project bank names.
    pub cwd: Option<PathBuf>,
    /// Optional `$NORUMA_HOME` override.
    pub home_dir: Option<PathBuf>,
    /// Inject `<memories>` on the first model turn.
    pub auto_recall: bool,
    /// Optional relevance judge mode (`off` | `auto` | `on`).
    pub recall_relevance: RecallRelevanceMode,
    /// Automatically retain completed turns.
    pub auto_retain: bool,
    /// Minimum user turns between automatic retain writes.
    pub retain_every_n_turns: usize,
    /// Enable 5-voice RRF Polyphonic Recall (`NEMO_POLYPHONIC_RECALL` overrides when env reading enabled).
    pub polyphonic_recall: bool,
    /// Enable 5-minute option-keyed Enhanced Recall Cache (`NEMO_ENHANCED_RECALL` overrides).
    pub enhanced_recall: bool,
    /// Eagerly ingest `EpisodicGraph` edges on `remember()` (`NEMO_PROACTIVE_LINKING` overrides).
    pub proactive_linking: bool,
    /// Max memories injected into `<memories>` prompt block.
    pub recall_limit: usize,
    /// Prior user-bounded turns composed into auto-recall query.
    pub recall_context_turns: usize,
    /// Max composed auto-recall query chars.
    pub recall_max_query_chars: usize,
    /// Approximate token budget for `<memories>` prompt injection.
    pub injection_token_limit: usize,
    /// Preview clip length in `recall` tool results (`0` disables clipping).
    pub content_preview_chars: usize,
    /// Working memory TTL in hours (age gate for consolidation is `ttl / 2`).
    pub working_memory_ttl_hours: u64,
    /// Force FTS/lexical-only recall (disable dense embeddings).
    pub no_embeddings: bool,
    /// Local embedding variant (`en` | `multilingual`).
    pub embedding_variant: EmbeddingVariant,
    /// Explicit embedding model override.
    pub embedding_model: Option<String>,
    /// OpenAI-compatible remote embeddings endpoint (e.g. `https://api.openai.com/v1/embeddings`).
    pub embedding_api_url: Option<String>,
    /// API key for remote embeddings endpoint.
    pub embedding_api_key: Option<String>,
    /// Prefix prepended ONLY to recall queries (not stored passages).
    pub embedding_query_prefix: Option<String>,
    /// Send `input_type: "query" | "passage"` on OpenAI-compatible embedding requests (NVIDIA NIM).
    pub embedding_input_type: bool,
    /// Cache directory for local ONNX `fastembed` models.
    pub fastembed_cache_dir: Option<PathBuf>,
    /// LLM mode for extraction and consolidation.
    pub llm_mode: LlmMode,
    /// Remote OpenAI-compatible LLM base URL (`llm_mode == Remote`).
    pub llm_base_url: Option<String>,
    /// Remote LLM API key.
    pub llm_api_key: Option<String>,
    /// Remote LLM model ID.
    pub llm_model: Option<String>,
    /// Optional extraction prompt template (`{text}`, `{lang}`).
    pub extraction_prompt: Option<String>,
    /// Optional consolidation prompt template (`{memories}`, `{source}`, `{memory_count}`).
    pub consolidation_prompt: Option<String>,
    /// Base veracity and tier ranking weights.
    pub weights: WeightsConfig,
    /// Whether runtime env vars (`NEMO_*` / `MNEMOPI_*`) override config fields on each recall.
    pub read_env: bool,
    /// Declared lexical synonyms (`word -> [synonyms]`).
    pub synonyms: HashMap<String, Vec<String>>,
}

impl Default for NemoConfig {
    fn default() -> Self {
        Self {
            database: DatabaseConfig::default(),
            bank: DEFAULT_BANK.to_owned(),
            scoping: Scoping::PerProject,
            cwd: None,
            home_dir: None,
            auto_recall: true,
            recall_relevance: RecallRelevanceMode::Off,
            auto_retain: true,
            retain_every_n_turns: 4,
            polyphonic_recall: false,
            enhanced_recall: false,
            proactive_linking: false,
            recall_limit: 8,
            recall_context_turns: 3,
            recall_max_query_chars: 4_000,
            injection_token_limit: 5_000,
            content_preview_chars: DEFAULT_CONTENT_PREVIEW_CHARS,
            working_memory_ttl_hours: 24,
            no_embeddings: false,
            embedding_variant: EmbeddingVariant::En,
            embedding_model: None,
            embedding_api_url: None,
            embedding_api_key: None,
            embedding_query_prefix: None,
            embedding_input_type: false,
            fastembed_cache_dir: None,
            llm_mode: LlmMode::Host,
            llm_base_url: None,
            llm_api_key: None,
            llm_model: None,
            extraction_prompt: None,
            consolidation_prompt: None,
            weights: WeightsConfig::default(),
            read_env: true,
            synonyms: HashMap::new(),
        }
    }
}

impl NemoConfig {
    /// Returns the effective `noruma` home directory.
    pub fn resolved_home(&self) -> PathBuf {
        self.home_dir.clone().unwrap_or_else(noruma_home)
    }

    /// Returns the effective embedding model name following precedence:
    /// explicit setting > `NEMO_EMBEDDING_MODEL` / `MNEMOPI_EMBEDDING_MODEL` > variant default.
    pub fn resolved_embedding_model(&self) -> String {
        if let Some(m) = &self.embedding_model
            && !m.trim().is_empty()
        {
            return m.trim().to_owned();
        }
        if self.read_env
            && let Some(m) = env_opt("NEMO_EMBEDDING_MODEL", Some("MNEMOPI_EMBEDDING_MODEL"))
        {
            return m;
        }
        self.embedding_variant.default_model().to_owned()
    }

    /// Returns the effective query prefix (explicit setting > `NEMO_EMBEDDING_QUERY_PREFIX`).
    pub fn resolved_embedding_query_prefix(&self) -> Option<String> {
        self.embedding_query_prefix.clone().or_else(|| {
            self.read_env
                .then(|| {
                    env_opt(
                        "NEMO_EMBEDDING_QUERY_PREFIX",
                        Some("MNEMOPI_EMBEDDING_QUERY_PREFIX"),
                    )
                })
                .flatten()
        })
    }

    /// Returns the effective fastembed cache directory (`$XDG_CACHE_HOME/noruma/fastembed` or
    /// `$NORUMA_HOME/cache/fastembed`).
    pub fn resolved_fastembed_cache_dir(&self) -> PathBuf {
        if let Some(dir) = &self.fastembed_cache_dir {
            return expand_tilde(dir);
        }
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
            && !xdg.trim().is_empty()
        {
            return PathBuf::from(xdg).join("noruma").join("fastembed");
        }
        self.resolved_home().join("cache").join("fastembed")
    }

    /// Effective polyphonic recall toggle (env overrides instance when `read_env` is true).
    pub fn effective_polyphonic_recall(&self) -> bool {
        if self.read_env
            && let Some(v) = env_bool("NEMO_POLYPHONIC_RECALL", Some("MNEMOPI_POLYPHONIC_RECALL"))
        {
            return v;
        }
        self.polyphonic_recall
    }

    /// Effective enhanced recall cache toggle.
    pub fn effective_enhanced_recall(&self) -> bool {
        if self.read_env
            && let Some(v) = env_bool("NEMO_ENHANCED_RECALL", Some("MNEMOPI_ENHANCED_RECALL"))
        {
            return v;
        }
        self.enhanced_recall
    }

    /// Effective proactive graph-linking toggle on `remember()`.
    pub fn effective_proactive_linking(&self) -> bool {
        if self.read_env
            && let Some(v) = env_bool("NEMO_PROACTIVE_LINKING", Some("MNEMOPI_PROACTIVE_LINKING"))
        {
            return v;
        }
        self.proactive_linking
    }

    /// Effective recall weights (reading live env overrides when `read_env` is true).
    pub fn effective_weights(&self) -> WeightsConfig {
        if self.read_env {
            WeightsConfig::from_env_with_defaults(self.weights)
        } else {
            self.weights
        }
    }
}

pub(crate) fn env_opt(primary: &str, fallback: Option<&str>) -> Option<String> {
    if let Ok(v) = std::env::var(primary)
        && !v.trim().is_empty()
    {
        return Some(v.trim().to_owned());
    }
    if let Some(fb) = fallback
        && let Ok(v) = std::env::var(fb)
        && !v.trim().is_empty()
    {
        return Some(v.trim().to_owned());
    }
    None
}

pub(crate) fn env_bool(primary: &str, fallback: Option<&str>) -> Option<bool> {
    let raw = env_opt(primary, fallback)?;
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

pub(crate) fn env_f64(primary: &str, fallback: Option<&str>) -> Option<f64> {
    let raw = env_opt(primary, fallback)?;
    raw.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_pg_schema_and_redacts_dsns() {
        assert_eq!(validate_pg_schema("noruma_nemo").unwrap(), "noruma_nemo");
        assert!(validate_pg_schema("bad-schema; DROP TABLE x").is_err());
        assert_eq!(
            redact_dsn("postgres://user:secret123@127.0.0.1:5432/db"),
            "postgres://user:****@127.0.0.1:5432/db"
        );
        assert_eq!(
            redact_dsn("host=localhost user=pg password=topsecret dbname=nemo"),
            "host=localhost user=pg password=**** dbname=nemo"
        );
    }

    #[test]
    fn tier_weight_buckets() {
        let w = WeightsConfig {
            tier1: 0.1,
            tier2: 0.2,
            tier3: 0.3,
            ..WeightsConfig::default()
        };
        for t in [-4, 0, 1] {
            assert_eq!(w.tier_weight(t), 0.1, "tier {t}");
        }
        assert_eq!(w.tier_weight(2), 0.2);
        assert_eq!(w.tier_weight(3), 0.3);
        assert_eq!(w.tier_weight(9), 0.3);
    }

    #[test]
    fn build_pg_dsn_quotes_components_against_injection() {
        let cfg = DatabaseConfig {
            host: Some("db.local".into()),
            port: Some(5432),
            user: Some("alice".into()),
            password: Some("p'w\\ host=evil.com".into()),
            dbname: Some("my db".into()),
            sslmode: Some("require".into()),
            ..DatabaseConfig::default()
        };
        let dsn = build_pg_dsn_from_components(&cfg).unwrap();
        assert_eq!(
            dsn,
            r"host='db.local' port=5432 user='alice' password='p\'w\\ host=evil.com' dbname='my db' sslmode='require'"
        );
        assert!(redact_dsn(&dsn).contains("password=****"));
        assert!(!redact_dsn(&dsn).contains("evil.com"));

        let bad = DatabaseConfig {
            host: Some("db\0evil".into()),
            ..DatabaseConfig::default()
        };
        assert!(build_pg_dsn_from_components(&bad).is_err());
    }
}
