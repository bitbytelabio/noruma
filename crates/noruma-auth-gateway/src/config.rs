//! Gateway TOML configuration (`$NORUMA_HOME/gateway.toml`) and DB settings precedence.
//!
//! Resolution order for `[database]`:
//! 1. CLI flags (`--db-backend`, `--db-url`, `--db-path`, `--db-schema`)
//! 2. Environment variables (`NORUMA_DB_*`, `NORUMA_PG_*`)
//! 3. `$NORUMA_HOME/gateway.toml` `[database]`
//! 4. Default SQLite at `$NORUMA_HOME/auth.db`

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use noruma_auth::DatabaseConfig;
use serde::Deserialize;

use crate::error::{GatewayError, Result};

/// Filename inside `$NORUMA_HOME` holding gateway settings.
pub const GATEWAY_CONFIG_FILE: &str = "gateway.toml";

/// Parsed contents of `$NORUMA_HOME/gateway.toml`.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct GatewayConfig {
    /// Advertise extended model windows by default.
    pub extended_context: bool,
    /// Database backend settings (`sqlite` or `postgres`).
    pub database: DatabaseConfig,
    /// Optional per-provider model allowlists (`anthropic`, `openai-codex`).
    pub models: HashMap<String, Vec<String>>,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            extended_context: true,
            database: DatabaseConfig::default(),
            models: HashMap::new(),
        }
    }
}

impl GatewayConfig {
    /// Path to `gateway.toml` under `home`.
    pub fn path(home: &Path) -> PathBuf {
        home.join(GATEWAY_CONFIG_FILE)
    }

    /// Parses a TOML configuration string.
    pub fn parse(input: &str) -> Result<GatewayConfig> {
        toml::from_str(input).map_err(|e| GatewayError::config_parse(GATEWAY_CONFIG_FILE, e))
    }

    /// Loads `$home/gateway.toml`.
    ///
    /// A missing file yields [`GatewayConfig::default`]. An unreadable or malformed file fails
    /// closed with an error so a typo in `[database]` never silently redirects credentials to
    /// another backend.
    pub fn load(home: &Path) -> Result<GatewayConfig> {
        let path = Self::path(home);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Ok(GatewayConfig::default());
            }
            Err(err) => {
                return Err(GatewayError::io(format!("read {}", path.display()), err));
            }
        };
        toml::from_str(&text).map_err(|e| GatewayError::config_parse(path.display().to_string(), e))
    }

    /// Resolves effective [`DatabaseConfig`] with precedence: `file < env < cli`.
    pub fn resolve_database(&self, cli_overlay: &DatabaseConfig) -> Result<DatabaseConfig> {
        let env_overlay = DatabaseConfig::from_env()?;
        Ok(resolve_database_config(
            &self.database,
            &env_overlay,
            cli_overlay,
        ))
    }
}

/// Combines file, environment, and CLI [`DatabaseConfig`] layers (`file < env < cli`).
pub fn resolve_database_config(
    file: &DatabaseConfig,
    env: &DatabaseConfig,
    cli: &DatabaseConfig,
) -> DatabaseConfig {
    file.merge_overlay(env).merge_overlay(cli)
}

#[cfg(test)]
mod tests {
    use noruma_auth::DbBackend;

    use super::*;

    #[test]
    fn parses_database_dsn_and_models_sections() {
        let raw = r#"
[database]
backend = "postgres"
url = "postgres://postgres:secret@127.0.0.1:5432/sato?sslmode=disable"
schema = "noruma_auth"
max_connections = 12

[models]
anthropic = ["claude-sonnet-4-6", "claude-custom"]
"openai-codex" = [
  'gpt-6-luna', # cheapest
  "gpt-5.3-codex",
]
[other]
anthropic = ["ignored"]
"#;
        let cfg = GatewayConfig::parse(raw).expect("valid gateway.toml");
        assert_eq!(crate::models::parse_gateway_toml_models(raw), cfg.models);
        assert_eq!(cfg.database.backend, Some(DbBackend::Postgres));
        assert_eq!(cfg.database.schema.as_deref(), Some("noruma_auth"));
        assert_eq!(cfg.database.max_connections, Some(12));
        assert_eq!(
            cfg.models.get("anthropic").unwrap(),
            &vec!["claude-sonnet-4-6".to_owned(), "claude-custom".to_owned()]
        );
        assert_eq!(
            cfg.models.get("openai-codex").unwrap(),
            &vec!["gpt-6-luna".to_owned(), "gpt-5.3-codex".to_owned()]
        );
    }

    #[test]
    fn parses_sato_style_postgres_components_and_cli_overrides_precedence() {
        let raw = r#"
[database]
host = "127.0.0.1"
port = 32768
user = "postgres"
password = "sato"
dbname = "sato"
sslmode = "disable"
"#;
        let file = GatewayConfig::parse(raw)
            .expect("valid components")
            .database;
        let env = DatabaseConfig::from_env_with(|k| match k {
            "NORUMA_DB_SCHEMA" => Some("auth_env".to_owned()),
            _ => None,
        })
        .expect("env");
        let cli = DatabaseConfig::sqlite("/tmp/override.db");

        // File + env keeps Postgres components and applies env schema.
        let file_env = resolve_database_config(&file, &env, &DatabaseConfig::default());
        assert_eq!(file_env.host.as_deref(), Some("127.0.0.1"));
        assert_eq!(file_env.schema.as_deref(), Some("auth_env"));

        // CLI switching to SQLite cleanly clears Postgres fields.
        let final_cfg = resolve_database_config(&file, &env, &cli);
        assert_eq!(final_cfg.backend, Some(DbBackend::Sqlite));
        assert_eq!(final_cfg.path, Some(PathBuf::from("/tmp/override.db")));
        assert!(final_cfg.host.is_none());
        assert!(final_cfg.schema.is_none());
    }

    #[test]
    fn invalid_toml_fails_closed() {
        assert!(GatewayConfig::parse("[database\nbackend = \"sqlite\"").is_err());
    }
}
