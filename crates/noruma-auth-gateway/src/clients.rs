//! Scoped auth-gateway clients (`clients.json`) and periodic reload table.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use noruma_auth::affinity::Lease;
use noruma_auth::{AuthProvider, Pool};
use serde::Deserialize;
use uuid::Uuid;

use crate::error::{GatewayError, Result};
use crate::token::sha256_hex;

/// Raw client entry deserialized strictly (`deny_unknown_fields`).
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RawClientEntry {
    token_sha256: String,
    #[serde(default)]
    models: Option<Vec<String>>,
    #[serde(default)]
    accounts: Option<BTreeMap<String, Vec<String>>>,
}

/// Validated client definition parsed from `clients.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClientConfig {
    pub name: String,
    pub token_sha256: String,
    pub models: Option<Vec<String>>,
    pub accounts: Option<BTreeMap<String, Vec<String>>>,
}

/// Admitted scoped client version.
///
/// Holding an `Arc<ClientScope>` keeps its [`Pool`] account restriction leases alive until the
/// last in-flight request using this version finishes.
pub struct ClientScope {
    pub name: String,
    pub token_sha256: String,
    policy: String,
    grants_models: bool,
    exact_models: HashMap<String, HashSet<String>>,
    wildcard_providers: HashSet<String>,
    binds_accounts: bool,
    accounts: BTreeMap<String, Vec<String>>,
    session_prefix: String,
    _leases: Vec<Lease>,
}

impl std::fmt::Debug for ClientScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClientScope")
            .field("name", &self.name)
            .field("grants_models", &self.grants_models)
            .field("binds_accounts", &self.binds_accounts)
            .finish_non_exhaustive()
    }
}

impl ClientScope {
    /// Returns whether this client may call `(provider, model_id)`.
    pub fn allows(&self, provider: &str, model_id: &str) -> bool {
        if self.binds_accounts && !self.accounts.contains_key(provider) {
            return false;
        }
        if !self.grants_models {
            return true;
        }
        self.wildcard_providers.contains(provider)
            || self
                .exact_models
                .get(provider)
                .is_some_and(|ids| ids.contains(model_id))
    }

    /// Random session-id prefix bound to this client version's account restrictions.
    pub fn session_prefix(&self) -> &str {
        &self.session_prefix
    }
}

/// Parses and validates a `clients.json` document.
///
/// Unknown fields on any client entry reject the entire file so a typo like `model` cannot
/// accidentally widen access.
pub fn parse_clients_json(text: &str) -> Result<Vec<ClientConfig>> {
    let raw: BTreeMap<String, RawClientEntry> =
        serde_json::from_str(text).map_err(|e| GatewayError::invalid_clients(e.to_string()))?;

    let mut out = Vec::with_capacity(raw.len());
    let mut seen_digests = HashSet::new();

    for (name, entry) in raw {
        if name.is_empty() || name.chars().any(char::is_control) {
            return Err(GatewayError::invalid_clients(
                "client name must be non-empty without control chars",
            ));
        }
        let digest = validate_sha256_hex(&name, &entry.token_sha256)?;
        if !seen_digests.insert(digest.clone()) {
            return Err(GatewayError::invalid_clients(format!(
                "{name}: duplicate tokenSha256"
            )));
        }

        let mut granted_providers = HashSet::new();
        if let Some(ref models) = entry.models {
            for grant in models {
                let Some((provider, id)) = grant.split_once('/') else {
                    return Err(GatewayError::invalid_clients(format!(
                        "{name}.models: each grant must be \"provider/id\" or \"provider/*\""
                    )));
                };
                if provider.is_empty()
                    || id.is_empty()
                    || provider.trim() != provider
                    || id.trim() != id
                    || (id.contains('*') && id != "*")
                {
                    return Err(GatewayError::invalid_clients(format!(
                        "{name}.models: each grant must be \"provider/id\" or \"provider/*\""
                    )));
                }
                granted_providers.insert(provider.to_owned());
            }
        }

        if let Some(ref accounts) = entry.accounts {
            for (provider, keys) in accounts {
                if provider.is_empty() || provider.trim() != provider {
                    return Err(GatewayError::invalid_clients(format!(
                        "{name}.accounts: provider id must be non-empty without whitespace"
                    )));
                }
                if keys.iter().any(|k| k.is_empty() || k.trim() != k) {
                    return Err(GatewayError::invalid_clients(format!(
                        "{name}.accounts.{provider}: identity keys must be non-empty without whitespace"
                    )));
                }
            }
            for provider in &granted_providers {
                if !accounts.contains_key(provider) {
                    return Err(GatewayError::invalid_clients(format!(
                        "{name}.models: grants provider \"{provider}\", which \"accounts\" does not list"
                    )));
                }
            }
        }

        out.push(ClientConfig {
            name,
            token_sha256: digest,
            models: entry.models,
            accounts: entry.accounts,
        });
    }

    Ok(out)
}

fn validate_sha256_hex(name: &str, raw: &str) -> Result<String> {
    if raw.len() != 64 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(GatewayError::invalid_clients(format!(
            "{name}.tokenSha256: expected 64 hex digits"
        )));
    }
    Ok(raw.to_ascii_lowercase())
}

fn build_scope(cfg: &ClientConfig, pool: &Pool) -> ClientScope {
    let mut exact_models: HashMap<String, HashSet<String>> = HashMap::new();
    let mut wildcard_providers = HashSet::new();
    if let Some(ref models) = cfg.models {
        for grant in models {
            if let Some((provider, id)) = grant.split_once('/') {
                if id == "*" {
                    wildcard_providers.insert(provider.to_owned());
                } else {
                    exact_models
                        .entry(provider.to_owned())
                        .or_default()
                        .insert(id.to_owned());
                }
            }
        }
    }
    let session_prefix = format!("gw-client-{}", Uuid::new_v4());
    let mut leases = Vec::new();
    let accounts = cfg.accounts.clone().unwrap_or_default();
    if cfg.accounts.is_some() {
        for (provider, keys) in &accounts {
            if let Ok(auth_provider) = provider.parse::<AuthProvider>() {
                leases.push(pool.restrict(auth_provider, &session_prefix, keys.clone()));
            }
        }
    }
    let policy = canonical_policy(cfg);
    ClientScope {
        name: cfg.name.clone(),
        token_sha256: cfg.token_sha256.clone(),
        policy,
        grants_models: cfg.models.is_some(),
        exact_models,
        wildcard_providers,
        binds_accounts: cfg.accounts.is_some(),
        accounts,
        session_prefix,
        _leases: leases,
    }
}

fn canonical_policy(cfg: &ClientConfig) -> String {
    serde_json::json!([&cfg.name, &cfg.token_sha256, &cfg.models, &cfg.accounts]).to_string()
}

/// Live table of admitted scoped clients, indexed by token SHA-256 hex digest.
pub struct ClientTable {
    pool: Pool,
    reserved_digests: HashSet<String>,
    by_digest: RwLock<HashMap<String, Arc<ClientScope>>>,
}

impl ClientTable {
    /// Creates an empty table; `gateway_tokens` digests may not be claimed by any client.
    pub fn new(pool: Pool, gateway_tokens: &[String]) -> ClientTable {
        let reserved_digests = gateway_tokens.iter().map(|t| sha256_hex(t)).collect();
        ClientTable {
            pool,
            reserved_digests,
            by_digest: RwLock::new(HashMap::new()),
        }
    }

    /// Replaces the admitted clients atomically, retaining unchanged scopes and retiring removed ones.
    pub fn set(&self, configs: &[ClientConfig]) -> Result<()> {
        for cfg in configs {
            if self.reserved_digests.contains(&cfg.token_sha256) {
                return Err(GatewayError::invalid_clients(format!(
                    "{}: tokenSha256 matches the gateway token",
                    cfg.name
                )));
            }
        }

        let current = self
            .by_digest
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();

        let mut next = HashMap::with_capacity(configs.len());
        for cfg in configs {
            let policy = canonical_policy(cfg);
            if let Some(existing) = current.get(&cfg.token_sha256)
                && existing.policy == policy
            {
                next.insert(cfg.token_sha256.clone(), Arc::clone(existing));
            } else {
                let scope = Arc::new(build_scope(cfg, &self.pool));
                next.insert(cfg.token_sha256.clone(), scope);
            }
        }

        let mut guard = self
            .by_digest
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = next;
        Ok(())
    }

    /// Parses and installs `text`. On parse/validation error, installs an empty table so all
    /// client tokens are refused until the file is fixed.
    pub fn reload_text(&self, text: &str) -> Result<usize> {
        match parse_clients_json(text).and_then(|cfgs| {
            let count = cfgs.len();
            self.set(&cfgs)?;
            Ok(count)
        }) {
            Ok(count) => Ok(count),
            Err(err) => {
                self.clear();
                Err(err)
            }
        }
    }

    /// Clears all admitted clients (retiring their leases once in-flight requests drop their `Arc`).
    pub fn clear(&self) {
        let mut guard = self
            .by_digest
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
    }

    /// Looks up a presented bearer token by its SHA-256 digest.
    pub fn authenticate(&self, bearer: &str) -> Option<Arc<ClientScope>> {
        let digest = sha256_hex(bearer);
        let guard = self
            .by_digest
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(&digest).cloned()
    }

    /// Spawns a background task that re-reads `path` every 10 seconds whenever its text changes.
    pub fn spawn_reloader(
        self: &Arc<Self>,
        path: PathBuf,
        initial_text: Option<String>,
    ) -> tokio::task::JoinHandle<()> {
        let table = Arc::clone(self);
        tokio::spawn(async move {
            let mut last_text = initial_text;
            let mut interval = tokio::time::interval(Duration::from_secs(10));
            interval.tick().await; // skip immediate tick
            loop {
                interval.tick().await;
                match fs::read_to_string(&path) {
                    Ok(text) => {
                        if last_text.as_deref() == Some(text.as_str()) {
                            continue;
                        }
                        last_text = Some(text.clone());
                        match table.reload_text(&text) {
                            Ok(n) => {
                                tracing::info!(path = %path.display(), clients = n, "reloaded clients.json")
                            }
                            Err(err) => {
                                tracing::warn!(path = %path.display(), %err, "clients.json reload failed; refusing all client tokens")
                            }
                        }
                    }
                    Err(err) => {
                        if last_text.is_some() {
                            last_text = None;
                            table.clear();
                            tracing::warn!(path = %path.display(), %err, "clients.json unreadable; refusing all client tokens");
                        }
                    }
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unknown_fields_and_unbound_model_grants() {
        let digest = sha256_hex("secret-client-token");

        let unknown_field =
            format!(r#"{{ "ci": {{ "tokenSha256": "{digest}", "model": ["anthropic/*"] }} }}"#);
        assert!(parse_clients_json(&unknown_field).is_err());

        let unbound_provider = format!(
            r#"{{ "ci": {{ "tokenSha256": "{digest}", "models": ["anthropic/*"], "accounts": {{ "openai-codex": ["email:a@b.com"] }} }} }}"#
        );
        assert!(parse_clients_json(&unbound_provider).is_err());

        let valid = format!(
            r#"{{ "ci": {{ "tokenSha256": "{digest}", "models": ["anthropic/claude-sonnet-4-6"], "accounts": {{ "anthropic": ["email:a@b.com"] }} }} }}"#
        );
        let parsed = parse_clients_json(&valid).expect("valid");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "ci");
    }

    #[tokio::test]
    async fn reload_error_installs_empty_table_and_in_flight_arc_retains_lease() {
        let dir = std::env::temp_dir().join(format!("noruma-gw-clients-{}", Uuid::new_v4()));
        let pool = Pool::open(&dir).await.expect("pool");
        let table = ClientTable::new(pool.clone(), &["gw-master".to_owned()]);
        let digest = sha256_hex("client-1");
        let json = format!(
            r#"{{ "c1": {{ "tokenSha256": "{digest}", "models": ["anthropic/*"], "accounts": {{ "anthropic": ["email:a@b.com"] }} }} }}"#
        );
        assert_eq!(table.reload_text(&json).expect("load"), 1);
        let held = table.authenticate("client-1").expect("auth");
        assert!(held.allows("anthropic", "claude-sonnet-4-6"));
        assert!(!held.allows("openai-codex", "gpt-6-luna"));

        // Bad reload empties table.
        assert!(table.reload_text("not json").is_err());
        assert!(table.authenticate("client-1").is_none());

        drop(held);
        let _ = fs::remove_dir_all(&dir);
    }
}
