//! Model catalog, optional `$NORUMA_HOME/gateway.toml` overrides, and request model resolution.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use noruma_auth::AuthProvider;
use noruma_auth::models::{BUNDLED_MODELS, ModelDiscovery, default_dims};
use noruma_llm::ProviderFormat;
use serde::Serialize;

use crate::config::GatewayConfig;

/// One served model entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelEntry {
    pub provider: AuthProvider,
    pub id: String,
    pub display_name: String,
    pub context_length: u64,
    pub max_output_tokens: u64,
}

impl ModelEntry {
    /// Target `noruma-llm` wire format for this model's provider.
    #[must_use]
    pub const fn format(&self) -> ProviderFormat {
        self.provider.to_llm_format()
    }

    /// API wire identifier advertised on `GET /v1/models`.
    #[must_use]
    pub const fn api_name(&self) -> &'static str {
        match self.provider {
            AuthProvider::Anthropic => "anthropic-messages",
            AuthProvider::OpenAiCodex => "openai-codex-responses",
        }
    }
}

/// Row serialized by `GET /v1/models`.
#[derive(Clone, Debug, Serialize)]
pub struct ModelListRow {
    pub id: String,
    pub object: &'static str,
    pub owned_by: AuthProvider,
    pub api: &'static str,
    pub display_name: String,
    pub context_length: u64,
    pub max_output_tokens: u64,
    pub input_modalities: [&'static str; 2],
}

impl From<&ModelEntry> for ModelListRow {
    fn from(m: &ModelEntry) -> Self {
        ModelListRow {
            id: format!("{}/{}", m.provider, m.id),
            object: "model",
            owned_by: m.provider,
            api: m.api_name(),
            display_name: m.display_name.clone(),
            context_length: m.context_length,
            max_output_tokens: m.max_output_tokens,
            input_modalities: ["text", "image"],
        }
    }
}

/// Maps a supported gateway provider name to its `noruma-llm` [`ProviderFormat`].
#[must_use]
pub fn provider_format(provider: &str) -> Option<ProviderFormat> {
    provider
        .parse::<AuthProvider>()
        .ok()
        .map(AuthProvider::to_llm_format)
}

/// Configured model catalog (bundled defaults optionally overridden by `$NORUMA_HOME/gateway.toml`).
#[derive(Clone, Debug)]
pub struct ModelCatalog {
    extended_context: bool,
    entries: Vec<ModelEntry>,
    /// Providers listed in `[models]` of gateway.toml.
    overridden: HashSet<AuthProvider>,
}

impl Default for ModelCatalog {
    fn default() -> Self {
        Self::from_overrides(&HashMap::new())
    }
}

impl ModelCatalog {
    /// Loads bundled defaults, applying `[models]` overrides from `$home/gateway.toml` when present.
    #[must_use]
    pub fn load(home: &Path) -> ModelCatalog {
        match GatewayConfig::load(home) {
            Ok(cfg) => Self::from_config(&cfg),
            Err(err) => {
                tracing::warn!(%err, "failed to load gateway.toml for model catalog; using defaults");
                Self::default()
            }
        }
    }

    /// Builds a catalog from a parsed [`GatewayConfig`].
    #[must_use]
    pub fn from_config(cfg: &GatewayConfig) -> ModelCatalog {
        Self::build(&cfg.models, cfg.extended_context)
    }

    /// Builds a catalog replacing each provider listed in `overrides`.
    #[must_use]
    pub fn from_overrides(overrides: &HashMap<String, Vec<String>>) -> ModelCatalog {
        Self::build(overrides, true)
    }

    fn build(overrides: &HashMap<String, Vec<String>>, extended_context: bool) -> ModelCatalog {
        let mut defaults_by_key: HashMap<(AuthProvider, &str), (&str, u64, u64)> = HashMap::new();
        for &(prov, id, name, ctx, max) in BUNDLED_MODELS {
            defaults_by_key.insert((prov, id), (name, ctx, max));
        }

        let mut entries = Vec::new();
        let mut overridden = HashSet::new();
        for provider in [AuthProvider::Anthropic, AuthProvider::OpenAiCodex] {
            if let Some(custom_ids) = overrides.get(provider.as_str()) {
                overridden.insert(provider);
                for id in custom_ids {
                    let trimmed = id.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let (display_name, context_length, max_output_tokens) = defaults_by_key
                        .get(&(provider, trimmed))
                        .copied()
                        .unwrap_or_else(|| {
                            let (c, m) = default_dims(provider);
                            (trimmed, c, m)
                        });
                    entries.push(ModelEntry {
                        provider,
                        id: trimmed.to_owned(),
                        display_name: display_name.to_owned(),
                        context_length: Self::window(
                            extended_context,
                            provider,
                            trimmed,
                            context_length,
                        ),
                        max_output_tokens,
                    });
                }
            } else {
                for &(prov, id, name, ctx, max) in BUNDLED_MODELS {
                    if prov == provider {
                        entries.push(ModelEntry {
                            provider: prov,
                            id: id.to_owned(),
                            display_name: name.to_owned(),
                            context_length: Self::window(extended_context, provider, id, ctx),
                            max_output_tokens: max,
                        });
                    }
                }
            }
        }
        ModelCatalog {
            extended_context,
            entries,
            overridden,
        }
    }

    fn window(extended: bool, provider: AuthProvider, id: &str, fallback: u64) -> u64 {
        if provider == AuthProvider::OpenAiCodex
            && let Some(window) = noruma_llm::openai_codex::context_window(id, extended)
        {
            return if extended {
                window.max(fallback)
            } else {
                window
            };
        }
        fallback
    }

    /// Whether `[models]` of gateway.toml lists `provider` explicitly.
    #[must_use]
    pub fn is_overridden(&self, provider: AuthProvider) -> bool {
        self.overridden.contains(&provider)
    }

    /// This catalog with each discovered provider's entries replaced by its discovered list,
    /// except for providers with an explicit `[models]` allowlist.
    #[must_use]
    pub fn with_discovered(&self, discovered: &[ModelDiscovery]) -> ModelCatalog {
        let mut entries = Vec::with_capacity(self.entries.len());
        for provider in [AuthProvider::Anthropic, AuthProvider::OpenAiCodex] {
            let found = (!self.overridden.contains(&provider))
                .then(|| discovered.iter().find(|d| d.provider == provider))
                .flatten();
            match found {
                Some(d) => entries.extend(d.models.iter().map(|m| ModelEntry {
                    provider,
                    id: m.id.clone(),
                    display_name: m.display_name.clone(),
                    context_length: Self::window(
                        self.extended_context,
                        provider,
                        &m.id,
                        m.context_window,
                    ),
                    max_output_tokens: m.max_output_tokens,
                })),
                None => entries.extend(
                    self.entries
                        .iter()
                        .filter(|e| e.provider == provider)
                        .cloned(),
                ),
            }
        }
        ModelCatalog {
            extended_context: self.extended_context,
            entries,
            overridden: self.overridden.clone(),
        }
    }

    /// All configured model entries across providers.
    #[must_use]
    pub fn all(&self) -> &[ModelEntry] {
        &self.entries
    }

    /// Lists served models for providers currently having at least one enabled stored account,
    /// filtered by `allow` (e.g. a scoped client's model/account grants).
    pub fn list_served<F>(
        &self,
        enabled_providers: &HashSet<AuthProvider>,
        allow: F,
    ) -> Vec<ModelEntry>
    where
        F: Fn(AuthProvider, &str) -> bool,
    {
        self.entries
            .iter()
            .filter(|m| enabled_providers.contains(&m.provider) && allow(m.provider, &m.id))
            .cloned()
            .collect()
    }

    /// Resolves `requested` (`provider/id` or bare `id`) against enabled providers and `allow`.
    pub fn resolve<F>(
        &self,
        requested: &str,
        enabled_providers: &HashSet<AuthProvider>,
        allow: F,
    ) -> Option<ModelEntry>
    where
        F: Fn(AuthProvider, &str) -> bool,
    {
        let trimmed = requested.trim();
        if trimmed.is_empty() {
            return None;
        }

        if let Some((provider_raw, id)) = trimmed.split_once('/') {
            let provider = provider_raw.trim().parse::<AuthProvider>().ok()?;
            let id = id.trim();
            if id.is_empty() || !enabled_providers.contains(&provider) || !allow(provider, id) {
                return None;
            }
            if let Some(found) = self
                .entries
                .iter()
                .find(|m| m.provider == provider && m.id == id)
            {
                return Some(found.clone());
            }
            let (context_length, max_output_tokens) = default_dims(provider);
            return Some(ModelEntry {
                provider,
                id: id.to_owned(),
                display_name: id.to_owned(),
                context_length: Self::window(self.extended_context, provider, id, context_length),
                max_output_tokens,
            });
        }

        // Bare id: table match wins.
        if let Some(found) = self.entries.iter().find(|m| {
            m.id == trimmed && enabled_providers.contains(&m.provider) && allow(m.provider, &m.id)
        }) {
            return Some(found.clone());
        }

        // Prefix fallback.
        let inferred = infer_provider(trimmed)?;
        if !enabled_providers.contains(&inferred) || !allow(inferred, trimmed) {
            return None;
        }
        let (context_length, max_output_tokens) = default_dims(inferred);
        Some(ModelEntry {
            provider: inferred,
            id: trimmed.to_owned(),
            display_name: trimmed.to_owned(),
            context_length: Self::window(self.extended_context, inferred, trimmed, context_length),
            max_output_tokens,
        })
    }
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
}

fn infer_provider(bare_id: &str) -> Option<AuthProvider> {
    if starts_with_ignore_ascii_case(bare_id, "claude") {
        return Some(AuthProvider::Anthropic);
    }
    if ["gpt", "o1", "o3", "o4", "codex"]
        .into_iter()
        .any(|p| starts_with_ignore_ascii_case(bare_id, p))
    {
        return Some(AuthProvider::OpenAiCodex);
    }
    None
}

/// Extracts the `[models]` section of `gateway.toml` using the standard TOML parser.
#[must_use]
pub fn parse_gateway_toml_models(input: &str) -> HashMap<String, Vec<String>> {
    GatewayConfig::parse(input)
        .map(|cfg| cfg.models)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extended_context_defaults_on_and_applies_to_worker_ids() {
        let enabled = HashSet::from([AuthProvider::OpenAiCodex]);
        for (toml, astra, sol) in [
            ("", 922_000, 922_000),
            ("extended_context = false", 272_000, 500_000),
        ] {
            let catalog = ModelCatalog::from_config(&GatewayConfig::parse(toml).unwrap());
            for (id, window) in [
                ("gpt-6.3-astra", astra),
                ("openai-codex/gpt-6.3-astra-wm", astra),
                ("gpt-6.2-sol", sol),
                ("gpt-6-luna", 272_000),
            ] {
                let entry = catalog.resolve(id, &enabled, |_, _| true).unwrap();
                assert_eq!(entry.context_length, window);
                assert_eq!(entry.max_output_tokens, 128_000);
            }
        }
    }

    #[test]
    fn resolves_explicit_bare_and_prefix_models() {
        let catalog = ModelCatalog::default();
        let enabled: HashSet<AuthProvider> = [AuthProvider::Anthropic, AuthProvider::OpenAiCodex]
            .into_iter()
            .collect();

        let m = catalog
            .resolve("claude-sonnet-4-6", &enabled, |_, _| true)
            .expect("table hit");
        assert_eq!(
            (m.provider, m.id.as_str()),
            (AuthProvider::Anthropic, "claude-sonnet-4-6")
        );

        let m = catalog
            .resolve("openai-codex/gpt-5.1-codex", &enabled, |_, _| true)
            .expect("explicit passthrough");
        assert_eq!(
            (m.provider, m.id.as_str()),
            (AuthProvider::OpenAiCodex, "gpt-5.1-codex")
        );

        let m = catalog
            .resolve("o3-mini", &enabled, |_, _| true)
            .expect("prefix fallback");
        assert_eq!(m.provider, AuthProvider::OpenAiCodex);

        assert!(
            catalog
                .resolve("unknown-model", &enabled, |_, _| true)
                .is_none()
        );

        // Provider without enabled account must 404.
        let only_claude: HashSet<AuthProvider> = [AuthProvider::Anthropic].into_iter().collect();
        assert!(
            catalog
                .resolve("openai-codex/gpt-6-luna", &only_claude, |_, _| true)
                .is_none()
        );
    }

    #[test]
    fn parses_gateway_toml_models_section() {
        let toml = r#"
# gateway config
[models]
anthropic = ["claude-sonnet-4-6", "claude-custom"]
"openai-codex" = [
  'gpt-6-luna', # cheapest
  "gpt-5.3-codex",
]
[other]
anthropic = ["ignored"]
"#;
        let parsed = parse_gateway_toml_models(toml);
        assert_eq!(
            parsed.get("anthropic").unwrap(),
            &vec!["claude-sonnet-4-6".to_owned(), "claude-custom".to_owned()]
        );
        assert_eq!(
            parsed.get("openai-codex").unwrap(),
            &vec!["gpt-6-luna".to_owned(), "gpt-5.3-codex".to_owned()]
        );
    }
}
