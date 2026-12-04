//! Model catalog, optional `$NORUMA_HOME/gateway.toml` overrides, and request model resolution.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use noruma_auth::AuthProvider;
use noruma_llm::ProviderFormat;
use serde::Serialize;

use crate::config::GatewayConfig;

/// Bundled chat model catalog extracted from omp's catalog for `anthropic` and `openai-codex`.
///
/// Tuple: `(provider, id, display_name, context_length, max_output_tokens)`.
pub const MODELS: &[(AuthProvider, &str, &str, u64, u64)] = &[
    // Anthropic Claude models
    (
        AuthProvider::Anthropic,
        "claude-fable-5",
        "Claude Fable 5",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-fable-5-1",
        "Claude Fable 5.1",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-fable-5-2",
        "Claude Fable 5.2",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-haiku-4-5",
        "Claude Haiku 4.5",
        200_000,
        64_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-haiku-4-5-20251001",
        "Claude Haiku 4.5",
        200_000,
        64_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-haiku-5-5",
        "Claude Haiku 5.5",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-mythos-5",
        "Claude Mythos 5",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-mythos-5-1",
        "Claude Mythos 5.1",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-mythos-5-2",
        "Claude Mythos 5.2",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-opus-4-5",
        "Claude Opus 4.5",
        200_000,
        64_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-opus-4-5-20251101",
        "Claude Opus 4.5",
        200_000,
        64_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-opus-4-6",
        "Claude Opus 4.6",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-opus-4-7",
        "Claude Opus 4.7",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-opus-4-8",
        "Claude Opus 4.8",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-opus-5",
        "Claude Opus 5",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-opus-5-5",
        "Claude Opus 5.5",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-sonnet-4-5",
        "Claude Sonnet 4.5",
        200_000,
        64_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-sonnet-4-5-20250929",
        "Claude Sonnet 4.5",
        200_000,
        64_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-sonnet-4-6",
        "Claude Sonnet 4.6",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-sonnet-5",
        "Claude Sonnet 5",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::Anthropic,
        "claude-sonnet-5-5",
        "Claude Sonnet 5.5",
        1_000_000,
        128_000,
    ),
    // OpenAI Codex models
    (
        AuthProvider::OpenAiCodex,
        "gpt-5.6-luna",
        "GPT-5.6 Luna",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::OpenAiCodex,
        "gpt-5.6-sol",
        "GPT-5.6 Sol",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::OpenAiCodex,
        "gpt-5.6-terra",
        "GPT-5.6 Terra",
        1_000_000,
        128_000,
    ),
    (
        AuthProvider::OpenAiCodex,
        "gpt-6-astra",
        "GPT-6 Astra",
        272_000,
        128_000,
    ),
    (
        AuthProvider::OpenAiCodex,
        "gpt-6-luna",
        "GPT-6 Luna",
        272_000,
        128_000,
    ),
    (
        AuthProvider::OpenAiCodex,
        "gpt-6-sol",
        "GPT-6 Sol",
        272_000,
        128_000,
    ),
    (
        AuthProvider::OpenAiCodex,
        "gpt-6.1-sol",
        "GPT-6.1 Sol",
        500_000,
        128_000,
    ),
    (
        AuthProvider::OpenAiCodex,
        "gpt-6.1-terra",
        "GPT-6.1 Terra",
        500_000,
        128_000,
    ),
    (
        AuthProvider::OpenAiCodex,
        "gpt-6.2-astra",
        "GPT-6.2 Astra",
        272_000,
        128_000,
    ),
    (
        AuthProvider::OpenAiCodex,
        "gpt-6.2-sol",
        "GPT-6.2 Sol",
        500_000,
        128_000,
    ),
    (
        AuthProvider::OpenAiCodex,
        "gpt-daybreak-blue-latest",
        "Daybreak Blue",
        272_000,
        128_000,
    ),
];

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
    entries: Vec<ModelEntry>,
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
        Self::from_overrides(&cfg.models)
    }

    /// Builds a catalog replacing each provider listed in `overrides`.
    #[must_use]
    pub fn from_overrides(overrides: &HashMap<String, Vec<String>>) -> ModelCatalog {
        let mut defaults_by_key: HashMap<(AuthProvider, &str), (&str, u64, u64)> = HashMap::new();
        for &(prov, id, name, ctx, max) in MODELS {
            defaults_by_key.insert((prov, id), (name, ctx, max));
        }

        let mut entries = Vec::new();
        for provider in [AuthProvider::Anthropic, AuthProvider::OpenAiCodex] {
            if let Some(custom_ids) = overrides.get(provider.as_str()) {
                for id in custom_ids {
                    let trimmed = id.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let (display_name, context_length, max_output_tokens) = defaults_by_key
                        .get(&(provider, trimmed))
                        .copied()
                        .unwrap_or_else(|| default_dims(provider, trimmed));
                    entries.push(ModelEntry {
                        provider,
                        id: trimmed.to_owned(),
                        display_name: display_name.to_owned(),
                        context_length,
                        max_output_tokens,
                    });
                }
            } else {
                for &(prov, id, name, ctx, max) in MODELS {
                    if prov == provider {
                        entries.push(ModelEntry {
                            provider: prov,
                            id: id.to_owned(),
                            display_name: name.to_owned(),
                            context_length: ctx,
                            max_output_tokens: max,
                        });
                    }
                }
            }
        }
        ModelCatalog { entries }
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
            let (display_name, context_length, max_output_tokens) = default_dims(provider, id);
            return Some(ModelEntry {
                provider,
                id: id.to_owned(),
                display_name: display_name.to_owned(),
                context_length,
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
        let (display_name, context_length, max_output_tokens) = default_dims(inferred, trimmed);
        Some(ModelEntry {
            provider: inferred,
            id: trimmed.to_owned(),
            display_name: display_name.to_owned(),
            context_length,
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

fn default_dims(provider: AuthProvider, id: &str) -> (&str, u64, u64) {
    match provider {
        AuthProvider::Anthropic => (id, 200_000, 64_000),
        AuthProvider::OpenAiCodex => (id, 272_000, 128_000),
    }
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
