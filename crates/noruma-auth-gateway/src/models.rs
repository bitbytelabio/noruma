//! Model catalog, optional `$NORUMA_HOME/gateway.toml` overrides, and request model resolution.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use noruma_auth::store::{PROVIDER_ANTHROPIC, PROVIDER_OPENAI_CODEX};
use noruma_llm::{FORMAT_ANTHROPIC, FORMAT_OPENAI_CODEX};
use serde::Serialize;

/// Bundled chat model catalog extracted from omp's catalog for `anthropic` and `openai-codex`.
///
/// Tuple: `(provider, id, display_name, context_length, max_output_tokens)`.
pub const MODELS: &[(&str, &str, &str, u64, u64)] = &[
    // Anthropic Claude models
    (
        PROVIDER_ANTHROPIC,
        "claude-fable-5",
        "Claude Fable 5",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-fable-5-1",
        "Claude Fable 5.1",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-fable-5-2",
        "Claude Fable 5.2",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-haiku-4-5",
        "Claude Haiku 4.5",
        200_000,
        64_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-haiku-4-5-20251001",
        "Claude Haiku 4.5",
        200_000,
        64_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-haiku-5-5",
        "Claude Haiku 5.5",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-mythos-5",
        "Claude Mythos 5",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-mythos-5-1",
        "Claude Mythos 5.1",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-mythos-5-2",
        "Claude Mythos 5.2",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-opus-4-5",
        "Claude Opus 4.5",
        200_000,
        64_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-opus-4-5-20251101",
        "Claude Opus 4.5",
        200_000,
        64_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-opus-4-6",
        "Claude Opus 4.6",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-opus-4-7",
        "Claude Opus 4.7",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-opus-4-8",
        "Claude Opus 4.8",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-opus-5",
        "Claude Opus 5",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-opus-5-5",
        "Claude Opus 5.5",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-sonnet-4-5",
        "Claude Sonnet 4.5",
        200_000,
        64_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-sonnet-4-5-20250929",
        "Claude Sonnet 4.5",
        200_000,
        64_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-sonnet-4-6",
        "Claude Sonnet 4.6",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-sonnet-5",
        "Claude Sonnet 5",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_ANTHROPIC,
        "claude-sonnet-5-5",
        "Claude Sonnet 5.5",
        1_000_000,
        128_000,
    ),
    // OpenAI Codex models
    (
        PROVIDER_OPENAI_CODEX,
        "gpt-5.6-luna",
        "GPT-5.6 Luna",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_OPENAI_CODEX,
        "gpt-5.6-sol",
        "GPT-5.6 Sol",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_OPENAI_CODEX,
        "gpt-5.6-terra",
        "GPT-5.6 Terra",
        1_000_000,
        128_000,
    ),
    (
        PROVIDER_OPENAI_CODEX,
        "gpt-6-astra",
        "GPT-6 Astra",
        272_000,
        128_000,
    ),
    (
        PROVIDER_OPENAI_CODEX,
        "gpt-6-luna",
        "GPT-6 Luna",
        272_000,
        128_000,
    ),
    (
        PROVIDER_OPENAI_CODEX,
        "gpt-6-sol",
        "GPT-6 Sol",
        272_000,
        128_000,
    ),
    (
        PROVIDER_OPENAI_CODEX,
        "gpt-6.1-sol",
        "GPT-6.1 Sol",
        500_000,
        128_000,
    ),
    (
        PROVIDER_OPENAI_CODEX,
        "gpt-6.1-terra",
        "GPT-6.1 Terra",
        500_000,
        128_000,
    ),
    (
        PROVIDER_OPENAI_CODEX,
        "gpt-6.2-astra",
        "GPT-6.2 Astra",
        272_000,
        128_000,
    ),
    (
        PROVIDER_OPENAI_CODEX,
        "gpt-6.2-sol",
        "GPT-6.2 Sol",
        500_000,
        128_000,
    ),
    (
        PROVIDER_OPENAI_CODEX,
        "gpt-daybreak-blue-latest",
        "Daybreak Blue",
        272_000,
        128_000,
    ),
];

/// One served model entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelEntry {
    pub provider: String,
    pub id: String,
    pub display_name: String,
    pub context_length: u64,
    pub max_output_tokens: u64,
}

impl ModelEntry {
    /// Target `noruma-llm` wire format for this model's provider.
    pub fn format(&self) -> &'static str {
        provider_format(&self.provider).unwrap_or(FORMAT_ANTHROPIC)
    }

    /// API wire identifier advertised on `GET /v1/models`.
    pub fn api_name(&self) -> &'static str {
        if self.provider == PROVIDER_ANTHROPIC {
            "anthropic-messages"
        } else {
            "openai-codex-responses"
        }
    }
}

/// Row serialized by `GET /v1/models`.
#[derive(Clone, Debug, Serialize)]
pub struct ModelListRow {
    pub id: String,
    pub object: &'static str,
    pub owned_by: String,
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
            owned_by: m.provider.clone(),
            api: m.api_name(),
            display_name: m.display_name.clone(),
            context_length: m.context_length,
            max_output_tokens: m.max_output_tokens,
            input_modalities: ["text", "image"],
        }
    }
}

/// Maps a supported gateway provider name to its `noruma-llm` format constant.
pub fn provider_format(provider: &str) -> Option<&'static str> {
    match provider {
        PROVIDER_ANTHROPIC => Some(FORMAT_ANTHROPIC),
        PROVIDER_OPENAI_CODEX => Some(FORMAT_OPENAI_CODEX),
        _ => None,
    }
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
    pub fn load(home: &Path) -> ModelCatalog {
        let config_path = home.join("gateway.toml");
        let overrides = match fs::read_to_string(&config_path) {
            Ok(text) => parse_gateway_toml_models(&text),
            Err(_) => HashMap::new(),
        };
        Self::from_overrides(&overrides)
    }

    /// Builds a catalog replacing each provider listed in `overrides`.
    pub fn from_overrides(overrides: &HashMap<String, Vec<String>>) -> ModelCatalog {
        let mut defaults_by_key: HashMap<(&str, &str), (&str, u64, u64)> = HashMap::new();
        for &(prov, id, name, ctx, max) in MODELS {
            defaults_by_key.insert((prov, id), (name, ctx, max));
        }

        let mut entries = Vec::new();
        for provider in [PROVIDER_ANTHROPIC, PROVIDER_OPENAI_CODEX] {
            if let Some(custom_ids) = overrides.get(provider) {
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
                        provider: provider.to_owned(),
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
                            provider: prov.to_owned(),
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
    pub fn all(&self) -> &[ModelEntry] {
        &self.entries
    }

    /// Lists served models for providers currently having at least one enabled stored account,
    /// filtered by `allow` (e.g. a scoped client's model/account grants).
    pub fn list_served<F>(&self, enabled_providers: &HashSet<String>, allow: F) -> Vec<ModelEntry>
    where
        F: Fn(&str, &str) -> bool,
    {
        self.entries
            .iter()
            .filter(|m| enabled_providers.contains(&m.provider) && allow(&m.provider, &m.id))
            .cloned()
            .collect()
    }

    /// Resolves `requested` (`provider/id` or bare `id`) against enabled providers and `allow`.
    pub fn resolve<F>(
        &self,
        requested: &str,
        enabled_providers: &HashSet<String>,
        allow: F,
    ) -> Option<ModelEntry>
    where
        F: Fn(&str, &str) -> bool,
    {
        let trimmed = requested.trim();
        if trimmed.is_empty() {
            return None;
        }

        if let Some((provider, id)) = trimmed.split_once('/') {
            let provider = provider.trim();
            let id = id.trim();
            if id.is_empty()
                || provider_format(provider).is_none()
                || !enabled_providers.contains(provider)
                || !allow(provider, id)
            {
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
                provider: provider.to_owned(),
                id: id.to_owned(),
                display_name: display_name.to_owned(),
                context_length,
                max_output_tokens,
            });
        }

        // Bare id: table match wins.
        if let Some(found) = self.entries.iter().find(|m| {
            m.id == trimmed && enabled_providers.contains(&m.provider) && allow(&m.provider, &m.id)
        }) {
            return Some(found.clone());
        }

        // Prefix fallback.
        let inferred = infer_provider(trimmed)?;
        if !enabled_providers.contains(inferred) || !allow(inferred, trimmed) {
            return None;
        }
        let (display_name, context_length, max_output_tokens) = default_dims(inferred, trimmed);
        Some(ModelEntry {
            provider: inferred.to_owned(),
            id: trimmed.to_owned(),
            display_name: display_name.to_owned(),
            context_length,
            max_output_tokens,
        })
    }
}

fn infer_provider(bare_id: &str) -> Option<&'static str> {
    let lower = bare_id.to_ascii_lowercase();
    if lower.starts_with("claude") {
        return Some(PROVIDER_ANTHROPIC);
    }
    if lower.starts_with("gpt")
        || lower.starts_with("o1")
        || lower.starts_with("o3")
        || lower.starts_with("o4")
        || lower.starts_with("codex")
    {
        return Some(PROVIDER_OPENAI_CODEX);
    }
    None
}

fn default_dims<'a>(provider: &str, id: &'a str) -> (&'a str, u64, u64) {
    if provider == PROVIDER_ANTHROPIC {
        (id, 200_000, 64_000)
    } else {
        (id, 272_000, 128_000)
    }
}

/// Minimal TOML reader for the `[models]` section of `gateway.toml`.
///
/// Supports comments (`#`), single/double-quoted keys and strings, and single- or multi-line
/// string arrays for `anthropic = [...]` and `openai-codex = [...]`.
pub fn parse_gateway_toml_models(input: &str) -> HashMap<String, Vec<String>> {
    let mut out = HashMap::new();
    let mut in_models = false;
    let mut pending_key: Option<String> = None;
    let mut pending_buf = String::new();

    for raw_line in input.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(ref key) = pending_key {
            pending_buf.push(' ');
            pending_buf.push_str(line);
            if pending_buf.contains(']') {
                if let Some(items) = parse_toml_string_array(&pending_buf) {
                    out.insert(key.clone(), items);
                }
                pending_key = None;
                pending_buf.clear();
            }
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let section = line[1..line.len() - 1].trim();
            in_models = section == "models";
            continue;
        }
        if !in_models {
            continue;
        }
        let Some((lhs, rhs)) = line.split_once('=') else {
            continue;
        };
        let key = unquote_toml_str(lhs.trim());
        let val = rhs.trim();
        if val.starts_with('[') {
            if val.contains(']') {
                if let Some(items) = parse_toml_string_array(val) {
                    out.insert(key, items);
                }
            } else {
                pending_key = Some(key);
                pending_buf.clear();
                pending_buf.push_str(val);
            }
        }
    }
    out
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double {
            match ch {
                '\\' => escaped = true,
                '"' => in_double = false,
                _ => {}
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return &line[..idx],
                _ => {}
            }
        }
    }
    line
}

fn unquote_toml_str(s: &str) -> String {
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        serde_json::from_str::<String>(s).unwrap_or_else(|_| s[1..s.len() - 1].to_owned())
    } else if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        s[1..s.len() - 1].to_owned()
    } else {
        s.to_owned()
    }
}

fn parse_toml_string_array(raw: &str) -> Option<Vec<String>> {
    let start = raw.find('[')?;
    let end = raw.rfind(']')?;
    if end < start {
        return None;
    }
    let inner = &raw[start + 1..end];
    let mut items = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for ch in inner.chars() {
        if let Some(q) = quote {
            if escaped {
                cur.push(ch);
                escaped = false;
            } else if q == '"' && ch == '\\' {
                escaped = true;
            } else if ch == q {
                items.push(std::mem::take(&mut cur));
                quote = None;
            } else {
                cur.push(ch);
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        }
    }
    Some(items)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_explicit_bare_and_prefix_models() {
        let catalog = ModelCatalog::default();
        let enabled: HashSet<String> = [
            PROVIDER_ANTHROPIC.to_owned(),
            PROVIDER_OPENAI_CODEX.to_owned(),
        ]
        .into_iter()
        .collect();

        let m = catalog
            .resolve("claude-sonnet-4-6", &enabled, |_, _| true)
            .expect("table hit");
        assert_eq!(
            (m.provider.as_str(), m.id.as_str()),
            ("anthropic", "claude-sonnet-4-6")
        );

        let m = catalog
            .resolve("openai-codex/gpt-5.1-codex", &enabled, |_, _| true)
            .expect("explicit passthrough");
        assert_eq!(
            (m.provider.as_str(), m.id.as_str()),
            ("openai-codex", "gpt-5.1-codex")
        );

        let m = catalog
            .resolve("o3-mini", &enabled, |_, _| true)
            .expect("prefix fallback");
        assert_eq!(m.provider, "openai-codex");

        assert!(
            catalog
                .resolve("unknown-model", &enabled, |_, _| true)
                .is_none()
        );

        // Provider without enabled account must 404.
        let only_claude: HashSet<String> = [PROVIDER_ANTHROPIC.to_owned()].into_iter().collect();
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
