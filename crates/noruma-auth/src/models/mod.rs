//! Models a sign-in account can use: the bundled catalog and live discovery.

pub mod anthropic;
pub mod codex;

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::store::AuthProvider;

/// Bundled chat model catalog extracted from omp's catalog for `anthropic` and `openai-codex`.
///
/// Tuple: `(provider, id, display_name, context_window, max_output_tokens)`.
pub const BUNDLED_MODELS: &[(AuthProvider, &str, &str, u64, u64)] = &[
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
        "gpt-6.3-astra",
        "GPT-6.3 Astra",
        272_000,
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

/// One model a provider serves.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredModel {
    /// Model id sent upstream.
    pub id: String,
    /// Human-readable name.
    pub display_name: String,
    /// Context window in tokens.
    pub context_window: u64,
    /// Output cap in tokens.
    pub max_output_tokens: u64,
}

/// Where a model list came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelSource {
    /// Fetched from the provider with a signed-in account.
    Live,
    /// The bundled [`BUNDLED_MODELS`] table.
    Bundled,
}

/// Result of [`crate::Pool::discover_models`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDiscovery {
    /// Provider the list belongs to.
    pub provider: AuthProvider,
    /// Where `models` came from.
    pub source: ModelSource,
    /// The models, in display order.
    pub models: Arc<[DiscoveredModel]>,
    /// Why the live list is missing, when `source` is [`ModelSource::Bundled`].
    pub warning: Option<String>,
}

/// Context window and output cap assumed for an id missing from every list.
#[must_use]
pub const fn default_dims(provider: AuthProvider) -> (u64, u64) {
    match provider {
        AuthProvider::Anthropic => (200_000, 64_000),
        AuthProvider::OpenAiCodex => (272_000, 128_000),
    }
}

/// The bundled row for `(provider, id)`: `(display_name, context_window, max_output_tokens)`.
#[must_use]
pub fn bundled_row(provider: AuthProvider, id: &str) -> Option<(&'static str, u64, u64)> {
    BUNDLED_MODELS
        .iter()
        .find(|&&(p, i, ..)| p == provider && i == id)
        .map(|&(_, _, name, ctx, max)| (name, ctx, max))
}

/// The bundled list of `provider`, in table order.
#[must_use]
pub fn bundled(provider: AuthProvider) -> Vec<DiscoveredModel> {
    BUNDLED_MODELS
        .iter()
        .filter(|&&(p, ..)| p == provider)
        .map(|&(_, id, name, ctx, max)| DiscoveredModel {
            id: id.to_owned(),
            display_name: name.to_owned(),
            context_window: if provider == AuthProvider::OpenAiCodex {
                noruma_llm::openai_codex::context_window(id, true).unwrap_or(ctx)
            } else {
                ctx
            },
            max_output_tokens: max,
        })
        .collect()
}
