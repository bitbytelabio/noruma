//! Unified cross-provider thinking level model, per-model capability profiles, effort clamping,
//! output-token headroom sizing, and in-band thinking-tag splitting (modeled on `omp`).

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::{ProviderFormat, StreamEvent};

/// Default Anthropic budget tokens per effort level (`minimal`..=`max`), matching `omp`.
pub const ANTHROPIC_DEFAULT_BUDGETS: [u32; 6] = [1024, 4096, 8192, 16_384, 32_768, 32_768];
/// Default Google budget tokens per effort level (`minimal`..=`max`), matching `omp`.
pub const GOOGLE_DEFAULT_BUDGETS: [u32; 6] = [1024, 4096, 8192, 16_384, 24_575, 32_768];
/// Gemini 2.5 Pro budget tokens per effort level (`minimal`..=`max`).
pub const GEMINI_25_PRO_BUDGETS: [u32; 6] = [128, 2048, 8192, 32_768, 32_768, 32_768];
/// Gemini 2.5 Flash / Lite budget tokens per effort level (`minimal`..=`max`).
pub const GEMINI_25_FLASH_BUDGETS: [u32; 6] = [128, 2048, 8192, 24_576, 24_576, 24_576];

/// Minimum Anthropic extended-thinking token budget accepted by the API.
pub const ANTHROPIC_MIN_BUDGET: u32 = 1024;
/// Output tokens reserved after thinking when clamping a budget against a finite cap.
pub const OUTPUT_FALLBACK_BUFFER: u32 = 4000;
/// Minimum non-thinking answer room kept when shrinking a thinking budget.
pub const MIN_OUTPUT_TOKENS: u32 = 1024;

/// Error returned when parsing an invalid [`ThinkingLevel`] string.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error(
    "unknown thinking level {0:?} (expected off, minimal, low, medium, high, xhigh, max, or persistent)"
)]
pub struct ParseThinkingLevelError(pub String);

/// Ordered thinking depths plus the opt-in Codex `Persistent` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    /// Explicitly disable thinking where the model allows it (or clamp to minimum floor on
    /// mandatory-reasoning models).
    Off,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
    /// Codex persistent reasoning, not a depth above `Max`.
    Persistent,
}

impl ThinkingLevel {
    /// Standard depths in ascending order, excluding `Off` and `Persistent`.
    pub const ALL_EFFORTS: [Self; 6] = [
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];

    /// Canonical lowercase wire/config string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
            Self::Persistent => "persistent",
        }
    }

    /// Returns `true` for every level other than [`Self::Off`].
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Zero-based index into [`Self::ALL_EFFORTS`], or `None` for a non-depth.
    #[must_use]
    pub const fn effort_index(self) -> Option<usize> {
        match self {
            Self::Off | Self::Persistent => None,
            Self::Minimal => Some(0),
            Self::Low => Some(1),
            Self::Medium => Some(2),
            Self::High => Some(3),
            Self::XHigh => Some(4),
            Self::Max => Some(5),
        }
    }
}

impl fmt::Display for ThinkingLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ThinkingLevel {
    type Err = ParseThinkingLevelError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Ok(Self::Off),
            "minimal" | "min" => Ok(Self::Minimal),
            "low" | "lo" => Ok(Self::Low),
            "medium" | "med" => Ok(Self::Medium),
            "high" | "hi" => Ok(Self::High),
            "xhigh" | "x-high" | "x_high" | "extra_high" | "extra-high" => Ok(Self::XHigh),
            "max" | "maximum" => Ok(Self::Max),
            "persistent" => Ok(Self::Persistent),
            _ => Err(ParseThinkingLevelError(s.to_owned())),
        }
    }
}

/// Optional per-level thinking token budgets (for budget-based providers and output headroom).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ThinkingBudgets {
    pub minimal: Option<u32>,
    pub low: Option<u32>,
    pub medium: Option<u32>,
    pub high: Option<u32>,
    pub xhigh: Option<u32>,
    pub max: Option<u32>,
}

impl ThinkingBudgets {
    /// Looks up the configured budget for a standard depth.
    #[must_use]
    pub const fn get(&self, level: ThinkingLevel) -> Option<u32> {
        match level {
            ThinkingLevel::Off | ThinkingLevel::Persistent => None,
            ThinkingLevel::Minimal => self.minimal,
            ThinkingLevel::Low => self.low,
            ThinkingLevel::Medium => self.medium,
            ThinkingLevel::High => self.high,
            ThinkingLevel::XHigh => self.xhigh,
            ThinkingLevel::Max => self.max,
        }
    }

    /// Sets the token budget for a standard depth.
    pub const fn set(&mut self, level: ThinkingLevel, budget: Option<u32>) {
        match level {
            ThinkingLevel::Off | ThinkingLevel::Persistent => {}
            ThinkingLevel::Minimal => self.minimal = budget,
            ThinkingLevel::Low => self.low = budget,
            ThinkingLevel::Medium => self.medium = budget,
            ThinkingLevel::High => self.high = budget,
            ThinkingLevel::XHigh => self.xhigh = budget,
            ThinkingLevel::Max => self.max = budget,
        }
    }
}

/// Wire transport mode used to convey thinking depth to an upstream provider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThinkingControlMode {
    /// Effort string (`reasoning_effort` or `reasoning.effort`).
    #[default]
    Effort,
    /// Token budget (`thinking.budget_tokens` or `thinkingConfig.thinkingBudget`).
    Budget,
    /// Gemini 3+ / 4+ discrete level (`thinkingConfig.thinkingLevel`).
    GoogleLevel,
    /// Anthropic adaptive thinking (`thinking.type = "adaptive"` + `output_config.effort`).
    AnthropicAdaptive,
    /// Anthropic hybrid (Opus 4.5): budget thinking + `output_config.effort`.
    AnthropicBudgetEffort,
    /// Model does not support controllable thinking.
    Unsupported,
}

/// How an explicit [`ThinkingLevel::Off`] request is serialized on the wire.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DisablePolicy {
    /// Omit thinking / reasoning parameters entirely.
    #[default]
    Omit,
    /// Emit `thinking: { "type": "disabled" }` (Anthropic, Z.ai).
    ThinkingDisabled,
    /// Emit `thinking: { "type": "between_tools" }` (Claude Sonnet 5.5).
    BetweenTools,
    /// Emit `effort: "none"` (`reasoning_effort: "none"` / `reasoning: { "effort": "none" }`).
    NoneEffort,
    /// Emit `thinkingConfig: { "includeThoughts": false, "thinkingBudget": 0 }` (Gemini 2.5 Flash/Lite).
    GoogleBudgetZero,
    /// Emit `thinkingConfig: { "includeThoughts": false, "thinkingLevel": "<lowest>" }` (Gemini 3+/4+).
    GoogleLowest,
    /// Reasoning is mandatory upstream: clamp `Off` to the model's lowest supported tier.
    ClampToLowest,
    /// Emit `enable_thinking: false` (Qwen / DashScope / llama.cpp).
    QwenDisable,
    /// Emit `chat_template_kwargs: { "enable_thinking": false }` (NIM / vLLM Qwen template).
    QwenChatTemplateDisable,
    /// Emit `reasoning: { "enabled": false }` (OpenRouter).
    OpenRouterDisabled,
}

/// Wire dialect for OpenAI Chat Completions compatible endpoints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OpenAiChatDialect {
    /// Standard OpenAI top-level `reasoning_effort`.
    #[default]
    Standard,
    /// Binary `thinking: { "type": "enabled" | "disabled" }` (GLM 5.0/5.1, Z.ai).
    Zai,
    /// `thinking: { "type": "enabled" }` + top-level `reasoning_effort` (GLM 5.2+).
    ZaiEffort,
    /// `thinking: { "type": "enabled", "effort": "..." }` (Moonshot Kimi).
    Kimi,
    /// Top-level `enable_thinking: true | false` (Qwen / DashScope / llama.cpp).
    Qwen,
    /// `chat_template_kwargs: { "enable_thinking": bool, "reasoning_effort"?: ... }` (NIM / vLLM).
    QwenChatTemplate,
    /// OpenRouter `reasoning: { "effort": "..." }` / `{ "enabled": false }`.
    OpenRouter,
}

/// Per-model thinking capability descriptor used to clamp and serialize [`ThinkingLevel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThinkingProfile {
    /// Wire mode for this model.
    pub mode: ThinkingControlMode,
    /// Supported depths in ascending order, plus any opt-in modes.
    pub efforts: Vec<ThinkingLevel>,
    /// Optional remap from logical level to wire value (or alias to a served effort).
    pub effort_map: BTreeMap<ThinkingLevel, String>,
    /// Preferred floor when mandatory reasoning clamps an `Off` request.
    pub default_level: Option<ThinkingLevel>,
    /// Wire strategy for [`ThinkingLevel::Off`].
    pub disable: DisablePolicy,
    /// Upstream rejects omitted/disabled reasoning; `Off` clamps to lowest unless `suppress_when_off`.
    pub requires_effort: bool,
    /// Explicit wire suppression is required when `Off` (because server defaults thinking on).
    pub suppress_when_off: bool,
    /// Anthropic adaptive thinking accepts `thinking.display` (Claude 4.7+).
    pub supports_display: bool,
    /// Whether sampling parameters (`temperature`, `top_p`, `top_k`) are accepted alongside reasoning.
    pub supports_sampling_params: bool,
    /// OpenAI Chat Completions wire dialect.
    pub openai_dialect: OpenAiChatDialect,
    /// Model-specific default token budgets (`minimal`..=`max`) for budget mode / headroom sizing.
    pub default_budgets: Option<[u32; 6]>,
    /// Known upper bound on model output tokens, if constrained.
    pub model_max_tokens: Option<u32>,
}

/// Outcome of resolving a requested [`ThinkingLevel`] against a [`ThinkingProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedThinking {
    /// Model does not support controllable thinking; emit nothing.
    Unsupported,
    /// Thinking should be explicitly disabled according to [`DisablePolicy`].
    Off(DisablePolicy),
    /// Thinking is enabled at `level` (already clamped to the model's ladder).
    Enabled {
        level: ThinkingLevel,
        /// `true` when the caller asked for `Off` but mandatory reasoning forced a minimum floor.
        forced_floor: bool,
    },
}

impl Default for ThinkingProfile {
    fn default() -> Self {
        Self {
            mode: ThinkingControlMode::Effort,
            efforts: vec![
                ThinkingLevel::Minimal,
                ThinkingLevel::Low,
                ThinkingLevel::Medium,
                ThinkingLevel::High,
                ThinkingLevel::XHigh,
            ],
            effort_map: BTreeMap::new(),
            default_level: None,
            disable: DisablePolicy::Omit,
            requires_effort: false,
            suppress_when_off: false,
            supports_display: false,
            supports_sampling_params: true,
            openai_dialect: OpenAiChatDialect::Standard,
            default_budgets: None,
            model_max_tokens: None,
        }
    }
}

impl ThinkingProfile {
    /// Constructs a profile for a non-reasoning model.
    #[must_use]
    pub fn unsupported() -> Self {
        Self {
            mode: ThinkingControlMode::Unsupported,
            efforts: Vec::new(),
            effort_map: BTreeMap::new(),
            default_level: None,
            disable: DisablePolicy::Omit,
            requires_effort: false,
            suppress_when_off: false,
            supports_display: false,
            supports_sampling_params: true,
            openai_dialect: OpenAiChatDialect::Standard,
            default_budgets: None,
            model_max_tokens: None,
        }
    }

    /// Infers a thinking capability profile from `(format, model)`.
    #[must_use]
    pub fn infer(format: ProviderFormat, model: &str) -> Self {
        Self::infer_for(format, model, "")
    }

    /// Infers a thinking capability profile from `(format, model, base_url)`.
    #[must_use]
    pub fn infer_for(format: ProviderFormat, model: &str, base_url: &str) -> Self {
        let lower_model = normalize_model_id(model);
        let lower_url = base_url.trim().to_ascii_lowercase();
        match format {
            ProviderFormat::Anthropic => infer_anthropic(&lower_model),
            ProviderFormat::Gemini => infer_gemini(&lower_model),
            ProviderFormat::OpenAi => infer_openai_chat(&lower_model, &lower_url),
            ProviderFormat::OpenAiResponses => infer_openai_responses(&lower_model, &lower_url),
            ProviderFormat::OpenAiCodex => infer_openai_codex(&lower_model),
        }
    }

    /// Lowest supported effort in canonical order, if any.
    #[must_use]
    pub fn lowest_effort(&self) -> Option<ThinkingLevel> {
        ThinkingLevel::ALL_EFFORTS
            .into_iter()
            .find(|e| self.efforts.contains(e))
    }

    /// Clamps an active [`ThinkingLevel`] against this profile's supported ladder, matching
    /// `omp`'s `clampThinkingLevelForModel`.
    ///
    /// Returns `None` for [`ThinkingLevel::Off`] or unsupported models.
    #[must_use]
    pub fn clamp_effort(&self, requested: ThinkingLevel) -> Option<ThinkingLevel> {
        if self.mode == ThinkingControlMode::Unsupported
            || self.efforts.is_empty()
            || !requested.is_enabled()
        {
            return None;
        }
        if self.efforts.contains(&requested) {
            return Some(requested);
        }
        if requested == ThinkingLevel::Persistent {
            return None;
        }
        // Alias lookup: an effort_map entry targeting a served tier takes precedence over step-down.
        if let Some(target_str) = self.effort_map.get(&requested)
            && let Ok(aliased) = target_str.parse::<ThinkingLevel>()
            && aliased.effort_index().is_some()
            && self.efforts.contains(&aliased)
            && self
                .effort_map
                .get(&aliased)
                .is_none_or(|v| v == aliased.as_str())
        {
            return Some(aliased);
        }
        let mut clamped: Option<ThinkingLevel> = None;
        for &effort in &self.efforts {
            if effort == ThinkingLevel::Persistent {
                continue;
            }
            if effort > requested {
                break;
            }
            clamped = Some(effort);
        }
        clamped.or_else(|| self.lowest_effort())
    }

    /// Resolves a requested [`ThinkingLevel`] (including [`ThinkingLevel::Off`]) against this
    /// profile, handling mandatory-reasoning floors and explicit off suppression.
    #[must_use]
    pub fn resolve(&self, requested: ThinkingLevel) -> ResolvedThinking {
        if self.mode == ThinkingControlMode::Unsupported || self.efforts.is_empty() {
            return ResolvedThinking::Unsupported;
        }
        if requested == ThinkingLevel::Off {
            if self.requires_effort
                && !self.suppress_when_off
                && let Some(floor) = self
                    .default_level
                    .filter(|level| level.effort_index().is_some())
                    .or_else(|| self.lowest_effort())
            {
                return ResolvedThinking::Enabled {
                    level: floor,
                    forced_floor: true,
                };
            }
            return ResolvedThinking::Off(self.disable);
        }
        match self.clamp_effort(requested) {
            Some(level) => ResolvedThinking::Enabled {
                level,
                forced_floor: false,
            },
            None => ResolvedThinking::Unsupported,
        }
    }

    /// Maps an already-clamped effort level to the wire string sent to the provider.
    #[must_use]
    pub fn wire_effort(&self, clamped: ThinkingLevel) -> &str {
        self.effort_map
            .get(&clamped)
            .map(String::as_str)
            .unwrap_or_else(|| clamped.as_str())
    }

    /// Resolves the token budget for `level`, honoring explicit request budget > request budget
    /// table > provider config budget table > model default budgets > `fallback`.
    #[must_use]
    pub fn resolve_budget(
        &self,
        level: ThinkingLevel,
        explicit_budget: Option<u32>,
        req_budgets: Option<&ThinkingBudgets>,
        cfg_budgets: Option<&ThinkingBudgets>,
        fallback: &[u32; 6],
    ) -> u32 {
        if level == ThinkingLevel::Persistent {
            return 0;
        }
        if let Some(b) = explicit_budget.filter(|&b| b > 0) {
            return b;
        }
        if let Some(b) = req_budgets.and_then(|t| t.get(level)).filter(|&b| b > 0) {
            return b;
        }
        if let Some(b) = cfg_budgets.and_then(|t| t.get(level)).filter(|&b| b > 0) {
            return b;
        }
        let idx = level.effort_index().unwrap_or(0);
        if let Some(table) = self.default_budgets {
            return table[idx];
        }
        fallback[idx]
    }
}

/// Computes `max_tokens` with thinking headroom added on top of the caller's desired answer budget,
/// bounded by `model_max_tokens` when known (matching `omp`'s `maxTokensWithThinkingBudget`).
#[must_use]
pub fn adjust_max_tokens_for_thinking(
    base_max_tokens: Option<u32>,
    model_max_tokens: Option<u32>,
    thinking_budget: u32,
) -> Option<u32> {
    let base = base_max_tokens?;
    let total = base.saturating_add(thinking_budget);
    Some(match model_max_tokens {
        Some(cap) => total.min(cap),
        None => total,
    })
}

/// Maps a normalized effort to Google's `thinkingConfig.thinkingLevel` wire value.
///
/// Mirrors `omp`'s `mapEffortToGoogleThinkingLevel`: `Max` collapses to `"HIGH"` and `XHigh`
/// serializes lowercase `"xhigh"` per Gemini API documentation.
///
/// # Panics
/// If passed the Codex-only `Persistent` mode instead of a normalized Google level.
#[must_use]
pub const fn map_google_thinking_level(level: ThinkingLevel) -> &'static str {
    match level {
        ThinkingLevel::Off | ThinkingLevel::Minimal => "MINIMAL",
        ThinkingLevel::Low => "LOW",
        ThinkingLevel::Medium => "MEDIUM",
        ThinkingLevel::High | ThinkingLevel::Max => "HIGH",
        ThinkingLevel::XHigh => "xhigh",
        ThinkingLevel::Persistent => panic!("Google does not support persistent reasoning"),
    }
}

/// Maps an active effort to Anthropic `output_config.effort`, clamping `"minimal"` to `"low"`
/// because Anthropic's adaptive wire vocabulary has no `"minimal"` tier.
#[must_use]
pub fn map_anthropic_adaptive_effort(profile: &ThinkingProfile, level: ThinkingLevel) -> &str {
    let mapped = profile.wire_effort(level);
    if mapped == "minimal" { "low" } else { mapped }
}

// ---------------------------------------------------------------- model version parsing

fn normalize_model_id(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    let stripped = trimmed.strip_prefix("models/").unwrap_or(&trimmed);
    // Drop leading vendor prefix like `anthropic/claude-opus-4-6` or `google/gemini-3-pro`.
    match stripped.rsplit_once('/') {
        Some((_, tail)) if !tail.is_empty() => tail.to_owned(),
        _ => stripped.to_owned(),
    }
}

/// Parses `(major, minor)` from segments like `"4-6"`, `"4.6"`, `"3-7"`, `"5.2"`, `"2.5"`, `"4"`.
fn parse_major_minor_after(s: &str, prefix: &str) -> Option<(u32, u32)> {
    let idx = s.find(prefix)?;
    parse_leading_major_minor(&s[idx + prefix.len()..])
}

fn parse_leading_major_minor(rest: &str) -> Option<(u32, u32)> {
    let bytes = rest.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 || i > 2 {
        return None;
    }
    let major: u32 = rest[..i].parse().ok()?;
    let mut minor = 0u32;
    if i < bytes.len() && (bytes[i] == b'.' || bytes[i] == b'-') {
        let j_start = i + 1;
        let mut j = j_start;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        // Only treat 1-2 digit numbers after `-`/`.` as minor version (ignore dates like `20250514`).
        let len = j - j_start;
        if (1..=2).contains(&len)
            && let Ok(m) = rest[j_start..j].parse::<u32>()
        {
            minor = m;
        }
    }
    Some((major, minor))
}

fn parse_claude_revision(model: &str) -> Option<(u32, u32)> {
    // Handles `claude-opus-4-6`, `claude-sonnet-4.6`, `claude-3-7-sonnet`, `claude-3.5-haiku`, etc.
    for marker in ["opus-", "sonnet-", "haiku-", "fable-", "mythos-", "claude-"] {
        if let Some(rev) = parse_major_minor_after(model, marker) {
            return Some(rev);
        }
    }
    None
}

fn is_fable_or_mythos(model: &str) -> bool {
    model.contains("fable") || model.contains("mythos")
}

/// Whether the revision of a Claude model is at least `since`; Fable and Mythos start at 5.
fn claude_is_at_least(model: &str, since: (u32, u32)) -> bool {
    let id = normalize_model_id(model);
    is_fable_or_mythos(&id)
        || (["claude", "opus", "sonnet", "haiku"]
            .iter()
            .any(|f| id.contains(f))
            && parse_claude_revision(&id).is_some_and(|rev| rev >= since))
}

/// Whether `model` answers any `temperature`, `top_p` or `top_k` but its default with a 400,
/// thinking or not (Claude 4.7 and later).
pub(crate) fn claude_fixes_sampling(model: &str) -> bool {
    claude_is_at_least(model, (4, 7))
}

/// Whether `model` thinks when the request does not mention thinking (Claude 5 and later).
pub(crate) fn claude_thinks_by_default(model: &str) -> bool {
    claude_is_at_least(model, (5, 0))
}

fn infer_anthropic(model: &str) -> ThinkingProfile {
    let is_claude = model.contains("claude")
        || model.contains("opus")
        || model.contains("sonnet")
        || model.contains("haiku")
        || is_fable_or_mythos(model);

    if !is_claude {
        // Third-party Anthropic-compatible models (MiniMax, GLM via Anthropic endpoint, etc.).
        if model.contains("minimax") && (model.contains("m2") || model.contains("m3")) {
            return ThinkingProfile {
                mode: ThinkingControlMode::AnthropicAdaptive,
                efforts: vec![
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                ],
                disable: DisablePolicy::ThinkingDisabled,
                supports_sampling_params: false,
                default_budgets: Some(ANTHROPIC_DEFAULT_BUDGETS),
                ..Default::default()
            };
        }
        return ThinkingProfile {
            mode: ThinkingControlMode::Budget,
            efforts: vec![
                ThinkingLevel::Minimal,
                ThinkingLevel::Low,
                ThinkingLevel::Medium,
                ThinkingLevel::High,
                ThinkingLevel::XHigh,
            ],
            disable: DisablePolicy::ThinkingDisabled,
            supports_sampling_params: false,
            default_budgets: Some(ANTHROPIC_DEFAULT_BUDGETS),
            ..Default::default()
        };
    }

    let is_fable_or_mythos = is_fable_or_mythos(model);
    let rev = parse_claude_revision(model).or(is_fable_or_mythos.then_some((5, 0)));
    let is_opus = model.contains("opus");
    let is_sonnet = model.contains("sonnet");
    let is_haiku = model.contains("haiku");

    if let Some((maj, min)) = rev {
        if (maj, min) < (3, 7) {
            return ThinkingProfile::unsupported();
        }
        // Haiku stays on budget thinking until 5.5, its first adaptive generation.
        if is_haiku && (maj, min) < (5, 5) {
            return ThinkingProfile {
                mode: ThinkingControlMode::Budget,
                efforts: vec![
                    ThinkingLevel::Minimal,
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                    ThinkingLevel::XHigh,
                ],
                disable: DisablePolicy::ThinkingDisabled,
                supports_sampling_params: false,
                default_budgets: Some(ANTHROPIC_DEFAULT_BUDGETS),
                ..Default::default()
            };
        }
        // Claude >= 4.7 (Opus/Sonnet 4.7+, Haiku 5.5+, Fable/Mythos 5+)
        if (maj, min) >= (4, 7) || is_fable_or_mythos {
            // These answer every way to turn thinking off with a 400; low effort is the least.
            let always_thinks = is_fable_or_mythos
                || (is_opus && (maj, min) >= (5, 5))
                || (is_sonnet && (maj, min) >= (5, 6));
            let disable = if always_thinks {
                DisablePolicy::ClampToLowest
            } else if is_sonnet && (maj, min) == (5, 5) {
                DisablePolicy::BetweenTools
            } else {
                DisablePolicy::ThinkingDisabled
            };
            return ThinkingProfile {
                mode: ThinkingControlMode::AnthropicAdaptive,
                efforts: vec![
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                    ThinkingLevel::XHigh,
                    ThinkingLevel::Max,
                ],
                disable,
                requires_effort: always_thinks,
                supports_display: true,
                supports_sampling_params: false,
                default_budgets: Some(ANTHROPIC_DEFAULT_BUDGETS),
                ..Default::default()
            };
        }
        // Claude 4.6: adaptive thinking without `display` field.
        if (maj, min) == (4, 6) {
            let efforts = if is_opus {
                vec![
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                    ThinkingLevel::Max,
                ]
            } else {
                vec![
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                ]
            };
            return ThinkingProfile {
                mode: ThinkingControlMode::AnthropicAdaptive,
                efforts,
                disable: DisablePolicy::ThinkingDisabled,
                supports_display: false,
                supports_sampling_params: false,
                default_budgets: Some(ANTHROPIC_DEFAULT_BUDGETS),
                ..Default::default()
            };
        }
        // Claude Opus 4.5: hybrid budget + output_config.effort.
        if is_opus && (maj, min) == (4, 5) {
            return ThinkingProfile {
                mode: ThinkingControlMode::AnthropicBudgetEffort,
                efforts: vec![
                    ThinkingLevel::Minimal,
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                    ThinkingLevel::XHigh,
                ],
                disable: DisablePolicy::ThinkingDisabled,
                supports_sampling_params: false,
                default_budgets: Some(ANTHROPIC_DEFAULT_BUDGETS),
                ..Default::default()
            };
        }
    }

    // Claude 3.7 .. 4.5 (Sonnet 3.7/4.0/4.5, Opus 4.0/4.1, etc.)
    ThinkingProfile {
        mode: ThinkingControlMode::Budget,
        efforts: vec![
            ThinkingLevel::Minimal,
            ThinkingLevel::Low,
            ThinkingLevel::Medium,
            ThinkingLevel::High,
            ThinkingLevel::XHigh,
        ],
        disable: DisablePolicy::ThinkingDisabled,
        supports_sampling_params: false,
        default_budgets: Some(ANTHROPIC_DEFAULT_BUDGETS),
        ..Default::default()
    }
}

fn infer_gemini(model: &str) -> ThinkingProfile {
    let rev = parse_major_minor_after(model, "gemini-");
    let is_pro = model.contains("pro");
    let is_flash = model.contains("flash");
    let is_lite = model.contains("lite");

    if let Some((maj, min)) = rev {
        if (maj, min) < (2, 5) && !model.contains("thinking") {
            return ThinkingProfile::unsupported();
        }
        if maj >= 3 {
            // Gemini 4 Neon / Hydrogen expose `xhigh`.
            if model.contains("hydrogen") || model.contains("neon") {
                return ThinkingProfile {
                    mode: ThinkingControlMode::GoogleLevel,
                    efforts: vec![
                        ThinkingLevel::Low,
                        ThinkingLevel::Medium,
                        ThinkingLevel::High,
                        ThinkingLevel::XHigh,
                    ],
                    disable: DisablePolicy::GoogleLowest,
                    requires_effort: true,
                    suppress_when_off: true,
                    default_budgets: Some(GOOGLE_DEFAULT_BUDGETS),
                    ..Default::default()
                };
            }
            if model.contains("argon") || model.contains("carbon") {
                return ThinkingProfile {
                    mode: ThinkingControlMode::GoogleLevel,
                    efforts: vec![
                        ThinkingLevel::Low,
                        ThinkingLevel::Medium,
                        ThinkingLevel::High,
                    ],
                    disable: DisablePolicy::GoogleLowest,
                    requires_effort: true,
                    suppress_when_off: true,
                    default_budgets: Some(GOOGLE_DEFAULT_BUDGETS),
                    ..Default::default()
                };
            }
            if is_pro {
                return ThinkingProfile {
                    mode: ThinkingControlMode::GoogleLevel,
                    efforts: vec![ThinkingLevel::Low, ThinkingLevel::High],
                    disable: DisablePolicy::ClampToLowest,
                    requires_effort: true,
                    suppress_when_off: false,
                    default_budgets: Some(GOOGLE_DEFAULT_BUDGETS),
                    ..Default::default()
                };
            }
            if is_flash && (maj, min) >= (3, 7) {
                return ThinkingProfile {
                    mode: ThinkingControlMode::GoogleLevel,
                    efforts: vec![
                        ThinkingLevel::Low,
                        ThinkingLevel::Medium,
                        ThinkingLevel::High,
                    ],
                    disable: DisablePolicy::GoogleLowest,
                    requires_effort: true,
                    suppress_when_off: true,
                    default_budgets: Some(GOOGLE_DEFAULT_BUDGETS),
                    ..Default::default()
                };
            }
            // Gemini 3.0..3.6 Flash / Lite / generic 3+
            let efforts = if is_flash || is_lite {
                vec![
                    ThinkingLevel::Minimal,
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                ]
            } else {
                vec![
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                ]
            };
            return ThinkingProfile {
                mode: ThinkingControlMode::GoogleLevel,
                efforts,
                disable: DisablePolicy::GoogleLowest,
                requires_effort: true,
                suppress_when_off: true,
                default_budgets: Some(GOOGLE_DEFAULT_BUDGETS),
                ..Default::default()
            };
        }
        // Gemini 2.5 family (budget mode).
        if is_pro {
            return ThinkingProfile {
                mode: ThinkingControlMode::Budget,
                efforts: vec![
                    ThinkingLevel::Minimal,
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                ],
                disable: DisablePolicy::ClampToLowest,
                requires_effort: true,
                suppress_when_off: false,
                default_budgets: Some(GEMINI_25_PRO_BUDGETS),
                ..Default::default()
            };
        }
        return ThinkingProfile {
            mode: ThinkingControlMode::Budget,
            efforts: vec![
                ThinkingLevel::Minimal,
                ThinkingLevel::Low,
                ThinkingLevel::Medium,
                ThinkingLevel::High,
            ],
            disable: DisablePolicy::GoogleBudgetZero,
            requires_effort: false,
            suppress_when_off: true,
            default_budgets: Some(GEMINI_25_FLASH_BUDGETS),
            ..Default::default()
        };
    }

    // Unknown non-3+ model on Gemini wire: budget mode with Google default ladder.
    ThinkingProfile {
        mode: ThinkingControlMode::Budget,
        efforts: vec![
            ThinkingLevel::Minimal,
            ThinkingLevel::Low,
            ThinkingLevel::Medium,
            ThinkingLevel::High,
        ],
        disable: DisablePolicy::GoogleBudgetZero,
        requires_effort: false,
        suppress_when_off: true,
        default_budgets: Some(GOOGLE_DEFAULT_BUDGETS),
        ..Default::default()
    }
}

fn is_openai_o_series(model: &str) -> bool {
    let bytes = model.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'o' || !matches!(bytes[1], b'1' | b'3' | b'4') {
        return false;
    }
    bytes.len() == 2 || matches!(bytes[2], b'-' | b'.' | b'_')
}

fn is_non_reasoning_gpt(model: &str) -> bool {
    model.starts_with("gpt-3") || model.starts_with("gpt-4")
}

fn infer_openai_family(model: &str) -> Option<ThinkingProfile> {
    if is_non_reasoning_gpt(model) {
        return Some(ThinkingProfile::unsupported());
    }
    if is_openai_o_series(model) {
        return Some(ThinkingProfile {
            mode: ThinkingControlMode::Effort,
            efforts: vec![
                ThinkingLevel::Low,
                ThinkingLevel::Medium,
                ThinkingLevel::High,
            ],
            disable: DisablePolicy::ClampToLowest,
            requires_effort: true,
            supports_sampling_params: false,
            ..Default::default()
        });
    }
    if model.contains("codex-mini") {
        let efforts = if model.contains("5.1") {
            vec![ThinkingLevel::Medium, ThinkingLevel::High]
        } else {
            vec![
                ThinkingLevel::Minimal,
                ThinkingLevel::Low,
                ThinkingLevel::Medium,
                ThinkingLevel::High,
                ThinkingLevel::XHigh,
            ]
        };
        return Some(ThinkingProfile {
            mode: ThinkingControlMode::Effort,
            efforts,
            disable: DisablePolicy::Omit,
            supports_sampling_params: false,
            ..Default::default()
        });
    }
    if let Some((maj, min)) = parse_major_minor_after(model, "gpt-")
        && maj >= 5
    {
        if (maj, min) >= (5, 6) {
            return Some(ThinkingProfile {
                mode: ThinkingControlMode::Effort,
                efforts: vec![
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                    ThinkingLevel::XHigh,
                    ThinkingLevel::Max,
                ],
                disable: DisablePolicy::NoneEffort,
                supports_sampling_params: false,
                ..Default::default()
            });
        }
        if (maj, min) >= (5, 2) {
            return Some(ThinkingProfile {
                mode: ThinkingControlMode::Effort,
                efforts: vec![
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                    ThinkingLevel::XHigh,
                ],
                disable: DisablePolicy::NoneEffort,
                supports_sampling_params: false,
                ..Default::default()
            });
        }
        // gpt-5 / gpt-5.1
        let disable = if (maj, min) >= (5, 1) {
            DisablePolicy::NoneEffort
        } else {
            DisablePolicy::Omit
        };
        return Some(ThinkingProfile {
            mode: ThinkingControlMode::Effort,
            efforts: vec![
                ThinkingLevel::Minimal,
                ThinkingLevel::Low,
                ThinkingLevel::Medium,
                ThinkingLevel::High,
            ],
            disable,
            supports_sampling_params: false,
            ..Default::default()
        });
    }
    None
}

fn infer_openai_chat(model: &str, base_url: &str) -> ThinkingProfile {
    let is_openrouter = base_url.contains("openrouter.ai");
    let is_fireworks = base_url.contains("fireworks.ai");
    let is_nim = base_url.contains("integrate.api.nvidia.com");

    let mut profile = if let Some(p) = infer_openai_family(model) {
        p
    } else if model.starts_with("glm-") {
        let rev = parse_major_minor_after(model, "glm-");
        let zai_effort = rev.is_some_and(|r| r >= (5, 2));
        ThinkingProfile {
            mode: ThinkingControlMode::Effort,
            efforts: vec![
                ThinkingLevel::Low,
                ThinkingLevel::Medium,
                ThinkingLevel::High,
            ],
            disable: DisablePolicy::ThinkingDisabled,
            openai_dialect: if zai_effort {
                OpenAiChatDialect::ZaiEffort
            } else {
                OpenAiChatDialect::Zai
            },
            ..Default::default()
        }
    } else if model.contains("kimi") {
        ThinkingProfile {
            mode: ThinkingControlMode::Effort,
            efforts: vec![
                ThinkingLevel::Low,
                ThinkingLevel::Medium,
                ThinkingLevel::High,
            ],
            disable: DisablePolicy::ThinkingDisabled,
            openai_dialect: OpenAiChatDialect::Kimi,
            ..Default::default()
        }
    } else if model.contains("qwen3") || model.contains("qwq") {
        ThinkingProfile {
            mode: ThinkingControlMode::Effort,
            efforts: vec![
                ThinkingLevel::Low,
                ThinkingLevel::Medium,
                ThinkingLevel::High,
                ThinkingLevel::XHigh,
            ],
            disable: if is_nim {
                DisablePolicy::QwenChatTemplateDisable
            } else {
                DisablePolicy::QwenDisable
            },
            openai_dialect: if is_nim {
                OpenAiChatDialect::QwenChatTemplate
            } else {
                OpenAiChatDialect::Qwen
            },
            ..Default::default()
        }
    } else if model.contains("grok") {
        let rev = parse_major_minor_after(model, "grok-");
        let efforts = if rev.is_some_and(|r| r >= (4, 6)) {
            vec![
                ThinkingLevel::Low,
                ThinkingLevel::Medium,
                ThinkingLevel::High,
                ThinkingLevel::XHigh,
            ]
        } else {
            vec![
                ThinkingLevel::Low,
                ThinkingLevel::Medium,
                ThinkingLevel::High,
            ]
        };
        ThinkingProfile {
            mode: ThinkingControlMode::Effort,
            efforts,
            disable: DisablePolicy::Omit,
            ..Default::default()
        }
    } else if model.contains("deepseek") {
        ThinkingProfile {
            mode: ThinkingControlMode::Effort,
            efforts: vec![
                ThinkingLevel::Minimal,
                ThinkingLevel::Low,
                ThinkingLevel::Medium,
                ThinkingLevel::High,
            ],
            disable: DisablePolicy::Omit,
            ..Default::default()
        }
    } else {
        ThinkingProfile::default()
    };

    if is_openrouter && profile.mode != ThinkingControlMode::Unsupported {
        profile.openai_dialect = OpenAiChatDialect::OpenRouter;
        profile.disable = DisablePolicy::OpenRouterDisabled;
    }
    if is_fireworks && profile.mode != ThinkingControlMode::Unsupported {
        profile
            .effort_map
            .entry(ThinkingLevel::Minimal)
            .or_insert_with(|| "none".to_owned());
    }
    profile
}

fn infer_openai_responses(model: &str, base_url: &str) -> ThinkingProfile {
    let mut profile = infer_openai_family(model).unwrap_or_else(|| {
        if model.contains("grok") {
            let rev = parse_major_minor_after(model, "grok-");
            let efforts = if rev.is_some_and(|r| r >= (4, 6)) {
                vec![
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                    ThinkingLevel::XHigh,
                ]
            } else {
                vec![
                    ThinkingLevel::Low,
                    ThinkingLevel::Medium,
                    ThinkingLevel::High,
                ]
            };
            ThinkingProfile {
                mode: ThinkingControlMode::Effort,
                efforts,
                disable: DisablePolicy::Omit,
                ..Default::default()
            }
        } else {
            ThinkingProfile::default()
        }
    });
    if base_url.contains("openrouter.ai") && profile.mode != ThinkingControlMode::Unsupported {
        profile.disable = DisablePolicy::OpenRouterDisabled;
    }
    profile
}

fn infer_openai_codex(model: &str) -> ThinkingProfile {
    let mut profile = infer_openai_family(model).unwrap_or_else(|| ThinkingProfile {
        mode: ThinkingControlMode::Effort,
        efforts: vec![
            ThinkingLevel::Minimal,
            ThinkingLevel::Low,
            ThinkingLevel::Medium,
            ThinkingLevel::High,
            ThinkingLevel::XHigh,
        ],
        disable: DisablePolicy::NoneEffort,
        supports_sampling_params: false,
        ..Default::default()
    });
    if matches!(model, "gpt-6.3-astra" | "gpt-6.3-astra-wm") {
        profile.efforts.push(ThinkingLevel::Persistent);
        profile
            .effort_map
            .insert(ThinkingLevel::Persistent, "disabled".to_owned());
    }
    profile
}

// ---------------------------------------------------------------- in-band thinking tag splitter

struct TagSpec {
    open: &'static str,
    close: &'static str,
}

const INBAND_TAGS: [TagSpec; 4] = [
    TagSpec {
        open: "<think>",
        close: "</think>",
    },
    TagSpec {
        open: "<thinking>",
        close: "</thinking>",
    },
    TagSpec {
        open: "<scratchpad>",
        close: "</scratchpad>",
    },
    TagSpec {
        open: "<|channel>thought\n",
        close: "<channel|>",
    },
];

const MAX_TAG_LEN: usize = 18; // "<|channel>thought\n".len()

/// Streaming scanner that recovers leaked in-band thinking blocks (`<think>...</think>`,
/// `<thinking>...</thinking>`, `<scratchpad>...</scratchpad>`, `<|channel>thought\n...<channel|>`)
/// from a model's text channel while ignoring tags inside Markdown inline code spans and fenced
/// code blocks (modeled on `omp`'s `ThinkingInbandScanner`).
#[derive(Debug, Default)]
pub struct ThinkingTagSplitter {
    buf: String,
    active_close: Option<&'static str>,
    /// Length of the open backtick run when inside inline code or a fenced code block (0 = prose).
    code_ticks: usize,
    /// `true` when `code_ticks >= 3` opened a fenced block (closes only at line start).
    code_fenced: bool,
    /// `true` when the next character in `buf` is at the start of a line (modulo <=3 spaces).
    at_line_start: bool,
}

impl ThinkingTagSplitter {
    /// Creates a new splitter positioned at line start in visible prose.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            active_close: None,
            code_ticks: 0,
            code_fenced: false,
            at_line_start: true,
        }
    }

    /// Feeds a streaming text chunk and returns normalized [`StreamEvent`] items.
    pub fn feed(&mut self, chunk: &str) -> Vec<StreamEvent> {
        if chunk.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(chunk);
        self.drain(false)
    }

    /// Flushes any held partial-tag tail at end-of-stream.
    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut out = self.drain(true);
        if !self.buf.is_empty() {
            let tail = std::mem::take(&mut self.buf);
            if self.active_close.is_some() {
                push_merged(&mut out, true, &tail);
            } else {
                push_merged(&mut out, false, &tail);
            }
            self.active_close = None;
        }
        out
    }

    fn drain(&mut self, final_flush: bool) -> Vec<StreamEvent> {
        let mut out = Vec::new();
        loop {
            if self.buf.is_empty() {
                break;
            }
            if self.code_ticks > 0 {
                if !self.scan_code(final_flush, &mut out) {
                    break;
                }
                continue;
            }
            if let Some(close) = self.active_close {
                if let Some(pos) = self.buf.find(close) {
                    let think_part = self.buf[..pos].to_owned();
                    let rest_start = pos + close.len();
                    self.buf.drain(..rest_start);
                    if !think_part.is_empty() {
                        push_merged(&mut out, true, &think_part);
                    }
                    self.active_close = None;
                    self.at_line_start = true;
                    continue;
                }
                if !final_flush {
                    let hold = trailing_prefix_len(&self.buf, &[close]);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let part = self.buf[..emit_len].to_owned();
                        self.buf.drain(..emit_len);
                        push_merged(&mut out, true, &part);
                    }
                }
                break;
            }

            // Prose scan: find earliest tag open or backtick run.
            match self.scan_prose(final_flush) {
                ProseStep::Tag { index, close } => {
                    let before = self.buf[..index].to_owned();
                    let open_len = INBAND_TAGS
                        .iter()
                        .find(|t| t.close == close)
                        .map_or(0, |t| t.open.len());
                    self.buf.drain(..index + open_len);
                    if !before.is_empty() {
                        push_merged(&mut out, false, &before);
                    }
                    self.active_close = Some(close);
                    self.at_line_start = true;
                }
                ProseStep::Code {
                    index,
                    ticks,
                    fenced,
                } => {
                    let end = index + ticks;
                    let slice = self.buf[..end].to_owned();
                    self.buf.drain(..end);
                    self.at_line_start = slice.ends_with('\n');
                    push_merged(&mut out, false, &slice);
                    self.code_ticks = ticks;
                    self.code_fenced = fenced;
                }
                ProseStep::Hold(index) => {
                    if index > 0 {
                        let slice = self.buf[..index].to_owned();
                        self.buf.drain(..index);
                        self.at_line_start = trailing_line_start(&slice, self.at_line_start);
                        push_merged(&mut out, false, &slice);
                    }
                    break;
                }
                ProseStep::None => {
                    let all = std::mem::take(&mut self.buf);
                    self.at_line_start = trailing_line_start(&all, self.at_line_start);
                    push_merged(&mut out, false, &all);
                    break;
                }
            }
        }
        out
    }

    fn scan_code(&mut self, final_flush: bool, out: &mut Vec<StreamEvent>) -> bool {
        let bytes = self.buf.as_bytes();
        let mut i = 0;
        let mut line_start = self.at_line_start;
        while i < bytes.len() {
            if bytes[i] == b'\n' {
                line_start = true;
                i += 1;
                continue;
            }
            if line_start && matches!(bytes[i], b' ' | b'\t') {
                i += 1;
                continue;
            }
            if bytes[i] == b'`' {
                let mut run = 0;
                while i + run < bytes.len() && bytes[i + run] == b'`' {
                    run += 1;
                }
                if !final_flush && i + run == bytes.len() {
                    if i > 0 {
                        let prefix = self.buf[..i].to_owned();
                        self.buf.drain(..i);
                        self.at_line_start = trailing_line_start(&prefix, self.at_line_start);
                        push_merged(out, false, &prefix);
                    }
                    return false;
                }
                let closes = if self.code_fenced {
                    line_start && run >= self.code_ticks
                } else {
                    run == self.code_ticks
                };
                if closes {
                    let end = i + run;
                    let slice = self.buf[..end].to_owned();
                    self.buf.drain(..end);
                    self.at_line_start = false;
                    self.code_ticks = 0;
                    self.code_fenced = false;
                    push_merged(out, false, &slice);
                    return true;
                }
                line_start = false;
                i += run;
                continue;
            }
            line_start = false;
            i += 1;
        }
        if !self.buf.is_empty() {
            let all = std::mem::take(&mut self.buf);
            self.at_line_start = line_start;
            push_merged(out, false, &all);
        }
        false
    }

    fn scan_prose(&self, final_flush: bool) -> ProseStep {
        let bytes = self.buf.as_bytes();
        let mut i = 0;
        let mut line_start = self.at_line_start;
        let hold_from = if final_flush {
            bytes.len()
        } else {
            bytes.len().saturating_sub(MAX_TAG_LEN - 1)
        };
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\n' {
                line_start = true;
                i += 1;
                continue;
            }
            if b == b'<' {
                let tail = &self.buf[i..];
                for tag in &INBAND_TAGS {
                    if tail.starts_with(tag.open) {
                        return ProseStep::Tag {
                            index: i,
                            close: tag.close,
                        };
                    }
                }
                if i >= hold_from
                    && INBAND_TAGS
                        .iter()
                        .any(|t| t.open.len() > tail.len() && t.open.starts_with(tail))
                {
                    return ProseStep::Hold(i);
                }
                line_start = false;
                i += 1;
                continue;
            }
            if b == b'`' {
                let mut run = 0;
                while i + run < bytes.len() && bytes[i + run] == b'`' {
                    run += 1;
                }
                if !final_flush && i + run == bytes.len() {
                    return ProseStep::Hold(i);
                }
                let fenced = run >= 3 && line_start;
                return ProseStep::Code {
                    index: i,
                    ticks: run,
                    fenced,
                };
            }
            if line_start && matches!(b, b' ' | b'\t') {
                i += 1;
                continue;
            }
            line_start = false;
            i += 1;
        }
        ProseStep::None
    }
}

enum ProseStep {
    Tag {
        index: usize,
        close: &'static str,
    },
    Code {
        index: usize,
        ticks: usize,
        fenced: bool,
    },
    Hold(usize),
    None,
}

fn trailing_line_start(text: &str, prior: bool) -> bool {
    let mut at_start = prior;
    for b in text.bytes() {
        if b == b'\n' {
            at_start = true;
        } else if !matches!(b, b' ' | b'\t') {
            at_start = false;
        }
    }
    at_start
}

fn trailing_prefix_len(buf: &str, targets: &[&str]) -> usize {
    let max_hold = targets
        .iter()
        .map(|t| t.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let start = buf.ceil_char_boundary(buf.len().saturating_sub(max_hold));
    let mut best = 0usize;
    for (idx, _) in buf[start..].char_indices() {
        let abs = start + idx;
        let tail = &buf[abs..];
        if targets
            .iter()
            .any(|t| t.len() > tail.len() && t.starts_with(tail))
        {
            best = best.max(tail.len());
        }
    }
    best
}

fn push_merged(out: &mut Vec<StreamEvent>, thinking: bool, text: &str) {
    if text.is_empty() {
        return;
    }
    match (thinking, out.last_mut()) {
        (true, Some(StreamEvent::ThinkingDelta(prev))) => prev.push_str(text),
        (false, Some(StreamEvent::TextDelta(prev))) => prev.push_str(text),
        (true, _) => out.push(StreamEvent::ThinkingDelta(text.to_owned())),
        (false, _) => out.push(StreamEvent::TextDelta(text.to_owned())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_level_parse_order_and_serde() {
        for (raw, expected) in [
            ("off", ThinkingLevel::Off),
            ("NONE", ThinkingLevel::Off),
            ("disabled", ThinkingLevel::Off),
            ("min", ThinkingLevel::Minimal),
            ("minimal", ThinkingLevel::Minimal),
            ("lo", ThinkingLevel::Low),
            ("low", ThinkingLevel::Low),
            ("med", ThinkingLevel::Medium),
            ("medium", ThinkingLevel::Medium),
            ("hi", ThinkingLevel::High),
            ("high", ThinkingLevel::High),
            ("xhigh", ThinkingLevel::XHigh),
            ("x-high", ThinkingLevel::XHigh),
            ("max", ThinkingLevel::Max),
            ("maximum", ThinkingLevel::Max),
            ("persistent", ThinkingLevel::Persistent),
        ] {
            assert_eq!(raw.parse::<ThinkingLevel>().unwrap(), expected);
        }
        assert!("bogus".parse::<ThinkingLevel>().is_err());
        assert!(ThinkingLevel::Off < ThinkingLevel::Minimal);
        assert!(ThinkingLevel::Minimal < ThinkingLevel::Low);
        assert!(ThinkingLevel::Low < ThinkingLevel::Medium);
        assert!(ThinkingLevel::Medium < ThinkingLevel::High);
        assert!(ThinkingLevel::High < ThinkingLevel::XHigh);
        assert!(ThinkingLevel::XHigh < ThinkingLevel::Max);
        let j = serde_json::to_string(&ThinkingLevel::XHigh).unwrap();
        assert_eq!(j, "\"xhigh\"");
        assert_eq!(
            serde_json::from_str::<ThinkingLevel>(&j).unwrap(),
            ThinkingLevel::XHigh
        );
    }

    #[test]
    fn infer_anthropic_profiles_and_clamping() {
        let p35 = ThinkingProfile::infer(ProviderFormat::Anthropic, "claude-3-5-sonnet-20241022");
        assert_eq!(p35.mode, ThinkingControlMode::Unsupported);
        assert_eq!(
            p35.resolve(ThinkingLevel::High),
            ResolvedThinking::Unsupported
        );

        let p37 = ThinkingProfile::infer(ProviderFormat::Anthropic, "claude-3-7-sonnet-20250219");
        assert_eq!(p37.mode, ThinkingControlMode::Budget);
        assert_eq!(
            p37.clamp_effort(ThinkingLevel::Max),
            Some(ThinkingLevel::XHigh)
        );

        let p45 = ThinkingProfile::infer(ProviderFormat::Anthropic, "claude-opus-4-5-20251101");
        assert_eq!(p45.mode, ThinkingControlMode::AnthropicBudgetEffort);

        let s46 = ThinkingProfile::infer(ProviderFormat::Anthropic, "claude-sonnet-4-6");
        assert_eq!(s46.mode, ThinkingControlMode::AnthropicAdaptive);
        assert!(!s46.supports_display);
        assert_eq!(
            s46.clamp_effort(ThinkingLevel::Minimal),
            Some(ThinkingLevel::Low)
        );
        assert_eq!(
            s46.clamp_effort(ThinkingLevel::Max),
            Some(ThinkingLevel::High)
        );

        let o46 = ThinkingProfile::infer(ProviderFormat::Anthropic, "claude-opus-4-6");
        assert_eq!(o46.mode, ThinkingControlMode::AnthropicAdaptive);
        assert_eq!(
            o46.clamp_effort(ThinkingLevel::XHigh),
            Some(ThinkingLevel::High)
        );
        assert_eq!(
            o46.clamp_effort(ThinkingLevel::Max),
            Some(ThinkingLevel::Max)
        );

        let o47 = ThinkingProfile::infer(ProviderFormat::Anthropic, "claude-opus-4-7");
        assert_eq!(o47.mode, ThinkingControlMode::AnthropicAdaptive);
        assert!(o47.supports_display);
        assert_eq!(
            o47.clamp_effort(ThinkingLevel::XHigh),
            Some(ThinkingLevel::XHigh)
        );

        let s55 = ThinkingProfile::infer(ProviderFormat::Anthropic, "claude-sonnet-5-5");
        assert_eq!(s55.disable, DisablePolicy::BetweenTools);

        let h45 = ThinkingProfile::infer(ProviderFormat::Anthropic, "claude-haiku-4-5");
        assert_eq!(h45.mode, ThinkingControlMode::Budget);
        let h55 = ThinkingProfile::infer(ProviderFormat::Anthropic, "claude-haiku-5-5");
        assert_eq!(h55.mode, ThinkingControlMode::AnthropicAdaptive);
    }

    #[test]
    fn infer_gemini_profiles_and_clamping() {
        let g20 = ThinkingProfile::infer(ProviderFormat::Gemini, "gemini-2.0-flash");
        assert_eq!(g20.mode, ThinkingControlMode::Unsupported);

        let g25p = ThinkingProfile::infer(ProviderFormat::Gemini, "gemini-2.5-pro");
        assert_eq!(g25p.mode, ThinkingControlMode::Budget);
        assert_eq!(
            g25p.resolve(ThinkingLevel::Off),
            ResolvedThinking::Enabled {
                level: ThinkingLevel::Minimal,
                forced_floor: true
            }
        );
        assert_eq!(
            g25p.resolve_budget(
                ThinkingLevel::Minimal,
                None,
                None,
                None,
                &GOOGLE_DEFAULT_BUDGETS
            ),
            128
        );

        let g25f = ThinkingProfile::infer(ProviderFormat::Gemini, "gemini-2.5-flash");
        assert_eq!(g25f.mode, ThinkingControlMode::Budget);
        assert_eq!(
            g25f.resolve(ThinkingLevel::Off),
            ResolvedThinking::Off(DisablePolicy::GoogleBudgetZero)
        );

        let g3p = ThinkingProfile::infer(ProviderFormat::Gemini, "models/gemini-3-pro");
        assert_eq!(g3p.mode, ThinkingControlMode::GoogleLevel);
        assert_eq!(
            g3p.clamp_effort(ThinkingLevel::Medium),
            Some(ThinkingLevel::Low)
        );
        assert_eq!(
            g3p.resolve(ThinkingLevel::Off),
            ResolvedThinking::Enabled {
                level: ThinkingLevel::Low,
                forced_floor: true
            }
        );

        let g4n = ThinkingProfile::infer(ProviderFormat::Gemini, "gemini-4-neon");
        assert_eq!(g4n.mode, ThinkingControlMode::GoogleLevel);
        assert_eq!(
            g4n.clamp_effort(ThinkingLevel::XHigh),
            Some(ThinkingLevel::XHigh)
        );
        assert_eq!(map_google_thinking_level(ThinkingLevel::XHigh), "xhigh");
        assert_eq!(
            g4n.resolve(ThinkingLevel::Off),
            ResolvedThinking::Off(DisablePolicy::GoogleLowest)
        );
    }

    #[test]
    fn infer_openai_and_compat_profiles() {
        let g4o = ThinkingProfile::infer(ProviderFormat::OpenAi, "gpt-4o");
        assert_eq!(g4o.mode, ThinkingControlMode::Unsupported);

        let o3 = ThinkingProfile::infer(ProviderFormat::OpenAiResponses, "o3-mini");
        assert_eq!(
            o3.resolve(ThinkingLevel::Off),
            ResolvedThinking::Enabled {
                level: ThinkingLevel::Low,
                forced_floor: true
            }
        );
        assert!(!o3.supports_sampling_params);

        let g52 = ThinkingProfile::infer(ProviderFormat::OpenAiCodex, "gpt-5.2-codex");
        assert_eq!(
            g52.clamp_effort(ThinkingLevel::Minimal),
            Some(ThinkingLevel::Low)
        );
        assert_eq!(
            g52.clamp_effort(ThinkingLevel::Max),
            Some(ThinkingLevel::XHigh)
        );
        assert_eq!(
            g52.resolve(ThinkingLevel::Off),
            ResolvedThinking::Off(DisablePolicy::NoneEffort)
        );

        let g56 = ThinkingProfile::infer(ProviderFormat::OpenAiCodex, "gpt-5.6");
        assert_eq!(
            g56.clamp_effort(ThinkingLevel::Max),
            Some(ThinkingLevel::Max)
        );

        let glm = ThinkingProfile::infer(ProviderFormat::OpenAi, "glm-5.2");
        assert_eq!(glm.openai_dialect, OpenAiChatDialect::ZaiEffort);

        let qwen = ThinkingProfile::infer(ProviderFormat::OpenAi, "qwen3-32b");
        assert_eq!(qwen.openai_dialect, OpenAiChatDialect::Qwen);

        let or = ThinkingProfile::infer_for(
            ProviderFormat::OpenAi,
            "deepseek/deepseek-r1",
            "https://openrouter.ai/api/v1",
        );
        assert_eq!(or.openai_dialect, OpenAiChatDialect::OpenRouter);
        assert_eq!(or.disable, DisablePolicy::OpenRouterDisabled);
    }

    #[test]
    fn persistent_is_opt_in_and_never_a_depth() {
        use ThinkingLevel::{High, Low, Max, Minimal, Off, Persistent};

        assert_eq!(
            serde_json::to_string(&Persistent).unwrap(),
            "\"persistent\""
        );
        assert_eq!(Persistent.effort_index(), None);
        for model in ["openai-codex/gpt-6.3-astra", "gpt-6.3-astra-wm"] {
            let p = ThinkingProfile::infer(ProviderFormat::OpenAiCodex, model);
            assert_eq!(p.clamp_effort(Persistent), Some(Persistent));
            assert_eq!(p.wire_effort(Persistent), "disabled");
            assert_eq!(p.clamp_effort(Minimal), Some(Low));
            assert_eq!(p.clamp_effort(Max), Some(Max));
            assert_eq!(
                p.resolve(Off),
                ResolvedThinking::Off(DisablePolicy::NoneEffort)
            );
        }
        let mut p = ThinkingProfile::infer(ProviderFormat::OpenAiCodex, "gpt-6.2-astra");
        assert_eq!(p.resolve(Persistent), ResolvedThinking::Unsupported);
        p.efforts = vec![Persistent];
        assert_eq!(p.lowest_effort(), None);
        assert_eq!(p.clamp_effort(High), None);
    }

    #[test]
    fn effort_map_alias_wins_before_step_down() {
        let mut p = ThinkingProfile {
            mode: ThinkingControlMode::Effort,
            efforts: vec![ThinkingLevel::Low, ThinkingLevel::High, ThinkingLevel::Max],
            ..Default::default()
        };
        p.effort_map
            .insert(ThinkingLevel::Medium, "high".to_owned());
        assert_eq!(
            p.clamp_effort(ThinkingLevel::Medium),
            Some(ThinkingLevel::High)
        );
    }

    #[test]
    fn split_multibyte_thought() {
        let mut s = ThinkingTagSplitter::new();
        let mut v = s.feed("<think>é123456");
        v.extend(s.feed("</think>answer"));
        v.extend(s.finish());
        assert!(
            matches!(&v[..],[StreamEvent::ThinkingDelta(t),StreamEvent::TextDelta(a)] if t=="é123456" && a=="answer")
        );
    }
    #[test]
    fn thinking_tag_splitter_handles_split_tags_and_ignores_code() {
        let mut sp = ThinkingTagSplitter::new();
        let mut all = Vec::new();
        all.extend(sp.feed("pre <thi"));
        all.extend(sp.feed("nk>deep "));
        all.extend(sp.feed("thought</thi"));
        all.extend(sp.feed(
            "nk>answer with `<think>literal</think>`\n```xml\n<think>in fence</think>\n```\ndone",
        ));
        all.extend(sp.finish());

        let mut text = String::new();
        let mut think = String::new();
        for ev in all {
            match ev {
                StreamEvent::TextDelta(s) => text.push_str(&s),
                StreamEvent::ThinkingDelta(s) => think.push_str(&s),
                _ => {}
            }
        }
        assert_eq!(think, "deep thought");
        assert_eq!(
            text,
            "pre answer with `<think>literal</think>`\n```xml\n<think>in fence</think>\n```\ndone"
        );
    }
}
