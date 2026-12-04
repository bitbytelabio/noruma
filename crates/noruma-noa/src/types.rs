//! Core domain types, configuration, constants, and pipeline contract for NOA.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use crate::error::NoaError;

/// Deserializes JSON `null` as `T::default()`.
pub(crate) fn de_null_default<'de, D, T>(d: D) -> std::result::Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

/// Deserializes an optional [`Tier`], treating `null`, `0`, and `""` as `None` (legacy Go JSON).
pub(crate) fn de_tier_opt<'de, D>(d: D) -> std::result::Result<Option<Tier>, D::Error>
where
    D: Deserializer<'de>,
{
    struct OptTierVisitor;

    impl<'de> de::Visitor<'de> for OptTierVisitor {
        type Value = Option<Tier>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("null, 0, or a tier (1, 2, or 3)")
        }

        fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D2>(self, d: D2) -> std::result::Result<Self::Value, D2::Error>
        where
            D2: Deserializer<'de>,
        {
            d.deserialize_any(self)
        }

        fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
            match v {
                0 => Ok(None),
                1 => Ok(Some(Tier::T1)),
                2 => Ok(Some(Tier::T2)),
                3 => Ok(Some(Tier::T3)),
                other => Err(E::custom(format!(
                    "invalid tier {other}: expected 1, 2, or 3"
                ))),
            }
        }

        fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
            match v {
                0 => Ok(None),
                1 => Ok(Some(Tier::T1)),
                2 => Ok(Some(Tier::T2)),
                3 => Ok(Some(Tier::T3)),
                other => Err(E::custom(format!(
                    "invalid tier {other}: expected 1, 2, or 3"
                ))),
            }
        }

        fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
            let trimmed = v.trim();
            if trimmed.is_empty() || trimmed == "0" {
                return Ok(None);
            }
            trimmed.parse::<Tier>().map(Some).map_err(E::custom)
        }
    }

    d.deserialize_option(OptTierVisitor)
}

/// Speaker role of a [`CoreMessage`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NoaRole {
    #[default]
    User,
    Assistant,
    Tool,
}

impl NoaRole {
    /// Wire string representation of this role.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

impl fmt::Display for NoaRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NoaRole {
    type Err = NoaError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool" => Ok(Self::Tool),
            other => Err(NoaError::invalid_input(format!(
                "unknown noa role {other:?}: expected \"user\", \"assistant\", or \"tool\""
            ))),
        }
    }
}

/// Content kind of a [`CoreMessage`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NoaContentType {
    #[default]
    Text,
    ToolCall,
    ToolResult,
    Reasoning,
}

impl NoaContentType {
    /// Wire string representation of this content type.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::ToolCall => "tool-call",
            Self::ToolResult => "tool-result",
            Self::Reasoning => "reasoning",
        }
    }

    /// Returns `true` for tool call and tool result messages.
    #[must_use]
    pub const fn is_tool(self) -> bool {
        matches!(self, Self::ToolCall | Self::ToolResult)
    }
}

impl fmt::Display for NoaContentType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NoaContentType {
    type Err = NoaError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "text" => Ok(Self::Text),
            "tool-call" => Ok(Self::ToolCall),
            "tool-result" => Ok(Self::ToolResult),
            "reasoning" => Ok(Self::Reasoning),
            other => Err(NoaError::invalid_input(format!(
                "unknown noa content type {other:?}: expected \"text\", \"tool-call\", \"tool-result\", or \"reasoning\""
            ))),
        }
    }
}

/// Compression tier (1 = raw summary, 2 = distillation, 3 = ultra-condensation).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Tier {
    #[default]
    T1 = 1,
    T2 = 2,
    T3 = 3,
}

impl Tier {
    /// All supported tiers in ascending order.
    pub const ALL: [Self; 3] = [Self::T1, Self::T2, Self::T3];

    /// Numeric tier value (`1`, `2`, or `3`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Numeric tier value as `i64` (`1`, `2`, or `3`).
    #[must_use]
    pub const fn as_i64(self) -> i64 {
        self as i64
    }

    /// Numeric string representation (`"1"`, `"2"`, or `"3"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::T1 => "1",
            Self::T2 => "2",
            Self::T3 => "3",
        }
    }

    /// Short label (`"T1"`, `"T2"`, or `"T3"`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::T1 => "T1",
            Self::T2 => "T2",
            Self::T3 => "T3",
        }
    }

    /// Next higher tier, saturating at [`Tier::T3`].
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::T1 => Self::T2,
            Self::T2 | Self::T3 => Self::T3,
        }
    }

    /// Zero-based array index (`0`, `1`, or `2`).
    #[must_use]
    pub(crate) const fn index(self) -> usize {
        (self as usize) - 1
    }
}

impl fmt::Display for Tier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Tier {
    type Err = NoaError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim() {
            "1" | "t1" | "T1" => Ok(Self::T1),
            "2" | "t2" | "T2" => Ok(Self::T2),
            "3" | "t3" | "T3" => Ok(Self::T3),
            other => Err(NoaError::invalid_input(format!(
                "invalid tier {other:?}: expected 1, 2, or 3"
            ))),
        }
    }
}

impl TryFrom<u8> for Tier {
    type Error = NoaError;

    fn try_from(v: u8) -> std::result::Result<Self, Self::Error> {
        match v {
            1 => Ok(Self::T1),
            2 => Ok(Self::T2),
            3 => Ok(Self::T3),
            other => Err(NoaError::invalid_input(format!(
                "invalid tier {other}: expected 1, 2, or 3"
            ))),
        }
    }
}

impl TryFrom<usize> for Tier {
    type Error = NoaError;

    fn try_from(v: usize) -> std::result::Result<Self, Self::Error> {
        match v {
            1 => Ok(Self::T1),
            2 => Ok(Self::T2),
            3 => Ok(Self::T3),
            other => Err(NoaError::invalid_input(format!(
                "invalid tier {other}: expected 1, 2, or 3"
            ))),
        }
    }
}

impl TryFrom<i64> for Tier {
    type Error = NoaError;

    fn try_from(v: i64) -> std::result::Result<Self, Self::Error> {
        match v {
            1 => Ok(Self::T1),
            2 => Ok(Self::T2),
            3 => Ok(Self::T3),
            other => Err(NoaError::invalid_input(format!(
                "invalid tier {other}: expected 1, 2, or 3"
            ))),
        }
    }
}

impl From<Tier> for u8 {
    fn from(t: Tier) -> Self {
        t.as_u8()
    }
}

impl From<Tier> for i64 {
    fn from(t: Tier) -> Self {
        t.as_i64()
    }
}

impl Serialize for Tier {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_u8(self.as_u8())
    }
}

impl<'de> Deserialize<'de> for Tier {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct TierVisitor;

        impl de::Visitor<'_> for TierVisitor {
            type Value = Tier;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a tier integer (1, 2, or 3) or string (\"1\", \"2\", or \"3\")")
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
                match v {
                    1 => Ok(Tier::T1),
                    2 => Ok(Tier::T2),
                    3 => Ok(Tier::T3),
                    other => Err(E::custom(format!(
                        "invalid tier {other}: expected 1, 2, or 3"
                    ))),
                }
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
                Tier::try_from(v).map_err(E::custom)
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                v.parse::<Tier>().map_err(E::custom)
            }
        }

        deserializer.deserialize_any(TierVisitor)
    }
}

/// Flattened message the NOA pipeline operates on.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CoreMessage {
    #[serde(alias = "ID", deserialize_with = "de_null_default")]
    pub id: String,
    #[serde(alias = "Role", deserialize_with = "de_null_default")]
    pub role: NoaRole,
    #[serde(alias = "ContentType", deserialize_with = "de_null_default")]
    pub content_type: NoaContentType,
    #[serde(alias = "Text", deserialize_with = "de_null_default")]
    pub text: String,
    #[serde(alias = "ToolName", deserialize_with = "de_null_default")]
    pub tool_name: String,
    #[serde(alias = "ToolCallID", deserialize_with = "de_null_default")]
    pub tool_call_id: String,
}

/// One compressed conversation range.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompressionBlock {
    #[serde(alias = "BlockID", deserialize_with = "de_null_default")]
    pub block_id: String,
    #[serde(alias = "Tier", deserialize_with = "de_null_default")]
    pub tier: Tier,
    #[serde(alias = "Topic", deserialize_with = "de_null_default")]
    pub topic: String,
    #[serde(alias = "Summary", deserialize_with = "de_null_default")]
    pub summary: String,
    #[serde(alias = "DirectMessageIDs", deserialize_with = "de_null_default")]
    pub direct_message_ids: Vec<String>,
    #[serde(alias = "EffectiveMessageIDs", deserialize_with = "de_null_default")]
    pub effective_message_ids: Vec<String>,
    #[serde(alias = "DirectBlockIDs", deserialize_with = "de_null_default")]
    pub direct_block_ids: Vec<String>,
    #[serde(alias = "ArchivePath", deserialize_with = "de_null_default")]
    pub archive_path: String,
    #[serde(alias = "ArchiveRel", deserialize_with = "de_null_default")]
    pub archive_rel: String,
    #[serde(alias = "CompressedTokens", deserialize_with = "de_null_default")]
    pub compressed_tokens: u64,
    #[serde(alias = "StartRef", deserialize_with = "de_null_default")]
    pub start_ref: String,
    #[serde(alias = "EndRef", deserialize_with = "de_null_default")]
    pub end_ref: String,
    #[serde(alias = "CreatedAt", deserialize_with = "de_null_default")]
    pub created_at: i64,
    #[serde(alias = "Active", deserialize_with = "de_null_default")]
    pub active: bool,
    #[serde(alias = "CompressCallID", deserialize_with = "de_null_default")]
    pub compress_call_id: String,
}

impl CompressionBlock {
    /// Effective covered message IDs as a slice.
    #[must_use]
    pub fn effective(&self) -> &[String] {
        &self.effective_message_ids
    }

    /// Directly consumed child block IDs as a slice.
    #[must_use]
    pub fn direct_blocks(&self) -> &[String] {
        &self.direct_block_ids
    }
}

/// Bidirectional host message ID ↔ `mNNNNN` ref mapping.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MessageRefMap {
    #[serde(alias = "ByRaw", deserialize_with = "de_null_default")]
    pub by_raw: BTreeMap<String, String>,
    #[serde(alias = "ByRef", deserialize_with = "de_null_default")]
    pub by_ref: BTreeMap<String, String>,
}

/// Per-session nudge cadence tracking.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NudgeState {
    #[serde(
        alias = "LastPerMessageNudgeTokens",
        deserialize_with = "de_null_default"
    )]
    pub last_per_message_nudge_tokens: u64,
    #[serde(alias = "LastNudgeShownTokens", deserialize_with = "de_null_default")]
    pub last_nudge_shown_tokens: u64,
    #[serde(alias = "LastShownByTier", deserialize_with = "de_null_default")]
    pub last_shown_by_tier: BTreeMap<Tier, u64>,
}

/// Cumulative compression statistics.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Stats {
    #[serde(alias = "TokensCompressed", deserialize_with = "de_null_default")]
    pub tokens_compressed: u64,
    #[serde(alias = "CompressionCount", deserialize_with = "de_null_default")]
    pub compression_count: u64,
}

/// Persistent per-session compression ledger.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompressionState {
    #[serde(alias = "Blocks", deserialize_with = "de_null_default")]
    pub blocks: Vec<CompressionBlock>,
    #[serde(alias = "MessageRefs", deserialize_with = "de_null_default")]
    pub message_refs: MessageRefMap,
    #[serde(alias = "TokenSnapshot", deserialize_with = "de_null_default")]
    pub token_snapshot: BTreeMap<String, u64>,
    #[serde(alias = "Nudge", deserialize_with = "de_null_default")]
    pub nudge: NudgeState,
    #[serde(alias = "Stats", deserialize_with = "de_null_default")]
    pub stats: Stats,
    #[serde(alias = "NextBlockID", deserialize_with = "de_null_default")]
    pub next_block_id: u64,
    #[serde(alias = "ArchiveRoot", deserialize_with = "de_null_default")]
    pub archive_root: String,
    #[serde(alias = "SessionID", deserialize_with = "de_null_default")]
    pub session_id: String,
}

impl CompressionState {
    /// Creates an initial empty [`CompressionState`] for `session_id` and `archive_root`.
    #[must_use]
    pub fn new(session_id: impl Into<String>, archive_root: impl Into<String>) -> Self {
        Self {
            next_block_id: 1,
            archive_root: archive_root.into(),
            session_id: session_id.into(),
            ..Self::default()
        }
    }

    /// Blocks as a slice.
    #[must_use]
    pub fn blocks(&self) -> &[CompressionBlock] {
        &self.blocks
    }
}

/// Creates an initial empty [`CompressionState`] for `session_id` and `archive_root`.
#[must_use]
pub fn create_initial_state(session_id: &str, archive_root: &str) -> CompressionState {
    CompressionState::new(session_id, archive_root)
}

/// Width of the zero-padded numeric part of `mNNNNN` refs.
pub const REF_WIDTH: usize = 5;
/// Minimum valid message ref index.
pub const MIN_REF_INDEX: usize = 1;
/// Maximum valid message ref index.
pub const MAX_REF_INDEX: usize = 99_999;
/// Sentinel ref value for hard-protected messages.
pub const BLOCKED_REF: &str = "BLOCKED";
/// Prefix line of rendered compression summary messages.
pub const SUMMARY_HEADER: &str = "[Compressed conversation section]";
/// ID prefix of rendered summary messages (`noa_summary_<block_id>`).
pub const SUMMARY_ID_PREFIX: &str = "noa_summary_";
/// Synthetic message ID used for injected nudges.
pub const NUDGE_MESSAGE_ID: &str = "noa_nudge";
/// Substring marking mechanically truncated tool results.
pub const TRUNCATION_MARKER: &str = "[truncated for context space";
/// Minimum token count for a range to be considered viable.
pub const VIABLE_RANGE_MIN_TOKENS: u64 = 200;
/// Number of most recent orphaned Compress tool calls retained in context.
pub const KEEP_LAST_ORPHANED: usize = 2;
/// Maximum character length kept when stubbing Compress call summaries.
pub const SUMMARY_STUB_CHARS: usize = 200;
/// Maximum adjacent messages scanned when widening tool-pair boundaries.
pub const TOOL_PAIR_MAX_SCAN: usize = 20;
/// Number of failed repeats before rejecting an identical dead range set.
pub const DEAD_REPEAT_REJECT: usize = 2;
/// Name of the Compress tool.
pub const COMPRESS_TOOL_NAME: &str = "Compress";
/// Tools that are always hard-protected from compression.
pub const ALWAYS_PROTECTED_TOOLS: &[&str] = &[COMPRESS_TOOL_NAME];
/// Tools excluded from the recent-message preservation zone.
pub const NEVER_PRESERVE_RECENT_TOOLS: &[&str] = &[
    "Read", "Grep", "Glob", "Bash", "LS", "AstGrep", "Find", "Eval",
];

/// Token counting callback.
pub type TokenCountFn = Arc<dyn Fn(&str) -> u64 + Send + Sync>;
/// Tool protection predicate callback.
pub type ToolPredicate = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// Multi-tier compression settings.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TierConfig {
    #[serde(alias = "Enabled", deserialize_with = "de_null_default")]
    pub enabled: bool,
    #[serde(alias = "MaxTier", deserialize_with = "de_null_default")]
    pub max_tier: Tier,
    #[serde(alias = "Tier2Trigger", deserialize_with = "de_null_default")]
    pub tier2_trigger: usize,
    #[serde(alias = "Tier3Trigger", deserialize_with = "de_null_default")]
    pub tier3_trigger: usize,
}

/// Nudge threshold and cadence settings.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NudgeConfig {
    #[serde(alias = "MaxContextLimitPct", deserialize_with = "de_null_default")]
    pub max_context_limit_pct: f64,
    #[serde(alias = "MinContextLimitPct", deserialize_with = "de_null_default")]
    pub min_context_limit_pct: f64,
    #[serde(alias = "EmergencyThresholdPct", deserialize_with = "de_null_default")]
    pub emergency_threshold_pct: f64,
    #[serde(alias = "GrowthRatio", deserialize_with = "de_null_default")]
    pub growth_ratio: f64,
    #[serde(alias = "GrowthFloor", deserialize_with = "de_null_default")]
    pub growth_floor: u64,
    #[serde(alias = "GrowthCap", deserialize_with = "de_null_default")]
    pub growth_cap: u64,
    #[serde(alias = "MinGrowthFloor", deserialize_with = "de_null_default")]
    pub min_growth_floor: u64,
    #[serde(alias = "MinGrowthRatio", deserialize_with = "de_null_default")]
    pub min_growth_ratio: f64,
    #[serde(alias = "Tier2GrowthMultiplier", deserialize_with = "de_null_default")]
    pub tier2_growth_multiplier: f64,
    #[serde(alias = "MinPressureBenefitTokens")]
    pub min_pressure_benefit_tokens: Option<u64>,
}

/// Emergency mechanical truncation settings.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TruncateConfig {
    #[serde(alias = "Threshold", deserialize_with = "de_null_default")]
    pub threshold: f64,
}

/// Compression range and summary size limits.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompressConfig {
    #[serde(alias = "MinCompressRange", deserialize_with = "de_null_default")]
    pub min_compress_range: usize,
    #[serde(alias = "MinSummaryLength", deserialize_with = "de_null_default")]
    pub min_summary_length: usize,
    #[serde(alias = "MaxSummaryLength", deserialize_with = "de_null_default")]
    pub max_summary_length: usize,
}

/// Top-level NOA configuration. `is_tool_protected` is a host predicate callback.
#[derive(Clone, Default)]
pub struct Config {
    pub model_context_limit: u64,
    pub tiers: TierConfig,
    pub nudge: NudgeConfig,
    pub truncate: TruncateConfig,
    pub compress: CompressConfig,
    pub protected_tools: Vec<String>,
    pub is_tool_protected: Option<ToolPredicate>,
    pub preserve_recent_messages: usize,
    pub preserve_recent_tokens: u64,
    pub max_compress_attempts: usize,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("model_context_limit", &self.model_context_limit)
            .field("tiers", &self.tiers)
            .field("nudge", &self.nudge)
            .field("truncate", &self.truncate)
            .field("compress", &self.compress)
            .field("protected_tools", &self.protected_tools)
            .field("is_tool_protected", &self.is_tool_protected.is_some())
            .field("preserve_recent_messages", &self.preserve_recent_messages)
            .field("preserve_recent_tokens", &self.preserve_recent_tokens)
            .field("max_compress_attempts", &self.max_compress_attempts)
            .finish()
    }
}

impl Config {
    /// Builds a [`Config`] with recommended defaults for `model_context_limit`.
    #[must_use]
    pub fn new(model_context_limit: u64) -> Self {
        Self {
            model_context_limit,
            tiers: TierConfig {
                enabled: true,
                max_tier: Tier::T3,
                tier2_trigger: 5,
                tier3_trigger: 10,
            },
            nudge: NudgeConfig {
                max_context_limit_pct: 0.75,
                min_context_limit_pct: 0.45,
                emergency_threshold_pct: 0.95,
                growth_ratio: 0.05,
                growth_floor: 50_000,
                growth_cap: 50_000,
                min_growth_floor: 20_000,
                min_growth_ratio: 0.45,
                tier2_growth_multiplier: 1.5,
                min_pressure_benefit_tokens: None,
            },
            truncate: TruncateConfig { threshold: 0.95 },
            compress: CompressConfig {
                min_compress_range: 5_000,
                min_summary_length: 50,
                max_summary_length: 20_000,
            },
            protected_tools: Vec::new(),
            is_tool_protected: None,
            preserve_recent_messages: 5,
            preserve_recent_tokens: 5_000,
            max_compress_attempts: 3,
        }
    }

    /// Validates configuration invariants and returns any diagnostic warnings.
    #[must_use]
    pub fn validate(&self) -> Vec<String> {
        let mut w = Vec::new();
        if self.model_context_limit == 0 {
            w.push(format!(
                "ModelContextLimit must be positive, got {}",
                self.model_context_limit
            ));
        }
        if self.nudge.min_context_limit_pct > self.nudge.max_context_limit_pct {
            w.push(format!(
                "Nudge.MinContextLimitPct ({}) must not exceed MaxContextLimitPct ({})",
                self.nudge.min_context_limit_pct, self.nudge.max_context_limit_pct
            ));
        }
        if self.nudge.max_context_limit_pct > self.nudge.emergency_threshold_pct {
            w.push(format!(
                "Nudge.MaxContextLimitPct ({}) must not exceed EmergencyThresholdPct ({})",
                self.nudge.max_context_limit_pct, self.nudge.emergency_threshold_pct
            ));
        }
        if self.truncate.threshold <= 0.0 || self.truncate.threshold > 1.0 {
            w.push(format!(
                "Truncate.Threshold must be in (0, 1], got {}",
                self.truncate.threshold
            ));
        }
        if self.tiers.tier2_trigger < 1 {
            w.push(format!(
                "Tiers.Tier2Trigger must be >= 1, got {}",
                self.tiers.tier2_trigger
            ));
        }
        if self.tiers.tier3_trigger <= self.tiers.tier2_trigger {
            w.push(format!(
                "Tiers.Tier3Trigger ({}) must exceed Tier2Trigger ({})",
                self.tiers.tier3_trigger, self.tiers.tier2_trigger
            ));
        }
        if self.tiers.max_tier != Tier::T2 && self.tiers.max_tier != Tier::T3 {
            w.push(format!(
                "Tiers.MaxTier must be 2 or 3, got {} — the tier rule prompts only cover up to 3",
                self.tiers.max_tier
            ));
        }
        if self.compress.min_summary_length >= self.compress.max_summary_length {
            w.push(format!(
                "Compress.MinSummaryLength ({}) must be below MaxSummaryLength ({})",
                self.compress.min_summary_length, self.compress.max_summary_length
            ));
        }
        if self.max_compress_attempts < 1 {
            w.push(format!(
                "MaxCompressAttempts must be >= 1, got {}",
                self.max_compress_attempts
            ));
        }
        w
    }

    /// Minimum token savings required before firing a pressure nudge.
    pub(crate) fn min_pressure_benefit(&self) -> u64 {
        self.nudge
            .min_pressure_benefit_tokens
            .unwrap_or_else(|| 5000.max(round_half_up_u64(self.model_context_limit as f64 * 0.01)))
    }
}

/// Builds a [`Config`] with recommended defaults for `model_context_limit`.
#[must_use]
pub fn default_config(model_context_limit: u64) -> Config {
    Config::new(model_context_limit)
}

/// Validates configuration invariants and returns any diagnostic warnings (empty when clean).
#[must_use]
pub fn validate_config(c: &Config) -> Vec<String> {
    c.validate()
}

/// Summary metrics for one contiguous compressible message range.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RangeInfo {
    #[serde(alias = "StartRef", deserialize_with = "de_null_default")]
    pub start_ref: String,
    #[serde(alias = "EndRef", deserialize_with = "de_null_default")]
    pub end_ref: String,
    #[serde(alias = "Count", deserialize_with = "de_null_default")]
    pub count: usize,
    #[serde(alias = "Tokens", deserialize_with = "de_null_default")]
    pub tokens: u64,
    #[serde(alias = "Chars", deserialize_with = "de_null_default")]
    pub chars: usize,
    #[serde(alias = "ToolPct", deserialize_with = "de_null_default")]
    pub tool_pct: u8,
    #[serde(alias = "TextPct", deserialize_with = "de_null_default")]
    pub text_pct: u8,
    #[serde(alias = "UserMsgs", deserialize_with = "de_null_default")]
    pub user_msgs: usize,
    #[serde(alias = "Dangerous", deserialize_with = "de_null_default")]
    pub dangerous: bool,
}

/// Summary metrics for one contiguous hard-protected message range.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProtectedRange {
    #[serde(alias = "StartRef", deserialize_with = "de_null_default")]
    pub start_ref: String,
    #[serde(alias = "EndRef", deserialize_with = "de_null_default")]
    pub end_ref: String,
    #[serde(alias = "Count", deserialize_with = "de_null_default")]
    pub count: usize,
    #[serde(alias = "Tokens", deserialize_with = "de_null_default")]
    pub tokens: u64,
    #[serde(alias = "Tools", deserialize_with = "de_null_default")]
    pub tools: Vec<String>,
}

/// Compact description of an active compression block's ref span.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BlockSpan {
    #[serde(alias = "BlockID", deserialize_with = "de_null_default")]
    pub block_id: String,
    #[serde(alias = "Tier", deserialize_with = "de_null_default")]
    pub tier: Tier,
    #[serde(alias = "StartRef", deserialize_with = "de_null_default")]
    pub start_ref: String,
    #[serde(alias = "EndRef", deserialize_with = "de_null_default")]
    pub end_ref: String,
}

/// Quantitative metrics behind a [`NudgeDecision`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NudgeBreakdown {
    #[serde(alias = "Usage", deserialize_with = "de_null_default")]
    pub usage: f64,
    #[serde(alias = "Growth", deserialize_with = "de_null_default")]
    pub growth: i64,
    #[serde(alias = "GrowthReference", deserialize_with = "de_null_default")]
    pub growth_reference: u64,
    #[serde(alias = "GrowthFloor", deserialize_with = "de_null_default")]
    pub growth_floor: u64,
    #[serde(alias = "AdaptiveGrowth", deserialize_with = "de_null_default")]
    pub adaptive_growth: u64,
    #[serde(alias = "OverLimit", deserialize_with = "de_null_default")]
    pub over_limit: bool,
    #[serde(alias = "Emergency", deserialize_with = "de_null_default")]
    pub emergency: bool,
    #[serde(alias = "MinPressureBenefit", deserialize_with = "de_null_default")]
    pub min_pressure_benefit: u64,
    #[serde(alias = "PendingT1", deserialize_with = "de_null_default")]
    pub pending_t1: u64,
    #[serde(alias = "PendingT2", deserialize_with = "de_null_default")]
    pub pending_t2: u64,
    #[serde(alias = "PendingT3", deserialize_with = "de_null_default")]
    pub pending_t3: u64,
    #[serde(alias = "CountT1", deserialize_with = "de_null_default")]
    pub count_t1: usize,
    #[serde(alias = "CountT2", deserialize_with = "de_null_default")]
    pub count_t2: usize,
}

/// Outcome of the nudge gate for a single turn.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NudgeDecision {
    #[serde(alias = "ShouldInject", deserialize_with = "de_null_default")]
    pub should_inject: bool,
    #[serde(alias = "Reason", deserialize_with = "de_null_default")]
    pub reason: String,
    #[serde(alias = "Tier", deserialize_with = "de_tier_opt")]
    pub tier: Option<Tier>,
    #[serde(alias = "ContextUsage", deserialize_with = "de_null_default")]
    pub context_usage: f64,
    #[serde(alias = "CompressibleRanges", deserialize_with = "de_null_default")]
    pub compressible_ranges: Vec<RangeInfo>,
    #[serde(alias = "ProtectedRanges", deserialize_with = "de_null_default")]
    pub protected_ranges: Vec<ProtectedRange>,
    #[serde(alias = "ActiveBlockSpans", deserialize_with = "de_null_default")]
    pub active_block_spans: Vec<BlockSpan>,
    #[serde(alias = "TierTargetBlocks", deserialize_with = "de_null_default")]
    pub tier_target_blocks: Vec<CompressionBlock>,
    #[serde(alias = "Breakdown", deserialize_with = "de_null_default")]
    pub breakdown: NudgeBreakdown,
    #[serde(alias = "ContextBreakdown", deserialize_with = "de_null_default")]
    pub context_breakdown: BTreeMap<String, u64>,
    #[serde(alias = "TruncatedCount", deserialize_with = "de_null_default")]
    pub truncated_count: usize,
}

/// Mutable state threaded through each stage of [`run_pipeline`].
#[derive(Clone, Debug, Default)]
pub struct NodeIO {
    pub messages: Vec<CoreMessage>,
    pub state: CompressionState,
    pub nudge: Option<NudgeDecision>,
    pub truncated_count: usize,
}

/// Read-only turn context passed to every [`PipelineNode`].
#[derive(Clone, Default)]
pub struct PipelineContext {
    pub config: Config,
    pub token_count: u64,
    pub count_tokens: Option<TokenCountFn>,
}

/// One stage in the per-turn projection pipeline.
pub trait PipelineNode {
    fn name(&self) -> &str;
    fn enabled(&self, io: &NodeIO, ctx: &PipelineContext) -> bool;
    fn run(&self, io: NodeIO, ctx: &PipelineContext) -> NodeIO;
}

type EnabledFn = fn(&NodeIO, &PipelineContext) -> bool;
type RunFn = fn(NodeIO, &PipelineContext) -> NodeIO;

pub(crate) struct NodeFunc {
    pub name: &'static str,
    pub enabled: Option<EnabledFn>,
    pub run: RunFn,
}

impl PipelineNode for NodeFunc {
    fn name(&self) -> &str {
        self.name
    }

    fn enabled(&self, io: &NodeIO, ctx: &PipelineContext) -> bool {
        self.enabled.is_none_or(|f| f(io, ctx))
    }

    fn run(&self, io: NodeIO, ctx: &PipelineContext) -> NodeIO {
        (self.run)(io, ctx)
    }
}

/// Executes each enabled node in order, threading `io` through the chain.
pub fn run_pipeline(
    nodes: &[Box<dyn PipelineNode>],
    mut io: NodeIO,
    ctx: &PipelineContext,
) -> NodeIO {
    for n in nodes {
        if !n.enabled(&io, ctx) {
            continue;
        }
        io = n.run(io, ctx);
    }
    io
}

/// Non-negative half-away-from-zero rounding to `u64`.
pub(crate) fn round_half_up_u64(f: f64) -> u64 {
    f.max(0.0).round() as u64
}

/// Percentage half-away-from-zero rounding clamped to `0..=100`.
pub(crate) fn round_pct_u8(f: f64) -> u8 {
    f.clamp(0.0, 100.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_default_is_clean() {
        assert!(validate_config(&default_config(200_000)).is_empty());
    }

    #[test]
    fn validate_zero_config_lists_each_rule() {
        let w = validate_config(&Config::default());
        assert_eq!(w.len(), 7, "{w:?}");
        assert_eq!(w[0], "ModelContextLimit must be positive, got 0");
        for want in [
            "Truncate.Threshold must be in (0, 1], got 0",
            "Tiers.Tier2Trigger must be >= 1, got 0",
            "Tiers.Tier3Trigger (0) must exceed Tier2Trigger (0)",
            "Tiers.MaxTier must be 2 or 3, got 1 — the tier rule prompts only cover up to 3",
            "Compress.MinSummaryLength (0) must be below MaxSummaryLength (0)",
            "MaxCompressAttempts must be >= 1, got 0",
        ] {
            assert!(w.iter().any(|s| s == want), "missing {want:?} in {w:?}");
        }
    }

    #[test]
    fn validate_ordering_rules() {
        let mut c = default_config(200_000);
        c.nudge.min_context_limit_pct = 0.8;
        assert_eq!(
            validate_config(&c),
            vec!["Nudge.MinContextLimitPct (0.8) must not exceed MaxContextLimitPct (0.75)"]
        );

        let mut c = default_config(200_000);
        c.tiers.max_tier = Tier::T1;
        let w = validate_config(&c);
        assert_eq!(w.len(), 1);
        assert!(w[0].starts_with("Tiers.MaxTier must be 2 or 3, got 1 — "));

        let mut c = default_config(200_000);
        c.compress.min_summary_length = 100;
        c.compress.max_summary_length = 100;
        assert_eq!(
            validate_config(&c),
            vec!["Compress.MinSummaryLength (100) must be below MaxSummaryLength (100)"]
        );

        let mut c = default_config(200_000);
        c.nudge.max_context_limit_pct = 0.96;
        assert_eq!(
            validate_config(&c),
            vec!["Nudge.MaxContextLimitPct (0.96) must not exceed EmergencyThresholdPct (0.95)"]
        );
    }

    #[test]
    fn min_pressure_benefit_floor() {
        assert_eq!(default_config(200_000).min_pressure_benefit(), 5000);
        assert_eq!(default_config(1_000_000).min_pressure_benefit(), 10_000);
        let mut c = default_config(1_000_000);
        c.nudge.min_pressure_benefit_tokens = Some(0);
        assert_eq!(c.min_pressure_benefit(), 0);
    }

    #[test]
    fn role_content_type_and_tier_round_trips() {
        for (r, s) in [
            (NoaRole::User, "user"),
            (NoaRole::Assistant, "assistant"),
            (NoaRole::Tool, "tool"),
        ] {
            assert_eq!(r.as_str(), s);
            assert_eq!(r.to_string(), s);
            assert_eq!(s.parse::<NoaRole>().unwrap(), r);
            assert_eq!(serde_json::to_string(&r).unwrap(), format!("{s:?}"));
            assert_eq!(
                serde_json::from_str::<NoaRole>(&format!("{s:?}")).unwrap(),
                r
            );
        }
        assert!("bogus".parse::<NoaRole>().is_err());

        for (ct, s) in [
            (NoaContentType::Text, "text"),
            (NoaContentType::ToolCall, "tool-call"),
            (NoaContentType::ToolResult, "tool-result"),
            (NoaContentType::Reasoning, "reasoning"),
        ] {
            assert_eq!(ct.as_str(), s);
            assert_eq!(ct.to_string(), s);
            assert_eq!(s.parse::<NoaContentType>().unwrap(), ct);
            assert_eq!(serde_json::to_string(&ct).unwrap(), format!("{s:?}"));
            assert_eq!(
                serde_json::from_str::<NoaContentType>(&format!("{s:?}")).unwrap(),
                ct
            );
        }
        assert!("bogus".parse::<NoaContentType>().is_err());

        for (t, n, label) in [
            (Tier::T1, 1u8, "T1"),
            (Tier::T2, 2, "T2"),
            (Tier::T3, 3, "T3"),
        ] {
            assert_eq!(t.as_u8(), n);
            assert_eq!(t.as_i64(), i64::from(n));
            assert_eq!(t.label(), label);
            assert_eq!(t.to_string(), n.to_string());
            assert_eq!(Tier::try_from(n).unwrap(), t);
            assert_eq!(Tier::try_from(usize::from(n)).unwrap(), t);
            assert_eq!(Tier::try_from(i64::from(n)).unwrap(), t);
            assert_eq!(n.to_string().parse::<Tier>().unwrap(), t);
            assert_eq!(label.parse::<Tier>().unwrap(), t);
            assert_eq!(serde_json::to_string(&t).unwrap(), n.to_string());
            assert_eq!(serde_json::from_str::<Tier>(&n.to_string()).unwrap(), t);
        }
        assert_eq!(Tier::T1.next(), Tier::T2);
        assert_eq!(Tier::T2.next(), Tier::T3);
        assert_eq!(Tier::T3.next(), Tier::T3);
        assert!(Tier::try_from(0u8).is_err());
        assert!(Tier::try_from(4u8).is_err());
        assert!(serde_json::from_str::<Tier>("0").is_err());
        assert!(serde_json::from_str::<Tier>("4").is_err());
    }

    #[test]
    fn state_serde_snake_case_round_trip() {
        let mut st = CompressionState::new("sess-1", "/archive");
        st.nudge.last_shown_by_tier.insert(Tier::T2, 100);
        st.blocks.push(CompressionBlock {
            block_id: "b1".into(),
            tier: Tier::T2,
            direct_message_ids: vec!["m1".into()],
            effective_message_ids: vec!["m1".into()],
            compressed_tokens: 420,
            active: true,
            ..CompressionBlock::default()
        });
        let json = serde_json::to_string(&st).unwrap();
        assert!(json.contains("\"blocks\":["), "{json}");
        assert!(
            json.contains("\"last_shown_by_tier\":{\"2\":100}"),
            "{json}"
        );
        assert!(json.contains("\"block_id\":\"b1\""), "{json}");
        assert!(json.contains("\"tier\":2"), "{json}");
        assert!(json.contains("\"next_block_id\":1"), "{json}");
        let back: CompressionState = serde_json::from_str(&json).unwrap();
        assert_eq!(back, st);

        let empty: CompressionState = serde_json::from_str("{}").unwrap();
        assert_eq!(empty, CompressionState::default());
    }

    #[test]
    fn state_serde_legacy_pascal_case_and_null_slices() {
        let legacy = r#"{
            "Blocks": [
                {
                    "BlockID": "b1",
                    "Tier": 2,
                    "Topic": "auth",
                    "Summary": "summary text",
                    "DirectMessageIDs": null,
                    "EffectiveMessageIDs": ["a1", "a2"],
                    "DirectBlockIDs": null,
                    "ArchivePath": "/a/b1.md",
                    "ArchiveRel": "tier2/b1.md",
                    "CompressedTokens": 500,
                    "StartRef": "m00001",
                    "EndRef": "m00002",
                    "CreatedAt": 1700000000,
                    "Active": true,
                    "CompressCallID": "c1"
                }
            ],
            "MessageRefs": {
                "ByRaw": {"a1": "m00001"},
                "ByRef": {"m00001": "a1"}
            },
            "TokenSnapshot": null,
            "Nudge": {
                "LastPerMessageNudgeTokens": 1000,
                "LastNudgeShownTokens": 2000,
                "LastShownByTier": {"2": 2000}
            },
            "Stats": {
                "TokensCompressed": 500,
                "CompressionCount": 1
            },
            "NextBlockID": 2,
            "ArchiveRoot": "/a",
            "SessionID": "s1"
        }"#;
        let st: CompressionState = serde_json::from_str(legacy).unwrap();
        assert_eq!(st.session_id, "s1");
        assert_eq!(st.archive_root, "/a");
        assert_eq!(st.next_block_id, 2);
        assert_eq!(st.blocks.len(), 1);
        assert_eq!(st.blocks[0].block_id, "b1");
        assert_eq!(st.blocks[0].tier, Tier::T2);
        assert!(st.blocks[0].direct_message_ids.is_empty());
        assert_eq!(st.blocks[0].effective_message_ids, ["a1", "a2"]);
        assert_eq!(st.blocks[0].compressed_tokens, 500);
        assert_eq!(st.nudge.last_shown_by_tier.get(&Tier::T2), Some(&2000));
        assert!(st.token_snapshot.is_empty());

        let null_blocks: CompressionState = serde_json::from_str(r#"{"Blocks": null}"#).unwrap();
        assert!(null_blocks.blocks.is_empty());
    }

    #[test]
    fn nudge_decision_and_core_message_legacy_pascal_case() {
        let legacy_msg = r#"{
            "ID": "u1",
            "Role": "assistant",
            "ContentType": "tool-call",
            "Text": "{}",
            "ToolName": "Bash",
            "ToolCallID": "tc1"
        }"#;
        let msg: CoreMessage = serde_json::from_str(legacy_msg).unwrap();
        assert_eq!(msg.id, "u1");
        assert_eq!(msg.role, NoaRole::Assistant);
        assert_eq!(msg.content_type, NoaContentType::ToolCall);
        assert_eq!(msg.tool_name, "Bash");
        let snake = serde_json::to_string(&msg).unwrap();
        assert!(snake.contains("\"content_type\":\"tool-call\""), "{snake}");
        assert_eq!(serde_json::from_str::<CoreMessage>(&snake).unwrap(), msg);

        let legacy_nudge = r#"{
            "ShouldInject": false,
            "Reason": "below cadence",
            "Tier": 0,
            "ContextUsage": 0.5,
            "CompressibleRanges": null,
            "ProtectedRanges": [{"StartRef": "m00001", "EndRef": "m00002", "Count": 2, "Tokens": 100, "Tools": null}],
            "ActiveBlockSpans": null,
            "TierTargetBlocks": null,
            "Breakdown": {"Growth": -50, "PendingT1": 100, "CountT1": 2},
            "ContextBreakdown": null,
            "TruncatedCount": 1
        }"#;
        let dec: NudgeDecision = serde_json::from_str(legacy_nudge).unwrap();
        assert_eq!(dec.tier, None);
        assert_eq!(dec.breakdown.growth, -50);
        assert_eq!(dec.protected_ranges.len(), 1);
        assert!(dec.protected_ranges[0].tools.is_empty());
        assert_eq!(dec.truncated_count, 1);

        let with_tier: NudgeDecision = serde_json::from_str(r#"{"Tier": 2}"#).unwrap();
        assert_eq!(with_tier.tier, Some(Tier::T2));
        let round = serde_json::to_string(&with_tier).unwrap();
        assert!(round.contains("\"tier\":2"), "{round}");
        assert_eq!(
            serde_json::from_str::<NudgeDecision>(&round).unwrap(),
            with_tier
        );
    }

    #[test]
    fn initial_state() {
        let st = create_initial_state("s", "/a");
        assert_eq!(st.next_block_id, 1);
        assert!(st.blocks.is_empty());
        assert_eq!(st.session_id, "s");
        assert_eq!(st.archive_root, "/a");
    }

    #[test]
    fn numeric_helpers() {
        assert_eq!(round_half_up_u64(2.5), 3);
        assert_eq!(round_half_up_u64(2.49), 2);
        assert_eq!(round_half_up_u64(-2.5), 0);
        assert_eq!(round_pct_u8(33.33), 33);
        assert_eq!(round_pct_u8(12.5), 13);
    }
}
