//! Ports `types.go`, `const.go`, `config.go`, `nudge_types.go` and `pipeline.go`: the data
//! noa works on, its constants and knobs, and the pipeline contract.
//!
//! Go slices that may be nil are `Option<Vec<_>>` (nil encodes as JSON `null`, empty as `[]`);
//! Go `int` is `i64` with Go's wrap-around where inputs can overflow it.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Mirrors `Role`: the speaker of a [`CoreMessage`] (any string; the constants are noa's).
pub type Role = String;
/// Mirrors `RoleUser`.
pub const ROLE_USER: &str = "user";
/// Mirrors `RoleAssistant`.
pub const ROLE_ASSISTANT: &str = "assistant";
/// Mirrors `RoleTool`.
pub const ROLE_TOOL: &str = "tool";

/// Mirrors `ContentType`.
pub type ContentType = String;
/// Mirrors `CTText`.
pub const CT_TEXT: &str = "text";
/// Mirrors `CTToolCall`.
pub const CT_TOOL_CALL: &str = "tool-call";
/// Mirrors `CTToolResult`.
pub const CT_TOOL_RESULT: &str = "tool-result";
/// Mirrors `CTReasoning`.
pub const CT_REASONING: &str = "reasoning";

/// Mirrors `Tier` (a Go `int`).
pub type Tier = i64;

/// Mirrors `CoreMessage`: the flattened message the pipeline works on.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CoreMessage {
    #[serde(rename = "ID")]
    pub id: String,
    #[serde(rename = "Role")]
    pub role: Role,
    #[serde(rename = "ContentType")]
    pub content_type: ContentType,
    #[serde(rename = "Text")]
    pub text: String,
    #[serde(rename = "ToolName")]
    pub tool_name: String,
    #[serde(rename = "ToolCallID")]
    pub tool_call_id: String,
}

/// Mirrors `CompressionBlock`: one compressed range.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompressionBlock {
    #[serde(rename = "BlockID")]
    pub block_id: String,
    #[serde(rename = "Tier")]
    pub tier: Tier,
    #[serde(rename = "Topic")]
    pub topic: String,
    #[serde(rename = "Summary")]
    pub summary: String,
    #[serde(rename = "DirectMessageIDs")]
    pub direct_message_ids: Option<Vec<String>>,
    #[serde(rename = "EffectiveMessageIDs")]
    pub effective_message_ids: Option<Vec<String>>,
    #[serde(rename = "DirectBlockIDs")]
    pub direct_block_ids: Option<Vec<String>>,
    #[serde(rename = "ArchivePath")]
    pub archive_path: String,
    #[serde(rename = "ArchiveRel")]
    pub archive_rel: String,
    #[serde(rename = "CompressedTokens")]
    pub compressed_tokens: i64,
    #[serde(rename = "StartRef")]
    pub start_ref: String,
    #[serde(rename = "EndRef")]
    pub end_ref: String,
    #[serde(rename = "CreatedAt")]
    pub created_at: i64,
    #[serde(rename = "Active")]
    pub active: bool,
    #[serde(rename = "CompressCallID")]
    pub compress_call_id: String,
}

impl CompressionBlock {
    /// `EffectiveMessageIDs` as a slice (nil reads as empty).
    pub fn effective(&self) -> &[String] {
        sl(&self.effective_message_ids)
    }
    /// `DirectBlockIDs` as a slice.
    pub fn direct_blocks(&self) -> &[String] {
        sl(&self.direct_block_ids)
    }
}

/// Mirrors `MessageRefMap`: host id ↔ `mNNNNN` ref.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MessageRefMap {
    #[serde(rename = "ByRaw")]
    pub by_raw: BTreeMap<String, String>,
    #[serde(rename = "ByRef")]
    pub by_ref: BTreeMap<String, String>,
}

/// Mirrors `NudgeState`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NudgeState {
    #[serde(rename = "LastPerMessageNudgeTokens")]
    pub last_per_message_nudge_tokens: i64,
    #[serde(rename = "LastNudgeShownTokens")]
    pub last_nudge_shown_tokens: i64,
    #[serde(rename = "LastShownByTier")]
    pub last_shown_by_tier: BTreeMap<Tier, i64>,
}

/// Mirrors `Stats`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Stats {
    #[serde(rename = "TokensCompressed")]
    pub tokens_compressed: i64,
    #[serde(rename = "CompressionCount")]
    pub compression_count: i64,
}

/// Mirrors `CompressionState`: everything noa remembers about a session.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompressionState {
    #[serde(rename = "Blocks")]
    pub blocks: Option<Vec<CompressionBlock>>,
    #[serde(rename = "MessageRefs")]
    pub message_refs: MessageRefMap,
    #[serde(rename = "TokenSnapshot")]
    pub token_snapshot: BTreeMap<String, i64>,
    #[serde(rename = "Nudge")]
    pub nudge: NudgeState,
    #[serde(rename = "Stats")]
    pub stats: Stats,
    #[serde(rename = "NextBlockID")]
    pub next_block_id: i64,
    #[serde(rename = "ArchiveRoot")]
    pub archive_root: String,
    #[serde(rename = "SessionID")]
    pub session_id: String,
}

impl CompressionState {
    /// `Blocks` as a slice.
    pub fn blocks(&self) -> &[CompressionBlock] {
        sl(&self.blocks)
    }
}

/// Mirrors `CreateInitialState`.
pub fn create_initial_state(session_id: &str, archive_root: &str) -> CompressionState {
    CompressionState {
        blocks: None,
        next_block_id: 1,
        archive_root: archive_root.to_owned(),
        session_id: session_id.to_owned(),
        ..CompressionState::default()
    }
}

/// Mirrors `RefWidth`.
pub const REF_WIDTH: usize = 5;
/// Mirrors `MinRefIndex`.
pub const MIN_REF_INDEX: i64 = 1;
/// Mirrors `MaxRefIndex`.
pub const MAX_REF_INDEX: i64 = 99999;
/// Mirrors `BlockedRef`.
pub const BLOCKED_REF: &str = "BLOCKED";
/// Mirrors `SummaryHeader`.
pub const SUMMARY_HEADER: &str = "[Compressed conversation section]";
/// Mirrors `SummaryIDPrefix`.
pub const SUMMARY_ID_PREFIX: &str = "noa_summary_";
/// Mirrors `NudgeMessageID`.
pub const NUDGE_MESSAGE_ID: &str = "noa_nudge";
/// Mirrors `TruncationMarker`.
pub const TRUNCATION_MARKER: &str = "[truncated for context space";
/// Mirrors `ViableRangeMinTokens`.
pub const VIABLE_RANGE_MIN_TOKENS: i64 = 200;
/// Mirrors `KeepLastOrphaned`.
pub const KEEP_LAST_ORPHANED: usize = 2;
/// Mirrors `SummaryStubChars`.
pub const SUMMARY_STUB_CHARS: usize = 200;
/// Mirrors `ToolPairMaxScan`.
pub const TOOL_PAIR_MAX_SCAN: i64 = 20;
/// Mirrors `DeadRepeatReject`.
pub const DEAD_REPEAT_REJECT: i64 = 2;
/// Mirrors `CompressToolName`.
pub const COMPRESS_TOOL_NAME: &str = "Compress";
/// Mirrors `AlwaysProtectedTools`.
pub const ALWAYS_PROTECTED_TOOLS: &[&str] = &[COMPRESS_TOOL_NAME];
/// Mirrors `NeverPreserveRecentTools`.
pub const NEVER_PRESERVE_RECENT_TOOLS: &[&str] = &[
    "Read", "Grep", "Glob", "Bash", "LS", "AstGrep", "Find", "Eval",
];

/// Token counting callback.
pub type TokenCountFn = Arc<dyn Fn(&str) -> i64 + Send + Sync>;
/// Mirrors `Config.IsToolProtected`'s type.
pub type ToolPredicate = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// Mirrors `TierConfig`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TierConfig {
    #[serde(rename = "Enabled")]
    pub enabled: bool,
    #[serde(rename = "MaxTier")]
    pub max_tier: Tier,
    #[serde(rename = "Tier2Trigger")]
    pub tier2_trigger: i64,
    #[serde(rename = "Tier3Trigger")]
    pub tier3_trigger: i64,
}

/// Mirrors `NudgeConfig`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NudgeConfig {
    #[serde(rename = "MaxContextLimitPct")]
    pub max_context_limit_pct: f64,
    #[serde(rename = "MinContextLimitPct")]
    pub min_context_limit_pct: f64,
    #[serde(rename = "EmergencyThresholdPct")]
    pub emergency_threshold_pct: f64,
    #[serde(rename = "GrowthRatio")]
    pub growth_ratio: f64,
    #[serde(rename = "GrowthFloor")]
    pub growth_floor: i64,
    #[serde(rename = "GrowthCap")]
    pub growth_cap: i64,
    #[serde(rename = "MinGrowthFloor")]
    pub min_growth_floor: i64,
    #[serde(rename = "MinGrowthRatio")]
    pub min_growth_ratio: f64,
    #[serde(rename = "Tier2GrowthMultiplier")]
    pub tier2_growth_multiplier: f64,
    #[serde(rename = "MinPressureBenefitTokens")]
    pub min_pressure_benefit_tokens: Option<i64>,
}

/// Mirrors `TruncateConfig`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TruncateConfig {
    #[serde(rename = "Threshold")]
    pub threshold: f64,
}

/// Mirrors `CompressConfig`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompressConfig {
    #[serde(rename = "MinCompressRange")]
    pub min_compress_range: i64,
    #[serde(rename = "MinSummaryLength")]
    pub min_summary_length: i64,
    #[serde(rename = "MaxSummaryLength")]
    pub max_summary_length: i64,
}

/// Mirrors `Config`. `is_tool_protected` is Go's func field (never encoded).
#[derive(Clone, Default)]
pub struct Config {
    pub model_context_limit: i64,
    pub tiers: TierConfig,
    pub nudge: NudgeConfig,
    pub truncate: TruncateConfig,
    pub compress: CompressConfig,
    pub protected_tools: Option<Vec<String>>,
    pub is_tool_protected: Option<ToolPredicate>,
    pub preserve_recent_messages: i64,
    pub preserve_recent_tokens: i64,
    pub max_compress_attempts: i64,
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

/// Mirrors `DefaultConfig`.
pub fn default_config(model_context_limit: i64) -> Config {
    Config {
        model_context_limit,
        tiers: TierConfig {
            enabled: true,
            max_tier: 3,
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
        protected_tools: None,
        is_tool_protected: None,
        preserve_recent_messages: 5,
        preserve_recent_tokens: 5_000,
        max_compress_attempts: 3,
    }
}

/// Mirrors `ValidateConfig`: warnings, never errors (nil when there are none).
pub fn validate_config(c: &Config) -> Option<Vec<String>> {
    let mut w = Vec::new();
    if c.model_context_limit <= 0 {
        w.push(format!(
            "ModelContextLimit must be positive, got {}",
            c.model_context_limit
        ));
    }
    if c.nudge.min_context_limit_pct > c.nudge.max_context_limit_pct {
        w.push(format!(
            "Nudge.MinContextLimitPct ({}) must not exceed MaxContextLimitPct ({})",
            c.nudge.min_context_limit_pct, c.nudge.max_context_limit_pct
        ));
    }
    if c.nudge.max_context_limit_pct > c.nudge.emergency_threshold_pct {
        w.push(format!(
            "Nudge.MaxContextLimitPct ({}) must not exceed EmergencyThresholdPct ({})",
            c.nudge.max_context_limit_pct, c.nudge.emergency_threshold_pct
        ));
    }
    if c.truncate.threshold <= 0.0 || c.truncate.threshold > 1.0 {
        w.push(format!(
            "Truncate.Threshold must be in (0, 1], got {}",
            c.truncate.threshold
        ));
    }
    if c.tiers.tier2_trigger < 1 {
        w.push(format!(
            "Tiers.Tier2Trigger must be >= 1, got {}",
            c.tiers.tier2_trigger
        ));
    }
    if c.tiers.tier3_trigger <= c.tiers.tier2_trigger {
        w.push(format!(
            "Tiers.Tier3Trigger ({}) must exceed Tier2Trigger ({})",
            c.tiers.tier3_trigger, c.tiers.tier2_trigger
        ));
    }
    if c.tiers.max_tier != 2 && c.tiers.max_tier != 3 {
        w.push(format!(
            "Tiers.MaxTier must be 2 or 3, got {} — the tier rule prompts only cover up to 3",
            c.tiers.max_tier
        ));
    }
    if c.compress.min_summary_length >= c.compress.max_summary_length {
        w.push(format!(
            "Compress.MinSummaryLength ({}) must be below MaxSummaryLength ({})",
            c.compress.min_summary_length, c.compress.max_summary_length
        ));
    }
    if let Some(v) = c.nudge.min_pressure_benefit_tokens
        && v < 0
    {
        w.push(format!(
            "Nudge.MinPressureBenefitTokens must be >= 0, got {v}"
        ));
    }
    if c.max_compress_attempts < 1 {
        w.push(format!(
            "MaxCompressAttempts must be >= 1, got {}",
            c.max_compress_attempts
        ));
    }
    nil_if_empty(w)
}

impl Config {
    /// Mirrors `Config.minPressureBenefit`.
    pub(crate) fn min_pressure_benefit(&self) -> i64 {
        match self.nudge.min_pressure_benefit_tokens {
            Some(v) => v,
            None => 5000.max(round_half_up(self.model_context_limit as f64 * 0.01)),
        }
    }
}

/// Mirrors `RangeInfo`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RangeInfo {
    #[serde(rename = "StartRef")]
    pub start_ref: String,
    #[serde(rename = "EndRef")]
    pub end_ref: String,
    #[serde(rename = "Count")]
    pub count: i64,
    #[serde(rename = "Tokens")]
    pub tokens: i64,
    #[serde(rename = "Chars")]
    pub chars: i64,
    #[serde(rename = "ToolPct")]
    pub tool_pct: i64,
    #[serde(rename = "TextPct")]
    pub text_pct: i64,
    #[serde(rename = "UserMsgs")]
    pub user_msgs: i64,
    #[serde(rename = "Dangerous")]
    pub dangerous: bool,
}

/// Mirrors `ProtectedRange`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProtectedRange {
    #[serde(rename = "StartRef")]
    pub start_ref: String,
    #[serde(rename = "EndRef")]
    pub end_ref: String,
    #[serde(rename = "Count")]
    pub count: i64,
    #[serde(rename = "Tokens")]
    pub tokens: i64,
    #[serde(rename = "Tools")]
    pub tools: Option<Vec<String>>,
}

/// Mirrors `BlockSpan`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BlockSpan {
    #[serde(rename = "BlockID")]
    pub block_id: String,
    #[serde(rename = "Tier")]
    pub tier: Tier,
    #[serde(rename = "StartRef")]
    pub start_ref: String,
    #[serde(rename = "EndRef")]
    pub end_ref: String,
}

/// Mirrors `NudgeBreakdown`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NudgeBreakdown {
    #[serde(rename = "Usage")]
    pub usage: f64,
    #[serde(rename = "Growth")]
    pub growth: i64,
    #[serde(rename = "GrowthReference")]
    pub growth_reference: i64,
    #[serde(rename = "GrowthFloor")]
    pub growth_floor: i64,
    #[serde(rename = "AdaptiveGrowth")]
    pub adaptive_growth: i64,
    #[serde(rename = "OverLimit")]
    pub over_limit: bool,
    #[serde(rename = "Emergency")]
    pub emergency: bool,
    #[serde(rename = "MinPressureBenefit")]
    pub min_pressure_benefit: i64,
    #[serde(rename = "PendingT1")]
    pub pending_t1: i64,
    #[serde(rename = "PendingT2")]
    pub pending_t2: i64,
    #[serde(rename = "PendingT3")]
    pub pending_t3: i64,
    #[serde(rename = "CountT1")]
    pub count_t1: i64,
    #[serde(rename = "CountT2")]
    pub count_t2: i64,
}

/// Mirrors `NudgeDecision`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NudgeDecision {
    #[serde(rename = "ShouldInject")]
    pub should_inject: bool,
    #[serde(rename = "Reason")]
    pub reason: String,
    #[serde(rename = "Tier")]
    pub tier: Tier,
    #[serde(rename = "ContextUsage")]
    pub context_usage: f64,
    #[serde(rename = "CompressibleRanges")]
    pub compressible_ranges: Option<Vec<RangeInfo>>,
    #[serde(rename = "ProtectedRanges")]
    pub protected_ranges: Option<Vec<ProtectedRange>>,
    #[serde(rename = "ActiveBlockSpans")]
    pub active_block_spans: Option<Vec<BlockSpan>>,
    #[serde(rename = "TierTargetBlocks")]
    pub tier_target_blocks: Option<Vec<CompressionBlock>>,
    #[serde(rename = "Breakdown")]
    pub breakdown: NudgeBreakdown,
    #[serde(rename = "ContextBreakdown")]
    pub context_breakdown: Option<BTreeMap<String, i64>>,
    #[serde(rename = "TruncatedCount")]
    pub truncated_count: i64,
}

/// Mirrors `NodeIO`.
#[derive(Clone, Debug, Default)]
pub struct NodeIO {
    pub messages: Option<Vec<CoreMessage>>,
    pub state: CompressionState,
    pub nudge: Option<NudgeDecision>,
    pub truncated_count: i64,
}

/// Mirrors `PipelineContext`.
#[derive(Clone, Default)]
pub struct PipelineContext {
    pub config: Config,
    pub token_count: i64,
    pub count_tokens: Option<TokenCountFn>,
}

/// Mirrors `PipelineNode`.
pub trait PipelineNode {
    fn name(&self) -> &str;
    fn enabled(&self, io: &NodeIO, ctx: &PipelineContext) -> bool;
    fn run(&self, io: NodeIO, ctx: &PipelineContext) -> NodeIO;
}

type EnabledFn = fn(&NodeIO, &PipelineContext) -> bool;
type RunFn = fn(NodeIO, &PipelineContext) -> NodeIO;

/// Mirrors `nodeFunc`.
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

/// Mirrors `RunPipeline`.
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

/// A Go slice that may be nil, read as a slice.
pub(crate) fn sl<T>(v: &Option<Vec<T>>) -> &[T] {
    v.as_deref().unwrap_or(&[])
}

/// What `var out []T` plus appends gives: nil when nothing was appended.
pub(crate) fn nil_if_empty<T>(v: Vec<T>) -> Option<Vec<T>> {
    if v.is_empty() { None } else { Some(v) }
}

/// Mirrors `append([]T(nil), s...)`.
pub(crate) fn copy_slice<T: Clone>(v: &Option<Vec<T>>) -> Option<Vec<T>> {
    nil_if_empty(sl(v).to_vec())
}

/// Mirrors `roundHalfUp`: `int(math.Round(f))` (Rust's `round` is half away from zero, the
/// float-to-int cast saturates like Go on arm64).
pub(crate) fn round_half_up(f: f64) -> i64 {
    f.round() as i64
}

/// Unicode scalar count.
pub(crate) fn rune_len(s: &str) -> i64 {
    s.chars().count() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_default_is_clean() {
        assert_eq!(validate_config(&default_config(200_000)), None);
    }

    #[test]
    fn validate_zero_config_lists_each_rule() {
        let w = validate_config(&Config::default()).expect("warnings");
        assert_eq!(w.len(), 7, "{w:?}");
        assert_eq!(w[0], "ModelContextLimit must be positive, got 0");
        for want in [
            "Truncate.Threshold must be in (0, 1], got 0",
            "Tiers.Tier2Trigger must be >= 1, got 0",
            "Tiers.Tier3Trigger (0) must exceed Tier2Trigger (0)",
            "Tiers.MaxTier must be 2 or 3, got 0 — the tier rule prompts only cover up to 3",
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
            validate_config(&c).unwrap(),
            vec!["Nudge.MinContextLimitPct (0.8) must not exceed MaxContextLimitPct (0.75)"]
        );

        let mut c = default_config(200_000);
        c.tiers.max_tier = 4;
        let w = validate_config(&c).unwrap();
        assert_eq!(w.len(), 1);
        assert!(w[0].starts_with("Tiers.MaxTier must be 2 or 3, got 4 — "));

        let mut c = default_config(200_000);
        c.nudge.min_pressure_benefit_tokens = Some(-1);
        assert_eq!(
            validate_config(&c).unwrap(),
            vec!["Nudge.MinPressureBenefitTokens must be >= 0, got -1"]
        );

        let mut c = default_config(200_000);
        c.compress.min_summary_length = 100;
        c.compress.max_summary_length = 100;
        assert_eq!(
            validate_config(&c).unwrap(),
            vec!["Compress.MinSummaryLength (100) must be below MaxSummaryLength (100)"]
        );

        let mut c = default_config(200_000);
        c.nudge.max_context_limit_pct = 0.96;
        assert_eq!(
            validate_config(&c).unwrap(),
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
    fn state_serde_pascal_case_round_trip() {
        let mut st = CompressionState::default();
        st.nudge.last_shown_by_tier.insert(2, 100);
        let json = serde_json::to_string(&st).unwrap();
        assert!(json.contains("\"Blocks\":null"), "{json}");
        assert!(json.contains("\"LastShownByTier\":{\"2\":100}"), "{json}");
        let back: CompressionState = serde_json::from_str(&json).unwrap();
        assert_eq!(back, st);

        st.blocks = Some(vec![CompressionBlock {
            block_id: "b1".into(),
            direct_message_ids: Some(vec![]),
            ..CompressionBlock::default()
        }]);
        let json = serde_json::to_string(&st).unwrap();
        assert!(json.contains("\"DirectMessageIDs\":[]"), "{json}");
        assert!(json.contains("\"EffectiveMessageIDs\":null"), "{json}");
        let back: CompressionState = serde_json::from_str(&json).unwrap();
        assert_eq!(back, st);

        let empty: CompressionState = serde_json::from_str("{}").unwrap();
        assert_eq!(empty, CompressionState::default());
    }

    #[test]
    fn initial_state() {
        let st = create_initial_state("s", "/a");
        assert_eq!(st.next_block_id, 1);
        assert_eq!(st.blocks, None);
        assert_eq!(st.session_id, "s");
        assert_eq!(st.archive_root, "/a");
    }

    #[test]
    fn numeric_and_slice_helpers() {
        assert_eq!(round_half_up(2.5), 3);
        assert_eq!(round_half_up(-2.5), -3);
        assert_eq!(round_half_up(2.49), 2);
        assert_eq!(rune_len("é日"), 2);
        assert_eq!(copy_slice::<i32>(&None), None);
        assert_eq!(copy_slice::<i32>(&Some(vec![])), None);
        assert_eq!(copy_slice(&Some(vec![1, 2])), Some(vec![1, 2]));
    }
}
