//! Model-driven context-compression engine (NOA) for noruma.

pub mod boundaries;
mod cjk;
pub mod compress;
pub mod error;
pub mod nudge;
pub mod panel;
pub mod parse;
pub mod pipeline;
pub mod prompts;
pub mod prune;
pub mod recommend;
mod ref_index;
pub mod refs;
pub mod tokenize;
pub mod types;

#[cfg(test)]
mod test_support;

pub use boundaries::{
    BoundaryKind, BoundaryNotFoundKind, BoundaryRef, ResolvedRange, TierDecision, TurnGroup,
    adjust_boundaries_for_reasoning_pairs, adjust_boundaries_for_tool_pairs,
    apply_pair_boundary_adjustments, compute_turn_groups, decide_tier, is_terminal_rewrite,
    parse_boundary, resolve_boundaries, withdraw_split_turns,
};
pub use compress::{
    ApplyInput, ApplyResult, ArchiveEntry, ArchiveRenderInput, Archiver, CompressRange,
    RebuildInput, RebuildResult, apply_compression, archive_file_name, archive_tier_dir,
    rebuild_state_from_log, render_archive,
};
pub use error::{NoaError, Result};
pub use nudge::{
    DecideNudgeInput, NudgeSections, NudgeVoice, compute_context_breakdown, decide_nudge,
    format_block_map, format_breakdown, format_ranges, format_tier_target_blocks,
    nudge_growth_floor, render_nudge_text,
};
pub use panel::{NO_RANGES_MESSAGE, PanelInput, format_panel, format_tokens, panel_block_count};
pub use parse::{
    CompressParseDiagnostics, CompressParseKind, CompressParseResult, parse_compress_args,
};
pub use pipeline::{
    ProcessTurnInput, ProcessTurnResult, process_turn, projected_token_count, run_prune_only,
};
pub use prompts::{Sections, build_system_prompt, compress_tool_schema};
pub use prune::{TruncateResult, archive_tag, render_summary_message, truncate_large_tool_outputs};
pub use recommend::{
    Recommendation, active_block_spans, build_compressible_ranges, build_recommendation,
    compute_protected_refs, merge_ranges_to_threshold, viable_ranges,
};
pub use refs::{
    AssignRefsOptions, AssignRefsResult, active_blocks, allocate_block_id, assign_refs,
    block_id_from_summary_id, covered_message_ids, find_block, find_block_mut, highest_used_index,
    index_to_ref, is_message_protected, is_never_preserve_recent_tool, match_tool_pattern,
    parse_block_id, raw_for_ref, ref_for_raw, ref_to_index, summary_message_id,
};
pub use tokenize::{count_message_tokens, default_count_tokens, estimate_tokens_fast};
pub use types::{
    BlockSpan, CompressConfig, CompressionBlock, CompressionState, Config, CoreMessage,
    MessageRefMap, NoaContentType, NoaRole, NodeIO, NudgeBreakdown, NudgeConfig, NudgeDecision,
    NudgeState, PipelineContext, PipelineNode, ProtectedRange, RangeInfo, Stats, Tier, TierConfig,
    TokenCountFn, ToolPredicate, TruncateConfig, create_initial_state, default_config,
    run_pipeline, validate_config,
};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
