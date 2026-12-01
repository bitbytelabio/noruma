//! Ports `recommend.go`: the soft protected zone and the compressible-range recommendation.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::prune::is_rendered_summary_message;
use super::refs::{
    active_blocks, collect_protected_tool_call_ids, covered_set, is_message_protected_with_pairing,
    is_never_preserve_recent_tool, ref_to_index,
};
use super::tokenize::{count_message_tokens, default_count_tokens};
use super::types::{
    BLOCKED_REF, BlockSpan, CT_TOOL_CALL, CT_TOOL_RESULT, CompressionState, Config, CoreMessage,
    ProtectedRange, ROLE_USER, RangeInfo, SUMMARY_HEADER, TokenCountFn, VIABLE_RANGE_MIN_TOKENS,
    nil_if_empty, round_half_up, rune_len,
};

/// Mirrors `ComputeProtectedRefs`: the soft protected zone at the tail.
pub fn compute_protected_refs(
    msgs: &[CoreMessage],
    state: &CompressionState,
    cfg: &Config,
) -> BTreeMap<String, bool> {
    let covered = covered_set(state);
    struct Visible<'a> {
        r: &'a str,
        tokens: i64,
        is_user: bool,
    }
    let mut visible = Vec::new();
    for m in msgs {
        if m.id.is_empty()
            || covered.contains(m.id.as_str())
            || is_rendered_summary_message(m)
            || m.text.starts_with(SUMMARY_HEADER)
        {
            continue;
        }
        let Some(r) = state
            .message_refs
            .by_raw
            .get(&m.id)
            .filter(|r| *r != BLOCKED_REF)
        else {
            continue;
        };
        if is_never_preserve_recent_tool(m) {
            continue;
        }
        visible.push(Visible {
            r,
            tokens: default_count_tokens(&m.text),
            is_user: m.role == ROLE_USER,
        });
    }
    let mut out = BTreeMap::new();
    let n = visible.len() as i64;
    if cfg.preserve_recent_messages > 0 {
        let from = n.saturating_sub(cfg.preserve_recent_messages).max(0) as usize;
        for v in &visible[from..] {
            out.insert(v.r.to_owned(), true);
        }
    }
    if cfg.preserve_recent_tokens > 0 {
        let mut acc = 0i64;
        for v in visible.iter().rev() {
            if acc >= cfg.preserve_recent_tokens {
                break;
            }
            out.insert(v.r.to_owned(), true);
            acc = acc.wrapping_add(v.tokens);
        }
    }
    if cfg.preserve_recent_messages > 0
        && let Some(v) = visible.iter().rev().find(|v| v.is_user)
    {
        out.insert(v.r.to_owned(), true);
    }
    out
}

/// Mirrors `Recommendation`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Recommendation {
    #[serde(rename = "CompressibleRanges")]
    pub compressible_ranges: Option<Vec<RangeInfo>>,
    #[serde(rename = "ProtectedRanges")]
    pub protected_ranges: Option<Vec<ProtectedRange>>,
    #[serde(rename = "NothingToCompress")]
    pub nothing_to_compress: bool,
}

struct Scanned {
    r: String,
    tokens: i64,
    chars: i64,
    is_tool: bool,
    is_user: bool,
    gap_before: bool,
}

/// Mirrors `BuildCompressibleRanges`: contiguous compressible runs and the protected runs.
pub fn build_compressible_ranges(
    msgs: &[CoreMessage],
    state: &CompressionState,
    cfg: &Config,
    protected_refs: &BTreeMap<String, bool>,
    count: Option<&TokenCountFn>,
) -> (Option<Vec<RangeInfo>>, Option<Vec<ProtectedRange>>) {
    let covered = covered_set(state);
    let protected_calls = collect_protected_tool_call_ids(msgs, cfg);
    let mut compressible = Vec::new();
    let mut runs = Vec::new();
    let mut cur: Option<ProtectedRange> = None;
    let mut gap = false;
    for m in msgs {
        let Some(r) = state.message_refs.by_raw.get(&m.id) else {
            continue;
        };
        if m.id.is_empty() || r == BLOCKED_REF {
            continue;
        }
        if covered.contains(m.id.as_str())
            || is_rendered_summary_message(m)
            || m.text.starts_with(SUMMARY_HEADER)
        {
            gap = true;
            runs.extend(cur.take());
        } else if is_message_protected_with_pairing(m, cfg, &protected_calls) {
            gap = true;
            let tk = count_message_tokens(m, count);
            let p = cur.get_or_insert_with(|| ProtectedRange {
                start_ref: r.clone(),
                end_ref: r.clone(),
                ..ProtectedRange::default()
            });
            p.end_ref = r.clone();
            p.count += 1;
            p.tokens = p.tokens.wrapping_add(tk);
            if !m.tool_name.is_empty() {
                let tools = p.tools.get_or_insert_with(Vec::new);
                if !tools.contains(&m.tool_name) {
                    tools.push(m.tool_name.clone());
                }
            }
        } else if protected_refs.get(r).copied().unwrap_or(false) {
            gap = true;
            runs.extend(cur.take());
        } else {
            runs.extend(cur.take());
            compressible.push(Scanned {
                r: r.clone(),
                tokens: count_message_tokens(m, count),
                chars: rune_len(&m.text),
                is_tool: m.content_type == CT_TOOL_CALL || m.content_type == CT_TOOL_RESULT,
                is_user: m.role == ROLE_USER,
                gap_before: gap,
            });
            gap = false;
        }
    }
    runs.extend(cur.take());
    (group_compressible(compressible), nil_if_empty(runs))
}

fn group_compressible(items: Vec<Scanned>) -> Option<Vec<RangeInfo>> {
    let mut out = Vec::new();
    let mut cur: Option<RangeInfo> = None;
    let mut tool_count = 0i64;
    let flush = |cur: &mut Option<RangeInfo>, tool_count: &mut i64, out: &mut Vec<RangeInfo>| {
        if let Some(mut c) = cur.take() {
            if c.count > 0 {
                c.tool_pct = round_half_up(*tool_count as f64 * 100.0 / c.count as f64);
                c.text_pct = 100 - c.tool_pct;
            }
            out.push(c);
            *tool_count = 0;
        }
    };
    for it in items {
        if let Some(c) = &cur
            && (it.gap_before || (it.is_user && c.count >= 3))
        {
            flush(&mut cur, &mut tool_count, &mut out);
        }
        let c = cur.get_or_insert_with(|| RangeInfo {
            start_ref: it.r.clone(),
            end_ref: it.r.clone(),
            ..RangeInfo::default()
        });
        c.end_ref = it.r;
        c.count += 1;
        c.tokens = c.tokens.wrapping_add(it.tokens);
        c.chars = c.chars.wrapping_add(it.chars);
        if it.is_tool {
            tool_count += 1;
        }
        if it.is_user {
            c.user_msgs += 1;
        }
    }
    flush(&mut cur, &mut tool_count, &mut out);
    nil_if_empty(out)
}

/// Mirrors `MergeRangesToThreshold` on a Go slice (nil = `None`, returned as given when there
/// is nothing to merge).
pub fn merge_ranges_to_threshold(
    ranges: Option<&[RangeInfo]>,
    min_chars: i64,
) -> Option<Vec<RangeInfo>> {
    let list = ranges.unwrap_or(&[]);
    if min_chars <= 0 || list.is_empty() {
        return ranges.map(<[_]>::to_vec);
    }
    let mut out = Vec::new();
    let mut cur: Option<RangeInfo> = None;
    let (mut weighted, mut total) = (0i64, 0i64);
    let flush = |cur: &mut Option<RangeInfo>,
                 weighted: &mut i64,
                 total: &mut i64,
                 out: &mut Vec<RangeInfo>| {
        if let Some(mut c) = cur.take() {
            if *total > 0 {
                c.tool_pct = round_half_up(*weighted as f64 / *total as f64);
                c.text_pct = 100i64.wrapping_sub(c.tool_pct);
            }
            out.push(c);
            (*weighted, *total) = (0, 0);
        }
    };
    for r in list {
        match &mut cur {
            None => {
                cur = Some(r.clone());
                weighted = r.tool_pct.wrapping_mul(r.count);
                total = r.count;
            }
            Some(c) => {
                c.end_ref = r.end_ref.clone();
                c.count = c.count.wrapping_add(r.count);
                c.tokens = c.tokens.wrapping_add(r.tokens);
                c.chars = c.chars.wrapping_add(r.chars);
                c.user_msgs = c.user_msgs.wrapping_add(r.user_msgs);
                weighted = weighted.wrapping_add(r.tool_pct.wrapping_mul(r.count));
                total = total.wrapping_add(r.count);
            }
        }
        if cur.as_ref().is_some_and(|c| c.chars >= min_chars) {
            flush(&mut cur, &mut weighted, &mut total, &mut out);
        }
    }
    flush(&mut cur, &mut weighted, &mut total, &mut out);
    nil_if_empty(out)
}

/// Mirrors `ViableRanges` (never nil).
pub fn viable_ranges(ranges: &[RangeInfo]) -> Vec<RangeInfo> {
    ranges
        .iter()
        .filter(|r| r.tokens >= VIABLE_RANGE_MIN_TOKENS)
        .cloned()
        .collect()
}

/// Mirrors `BuildRecommendation`.
pub fn build_recommendation(
    msgs: &[CoreMessage],
    state: &CompressionState,
    cfg: &Config,
    count: Option<&TokenCountFn>,
) -> Recommendation {
    let protected = compute_protected_refs(msgs, state, cfg);
    let (ranges, runs) = build_compressible_ranges(msgs, state, cfg, &protected, count);
    let merged = merge_ranges_to_threshold(ranges.as_deref(), cfg.compress.min_compress_range);
    let viable = viable_ranges(merged.as_deref().unwrap_or(&[]));
    Recommendation {
        nothing_to_compress: viable.is_empty(),
        compressible_ranges: Some(viable),
        protected_ranges: runs,
    }
}

/// Mirrors `ActiveBlockSpans` (never nil), ordered by start ref.
pub fn active_block_spans(state: &CompressionState) -> Vec<BlockSpan> {
    let mut out: Vec<BlockSpan> = active_blocks(state)
        .into_iter()
        .map(|b| BlockSpan {
            block_id: b.block_id,
            tier: b.tier,
            start_ref: b.start_ref,
            end_ref: b.end_ref,
        })
        .collect();
    out.sort_by_key(|s| ref_to_index(&s.start_ref).unwrap_or(0));
    out
}
