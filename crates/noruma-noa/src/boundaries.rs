//! Boundary resolution onto the visible view, tier selection, tool/reasoning pair widening,
//! and turn-integrity withdrawal.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use super::error::{NoaError, Result};
use super::prune::{is_assistant_act, is_rendered_summary_message};
use super::refs::{find_block, index_to_ref, parse_block_id, ref_to_index, summary_message_id};
use super::types::{
    COMPRESS_TOOL_NAME, CompressionState, Config, CoreMessage, NoaContentType, TOOL_PAIR_MAX_SCAN,
    Tier, de_null_default,
};

/// Kind of a parsed compression boundary endpoint or resolved range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoundaryKind {
    #[default]
    Message,
    Block,
}

impl BoundaryKind {
    /// Wire string representation (`"message"` or `"block"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Message => "message",
            Self::Block => "block",
        }
    }
}

impl fmt::Display for BoundaryKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BoundaryKind {
    type Err = NoaError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "message" => Ok(Self::Message),
            "block" => Ok(Self::Block),
            other => Err(NoaError::parse(format!(
                "unknown boundary kind {other:?}: expected \"message\" or \"block\""
            ))),
        }
    }
}

/// Parsed compression boundary endpoint.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BoundaryRef {
    pub kind: BoundaryKind,
    pub raw: String,
    pub num: u64,
}

impl fmt::Display for BoundaryRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{{kind:{} raw:{} num:{}}}",
            self.kind, self.raw, self.num
        )
    }
}

/// Parses a message ref (`mNNNNN`) or block ID (`bN`, `N`, `bN(TN)`) into a [`BoundaryRef`].
#[must_use]
pub fn parse_boundary(s: &str) -> Option<BoundaryRef> {
    if let Some(n) = ref_to_index(s) {
        return Some(BoundaryRef {
            kind: BoundaryKind::Message,
            raw: index_to_ref(n),
            num: n as u64,
        });
    }
    let id = parse_block_id(s)?;
    let num = id[1..].parse().unwrap_or(0);
    Some(BoundaryRef {
        kind: BoundaryKind::Block,
        raw: id,
        num,
    })
}

/// Structured reason a boundary reference could not be resolved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoundaryNotFoundKind {
    #[default]
    Unknown,
    Consumed,
    Invalid,
}

impl BoundaryNotFoundKind {
    /// Wire string representation (`"unknown"`, `"consumed"`, or `"invalid"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Consumed => "consumed",
            Self::Invalid => "invalid",
        }
    }
}

impl fmt::Display for BoundaryNotFoundKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BoundaryNotFoundKind {
    type Err = NoaError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "unknown" => Ok(Self::Unknown),
            "consumed" => Ok(Self::Consumed),
            "invalid" => Ok(Self::Invalid),
            other => Err(NoaError::parse(format!(
                "unknown boundary-not-found kind {other:?}: expected \"unknown\", \"consumed\", or \"invalid\""
            ))),
        }
    }
}

fn invalid_boundary(r: &str) -> NoaError {
    NoaError::boundary_not_found(
        r,
        BoundaryNotFoundKind::Invalid,
        format!("{r:?} is neither a message ref (mNNNNN) nor a block id (bN)"),
    )
}

/// A resolved index span over the current message view.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResolvedRange {
    #[serde(alias = "StartIndex", deserialize_with = "de_null_default")]
    pub start_index: usize,
    #[serde(alias = "EndIndex", deserialize_with = "de_null_default")]
    pub end_index: usize,
    #[serde(alias = "Kind", deserialize_with = "de_null_default")]
    pub kind: BoundaryKind,
    #[serde(alias = "MessageIDs", deserialize_with = "de_null_default")]
    pub message_ids: Vec<String>,
    #[serde(alias = "NestedBlockIDs", deserialize_with = "de_null_default")]
    pub nested_block_ids: Vec<String>,
    #[serde(alias = "Warnings", deserialize_with = "de_null_default")]
    pub warnings: Vec<String>,
}

pub(crate) struct ResolveContext<'a> {
    state: &'a CompressionState,
    index_of: HashMap<&'a str, usize>,
    block_anchor: HashMap<&'a str, usize>,
}

#[cfg(test)]
thread_local! {pub(crate) static LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };}

impl<'a> ResolveContext<'a> {
    pub(crate) fn position(&self, id: &str) -> Option<usize> {
        #[cfg(test)]
        LOOKUPS.set(LOOKUPS.get() + 1);
        self.index_of.get(id).copied()
    }
    pub(crate) fn new(messages: &'a [CoreMessage], state: &'a CompressionState) -> Self {
        let mut index_of = HashMap::with_capacity(messages.len());
        for (i, m) in messages.iter().enumerate() {
            if !m.id.is_empty() {
                index_of.entry(m.id.as_str()).or_insert(i);
            }
        }
        let mut block_anchor = HashMap::new();
        for b in state.blocks.iter().filter(|b| b.active) {
            if let Some(&i) = index_of.get(summary_message_id(&b.block_id).as_str()) {
                block_anchor.insert(b.block_id.as_str(), i);
                continue;
            }
            let earliest = b
                .effective_message_ids
                .iter()
                .filter_map(|id| index_of.get(id.as_str()))
                .min();
            if let Some(&e) = earliest {
                block_anchor.insert(b.block_id.as_str(), e);
            }
        }
        Self {
            state,
            index_of,
            block_anchor,
        }
    }

    fn active_owner_anchor(&self, raw_id: &str) -> Option<(usize, &'a str)> {
        for owner in &self.state.blocks {
            if !owner.active || owner.direct_block_ids.is_empty() {
                continue;
            }
            for child_id in &owner.direct_block_ids {
                let Some(child) = find_block(self.state, child_id) else {
                    continue;
                };
                for id in &child.effective_message_ids {
                    if id != raw_id {
                        continue;
                    }
                    if let Some(&at) = self.block_anchor.get(owner.block_id.as_str()) {
                        return Some((at, &owner.block_id));
                    }
                }
            }
        }
        None
    }

    fn resolve_anchor_index(&self, r: &BoundaryRef) -> Result<(usize, Option<String>)> {
        let snapped =
            |raw: &str, owner: &str| format!("Snapped {raw} to block {owner}, which absorbed it.");
        match r.kind {
            BoundaryKind::Message => {
                let refs = &self.state.message_refs.by_ref;
                let raw_id = refs.get(&r.raw).or_else(|| {
                    usize::try_from(r.num)
                        .ok()
                        .and_then(|n| refs.get(&index_to_ref(n)))
                });
                let Some(raw_id) = raw_id else {
                    return Err(NoaError::boundary_not_found(
                        &r.raw,
                        BoundaryNotFoundKind::Unknown,
                        format!("{} does not exist in this session", r.raw),
                    ));
                };
                if let Some(&i) = self.index_of.get(raw_id.as_str()) {
                    return Ok((i, None));
                }
                if let Some((at, owner)) = self.active_owner_anchor(raw_id) {
                    return Ok((at, Some(snapped(&r.raw, owner))));
                }
                Err(NoaError::boundary_not_found(
                    &r.raw,
                    BoundaryNotFoundKind::Consumed,
                    format!("{} is already covered by an active block", r.raw),
                ))
            }
            BoundaryKind::Block => {
                let Some(b) = find_block(self.state, &r.raw) else {
                    return Err(NoaError::boundary_not_found(
                        &r.raw,
                        BoundaryNotFoundKind::Unknown,
                        format!("block {} does not exist in this session", r.raw),
                    ));
                };
                if b.active {
                    if let Some(&at) = self.block_anchor.get(r.raw.as_str()) {
                        return Ok((at, None));
                    }
                    return Err(NoaError::boundary_not_found(
                        &r.raw,
                        BoundaryNotFoundKind::Consumed,
                        format!(
                            "block {} is active but has no visible content to compress",
                            r.raw
                        ),
                    ));
                }
                for id in &b.effective_message_ids {
                    if let Some((at, owner)) = self.active_owner_anchor(id) {
                        return Ok((at, Some(snapped(&r.raw, owner))));
                    }
                }
                Err(NoaError::boundary_not_found(
                    &r.raw,
                    BoundaryNotFoundKind::Consumed,
                    format!(
                        "block {} was already consumed by a higher-tier block",
                        r.raw
                    ),
                ))
            }
        }
    }
}

/// Resolves `start_ref` and `end_ref` onto the current `messages` view.
pub fn resolve_boundaries(
    start_ref: &str,
    end_ref: &str,
    messages: &[CoreMessage],
    state: &CompressionState,
) -> Result<ResolvedRange> {
    resolve_indexed(
        start_ref,
        end_ref,
        messages,
        &ResolveContext::new(messages, state),
    )
}

pub(crate) fn resolve_indexed(
    start_ref: &str,
    end_ref: &str,
    messages: &[CoreMessage],
    rc: &ResolveContext<'_>,
) -> Result<ResolvedRange> {
    let start = parse_boundary(start_ref).ok_or_else(|| invalid_boundary(start_ref))?;
    let end = parse_boundary(end_ref).ok_or_else(|| invalid_boundary(end_ref))?;
    let mut warnings = Vec::new();
    let (mut si, w1) = rc.resolve_anchor_index(&start)?;
    if let Some(w) = w1 {
        warnings.push(w);
    }
    let (mut ei, w2) = rc.resolve_anchor_index(&end)?;
    if let Some(w) = w2 {
        warnings.push(w);
    }
    if si > ei {
        std::mem::swap(&mut si, &mut ei);
    }
    let kind = if start.kind == BoundaryKind::Block || end.kind == BoundaryKind::Block {
        BoundaryKind::Block
    } else {
        BoundaryKind::Message
    };
    Ok(ResolvedRange {
        start_index: si,
        end_index: ei,
        kind,
        message_ids: range_message_ids(messages, si, ei),
        nested_block_ids: nested_active_blocks(rc, si, ei),
        warnings,
    })
}

/// Non-summary message IDs in `[si, ei]`.
pub(crate) fn range_message_ids(messages: &[CoreMessage], si: usize, ei: usize) -> Vec<String> {
    let end = ei.min(messages.len().saturating_sub(1));
    if si > end || messages.is_empty() {
        return Vec::new();
    }
    messages[si..=end]
        .iter()
        .filter(|m| !m.id.is_empty() && !is_rendered_summary_message(m))
        .map(|m| m.id.clone())
        .collect()
}

/// Active block IDs anchored within `[si, ei]`.
pub(crate) fn nested_active_blocks(rc: &ResolveContext<'_>, si: usize, ei: usize) -> Vec<String> {
    rc.state
        .blocks
        .iter()
        .filter(|b| {
            b.active
                && rc
                    .block_anchor
                    .get(b.block_id.as_str())
                    .is_some_and(|&at| at >= si && at <= ei)
        })
        .map(|b| b.block_id.clone())
        .collect()
}

/// Output of [`decide_tier`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TierDecision {
    #[serde(alias = "TargetTier", deserialize_with = "de_null_default")]
    pub target_tier: Tier,
    #[serde(alias = "OutputTier", deserialize_with = "de_null_default")]
    pub output_tier: Tier,
    #[serde(alias = "ConsumedBlockIDs", deserialize_with = "de_null_default")]
    pub consumed_block_ids: Vec<String>,
    #[serde(alias = "SurvivingBlockIDs", deserialize_with = "de_null_default")]
    pub surviving_block_ids: Vec<String>,
}

fn max_tier_of(cfg: &Config) -> Tier {
    if cfg.tiers.max_tier < Tier::T2 {
        Tier::T3
    } else {
        cfg.tiers.max_tier
    }
}

/// Chooses the target and output tier for `r`: one tier at a time, absorbing the lowest present.
#[must_use]
pub fn decide_tier(r: &ResolvedRange, state: &CompressionState, cfg: &Config) -> TierDecision {
    let max_tier = max_tier_of(cfg);
    let mut d = TierDecision {
        target_tier: Tier::T1,
        output_tier: Tier::T1,
        ..TierDecision::default()
    };
    if r.kind != BoundaryKind::Block {
        return d;
    }
    let active = || {
        r.nested_block_ids.iter().filter_map(|id| {
            find_block(state, id)
                .filter(|b| b.active)
                .map(|b| (id, b.tier))
        })
    };
    if let Some(lowest) = active().map(|(_, t)| t).min() {
        d.target_tier = lowest;
    }
    d.output_tier = max_tier.min(d.target_tier.next());
    for (id, t) in active() {
        if t == d.target_tier {
            d.consumed_block_ids.push(id.clone());
        } else {
            d.surviving_block_ids.push(id.clone());
        }
    }
    d
}

/// Returns `true` when `d` would rewrite terminal-tier blocks without any new direct messages.
#[must_use]
pub fn is_terminal_rewrite(d: &TierDecision, direct_count: usize, cfg: &Config) -> bool {
    d.target_tier == max_tier_of(cfg) && direct_count == 0
}

/// Widens `[start, end]` up to `max_scan` messages on each side to keep tool call/result pairs whole.
#[must_use]
pub fn adjust_boundaries_for_tool_pairs(
    mut start: usize,
    mut end: usize,
    msgs: &[CoreMessage],
    max_scan: usize,
) -> (usize, usize) {
    if end >= msgs.len() || start > end {
        return (start, end);
    }
    let mut in_range = HashSet::new();
    for m in &msgs[start..=end] {
        if !m.tool_call_id.is_empty() && m.tool_name != COMPRESS_TOOL_NAME {
            in_range.insert(m.tool_call_id.as_str());
        }
    }
    if in_range.is_empty() {
        return (start, end);
    }
    let belongs =
        |m: &CoreMessage| !m.tool_call_id.is_empty() && in_range.contains(m.tool_call_id.as_str());
    let forward_limit = end.saturating_add(max_scan).min(msgs.len() - 1);
    let backward_limit = start.saturating_sub(max_scan);
    for (i, m) in msgs
        .iter()
        .enumerate()
        .take(forward_limit + 1)
        .skip(end + 1)
    {
        if !belongs(m) {
            break;
        }
        end = i;
    }
    for i in (backward_limit..start).rev() {
        if !belongs(&msgs[i]) {
            break;
        }
        start = i;
    }
    (start, end)
}

/// Widens `[start, end]` so reasoning runs and their following assistant act stay together.
#[must_use]
pub fn adjust_boundaries_for_reasoning_pairs(
    mut start: usize,
    mut end: usize,
    msgs: &[CoreMessage],
) -> (usize, usize) {
    if end >= msgs.len() || start > end {
        return (start, end);
    }
    if msgs[end].content_type == NoaContentType::Reasoning {
        let mut i = end + 1;
        while i < msgs.len() && msgs[i].content_type == NoaContentType::Reasoning {
            i += 1;
        }
        if i < msgs.len() && is_assistant_act(&msgs[i]) {
            while i < msgs.len() && is_assistant_act(&msgs[i]) {
                end = i;
                i += 1;
            }
        }
    }
    if is_assistant_act(&msgs[start]) {
        for i in (0..start).rev() {
            if msgs[i].content_type != NoaContentType::Reasoning {
                break;
            }
            start = i;
        }
    }
    (start, end)
}

/// Applies reasoning-pair and tool-pair widening until fixed point (at most twice).
#[must_use]
pub fn apply_pair_boundary_adjustments(
    mut start: usize,
    mut end: usize,
    msgs: &[CoreMessage],
) -> (usize, usize) {
    for _ in 0..2 {
        let (s, e) = adjust_boundaries_for_reasoning_pairs(start, end, msgs);
        let (s, e) = adjust_boundaries_for_tool_pairs(s, e, msgs, TOOL_PAIR_MAX_SCAN);
        if s == start && e == end {
            break;
        }
        (start, end) = (s, e);
    }
    (start, end)
}

/// Index groups for one assistant turn (reasoning, acts, matching tool results).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TurnGroup {
    #[serde(alias = "ReasoningIdx", deserialize_with = "de_null_default")]
    pub reasoning_idx: Vec<usize>,
    #[serde(alias = "ActIdx", deserialize_with = "de_null_default")]
    pub act_idx: Vec<usize>,
    #[serde(alias = "ResultIdx", deserialize_with = "de_null_default")]
    pub result_idx: Vec<usize>,
}

impl TurnGroup {
    fn all(&self) -> impl Iterator<Item = usize> + '_ {
        self.reasoning_idx
            .iter()
            .chain(&self.act_idx)
            .chain(&self.result_idx)
            .copied()
    }
}

/// Groups contiguous reasoning, assistant act, and matching tool-result message indices into turns.
#[must_use]
pub fn compute_turn_groups(msgs: &[CoreMessage]) -> Vec<TurnGroup> {
    let mut groups = Vec::new();
    let mut i = 0;
    while i < msgs.len() {
        if msgs[i].content_type != NoaContentType::Reasoning && !is_assistant_act(&msgs[i]) {
            i += 1;
            continue;
        }
        let (mut reasoning, mut acts, mut results) = (Vec::new(), Vec::new(), Vec::new());
        while i < msgs.len() && msgs[i].content_type == NoaContentType::Reasoning {
            reasoning.push(i);
            i += 1;
        }
        let mut call_ids = HashSet::new();
        while i < msgs.len() && is_assistant_act(&msgs[i]) {
            acts.push(i);
            if !msgs[i].tool_call_id.is_empty() {
                call_ids.insert(msgs[i].tool_call_id.as_str());
            }
            i += 1;
        }
        while i < msgs.len()
            && msgs[i].content_type == NoaContentType::ToolResult
            && call_ids.contains(msgs[i].tool_call_id.as_str())
        {
            results.push(i);
            i += 1;
        }
        if !reasoning.is_empty() || !acts.is_empty() {
            groups.push(TurnGroup {
                reasoning_idx: reasoning,
                act_idx: acts,
                result_idx: results,
            });
        }
    }
    groups
}

/// Removes messages belonging to any turn that would be split across a visible tool call and
/// folded reasoning; returns `(surviving, withdrawn)`.
#[must_use]
pub fn withdraw_split_turns(
    msgs: &[CoreMessage],
    folded: &BTreeSet<String>,
) -> (BTreeSet<String>, Vec<String>) {
    if folded.is_empty() {
        return (BTreeSet::new(), Vec::new());
    }
    let mut out = folded.clone();
    let withdrawn = withdraw_in(msgs, &mut out);
    (out, withdrawn)
}

pub(crate) trait IdSet {
    fn has(&self, id: &str) -> bool;
    fn remove_id(&mut self, id: &str);
}

impl IdSet for BTreeSet<String> {
    fn has(&self, id: &str) -> bool {
        self.contains(id)
    }

    fn remove_id(&mut self, id: &str) {
        self.remove(id);
    }
}

impl IdSet for HashSet<String> {
    fn has(&self, id: &str) -> bool {
        self.contains(id)
    }

    fn remove_id(&mut self, id: &str) {
        self.remove(id);
    }
}

impl IdSet for HashSet<&str> {
    fn has(&self, id: &str) -> bool {
        self.contains(id)
    }

    fn remove_id(&mut self, id: &str) {
        self.remove(id);
    }
}

/// Removes split turns from `set` in place, returning the withdrawn message IDs.
pub(crate) fn withdraw_in(msgs: &[CoreMessage], set: &mut impl IdSet) -> Vec<String> {
    let mut withdrawn = Vec::new();
    for g in compute_turn_groups(msgs) {
        if g.reasoning_idx.is_empty() {
            continue;
        }
        if !g
            .reasoning_idx
            .iter()
            .chain(&g.act_idx)
            .any(|&i| set.has(&msgs[i].id))
        {
            continue;
        }
        let call_visible = g.act_idx.iter().any(|&i| {
            let m = &msgs[i];
            m.content_type == NoaContentType::ToolCall && !set.has(&m.id)
        });
        if !call_visible {
            continue;
        }
        for i in g.all() {
            let id = msgs[i].id.as_str();
            if set.has(id) {
                set.remove_id(id);
                withdrawn.push(id.to_owned());
            }
        }
    }
    withdrawn
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;
    use crate::prune::render_summary_message;
    use crate::test_support::{asst, block, call, reasoning, refs_for, result, user};
    use crate::types::CompressionBlock;

    fn ids(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    fn abcd() -> Vec<CoreMessage> {
        ["a", "b", "c", "d"]
            .iter()
            .map(|id| user(id, "x"))
            .collect()
    }

    #[test]
    fn parse_boundary_forms() {
        let r = parse_boundary("m5").unwrap();
        assert_eq!(
            (r.kind, r.raw.as_str(), r.num),
            (BoundaryKind::Message, "m00005", 5)
        );
        let r = parse_boundary("b05").unwrap();
        assert_eq!(
            (r.kind, r.raw.as_str(), r.num),
            (BoundaryKind::Block, "b5", 5)
        );
        let r = parse_boundary("5").unwrap();
        assert_eq!((r.kind, r.raw.as_str()), (BoundaryKind::Block, "b5"));
        assert_eq!(parse_boundary("m0"), None);
        assert_eq!(parse_boundary(""), None);
        assert_eq!(r.to_string(), "{kind:block raw:b5 num:5}");
    }

    #[test]
    fn resolve_swaps_reversed() {
        let msgs = abcd();
        let st = refs_for(&msgs);
        let r = resolve_boundaries("m00003", "m00002", &msgs, &st).unwrap();
        assert_eq!((r.start_index, r.end_index), (1, 2));
        assert_eq!(r.message_ids, ids(&["b", "c"]));
        assert_eq!(r.kind, BoundaryKind::Message);
        assert!(r.warnings.is_empty());
        assert!(r.nested_block_ids.is_empty());
    }

    #[test]
    fn resolve_error_kinds() {
        let msgs = abcd();
        let mut st = refs_for(&msgs);

        let e = resolve_boundaries("zzz", "m00001", &msgs, &st).unwrap_err();
        assert_matches!(
            e,
            NoaError::BoundaryNotFound {
                ref boundary_ref,
                kind: BoundaryNotFoundKind::Invalid,
                ref message,
            } if boundary_ref == "zzz"
                && message == "\"zzz\" is neither a message ref (mNNNNN) nor a block id (bN)"
        );
        assert_eq!(
            e.to_string(),
            "\"zzz\" is neither a message ref (mNNNNN) nor a block id (bN)"
        );

        let e = resolve_boundaries("m00099", "m00001", &msgs, &st).unwrap_err();
        assert_eq!(
            e.boundary_not_found_kind(),
            Some(BoundaryNotFoundKind::Unknown)
        );
        assert_eq!(e.to_string(), "m00099 does not exist in this session");

        let e = resolve_boundaries("b9", "m00001", &msgs, &st).unwrap_err();
        assert_eq!(
            e.boundary_not_found_kind(),
            Some(BoundaryNotFoundKind::Unknown)
        );
        assert_eq!(e.to_string(), "block b9 does not exist in this session");

        st.message_refs
            .by_ref
            .insert("m00005".into(), "gone".into());
        st.blocks = vec![block("b1", Tier::T1, true, &["gone"])];
        let e = resolve_boundaries("m00005", "m00001", &msgs, &st).unwrap_err();
        assert_eq!(
            e.boundary_not_found_kind(),
            Some(BoundaryNotFoundKind::Consumed)
        );
        assert_eq!(
            e.to_string(),
            "m00005 is already covered by an active block"
        );
    }

    #[test]
    fn resolve_snaps_to_absorbing_block() {
        let b2 = CompressionBlock {
            direct_block_ids: ids(&["b1"]),
            ..block("b2", Tier::T2, true, &["a"])
        };
        let b1 = block("b1", Tier::T1, false, &["a"]);
        let msgs = vec![render_summary_message(&b2), user("x", "x")];
        let mut st = refs_for(&[user("a", ""), user("x", "")]);
        st.blocks = vec![b1, b2];
        let r = resolve_boundaries("m00001", "m00002", &msgs, &st).unwrap();
        assert_eq!((r.start_index, r.end_index), (0, 1));
        assert_eq!(
            r.warnings,
            ids(&["Snapped m00001 to block b2, which absorbed it."])
        );
        assert_eq!(r.message_ids, ids(&["x"]));
        assert_eq!(r.nested_block_ids, ids(&["b2"]));
    }

    #[test]
    fn resolve_block_kind_and_nesting() {
        let b1 = block("b1", Tier::T1, true, &["b"]);
        let msgs = vec![user("a", "x"), render_summary_message(&b1), user("c", "x")];
        let mut st = refs_for(&[user("a", ""), user("b", ""), user("c", "")]);
        st.blocks = vec![b1];
        let r = resolve_boundaries("m00001", "b1", &msgs, &st).unwrap();
        assert_eq!(r.kind, BoundaryKind::Block);
        assert_eq!((r.start_index, r.end_index), (0, 1));
        assert_eq!(r.message_ids, ids(&["a"]));
        assert_eq!(r.nested_block_ids, ids(&["b1"]));
    }

    fn block_range(nested: &[&str]) -> ResolvedRange {
        ResolvedRange {
            kind: BoundaryKind::Block,
            nested_block_ids: ids(nested),
            ..ResolvedRange::default()
        }
    }

    #[test]
    fn decide_tier_cases() {
        let cfg = Config::new(100_000);
        let st = CompressionState {
            blocks: vec![
                block("b1", Tier::T1, true, &[]),
                block("b2", Tier::T2, true, &[]),
                block("b3", Tier::T3, true, &[]),
                block("b4", Tier::T1, false, &[]),
            ],
            ..CompressionState::default()
        };

        let d = decide_tier(&ResolvedRange::default(), &st, &cfg);
        assert_eq!((d.target_tier, d.output_tier), (Tier::T1, Tier::T1));
        assert!(d.consumed_block_ids.is_empty());
        assert!(d.surviving_block_ids.is_empty());

        let d = decide_tier(&block_range(&["b1", "b2"]), &st, &cfg);
        assert_eq!((d.target_tier, d.output_tier), (Tier::T1, Tier::T2));
        assert_eq!(d.consumed_block_ids, ids(&["b1"]));
        assert_eq!(d.surviving_block_ids, ids(&["b2"]));

        let d = decide_tier(&block_range(&["b2"]), &st, &cfg);
        assert_eq!((d.target_tier, d.output_tier), (Tier::T2, Tier::T3));

        let d = decide_tier(&block_range(&["b3"]), &st, &cfg);
        assert_eq!((d.target_tier, d.output_tier), (Tier::T3, Tier::T3));

        let d = decide_tier(&block_range(&["b4", "b99"]), &st, &cfg);
        assert_eq!(d.target_tier, Tier::T1);
        assert!(d.consumed_block_ids.is_empty());

        let mut cfg1 = cfg.clone();
        cfg1.tiers.max_tier = Tier::T1;
        let d = decide_tier(&block_range(&["b3"]), &st, &cfg1);
        assert_eq!(d.output_tier, Tier::T3);

        let mut cfg2 = cfg.clone();
        cfg2.tiers.max_tier = Tier::T2;
        let d = decide_tier(&block_range(&["b2"]), &st, &cfg2);
        assert_eq!((d.target_tier, d.output_tier), (Tier::T2, Tier::T2));
    }

    #[test]
    fn is_terminal_rewrite_cases() {
        let cfg = Config::new(100_000);
        let t = |target| TierDecision {
            target_tier: target,
            ..TierDecision::default()
        };
        assert!(is_terminal_rewrite(&t(Tier::T3), 0, &cfg));
        assert!(!is_terminal_rewrite(&t(Tier::T3), 1, &cfg));
        assert!(!is_terminal_rewrite(&t(Tier::T2), 0, &cfg));
        let mut cfg2 = cfg.clone();
        cfg2.tiers.max_tier = Tier::T2;
        assert!(is_terminal_rewrite(&t(Tier::T2), 0, &cfg2));
    }

    #[test]
    fn tool_pairs_widen() {
        let msgs = vec![
            user("u", "q"),
            call("c", "X", "Bash", "{}"),
            result("r", "X", "Bash", "out"),
            user("u2", "q"),
        ];
        assert_eq!(adjust_boundaries_for_tool_pairs(1, 1, &msgs, 20), (1, 2));
        assert_eq!(adjust_boundaries_for_tool_pairs(2, 2, &msgs, 20), (1, 2));
        assert_eq!(adjust_boundaries_for_tool_pairs(2, 1, &msgs, 20), (2, 1));
        assert_eq!(adjust_boundaries_for_tool_pairs(1, 4, &msgs, 20), (1, 4));

        let compress = vec![
            user("u", "q"),
            call("c", "X", "Compress", "{}"),
            result("r", "X", "Compress", "out"),
        ];
        assert_eq!(
            adjust_boundaries_for_tool_pairs(1, 1, &compress, 20),
            (1, 1)
        );

        let many = vec![
            call("c", "X", "Bash", "{}"),
            result("r1", "X", "Bash", "1"),
            result("r2", "X", "Bash", "2"),
            result("r3", "X", "Bash", "3"),
        ];
        assert_eq!(adjust_boundaries_for_tool_pairs(0, 0, &many, 1), (0, 1));

        let gap = vec![
            call("c", "X", "Bash", "{}"),
            user("u", "q"),
            result("r", "X", "Bash", "1"),
        ];
        assert_eq!(adjust_boundaries_for_tool_pairs(0, 0, &gap, 20), (0, 0));
    }

    #[test]
    fn reasoning_pairs_widen() {
        let msgs = vec![
            user("u", "q"),
            reasoning("r"),
            asst("a", "t"),
            user("u2", "q"),
        ];
        assert_eq!(adjust_boundaries_for_reasoning_pairs(0, 1, &msgs), (0, 2));
        assert_eq!(adjust_boundaries_for_reasoning_pairs(2, 2, &msgs), (1, 2));
        let lone = vec![user("u", "q"), reasoning("r"), user("u2", "q")];
        assert_eq!(adjust_boundaries_for_reasoning_pairs(1, 1, &lone), (1, 1));
    }

    #[test]
    fn apply_pair_adjust_needs_second_pass() {
        let msgs = vec![
            reasoning("r"),
            call("c", "X", "Bash", "{}"),
            result("res", "X", "Bash", "o"),
        ];
        assert_eq!(apply_pair_boundary_adjustments(2, 2, &msgs), (0, 2));
        assert_eq!(apply_pair_boundary_adjustments(0, 0, &msgs), (0, 2));
    }

    #[test]
    fn turn_groups() {
        let msgs = vec![
            user("u", "q"),
            reasoning("r"),
            call("c", "X", "Bash", "{}"),
            result("res", "X", "Bash", "o"),
            asst("a", "t"),
            user("u2", "q"),
        ];
        let g = compute_turn_groups(&msgs);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].reasoning_idx, vec![1]);
        assert_eq!(g[0].act_idx, vec![2]);
        assert_eq!(g[0].result_idx, vec![3]);
        assert_eq!(
            g[1],
            TurnGroup {
                act_idx: vec![4],
                ..TurnGroup::default()
            }
        );

        let two = vec![
            call("ca", "A", "Bash", "{}"),
            call("cb", "B", "Bash", "{}"),
            result("ra", "A", "Bash", "o"),
            result("rb", "B", "Bash", "o"),
        ];
        let g = compute_turn_groups(&two);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].act_idx, vec![0, 1]);
        assert_eq!(g[0].result_idx, vec![2, 3]);

        let mismatch = vec![call("c", "X", "Bash", "{}"), result("r", "Y", "Bash", "o")];
        let g = compute_turn_groups(&mismatch);
        assert_eq!(g.len(), 1);
        assert!(g[0].result_idx.is_empty());

        assert!(compute_turn_groups(&[user("u", "q")]).is_empty());
    }

    fn set(v: &[&str]) -> BTreeSet<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn withdraw_split_turns_cases() {
        let msgs = vec![
            reasoning("r0"),
            call("c", "C", "Bash", "{}"),
            result("res", "C", "Bash", "o"),
        ];
        let (out, withdrawn) = withdraw_split_turns(&msgs, &set(&["r0", "res"]));
        assert!(out.is_empty());
        assert_eq!(withdrawn, ids(&["r0", "res"]));

        let all = set(&["r0", "c", "res"]);
        let (out, withdrawn) = withdraw_split_turns(&msgs, &all);
        assert_eq!(out, all);
        assert!(withdrawn.is_empty());

        let (_, withdrawn) = withdraw_split_turns(&msgs, &set(&["res"]));
        assert!(withdrawn.is_empty());

        let text_act = vec![reasoning("r0"), asst("t", "hi")];
        let (_, withdrawn) = withdraw_split_turns(&text_act, &set(&["r0"]));
        assert!(withdrawn.is_empty());

        let empty = BTreeSet::new();
        assert_eq!(
            withdraw_split_turns(&msgs, &empty),
            (BTreeSet::new(), vec![])
        );
    }

    #[test]
    fn boundary_structs_serde_snake_and_legacy() {
        let range = ResolvedRange {
            start_index: 1,
            end_index: 3,
            kind: BoundaryKind::Block,
            message_ids: ids(&["a"]),
            nested_block_ids: ids(&["b1"]),
            warnings: ids(&["warn"]),
        };
        let snake = serde_json::to_string(&range).unwrap();
        assert!(snake.contains("\"start_index\":1"), "{snake}");
        assert!(snake.contains("\"kind\":\"block\""), "{snake}");
        assert_eq!(
            serde_json::from_str::<ResolvedRange>(&snake).unwrap(),
            range
        );

        let legacy = r#"{"StartIndex":1,"EndIndex":3,"Kind":"block","MessageIDs":["a"],"NestedBlockIDs":["b1"],"Warnings":["warn"]}"#;
        assert_eq!(
            serde_json::from_str::<ResolvedRange>(legacy).unwrap(),
            range
        );

        let legacy_tier =
            r#"{"TargetTier":1,"OutputTier":2,"ConsumedBlockIDs":["b1"],"SurvivingBlockIDs":null}"#;
        let td: TierDecision = serde_json::from_str(legacy_tier).unwrap();
        assert_eq!((td.target_tier, td.output_tier), (Tier::T1, Tier::T2));
        assert_eq!(td.consumed_block_ids, ids(&["b1"]));
        assert!(td.surviving_block_ids.is_empty());

        let legacy_tg = r#"{"ReasoningIdx":[1],"ActIdx":[2],"ResultIdx":null}"#;
        let tg: TurnGroup = serde_json::from_str(legacy_tg).unwrap();
        assert_eq!(tg.reasoning_idx, vec![1]);
        assert_eq!(tg.act_idx, vec![2]);
        assert!(tg.result_idx.is_empty());
    }
}
