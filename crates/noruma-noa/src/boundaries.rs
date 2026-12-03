//! Ports `boundaries.go`, `tier.go`, `toolpairs.go` and `turnintegrity.go`: resolving a
//! requested range onto the view, choosing its tier, and keeping tool exchanges, reasoning runs
//! and turns whole.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use super::prune::{is_assistant_act, is_rendered_summary_message};
use super::refs::{find_block, index_to_ref, parse_block_id, ref_to_index, summary_message_id};
use super::types::{
    COMPRESS_TOOL_NAME, CT_REASONING, CT_TOOL_CALL, CT_TOOL_RESULT, CompressionState, Config,
    CoreMessage, TOOL_PAIR_MAX_SCAN, Tier, nil_if_empty,
};

/// Mirrors `BoundaryKind`.
pub type BoundaryKind = String;
/// Mirrors `BoundaryMessage`.
pub const BOUNDARY_MESSAGE: &str = "message";
/// Mirrors `BoundaryBlock`.
pub const BOUNDARY_BLOCK: &str = "block";

/// Mirrors the unexported `boundaryRef`: a parsed endpoint.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoundaryRef {
    pub kind: BoundaryKind,
    pub raw: String,
    pub num: i64,
}

impl fmt::Display for BoundaryRef {
    /// Go's `%+v` of the struct.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{{kind:{} raw:{} num:{}}}",
            self.kind, self.raw, self.num
        )
    }
}

/// Mirrors `ParseBoundary`.
pub fn parse_boundary(s: &str) -> Option<BoundaryRef> {
    if let Some(n) = ref_to_index(s) {
        return Some(BoundaryRef {
            kind: BOUNDARY_MESSAGE.into(),
            raw: index_to_ref(n),
            num: n,
        });
    }
    let id = parse_block_id(s)?;
    // fmt.Sscanf(id, "b%d", &n): id is "b" + a positive decimal int.
    let num = id[1..].parse().unwrap_or(0);
    Some(BoundaryRef {
        kind: BOUNDARY_BLOCK.into(),
        raw: id,
        num,
    })
}

/// Mirrors `BoundaryNotFoundKind`.
pub type BoundaryNotFoundKind = String;
/// Mirrors `NotFoundUnknown`.
pub const NOT_FOUND_UNKNOWN: &str = "unknown";
/// Mirrors `NotFoundConsumed`.
pub const NOT_FOUND_CONSUMED: &str = "consumed";
/// Mirrors `NotFoundInvalid`.
pub const NOT_FOUND_INVALID: &str = "invalid";

/// Mirrors `BoundaryNotFoundError`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BoundaryNotFoundError {
    #[serde(rename = "Ref")]
    pub r#ref: String,
    #[serde(rename = "Kind")]
    pub kind: BoundaryNotFoundKind,
    #[serde(rename = "Msg")]
    pub msg: String,
}

impl fmt::Display for BoundaryNotFoundError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for BoundaryNotFoundError {}

fn not_found(r: &str, kind: &str, msg: String) -> BoundaryNotFoundError {
    BoundaryNotFoundError {
        r#ref: r.to_owned(),
        kind: kind.to_owned(),
        msg,
    }
}

fn invalid(r: &str) -> BoundaryNotFoundError {
    not_found(
        r,
        NOT_FOUND_INVALID,
        format!("{r:?} is neither a message ref (mNNNNN) nor a block id (bN)"),
    )
}

/// Mirrors `ResolvedRange`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResolvedRange {
    #[serde(rename = "StartIndex")]
    pub start_index: i64,
    #[serde(rename = "EndIndex")]
    pub end_index: i64,
    #[serde(rename = "Kind")]
    pub kind: BoundaryKind,
    #[serde(rename = "MessageIDs")]
    pub message_ids: Option<Vec<String>>,
    #[serde(rename = "NestedBlockIDs")]
    pub nested_block_ids: Option<Vec<String>>,
    #[serde(rename = "Warnings")]
    pub warnings: Option<Vec<String>>,
}

/// Mirrors `resolveContext`.
pub(crate) struct ResolveContext<'a> {
    state: &'a CompressionState,
    index_of: HashMap<&'a str, i64>,
    block_anchor: HashMap<&'a str, i64>,
}

impl<'a> ResolveContext<'a> {
    pub(crate) fn new(messages: &'a [CoreMessage], state: &'a CompressionState) -> Self {
        let mut index_of = HashMap::with_capacity(messages.len());
        for (i, m) in messages.iter().enumerate() {
            if !m.id.is_empty() {
                index_of.entry(m.id.as_str()).or_insert(i as i64);
            }
        }
        let mut block_anchor = HashMap::new();
        for b in state.blocks().iter().filter(|b| b.active) {
            if let Some(&i) = index_of.get(summary_message_id(&b.block_id).as_str()) {
                block_anchor.insert(b.block_id.as_str(), i);
                continue;
            }
            let earliest = b
                .effective()
                .iter()
                .filter_map(|id| index_of.get(id.as_str()))
                .min();
            if let Some(&e) = earliest {
                block_anchor.insert(b.block_id.as_str(), e);
            }
        }
        ResolveContext {
            state,
            index_of,
            block_anchor,
        }
    }

    /// Mirrors `resolveContext.activeOwnerAnchor`.
    fn active_owner_anchor(&self, raw_id: &str) -> Option<(i64, &'a str)> {
        for owner in self.state.blocks() {
            if !owner.active || owner.direct_blocks().is_empty() {
                continue;
            }
            for child_id in owner.direct_blocks() {
                let Some(child) = find_block(self.state, child_id) else {
                    continue;
                };
                for id in child.effective() {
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

    /// Mirrors `resolveContext.resolveAnchorIndex`.
    fn resolve_anchor_index(
        &self,
        r: &BoundaryRef,
    ) -> Result<(i64, String), BoundaryNotFoundError> {
        let snapped =
            |raw: &str, owner: &str| format!("Snapped {raw} to block {owner}, which absorbed it.");
        match r.kind.as_str() {
            BOUNDARY_MESSAGE => {
                let refs = &self.state.message_refs.by_ref;
                let raw_id = refs.get(&r.raw).or_else(|| refs.get(&index_to_ref(r.num)));
                let Some(raw_id) = raw_id else {
                    return Err(not_found(
                        &r.raw,
                        NOT_FOUND_UNKNOWN,
                        format!("{} does not exist in this session", r.raw),
                    ));
                };
                if let Some(&i) = self.index_of.get(raw_id.as_str()) {
                    return Ok((i, String::new()));
                }
                if let Some((at, owner)) = self.active_owner_anchor(raw_id) {
                    return Ok((at, snapped(&r.raw, owner)));
                }
                Err(not_found(
                    &r.raw,
                    NOT_FOUND_CONSUMED,
                    format!("{} is already covered by an active block", r.raw),
                ))
            }
            BOUNDARY_BLOCK => {
                let Some(b) = find_block(self.state, &r.raw) else {
                    return Err(not_found(
                        &r.raw,
                        NOT_FOUND_UNKNOWN,
                        format!("block {} does not exist in this session", r.raw),
                    ));
                };
                if b.active {
                    if let Some(&at) = self.block_anchor.get(r.raw.as_str()) {
                        return Ok((at, String::new()));
                    }
                    return Err(not_found(
                        &r.raw,
                        NOT_FOUND_CONSUMED,
                        format!(
                            "block {} is active but has no visible content to compress",
                            r.raw
                        ),
                    ));
                }
                for id in b.effective() {
                    if let Some((at, owner)) = self.active_owner_anchor(id) {
                        return Ok((at, snapped(&r.raw, owner)));
                    }
                }
                Err(not_found(
                    &r.raw,
                    NOT_FOUND_CONSUMED,
                    format!(
                        "block {} was already consumed by a higher-tier block",
                        r.raw
                    ),
                ))
            }
            _ => Err(invalid(&r.raw)),
        }
    }
}

/// Mirrors `ResolveBoundaries`.
pub fn resolve_boundaries(
    start_ref: &str,
    end_ref: &str,
    messages: &[CoreMessage],
    state: &CompressionState,
) -> Result<ResolvedRange, BoundaryNotFoundError> {
    let start = parse_boundary(start_ref).ok_or_else(|| invalid(start_ref))?;
    let end = parse_boundary(end_ref).ok_or_else(|| invalid(end_ref))?;
    let rc = ResolveContext::new(messages, state);
    let mut warnings = Vec::new();
    let (mut si, w1) = rc.resolve_anchor_index(&start)?;
    if !w1.is_empty() {
        warnings.push(w1);
    }
    let (mut ei, w2) = rc.resolve_anchor_index(&end)?;
    if !w2.is_empty() {
        warnings.push(w2);
    }
    if si > ei {
        std::mem::swap(&mut si, &mut ei);
    }
    let kind = if start.kind == BOUNDARY_BLOCK || end.kind == BOUNDARY_BLOCK {
        BOUNDARY_BLOCK
    } else {
        BOUNDARY_MESSAGE
    };
    Ok(ResolvedRange {
        start_index: si,
        end_index: ei,
        kind: kind.to_owned(),
        message_ids: range_message_ids(messages, si, ei),
        nested_block_ids: nested_active_blocks(&rc, si, ei),
        warnings: nil_if_empty(warnings),
    })
}

/// The ids in `[si, ei]` without rendered summaries (nil when none).
pub(crate) fn range_message_ids(messages: &[CoreMessage], si: i64, ei: i64) -> Option<Vec<String>> {
    let mut ids = Vec::new();
    let mut i = si;
    while i <= ei && i < messages.len() as i64 {
        let m = &messages[i as usize];
        if !m.id.is_empty() && !is_rendered_summary_message(m) {
            ids.push(m.id.clone());
        }
        i += 1;
    }
    nil_if_empty(ids)
}

/// Mirrors `nestedActiveBlocks`.
pub(crate) fn nested_active_blocks(
    rc: &ResolveContext<'_>,
    si: i64,
    ei: i64,
) -> Option<Vec<String>> {
    let mut out = Vec::new();
    for b in rc.state.blocks().iter().filter(|b| b.active) {
        if let Some(&at) = rc.block_anchor.get(b.block_id.as_str())
            && at >= si
            && at <= ei
        {
            out.push(b.block_id.clone());
        }
    }
    nil_if_empty(out)
}

/// Mirrors `TierDecision`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TierDecision {
    #[serde(rename = "TargetTier")]
    pub target_tier: Tier,
    #[serde(rename = "OutputTier")]
    pub output_tier: Tier,
    #[serde(rename = "ConsumedBlockIDs")]
    pub consumed_block_ids: Option<Vec<String>>,
    #[serde(rename = "SurvivingBlockIDs")]
    pub surviving_block_ids: Option<Vec<String>>,
}

fn max_tier_of(cfg: &Config) -> Tier {
    if cfg.tiers.max_tier < 2 {
        3
    } else {
        cfg.tiers.max_tier
    }
}

/// Mirrors `DecideTier`: one tier at a time.
pub fn decide_tier(r: &ResolvedRange, state: &CompressionState, cfg: &Config) -> TierDecision {
    let max_tier = max_tier_of(cfg);
    let mut d = TierDecision {
        target_tier: 1,
        output_tier: 1,
        ..TierDecision::default()
    };
    if r.kind != BOUNDARY_BLOCK {
        return d;
    }
    let nested = super::types::sl(&r.nested_block_ids);
    let active = || {
        nested.iter().filter_map(|id| {
            find_block(state, id)
                .filter(|b| b.active)
                .map(|b| (id, b.tier))
        })
    };
    let lowest = active().fold(0, |lo, (_, t)| if lo == 0 || t < lo { t } else { lo });
    if lowest > 0 {
        d.target_tier = lowest;
    }
    d.output_tier = max_tier.min(d.target_tier.wrapping_add(1));
    let (mut consumed, mut surviving) = (Vec::new(), Vec::new());
    for (id, t) in active() {
        if t == d.target_tier {
            consumed.push(id.clone());
        } else {
            surviving.push(id.clone());
        }
    }
    d.consumed_block_ids = nil_if_empty(consumed);
    d.surviving_block_ids = nil_if_empty(surviving);
    d
}

/// Mirrors `IsTerminalRewrite`.
pub fn is_terminal_rewrite(d: &TierDecision, direct_count: i64, cfg: &Config) -> bool {
    d.target_tier == max_tier_of(cfg) && direct_count == 0
}

/// Mirrors `AdjustBoundariesForToolPairs`.
pub fn adjust_boundaries_for_tool_pairs(
    mut start: i64,
    mut end: i64,
    msgs: &[CoreMessage],
    max_scan: i64,
) -> (i64, i64) {
    let n = msgs.len() as i64;
    if start < 0 || end >= n || start > end {
        return (start, end);
    }
    let mut in_range = HashSet::new();
    for m in &msgs[start as usize..=end as usize] {
        if !m.tool_call_id.is_empty() && m.tool_name != COMPRESS_TOOL_NAME {
            in_range.insert(m.tool_call_id.as_str());
        }
    }
    if in_range.is_empty() {
        return (start, end);
    }
    let belongs =
        |m: &CoreMessage| !m.tool_call_id.is_empty() && in_range.contains(m.tool_call_id.as_str());
    let forward_limit = end.wrapping_add(max_scan).min(n - 1);
    let backward_limit = start.wrapping_sub(max_scan).max(0);
    let mut i = end + 1;
    while i <= forward_limit {
        if !belongs(&msgs[i as usize]) {
            break;
        }
        end = i;
        i += 1;
    }
    let mut i = start - 1;
    while i >= backward_limit {
        if !belongs(&msgs[i as usize]) {
            break;
        }
        start = i;
        i -= 1;
    }
    (start, end)
}

/// Mirrors `AdjustBoundariesForReasoningPairs`.
pub fn adjust_boundaries_for_reasoning_pairs(
    mut start: i64,
    mut end: i64,
    msgs: &[CoreMessage],
) -> (i64, i64) {
    let n = msgs.len() as i64;
    if start < 0 || end >= n || start > end {
        return (start, end);
    }
    let at = |i: i64| &msgs[i as usize];
    if at(end).content_type == CT_REASONING {
        let mut i = end + 1;
        while i < n && at(i).content_type == CT_REASONING {
            i += 1;
        }
        if i < n && is_assistant_act(at(i)) {
            while i < n && is_assistant_act(at(i)) {
                end = i;
                i += 1;
            }
        }
    }
    if is_assistant_act(at(start)) {
        let mut i = start - 1;
        while i >= 0 && at(i).content_type == CT_REASONING {
            start = i;
            i -= 1;
        }
    }
    (start, end)
}

/// Mirrors `ApplyPairBoundaryAdjustments`: both widenings, to a fixed point, at most twice.
pub fn apply_pair_boundary_adjustments(
    mut start: i64,
    mut end: i64,
    msgs: &[CoreMessage],
) -> (i64, i64) {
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

/// Mirrors `TurnGroup`.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct TurnGroup {
    #[serde(rename = "ReasoningIdx")]
    pub reasoning_idx: Option<Vec<i64>>,
    #[serde(rename = "ActIdx")]
    pub act_idx: Option<Vec<i64>>,
    #[serde(rename = "ResultIdx")]
    pub result_idx: Option<Vec<i64>>,
}

impl TurnGroup {
    fn all(&self) -> impl Iterator<Item = usize> + '_ {
        [&self.reasoning_idx, &self.act_idx, &self.result_idx]
            .into_iter()
            .flat_map(|v| super::types::sl(v).iter().map(|&i| i as usize))
    }
}

/// Mirrors `ComputeTurnGroups`.
pub fn compute_turn_groups(msgs: &[CoreMessage]) -> Option<Vec<TurnGroup>> {
    let mut groups = Vec::new();
    let mut i = 0;
    while i < msgs.len() {
        if msgs[i].content_type != CT_REASONING && !is_assistant_act(&msgs[i]) {
            i += 1;
            continue;
        }
        let (mut reasoning, mut acts, mut results) = (Vec::new(), Vec::new(), Vec::new());
        while i < msgs.len() && msgs[i].content_type == CT_REASONING {
            reasoning.push(i as i64);
            i += 1;
        }
        let mut call_ids = HashSet::new();
        while i < msgs.len() && is_assistant_act(&msgs[i]) {
            acts.push(i as i64);
            if !msgs[i].tool_call_id.is_empty() {
                call_ids.insert(msgs[i].tool_call_id.as_str());
            }
            i += 1;
        }
        while i < msgs.len()
            && msgs[i].content_type == CT_TOOL_RESULT
            && call_ids.contains(msgs[i].tool_call_id.as_str())
        {
            results.push(i as i64);
            i += 1;
        }
        if !reasoning.is_empty() || !acts.is_empty() {
            groups.push(TurnGroup {
                reasoning_idx: nil_if_empty(reasoning),
                act_idx: nil_if_empty(acts),
                result_idx: nil_if_empty(results),
            });
        }
    }
    nil_if_empty(groups)
}

/// Mirrors `WithdrawSplitTurns` on a Go `map[string]bool` (nil = `None`): the surviving set and
/// the ids withdrawn. An empty set is returned as given.
pub fn withdraw_split_turns(
    msgs: &[CoreMessage],
    folded: Option<&BTreeMap<String, bool>>,
) -> (Option<BTreeMap<String, bool>>, Option<Vec<String>>) {
    let Some(folded) = folded.filter(|f| !f.is_empty()) else {
        return (folded.cloned(), None);
    };
    let mut out = folded.clone();
    let withdrawn = withdraw_in(msgs, &mut out);
    (Some(out), withdrawn)
}

/// A Go `map[string]bool` used as a set: membership is a true value.
pub(crate) trait IdSet {
    fn has(&self, id: &str) -> bool;
    fn remove_id(&mut self, id: &str);
}

impl IdSet for BTreeMap<String, bool> {
    fn has(&self, id: &str) -> bool {
        self.get(id).copied().unwrap_or(false)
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

/// The core of `WithdrawSplitTurns`: removes split turns from `set`, returning their ids.
pub(crate) fn withdraw_in(msgs: &[CoreMessage], set: &mut impl IdSet) -> Option<Vec<String>> {
    let mut withdrawn = Vec::new();
    for g in super::types::sl(&compute_turn_groups(msgs)) {
        let reasoning = super::types::sl(&g.reasoning_idx);
        if reasoning.is_empty() {
            continue;
        }
        if !reasoning.iter().any(|&i| set.has(&msgs[i as usize].id)) {
            continue;
        }
        let call_visible = super::types::sl(&g.act_idx).iter().any(|&i| {
            let m = &msgs[i as usize];
            m.content_type == CT_TOOL_CALL && !set.has(&m.id)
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
    nil_if_empty(withdrawn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prune::render_summary_message;
    use crate::test_support::{asst, block, call, reasoning, refs_for, result, user};
    use crate::types::{CompressionBlock, default_config};

    fn ids(v: &[&str]) -> Option<Vec<String>> {
        Some(v.iter().map(|s| (*s).to_owned()).collect())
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
            (r.kind.as_str(), r.raw.as_str(), r.num),
            ("message", "m00005", 5)
        );
        let r = parse_boundary("b05").unwrap();
        assert_eq!((r.kind.as_str(), r.raw.as_str(), r.num), ("block", "b5", 5));
        let r = parse_boundary("5").unwrap();
        assert_eq!((r.kind.as_str(), r.raw.as_str()), ("block", "b5"));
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
        assert_eq!(r.kind, BOUNDARY_MESSAGE);
        assert_eq!(r.warnings, None);
        assert_eq!(r.nested_block_ids, None);
    }

    #[test]
    fn resolve_error_kinds() {
        let msgs = abcd();
        let mut st = refs_for(&msgs);

        let e = resolve_boundaries("zzz", "m00001", &msgs, &st).unwrap_err();
        assert_eq!(e.kind, NOT_FOUND_INVALID);
        assert_eq!(
            e.msg,
            "\"zzz\" is neither a message ref (mNNNNN) nor a block id (bN)"
        );
        assert_eq!(e.to_string(), e.msg);

        let e = resolve_boundaries("m00099", "m00001", &msgs, &st).unwrap_err();
        assert_eq!(e.kind, NOT_FOUND_UNKNOWN);
        assert_eq!(e.msg, "m00099 does not exist in this session");

        let e = resolve_boundaries("b9", "m00001", &msgs, &st).unwrap_err();
        assert_eq!(e.kind, NOT_FOUND_UNKNOWN);
        assert_eq!(e.msg, "block b9 does not exist in this session");

        st.message_refs
            .by_ref
            .insert("m00005".into(), "gone".into());
        st.blocks = Some(vec![block("b1", 1, true, &["gone"])]);
        let e = resolve_boundaries("m00005", "m00001", &msgs, &st).unwrap_err();
        assert_eq!(e.kind, NOT_FOUND_CONSUMED);
        assert_eq!(e.msg, "m00005 is already covered by an active block");
    }

    #[test]
    fn resolve_snaps_to_absorbing_block() {
        let b2 = CompressionBlock {
            direct_block_ids: ids(&["b1"]),
            ..block("b2", 2, true, &["a"])
        };
        let b1 = block("b1", 1, false, &["a"]);
        let msgs = vec![render_summary_message(&b2), user("x", "x")];
        let mut st = refs_for(&[user("a", ""), user("x", "")]);
        st.blocks = Some(vec![b1, b2]);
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
        let b1 = block("b1", 1, true, &["b"]);
        let msgs = vec![user("a", "x"), render_summary_message(&b1), user("c", "x")];
        let mut st = refs_for(&[user("a", ""), user("b", ""), user("c", "")]);
        st.blocks = Some(vec![b1]);
        let r = resolve_boundaries("m00001", "b1", &msgs, &st).unwrap();
        assert_eq!(r.kind, BOUNDARY_BLOCK);
        assert_eq!((r.start_index, r.end_index), (0, 1));
        assert_eq!(r.message_ids, ids(&["a"]));
        assert_eq!(r.nested_block_ids, ids(&["b1"]));
    }

    fn block_range(nested: &[&str]) -> ResolvedRange {
        ResolvedRange {
            kind: BOUNDARY_BLOCK.into(),
            nested_block_ids: ids(nested),
            ..ResolvedRange::default()
        }
    }

    #[test]
    fn decide_tier_cases() {
        let cfg = default_config(100_000);
        let st = CompressionState {
            blocks: Some(vec![
                block("b1", 1, true, &[]),
                block("b2", 2, true, &[]),
                block("b3", 3, true, &[]),
                block("b4", 1, false, &[]),
            ]),
            ..CompressionState::default()
        };

        let d = decide_tier(&ResolvedRange::default(), &st, &cfg);
        assert_eq!((d.target_tier, d.output_tier), (1, 1));
        assert_eq!((d.consumed_block_ids, d.surviving_block_ids), (None, None));

        let d = decide_tier(&block_range(&["b1", "b2"]), &st, &cfg);
        assert_eq!((d.target_tier, d.output_tier), (1, 2));
        assert_eq!(d.consumed_block_ids, ids(&["b1"]));
        assert_eq!(d.surviving_block_ids, ids(&["b2"]));

        let d = decide_tier(&block_range(&["b2"]), &st, &cfg);
        assert_eq!((d.target_tier, d.output_tier), (2, 3));

        let d = decide_tier(&block_range(&["b3"]), &st, &cfg);
        assert_eq!((d.target_tier, d.output_tier), (3, 3));

        let d = decide_tier(&block_range(&["b4", "b99"]), &st, &cfg);
        assert_eq!(d.target_tier, 1);
        assert_eq!(d.consumed_block_ids, None);

        let mut cfg0 = cfg.clone();
        cfg0.tiers.max_tier = 0;
        let d = decide_tier(&block_range(&["b3"]), &st, &cfg0);
        assert_eq!(d.output_tier, 3);

        let mut cfg2 = cfg.clone();
        cfg2.tiers.max_tier = 2;
        let d = decide_tier(&block_range(&["b2"]), &st, &cfg2);
        assert_eq!((d.target_tier, d.output_tier), (2, 2));
    }

    #[test]
    fn is_terminal_rewrite_cases() {
        let cfg = default_config(100_000);
        let t = |target| TierDecision {
            target_tier: target,
            ..TierDecision::default()
        };
        assert!(is_terminal_rewrite(&t(3), 0, &cfg));
        assert!(!is_terminal_rewrite(&t(3), 1, &cfg));
        assert!(!is_terminal_rewrite(&t(2), 0, &cfg));
        let mut cfg2 = cfg.clone();
        cfg2.tiers.max_tier = 2;
        assert!(is_terminal_rewrite(&t(2), 0, &cfg2));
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
        let g = compute_turn_groups(&msgs).unwrap();
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].reasoning_idx, Some(vec![1]));
        assert_eq!(g[0].act_idx, Some(vec![2]));
        assert_eq!(g[0].result_idx, Some(vec![3]));
        assert_eq!(
            g[1],
            TurnGroup {
                act_idx: Some(vec![4]),
                ..TurnGroup::default()
            }
        );

        let two = vec![
            call("ca", "A", "Bash", "{}"),
            call("cb", "B", "Bash", "{}"),
            result("ra", "A", "Bash", "o"),
            result("rb", "B", "Bash", "o"),
        ];
        let g = compute_turn_groups(&two).unwrap();
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].act_idx, Some(vec![0, 1]));
        assert_eq!(g[0].result_idx, Some(vec![2, 3]));

        let mismatch = vec![call("c", "X", "Bash", "{}"), result("r", "Y", "Bash", "o")];
        let g = compute_turn_groups(&mismatch).unwrap();
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].result_idx, None);

        assert_eq!(compute_turn_groups(&[user("u", "q")]), None);
    }

    fn set(v: &[&str]) -> BTreeMap<String, bool> {
        v.iter().map(|s| ((*s).to_owned(), true)).collect()
    }

    #[test]
    fn withdraw_split_turns_cases() {
        let msgs = vec![
            reasoning("r0"),
            call("c", "C", "Bash", "{}"),
            result("res", "C", "Bash", "o"),
        ];
        let (out, withdrawn) = withdraw_split_turns(&msgs, Some(&set(&["r0", "res"])));
        assert_eq!(out, Some(BTreeMap::new()));
        assert_eq!(withdrawn, ids(&["r0", "res"]));

        let all = set(&["r0", "c", "res"]);
        let (out, withdrawn) = withdraw_split_turns(&msgs, Some(&all));
        assert_eq!(out, Some(all));
        assert_eq!(withdrawn, None);

        let (_, withdrawn) = withdraw_split_turns(&msgs, Some(&set(&["res"])));
        assert_eq!(withdrawn, None);

        let text_act = vec![reasoning("r0"), asst("t", "hi")];
        let (_, withdrawn) = withdraw_split_turns(&text_act, Some(&set(&["r0"])));
        assert_eq!(withdrawn, None);

        assert_eq!(withdraw_split_turns(&msgs, None), (None, None));
        let empty = BTreeMap::new();
        assert_eq!(
            withdraw_split_turns(&msgs, Some(&empty)),
            (Some(BTreeMap::new()), None)
        );
    }
}
