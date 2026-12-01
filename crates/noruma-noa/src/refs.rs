//! Ports `refs.go`, `state.go` and `protected.go`: the message ref map, block ids, state
//! helpers and hard protection.

use std::collections::{BTreeMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;

use super::types::{
    ALWAYS_PROTECTED_TOOLS, BLOCKED_REF, CompressionBlock, CompressionState, Config, CoreMessage,
    MAX_REF_INDEX, MIN_REF_INDEX, MessageRefMap, NEVER_PRESERVE_RECENT_TOOLS, REF_WIDTH,
    SUMMARY_ID_PREFIX, copy_slice, sl,
};

static REF_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^m0*(\d{1,5})$").expect("static pattern"));
static BLOCK_ID_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^b0*(\d{1,9})$").expect("static pattern"));
static TIER_SUFFIX_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\(t\d+\)$").expect("static pattern"));

/// Mirrors `IndexToRef`: `mNNNNN`, or "" out of range.
pub fn index_to_ref(index: i64) -> String {
    if !(MIN_REF_INDEX..=MAX_REF_INDEX).contains(&index) {
        return String::new();
    }
    format!("m{index:0REF_WIDTH$}")
}

/// Mirrors `RefToIndex`.
pub fn ref_to_index(r: &str) -> Option<i64> {
    let lowered = r.trim().to_lowercase();
    let c = REF_PATTERN.captures(&lowered)?;
    match c.get(1)?.as_str().parse::<i64>() {
        Ok(n) if (MIN_REF_INDEX..=MAX_REF_INDEX).contains(&n) => Some(n),
        _ => None,
    }
}

/// Mirrors `HighestUsedIndex`.
pub fn highest_used_index(m: &MessageRefMap) -> i64 {
    let mut highest = 0;
    for r in m.by_raw.values() {
        if r == BLOCKED_REF {
            continue;
        }
        if let Some(i) = ref_to_index(r)
            && i > highest
        {
            highest = i;
        }
    }
    highest
}

/// A message predicate for [`AssignRefsOptions`].
pub type MessagePredicate<'a> = &'a dyn Fn(&CoreMessage) -> bool;

/// Mirrors `AssignRefsOptions`.
#[derive(Default)]
pub struct AssignRefsOptions<'a> {
    pub existing: MessageRefMap,
    pub next_index: i64,
    pub is_protected: Option<MessagePredicate<'a>>,
    pub should_skip: Option<MessagePredicate<'a>>,
}

/// Mirrors `AssignRefsResult`.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct AssignRefsResult {
    #[serde(rename = "Map")]
    pub map: MessageRefMap,
    #[serde(rename = "NextIndex")]
    pub next_index: i64,
    #[serde(rename = "NewlyAssigned")]
    pub newly_assigned: i64,
}

/// Mirrors `AssignRefs`: a ref, once assigned, is never reassigned.
pub fn assign_refs(messages: &[CoreMessage], opts: AssignRefsOptions<'_>) -> AssignRefsResult {
    let mut out = opts.existing;
    let mut cursor = opts.next_index.max(MIN_REF_INDEX);
    let mut assigned = 0;
    for m in messages {
        if m.id.is_empty() {
            continue;
        }
        if opts.should_skip.is_some_and(|f| f(m)) {
            continue;
        }
        if out.by_raw.contains_key(&m.id) {
            continue;
        }
        if opts.is_protected.is_some_and(|f| f(m)) {
            out.by_raw.insert(m.id.clone(), BLOCKED_REF.to_owned());
            continue;
        }
        let Some((r, idx)) = allocate_free_ref(&out, cursor) else {
            break;
        };
        cursor = idx + 1;
        out.by_raw.insert(m.id.clone(), r.clone());
        out.by_ref.insert(r, m.id.clone());
        assigned += 1;
    }
    AssignRefsResult {
        map: out,
        next_index: cursor,
        newly_assigned: assigned,
    }
}

fn allocate_free_ref(m: &MessageRefMap, start: i64) -> Option<(String, i64)> {
    for i in start.max(MIN_REF_INDEX)..=MAX_REF_INDEX {
        let r = index_to_ref(i);
        if !m.by_ref.contains_key(&r) {
            return Some((r, i));
        }
    }
    None
}

/// Mirrors `RefForRaw`.
pub fn ref_for_raw<'a>(m: &'a MessageRefMap, raw_id: &str) -> Option<&'a str> {
    m.by_raw.get(raw_id).map(String::as_str)
}

/// Mirrors `RawForRef`.
pub fn raw_for_ref<'a>(m: &'a MessageRefMap, r: &str) -> Option<&'a str> {
    m.by_ref.get(r).map(String::as_str)
}

/// Mirrors `ParseBlockID`: "b5", "b005", "5", "b5(T2)" → "b5".
pub fn parse_block_id(s: &str) -> Option<String> {
    let lowered = s.trim().to_lowercase();
    let s = TIER_SUFFIX_PATTERN.replace_all(&lowered, "");
    if let Some(c) = BLOCK_ID_PATTERN.captures(&s) {
        return match c.get(1)?.as_str().parse::<i64>() {
            Ok(n) if n >= 1 => Some(format!("b{n}")),
            _ => None,
        };
    }
    match s.parse::<i64>() {
        Ok(n) if n >= 1 => Some(format!("b{n}")),
        _ => None,
    }
}

/// Mirrors `AllocateBlockID`.
pub fn allocate_block_id(s: &mut CompressionState) -> String {
    let id = s.next_block_id.max(1);
    s.next_block_id = id.wrapping_add(1);
    format!("b{id}")
}

/// Mirrors `SummaryMessageID`.
pub fn summary_message_id(block_id: &str) -> String {
    format!("{SUMMARY_ID_PREFIX}{block_id}")
}

/// Mirrors `BlockIDFromSummaryID`.
pub fn block_id_from_summary_id(s: &str) -> Option<&str> {
    s.strip_prefix(SUMMARY_ID_PREFIX)
}

/// Mirrors `FindBlock`.
pub fn find_block<'a>(s: &'a CompressionState, block_id: &str) -> Option<&'a CompressionBlock> {
    s.blocks().iter().find(|b| b.block_id == block_id)
}

/// Mirrors `FindBlock` for mutation.
pub fn find_block_mut<'a>(
    s: &'a mut CompressionState,
    block_id: &str,
) -> Option<&'a mut CompressionBlock> {
    s.blocks
        .as_mut()?
        .iter_mut()
        .find(|b| b.block_id == block_id)
}

/// Mirrors `ActiveBlocks` (never nil).
pub fn active_blocks(s: &CompressionState) -> Vec<CompressionBlock> {
    s.blocks().iter().filter(|b| b.active).cloned().collect()
}

/// Mirrors `CoveredMessageIDs`.
pub fn covered_message_ids(s: &CompressionState) -> BTreeMap<String, bool> {
    let mut covered = BTreeMap::new();
    for b in s.blocks().iter().filter(|b| b.active) {
        for id in b.effective() {
            covered.insert(id.clone(), true);
        }
    }
    covered
}

/// The covered set as borrowed ids, for lookups.
pub(crate) fn covered_set(s: &CompressionState) -> HashSet<&str> {
    s.blocks()
        .iter()
        .filter(|b| b.active)
        .flat_map(|b| b.effective().iter().map(String::as_str))
        .collect()
}

/// Mirrors `CloneState`: blocks become a non-nil slice, their empty id lists nil.
pub fn clone_state(s: &CompressionState) -> CompressionState {
    let mut out = s.clone();
    out.blocks = Some(
        s.blocks()
            .iter()
            .map(|b| CompressionBlock {
                direct_message_ids: copy_slice(&b.direct_message_ids),
                effective_message_ids: copy_slice(&b.effective_message_ids),
                direct_block_ids: copy_slice(&b.direct_block_ids),
                ..b.clone()
            })
            .collect(),
    );
    out
}

/// Mirrors `ensureMaps` (maps are never nil in the port; only the block counter needs it).
pub(crate) fn ensure_maps(s: &mut CompressionState) {
    if s.next_block_id < 1 {
        s.next_block_id = 1;
    }
}

/// Mirrors `IsMessageProtected`: hard protection.
pub fn is_message_protected(m: &CoreMessage, cfg: &Config) -> bool {
    if m.tool_name.is_empty() {
        return false;
    }
    if ALWAYS_PROTECTED_TOOLS.contains(&m.tool_name.as_str()) {
        return true;
    }
    if sl(&cfg.protected_tools)
        .iter()
        .any(|p| match_tool_pattern(p, &m.tool_name))
    {
        return true;
    }
    cfg.is_tool_protected
        .as_ref()
        .is_some_and(|f| f(&m.tool_name))
}

/// Mirrors `MatchToolPattern`: exact (case-insensitive) or a trailing `*` prefix.
pub fn match_tool_pattern(pattern: &str, tool_name: &str) -> bool {
    if pattern.is_empty() || tool_name.is_empty() {
        return false;
    }
    let (p, n) = (pattern.to_lowercase(), tool_name.to_lowercase());
    match p.strip_suffix('*') {
        Some(prefix) => n.starts_with(prefix),
        None => p == n,
    }
}

/// Mirrors `IsNeverPreserveRecentTool`.
pub fn is_never_preserve_recent_tool(m: &CoreMessage) -> bool {
    if m.tool_name.is_empty() {
        return false;
    }
    NEVER_PRESERVE_RECENT_TOOLS
        .iter()
        .any(|n| m.tool_name.eq_ignore_ascii_case(n))
}

/// Mirrors `collectProtectedToolCallIDs`.
pub(crate) fn collect_protected_tool_call_ids<'a>(
    messages: &'a [CoreMessage],
    cfg: &Config,
) -> HashSet<&'a str> {
    messages
        .iter()
        .filter(|m| !m.tool_call_id.is_empty() && is_message_protected(m, cfg))
        .map(|m| m.tool_call_id.as_str())
        .collect()
}

/// Mirrors `isMessageProtectedWithPairing`.
pub(crate) fn is_message_protected_with_pairing(
    m: &CoreMessage,
    cfg: &Config,
    protected_call_ids: &HashSet<&str>,
) -> bool {
    is_message_protected(m, cfg)
        || (!m.tool_call_id.is_empty() && protected_call_ids.contains(m.tool_call_id.as_str()))
}

/// Mirrors `strconv.Atoi` with its value on error: 0 on a syntax error, the clamped bound on a
/// range error (`n, _ := strconv.Atoi(...)`).
pub(crate) fn atoi_lossy(s: &str) -> i64 {
    use std::num::IntErrorKind;
    match s.parse::<i64>() {
        Ok(n) => n,
        Err(e) if matches!(e.kind(), IntErrorKind::PosOverflow) => i64::MAX,
        Err(e) if matches!(e.kind(), IntErrorKind::NegOverflow) => i64::MIN,
        Err(_) => 0,
    }
}
