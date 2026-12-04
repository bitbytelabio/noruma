//! Message ref map, block IDs, state lookups, and hard protection rules.

use std::collections::{BTreeSet, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use super::types::{
    ALWAYS_PROTECTED_TOOLS, BLOCKED_REF, CompressionBlock, CompressionState, Config, CoreMessage,
    MAX_REF_INDEX, MIN_REF_INDEX, MessageRefMap, NEVER_PRESERVE_RECENT_TOOLS, REF_WIDTH,
    SUMMARY_ID_PREFIX, de_null_default,
};

static REF_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^m0*(\d{1,5})$").expect("static pattern"));
static BLOCK_ID_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^b0*(\d{1,9})$").expect("static pattern"));
static TIER_SUFFIX_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\(t\d+\)$").expect("static pattern"));

/// Formats `index` as `mNNNNN`, or returns `""` when out of `[MIN_REF_INDEX, MAX_REF_INDEX]`.
#[must_use]
pub fn index_to_ref(index: usize) -> String {
    if !(MIN_REF_INDEX..=MAX_REF_INDEX).contains(&index) {
        return String::new();
    }
    format!("m{index:0REF_WIDTH$}")
}

/// Parses a message ref (`m00042`, `M42`, ` m1 `) into its 1-based index.
#[must_use]
pub fn ref_to_index(r: &str) -> Option<usize> {
    let lowered = r.trim().to_ascii_lowercase();
    let c = REF_PATTERN.captures(&lowered)?;
    match c.get(1)?.as_str().parse::<usize>() {
        Ok(n) if (MIN_REF_INDEX..=MAX_REF_INDEX).contains(&n) => Some(n),
        _ => None,
    }
}

/// Returns the highest valid ref index currently assigned in `m` (0 when none).
#[must_use]
pub fn highest_used_index(m: &MessageRefMap) -> usize {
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

/// Options controlling [`assign_refs`].
#[derive(Default)]
pub struct AssignRefsOptions<'a> {
    pub existing: MessageRefMap,
    pub next_index: usize,
    pub is_protected: Option<MessagePredicate<'a>>,
    pub should_skip: Option<MessagePredicate<'a>>,
}

/// Output of [`assign_refs`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AssignRefsResult {
    #[serde(alias = "Map", deserialize_with = "de_null_default")]
    pub map: MessageRefMap,
    #[serde(alias = "NextIndex", deserialize_with = "de_null_default")]
    pub next_index: usize,
    #[serde(alias = "NewlyAssigned", deserialize_with = "de_null_default")]
    pub newly_assigned: usize,
}

/// Assigns stable `mNNNNN` refs to unseen messages; once assigned, a ref is never reassigned.
#[must_use]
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

fn allocate_free_ref(m: &MessageRefMap, start: usize) -> Option<(String, usize)> {
    for i in start.max(MIN_REF_INDEX)..=MAX_REF_INDEX {
        let r = index_to_ref(i);
        if !m.by_ref.contains_key(&r) {
            return Some((r, i));
        }
    }
    None
}

/// Looks up the assigned ref (`mNNNNN` or `BLOCKED`) for a raw message ID.
#[must_use]
pub fn ref_for_raw<'a>(m: &'a MessageRefMap, raw_id: &str) -> Option<&'a str> {
    m.by_raw.get(raw_id).map(String::as_str)
}

/// Looks up the raw message ID for a `mNNNNN` ref.
#[must_use]
pub fn raw_for_ref<'a>(m: &'a MessageRefMap, r: &str) -> Option<&'a str> {
    m.by_ref.get(r).map(String::as_str)
}

/// Normalizes block ID forms (`"b5"`, `"b005"`, `"5"`, `"b5(T2)"`) into `"b5"`.
#[must_use]
pub fn parse_block_id(s: &str) -> Option<String> {
    let lowered = s.trim().to_ascii_lowercase();
    let s = TIER_SUFFIX_PATTERN.replace_all(&lowered, "");
    if let Some(c) = BLOCK_ID_PATTERN.captures(&s) {
        return match c.get(1)?.as_str().parse::<u64>() {
            Ok(n) if n >= 1 => Some(format!("b{n}")),
            _ => None,
        };
    }
    match s.parse::<u64>() {
        Ok(n) if n >= 1 => Some(format!("b{n}")),
        _ => None,
    }
}

/// Allocates the next monotonic `bN` block ID and advances `s.next_block_id`.
pub fn allocate_block_id(s: &mut CompressionState) -> String {
    let id = s.next_block_id.max(1);
    s.next_block_id = id.wrapping_add(1);
    format!("b{id}")
}

/// Returns the synthetic summary message ID for `block_id` (`noa_summary_<block_id>`).
#[must_use]
pub fn summary_message_id(block_id: &str) -> String {
    format!("{SUMMARY_ID_PREFIX}{block_id}")
}

/// Extracts the block ID from a summary message ID, if it carries [`SUMMARY_ID_PREFIX`].
#[must_use]
pub fn block_id_from_summary_id(s: &str) -> Option<&str> {
    s.strip_prefix(SUMMARY_ID_PREFIX)
}

/// Finds a block by ID in `s`.
#[must_use]
pub fn find_block<'a>(s: &'a CompressionState, block_id: &str) -> Option<&'a CompressionBlock> {
    s.blocks.iter().find(|b| b.block_id == block_id)
}

/// Finds a mutable block by ID in `s`.
pub fn find_block_mut<'a>(
    s: &'a mut CompressionState,
    block_id: &str,
) -> Option<&'a mut CompressionBlock> {
    s.blocks.iter_mut().find(|b| b.block_id == block_id)
}

/// Returns clones of all active blocks in `s`.
#[must_use]
pub fn active_blocks(s: &CompressionState) -> Vec<CompressionBlock> {
    s.blocks.iter().filter(|b| b.active).cloned().collect()
}

/// Returns the set of raw message IDs covered by any active block in `s`.
#[must_use]
pub fn covered_message_ids(s: &CompressionState) -> BTreeSet<String> {
    s.blocks
        .iter()
        .filter(|b| b.active)
        .flat_map(|b| b.effective_message_ids.iter().cloned())
        .collect()
}

/// Returns the covered message IDs as borrowed `&str`s for read-only lookups.
pub(crate) fn covered_set(s: &CompressionState) -> HashSet<&str> {
    s.blocks
        .iter()
        .filter(|b| b.active)
        .flat_map(|b| b.effective_message_ids.iter().map(String::as_str))
        .collect()
}

/// Ensures the block ID counter is initialized to at least `1`.
pub(crate) fn ensure_maps(s: &mut CompressionState) {
    if s.next_block_id < 1 {
        s.next_block_id = 1;
    }
}

/// Returns `true` when `m` is hard-protected from compression.
#[must_use]
pub fn is_message_protected(m: &CoreMessage, cfg: &Config) -> bool {
    if m.tool_name.is_empty() {
        return false;
    }
    if ALWAYS_PROTECTED_TOOLS.contains(&m.tool_name.as_str()) {
        return true;
    }
    if cfg
        .protected_tools
        .iter()
        .any(|p| match_tool_pattern(p, &m.tool_name))
    {
        return true;
    }
    cfg.is_tool_protected
        .as_ref()
        .is_some_and(|f| f(&m.tool_name))
}

/// Matches a tool name against a case-insensitive exact pattern or trailing `*` prefix.
#[must_use]
pub fn match_tool_pattern(pattern: &str, tool_name: &str) -> bool {
    if pattern.is_empty() || tool_name.is_empty() {
        return false;
    }
    if pattern.is_ascii() && tool_name.is_ascii() {
        return match pattern.strip_suffix('*') {
            Some(prefix) => tool_name
                .get(..prefix.len())
                .is_some_and(|head| head.eq_ignore_ascii_case(prefix)),
            None => tool_name.eq_ignore_ascii_case(pattern),
        };
    }
    let (p, n) = (pattern.to_lowercase(), tool_name.to_lowercase());
    match p.strip_suffix('*') {
        Some(prefix) => n.starts_with(prefix),
        None => p == n,
    }
}

/// Returns `true` when `m`'s tool should never be preserved in the recent tail zone.
#[must_use]
pub fn is_never_preserve_recent_tool(m: &CoreMessage) -> bool {
    if m.tool_name.is_empty() {
        return false;
    }
    NEVER_PRESERVE_RECENT_TOOLS
        .iter()
        .any(|n| m.tool_name.eq_ignore_ascii_case(n))
}

/// Collects `tool_call_id`s belonging to any hard-protected message in `messages`.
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

/// Returns `true` if `m` is hard-protected directly or paired with a hard-protected call ID.
pub(crate) fn is_message_protected_with_pairing(
    m: &CoreMessage,
    cfg: &Config,
    protected_call_ids: &HashSet<&str>,
) -> bool {
    is_message_protected(m, cfg)
        || (!m.tool_call_id.is_empty() && protected_call_ids.contains(m.tool_call_id.as_str()))
}

/// Lossy decimal integer parse: `0` on syntax error, saturated bound on overflow.
pub(crate) fn atoi_lossy(s: &str) -> i64 {
    use std::num::IntErrorKind;
    match s.parse::<i64>() {
        Ok(n) => n,
        Err(e) if matches!(e.kind(), IntErrorKind::PosOverflow) => i64::MAX,
        Err(e) if matches!(e.kind(), IntErrorKind::NegOverflow) => i64::MIN,
        Err(_) => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NoaContentType, NoaRole};

    fn msg(id: &str) -> CoreMessage {
        CoreMessage {
            id: id.into(),
            role: NoaRole::User,
            content_type: NoaContentType::Text,
            text: "x".into(),
            ..CoreMessage::default()
        }
    }

    fn tool_msg(tool: &str) -> CoreMessage {
        CoreMessage {
            tool_name: tool.into(),
            ..msg("t")
        }
    }

    #[test]
    fn index_to_ref_bounds() {
        assert_eq!(index_to_ref(0), "");
        assert_eq!(index_to_ref(100_000), "");
        assert_eq!(index_to_ref(1), "m00001");
        assert_eq!(index_to_ref(99_999), "m99999");
    }

    #[test]
    fn ref_to_index_lenient() {
        assert_eq!(ref_to_index("M00042"), Some(42));
        assert_eq!(ref_to_index(" m1 "), Some(1));
        for bad in ["m00000", "m100000", "m123456", "x1", "m", ""] {
            assert_eq!(ref_to_index(bad), None, "{bad}");
        }
    }

    #[test]
    fn parse_block_id_forms() {
        for ok in ["b5", "B005", "5", "b5(T2)", "b5(t2)", " b5 "] {
            assert_eq!(parse_block_id(ok).as_deref(), Some("b5"), "{ok}");
        }
        for bad in ["0", "b0", "", "-3", "b1234567890", "x5"] {
            assert_eq!(parse_block_id(bad), None, "{bad}");
        }
    }

    #[test]
    fn assign_refs_semantics() {
        let msgs = vec![msg("a"), msg(""), msg("b"), msg("a"), msg("p"), msg("s")];
        let protect = |m: &CoreMessage| m.id == "p";
        let skip = |m: &CoreMessage| m.id == "s";
        let res = assign_refs(
            &msgs,
            AssignRefsOptions {
                is_protected: Some(&protect),
                should_skip: Some(&skip),
                ..AssignRefsOptions::default()
            },
        );
        assert_eq!(res.newly_assigned, 2);
        assert_eq!(res.next_index, 3);
        assert_eq!(ref_for_raw(&res.map, "a"), Some("m00001"));
        assert_eq!(ref_for_raw(&res.map, "b"), Some("m00002"));
        assert_eq!(ref_for_raw(&res.map, "p"), Some(BLOCKED_REF));
        assert_eq!(raw_for_ref(&res.map, BLOCKED_REF), None);
        assert_eq!(ref_for_raw(&res.map, "s"), None);
        assert_eq!(ref_for_raw(&res.map, ""), None);
        assert_eq!(res.map.by_ref.len(), 2);

        // Existing mappings are kept; a second pass assigns nothing.
        let again = assign_refs(
            &msgs,
            AssignRefsOptions {
                existing: res.map.clone(),
                next_index: res.next_index,
                is_protected: Some(&protect),
                should_skip: Some(&skip),
            },
        );
        assert_eq!(again.newly_assigned, 0);
        assert_eq!(again.map, res.map);
    }

    #[test]
    fn assign_refs_preloaded_and_stale() {
        let mut existing = MessageRefMap::default();
        existing.by_ref.insert("m00001".into(), "a".into());
        existing.by_raw.insert("a".into(), "m00001".into());
        let res = assign_refs(
            &[msg("a"), msg("b")],
            AssignRefsOptions {
                existing,
                next_index: 0,
                ..AssignRefsOptions::default()
            },
        );
        assert_eq!(ref_for_raw(&res.map, "b"), Some("m00002"));
        assert_eq!(res.newly_assigned, 1);
        assert_eq!(res.next_index, 3);

        let mut existing = MessageRefMap::default();
        existing.by_ref.insert("m00003".into(), "gone".into());
        let res = assign_refs(
            &[msg("a"), msg("b"), msg("c")],
            AssignRefsOptions {
                existing,
                next_index: 2,
                ..AssignRefsOptions::default()
            },
        );
        assert_eq!(ref_for_raw(&res.map, "a"), Some("m00002"));
        assert_eq!(ref_for_raw(&res.map, "b"), Some("m00004"));
        assert_eq!(ref_for_raw(&res.map, "c"), Some("m00005"));
        assert_eq!(res.next_index, 6);
    }

    #[test]
    fn highest_used_and_block_alloc() {
        let mut m = MessageRefMap::default();
        m.by_raw.insert("p".into(), BLOCKED_REF.into());
        m.by_raw.insert("j".into(), "junk".into());
        m.by_raw.insert("a".into(), "m00004".into());
        m.by_raw.insert("b".into(), "m00002".into());
        assert_eq!(highest_used_index(&m), 4);
        assert_eq!(highest_used_index(&MessageRefMap::default()), 0);

        let mut s = CompressionState::default();
        assert_eq!(allocate_block_id(&mut s), "b1");
        assert_eq!(s.next_block_id, 2);
        s.next_block_id = 5;
        assert_eq!(allocate_block_id(&mut s), "b5");
        assert_eq!(s.next_block_id, 6);
    }

    #[test]
    fn summary_ids() {
        assert_eq!(summary_message_id("b3"), "noa_summary_b3");
        assert_eq!(block_id_from_summary_id("noa_summary_b3"), Some("b3"));
        assert_eq!(block_id_from_summary_id("b3"), None);
    }

    #[test]
    fn block_queries_and_covered_ids() {
        let s = CompressionState {
            blocks: vec![
                CompressionBlock {
                    block_id: "b1".into(),
                    active: true,
                    effective_message_ids: vec!["a".into(), "b".into()],
                    ..CompressionBlock::default()
                },
                CompressionBlock {
                    block_id: "b2".into(),
                    active: false,
                    direct_message_ids: vec!["a".into()],
                    effective_message_ids: vec!["c".into()],
                    ..CompressionBlock::default()
                },
            ],
            ..CompressionState::default()
        };

        let covered = covered_message_ids(&s);
        assert_eq!(
            covered.iter().map(String::as_str).collect::<Vec<_>>(),
            ["a", "b"]
        );
        assert_eq!(active_blocks(&s).len(), 1);
        assert_eq!(find_block(&s, "b2").map(|b| b.active), Some(false));
        assert!(find_block(&s, "b9").is_none());
    }

    #[test]
    fn match_tool_pattern_cases() {
        assert!(match_tool_pattern("mcp__*", "MCP__x"));
        assert!(match_tool_pattern("*", "Any"));
        assert!(!match_tool_pattern("", "x"));
        assert!(!match_tool_pattern("x", ""));
        assert!(!match_tool_pattern("Bash", "bashful"));
        assert!(match_tool_pattern("Bash*", "bash"));
        assert!(match_tool_pattern("bash", "BASH"));
    }

    #[test]
    fn is_message_protected_cases() {
        let mut cfg = Config::new(200_000);
        assert!(!is_message_protected(&msg("a"), &cfg));
        assert!(is_message_protected(&tool_msg("Compress"), &cfg));
        assert!(!is_message_protected(&tool_msg("MCP__a"), &cfg));
        cfg.protected_tools = vec!["mcp__*".into()];
        assert!(is_message_protected(&tool_msg("MCP__a"), &cfg));
        assert!(!is_message_protected(&tool_msg("Bash"), &cfg));
    }

    #[test]
    fn protected_pairing() {
        let cfg = Config::new(200_000);
        let call = CoreMessage {
            tool_call_id: "c1".into(),
            ..tool_msg("Compress")
        };
        let result = CoreMessage {
            tool_call_id: "c1".into(),
            ..msg("r")
        };
        let msgs = [call, result.clone()];
        let ids = collect_protected_tool_call_ids(&msgs, &cfg);
        assert!(ids.contains("c1"));
        assert!(!is_message_protected(&result, &cfg));
        assert!(is_message_protected_with_pairing(&result, &cfg, &ids));
    }

    #[test]
    fn is_never_preserve_recent_tool_cases() {
        assert!(is_never_preserve_recent_tool(&tool_msg("read")));
        assert!(is_never_preserve_recent_tool(&tool_msg("BASH")));
        assert!(!is_never_preserve_recent_tool(&tool_msg("Edit")));
        assert!(!is_never_preserve_recent_tool(&tool_msg("")));
    }

    #[test]
    fn atoi_lossy_cases() {
        assert_eq!(atoi_lossy("12"), 12);
        assert_eq!(atoi_lossy("x"), 0);
        assert_eq!(atoi_lossy("99999999999999999999"), i64::MAX);
        assert_eq!(atoi_lossy("-99999999999999999999"), i64::MIN);
    }

    #[test]
    fn assign_refs_result_serde_snake_and_legacy() {
        let res = AssignRefsResult {
            map: MessageRefMap {
                by_raw: [("a".into(), "m00001".into())].into(),
                by_ref: [("m00001".into(), "a".into())].into(),
            },
            next_index: 2,
            newly_assigned: 1,
        };
        let json = serde_json::to_string(&res).unwrap();
        assert!(json.contains("\"next_index\":2"), "{json}");
        assert_eq!(
            serde_json::from_str::<AssignRefsResult>(&json).unwrap(),
            res
        );

        let legacy = r#"{"Map":{"ByRaw":{"a":"m00001"},"ByRef":{"m00001":"a"}},"NextIndex":2,"NewlyAssigned":1}"#;
        assert_eq!(
            serde_json::from_str::<AssignRefsResult>(legacy).unwrap(),
            res
        );
    }
}
