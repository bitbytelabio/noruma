//! Soft protected tail zone and compressible-range recommendation builder.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::prune::is_rendered_summary_message;
use super::refs::{
    active_blocks, collect_protected_tool_call_ids, covered_set, is_message_protected_with_pairing,
    is_never_preserve_recent_tool, ref_to_index,
};
use super::tokenize::{count_message_tokens, default_count_tokens};
use super::types::{
    BLOCKED_REF, BlockSpan, CompressionState, Config, CoreMessage, NoaRole, ProtectedRange,
    RangeInfo, SUMMARY_HEADER, TokenCountFn, VIABLE_RANGE_MIN_TOKENS, de_null_default,
    round_pct_u8,
};

/// Computes the set of message refs in the soft protected zone (tail messages, recent token
/// budget, and the most recent user message).
#[must_use]
pub fn compute_protected_refs(
    msgs: &[CoreMessage],
    state: &CompressionState,
    cfg: &Config,
) -> BTreeSet<String> {
    let covered = covered_set(state);
    struct Visible<'a> {
        r: &'a str,
        tokens: u64,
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
            is_user: m.role == NoaRole::User,
        });
    }
    let mut out = BTreeSet::new();
    if cfg.preserve_recent_messages > 0 {
        let from = visible.len().saturating_sub(cfg.preserve_recent_messages);
        for v in &visible[from..] {
            out.insert(v.r.to_owned());
        }
    }
    if cfg.preserve_recent_tokens > 0 {
        let mut acc = 0u64;
        for v in visible.iter().rev() {
            if acc >= cfg.preserve_recent_tokens {
                break;
            }
            out.insert(v.r.to_owned());
            acc = acc.saturating_add(v.tokens);
        }
    }
    if cfg.preserve_recent_messages > 0
        && let Some(v) = visible.iter().rev().find(|v| v.is_user)
    {
        out.insert(v.r.to_owned());
    }
    out
}

/// Compressible and hard-protected range recommendations for a single turn.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Recommendation {
    #[serde(alias = "CompressibleRanges", deserialize_with = "de_null_default")]
    pub compressible_ranges: Vec<RangeInfo>,
    #[serde(alias = "ProtectedRanges", deserialize_with = "de_null_default")]
    pub protected_ranges: Vec<ProtectedRange>,
    #[serde(alias = "NothingToCompress", deserialize_with = "de_null_default")]
    pub nothing_to_compress: bool,
}

struct Scanned<'a> {
    r: &'a str,
    tokens: u64,
    chars: usize,
    is_tool: bool,
    is_user: bool,
    gap_before: bool,
}

/// Scans `msgs` into contiguous compressible runs and hard-protected runs.
#[must_use]
pub fn build_compressible_ranges(
    msgs: &[CoreMessage],
    state: &CompressionState,
    cfg: &Config,
    protected_refs: &BTreeSet<String>,
    count: Option<&TokenCountFn>,
) -> (Vec<RangeInfo>, Vec<ProtectedRange>) {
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
            p.end_ref.clone_from(r);
            p.count += 1;
            p.tokens = p.tokens.saturating_add(tk);
            if !m.tool_name.is_empty() && !p.tools.contains(&m.tool_name) {
                p.tools.push(m.tool_name.clone());
            }
        } else if protected_refs.contains(r.as_str()) {
            gap = true;
            runs.extend(cur.take());
        } else {
            runs.extend(cur.take());
            compressible.push(Scanned {
                r: r.as_str(),
                tokens: count_message_tokens(m, count),
                chars: m.text.chars().count(),
                is_tool: m.content_type.is_tool(),
                is_user: m.role == NoaRole::User,
                gap_before: gap,
            });
            gap = false;
        }
    }
    runs.extend(cur.take());
    (group_compressible(compressible), runs)
}

fn group_compressible(items: Vec<Scanned<'_>>) -> Vec<RangeInfo> {
    let mut out = Vec::new();
    let mut cur: Option<RangeInfo> = None;
    let mut tool_count = 0usize;
    let flush = |cur: &mut Option<RangeInfo>, tool_count: &mut usize, out: &mut Vec<RangeInfo>| {
        if let Some(mut c) = cur.take() {
            if c.count > 0 {
                c.tool_pct = round_pct_u8(*tool_count as f64 * 100.0 / c.count as f64);
                c.text_pct = 100u8.saturating_sub(c.tool_pct);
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
            start_ref: it.r.to_owned(),
            end_ref: String::new(),
            ..RangeInfo::default()
        });
        c.end_ref.clear();
        c.end_ref.push_str(it.r);
        c.count += 1;
        c.tokens = c.tokens.saturating_add(it.tokens);
        c.chars = c.chars.saturating_add(it.chars);
        if it.is_tool {
            tool_count += 1;
        }
        if it.is_user {
            c.user_msgs += 1;
        }
    }
    flush(&mut cur, &mut tool_count, &mut out);
    out
}

/// Merges adjacent ranges until each reaches at least `min_chars` characters.
#[must_use]
pub fn merge_ranges_to_threshold(ranges: &[RangeInfo], min_chars: usize) -> Vec<RangeInfo> {
    if min_chars == 0 || ranges.is_empty() {
        return ranges.to_vec();
    }
    let mut out = Vec::new();
    let mut cur: Option<RangeInfo> = None;
    let (mut weighted, mut total) = (0usize, 0usize);
    let flush = |cur: &mut Option<RangeInfo>,
                 weighted: &mut usize,
                 total: &mut usize,
                 out: &mut Vec<RangeInfo>| {
        if let Some(mut c) = cur.take() {
            if *total > 0 {
                c.tool_pct = round_pct_u8(*weighted as f64 / *total as f64);
                c.text_pct = 100u8.saturating_sub(c.tool_pct);
            }
            out.push(c);
            (*weighted, *total) = (0, 0);
        }
    };
    for r in ranges {
        match &mut cur {
            None => {
                cur = Some(r.clone());
                weighted = usize::from(r.tool_pct).saturating_mul(r.count);
                total = r.count;
            }
            Some(c) => {
                c.end_ref.clone_from(&r.end_ref);
                c.count = c.count.saturating_add(r.count);
                c.tokens = c.tokens.saturating_add(r.tokens);
                c.chars = c.chars.saturating_add(r.chars);
                c.user_msgs = c.user_msgs.saturating_add(r.user_msgs);
                weighted = weighted.saturating_add(usize::from(r.tool_pct).saturating_mul(r.count));
                total = total.saturating_add(r.count);
            }
        }
        if cur.as_ref().is_some_and(|c| c.chars >= min_chars) {
            flush(&mut cur, &mut weighted, &mut total, &mut out);
        }
    }
    flush(&mut cur, &mut weighted, &mut total, &mut out);
    out
}

/// Filters `ranges` to those meeting [`VIABLE_RANGE_MIN_TOKENS`].
#[must_use]
pub fn viable_ranges(ranges: &[RangeInfo]) -> Vec<RangeInfo> {
    ranges
        .iter()
        .filter(|r| r.tokens >= VIABLE_RANGE_MIN_TOKENS)
        .cloned()
        .collect()
}

/// Builds the full compressible/protected range recommendation for a turn.
#[must_use]
pub fn build_recommendation(
    msgs: &[CoreMessage],
    state: &CompressionState,
    cfg: &Config,
    count: Option<&TokenCountFn>,
) -> Recommendation {
    let protected = compute_protected_refs(msgs, state, cfg);
    let (ranges, runs) = build_compressible_ranges(msgs, state, cfg, &protected, count);
    let merged = merge_ranges_to_threshold(&ranges, cfg.compress.min_compress_range);
    let viable = viable_ranges(&merged);
    Recommendation {
        nothing_to_compress: viable.is_empty(),
        compressible_ranges: viable,
        protected_ranges: runs,
    }
}

/// Returns active block spans ordered by start ref index.
#[must_use]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prune::render_summary_message;
    use crate::test_support::{asst, block, call, refs_for, result, user};
    use crate::types::{CompressionBlock, Tier};

    fn cfg(msgs: usize, tokens: u64) -> Config {
        let mut c = Config::new(200_000);
        c.preserve_recent_messages = msgs;
        c.preserve_recent_tokens = tokens;
        c
    }

    fn keys(m: &BTreeSet<String>) -> Vec<&str> {
        m.iter().map(String::as_str).collect()
    }

    #[test]
    fn protected_refs_tail() {
        let msgs = vec![
            user("u", "q"),
            asst("a2", "x"),
            asst("a3", "x"),
            asst("a4", "x"),
            asst("a5", "x"),
        ];
        let st = refs_for(&msgs);
        let p = compute_protected_refs(&msgs, &st, &cfg(2, 0));
        assert_eq!(keys(&p), ["m00001", "m00004", "m00005"]);
        assert!(compute_protected_refs(&msgs, &st, &cfg(0, 0)).is_empty());
    }

    #[test]
    fn protected_refs_token_budget() {
        let text = "x".repeat(200);
        let msgs: Vec<CoreMessage> = (1..=5).map(|i| asst(&format!("a{i}"), &text)).collect();
        let st = refs_for(&msgs);
        let p = compute_protected_refs(&msgs, &st, &cfg(0, 100));
        assert_eq!(keys(&p), ["m00004", "m00005"]);
        let p = compute_protected_refs(&msgs, &st, &cfg(0, 50));
        assert_eq!(keys(&p), ["m00005"]);
        let p = compute_protected_refs(&msgs, &st, &cfg(0, 60));
        assert_eq!(keys(&p), ["m00004", "m00005"]);
    }

    #[test]
    fn protected_refs_skips() {
        let summary = render_summary_message(&block("b9", Tier::T1, true, &[]));
        let msgs = vec![
            user("u", "q"),
            asst("a", "x"),
            asst("c", "covered"),
            summary,
            asst("p", "blocked"),
            asst("n", "no ref"),
            result("r", "X", "Bash", "out"),
        ];
        let mut st = refs_for(&msgs[..5]);
        st.message_refs.by_raw.insert("r".into(), "m00007".into());
        st.message_refs
            .by_raw
            .insert("p".into(), BLOCKED_REF.into());
        st.blocks = vec![block("b1", Tier::T1, true, &["c"])];
        let p = compute_protected_refs(&msgs, &st, &cfg(1, 0));
        assert_eq!(keys(&p), ["m00001", "m00002"]);
        assert!(compute_protected_refs(&msgs, &st, &cfg(0, 0)).is_empty());
    }

    fn ranges(msgs: &[CoreMessage], st: &CompressionState) -> Vec<RangeInfo> {
        build_compressible_ranges(msgs, st, &cfg(0, 0), &BTreeSet::new(), None).0
    }

    fn span(r: &RangeInfo) -> (&str, &str, usize) {
        (r.start_ref.as_str(), r.end_ref.as_str(), r.count)
    }

    #[test]
    fn compressible_ranges_split() {
        let msgs = vec![
            asst("a1", "x"),
            asst("a2", "x"),
            asst("a3", "x"),
            user("u", "x"),
            asst("a5", "x"),
        ];
        let rs = ranges(&msgs, &refs_for(&msgs));
        assert_eq!(rs.len(), 2);
        assert_eq!(span(&rs[0]), ("m00001", "m00003", 3));
        assert_eq!(span(&rs[1]), ("m00004", "m00005", 2));
        assert_eq!(rs[1].user_msgs, 1);
        assert_eq!(rs[0].chars, 3);
        assert_eq!(rs[0].tokens, 3);

        let msgs = vec![
            asst("a1", "x"),
            asst("a2", "x"),
            user("u", "x"),
            asst("a4", "x"),
        ];
        let rs = ranges(&msgs, &refs_for(&msgs));
        assert_eq!(rs.len(), 1);
        assert_eq!(span(&rs[0]), ("m00001", "m00004", 4));
        assert_eq!(rs[0].user_msgs, 1);

        let msgs = vec![asst("a1", "x"), asst("c", "x"), asst("a3", "x")];
        let mut st = refs_for(&msgs);
        st.blocks = vec![block("b1", Tier::T1, true, &["c"])];
        let rs = ranges(&msgs, &st);
        assert_eq!(rs.len(), 2);
        assert_eq!(span(&rs[0]), ("m00001", "m00001", 1));
        assert_eq!(span(&rs[1]), ("m00003", "m00003", 1));

        let soft: BTreeSet<String> = ["m00002".to_owned()].into();
        let rs = build_compressible_ranges(&msgs, &refs_for(&msgs), &cfg(0, 0), &soft, None).0;
        assert_eq!(rs.len(), 2);
        assert_eq!(span(&rs[1]), ("m00003", "m00003", 1));
    }

    #[test]
    fn compressible_tool_pct() {
        let pct = |tools: usize, total: usize| {
            let msgs: Vec<CoreMessage> = (0..total)
                .map(|i| {
                    let id = format!("m{i}");
                    if i < tools {
                        call(&id, &format!("c{i}"), "Bash", "{}")
                    } else {
                        asst(&id, "x")
                    }
                })
                .collect();
            let rs = ranges(&msgs, &refs_for(&msgs));
            assert_eq!(rs.len(), 1);
            (rs[0].tool_pct, rs[0].text_pct)
        };
        assert_eq!(pct(2, 4), (50, 50));
        assert_eq!(pct(1, 3), (33, 67));
        assert_eq!(pct(1, 8), (13, 87));
    }

    #[test]
    fn protected_runs() {
        let mut c = cfg(0, 0);
        c.protected_tools = vec!["Custom".into()];
        let msgs = vec![
            asst("a", "x"),
            call("cc", "C1", "Compress", "{}"),
            result("cr", "C1", "Compress", "ok"),
            call("cx", "X", "Custom", "{}"),
            call("cc2", "C2", "Compress", "{}"),
            asst("b", "y"),
        ];
        let (rs, runs) =
            build_compressible_ranges(&msgs, &refs_for(&msgs), &c, &BTreeSet::new(), None);
        assert_eq!(runs.len(), 1);
        assert_eq!(
            (
                runs[0].start_ref.as_str(),
                runs[0].end_ref.as_str(),
                runs[0].count
            ),
            ("m00002", "m00005", 4)
        );
        assert_eq!(runs[0].tools, vec!["Compress", "Custom"]);
        assert_eq!(rs.len(), 2);

        let msgs = vec![
            asst("a", "x"),
            call("cc", "C1", "Compress", "{}"),
            asst("b", "y"),
            result("cr", "C1", "", "ok"),
        ];
        let mut st = refs_for(&[msgs[0].clone(), msgs[2].clone(), msgs[3].clone()]);
        st.message_refs.by_raw.remove("cc");
        let (_, runs) = build_compressible_ranges(&msgs, &st, &c, &BTreeSet::new(), None);
        assert_eq!(runs.len(), 1);
        assert_eq!((runs[0].start_ref.as_str(), runs[0].count), ("m00003", 1));
        assert!(runs[0].tools.is_empty());
    }

    fn ri(start: &str, end: &str, count: usize, chars: usize, tool_pct: u8) -> RangeInfo {
        RangeInfo {
            start_ref: start.into(),
            end_ref: end.into(),
            count,
            chars,
            tokens: (chars / 4) as u64,
            tool_pct,
            text_pct: 100 - tool_pct,
            ..RangeInfo::default()
        }
    }

    #[test]
    fn merge_ranges() {
        assert!(merge_ranges_to_threshold(&[], 5000).is_empty());
        let list = vec![
            ri("m00001", "m00002", 2, 3000, 100),
            ri("m00003", "m00004", 2, 3000, 0),
            ri("m00005", "m00006", 2, 3000, 0),
        ];
        assert_eq!(merge_ranges_to_threshold(&list, 0), list);

        let out = merge_ranges_to_threshold(&list, 5000);
        assert_eq!(out.len(), 2);
        assert_eq!(
            (
                out[0].start_ref.as_str(),
                out[0].end_ref.as_str(),
                out[0].count
            ),
            ("m00001", "m00004", 4)
        );
        assert_eq!((out[0].chars, out[0].tokens), (6000, 1500));
        assert_eq!((out[0].tool_pct, out[0].text_pct), (50, 50));
        assert_eq!(out[1], list[2]);

        let list = vec![
            ri("m00001", "m00002", 2, 6000, 0),
            ri("m00003", "m00004", 2, 3000, 0),
        ];
        let out = merge_ranges_to_threshold(&list, 5000);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].end_ref, "m00002");
    }

    #[test]
    fn viable_ranges_threshold() {
        let rs = [
            RangeInfo {
                tokens: 199,
                ..RangeInfo::default()
            },
            RangeInfo {
                tokens: 200,
                ..RangeInfo::default()
            },
        ];
        let v = viable_ranges(&rs);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].tokens, 200);
    }

    #[test]
    fn build_recommendation_end_to_end() {
        let text = "x".repeat(4000);
        let msgs: Vec<CoreMessage> = (1..=6).map(|i| asst(&format!("a{i}"), &text)).collect();
        let mut c = cfg(2, 0);
        c.compress.min_compress_range = 5000;
        let rec = build_recommendation(&msgs, &refs_for(&msgs), &c, None);
        assert!(!rec.nothing_to_compress);
        assert!(rec.protected_ranges.is_empty());
        assert_eq!(rec.compressible_ranges.len(), 1);
        let r = &rec.compressible_ranges[0];
        assert_eq!(span(r), ("m00001", "m00004", 4));
        assert_eq!(
            (r.tokens, r.chars, r.tool_pct, r.text_pct),
            (4000, 16000, 0, 100)
        );

        let tiny: Vec<CoreMessage> = (1..=6).map(|i| asst(&format!("a{i}"), "x")).collect();
        let rec = build_recommendation(&tiny, &refs_for(&tiny), &c, None);
        assert!(rec.nothing_to_compress);
        assert!(rec.compressible_ranges.is_empty());
    }

    #[test]
    fn active_block_spans_sorted() {
        let b = |id: &str, active: bool, start: &str| CompressionBlock {
            start_ref: start.into(),
            end_ref: start.into(),
            ..block(id, Tier::T1, active, &[])
        };
        let st = CompressionState {
            blocks: vec![
                b("b1", true, "m00009"),
                b("b2", false, "m00001"),
                b("b3", true, "m00003"),
                b("b4", true, "junk"),
            ],
            ..CompressionState::default()
        };
        let spans = active_block_spans(&st);
        let order: Vec<&str> = spans.iter().map(|s| s.block_id.as_str()).collect();
        assert_eq!(order, ["b4", "b3", "b1"]);
    }

    #[test]
    fn recommendation_serde_snake_and_legacy() {
        let rec = Recommendation {
            compressible_ranges: vec![ri("m00001", "m00002", 2, 4000, 50)],
            protected_ranges: vec![ProtectedRange {
                start_ref: "m00003".into(),
                end_ref: "m00003".into(),
                count: 1,
                tokens: 50,
                tools: vec!["Compress".into()],
            }],
            nothing_to_compress: false,
        };
        let snake = serde_json::to_string(&rec).unwrap();
        assert!(snake.contains("\"compressible_ranges\":["), "{snake}");
        assert_eq!(serde_json::from_str::<Recommendation>(&snake).unwrap(), rec);

        let legacy =
            r#"{"CompressibleRanges":null,"ProtectedRanges":null,"NothingToCompress":true}"#;
        let dec: Recommendation = serde_json::from_str(legacy).unwrap();
        assert!(dec.nothing_to_compress);
        assert!(dec.compressible_ranges.is_empty());
        assert!(dec.protected_ranges.is_empty());
    }
}
