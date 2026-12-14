//! Pipeline stages that shape the projected message view: pruning, block sync, hiding consumed
//! Compress calls, and emergency tool-output truncation.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::boundaries::compute_turn_groups;
use super::refs::{atoi_lossy, covered_set, summary_message_id};
use super::tokenize::counter;
use super::types::{
    BLOCKED_REF, COMPRESS_TOOL_NAME, CompressionBlock, Config, CoreMessage, KEEP_LAST_ORPHANED,
    NoaContentType, NoaRole, NodeFunc, NodeIO, PipelineContext, PipelineNode, SUMMARY_HEADER,
    SUMMARY_ID_PREFIX, SUMMARY_STUB_CHARS, TRUNCATION_MARKER, TokenCountFn, de_null_default,
};

pub(crate) fn is_rendered_summary_message(m: &CoreMessage) -> bool {
    m.id.starts_with(SUMMARY_ID_PREFIX)
        && m.role == NoaRole::User
        && m.content_type == NoaContentType::Text
        && m.text.starts_with(SUMMARY_HEADER)
}

pub(crate) fn is_assistant_act(m: &CoreMessage) -> bool {
    m.role == NoaRole::Assistant
        && matches!(
            m.content_type,
            NoaContentType::Text | NoaContentType::ToolCall
        )
}

/// Formats the `<noa-archive .../>` metadata tag appended to a rendered summary.
#[must_use]
pub fn archive_tag(b: &CompressionBlock) -> String {
    format!(
        "<noa-archive block=\"{}\" tier=\"{}\" range=\"{}-{}\" path=\"{}\"/>",
        b.block_id, b.tier, b.start_ref, b.end_ref, b.archive_path
    )
}

/// Renders a [`CompressionBlock`] into the synthetic user message inserted in the pruned view.
#[must_use]
pub fn render_summary_message(b: &CompressionBlock) -> CoreMessage {
    let s = b.summary.trim();
    let mut text = String::with_capacity(
        SUMMARY_HEADER.len() + b.topic.len() + s.len() + b.archive_path.len() + 96,
    );
    text.push_str(SUMMARY_HEADER);
    if !b.topic.is_empty() {
        text.push_str(" — ");
        text.push_str(&b.topic);
    }
    if !s.is_empty() {
        text.push('\n');
        text.push_str(s);
    }
    let _ = write!(
        text,
        "\n\n<noa-archive block=\"{}\" tier=\"{}\" range=\"{}-{}\" path=\"{}\"/>",
        b.block_id, b.tier, b.start_ref, b.end_ref, b.archive_path
    );
    CoreMessage {
        id: summary_message_id(&b.block_id),
        role: NoaRole::User,
        content_type: NoaContentType::Text,
        text,
        ..CoreMessage::default()
    }
}

/// Replaces every compressed range with its active block summary.
fn prune(mut io: NodeIO, _: &PipelineContext) -> NodeIO {
    let mut covered = covered_set(&io.state);
    if covered.is_empty() {
        return io;
    }
    let msgs = std::mem::take(&mut io.messages);
    keep_reasoning_for_visible_turns(&msgs, &mut covered);
    keep_compress_pairs_whole(&msgs, &mut covered);

    let mut index_of: HashMap<&str, usize> = HashMap::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        if !m.id.is_empty() {
            index_of.entry(m.id.as_str()).or_insert(i);
        }
    }
    let first_user = msgs
        .iter()
        .position(|m| m.role == NoaRole::User && !is_rendered_summary_message(m));

    struct Anchor<'a> {
        insert_at: usize,
        block: &'a CompressionBlock,
        num: i64,
    }
    let mut anchors = Vec::new();
    let mut anchored_summary_ids = HashSet::new();
    for b in io.state.blocks.iter().filter(|b| b.active) {
        let sid = summary_message_id(&b.block_id);
        let insert_at = if let Some(&i) = index_of.get(sid.as_str()) {
            anchored_summary_ids.insert(sid);
            i
        } else {
            b.effective_message_ids
                .iter()
                .filter_map(|id| index_of.get(id.as_str()))
                .min()
                .copied()
                .unwrap_or(0)
        };
        let num = atoi_lossy(b.block_id.trim_prefix('b'));
        anchors.push(Anchor {
            insert_at,
            block: b,
            num,
        });
    }
    anchors.sort_by(|a, b| a.insert_at.cmp(&b.insert_at).then(a.num.cmp(&b.num)));
    drop(index_of);

    let mut out = Vec::with_capacity(msgs.len() + anchors.len());
    let mut next = 0;
    for (i, m) in msgs.into_iter().enumerate() {
        while next < anchors.len() && anchors[next].insert_at == i {
            out.push(render_summary_message(anchors[next].block));
            next += 1;
        }
        if Some(i) == first_user
            || (!covered.contains(m.id.as_str()) && !anchored_summary_ids.contains(&m.id))
        {
            out.push(m);
        }
    }
    for a in &anchors[next..] {
        out.push(render_summary_message(a.block));
    }
    let out = strip_orphaned_tool_calls(out);
    let out = strip_orphaned_tool_results(out);
    io.messages = strip_orphaned_reasoning(out);
    io
}

fn strip_orphaned_tool_calls(msgs: Vec<CoreMessage>) -> Vec<CoreMessage> {
    let keep: Vec<bool> = {
        let have_result: HashSet<&str> = msgs
            .iter()
            .filter(|m| m.content_type == NoaContentType::ToolResult && !m.tool_call_id.is_empty())
            .map(|m| m.tool_call_id.as_str())
            .collect();
        msgs.iter()
            .map(|m| {
                !(m.content_type == NoaContentType::ToolCall
                    && !m.tool_call_id.is_empty()
                    && m.tool_name != COMPRESS_TOOL_NAME
                    && !have_result.contains(m.tool_call_id.as_str()))
            })
            .collect()
    };
    msgs.into_iter()
        .zip(keep)
        .filter_map(|(m, k)| k.then_some(m))
        .collect()
}

fn strip_orphaned_tool_results(msgs: Vec<CoreMessage>) -> Vec<CoreMessage> {
    let keep: Vec<bool> = {
        let have_call: HashSet<&str> = msgs
            .iter()
            .filter(|m| m.content_type == NoaContentType::ToolCall && !m.tool_call_id.is_empty())
            .map(|m| m.tool_call_id.as_str())
            .collect();
        msgs.iter()
            .map(|m| {
                !(m.content_type == NoaContentType::ToolResult
                    && !m.tool_call_id.is_empty()
                    && !have_call.contains(m.tool_call_id.as_str()))
            })
            .collect()
    };
    msgs.into_iter()
        .zip(keep)
        .filter_map(|(m, k)| k.then_some(m))
        .collect()
}

fn strip_orphaned_reasoning(msgs: Vec<CoreMessage>) -> Vec<CoreMessage> {
    let mut keep = vec![true; msgs.len()];
    let mut i = 0;
    while i < msgs.len() {
        if msgs[i].content_type != NoaContentType::Reasoning {
            i += 1;
            continue;
        }
        let run_start = i;
        while i < msgs.len() && msgs[i].content_type == NoaContentType::Reasoning {
            i += 1;
        }
        if i >= msgs.len() || !is_assistant_act(&msgs[i]) {
            keep[run_start..i].fill(false);
        }
    }
    msgs.into_iter()
        .zip(keep)
        .filter_map(|(m, k)| k.then_some(m))
        .collect()
}

fn keep_reasoning_for_visible_turns(msgs: &[CoreMessage], covered: &mut HashSet<&str>) {
    for g in compute_turn_groups(msgs) {
        if g.reasoning_idx.is_empty() {
            continue;
        }
        if !g
            .act_idx
            .iter()
            .any(|&i| !covered.contains(msgs[i].id.as_str()))
        {
            continue;
        }
        for &i in &g.reasoning_idx {
            covered.remove(msgs[i].id.as_str());
        }
    }
}

fn keep_compress_pairs_whole(msgs: &[CoreMessage], covered: &mut HashSet<&str>) {
    let mut call_msg: HashMap<&str, &str> = HashMap::new();
    let mut result_msg: HashMap<&str, &str> = HashMap::new();
    for m in msgs {
        if m.content_type == NoaContentType::ToolCall
            && m.tool_name == COMPRESS_TOOL_NAME
            && !m.tool_call_id.is_empty()
        {
            call_msg.insert(&m.tool_call_id, &m.id);
        } else if m.content_type == NoaContentType::ToolResult && !m.tool_call_id.is_empty() {
            result_msg.insert(&m.tool_call_id, &m.id);
        }
    }
    for (tcid, c) in &call_msg {
        let Some(r) = result_msg.get(tcid) else {
            continue;
        };
        if covered.contains(*c) != covered.contains(*r) {
            covered.remove(*c);
            covered.remove(*r);
        }
    }
}

pub(crate) fn prune_node() -> Box<dyn PipelineNode> {
    Box::new(NodeFunc {
        name: "prune",
        enabled: Some(|io, _| !io.state.blocks.is_empty()),
        run: prune,
    })
}

/// Recomputes block liveness and prunes stale token snapshots against the present messages.
fn sync_blocks(mut io: NodeIO, _: &PipelineContext) -> NodeIO {
    let state = &mut io.state;
    let msgs = &io.messages;
    let mut present: HashSet<&str> = HashSet::with_capacity(msgs.len());
    let mut live_refs: HashSet<&str> = HashSet::with_capacity(msgs.len());
    for m in msgs.iter().filter(|m| !m.id.is_empty()) {
        present.insert(m.id.as_str());
        if let Some(r) = state.message_refs.by_raw.get(&m.id)
            && r != BLOCKED_REF
        {
            live_refs.insert(r.as_str());
        }
    }
    if state.token_snapshot.len() != live_refs.len() {
        state
            .token_snapshot
            .retain(|r, _| live_refs.contains(r.as_str()));
    }
    let consumed: HashSet<String> = state
        .blocks
        .iter()
        .flat_map(|b| b.direct_block_ids.iter().cloned())
        .collect();
    for b in &mut state.blocks {
        b.active = !consumed.contains(&b.block_id)
            && (present.contains(summary_message_id(&b.block_id).as_str())
                || (!b.effective_message_ids.is_empty()
                    && b.effective_message_ids
                        .iter()
                        .all(|id| present.contains(id.as_str()))));
    }
    io
}

pub(crate) fn sync_blocks_node() -> Box<dyn PipelineNode> {
    Box::new(NodeFunc {
        name: "sync-blocks",
        enabled: Some(|io, _| !io.state.blocks.is_empty() || !io.state.token_snapshot.is_empty()),
        run: sync_blocks,
    })
}

fn is_compress_call(m: &CoreMessage) -> bool {
    m.content_type == NoaContentType::ToolCall
        && m.tool_name == COMPRESS_TOOL_NAME
        && !m.tool_call_id.is_empty()
}

/// Drops Compress calls belonging to inactive blocks and stubs long summaries on surviving calls.
fn hide_compress_calls(mut io: NodeIO, _: &PipelineContext) -> NodeIO {
    let mut all_block_calls = HashSet::new();
    let mut active_calls = HashSet::new();
    for b in io
        .state
        .blocks
        .iter()
        .filter(|b| !b.compress_call_id.is_empty())
    {
        all_block_calls.insert(b.compress_call_id.as_str());
        if b.active {
            active_calls.insert(b.compress_call_id.as_str());
        }
    }
    let msgs = std::mem::take(&mut io.messages);
    let keep: Vec<bool> = {
        let mut orphan_keep = HashSet::new();
        let mut kept = 0;
        for m in msgs.iter().rev() {
            if kept >= KEEP_LAST_ORPHANED {
                break;
            }
            if is_compress_call(m) && !all_block_calls.contains(m.tool_call_id.as_str()) {
                orphan_keep.insert(m.tool_call_id.as_str());
                kept += 1;
            }
        }
        let should_keep = |id: &str| active_calls.contains(id) || orphan_keep.contains(id);
        let drop_ids: HashSet<&str> = msgs
            .iter()
            .filter(|m| is_compress_call(m) && !should_keep(&m.tool_call_id))
            .map(|m| m.tool_call_id.as_str())
            .collect();
        msgs.iter()
            .map(|m| m.tool_call_id.is_empty() || !drop_ids.contains(m.tool_call_id.as_str()))
            .collect()
    };
    let mut out = Vec::with_capacity(msgs.len());
    for (mut m, k) in msgs.into_iter().zip(keep) {
        if !k {
            continue;
        }
        if is_compress_call(&m) {
            m.text = compact_compress_text(&m.text);
        }
        out.push(m);
    }
    io.messages = out;
    io
}

/// Stubs each summary inside a Compress call's arguments.
pub(crate) fn compact_compress_text(text: &str) -> String {
    let Some(brace) = text.find('{') else {
        return text.to_owned();
    };
    let (prefix, body) = text.split_at(brace);
    let Ok(Value::Object(mut obj)) = serde_json::from_str::<Value>(body) else {
        return text.to_owned();
    };
    let Some(raw) = obj.get_mut("content") else {
        return text.to_owned();
    };
    let (mut arr, was_string) = match raw {
        Value::Array(a) => (std::mem::take(a), false),
        Value::String(s) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Array(a)) => (a, true),
            Ok(Value::Null) => (Vec::new(), true),
            _ => return text.to_owned(),
        },
        _ => return text.to_owned(),
    };
    let mut changed = false;
    for it in &mut arr {
        let Value::Object(m) = it else {
            continue;
        };
        let Some(Value::String(s)) = m.get("summary") else {
            continue;
        };
        if let Some(stub) = stub_summary(s) {
            m.insert("summary".to_owned(), Value::String(stub));
            changed = true;
        }
    }
    if !changed {
        return text.to_owned();
    }
    let content = if was_string {
        match serde_json::to_string(&arr) {
            Ok(s) => Value::String(s),
            Err(_) => return text.to_owned(),
        }
    } else {
        Value::Array(arr)
    };
    obj.insert("content".to_owned(), content);
    match serde_json::to_string(&obj) {
        Ok(s) => format!("{prefix}{s}"),
        Err(_) => text.to_owned(),
    }
}

/// Returns `Some(stub)` when `s` exceeds [`SUMMARY_STUB_CHARS`] Unicode scalars.
pub(crate) fn stub_summary(s: &str) -> Option<String> {
    let mut chars = s.char_indices();
    let (cut, _) = chars.nth(SUMMARY_STUB_CHARS - 1)?;
    chars.next()?;
    let mut stub = String::with_capacity(cut + '…'.len_utf8());
    stub.push_str(&s[..cut]);
    stub.push('…');
    Some(stub)
}

pub(crate) fn hide_compress_calls_node() -> Box<dyn PipelineNode> {
    Box::new(NodeFunc {
        name: "hide-compress-calls",
        enabled: Some(|io, _| {
            io.messages.iter().any(|m| {
                m.content_type == NoaContentType::ToolCall && m.tool_name == COMPRESS_TOOL_NAME
            })
        }),
        run: hide_compress_calls,
    })
}

const TRUNCATE_MIN_OUTPUT_TOKENS: u64 = 1000;
const TRUNCATE_KEEP_PREFIX_CHARS: usize = 2000;
const TRUNCATE_KEEP_SUFFIX_CHARS: usize = 2000;

/// Output of [`truncate_large_tool_outputs`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TruncateResult {
    #[serde(alias = "Messages", deserialize_with = "de_null_default")]
    pub messages: Vec<CoreMessage>,
    #[serde(alias = "TruncatedCount", deserialize_with = "de_null_default")]
    pub truncated_count: usize,
    #[serde(alias = "SavedTokens", deserialize_with = "de_null_default")]
    pub saved_tokens: u64,
}

/// Mechanically truncates oversized tool results (largest first) when context hits threshold.
#[must_use]
pub fn truncate_large_tool_outputs(
    msgs: &[CoreMessage],
    token_count: u64,
    cfg: &Config,
    count: Option<&TokenCountFn>,
) -> TruncateResult {
    let count = counter(count);
    let unchanged = || TruncateResult {
        messages: msgs.to_vec(),
        ..TruncateResult::default()
    };
    let limit = cfg.model_context_limit;
    if limit == 0 || cfg.truncate.threshold <= 0.0 {
        return unchanged();
    }
    let threshold = (cfg.truncate.threshold * limit as f64) as u64;
    if token_count < threshold {
        return unchanged();
    }
    let target = (threshold as f64 * 0.9) as u64;
    let cutoff = msgs.len().saturating_sub(cfg.preserve_recent_messages);
    let mut candidates = Vec::new();
    for (i, m) in msgs.iter().take(cutoff).enumerate() {
        if m.content_type != NoaContentType::ToolResult
            || m.text.is_empty()
            || m.text.contains(TRUNCATION_MARKER)
        {
            continue;
        }
        let n = count(&m.text);
        if n < TRUNCATE_MIN_OUTPUT_TOKENS {
            continue;
        }
        candidates.push((i, n));
    }
    if candidates.is_empty() {
        return unchanged();
    }
    candidates.sort_by_key(|c| std::cmp::Reverse(c.1));
    let mut out = msgs.to_vec();
    let (mut saved, mut truncated) = (0u64, 0usize);
    for (idx, tokens) in candidates {
        if token_count.saturating_sub(saved) <= target {
            break;
        }
        let orig = &out[idx].text;
        if orig.chars().count() <= TRUNCATE_KEEP_PREFIX_CHARS + TRUNCATE_KEEP_SUFFIX_CHARS {
            continue;
        }
        let replaced = truncate_body(orig, tokens);
        saved = saved.saturating_add(tokens.saturating_sub(count(&replaced)));
        out[idx].text = replaced;
        truncated += 1;
    }
    if truncated == 0 {
        return unchanged();
    }
    TruncateResult {
        messages: out,
        truncated_count: truncated,
        saved_tokens: saved,
    }
}

pub(crate) fn truncate_body(s: &str, tokens: u64) -> String {
    let head = s
        .char_indices()
        .nth(TRUNCATE_KEEP_PREFIX_CHARS)
        .map_or(s, |(idx, _)| &s[..idx]);
    let tail = s
        .char_indices()
        .rev()
        .nth(TRUNCATE_KEEP_SUFFIX_CHARS - 1)
        .map_or(s, |(idx, _)| &s[idx..]);
    format!("{head}\n\n...{TRUNCATION_MARKER} — original ~{tokens} tokens]...\n\n{tail}")
}

pub(crate) fn emergency_truncate_node() -> Box<dyn PipelineNode> {
    Box::new(NodeFunc {
        name: "emergency-truncate",
        enabled: Some(|_, ctx| {
            let limit = ctx.config.model_context_limit;
            limit > 0 && ctx.token_count >= (ctx.config.truncate.threshold * limit as f64) as u64
        }),
        run: |mut io, ctx| {
            let r = truncate_large_tool_outputs(
                &io.messages,
                ctx.token_count,
                &ctx.config,
                ctx.count_tokens.as_ref(),
            );
            io.messages = r.messages;
            io.truncated_count = r.truncated_count;
            io
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{asst, block, call, reasoning, refs_for, result, user};
    use crate::types::Tier;

    fn ids(msgs: &[CoreMessage]) -> Vec<&str> {
        msgs.iter().map(|m| m.id.as_str()).collect()
    }

    fn run_prune(msgs: Vec<CoreMessage>, blocks: Vec<CompressionBlock>) -> Vec<CoreMessage> {
        let mut state = refs_for(&msgs);
        state.blocks = blocks;
        let io = NodeIO {
            messages: msgs,
            state,
            ..NodeIO::default()
        };
        prune(io, &PipelineContext::default()).messages
    }

    #[test]
    fn archive_tag_exact() {
        let b = CompressionBlock {
            block_id: "b1".into(),
            tier: Tier::T2,
            start_ref: "m00001".into(),
            end_ref: "m00005".into(),
            archive_path: "/x".into(),
            ..CompressionBlock::default()
        };
        assert_eq!(
            archive_tag(&b),
            r#"<noa-archive block="b1" tier="2" range="m00001-m00005" path="/x"/>"#
        );
    }

    #[test]
    fn render_summary_message_shape() {
        let mut b = CompressionBlock {
            block_id: "b1".into(),
            tier: Tier::T1,
            topic: "T".into(),
            summary: "  S \n".into(),
            ..CompressionBlock::default()
        };
        let tag = archive_tag(&b);
        let m = render_summary_message(&b);
        assert_eq!(m.id, "noa_summary_b1");
        assert_eq!(m.role, NoaRole::User);
        assert_eq!(m.content_type, NoaContentType::Text);
        assert_eq!(
            m.text,
            format!("[Compressed conversation section] — T\nS\n\n{tag}")
        );
        assert!(is_rendered_summary_message(&m));

        b.topic.clear();
        b.summary.clear();
        assert_eq!(
            render_summary_message(&b).text,
            format!("[Compressed conversation section]\n\n{tag}")
        );
    }

    #[test]
    fn is_rendered_summary_message_requires_all() {
        let b = block("b1", Tier::T1, true, &[]);
        let good = render_summary_message(&b);
        assert!(is_rendered_summary_message(&good));
        for bad in [
            CoreMessage {
                id: "x".into(),
                ..good.clone()
            },
            CoreMessage {
                role: NoaRole::Assistant,
                ..good.clone()
            },
            CoreMessage {
                content_type: NoaContentType::ToolResult,
                ..good.clone()
            },
            CoreMessage {
                text: "hello".into(),
                ..good.clone()
            },
        ] {
            assert!(!is_rendered_summary_message(&bad));
        }
    }

    #[test]
    fn stub_summary_boundary() {
        assert_eq!(stub_summary(&"x".repeat(200)), None);
        let s = stub_summary(&"x".repeat(201)).unwrap();
        assert_eq!(s.chars().count(), 200);
        assert!(s.ends_with('…'));
        assert_eq!(&s[..199], "x".repeat(199));
        let s = stub_summary(&"é".repeat(201)).unwrap();
        assert_eq!(s.chars().count(), 200);
    }

    #[test]
    fn compact_compress_text_cases() {
        let long = "x".repeat(300);
        let text =
            format!(r#"Compress {{"content":[{{"startId":"a","endId":"b","summary":"{long}"}}]}}"#);
        let out = compact_compress_text(&text);
        let (prefix, body) = out.split_at(out.find('{').unwrap());
        assert_eq!(prefix, "Compress ");
        let v: Value = serde_json::from_str(body).unwrap();
        let want = format!("{}…", "x".repeat(199));
        assert_eq!(v["content"][0]["summary"], want.as_str());
        assert_eq!(v["content"][0]["startId"], "a");

        let inner = serde_json::json!([{"startId":"a","endId":"b","summary": long}]).to_string();
        let text = serde_json::json!({ "content": inner }).to_string();
        let out = compact_compress_text(&text);
        let v: Value = serde_json::from_str(&out).unwrap();
        let s = v["content"].as_str().expect("content stays a string");
        let arr: Value = serde_json::from_str(s).unwrap();
        assert_eq!(arr[0]["summary"], want.as_str());

        for same in [
            r#"{"content":[{"summary":"short"}]}"#,
            "no braces here",
            "{not json",
            r#"{"topic":"x"}"#,
            r#"{"content":5}"#,
        ] {
            assert_eq!(compact_compress_text(same), same);
        }
    }

    #[test]
    fn prune_replaces_covered_range() {
        let b1 = block("b1", Tier::T1, true, &["m2", "m3"]);
        let out = run_prune(
            vec![
                user("u", "q"),
                asst("m2", "a"),
                asst("m3", "b"),
                asst("m4", "c"),
            ],
            vec![b1.clone()],
        );
        assert_eq!(ids(&out), ["u", "noa_summary_b1", "m4"]);
        assert_eq!(out[1], render_summary_message(&b1));

        let msgs = vec![user("u", "q"), asst("m2", "a")];
        let out = run_prune(msgs.clone(), vec![block("b1", Tier::T1, true, &[])]);
        assert_eq!(out, msgs);
        let out = run_prune(msgs.clone(), vec![block("b1", Tier::T1, false, &["m2"])]);
        assert_eq!(out, msgs);
    }

    #[test]
    fn prune_twice_keeps_first_user() {
        let blocks = vec![block("b1", Tier::T1, true, &["u", "a"])];
        let once = run_prune(
            vec![user("u", "q"), asst("a", "x"), user("v", "v")],
            blocks.clone(),
        );
        assert_eq!(ids(&once), ["noa_summary_b1", "u", "v"]);
        assert_eq!(run_prune(once.clone(), blocks), once);
    }
    #[test]
    fn prune_keeps_first_user() {
        let out = run_prune(
            vec![user("u", "q"), asst("a", "x")],
            vec![block("b1", Tier::T1, true, &["u", "a"])],
        );
        assert_eq!(ids(&out), ["noa_summary_b1", "u"]);
    }

    #[test]
    fn prune_reuses_existing_summary_slot() {
        let b1 = block("b1", Tier::T1, true, &["m2", "m3"]);
        let out = run_prune(
            vec![user("u", "q"), render_summary_message(&b1), asst("m4", "c")],
            vec![b1],
        );
        assert_eq!(ids(&out), ["u", "noa_summary_b1", "m4"]);
    }

    #[test]
    fn prune_orders_ties_numerically() {
        let out = run_prune(
            vec![user("u", "q"), asst("x", "a"), asst("y", "b")],
            vec![
                block("b10", Tier::T1, true, &["x"]),
                block("b2", Tier::T1, true, &["x"]),
            ],
        );
        assert_eq!(ids(&out), ["u", "noa_summary_b2", "noa_summary_b10", "y"]);
    }

    #[test]
    fn prune_strips_orphans() {
        let pair = || {
            vec![
                user("u", "q"),
                call("c", "X", "Bash", "{}"),
                result("r", "X", "Bash", "out"),
                asst("a", "done"),
            ]
        };
        let out = run_prune(pair(), vec![block("b1", Tier::T1, true, &["r"])]);
        assert_eq!(ids(&out), ["u", "noa_summary_b1", "a"]);
        let out = run_prune(pair(), vec![block("b1", Tier::T1, true, &["c"])]);
        assert_eq!(ids(&out), ["u", "noa_summary_b1", "a"]);

        let out = run_prune(
            vec![
                user("u", "q"),
                asst("a", "x"),
                call("cc", "Y", "Compress", "{}"),
            ],
            vec![block("b1", Tier::T1, true, &["a"])],
        );
        assert_eq!(ids(&out), ["u", "noa_summary_b1", "cc"]);

        let out = run_prune(
            vec![user("u", "q"), asst("a", "x"), reasoning("r")],
            vec![block("b1", Tier::T1, true, &["a"])],
        );
        assert_eq!(ids(&out), ["u", "noa_summary_b1"]);

        let out = run_prune(
            vec![
                user("u", "q"),
                reasoning("r"),
                asst("a1", "x"),
                asst("a2", "y"),
            ],
            vec![block("b1", Tier::T1, true, &["r", "a1"])],
        );
        assert_eq!(ids(&out), ["u", "noa_summary_b1", "r", "a2"]);

        let out = run_prune(
            vec![
                user("u", "q"),
                call("cc", "C", "Compress", "{}"),
                result("cr", "C", "Compress", "ok"),
                asst("a", "x"),
            ],
            vec![block("b1", Tier::T1, true, &["cc", "a"])],
        );
        assert_eq!(ids(&out), ["u", "noa_summary_b1", "cc", "cr"]);
    }

    #[test]
    fn sync_blocks_liveness() {
        let msgs = vec![user("a", "x"), user("b", "y")];
        let mut state = refs_for(&msgs);
        state
            .message_refs
            .by_raw
            .insert("p".into(), BLOCKED_REF.into());
        state.token_snapshot.insert("m00001".into(), 1);
        state.token_snapshot.insert("m00009".into(), 9);
        state.token_snapshot.insert(BLOCKED_REF.into(), 3);
        state.blocks = vec![
            block("b1", Tier::T1, true, &["gone"]),
            block("b2", Tier::T1, true, &["a"]),
            CompressionBlock {
                direct_block_ids: vec!["b2".into()],
                ..block("b3", Tier::T2, false, &["b"])
            },
        ];
        let io = NodeIO {
            messages: msgs,
            state,
            ..NodeIO::default()
        };
        let out = sync_blocks(io, &PipelineContext::default()).state;
        let active: Vec<bool> = out.blocks.iter().map(|b| b.active).collect();
        assert_eq!(active, [false, false, true]);
        assert_eq!(out.token_snapshot.keys().collect::<Vec<_>>(), ["m00001"]);
    }

    #[test]
    fn hide_compress_calls_cases() {
        let long = "x".repeat(300);
        let args = format!(r#"{{"content":[{{"startId":"a","endId":"b","summary":"{long}"}}]}}"#);
        let msgs = vec![
            call("c1", "C1", "Compress", &args),
            result("r1", "C1", "Compress", "ok"),
            call("c0", "C0", "Compress", "{}"),
            result("r0", "C0", "Compress", "ok"),
            call("o1", "O1", "Compress", "{}"),
            result("ro1", "O1", "Compress", "ok"),
            call("o2", "O2", "Compress", "{}"),
            call("o3", "O3", "Compress", "{}"),
        ];
        let state = crate::types::CompressionState {
            blocks: vec![
                CompressionBlock {
                    compress_call_id: "C1".into(),
                    ..block("b1", Tier::T1, true, &[])
                },
                CompressionBlock {
                    compress_call_id: "C0".into(),
                    ..block("b0", Tier::T1, false, &[])
                },
            ],
            ..crate::types::CompressionState::default()
        };
        let io = NodeIO {
            messages: msgs,
            state,
            ..NodeIO::default()
        };
        let out = hide_compress_calls(io, &PipelineContext::default()).messages;
        assert_eq!(ids(&out), ["c1", "r1", "o2", "o3"]);
        let v: Value = serde_json::from_str(&out[0].text).unwrap();
        assert_eq!(
            v["content"][0]["summary"],
            format!("{}…", "x".repeat(199)).as_str()
        );
    }

    fn big_cfg() -> Config {
        let mut cfg = Config::new(10_000);
        cfg.preserve_recent_messages = 0;
        cfg
    }

    #[test]
    fn truncate_gating() {
        let msgs = vec![result("r", "X", "Bash", &"x".repeat(8000)), user("u", "q")];
        let cfg = big_cfg();

        let r = truncate_large_tool_outputs(&msgs, 9000, &cfg, None);
        assert_eq!((r.messages.as_slice(), r.truncated_count), (&msgs[..], 0));

        let mut no_limit = cfg.clone();
        no_limit.model_context_limit = 0;
        let r = truncate_large_tool_outputs(&msgs, 99_999, &no_limit, None);
        assert_eq!(r.truncated_count, 0);
        let mut no_thr = cfg.clone();
        no_thr.truncate.threshold = 0.0;
        let r = truncate_large_tool_outputs(&msgs, 99_999, &no_thr, None);
        assert_eq!(r.truncated_count, 0);

        let r = truncate_large_tool_outputs(&[], 10_000, &cfg, None);
        assert!(r.messages.is_empty());

        let marked = vec![result(
            "r",
            "X",
            "Bash",
            &format!("{}{TRUNCATION_MARKER}", "x".repeat(8000)),
        )];
        let r = truncate_large_tool_outputs(&marked, 10_000, &cfg, None);
        assert_eq!(r.truncated_count, 0);

        let mut keep_tail = cfg.clone();
        keep_tail.preserve_recent_messages = 2;
        let r = truncate_large_tool_outputs(&msgs, 10_000, &keep_tail, None);
        assert_eq!(r.truncated_count, 0);

        let small = vec![result("r", "X", "Bash", &"x".repeat(3000))];
        let r = truncate_large_tool_outputs(&small, 10_000, &cfg, None);
        assert_eq!(r.truncated_count, 0);

        let huge: TokenCountFn = std::sync::Arc::new(|_| 5000);
        let short = vec![result("r", "X", "Bash", &"x".repeat(4000))];
        let r = truncate_large_tool_outputs(&short, 10_000, &cfg, Some(&huge));
        assert_eq!(r.truncated_count, 0);
        assert_eq!(r.messages, short);
    }

    #[test]
    fn truncate_cuts_largest_first_until_target() {
        let cfg = big_cfg();
        let y = "y".repeat(12_000);
        let msgs = vec![
            result("r1", "A", "Bash", &"x".repeat(8000)),
            result("r2", "B", "Bash", &y),
            user("u", "q"),
        ];
        let r = truncate_large_tool_outputs(&msgs, 10_000, &cfg, None);
        assert_eq!(r.truncated_count, 1);
        assert_eq!(r.messages[0], msgs[0]);
        let replaced = &r.messages[1].text;
        assert_eq!(*replaced, truncate_body(&y, 3000));
        assert_eq!(
            r.saved_tokens,
            3000 - crate::tokenize::default_count_tokens(replaced)
        );
    }

    #[test]
    fn truncate_body_shape() {
        let s = format!("{}{}{}", "h".repeat(2000), "m".repeat(10), "t".repeat(2000));
        assert_eq!(
            truncate_body(&s, 42),
            format!(
                "{}\n\n...[truncated for context space — original ~42 tokens]...\n\n{}",
                "h".repeat(2000),
                "t".repeat(2000)
            )
        );
    }

    #[test]
    fn emergency_truncate_node_gating() {
        let node = emergency_truncate_node();
        let io = NodeIO::default();
        let ctx = |limit, tc| PipelineContext {
            config: Config {
                model_context_limit: limit,
                ..big_cfg()
            },
            token_count: tc,
            count_tokens: None,
        };
        assert!(!node.enabled(&io, &ctx(0, 1_000_000)));
        assert!(!node.enabled(&io, &ctx(10_000, 9499)));
        assert!(node.enabled(&io, &ctx(10_000, 9500)));

        let io = NodeIO {
            messages: vec![result("r", "X", "Bash", &"x".repeat(8000))],
            ..NodeIO::default()
        };
        let out = node.run(io, &ctx(10_000, 10_000));
        assert_eq!(out.truncated_count, 1);
        assert!(out.messages[0].text.contains(TRUNCATION_MARKER));
    }

    #[test]
    fn truncate_result_serde_snake_and_legacy() {
        let tr = TruncateResult {
            messages: vec![user("u", "hi")],
            truncated_count: 1,
            saved_tokens: 500,
        };
        let snake = serde_json::to_string(&tr).unwrap();
        assert!(snake.contains("\"truncated_count\":1"), "{snake}");
        assert_eq!(serde_json::from_str::<TruncateResult>(&snake).unwrap(), tr);

        let legacy = r#"{"Messages":[{"ID":"u","Role":"user","ContentType":"text","Text":"hi"}],"TruncatedCount":1,"SavedTokens":500}"#;
        assert_eq!(serde_json::from_str::<TruncateResult>(legacy).unwrap(), tr);
    }
}
