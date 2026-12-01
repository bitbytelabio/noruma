//! Ports `prune.go`, `sync.go`, `hideconsumed.go` and `truncate.go`: the pipeline stages that
//! shape the view.

use std::collections::{HashMap, HashSet};

use serde::Serialize;
use serde_json::Value;

use super::boundaries::compute_turn_groups;
use super::refs::{atoi_lossy, clone_state, covered_message_ids, summary_message_id};
use super::tokenize::counter;
use super::types::{
    BLOCKED_REF, COMPRESS_TOOL_NAME, CT_REASONING, CT_TEXT, CT_TOOL_CALL, CT_TOOL_RESULT,
    CompressionBlock, Config, CoreMessage, KEEP_LAST_ORPHANED, NodeFunc, NodeIO, PipelineContext,
    PipelineNode, ROLE_ASSISTANT, ROLE_USER, SUMMARY_HEADER, SUMMARY_ID_PREFIX, SUMMARY_STUB_CHARS,
    TRUNCATION_MARKER, TokenCountFn, rune_len, sl,
};

pub(crate) fn is_rendered_summary_message(m: &CoreMessage) -> bool {
    m.id.starts_with(SUMMARY_ID_PREFIX)
        && m.role == ROLE_USER
        && m.content_type == CT_TEXT
        && m.text.starts_with(SUMMARY_HEADER)
}

/// Mirrors `isAssistantAct`.
pub(crate) fn is_assistant_act(m: &CoreMessage) -> bool {
    m.role == ROLE_ASSISTANT && (m.content_type == CT_TEXT || m.content_type == CT_TOOL_CALL)
}

/// Mirrors `ArchiveTag`.
pub fn archive_tag(b: &CompressionBlock) -> String {
    format!(
        "<noa-archive block=\"{}\" tier=\"{}\" range=\"{}-{}\" path=\"{}\"/>",
        b.block_id, b.tier, b.start_ref, b.end_ref, b.archive_path
    )
}

/// Mirrors `RenderSummaryMessage`.
pub fn render_summary_message(b: &CompressionBlock) -> CoreMessage {
    let mut text = String::from(SUMMARY_HEADER);
    if !b.topic.is_empty() {
        text.push_str(" — ");
        text.push_str(&b.topic);
    }
    let s = b.summary.trim();
    if !s.is_empty() {
        text.push('\n');
        text.push_str(s);
    }
    text.push_str("\n\n");
    text.push_str(&archive_tag(b));
    CoreMessage {
        id: summary_message_id(&b.block_id),
        role: ROLE_USER.into(),
        content_type: CT_TEXT.into(),
        text,
        ..CoreMessage::default()
    }
}

/// Mirrors `prune`: every compressed range is replaced by its summary.
fn prune(mut io: NodeIO, _: &PipelineContext) -> NodeIO {
    let covered_map = covered_message_ids(&io.state);
    if covered_map.is_empty() {
        return io;
    }
    let msgs = io.messages.take().unwrap_or_default();
    let mut covered: HashSet<String> = covered_map.into_keys().collect();
    keep_reasoning_for_visible_turns(&msgs, &mut covered);
    keep_compress_pairs_whole(&msgs, &mut covered);

    let mut index_of: HashMap<&str, usize> = HashMap::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        if !m.id.is_empty() {
            index_of.entry(m.id.as_str()).or_insert(i);
        }
    }
    let first_user = msgs.iter().position(|m| m.role == ROLE_USER);

    struct Anchor<'a> {
        insert_at: usize,
        block: &'a CompressionBlock,
        num: i64,
    }
    let mut anchors = Vec::new();
    let mut anchored_summary_ids = HashSet::new();
    for b in io.state.blocks().iter().filter(|b| b.active) {
        let sid = summary_message_id(&b.block_id);
        let insert_at = if let Some(&i) = index_of.get(sid.as_str()) {
            anchored_summary_ids.insert(sid);
            i
        } else {
            b.effective()
                .iter()
                .filter_map(|id| index_of.get(id.as_str()))
                .min()
                .copied()
                .unwrap_or(0)
        };
        let num = atoi_lossy(b.block_id.strip_prefix('b').unwrap_or(&b.block_id));
        anchors.push(Anchor {
            insert_at,
            block: b,
            num,
        });
    }
    anchors.sort_by(|a, b| a.insert_at.cmp(&b.insert_at).then(a.num.cmp(&b.num)));

    let mut out = Vec::with_capacity(msgs.len() + anchors.len());
    let mut next = 0;
    for (i, m) in msgs.iter().enumerate() {
        while next < anchors.len() && anchors[next].insert_at == i {
            out.push(render_summary_message(anchors[next].block));
            next += 1;
        }
        if Some(i) == first_user
            || (!covered.contains(&m.id) && !anchored_summary_ids.contains(&m.id))
        {
            out.push(m.clone());
        }
    }
    for a in &anchors[next..] {
        out.push(render_summary_message(a.block));
    }
    let out = strip_orphaned_tool_calls(out);
    let out = strip_orphaned_tool_results(out);
    io.messages = Some(strip_orphaned_reasoning(out));
    io
}

fn strip_orphaned_tool_calls(msgs: Vec<CoreMessage>) -> Vec<CoreMessage> {
    let have_result: HashSet<String> = msgs
        .iter()
        .filter(|m| m.content_type == CT_TOOL_RESULT && !m.tool_call_id.is_empty())
        .map(|m| m.tool_call_id.clone())
        .collect();
    msgs.into_iter()
        .filter(|m| {
            !(m.content_type == CT_TOOL_CALL
                && !m.tool_call_id.is_empty()
                && m.tool_name != COMPRESS_TOOL_NAME
                && !have_result.contains(&m.tool_call_id))
        })
        .collect()
}

fn strip_orphaned_tool_results(msgs: Vec<CoreMessage>) -> Vec<CoreMessage> {
    let have_call: HashSet<String> = msgs
        .iter()
        .filter(|m| m.content_type == CT_TOOL_CALL && !m.tool_call_id.is_empty())
        .map(|m| m.tool_call_id.clone())
        .collect();
    msgs.into_iter()
        .filter(|m| {
            !(m.content_type == CT_TOOL_RESULT
                && !m.tool_call_id.is_empty()
                && !have_call.contains(&m.tool_call_id))
        })
        .collect()
}

fn strip_orphaned_reasoning(msgs: Vec<CoreMessage>) -> Vec<CoreMessage> {
    let mut keep = vec![true; msgs.len()];
    let mut i = 0;
    while i < msgs.len() {
        if msgs[i].content_type != CT_REASONING {
            i += 1;
            continue;
        }
        let run_start = i;
        while i < msgs.len() && msgs[i].content_type == CT_REASONING {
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

fn keep_reasoning_for_visible_turns(msgs: &[CoreMessage], covered: &mut HashSet<String>) {
    for g in sl(&compute_turn_groups(msgs)) {
        let reasoning = sl(&g.reasoning_idx);
        if reasoning.is_empty() {
            continue;
        }
        if !sl(&g.act_idx)
            .iter()
            .any(|&i| !covered.contains(&msgs[i as usize].id))
        {
            continue;
        }
        for &i in reasoning {
            covered.remove(&msgs[i as usize].id);
        }
    }
}

fn keep_compress_pairs_whole(msgs: &[CoreMessage], covered: &mut HashSet<String>) {
    let mut call_msg: HashMap<&str, &str> = HashMap::new();
    let mut result_msg: HashMap<&str, &str> = HashMap::new();
    for m in msgs {
        if m.content_type == CT_TOOL_CALL
            && m.tool_name == COMPRESS_TOOL_NAME
            && !m.tool_call_id.is_empty()
        {
            call_msg.insert(&m.tool_call_id, &m.id);
        } else if m.content_type == CT_TOOL_RESULT && !m.tool_call_id.is_empty() {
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

/// Mirrors `pruneNode`.
pub(crate) fn prune_node() -> Box<dyn PipelineNode> {
    Box::new(NodeFunc {
        name: "prune",
        enabled: Some(|io, _| !io.state.blocks().is_empty()),
        run: prune,
    })
}

/// Mirrors `syncBlocks`: block liveness against the messages present.
fn sync_blocks(mut io: NodeIO, _: &PipelineContext) -> NodeIO {
    let mut state = clone_state(&io.state);
    let msgs = sl(&io.messages);
    let mut present = HashSet::with_capacity(msgs.len());
    let mut live_refs = HashSet::with_capacity(msgs.len());
    for m in msgs.iter().filter(|m| !m.id.is_empty()) {
        present.insert(m.id.clone());
        if let Some(r) = state.message_refs.by_raw.get(&m.id)
            && r != BLOCKED_REF
        {
            live_refs.insert(r.clone());
        }
    }
    if state.token_snapshot.len() != live_refs.len() {
        state.token_snapshot.retain(|r, _| live_refs.contains(r));
    }
    let consumed: HashSet<String> = state
        .blocks()
        .iter()
        .flat_map(|b| b.direct_blocks().iter().cloned())
        .collect();
    for b in state.blocks.iter_mut().flatten() {
        b.active = !consumed.contains(&b.block_id)
            && (present.contains(&summary_message_id(&b.block_id))
                || b.effective().iter().any(|id| present.contains(id)));
    }
    io.state = state;
    io
}

/// Mirrors `syncBlocksNode`.
pub(crate) fn sync_blocks_node() -> Box<dyn PipelineNode> {
    Box::new(NodeFunc {
        name: "sync-blocks",
        enabled: Some(|io, _| !io.state.blocks().is_empty() || !io.state.token_snapshot.is_empty()),
        run: sync_blocks,
    })
}

fn is_compress_call(m: &CoreMessage) -> bool {
    m.content_type == CT_TOOL_CALL
        && m.tool_name == COMPRESS_TOOL_NAME
        && !m.tool_call_id.is_empty()
}

/// Mirrors `hideCompressCalls`: drops the calls of gone blocks, stubs the rest.
fn hide_compress_calls(mut io: NodeIO, _: &PipelineContext) -> NodeIO {
    let mut all_block_calls = HashSet::new();
    let mut active_calls = HashSet::new();
    for b in io
        .state
        .blocks()
        .iter()
        .filter(|b| !b.compress_call_id.is_empty())
    {
        all_block_calls.insert(b.compress_call_id.as_str());
        if b.active {
            active_calls.insert(b.compress_call_id.as_str());
        }
    }
    let msgs = sl(&io.messages);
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
    let keep = |id: &str| active_calls.contains(id) || orphan_keep.contains(id);
    let drop: HashSet<&str> = msgs
        .iter()
        .filter(|m| is_compress_call(m) && !keep(&m.tool_call_id))
        .map(|m| m.tool_call_id.as_str())
        .collect();
    let mut out = Vec::with_capacity(msgs.len());
    for m in msgs {
        if !m.tool_call_id.is_empty() && drop.contains(m.tool_call_id.as_str()) {
            continue;
        }
        let mut m = m.clone();
        if is_compress_call(&m) {
            m.text = compact_compress_text(&m.text);
        }
        out.push(m);
    }
    io.messages = Some(out);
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

/// Mirrors `stubSummary`: `Some(stub)` when the summary is over the stub length.
pub(crate) fn stub_summary(s: &str) -> Option<String> {
    if s.chars().count() <= SUMMARY_STUB_CHARS {
        return None;
    }
    let mut stub: String = s.chars().take(SUMMARY_STUB_CHARS - 1).collect();
    stub.push('…');
    Some(stub)
}

/// Mirrors `hideCompressCallsNode`.
pub(crate) fn hide_compress_calls_node() -> Box<dyn PipelineNode> {
    Box::new(NodeFunc {
        name: "hide-compress-calls",
        enabled: Some(|io, _| {
            sl(&io.messages)
                .iter()
                .any(|m| m.content_type == CT_TOOL_CALL && m.tool_name == COMPRESS_TOOL_NAME)
        }),
        run: hide_compress_calls,
    })
}

const TRUNCATE_MIN_OUTPUT_TOKENS: i64 = 1000;
const TRUNCATE_KEEP_PREFIX_CHARS: usize = 2000;
const TRUNCATE_KEEP_SUFFIX_CHARS: usize = 2000;

/// Mirrors `TruncateResult`.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct TruncateResult {
    #[serde(rename = "Messages")]
    pub messages: Option<Vec<CoreMessage>>,
    #[serde(rename = "TruncatedCount")]
    pub truncated_count: i64,
    #[serde(rename = "SavedTokens")]
    pub saved_tokens: i64,
}

/// Mirrors `TruncateLargeToolOutputs`: the mechanical last resort. `msgs` is a Go slice (nil =
/// `None`), returned as given when nothing is cut.
pub fn truncate_large_tool_outputs(
    msgs: Option<&[CoreMessage]>,
    token_count: i64,
    cfg: &Config,
    count: Option<&TokenCountFn>,
) -> TruncateResult {
    let count = counter(count);
    let unchanged = || TruncateResult {
        messages: msgs.map(<[_]>::to_vec),
        ..TruncateResult::default()
    };
    let limit = cfg.model_context_limit;
    if limit <= 0 || cfg.truncate.threshold <= 0.0 {
        return unchanged();
    }
    let threshold = (cfg.truncate.threshold * limit as f64) as i64;
    if token_count < threshold {
        return unchanged();
    }
    let target = (threshold as f64 * 0.9) as i64;
    let list = msgs.unwrap_or(&[]);
    let cutoff = list.len() as i64 - cfg.preserve_recent_messages.max(0);
    let mut candidates = Vec::new();
    for (i, m) in list.iter().enumerate() {
        if i as i64 >= cutoff {
            break;
        }
        if m.content_type != CT_TOOL_RESULT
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
    let mut out = list.to_vec();
    let (mut saved, mut truncated) = (0i64, 0i64);
    for (idx, tokens) in candidates {
        if token_count.wrapping_sub(saved) <= target {
            break;
        }
        let orig = &out[idx].text;
        if rune_len(orig) <= (TRUNCATE_KEEP_PREFIX_CHARS + TRUNCATE_KEEP_SUFFIX_CHARS) as i64 {
            continue;
        }
        let replaced = truncate_body(orig, tokens);
        saved = saved.wrapping_add(tokens.wrapping_sub(count(&replaced)));
        out[idx].text = replaced;
        truncated += 1;
    }
    if truncated == 0 {
        return unchanged();
    }
    TruncateResult {
        messages: Some(out),
        truncated_count: truncated,
        saved_tokens: saved,
    }
}

pub(crate) fn truncate_body(s: &str, tokens: i64) -> String {
    let r: Vec<char> = s.chars().collect();
    let head: String = r[..TRUNCATE_KEEP_PREFIX_CHARS].iter().collect();
    let tail: String = r[r.len() - TRUNCATE_KEEP_SUFFIX_CHARS..].iter().collect();
    format!("{head}\n\n...{TRUNCATION_MARKER} — original ~{tokens} tokens]...\n\n{tail}")
}

/// Mirrors `emergencyTruncateNode`.
pub(crate) fn emergency_truncate_node() -> Box<dyn PipelineNode> {
    Box::new(NodeFunc {
        name: "emergency-truncate",
        enabled: Some(|_, ctx| {
            let limit = ctx.config.model_context_limit;
            limit > 0 && ctx.token_count >= (ctx.config.truncate.threshold * limit as f64) as i64
        }),
        run: |mut io, ctx| {
            let r = truncate_large_tool_outputs(
                io.messages.as_deref(),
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
