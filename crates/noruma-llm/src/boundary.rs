//! Compact-boundary markers that keep compaction non-destructive.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::types::{ContentBlock, Message, Role};

/// Payload of a compact boundary.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BoundaryMeta {
    /// `"auto"`, `"reactive"`, or `"manual"`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub trigger: String,
    /// Token count just before compaction.
    pub pre_tokens: u64,
    /// How many messages the summary condensed.
    #[serde(skip_serializing_if = "is_zero")]
    pub messages_summarized: usize,
    /// Skills re-injected after this boundary.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub active_skills: Vec<String>,
    /// TTSR rules re-injected after this boundary.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub active_rules: Vec<String>,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// Builds a user message holding only the marker block.
#[must_use]
pub fn boundary_message(meta: &BoundaryMeta) -> Message {
    let payload = serde_json::to_string(meta)
        .ok()
        .and_then(|s| RawValue::from_string(s).ok());
    Message::new(
        Role::User,
        vec![ContentBlock::CompactBoundary { input: payload }],
    )
}

/// Parses boundary metadata from the object form or legacy bare integer pre-token count.
/// Returns `None` when `m` is not a compact boundary marker.
#[must_use]
pub fn parse_boundary_meta(m: &Message) -> Option<BoundaryMeta> {
    let [ContentBlock::CompactBoundary { input }] = m.blocks() else {
        return None;
    };
    let Some(raw) = input.as_deref().map(RawValue::get) else {
        return Some(BoundaryMeta::default());
    };
    if let Ok(meta) = serde_json::from_str::<BoundaryMeta>(raw) {
        return Some(meta);
    }
    if let Ok(pre) = serde_json::from_str::<u64>(raw) {
        return Some(BoundaryMeta {
            pre_tokens: pre,
            ..Default::default()
        });
    }
    Some(BoundaryMeta::default())
}

/// Returns `true` when `m` is a single-block compact boundary marker.
#[must_use]
pub fn is_boundary_marker(m: &Message) -> bool {
    matches!(m.blocks(), [ContentBlock::CompactBoundary { .. }])
}

/// Index of the last boundary marker, or `None` when there is none.
#[must_use]
pub fn last_boundary_index(msgs: &[Message]) -> Option<usize> {
    msgs.iter().rposition(is_boundary_marker)
}

/// Slice starting at the last boundary marker (inclusive), or all messages if none.
#[must_use]
pub fn messages_after_boundary(msgs: &[Message]) -> &[Message] {
    match last_boundary_index(msgs) {
        Some(i) => &msgs[i..],
        None => msgs,
    }
}

/// Working message slice with boundary markers removed and unpaired tool blocks dropped.
#[must_use]
pub fn messages_for_api(msgs: &[Message]) -> Vec<Message> {
    api_view(msgs).into_owned()
}

/// Borrow the active suffix unless tool adjacency needs repair.
#[must_use]
pub fn api_view(msgs: &[Message]) -> Cow<'_, [Message]> {
    let start = last_boundary_index(msgs).map_or(0, |i| i + 1);
    paired_for_wire(&msgs[start..])
}

/// Pairs each assistant turn's `tool_use` blocks with their results, placing the results first
/// in the next user message; drops unanswered calls, misplaced or duplicate results, and empty
/// messages.
///
/// A turn is an assistant message plus the messages up to the next assistant message. A call
/// with an empty or repeated id is dropped; the first result for each call anywhere in its turn
/// is kept, every other result is dropped. Strict OpenAI-compatible providers reject a history
/// where a call is not immediately followed by its results.
#[must_use]
pub fn pair_tool_blocks(msgs: &[Message]) -> Vec<Message> {
    let mut out = Vec::with_capacity(msgs.len());
    let first_assistant = msgs
        .iter()
        .position(|m| m.role == Role::Assistant)
        .unwrap_or(msgs.len());
    // Results before any call are orphans.
    for m in &msgs[..first_assistant] {
        push_without_results(&mut out, m, Vec::new());
    }
    let mut i = first_assistant;
    while i < msgs.len() {
        let assistant = &msgs[i];
        let end = msgs[i + 1..]
            .iter()
            .position(|m| m.role == Role::Assistant)
            .map_or(msgs.len(), |p| i + 1 + p);
        let window = &msgs[i + 1..end];

        let mut wanted: Vec<&str> = Vec::new();
        for b in assistant.blocks() {
            if let ContentBlock::ToolUse { id, .. } = b
                && !id.is_empty()
                && !wanted.contains(&id.as_str())
            {
                wanted.push(id);
            }
        }
        let mut found: Vec<Option<&ContentBlock>> = vec![None; wanted.len()];
        for b in window.iter().flat_map(Message::blocks) {
            if let ContentBlock::ToolResult { tool_use_id, .. } = b
                && let Some(k) = wanted.iter().position(|w| *w == tool_use_id)
                && found[k].is_none()
            {
                found[k] = Some(b);
            }
        }

        let mut placed: Vec<&str> = Vec::new();
        let mut results = Vec::new();
        let kept: Vec<ContentBlock> = assistant
            .blocks()
            .iter()
            .filter(|b| match b {
                ContentBlock::ToolUse { id, .. } => {
                    let Some(k) = wanted.iter().position(|w| *w == id) else {
                        return false;
                    };
                    let Some(res) = found[k] else {
                        return false;
                    };
                    if placed.contains(&id.as_str()) {
                        return false;
                    }
                    placed.push(id);
                    results.push(res.clone());
                    true
                }
                ContentBlock::ToolResult { .. } => false,
                _ => true,
            })
            .cloned()
            .collect();
        if !kept.is_empty() {
            out.push(Message::new(assistant.role.clone(), kept));
        }

        let mut rest = window;
        if !results.is_empty() {
            match window.first() {
                Some(first) if first.role == Role::User => {
                    push_without_results(&mut out, first, results);
                    rest = &window[1..];
                }
                _ => out.push(Message::new(Role::User, results)),
            }
        }
        for m in rest {
            push_without_results(&mut out, m, Vec::new());
        }
        i = end;
    }
    out
}

/// Pushes `m` with `lead` in front of its blocks and every `tool_result` removed; an empty
/// result is not pushed.
fn push_without_results(out: &mut Vec<Message>, m: &Message, mut lead: Vec<ContentBlock>) {
    lead.extend(
        m.blocks()
            .iter()
            .filter(|b| !matches!(b, ContentBlock::ToolResult { .. }))
            .cloned(),
    );
    if !lead.is_empty() {
        out.push(Message::new(m.role.clone(), lead));
    }
}

/// Reports whether `msgs` already has the shape [`pair_tool_blocks`] produces: every assistant
/// `tool_use` id is non-empty and unique within its message, the very next message is a user
/// message whose leading blocks are exactly the results for those ids (any order), and no
/// `tool_result` appears anywhere else. Allocates nothing.
#[must_use]
pub fn tool_blocks_paired(msgs: &[Message]) -> bool {
    for (i, m) in msgs.iter().enumerate() {
        let blocks = m.blocks();
        if blocks.is_empty() {
            return false;
        }
        if m.role == Role::Assistant {
            let mut calls = 0;
            for (k, b) in blocks.iter().enumerate() {
                match b {
                    ContentBlock::ToolUse { id, .. } => {
                        if id.is_empty() || blocks[..k].iter().any(|p| tool_use_id_is(p, id)) {
                            return false;
                        }
                        calls += 1;
                    }
                    ContentBlock::ToolResult { .. } => return false,
                    _ => {}
                }
            }
            if calls == 0 {
                continue;
            }
            let Some(next) = msgs.get(i + 1).filter(|n| n.role == Role::User) else {
                return false;
            };
            let lead = &next.blocks()[..leading_results(next)];
            if lead.len() != calls {
                return false;
            }
            for (k, r) in lead.iter().enumerate() {
                let ContentBlock::ToolResult { tool_use_id, .. } = r else {
                    return false;
                };
                if !blocks.iter().any(|b| tool_use_id_is(b, tool_use_id))
                    || lead[..k].iter().any(|p| result_id_is(p, tool_use_id))
                {
                    return false;
                }
            }
        } else {
            let lead = leading_results(m);
            let total = blocks
                .iter()
                .filter(|b| matches!(b, ContentBlock::ToolResult { .. }))
                .count();
            if total != lead {
                return false;
            }
            // A leading run was matched against the calls by the assistant right before it.
            let answers_calls = i > 0
                && m.role == Role::User
                && msgs[i - 1].role == Role::Assistant
                && msgs[i - 1].has_tool_uses();
            if lead > 0 && !answers_calls {
                return false;
            }
        }
    }
    true
}

/// `msgs` as a provider may send it: borrowed when [`tool_blocks_paired`] holds, else repaired
/// by [`pair_tool_blocks`].
#[must_use]
pub fn paired_for_wire(msgs: &[Message]) -> Cow<'_, [Message]> {
    if tool_blocks_paired(msgs) {
        Cow::Borrowed(msgs)
    } else {
        tracing::debug!("[llm] repaired tool_use/tool_result adjacency");
        Cow::Owned(pair_tool_blocks(msgs))
    }
}

fn leading_results(m: &Message) -> usize {
    m.blocks()
        .iter()
        .take_while(|b| matches!(b, ContentBlock::ToolResult { .. }))
        .count()
}

fn tool_use_id_is(b: &ContentBlock, want: &str) -> bool {
    matches!(b, ContentBlock::ToolUse { id, .. } if id == want)
}

fn result_id_is(b: &ContentBlock, want: &str) -> bool {
    matches!(b, ContentBlock::ToolResult { tool_use_id, .. } if tool_use_id == want)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meta_round_trip_and_legacy() {
        let meta = BoundaryMeta {
            trigger: "auto".into(),
            pre_tokens: 9,
            ..Default::default()
        };
        let m = boundary_message(&meta);
        assert!(matches!(
            &m.blocks()[0],
            ContentBlock::CompactBoundary { input: Some(raw) }
                if raw.get() == r#"{"trigger":"auto","pre_tokens":9}"#
        ));
        assert_eq!(parse_boundary_meta(&m), Some(meta));

        let legacy = Message::new(
            Role::User,
            vec![ContentBlock::CompactBoundary {
                input: RawValue::from_string("42".into()).ok(),
            }],
        );
        assert_eq!(parse_boundary_meta(&legacy).map(|b| b.pre_tokens), Some(42));
        assert_eq!(parse_boundary_meta(&Message::user_text("x")), None);
    }

    #[test]
    fn for_api_drops_markers_and_orphans() {
        let tu = ContentBlock::tool_use("c1", "", None);
        let msgs = vec![
            Message::user_text("old"),
            boundary_message(&BoundaryMeta::default()),
            Message::new(
                Role::User,
                vec![ContentBlock::tool_result_text("gone", "x", false)],
            ),
            Message::new(Role::Assistant, vec![ContentBlock::text("a"), tu]),
            Message::new(
                Role::User,
                vec![ContentBlock::tool_result_text("c1", "ok", false)],
            ),
        ];
        assert_eq!(last_boundary_index(&msgs), Some(1));
        let api = messages_for_api(&msgs);
        assert_eq!(
            api.len(),
            2,
            "orphan result message dropped, pair kept: {api:?}"
        );
    }

    fn a(blocks: Vec<ContentBlock>) -> Message {
        Message::new(Role::Assistant, blocks)
    }

    fn u(blocks: Vec<ContentBlock>) -> Message {
        Message::new(Role::User, blocks)
    }

    fn call(id: &str) -> ContentBlock {
        ContentBlock::tool_use(id, "t", None)
    }

    fn res(id: &str) -> ContentBlock {
        ContentBlock::tool_result_text(id, "ok", false)
    }

    fn txt(s: &str) -> ContentBlock {
        ContentBlock::text(s)
    }

    fn repaired(input: &[Message], want: &[Message]) {
        assert!(
            !tool_blocks_paired(input),
            "input already paired: {input:?}"
        );
        let got = pair_tool_blocks(input);
        assert_eq!(got, want);
        assert!(tool_blocks_paired(&got), "output not paired: {got:?}");
    }

    #[test]
    fn summary_between_call_and_result_moves_after_results() {
        repaired(
            &[
                a(vec![call("c1")]),
                u(vec![txt("summary")]),
                u(vec![res("c1")]),
            ],
            &[a(vec![call("c1")]), u(vec![res("c1"), txt("summary")])],
        );
    }

    #[test]
    fn split_parallel_results_are_joined() {
        repaired(
            &[
                a(vec![call("c1"), call("c2")]),
                u(vec![res("c1")]),
                u(vec![txt("note")]),
                u(vec![res("c2")]),
            ],
            &[
                a(vec![call("c1"), call("c2")]),
                u(vec![res("c1"), res("c2")]),
                u(vec![txt("note")]),
            ],
        );
    }

    #[test]
    fn ids_repeated_across_turns_pair_per_turn() {
        repaired(
            &[
                a(vec![call("c1")]),
                u(vec![res("c1")]),
                a(vec![txt("x"), call("c1")]),
                u(vec![txt("y")]),
            ],
            &[
                a(vec![call("c1")]),
                u(vec![res("c1")]),
                a(vec![txt("x")]),
                u(vec![txt("y")]),
            ],
        );
    }

    #[test]
    fn empty_ids_are_dropped() {
        repaired(&[a(vec![call("")]), u(vec![res("")])], &[]);
    }

    #[test]
    fn result_after_the_next_assistant_is_dropped() {
        repaired(
            &[
                a(vec![txt("a"), call("c1")]),
                a(vec![txt("b")]),
                u(vec![res("c1")]),
            ],
            &[a(vec![txt("a")]), a(vec![txt("b")])],
        );
    }

    #[test]
    fn well_formed_history_is_unchanged() {
        let msgs = vec![
            u(vec![txt("go")]),
            a(vec![txt("t"), call("c1"), call("c2")]),
            u(vec![res("c1"), res("c2"), txt("more")]),
            a(vec![txt("done")]),
        ];
        assert!(tool_blocks_paired(&msgs));
        assert_eq!(pair_tool_blocks(&msgs), msgs);
    }
}
