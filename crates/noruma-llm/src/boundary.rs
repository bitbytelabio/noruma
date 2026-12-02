//! Compact-boundary markers that keep compaction non-destructive.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use super::types::{BLOCK_TOOL_RESULT, BLOCK_TOOL_USE, ContentBlock, Message, ROLE_USER};

/// Content-block type for compact boundaries.
pub const BLOCK_COMPACT_BOUNDARY: &str = "compact_boundary";

/// Payload of a compact boundary.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BoundaryMeta {
    /// `"auto"`, `"reactive"`, or `"manual"`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub trigger: String,
    /// Token count just before compaction.
    pub pre_tokens: i64,
    /// How many messages the summary condensed.
    #[serde(skip_serializing_if = "is_zero")]
    pub messages_summarized: i64,
    /// Skills re-injected after this boundary.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub active_skills: Vec<String>,
    /// TTSR rules re-injected after this boundary.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub active_rules: Vec<String>,
}

fn is_zero(n: &i64) -> bool {
    *n == 0
}

/// Builds a user message holding only the marker block.
pub fn boundary_message(meta: &BoundaryMeta) -> Message {
    let payload = serde_json::to_string(meta)
        .ok()
        .and_then(|s| RawValue::from_string(s).ok());
    Message::new(
        ROLE_USER,
        vec![ContentBlock {
            r#type: BLOCK_COMPACT_BOUNDARY.into(),
            input: payload,
            ..Default::default()
        }],
    )
}

/// Parses boundary metadata from the object form or legacy bare integer pre-token count.
pub fn parse_boundary_meta(m: &Message) -> (BoundaryMeta, bool) {
    if !is_boundary_marker(m) {
        return (BoundaryMeta::default(), false);
    }
    let Some(raw) = m.blocks()[0].input.as_deref().map(RawValue::get) else {
        return (BoundaryMeta::default(), true);
    };
    if let Ok(meta) = serde_json::from_str::<BoundaryMeta>(raw) {
        return (meta, true);
    }
    if let Ok(pre) = serde_json::from_str::<i64>(raw) {
        return (
            BoundaryMeta {
                pre_tokens: pre,
                ..Default::default()
            },
            true,
        );
    }
    (BoundaryMeta::default(), true)
}

/// Returns true when `m` is a single-block compact boundary marker.
pub fn is_boundary_marker(m: &Message) -> bool {
    let b = m.blocks();
    b.len() == 1 && b[0].r#type == BLOCK_COMPACT_BOUNDARY
}

/// Index of the last boundary marker, or `-1` when there is none.
pub fn last_boundary_index(msgs: &[Message]) -> i64 {
    msgs.iter()
        .rposition(is_boundary_marker)
        .map_or(-1, |i| i64::try_from(i).unwrap_or(i64::MAX))
}

/// Slice starting at the last boundary marker (inclusive), or all messages if none.
pub fn messages_after_boundary(msgs: &[Message]) -> &[Message] {
    match msgs.iter().rposition(is_boundary_marker) {
        Some(i) => &msgs[i..],
        None => msgs,
    }
}

/// Working message slice with boundary markers removed and unpaired tool blocks dropped.
pub fn messages_for_api(msgs: &[Message]) -> Vec<Message> {
    let out: Vec<Message> = messages_after_boundary(msgs)
        .iter()
        .filter(|m| !is_boundary_marker(m))
        .cloned()
        .collect();
    pair_tool_blocks(&out)
}

/// Drops `tool_use` without a matching `tool_result` and vice versa, then drops empty messages.
pub fn pair_tool_blocks(msgs: &[Message]) -> Vec<Message> {
    let mut use_ids = HashSet::new();
    let mut res_ids = HashSet::new();
    for b in msgs.iter().flat_map(Message::blocks) {
        if b.r#type == BLOCK_TOOL_USE {
            use_ids.insert(b.id.as_str());
        } else if b.r#type == BLOCK_TOOL_RESULT {
            res_ids.insert(b.tool_use_id.as_str());
        }
    }
    msgs.iter()
        .filter_map(|m| {
            let kept: Vec<ContentBlock> = m
                .blocks()
                .iter()
                .filter(|b| {
                    !(b.r#type == BLOCK_TOOL_USE && !res_ids.contains(b.id.as_str())
                        || b.r#type == BLOCK_TOOL_RESULT
                            && !use_ids.contains(b.tool_use_id.as_str()))
                })
                .cloned()
                .collect();
            (!kept.is_empty()).then(|| Message::new(m.role.clone(), kept))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ROLE_ASSISTANT, text_block, tool_result_text, user_text};

    #[test]
    fn meta_round_trip_and_legacy() {
        let meta = BoundaryMeta {
            trigger: "auto".into(),
            pre_tokens: 9,
            ..Default::default()
        };
        let m = boundary_message(&meta);
        assert_eq!(
            m.blocks()[0].input.as_deref().map(RawValue::get),
            Some(r#"{"trigger":"auto","pre_tokens":9}"#)
        );
        assert_eq!(parse_boundary_meta(&m), (meta, true));
        let mut legacy = m.clone();
        if let Some(c) = legacy.content.as_mut() {
            c[0].input = RawValue::from_string("42".into()).ok();
        }
        assert_eq!(parse_boundary_meta(&legacy).0.pre_tokens, 42);
        assert!(!parse_boundary_meta(&user_text("x")).1);
    }

    #[test]
    fn for_api_drops_markers_and_orphans() {
        let tu = ContentBlock {
            r#type: BLOCK_TOOL_USE.into(),
            id: "c1".into(),
            ..Default::default()
        };
        let msgs = vec![
            user_text("old"),
            boundary_message(&BoundaryMeta::default()),
            Message::new(ROLE_USER, vec![tool_result_text("gone", "x", false)]),
            Message::new(ROLE_ASSISTANT, vec![text_block("a"), tu]),
            Message::new(ROLE_USER, vec![tool_result_text("c1", "ok", false)]),
        ];
        assert_eq!(last_boundary_index(&msgs), 1);
        let api = messages_for_api(&msgs);
        assert_eq!(
            api.len(),
            2,
            "orphan result message dropped, pair kept: {api:?}"
        );
    }
}
