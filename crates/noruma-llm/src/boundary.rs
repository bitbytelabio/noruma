//! Compact-boundary markers that keep compaction non-destructive.

use std::collections::HashSet;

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
    let out: Vec<Message> = messages_after_boundary(msgs)
        .iter()
        .filter(|m| !is_boundary_marker(m))
        .cloned()
        .collect();
    pair_tool_blocks(&out)
}

/// Drops `tool_use` without a matching `tool_result` and vice versa, then drops empty messages.
#[must_use]
pub fn pair_tool_blocks(msgs: &[Message]) -> Vec<Message> {
    let mut use_ids = HashSet::new();
    let mut res_ids = HashSet::new();
    for b in msgs.iter().flat_map(Message::blocks) {
        match b {
            ContentBlock::ToolUse { id, .. } => {
                use_ids.insert(id.as_str());
            }
            ContentBlock::ToolResult { tool_use_id, .. } => {
                res_ids.insert(tool_use_id.as_str());
            }
            _ => {}
        }
    }
    msgs.iter()
        .filter_map(|m| {
            let kept: Vec<ContentBlock> = m
                .blocks()
                .iter()
                .filter(|b| match b {
                    ContentBlock::ToolUse { id, .. } => res_ids.contains(id.as_str()),
                    ContentBlock::ToolResult { tool_use_id, .. } => {
                        use_ids.contains(tool_use_id.as_str())
                    }
                    _ => true,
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
}
