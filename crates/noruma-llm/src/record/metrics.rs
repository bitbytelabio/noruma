//! Per-call context-size telemetry.
//!
//! Computes deterministic byte sizes and counts of an assembled [`CompletionRequest`] without
//! retaining any prompt, tool, or message content.

use std::io;

use serde::{Deserialize, Serialize};

use crate::{CompletionRequest, Role};

/// Size-only measurements of an assembled [`CompletionRequest`].
/// Never retains any prompt, tool, or message content.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextMetrics {
    /// Number of tool schemas in the request.
    pub tool_count: i64,
    /// Number of messages in the request.
    pub message_count: i64,
    /// Byte length of the static system prompt prefix (joined with `"\n\n"`).
    pub system_static_bytes: i64,
    /// Byte length of the dynamic system prompt suffix after `dynamic_boundary`.
    pub system_dynamic_bytes: i64,
    /// Serialized JSON byte length of `req.tools` (`0` when empty).
    pub tools_bytes: i64,
    /// Sum of serialized JSON byte lengths of `user`-role messages.
    pub messages_user_bytes: i64,
    /// Sum of serialized JSON byte lengths of `assistant`-role messages.
    pub messages_assistant_bytes: i64,
    /// Sum of serialized JSON byte lengths of messages with any other role.
    pub messages_other_bytes: i64,
    /// Serialized JSON byte length of `tool_result` content blocks (informational subset).
    pub tool_result_bytes: i64,
    /// Serialized JSON byte length of the final message (`0` when no messages).
    pub last_message_bytes: i64,
}

/// Counts the bytes written to it.
struct ByteCount(usize);

impl io::Write for ByteCount {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }

    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        self.0 += buf.len();
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Byte length of `value`'s JSON encoding, `0` when it cannot be encoded.
fn json_bytes<T: Serialize + ?Sized>(value: &T) -> i64 {
    let mut n = ByteCount(0);
    serde_json::to_writer(&mut n, value).map_or(0, |()| n.0 as i64)
}

/// Computes deterministic byte sizes and counts for `req` without retaining
/// any content; sizes are the byte lengths of the JSON encodings.
pub fn measure_context(req: &CompletionRequest) -> ContextMetrics {
    let mut m = ContextMetrics::default();

    // 1. System prompt bytes (split at dynamic_boundary when > 0, else single static block).
    if !req.system.is_empty() {
        if let Some(boundary) = req.dynamic_boundary.filter(|&b| b > 0) {
            let b = boundary.min(req.system.len());
            m.system_static_bytes = joined_segment_bytes(&req.system[..b]);
            m.system_dynamic_bytes = joined_segment_bytes(&req.system[b..]);
        } else {
            m.system_static_bytes = joined_segment_bytes(&req.system);
        }
    }

    // 2. Serialized tool schemas and count.
    m.tool_count = req.tools.len() as i64;
    if !req.tools.is_empty() {
        m.tools_bytes = json_bytes(&req.tools);
    }

    // 3. Messages by role, tool_result subset, and last message size.
    m.message_count = req.messages.len() as i64;
    let last_idx = req.messages.len().saturating_sub(1);
    for (i, msg) in req.messages.iter().enumerate() {
        let msg_bytes = json_bytes(msg);
        match msg.role {
            Role::User => m.messages_user_bytes += msg_bytes,
            Role::Assistant => m.messages_assistant_bytes += msg_bytes,
            _ => m.messages_other_bytes += msg_bytes,
        }
        if i == last_idx {
            m.last_message_bytes = msg_bytes;
        }
        m.tool_result_bytes += msg
            .blocks()
            .iter()
            .filter(|b| b.is_tool_result())
            .map(json_bytes)
            .sum::<i64>();
    }

    m
}

/// Byte length of `segs` after trimming Unicode whitespace from each segment,
/// dropping empty segments, and joining remaining ones with `"\n\n"`.
pub(crate) fn joined_segment_bytes(segs: &[String]) -> i64 {
    let mut total: i64 = 0;
    let mut non_empty: usize = 0;
    for s in segs {
        let s = s.trim();
        if s.is_empty() {
            continue;
        }
        if non_empty > 0 {
            total += 2; // "\n\n"
        }
        total += s.len() as i64;
        non_empty += 1;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ContentBlock, Message, ToolSchema, raw_json_or_empty};

    #[test]
    fn sizes_are_the_lengths_of_the_json_encodings() {
        let messages = vec![
            Message::user_text("quote \" slash \\ tab \t bell \u{7} é 𝄞\n"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::thinking("hm", "sig"),
                    ContentBlock::tool_use(
                        "t1",
                        "Bash",
                        Some(raw_json_or_empty(r#"{ "command": "ls",  "n": 1.50 }"#)),
                    ),
                ],
            ),
            Message::new(
                Role::User,
                vec![
                    ContentBlock::tool_result_text("t1", "a\r\n\"b\"", true),
                    ContentBlock::text("next"),
                ],
            ),
            Message::new(Role::Custom("system".into()), vec![ContentBlock::text("x")]),
        ];
        let tools = vec![ToolSchema {
            name: "Bash".into(),
            description: "runs \"it\"".into(),
            input_schema: serde_json::Map::from_iter([("minimum".to_owned(), 0.1.into())]),
        }];
        let len = |v: serde_json::Result<Vec<u8>>| v.expect("encodes").len() as i64;
        let sizes: Vec<i64> = messages
            .iter()
            .map(|m| len(serde_json::to_vec(m)))
            .collect();
        let want = ContextMetrics {
            tool_count: 1,
            message_count: 4,
            system_static_bytes: 6,
            system_dynamic_bytes: 7,
            tools_bytes: len(serde_json::to_vec(&tools)),
            messages_user_bytes: sizes[0] + sizes[2],
            messages_assistant_bytes: sizes[1],
            messages_other_bytes: sizes[3],
            tool_result_bytes: len(serde_json::to_vec(&messages[2].content[0])),
            last_message_bytes: sizes[3],
        };
        let req = CompletionRequest {
            system: vec!["static".into(), "dynamic".into()],
            dynamic_boundary: Some(1),
            messages,
            tools,
            ..CompletionRequest::default()
        };
        assert_eq!(measure_context(&req), want);
    }
}
