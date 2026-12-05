//! Per-call context-size telemetry.
//!
//! Computes deterministic byte sizes and counts of an assembled [`CompletionRequest`] without
//! retaining any prompt, tool, or message content.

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
    if !req.tools.is_empty()
        && let Ok(b) = serde_json::to_vec(&req.tools)
    {
        m.tools_bytes = b.len() as i64;
    }

    // 3. Messages by role, tool_result subset, and last message size.
    m.message_count = req.messages.len() as i64;
    let last_idx = req.messages.len().saturating_sub(1);
    for (i, msg) in req.messages.iter().enumerate() {
        let msg_bytes = serde_json::to_vec(msg).map_or(0, |b| b.len() as i64);
        match msg.role {
            Role::User => m.messages_user_bytes += msg_bytes,
            Role::Assistant => m.messages_assistant_bytes += msg_bytes,
            _ => m.messages_other_bytes += msg_bytes,
        }
        if i == last_idx {
            m.last_message_bytes = msg_bytes;
        }
        for blk in msg.blocks() {
            if blk.is_tool_result()
                && let Ok(b) = serde_json::to_vec(blk)
            {
                m.tool_result_bytes += b.len() as i64;
            }
        }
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
