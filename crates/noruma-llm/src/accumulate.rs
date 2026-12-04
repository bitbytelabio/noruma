//! Reassembles an assistant [`Message`] from normalized stream events.

use std::collections::HashMap;

use super::types::{
    BLOCK_REDACTED_THINKING, BLOCK_THINKING, BLOCK_TOOL_USE, ContentBlock, Message, ROLE_ASSISTANT,
    StreamEvent, Usage, raw_json_or_empty, se, text_block,
};

/// Feed every event to [`Accumulator::add`], then read [`Accumulator::message`].
#[derive(Clone, Debug, Default)]
pub struct Accumulator {
    blocks: Vec<ContentBlock>,
    tool_inputs: Vec<String>,
    /// ThoughtSignature for the tool_use block at the same index as `tool_inputs`.
    tool_sigs: Vec<String>,
    /// Provider tool index → position in `tool_sigs`.
    tool_pos: HashMap<i64, usize>,
    text_buf: Option<String>,
    think_buf: Option<String>,
    think_sig: String,
    /// Last non-empty stop reason.
    pub stop_reason: String,
    /// Folded usage.
    pub usage: Usage,
}

impl Accumulator {
    /// Creates an empty accumulator.
    pub fn new() -> Accumulator {
        Accumulator::default()
    }

    /// Incorporates one stream event.
    pub fn add(&mut self, ev: &StreamEvent) {
        match &*ev.r#type {
            se::MESSAGE_START => self.usage.add(ev.usage),
            se::TEXT_DELTA => {
                if self.text_buf.is_none() {
                    self.flush_thinking();
                }
                self.text_buf
                    .get_or_insert_with(String::new)
                    .push_str(&ev.text);
            }
            se::THINKING_DELTA => {
                if self.think_buf.is_none() {
                    self.flush_text();
                }
                self.think_buf
                    .get_or_insert_with(String::new)
                    .push_str(&ev.text);
            }
            se::THINKING_SIGNATURE => {
                if self.think_buf.is_none() {
                    self.flush_text();
                    self.think_buf = Some(String::new());
                }
                self.think_sig.push_str(&ev.text);
            }
            se::REDACTED_THINKING => {
                self.flush_text();
                self.flush_thinking();
                self.blocks.push(ContentBlock {
                    r#type: BLOCK_REDACTED_THINKING.into(),
                    data: ev.text.clone(),
                    ..Default::default()
                });
            }
            se::TOOL_USE_START => {
                self.flush_text();
                self.flush_thinking();
                self.blocks.push(ContentBlock {
                    r#type: BLOCK_TOOL_USE.into(),
                    id: ev.tool_id.clone(),
                    name: ev.tool_name.clone(),
                    ..Default::default()
                });
                self.tool_inputs.push(String::new());
                self.tool_sigs.push(String::new());
                self.tool_pos
                    .insert(ev.tool_index, self.tool_sigs.len() - 1);
            }
            se::TOOL_INPUT_JSON => {
                if let Some(&pos) = self.tool_pos.get(&ev.tool_index) {
                    self.tool_inputs[pos].push_str(&ev.text);
                } else if let Some(last) = self.tool_inputs.last_mut() {
                    last.push_str(&ev.text);
                }
            }
            se::TOOL_USE_SIGNATURE => {
                if let Some(&pos) = self.tool_pos.get(&ev.tool_index) {
                    self.tool_sigs[pos].clone_from(&ev.text);
                } else if let Some(last) = self.tool_sigs.last_mut() {
                    last.clone_from(&ev.text);
                }
            }
            se::MESSAGE_DELTA => {
                if !ev.stop_reason.is_empty() {
                    self.stop_reason.clone_from(&ev.stop_reason);
                }
                self.usage.merge_echo(ev.usage);
            }
            se::MESSAGE_STOP => {
                self.flush_text();
                self.flush_thinking();
            }
            _ => {}
        }
    }

    fn flush_text(&mut self) {
        if let Some(s) = self.text_buf.take()
            && !s.is_empty()
        {
            self.blocks.push(text_block(s));
        }
    }

    fn flush_thinking(&mut self) {
        if let Some(s) = self.think_buf.take() {
            let sig = std::mem::take(&mut self.think_sig);
            if !s.is_empty() || !sig.is_empty() {
                self.blocks.push(ContentBlock {
                    r#type: BLOCK_THINKING.into(),
                    thinking: s,
                    signature: sig,
                    ..Default::default()
                });
            }
        }
    }

    /// Assembles the assistant turn; empty or invalid tool input JSON becomes `{}`.
    pub fn message(&mut self) -> Message {
        self.flush_text();
        self.flush_thinking();
        let mut ti = 0;
        let out = self
            .blocks
            .iter()
            .map(|b| {
                let mut b = b.clone();
                if b.r#type == BLOCK_TOOL_USE {
                    b.input = Some(raw_json_or_empty(&self.tool_inputs[ti]));
                    b.thought_signature.clone_from(&self.tool_sigs[ti]);
                    ti += 1;
                }
                b
            })
            .collect();
        Message::new(ROLE_ASSISTANT, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::se;

    #[test]
    fn accumulates_text_and_tool_use() {
        let mut acc = Accumulator::new();
        for ev in [
            StreamEvent::text(se::TEXT_DELTA, "Hel"),
            StreamEvent::text(se::TEXT_DELTA, "lo"),
            StreamEvent {
                tool_id: "t1".into(),
                tool_name: "Bash".into(),
                ..StreamEvent::of(se::TOOL_USE_START)
            },
            StreamEvent::text(se::TOOL_INPUT_JSON, "{\"command\":"),
            StreamEvent::text(se::TOOL_INPUT_JSON, "\"ls\"}"),
            StreamEvent::of(se::MESSAGE_STOP),
        ] {
            acc.add(&ev);
        }
        let msg = acc.message();
        assert_eq!(msg.text(), "Hello");
        let uses = msg.tool_uses().unwrap_or_default();
        assert_eq!(uses.len(), 1);
        assert_eq!(
            uses[0].input.as_deref().map(|r| r.get()),
            Some("{\"command\":\"ls\"}")
        );
    }

    #[test]
    fn invalid_tool_input_falls_back() {
        let mut acc = Accumulator::new();
        acc.add(&StreamEvent::of(se::TOOL_USE_START));
        acc.add(&StreamEvent::text(se::TOOL_INPUT_JSON, "{\"x\":"));
        assert_eq!(
            acc.message().blocks()[0].input.as_deref().map(|r| r.get()),
            Some("{}")
        );
    }

    #[test]
    fn chunked_thinking_signature_concatenates() {
        let mut acc = Accumulator::new();
        acc.add(&StreamEvent::text(se::THINKING_DELTA, "step"));
        acc.add(&StreamEvent::text(se::THINKING_SIGNATURE, "sig-part-1"));
        acc.add(&StreamEvent::text(se::THINKING_SIGNATURE, "-part-2"));
        let msg = acc.message();
        assert_eq!(msg.blocks()[0].signature, "sig-part-1-part-2");
    }
}
