//! Reassembles an assistant [`Message`] from normalized [`StreamEvent`]s.

use crate::types::{ContentBlock, Message, Role, StreamEvent, Usage, raw_json_or_empty};

/// Feed every event to [`Accumulator::add`], then finalize with [`Accumulator::into_message`].
#[derive(Clone, Debug, Default)]
pub struct Accumulator {
    blocks: Vec<ContentBlock>,
    tool_inputs: Vec<String>,
    /// Thought signature for the `tool_use` block at the same slot as `tool_inputs`.
    tool_sigs: Vec<String>,
    /// Provider tool index → slot in `tool_inputs` / `tool_sigs` (compact linear table; typical
    /// turns invoke 0–8 tools, avoiding `HashMap` hashing overhead).
    tool_pos: Vec<(usize, usize)>,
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
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn find_tool_slot(&self, index: usize) -> Option<usize> {
        self.tool_pos
            .iter()
            .rev()
            .find_map(|&(idx, slot)| (idx == index).then_some(slot))
    }

    /// Incorporates an owned [`StreamEvent`] without cloning its strings.
    pub fn add_owned(&mut self, ev: StreamEvent) {
        match ev {
            StreamEvent::MessageStart { usage } => self.usage += usage,
            StreamEvent::TextDelta(text) => {
                if self.text_buf.is_none() {
                    self.flush_thinking();
                }
                self.text_buf
                    .get_or_insert_with(String::new)
                    .push_str(&text);
            }
            StreamEvent::ThinkingDelta(text) => {
                // A signature ends its block: what follows is another one, with its own.
                if !self.think_sig.is_empty() {
                    self.flush_thinking();
                }
                if self.think_buf.is_none() {
                    self.flush_text();
                }
                self.think_buf
                    .get_or_insert_with(String::new)
                    .push_str(&text);
            }
            StreamEvent::ThinkingSignature(sig) => {
                if self.think_buf.is_none() {
                    self.flush_text();
                    self.think_buf = Some(String::new());
                }
                self.think_sig.push_str(&sig);
            }
            StreamEvent::RedactedThinking(data) => {
                self.flush_text();
                self.flush_thinking();
                self.blocks.push(ContentBlock::redacted_thinking(data));
            }
            StreamEvent::ToolUseStart { index, id, name } => {
                self.flush_text();
                self.flush_thinking();
                self.blocks.push(ContentBlock::tool_use(id, name, None));
                let slot = self.tool_inputs.len();
                self.tool_inputs.push(String::new());
                self.tool_sigs.push(String::new());
                self.tool_pos.push((index, slot));
            }
            StreamEvent::ToolInputJson {
                index,
                partial_json,
            } => {
                if let Some(slot) = self.find_tool_slot(index) {
                    self.tool_inputs[slot].push_str(&partial_json);
                } else if let Some(last) = self.tool_inputs.last_mut() {
                    last.push_str(&partial_json);
                }
            }
            StreamEvent::ToolUseSignature { index, signature } => {
                if let Some(slot) = self.find_tool_slot(index) {
                    self.tool_sigs[slot] = signature;
                } else if let Some(last) = self.tool_sigs.last_mut() {
                    *last = signature;
                }
            }
            StreamEvent::MessageDelta { stop_reason, usage } => {
                if let Some(reason) = stop_reason
                    && !reason.is_empty()
                {
                    self.stop_reason = reason;
                }
                self.usage.merge_echo(usage);
            }
            StreamEvent::MessageStop => {
                self.flush_text();
                self.flush_thinking();
            }
        }
    }

    /// Incorporates a borrowed [`StreamEvent`].
    pub fn add(&mut self, ev: &StreamEvent) {
        match ev {
            StreamEvent::MessageStart { usage } => self.usage += *usage,
            StreamEvent::TextDelta(text) => {
                if self.text_buf.is_none() {
                    self.flush_thinking();
                }
                self.text_buf.get_or_insert_with(String::new).push_str(text);
            }
            StreamEvent::ThinkingDelta(text) => {
                // A signature ends its block: what follows is another one, with its own.
                if !self.think_sig.is_empty() {
                    self.flush_thinking();
                }
                if self.think_buf.is_none() {
                    self.flush_text();
                }
                self.think_buf
                    .get_or_insert_with(String::new)
                    .push_str(text);
            }
            StreamEvent::ThinkingSignature(sig) => {
                if self.think_buf.is_none() {
                    self.flush_text();
                    self.think_buf = Some(String::new());
                }
                self.think_sig.push_str(sig);
            }
            StreamEvent::RedactedThinking(data) => {
                self.flush_text();
                self.flush_thinking();
                self.blocks
                    .push(ContentBlock::redacted_thinking(data.clone()));
            }
            StreamEvent::ToolUseStart { index, id, name } => {
                self.flush_text();
                self.flush_thinking();
                self.blocks
                    .push(ContentBlock::tool_use(id.clone(), name.clone(), None));
                let slot = self.tool_inputs.len();
                self.tool_inputs.push(String::new());
                self.tool_sigs.push(String::new());
                self.tool_pos.push((*index, slot));
            }
            StreamEvent::ToolInputJson {
                index,
                partial_json,
            } => {
                if let Some(slot) = self.find_tool_slot(*index) {
                    self.tool_inputs[slot].push_str(partial_json);
                } else if let Some(last) = self.tool_inputs.last_mut() {
                    last.push_str(partial_json);
                }
            }
            StreamEvent::ToolUseSignature { index, signature } => {
                if let Some(slot) = self.find_tool_slot(*index) {
                    self.tool_sigs[slot].clone_from(signature);
                } else if let Some(last) = self.tool_sigs.last_mut() {
                    last.clone_from(signature);
                }
            }
            StreamEvent::MessageDelta { stop_reason, usage } => {
                if let Some(reason) = stop_reason
                    && !reason.is_empty()
                {
                    self.stop_reason.clone_from(reason);
                }
                self.usage.merge_echo(*usage);
            }
            StreamEvent::MessageStop => {
                self.flush_text();
                self.flush_thinking();
            }
        }
    }

    fn flush_text(&mut self) {
        if let Some(s) = self.text_buf.take()
            && !s.is_empty()
        {
            self.blocks.push(ContentBlock::text(s));
        }
    }

    fn flush_thinking(&mut self) {
        if let Some(s) = self.think_buf.take() {
            let sig = std::mem::take(&mut self.think_sig);
            if !s.is_empty() || !sig.is_empty() {
                self.blocks.push(ContentBlock::thinking(s, sig));
            }
        }
    }

    /// Consumes the accumulator into `(Message, stop_reason, Usage)` with zero block cloning.
    #[must_use]
    pub fn finish(mut self) -> (Message, String, Usage) {
        self.flush_text();
        self.flush_thinking();
        let mut ti = 0usize;
        for b in &mut self.blocks {
            if let ContentBlock::ToolUse {
                input,
                thought_signature,
                ..
            } = b
            {
                *input = Some(raw_json_or_empty(&self.tool_inputs[ti]));
                *thought_signature = std::mem::take(&mut self.tool_sigs[ti]);
                ti += 1;
            }
        }
        (
            Message::new(Role::Assistant, self.blocks),
            self.stop_reason,
            self.usage,
        )
    }

    /// Consumes the accumulator and returns the assembled assistant [`Message`] without cloning.
    #[must_use]
    pub fn into_message(self) -> Message {
        self.finish().0
    }

    /// Assembles a cloned snapshot of the assistant turn without consuming `self`.
    #[must_use]
    pub fn message(&mut self) -> Message {
        self.flush_text();
        self.flush_thinking();
        let mut ti = 0usize;
        let out = self
            .blocks
            .iter()
            .map(|b| {
                let mut cloned = b.clone();
                if let ContentBlock::ToolUse {
                    input,
                    thought_signature,
                    ..
                } = &mut cloned
                {
                    *input = Some(raw_json_or_empty(&self.tool_inputs[ti]));
                    thought_signature.clone_from(&self.tool_sigs[ti]);
                    ti += 1;
                }
                cloned
            })
            .collect();
        Message::new(Role::Assistant, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulates_text_and_tool_use() {
        let mut acc = Accumulator::new();
        for ev in [
            StreamEvent::TextDelta("Hel".into()),
            StreamEvent::TextDelta("lo".into()),
            StreamEvent::ToolUseStart {
                index: 0,
                id: "t1".into(),
                name: "Bash".into(),
            },
            StreamEvent::ToolInputJson {
                index: 0,
                partial_json: "{\"command\":".into(),
            },
            StreamEvent::ToolInputJson {
                index: 0,
                partial_json: "\"ls\"}".into(),
            },
            StreamEvent::MessageStop,
        ] {
            acc.add_owned(ev);
        }
        let msg = acc.into_message();
        assert_eq!(msg.text(), "Hello");
        let uses: Vec<&ContentBlock> = msg.tool_uses().collect();
        assert_eq!(uses.len(), 1);
        match uses[0] {
            ContentBlock::ToolUse {
                id, name, input, ..
            } => {
                assert_eq!(id, "t1");
                assert_eq!(name, "Bash");
                assert_eq!(
                    input.as_deref().map(serde_json::value::RawValue::get),
                    Some("{\"command\":\"ls\"}")
                );
            }
            other => panic!("expected tool_use, got {other:?}"),
        }
    }

    #[test]
    fn accumulates_thinking_and_redacted_thinking() {
        let mut acc = Accumulator::new();
        acc.add_owned(StreamEvent::ThinkingDelta("plan".into()));
        acc.add_owned(StreamEvent::ThinkingSignature("sig1".into()));
        acc.add_owned(StreamEvent::RedactedThinking("enc".into()));
        acc.add_owned(StreamEvent::TextDelta("answer".into()));
        acc.add_owned(StreamEvent::MessageStop);
        let msg = acc.into_message();
        assert_eq!(msg.blocks().len(), 3);
        assert_eq!(msg.blocks()[0], ContentBlock::thinking("plan", "sig1"));
        assert_eq!(msg.blocks()[1], ContentBlock::redacted_thinking("enc"));
        assert_eq!(msg.blocks()[2], ContentBlock::text("answer"));
    }
}
