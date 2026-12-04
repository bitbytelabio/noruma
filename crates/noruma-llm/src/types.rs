//! Vendor-neutral LLM message model (Anthropic content-block union) and stream event types.

use std::borrow::Cow;

use http::HeaderMap;
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;

/// Raw JSON payload (`Box<RawValue>`).
pub type RawJson = Box<RawValue>;

/// Builds a [`RawJson`] for `{}`.
pub fn empty_raw_json() -> RawJson {
    RawValue::from_string("{}".to_owned()).expect("static JSON object is valid")
}

/// Builds a [`RawJson`] from `s`, falling back to `{}` if `s` is empty, invalid JSON, or not a
/// JSON object (Anthropic rejects non-object `tool_use.input` values with HTTP 400).
pub fn raw_json_or_empty(s: &str) -> RawJson {
    let trimmed = s.trim();
    if !trimmed.starts_with('{') {
        return empty_raw_json();
    }
    RawValue::from_string(trimmed.to_owned()).unwrap_or_else(|_| empty_raw_json())
}

/// Deserializes `null` as `T::default()`.
pub(crate) fn de_null_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

/// Message role (`user`, `assistant`, or custom).
pub type Role = String;
/// User role.
pub const ROLE_USER: &str = "user";
/// Assistant role.
pub const ROLE_ASSISTANT: &str = "assistant";

/// Content block discriminator.
pub type BlockType = String;
/// Plain text block.
pub const BLOCK_TEXT: &str = "text";
/// Image block (Anthropic `source` object carried verbatim in [`ContentBlock::source`]).
pub const BLOCK_IMAGE: &str = "image";
/// Model thinking block.
pub const BLOCK_THINKING: &str = "thinking";
/// Tool invocation block.
pub const BLOCK_TOOL_USE: &str = "tool_use";
/// Tool output block.
pub const BLOCK_TOOL_RESULT: &str = "tool_result";
/// Anthropic encrypted thinking block, replayed verbatim.
pub const BLOCK_REDACTED_THINKING: &str = "redacted_thinking";

/// One piece of message content; populated fields depend on `type`.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct ContentBlock {
    /// Block type.
    #[serde(deserialize_with = "de_null_default")]
    pub r#type: BlockType,
    /// Text block body.
    #[serde(deserialize_with = "de_null_default")]
    pub text: String,
    /// Image source object (verbatim Anthropic `source` object).
    pub source: Option<serde_json::Value>,
    /// Thinking block text.
    #[serde(deserialize_with = "de_null_default")]
    pub thinking: String,
    /// Thinking block signature, required when replaying it.
    #[serde(deserialize_with = "de_null_default")]
    pub signature: String,
    /// Redacted-thinking payload.
    #[serde(deserialize_with = "de_null_default")]
    pub data: String,
    /// Tool-use id.
    #[serde(deserialize_with = "de_null_default")]
    pub id: String,
    /// Tool-use name.
    #[serde(deserialize_with = "de_null_default")]
    pub name: String,
    /// Tool-use input JSON (`None` when absent).
    pub input: Option<RawJson>,
    /// Gemini per-tool-call token; never sent on the Anthropic wire.
    #[serde(deserialize_with = "de_null_default")]
    pub thought_signature: String,
    /// Tool-result: the tool_use id it answers.
    #[serde(deserialize_with = "de_null_default")]
    pub tool_use_id: String,
    /// Tool-result nested content blocks.
    #[serde(deserialize_with = "de_null_default")]
    pub content: Vec<ContentBlock>,
    /// Tool-result error flag.
    #[serde(deserialize_with = "de_null_default")]
    pub is_error: bool,
}

impl PartialEq for ContentBlock {
    fn eq(&self, other: &Self) -> bool {
        self.r#type == other.r#type
            && self.text == other.text
            && self.source == other.source
            && self.thinking == other.thinking
            && self.signature == other.signature
            && self.data == other.data
            && self.id == other.id
            && self.name == other.name
            && self.input.as_deref().map(RawValue::get) == other.input.as_deref().map(RawValue::get)
            && self.thought_signature == other.thought_signature
            && self.tool_use_id == other.tool_use_id
            && self.content == other.content
            && self.is_error == other.is_error
    }
}

impl Serialize for ContentBlock {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if self.r#type == BLOCK_THINKING {
            let mut st = s.serialize_struct("ContentBlock", 3)?;
            st.serialize_field("type", &self.r#type)?;
            st.serialize_field("thinking", &self.thinking)?;
            if !self.signature.is_empty() {
                st.serialize_field("signature", &self.signature)?;
            }
            return st.end();
        }
        let mut st = s.serialize_struct("ContentBlock", 13)?;
        st.serialize_field("type", &self.r#type)?;
        if self.r#type == BLOCK_TEXT || !self.text.is_empty() {
            st.serialize_field("text", &self.text)?;
        }
        if let Some(source) = &self.source {
            st.serialize_field("source", source)?;
        }
        for (key, v) in [
            ("thinking", &self.thinking),
            ("signature", &self.signature),
            ("data", &self.data),
            ("id", &self.id),
            ("name", &self.name),
        ] {
            if !v.is_empty() {
                st.serialize_field(key, v)?;
            }
        }
        if self.r#type == BLOCK_TOOL_USE {
            match &self.input {
                Some(input) if !input.get().is_empty() => st.serialize_field("input", input)?,
                _ => st.serialize_field("input", &empty_raw_json())?,
            }
        } else if let Some(input) = &self.input
            && !input.get().is_empty()
        {
            st.serialize_field("input", input)?;
        }
        if !self.thought_signature.is_empty() {
            st.serialize_field("thought_signature", &self.thought_signature)?;
        }
        if !self.tool_use_id.is_empty() {
            st.serialize_field("tool_use_id", &self.tool_use_id)?;
        }
        if !self.content.is_empty() {
            st.serialize_field("content", &self.content)?;
        }
        if self.is_error {
            st.serialize_field("is_error", &self.is_error)?;
        }
        st.end()
    }
}

/// Builds a text [`ContentBlock`].
pub fn text_block(s: impl Into<String>) -> ContentBlock {
    ContentBlock {
        r#type: BLOCK_TEXT.into(),
        text: s.into(),
        ..Default::default()
    }
}

/// Builds an image [`ContentBlock`] carrying an Anthropic `source` object.
pub fn image_block(source: serde_json::Value) -> ContentBlock {
    ContentBlock {
        r#type: BLOCK_IMAGE.into(),
        source: Some(source),
        ..Default::default()
    }
}

/// Builds a `tool_result` [`ContentBlock`] carrying one text block.
pub fn tool_result_text(
    tool_use_id: impl Into<String>,
    text: impl Into<String>,
    is_error: bool,
) -> ContentBlock {
    ContentBlock {
        r#type: BLOCK_TOOL_RESULT.into(),
        tool_use_id: tool_use_id.into(),
        content: vec![text_block(text)],
        is_error,
        ..Default::default()
    }
}

/// One conversation turn.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Message {
    /// Speaker role.
    #[serde(deserialize_with = "de_null_default")]
    pub role: Role,
    /// Content blocks (`None` when absent/null).
    pub content: Option<Vec<ContentBlock>>,
}

impl Message {
    /// Builds a message with a non-null content list.
    pub fn new(role: impl Into<Role>, content: Vec<ContentBlock>) -> Message {
        Message {
            role: role.into(),
            content: Some(content),
        }
    }

    /// Content blocks slice (`None` reads as empty).
    pub fn blocks(&self) -> &[ContentBlock] {
        self.content.as_deref().unwrap_or_default()
    }

    /// Returns all `tool_use` blocks, or `None` when there are none.
    pub fn tool_uses(&self) -> Option<Vec<ContentBlock>> {
        let out: Vec<ContentBlock> = self
            .blocks()
            .iter()
            .filter(|b| b.r#type == BLOCK_TOOL_USE)
            .cloned()
            .collect();
        (!out.is_empty()).then_some(out)
    }

    /// Concatenation of all `text` blocks.
    pub fn text(&self) -> String {
        self.blocks()
            .iter()
            .filter(|b| b.r#type == BLOCK_TEXT)
            .map(|b| b.text.as_str())
            .collect()
    }
}

/// Builds a user text [`Message`].
pub fn user_text(s: impl Into<String>) -> Message {
    Message::new(ROLE_USER, vec![text_block(s)])
}

/// Token accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Usage {
    /// Total input, cached tokens included.
    pub input_tokens: i64,
    /// Output tokens.
    pub output_tokens: i64,
    /// Cached subset of input read from cache.
    pub cache_read_tokens: i64,
    /// Cached subset of input written to cache.
    pub cache_write_tokens: i64,
}

impl Usage {
    /// Adds `o` into `self` with wrapping arithmetic.
    pub fn add(&mut self, o: Usage) {
        self.input_tokens = self.input_tokens.wrapping_add(o.input_tokens);
        self.output_tokens = self.output_tokens.wrapping_add(o.output_tokens);
        self.cache_read_tokens = self.cache_read_tokens.wrapping_add(o.cache_read_tokens);
        self.cache_write_tokens = self.cache_write_tokens.wrapping_add(o.cache_write_tokens);
    }

    /// Echoed input/cache fields take the max; output accumulates.
    pub fn merge_echo(&mut self, o: Usage) {
        self.output_tokens = self.output_tokens.wrapping_add(o.output_tokens);
        self.input_tokens = self.input_tokens.max(o.input_tokens);
        self.cache_read_tokens = self.cache_read_tokens.max(o.cache_read_tokens);
        self.cache_write_tokens = self.cache_write_tokens.max(o.cache_write_tokens);
    }
}

/// JSON object map; an empty map means absent.
pub type JsonObject = serde_json::Map<String, serde_json::Value>;

/// A tool definition exposed to the model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolSchema {
    /// Tool name.
    #[serde(deserialize_with = "de_null_default")]
    pub name: String,
    /// Tool description.
    #[serde(deserialize_with = "de_null_default")]
    pub description: String,
    /// JSON Schema object for the tool's input.
    #[serde(
        default,
        skip_serializing_if = "serde_json::Map::is_empty",
        deserialize_with = "de_null_default"
    )]
    pub input_schema: JsonObject,
}

/// Tool selection mode for a completion request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    Auto,
    Any,
    None,
    Tool(String),
}

/// A provider-neutral model invocation.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct CompletionRequest {
    /// System prompt segments, joined with blank lines.
    #[serde(alias = "System")]
    pub system: Vec<String>,
    /// Index in `system` splitting the cacheable prefix from dynamic content; 0 disables.
    #[serde(alias = "DynamicBoundary")]
    pub dynamic_boundary: i64,
    /// Conversation history.
    #[serde(alias = "Messages")]
    pub messages: Vec<Message>,
    /// Tools available to the model.
    #[serde(alias = "Tools")]
    pub tools: Vec<ToolSchema>,
    /// Maximum output tokens (0 = provider default).
    #[serde(alias = "MaxTokens")]
    pub max_tokens: i64,
    /// Sampling temperature.
    #[serde(alias = "Temperature")]
    pub temperature: Option<f64>,
    /// Nucleus sampling `top_p`.
    pub top_p: Option<f64>,
    /// Top-k sampling `top_k`.
    pub top_k: Option<i64>,
    /// Tool selection policy.
    pub tool_choice: Option<ToolChoice>,
    /// Stop sequences.
    #[serde(alias = "Stop")]
    pub stop: Vec<String>,
    /// Per-request thinking override: `""` inherits `Config.thinking_type`.
    #[serde(alias = "Thinking")]
    pub thinking: String,
    /// Thinking token budget for Anthropic `"thinking": {"type": "enabled", "budget_tokens": N}`;
    /// `0` uses the provider default when enabled.
    pub thinking_budget_tokens: i64,
    /// Per-request reasoning effort override: `""` inherits `Config.reasoning_effort`.
    pub reasoning_effort: String,
    /// Session identifier for prompt caching, credential stickiness, and Codex headers.
    pub session_id: String,
    /// Optional `metadata.user_id` override (Anthropic).
    pub metadata_user_id: String,
    /// Additional HTTP headers forwarded to the provider.
    #[serde(skip)]
    pub extra_headers: HeaderMap,
}

/// Stream event type identifier.
pub type StreamEventType = Cow<'static, str>;

/// Normalized stream event type constants.
pub mod se {
    pub const MESSAGE_START: &str = "message_start";
    pub const TEXT_DELTA: &str = "text_delta";
    pub const THINKING_DELTA: &str = "thinking_delta";
    pub const THINKING_SIGNATURE: &str = "thinking_signature";
    pub const TOOL_USE_START: &str = "tool_use_start";
    pub const TOOL_INPUT_JSON: &str = "tool_input_delta";
    pub const TOOL_USE_SIGNATURE: &str = "tool_use_signature";
    pub const MESSAGE_DELTA: &str = "message_delta";
    pub const MESSAGE_STOP: &str = "message_stop";
    pub const REDACTED_THINKING: &str = "redacted_thinking";
}

/// One normalized streaming event.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamEvent {
    pub r#type: StreamEventType,
    pub text: String,
    pub tool_id: String,
    pub tool_name: String,
    pub stop_reason: String,
    pub tool_index: i64,
    pub usage: Usage,
}

impl StreamEvent {
    pub fn of(t: &'static str) -> StreamEvent {
        StreamEvent {
            r#type: Cow::Borrowed(t),
            ..Default::default()
        }
    }

    pub fn text(t: &'static str, text: impl Into<String>) -> StreamEvent {
        StreamEvent {
            text: text.into(),
            ..StreamEvent::of(t)
        }
    }
}

/// Wire protocol identifier.
pub type Format = String;
/// Anthropic Messages API.
pub const FORMAT_ANTHROPIC: &str = "anthropic";
/// OpenAI Chat Completions API.
pub const FORMAT_OPENAI: &str = "openai";
/// OpenAI Responses API.
pub const FORMAT_OPENAI_RESPONSES: &str = "openai-responses";
/// OpenAI Codex (ChatGPT OAuth) Responses API.
pub const FORMAT_OPENAI_CODEX: &str = "openai-codex";
/// OpenAI Chat Completions output-cap key (`max_completion_tokens`).
pub const MAX_TOKENS_FIELD_COMPLETION: &str = "max_completion_tokens";

#[cfg(test)]
mod tests {
    use super::*;

    fn enc<T: Serialize>(v: &T) -> String {
        serde_json::to_string(v).unwrap_or_default()
    }

    #[test]
    fn thinking_block_keeps_empty_thinking() {
        let b = ContentBlock {
            r#type: BLOCK_THINKING.into(),
            signature: "s".into(),
            text: "dropped".into(),
            ..Default::default()
        };
        assert_eq!(
            enc(&b),
            r#"{"type":"thinking","thinking":"","signature":"s"}"#
        );
    }

    #[test]
    fn plain_block_omits_empty_fields() {
        let b = tool_result_text("t", "<x>", true);
        assert_eq!(
            enc(&b),
            r#"{"type":"tool_result","tool_use_id":"t","content":[{"type":"text","text":"<x>"}],"is_error":true}"#
        );
        let m = Message::default();
        assert_eq!(enc(&m), r#"{"role":"","content":null}"#);
    }

    #[test]
    fn usage_wraps_and_merges() {
        let mut u = Usage {
            input_tokens: i64::MAX,
            ..Default::default()
        };
        u.add(Usage {
            input_tokens: 1,
            ..Default::default()
        });
        assert_eq!(u.input_tokens, i64::MIN);
        let mut e = Usage {
            input_tokens: 10,
            output_tokens: 1,
            ..Default::default()
        };
        e.merge_echo(Usage {
            input_tokens: 4,
            output_tokens: 2,
            cache_read_tokens: 3,
            cache_write_tokens: 0,
        });
        assert_eq!(
            (e.input_tokens, e.output_tokens, e.cache_read_tokens),
            (10, 3, 3)
        );
    }

    #[test]
    fn message_helpers() {
        let m = Message::new(
            ROLE_ASSISTANT,
            vec![
                text_block("a"),
                ContentBlock {
                    r#type: BLOCK_TOOL_USE.into(),
                    id: "x".into(),
                    ..Default::default()
                },
                text_block("b"),
            ],
        );
        assert_eq!(m.text(), "ab");
        assert_eq!(m.tool_uses().map(|v| v.len()), Some(1));
        assert_eq!(user_text("q").tool_uses(), None);
    }
}
