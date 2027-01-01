//! Vendor-neutral LLM message model (Anthropic content-block union) and stream event types.

use std::fmt;
use std::ops::{Add, AddAssign};
use std::str::FromStr;

use http::HeaderMap;
use serde::ser::{SerializeMap as _, SerializeStruct as _};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;

use crate::error::LlmError;
use crate::thinking::{ThinkingBudgets, ThinkingLevel};

/// Raw JSON payload (`Box<RawValue>`).
pub type RawJson = Box<RawValue>;

/// JSON object map; an empty map means absent.
pub type JsonObject = serde_json::Map<String, serde_json::Value>;

/// Builds a [`RawJson`] for `{}`.
#[must_use]
pub fn empty_raw_json() -> RawJson {
    RawValue::from_string("{}".to_owned()).expect("static JSON object is valid")
}

/// Builds a [`RawJson`] from `s`, falling back to `{}` if `s` is empty, invalid JSON, or not a
/// JSON object (Anthropic rejects non-object `tool_use.input` values with HTTP 400).
#[must_use]
pub fn raw_json_or_empty(s: &str) -> RawJson {
    let trimmed = s.trim();
    if !trimmed.starts_with('{') {
        return empty_raw_json();
    }
    RawValue::from_string(trimmed.to_owned()).unwrap_or_else(|_| empty_raw_json())
}

/// A process-unique tool-call id for a provider call that came without one.
pub(crate) fn synth_tool_call_id() -> String {
    format!("call_{}", synth_suffix())
}

/// A unique suffix for a synthesized tool-call id, so ids never repeat across turns.
pub(crate) fn synth_suffix() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}

/// Deserializes `null` as `T::default()`.
pub(crate) fn de_null_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

fn de_nonzero_usize_opt<'de, D>(d: D) -> Result<Option<usize>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<i64>::deserialize(d)?
        .filter(|&v| v > 0)
        .and_then(|v| usize::try_from(v).ok()))
}

fn de_nonzero_u32_opt<'de, D>(d: D) -> Result<Option<u32>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<i64>::deserialize(d)?
        .filter(|&v| v > 0)
        .and_then(|v| u32::try_from(v).ok()))
}

fn de_nonempty_string_opt<'de, D>(d: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(d)?.filter(|s| !s.is_empty()))
}

// ---------------------------------------------------------------- Role

/// Speaker role of a [`Message`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Role {
    #[default]
    User,
    Assistant,
    Custom(String),
}

impl Role {
    /// Wire representation of this role.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Custom(s) => s.as_str(),
        }
    }

    /// Returns `true` for [`Role::User`].
    #[must_use]
    pub const fn is_user(&self) -> bool {
        matches!(self, Self::User)
    }

    /// Returns `true` for [`Role::Assistant`].
    #[must_use]
    pub const fn is_assistant(&self) -> bool {
        matches!(self, Self::Assistant)
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<&str> for Role {
    fn from(s: &str) -> Self {
        match s {
            "user" => Self::User,
            "assistant" => Self::Assistant,
            other => Self::Custom(other.to_owned()),
        }
    }
}

impl From<String> for Role {
    fn from(s: String) -> Self {
        match s.as_str() {
            "user" => Self::User,
            "assistant" => Self::Assistant,
            _ => Self::Custom(s),
        }
    }
}

impl Serialize for Role {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for Role {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let opt = Option::<String>::deserialize(d)?;
        Ok(Role::from(opt.unwrap_or_default()))
    }
}

// ---------------------------------------------------------------- ContentBlock

/// One typed piece of message content.
///
/// Serializes to and deserializes from the Anthropic wire JSON union (`"type": "..."`).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum ContentBlock {
    /// Plain text block.
    Text { text: String },
    /// Image block carrying a verbatim Anthropic `source` object.
    Image { source: serde_json::Value },
    /// Model thinking block (`signature` is required when replaying to Anthropic).
    Thinking { thinking: String, signature: String },
    /// Anthropic encrypted thinking block, replayed verbatim.
    RedactedThinking { data: String },
    /// Tool invocation block.
    ToolUse {
        id: String,
        name: String,
        input: Option<RawJson>,
        /// Gemini per-tool-call token; stripped before sending on the Anthropic wire.
        thought_signature: String,
    },
    /// Tool output block answering a prior `ToolUse`.
    ToolResult {
        tool_use_id: String,
        content: Vec<ContentBlock>,
        is_error: bool,
    },
    /// Non-destructive compaction boundary marker persisted in history/transcripts.
    CompactBoundary { input: Option<RawJson> },
    /// Forward-compatible catch-all for unrecognized wire block types.
    Other {
        block_type: String,
        fields: JsonObject,
    },
}

impl ContentBlock {
    /// Builds a text block.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// Builds an image block carrying an Anthropic `source` object.
    #[must_use]
    pub fn image(source: serde_json::Value) -> Self {
        Self::Image { source }
    }

    /// Builds a thinking block.
    #[must_use]
    pub fn thinking(thinking: impl Into<String>, signature: impl Into<String>) -> Self {
        Self::Thinking {
            thinking: thinking.into(),
            signature: signature.into(),
        }
    }

    /// Builds a redacted thinking block.
    #[must_use]
    pub fn redacted_thinking(data: impl Into<String>) -> Self {
        Self::RedactedThinking { data: data.into() }
    }

    /// Builds a `tool_use` block.
    #[must_use]
    pub fn tool_use(
        id: impl Into<String>,
        name: impl Into<String>,
        input: Option<RawJson>,
    ) -> Self {
        Self::ToolUse {
            id: id.into(),
            name: name.into(),
            input,
            thought_signature: String::new(),
        }
    }

    /// Builds a `tool_result` block carrying arbitrary nested content blocks.
    #[must_use]
    pub fn tool_result(
        tool_use_id: impl Into<String>,
        content: Vec<ContentBlock>,
        is_error: bool,
    ) -> Self {
        Self::ToolResult {
            tool_use_id: tool_use_id.into(),
            content,
            is_error,
        }
    }

    /// Builds a `tool_result` block carrying a single text block.
    #[must_use]
    pub fn tool_result_text(
        tool_use_id: impl Into<String>,
        text: impl Into<String>,
        is_error: bool,
    ) -> Self {
        Self::ToolResult {
            tool_use_id: tool_use_id.into(),
            content: vec![Self::text(text)],
            is_error,
        }
    }

    /// Wire discriminator string for this block.
    #[must_use]
    pub fn block_type(&self) -> &str {
        match self {
            Self::Text { .. } => "text",
            Self::Image { .. } => "image",
            Self::Thinking { .. } => "thinking",
            Self::RedactedThinking { .. } => "redacted_thinking",
            Self::ToolUse { .. } => "tool_use",
            Self::ToolResult { .. } => "tool_result",
            Self::CompactBoundary { .. } => "compact_boundary",
            Self::Other { block_type, .. } => block_type.as_str(),
        }
    }

    /// Borrows text content if this is [`ContentBlock::Text`].
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text { text } => Some(text.as_str()),
            _ => None,
        }
    }

    /// Borrows thinking text if this is [`ContentBlock::Thinking`].
    #[must_use]
    pub fn as_thinking(&self) -> Option<&str> {
        match self {
            Self::Thinking { thinking, .. } => Some(thinking.as_str()),
            _ => None,
        }
    }

    /// Returns `true` for [`ContentBlock::Thinking`] or [`ContentBlock::RedactedThinking`].
    #[must_use]
    pub const fn is_thinking(&self) -> bool {
        matches!(self, Self::Thinking { .. } | Self::RedactedThinking { .. })
    }

    /// Returns `true` for [`ContentBlock::ToolUse`].
    #[must_use]
    pub const fn is_tool_use(&self) -> bool {
        matches!(self, Self::ToolUse { .. })
    }

    /// Returns `true` for [`ContentBlock::ToolResult`].
    #[must_use]
    pub const fn is_tool_result(&self) -> bool {
        matches!(self, Self::ToolResult { .. })
    }
}

impl PartialEq for ContentBlock {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Text { text: a }, Self::Text { text: b }) => a == b,
            (Self::Image { source: a }, Self::Image { source: b }) => a == b,
            (
                Self::Thinking {
                    thinking: ta,
                    signature: sa,
                },
                Self::Thinking {
                    thinking: tb,
                    signature: sb,
                },
            ) => ta == tb && sa == sb,
            (Self::RedactedThinking { data: a }, Self::RedactedThinking { data: b }) => a == b,
            (
                Self::ToolUse {
                    id: ia,
                    name: na,
                    input: ina,
                    thought_signature: tsa,
                },
                Self::ToolUse {
                    id: ib,
                    name: nb,
                    input: inb,
                    thought_signature: tsb,
                },
            ) => {
                ia == ib
                    && na == nb
                    && ina.as_deref().map(RawValue::get) == inb.as_deref().map(RawValue::get)
                    && tsa == tsb
            }
            (
                Self::ToolResult {
                    tool_use_id: ia,
                    content: ca,
                    is_error: ea,
                },
                Self::ToolResult {
                    tool_use_id: ib,
                    content: cb,
                    is_error: eb,
                },
            ) => ia == ib && ca == cb && ea == eb,
            (Self::CompactBoundary { input: a }, Self::CompactBoundary { input: b }) => {
                a.as_deref().map(RawValue::get) == b.as_deref().map(RawValue::get)
            }
            (
                Self::Other {
                    block_type: ta,
                    fields: fa,
                },
                Self::Other {
                    block_type: tb,
                    fields: fb,
                },
            ) => ta == tb && fa == fb,
            _ => false,
        }
    }
}

impl Serialize for ContentBlock {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Text { text } => {
                let mut st = s.serialize_struct("ContentBlock", 2)?;
                st.serialize_field("type", "text")?;
                st.serialize_field("text", text)?;
                st.end()
            }
            Self::Image { source } => {
                let mut st = s.serialize_struct("ContentBlock", 2)?;
                st.serialize_field("type", "image")?;
                st.serialize_field("source", source)?;
                st.end()
            }
            Self::Thinking {
                thinking,
                signature,
            } => {
                let len = if signature.is_empty() { 2 } else { 3 };
                let mut st = s.serialize_struct("ContentBlock", len)?;
                st.serialize_field("type", "thinking")?;
                st.serialize_field("thinking", thinking)?;
                if !signature.is_empty() {
                    st.serialize_field("signature", signature)?;
                }
                st.end()
            }
            Self::RedactedThinking { data } => {
                let len = if data.is_empty() { 1 } else { 2 };
                let mut st = s.serialize_struct("ContentBlock", len)?;
                st.serialize_field("type", "redacted_thinking")?;
                if !data.is_empty() {
                    st.serialize_field("data", data)?;
                }
                st.end()
            }
            Self::ToolUse {
                id,
                name,
                input,
                thought_signature,
            } => {
                let mut st = s.serialize_struct("ContentBlock", 5)?;
                st.serialize_field("type", "tool_use")?;
                if !id.is_empty() {
                    st.serialize_field("id", id)?;
                }
                if !name.is_empty() {
                    st.serialize_field("name", name)?;
                }
                match input {
                    Some(raw) if !raw.get().is_empty() => st.serialize_field("input", raw)?,
                    _ => st.serialize_field("input", &empty_raw_json())?,
                }
                if !thought_signature.is_empty() {
                    st.serialize_field("thought_signature", thought_signature)?;
                }
                st.end()
            }
            Self::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => {
                let mut st = s.serialize_struct("ContentBlock", 4)?;
                st.serialize_field("type", "tool_result")?;
                if !tool_use_id.is_empty() {
                    st.serialize_field("tool_use_id", tool_use_id)?;
                }
                if !content.is_empty() {
                    st.serialize_field("content", content)?;
                }
                if *is_error {
                    st.serialize_field("is_error", is_error)?;
                }
                st.end()
            }
            Self::CompactBoundary { input } => {
                let len = if input.as_deref().is_some_and(|r| !r.get().is_empty()) {
                    2
                } else {
                    1
                };
                let mut st = s.serialize_struct("ContentBlock", len)?;
                st.serialize_field("type", "compact_boundary")?;
                if let Some(raw) = input
                    && !raw.get().is_empty()
                {
                    st.serialize_field("input", raw)?;
                }
                st.end()
            }
            Self::Other { block_type, fields } => {
                let mut map = s.serialize_map(Some(fields.len() + 1))?;
                map.serialize_entry("type", block_type)?;
                for (k, v) in fields {
                    if k != "type" {
                        map.serialize_entry(k, v)?;
                    }
                }
                map.end()
            }
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RawBlockWire {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    #[serde(deserialize_with = "de_null_default")]
    text: String,
    source: Option<serde_json::Value>,
    #[serde(deserialize_with = "de_null_default")]
    thinking: String,
    #[serde(deserialize_with = "de_null_default")]
    signature: String,
    #[serde(deserialize_with = "de_null_default")]
    data: String,
    #[serde(deserialize_with = "de_null_default")]
    id: String,
    #[serde(deserialize_with = "de_null_default")]
    name: String,
    input: Option<RawJson>,
    #[serde(deserialize_with = "de_null_default")]
    thought_signature: String,
    #[serde(deserialize_with = "de_null_default")]
    tool_use_id: String,
    #[serde(deserialize_with = "de_null_default")]
    content: Vec<ContentBlock>,
    #[serde(deserialize_with = "de_null_default")]
    is_error: bool,
    #[serde(flatten)]
    extra: JsonObject,
}

impl<'de> Deserialize<'de> for ContentBlock {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = RawBlockWire::deserialize(d)?;
        Ok(match raw.r#type.as_str() {
            "text" => Self::Text { text: raw.text },
            "image" => Self::Image {
                source: raw.source.unwrap_or(serde_json::Value::Null),
            },
            "thinking" => Self::Thinking {
                thinking: raw.thinking,
                signature: raw.signature,
            },
            "redacted_thinking" => Self::RedactedThinking { data: raw.data },
            "tool_use" => Self::ToolUse {
                id: raw.id,
                name: raw.name,
                input: raw.input,
                thought_signature: raw.thought_signature,
            },
            "tool_result" => Self::ToolResult {
                tool_use_id: raw.tool_use_id,
                content: raw.content,
                is_error: raw.is_error,
            },
            "compact_boundary" => Self::CompactBoundary { input: raw.input },
            _ => {
                let mut fields = raw.extra;
                if !raw.text.is_empty() {
                    fields.insert("text".into(), serde_json::Value::String(raw.text));
                }
                if let Some(src) = raw.source {
                    fields.insert("source".into(), src);
                }
                if !raw.id.is_empty() {
                    fields.insert("id".into(), serde_json::Value::String(raw.id));
                }
                if !raw.name.is_empty() {
                    fields.insert("name".into(), serde_json::Value::String(raw.name));
                }
                if let Some(inp) = raw.input
                    && let Ok(v) = serde_json::from_str::<serde_json::Value>(inp.get())
                {
                    fields.insert("input".into(), v);
                }
                Self::Other {
                    block_type: raw.r#type,
                    fields,
                }
            }
        })
    }
}

// ---------------------------------------------------------------- Message

/// One conversation turn.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Message {
    /// Speaker role.
    pub role: Role,
    /// Content blocks (`null` deserializes as empty).
    #[serde(deserialize_with = "de_null_default")]
    pub content: Vec<ContentBlock>,
}

impl Message {
    /// Builds a message with the given role and content blocks.
    #[must_use]
    pub fn new(role: Role, content: Vec<ContentBlock>) -> Self {
        Self { role, content }
    }

    /// Builds a user text [`Message`].
    #[must_use]
    pub fn user_text(s: impl Into<String>) -> Self {
        Self::new(Role::User, vec![ContentBlock::text(s)])
    }

    /// Builds an assistant text [`Message`].
    #[must_use]
    pub fn assistant_text(s: impl Into<String>) -> Self {
        Self::new(Role::Assistant, vec![ContentBlock::text(s)])
    }

    /// Content blocks slice.
    #[must_use]
    pub fn blocks(&self) -> &[ContentBlock] {
        &self.content
    }

    /// Iterator over borrowed `tool_use` blocks (zero allocations).
    pub fn tool_uses(&self) -> impl Iterator<Item = &ContentBlock> {
        self.content.iter().filter(|b| b.is_tool_use())
    }

    /// Returns `true` if the message contains at least one `tool_use` block.
    #[must_use]
    pub fn has_tool_uses(&self) -> bool {
        self.content.iter().any(ContentBlock::is_tool_use)
    }

    /// Concatenation of all `text` blocks.
    #[must_use]
    pub fn text(&self) -> String {
        let cap: usize = self
            .content
            .iter()
            .filter_map(ContentBlock::as_text)
            .map(str::len)
            .sum();
        let mut out = String::with_capacity(cap);
        for t in self.content.iter().filter_map(ContentBlock::as_text) {
            out.push_str(t);
        }
        out
    }
}

// ---------------------------------------------------------------- Usage

/// Token accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Usage {
    /// Total input, cached tokens included.
    pub input_tokens: u64,
    /// Output tokens.
    pub output_tokens: u64,
    /// Cached subset of input read from cache.
    pub cache_read_tokens: u64,
    /// Cached subset of input written to cache.
    pub cache_write_tokens: u64,
}

impl Usage {
    /// Adds `other` into `self` with saturating arithmetic.
    pub fn add_saturating(&mut self, other: Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.cache_read_tokens = self
            .cache_read_tokens
            .saturating_add(other.cache_read_tokens);
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(other.cache_write_tokens);
    }

    /// Echoed input/cache fields take the max; output accumulates.
    pub fn merge_echo(&mut self, other: Self) {
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.input_tokens = self.input_tokens.max(other.input_tokens);
        self.cache_read_tokens = self.cache_read_tokens.max(other.cache_read_tokens);
        self.cache_write_tokens = self.cache_write_tokens.max(other.cache_write_tokens);
    }
}

impl Add for Usage {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self::Output {
        self.add_saturating(rhs);
        self
    }
}

impl AddAssign for Usage {
    fn add_assign(&mut self, rhs: Self) {
        self.add_saturating(rhs);
    }
}

// ---------------------------------------------------------------- ToolSchema & ToolChoice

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

/// Prompt-caching retention policy for Anthropic requests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheRetention {
    /// Disable Anthropic `cache_control` breakpoints.
    None,
    /// Ephemeral 5-minute TTL (`{"type": "ephemeral"}`).
    #[default]
    Short,
    /// Ephemeral 1-hour TTL (`{"type": "ephemeral", "ttl": "1h"}`).
    Long,
}

// ---------------------------------------------------------------- CompletionRequest

/// A provider-neutral model invocation.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct CompletionRequest {
    /// Optional per-request model id override (`None` uses the provider's configured model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// System prompt segments, joined with blank lines.
    #[serde(alias = "System")]
    pub system: Vec<String>,
    /// Index in `system` splitting the cacheable prefix from dynamic content (`None` disables).
    #[serde(alias = "DynamicBoundary", deserialize_with = "de_nonzero_usize_opt")]
    pub dynamic_boundary: Option<usize>,
    /// Conversation history.
    #[serde(alias = "Messages")]
    pub messages: Vec<Message>,
    /// Tools available to the model.
    #[serde(alias = "Tools")]
    pub tools: Vec<ToolSchema>,
    /// Maximum output tokens (`None` = provider default).
    #[serde(alias = "MaxTokens", deserialize_with = "de_nonzero_u32_opt")]
    pub max_tokens: Option<u32>,
    /// Sampling temperature.
    #[serde(alias = "Temperature")]
    pub temperature: Option<f64>,
    /// Nucleus sampling `top_p`.
    pub top_p: Option<f64>,
    /// Top-k sampling `top_k`.
    pub top_k: Option<u32>,
    /// Tool selection policy.
    pub tool_choice: Option<ToolChoice>,
    /// Stop sequences.
    #[serde(alias = "Stop")]
    pub stop: Vec<String>,
    /// Per-request thinking override (`None` inherits `ProviderConfig.thinking_type`).
    #[serde(alias = "Thinking", deserialize_with = "de_nonempty_string_opt")]
    pub thinking: Option<String>,
    /// Thinking token budget for Anthropic `"thinking": {"type": "enabled", "budget_tokens": N}`.
    #[serde(deserialize_with = "de_nonzero_u32_opt")]
    pub thinking_budget_tokens: Option<u32>,
    /// Per-request reasoning effort override (`None` inherits `ProviderConfig.reasoning_effort`).
    #[serde(deserialize_with = "de_nonempty_string_opt")]
    pub reasoning_effort: Option<String>,
    /// Unified cross-provider thinking level (`None` falls back to `ProviderConfig.thinking_level`
    /// or legacy `thinking`/`reasoning_effort`).
    #[serde(alias = "thinkingLevel")]
    pub thinking_level: Option<ThinkingLevel>,
    /// Optional per-level thinking token budgets (overrides provider defaults for budget mode and
    /// output headroom).
    #[serde(alias = "thinkingBudgets")]
    pub thinking_budgets: Option<ThinkingBudgets>,
    /// Suppresses thinking summary display where supported (Anthropic `display: "omitted"`,
    /// Gemini `includeThoughts: false`, OpenAI Responses/Codex omit `reasoning.summary`).
    #[serde(alias = "hideThinkingSummary")]
    pub hide_thinking_summary: bool,
    /// Session identifier for prompt caching, credential stickiness, and Codex headers.
    #[serde(deserialize_with = "de_nonempty_string_opt")]
    pub session_id: Option<String>,
    /// Optional `metadata.user_id` override (Anthropic).
    #[serde(deserialize_with = "de_nonempty_string_opt")]
    pub metadata_user_id: Option<String>,
    /// Per-request prompt-caching retention (`None` inherits `ProviderConfig.cache_retention`).
    pub cache_retention: Option<CacheRetention>,
    /// Optional caller-owned Gemini context cache resource name (`cachedContents/...`).
    #[serde(deserialize_with = "de_nonempty_string_opt")]
    pub cached_content: Option<String>,
    /// Additional HTTP headers forwarded to the provider.
    #[serde(skip)]
    pub extra_headers: HeaderMap,
}

// ---------------------------------------------------------------- StreamEvent

/// One normalized streaming event emitted by [`crate::Provider::stream`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamEvent {
    /// Start of message carrying initial input/cache token usage.
    MessageStart { usage: Usage },
    /// Incremental assistant text chunk.
    TextDelta(String),
    /// Incremental model thinking chunk.
    ThinkingDelta(String),
    /// Thinking block signature chunk.
    ThinkingSignature(String),
    /// Encrypted redacted-thinking payload.
    RedactedThinking(String),
    /// Beginning of a tool call.
    ToolUseStart {
        index: usize,
        id: String,
        name: String,
    },
    /// Incremental JSON argument fragment for a tool call.
    ToolInputJson { index: usize, partial_json: String },
    /// Per-tool-call thought signature (Gemini / OpenAI dialects).
    ToolUseSignature { index: usize, signature: String },
    /// Final stop reason and updated usage delta.
    MessageDelta {
        stop_reason: Option<String>,
        usage: Usage,
    },
    /// Terminal frame marking stream completion.
    MessageStop,
}

impl StreamEvent {
    /// Returns `true` when this event is [`StreamEvent::MessageStop`].
    #[must_use]
    pub const fn is_stop(&self) -> bool {
        matches!(self, Self::MessageStop)
    }
}

// ---------------------------------------------------------------- ProviderFormat & MaxTokensField

/// Supported LLM wire protocols.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProviderFormat {
    /// Anthropic Messages API.
    #[default]
    #[serde(rename = "anthropic")]
    Anthropic,
    /// OpenAI Chat Completions API.
    #[serde(rename = "openai")]
    OpenAi,
    /// OpenAI Responses API.
    #[serde(rename = "openai-responses")]
    OpenAiResponses,
    /// OpenAI Codex (ChatGPT OAuth) Responses API.
    #[serde(rename = "openai-codex")]
    OpenAiCodex,
    /// Native Google Gemini Generative Language API (`v1beta`).
    #[serde(rename = "gemini")]
    Gemini,
}

impl ProviderFormat {
    /// Canonical wire/config identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
            Self::OpenAiResponses => "openai-responses",
            Self::OpenAiCodex => "openai-codex",
            Self::Gemini => "gemini",
        }
    }
}

impl fmt::Display for ProviderFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProviderFormat {
    type Err = LlmError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "anthropic" => Ok(Self::Anthropic),
            "openai" => Ok(Self::OpenAi),
            "openai-responses" => Ok(Self::OpenAiResponses),
            "openai-codex" => Ok(Self::OpenAiCodex),
            "gemini" => Ok(Self::Gemini),
            other => Err(LlmError::UnknownFormat(other.to_owned())),
        }
    }
}

/// OpenAI Chat Completions output token cap field name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MaxTokensField {
    /// Classic `max_tokens`.
    #[default]
    #[serde(rename = "max_tokens")]
    MaxTokens,
    /// Modern `max_completion_tokens`.
    #[serde(rename = "max_completion_tokens")]
    MaxCompletionTokens,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc<T: Serialize>(v: &T) -> String {
        serde_json::to_string(v).unwrap_or_default()
    }

    #[test]
    fn thinking_block_keeps_empty_thinking() {
        let b = ContentBlock::thinking("", "s");
        assert_eq!(
            enc(&b),
            r#"{"type":"thinking","thinking":"","signature":"s"}"#
        );
    }

    #[test]
    fn plain_block_omits_empty_fields() {
        let b = ContentBlock::tool_result_text("t", "<x>", true);
        assert_eq!(
            enc(&b),
            r#"{"type":"tool_result","tool_use_id":"t","content":[{"type":"text","text":"<x>"}],"is_error":true}"#
        );
        let decoded: Message = serde_json::from_str(r#"{"role":"user","content":null}"#).unwrap();
        assert_eq!(decoded.role, Role::User);
        assert!(decoded.content.is_empty());
    }

    #[test]
    fn usage_saturates_and_merges() {
        let mut u = Usage {
            input_tokens: u64::MAX,
            ..Default::default()
        };
        u += Usage {
            input_tokens: 1,
            ..Default::default()
        };
        assert_eq!(u.input_tokens, u64::MAX);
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
    fn message_helpers_and_legacy_request_aliases() {
        let m = Message::new(
            Role::Assistant,
            vec![
                ContentBlock::text("a"),
                ContentBlock::tool_use("x", "Read", None),
                ContentBlock::text("b"),
            ],
        );
        assert_eq!(m.text(), "ab");
        assert_eq!(m.tool_uses().count(), 1);
        assert!(!Message::user_text("q").has_tool_uses());

        let req: CompletionRequest = serde_json::from_str(
            r#"{"System":["s"],"DynamicBoundary":1,"MaxTokens":100,"Thinking":"adaptive","Stop":["END"]}"#,
        )
        .unwrap();
        assert_eq!(req.system, vec!["s"]);
        assert_eq!(req.dynamic_boundary, Some(1));
        assert_eq!(req.max_tokens, Some(100));
        assert_eq!(req.thinking.as_deref(), Some("adaptive"));
        assert_eq!(req.stop, vec!["END"]);
    }

    #[test]
    fn provider_format_round_trip() {
        for (raw, expected) in [
            ("anthropic", ProviderFormat::Anthropic),
            ("openai", ProviderFormat::OpenAi),
            ("openai-responses", ProviderFormat::OpenAiResponses),
            ("openai-codex", ProviderFormat::OpenAiCodex),
            ("gemini", ProviderFormat::Gemini),
        ] {
            assert_eq!(raw.parse::<ProviderFormat>().unwrap(), expected);
            assert_eq!(expected.to_string(), raw);
        }
        assert!(matches!(
            "bogus".parse::<ProviderFormat>(),
            Err(LlmError::UnknownFormat(_))
        ));
    }
}
