//! Shared input conversion, tool encoding, and SSE frame parsing for OpenAI Responses and Codex.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::context::{Error, errorf};
use super::credentials::sha256_hex;
use super::openai::flatten_text;
use super::types::{
    BLOCK_IMAGE, BLOCK_TEXT, BLOCK_TOOL_RESULT, BLOCK_TOOL_USE, ContentBlock, JsonObject, Message,
    StreamEvent, ToolChoice, Usage, de_null_default, se,
};

#[derive(Serialize)]
pub(crate) struct OrTool<'a> {
    pub(crate) r#type: &'static str,
    pub(crate) name: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    pub(crate) description: &'a str,
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    pub(crate) parameters: &'a JsonObject,
    pub(crate) strict: bool,
}

#[derive(Serialize, Default)]
pub(crate) struct InputItem {
    #[serde(skip_serializing_if = "str::is_empty")]
    pub(crate) r#type: &'static str,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) content: Option<Value>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) call_id: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) name: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) arguments: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) output: Option<Value>,
}

pub(crate) fn image_source_to_url(source: &Value) -> Option<String> {
    match source.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let mt = source
                .get("media_type")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("image/png");
            let data = source
                .get("data")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())?;
            Some(format!("data:{mt};base64,{data}"))
        }
        Some("url") => source
            .get("url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        _ => None,
    }
}

pub(crate) fn encode_responses_tool_choice(tc: &ToolChoice) -> Value {
    match tc {
        ToolChoice::Auto => Value::String("auto".into()),
        ToolChoice::Any => Value::String("required".into()),
        ToolChoice::None => Value::String("none".into()),
        ToolChoice::Tool(name) => json!({ "type": "function", "name": name }),
    }
}

/// Sanitizes and bounds a Responses/Codex `call_id` to `[a-zA-Z0-9_-]` and at most `max_len` bytes,
/// appending a deterministic short hash suffix when modified or truncated to prevent collisions.
pub(crate) fn sanitize_call_id(id: &str, max_len: Option<usize>) -> String {
    let Some(max) = max_len else {
        return id.to_owned();
    };
    let trimmed = id.trim();
    if trimmed.is_empty() {
        return "call".to_owned();
    }
    let clean: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let changed = clean != trimmed;
    if !changed && clean.len() <= max {
        return clean;
    }
    let hash = sha256_hex(trimmed.as_bytes());
    let suffix = &hash[..8];
    if max <= suffix.len() + 1 {
        return hash[..max.min(hash.len())].to_owned();
    }
    let prefix_max = max - suffix.len() - 1;
    let prefix_len = clean.len().min(prefix_max);
    let prefix = clean[..prefix_len].trim_end_matches('_');
    if prefix.is_empty() {
        format!("call_{suffix}")
    } else {
        format!("{prefix}_{suffix}")
    }
}

fn encode_tool_result_output(blocks: &[ContentBlock]) -> Value {
    let has_image = blocks.iter().any(|b| {
        b.r#type == BLOCK_IMAGE && b.source.as_ref().and_then(image_source_to_url).is_some()
    });
    if !has_image {
        return Value::String(flatten_text(blocks));
    }
    let mut parts = Vec::new();
    for b in blocks {
        match b.r#type.as_str() {
            BLOCK_TEXT if !b.text.is_empty() => {
                parts.push(json!({ "type": "input_text", "text": b.text }));
            }
            BLOCK_IMAGE => {
                if let Some(src) = &b.source
                    && let Some(url) = image_source_to_url(src)
                {
                    parts.push(json!({ "type": "input_image", "image_url": url }));
                }
            }
            _ => {}
        }
    }
    if parts.is_empty() {
        Value::String(String::new())
    } else {
        Value::Array(parts)
    }
}

fn text_part(role: &str, text: String) -> Value {
    if role == "assistant" {
        json!({ "type": "output_text", "text": text, "annotations": [] })
    } else {
        json!({ "type": "input_text", "text": text })
    }
}

/// Converts provider-neutral messages into Responses API input items.
///
/// - When `call_id_max_len` is `Some(64)` (Codex), call IDs are sanitized and bounded with a
///   collision-resistant hash suffix.
/// - When `structured_messages` is `true` (Codex), message items always carry `"type": "message"`
///   and an array `content` of `{type: "input_text"|"output_text", text}` parts.
pub(crate) fn to_responses_input(
    msgs: &[Message],
    call_id_max_len: Option<usize>,
    structured_messages: bool,
) -> Vec<InputItem> {
    let mut out = Vec::new();
    for m in msgs {
        let mut text = String::new();
        let mut parts: Vec<Value> = Vec::new();
        let mut use_parts = structured_messages;

        let flush = |text: &mut String,
                     parts: &mut Vec<Value>,
                     use_parts: &mut bool,
                     out: &mut Vec<InputItem>| {
            if *use_parts {
                if !text.is_empty() {
                    parts.push(text_part(&m.role, std::mem::take(text)));
                }
                if !parts.is_empty() {
                    out.push(InputItem {
                        r#type: if structured_messages { "message" } else { "" },
                        role: m.role.clone(),
                        content: Some(Value::Array(std::mem::take(parts))),
                        ..Default::default()
                    });
                }
                *use_parts = structured_messages;
            } else if !text.is_empty() {
                out.push(InputItem {
                    role: m.role.clone(),
                    content: Some(Value::String(std::mem::take(text))),
                    ..Default::default()
                });
            }
        };

        for b in m.blocks() {
            match b.r#type.as_str() {
                BLOCK_TEXT => {
                    if use_parts {
                        if !b.text.is_empty() {
                            parts.push(text_part(&m.role, b.text.clone()));
                        }
                    } else {
                        text.push_str(&b.text);
                    }
                }
                BLOCK_IMAGE => {
                    if let Some(src) = &b.source
                        && let Some(url) = image_source_to_url(src)
                    {
                        if !use_parts {
                            use_parts = true;
                            if !text.is_empty() {
                                parts.push(text_part(&m.role, std::mem::take(&mut text)));
                            }
                        }
                        parts.push(json!({
                            "type": "input_image",
                            "image_url": url,
                        }));
                    }
                }
                BLOCK_TOOL_USE => {
                    flush(&mut text, &mut parts, &mut use_parts, &mut out);
                    let args = b.input.as_deref().map_or("", |r| r.get());
                    out.push(InputItem {
                        r#type: "function_call",
                        call_id: sanitize_call_id(&b.id, call_id_max_len),
                        name: b.name.clone(),
                        arguments: if args.trim().is_empty() {
                            "{}".into()
                        } else {
                            args.to_owned()
                        },
                        ..Default::default()
                    });
                }
                BLOCK_TOOL_RESULT => {
                    flush(&mut text, &mut parts, &mut use_parts, &mut out);
                    out.push(InputItem {
                        r#type: "function_call_output",
                        call_id: sanitize_call_id(&b.tool_use_id, call_id_max_len),
                        output: Some(encode_tool_result_output(&b.content)),
                        ..Default::default()
                    });
                }
                _ => {}
            }
        }
        flush(&mut text, &mut parts, &mut use_parts, &mut out);
    }
    out
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct CachedDetails {
    pub(crate) cached_tokens: i64,
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct OrUsage {
    pub(crate) input_tokens: i64,
    pub(crate) output_tokens: i64,
    #[serde(deserialize_with = "de_null_default")]
    pub(crate) input_tokens_details: CachedDetails,
}

impl OrUsage {
    pub(crate) fn norm(&self) -> Usage {
        Usage {
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            cache_read_tokens: self.input_tokens_details.cached_tokens,
            cache_write_tokens: 0,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct Reason {
    #[serde(deserialize_with = "de_null_default")]
    pub(crate) reason: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct ErrMsg {
    #[serde(deserialize_with = "de_null_default")]
    pub(crate) code: String,
    #[serde(deserialize_with = "de_null_default")]
    pub(crate) message: String,
}

impl ErrMsg {
    fn format(&self) -> Option<String> {
        match (!self.code.is_empty(), !self.message.is_empty()) {
            (true, true) => Some(format!("({}) {}", self.code, self.message)),
            (false, true) => Some(self.message.clone()),
            (true, false) => Some(self.code.clone()),
            (false, false) => None,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FrameItem {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    #[serde(deserialize_with = "de_null_default")]
    call_id: String,
    #[serde(deserialize_with = "de_null_default")]
    name: String,
    #[serde(deserialize_with = "de_null_default")]
    arguments: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FrameResponse {
    #[serde(deserialize_with = "de_null_default")]
    status: String,
    incomplete_details: Option<Reason>,
    usage: Option<OrUsage>,
    error: Option<ErrMsg>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Frame {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    output_index: Option<i64>,
    #[serde(deserialize_with = "de_null_default")]
    item: FrameItem,
    #[serde(deserialize_with = "de_null_default")]
    delta: String,
    #[serde(deserialize_with = "de_null_default")]
    text: String,
    #[serde(deserialize_with = "de_null_default")]
    refusal: String,
    #[serde(deserialize_with = "de_null_default")]
    arguments: String,
    #[serde(deserialize_with = "de_null_default")]
    response: FrameResponse,
    error: Option<ErrMsg>,
    #[serde(deserialize_with = "de_null_default")]
    message: String,
}

/// Per-stream parser state for Responses / Codex SSE streams.
///
/// Tracks seen tool calls (to promote `stop_reason` to `"tool_use"`) and maps `output_index`
/// to stable `tool_index` values so parallel tool-call argument deltas accumulate accurately.
#[derive(Default)]
pub(crate) struct ResponsesStreamState {
    seen_tool_call: bool,
    tool_index_by_output: HashMap<i64, i64>,
    tool_has_args: HashSet<i64>,
    seen_text_delta: HashSet<i64>,
    seen_reasoning_delta: HashSet<i64>,
    next_tool_index: i64,
}

impl ResponsesStreamState {
    pub(crate) fn parse_frame(
        &mut self,
        event: &str,
        data: &str,
        err_prefix: &str,
    ) -> Result<Vec<StreamEvent>, Error> {
        let f = match serde_json::from_str::<Frame>(data) {
            Ok(f) => f,
            Err(_) => {
                if event == "error" || event == "response.failed" {
                    return Err(errorf(format!("{err_prefix}: {}", data.trim())));
                }
                return Ok(Vec::new());
            }
        };
        let kind = if event.is_empty() {
            f.r#type.as_str()
        } else {
            event
        };
        match kind {
            "response.output_item.added" if f.item.r#type == "function_call" => {
                self.seen_tool_call = true;
                let idx = self.next_tool_index;
                self.next_tool_index += 1;
                if let Some(out_idx) = f.output_index {
                    self.tool_index_by_output.insert(out_idx, idx);
                }
                Ok(vec![StreamEvent {
                    tool_id: f.item.call_id,
                    tool_name: f.item.name,
                    tool_index: idx,
                    ..StreamEvent::of(se::TOOL_USE_START)
                }])
            }
            "response.output_item.done" if f.item.r#type == "function_call" => {
                let mut out = Vec::new();
                let idx = match f
                    .output_index
                    .and_then(|oi| self.tool_index_by_output.get(&oi).copied())
                {
                    Some(existing) => existing,
                    None => {
                        self.seen_tool_call = true;
                        let idx = self.next_tool_index;
                        self.next_tool_index += 1;
                        if let Some(oi) = f.output_index {
                            self.tool_index_by_output.insert(oi, idx);
                        }
                        out.push(StreamEvent {
                            tool_id: f.item.call_id,
                            tool_name: f.item.name,
                            tool_index: idx,
                            ..StreamEvent::of(se::TOOL_USE_START)
                        });
                        idx
                    }
                };
                if !f.item.arguments.is_empty() && self.tool_has_args.insert(idx) {
                    out.push(StreamEvent {
                        tool_index: idx,
                        ..StreamEvent::text(se::TOOL_INPUT_JSON, f.item.arguments)
                    });
                }
                Ok(out)
            }
            "response.output_text.delta" | "response.refusal.delta" if !f.delta.is_empty() => {
                self.seen_text_delta.insert(f.output_index.unwrap_or(-1));
                Ok(vec![StreamEvent::text(se::TEXT_DELTA, f.delta)])
            }
            "response.output_text.done" | "response.refusal.done" => {
                let txt = if !f.text.is_empty() {
                    f.text
                } else {
                    f.refusal
                };
                let oi = f.output_index.unwrap_or(-1);
                if !txt.is_empty() && self.seen_text_delta.insert(oi) {
                    Ok(vec![StreamEvent::text(se::TEXT_DELTA, txt)])
                } else {
                    Ok(Vec::new())
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta"
                if !f.delta.is_empty() =>
            {
                self.seen_reasoning_delta
                    .insert(f.output_index.unwrap_or(-1));
                Ok(vec![StreamEvent::text(se::THINKING_DELTA, f.delta)])
            }
            "response.reasoning_summary_text.done" | "response.reasoning_text.done" => {
                let oi = f.output_index.unwrap_or(-1);
                if !f.text.is_empty() && self.seen_reasoning_delta.insert(oi) {
                    Ok(vec![StreamEvent::text(se::THINKING_DELTA, f.text)])
                } else {
                    Ok(Vec::new())
                }
            }
            "response.function_call_arguments.delta" if !f.delta.is_empty() => {
                let tool_index = f
                    .output_index
                    .and_then(|oi| self.tool_index_by_output.get(&oi).copied())
                    .unwrap_or_else(|| (self.next_tool_index - 1).max(0));
                self.tool_has_args.insert(tool_index);
                Ok(vec![StreamEvent {
                    tool_index,
                    ..StreamEvent::text(se::TOOL_INPUT_JSON, f.delta)
                }])
            }
            "response.function_call_arguments.done" if !f.arguments.is_empty() => {
                let tool_index = f
                    .output_index
                    .and_then(|oi| self.tool_index_by_output.get(&oi).copied())
                    .unwrap_or_else(|| (self.next_tool_index - 1).max(0));
                if self.tool_has_args.insert(tool_index) {
                    Ok(vec![StreamEvent {
                        tool_index,
                        ..StreamEvent::text(se::TOOL_INPUT_JSON, f.arguments)
                    }])
                } else {
                    Ok(Vec::new())
                }
            }
            "response.completed" | "response.incomplete" | "response.done" => {
                if f.response.status == "failed" {
                    let msg = f
                        .response
                        .error
                        .and_then(|e| e.format())
                        .unwrap_or_else(|| "response failed".to_owned());
                    return Err(errorf(format!("{err_prefix}: {msg}")));
                }
                let reason = f
                    .response
                    .incomplete_details
                    .as_ref()
                    .map(|d| d.reason.as_str())
                    .unwrap_or("");
                let stop_reason = if f.response.status == "cancelled" {
                    "cancelled"
                } else if reason == "max_output_tokens" {
                    "max_tokens"
                } else if reason == "content_filter" {
                    "content_filter"
                } else if self.seen_tool_call {
                    "tool_use"
                } else {
                    "end_turn"
                };
                Ok(vec![
                    StreamEvent {
                        stop_reason: stop_reason.into(),
                        usage: f
                            .response
                            .usage
                            .as_ref()
                            .map(OrUsage::norm)
                            .unwrap_or_default(),
                        ..StreamEvent::of(se::MESSAGE_DELTA)
                    },
                    StreamEvent::of(se::MESSAGE_STOP),
                ])
            }
            "response.failed" | "error" => {
                let msg = f
                    .response
                    .error
                    .and_then(|e| e.format())
                    .or_else(|| f.error.and_then(|e| e.format()))
                    .or_else(|| (!f.message.is_empty()).then_some(f.message))
                    .unwrap_or_else(|| "stream error".to_owned());
                Err(errorf(format!("{err_prefix}: {msg}")))
            }
            _ => Ok(Vec::new()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ROLE_USER, image_block, tool_result_text};

    #[test]
    fn sanitize_call_id_bounds_and_avoids_collisions() {
        assert_eq!(sanitize_call_id("call_abc-123", Some(64)), "call_abc-123");
        let a = format!("{}A", "x".repeat(70));
        let b = format!("{}B", "x".repeat(70));
        let sa = sanitize_call_id(&a, Some(64));
        let sb = sanitize_call_id(&b, Some(64));
        assert!(sa.len() <= 64 && sb.len() <= 64);
        assert_ne!(sa, sb);
        let piped = sanitize_call_id("call_1|item_2", Some(64));
        assert!(
            piped
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        );
    }

    #[test]
    fn empty_and_image_tool_results_preserve_output() {
        let msgs = vec![Message::new(
            ROLE_USER,
            vec![
                tool_result_text("c1", "", false),
                ContentBlock {
                    r#type: BLOCK_TOOL_RESULT.into(),
                    tool_use_id: "c2".into(),
                    content: vec![image_block(json!({
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "AAAA"
                    }))],
                    ..Default::default()
                },
            ],
        )];
        let items = to_responses_input(&msgs, None, true);
        let v0 = serde_json::to_value(&items[0]).unwrap();
        assert_eq!(v0["output"], Value::String(String::new()));
        let v1 = serde_json::to_value(&items[1]).unwrap();
        let arr = v1["output"].as_array().unwrap();
        assert_eq!(arr[0]["type"], "input_image");
        assert_eq!(arr[0]["image_url"], "data:image/png;base64,AAAA");
    }

    #[test]
    fn stream_state_promotes_tool_use_and_extracts_response_failed() {
        let mut st = ResponsesStreamState::default();
        let evs = st
            .parse_frame(
                "response.output_item.added",
                r#"{"output_index":0,"item":{"type":"function_call","call_id":"c1","name":"Read"}}"#,
                "openai-codex",
            )
            .unwrap();
        assert_eq!(evs[0].r#type, se::TOOL_USE_START);
        let done = st
            .parse_frame(
                "response.completed",
                r#"{"response":{"usage":{"input_tokens":3,"output_tokens":4}}}"#,
                "openai-codex",
            )
            .unwrap();
        assert_eq!(done.len(), 2);
        assert_eq!(done[0].stop_reason, "tool_use");
        assert_eq!(done[1].r#type, se::MESSAGE_STOP);

        let err = st
            .parse_frame(
                "response.failed",
                r#"{"response":{"error":{"message":"quota exceeded"}}}"#,
                "openai-codex",
            )
            .unwrap_err();
        assert_eq!(err.to_string(), "openai-codex: quota exceeded");
    }
}
