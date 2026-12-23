//! Shared input conversion, tool encoding, and SSE frame parsing for OpenAI Responses and Codex.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::credentials::sha256_hex;
use crate::error::{LlmError, Result};
use crate::openai::flatten_text;
use crate::types::{
    ContentBlock, JsonObject, Message, Role, StreamEvent, ToolChoice, Usage, de_null_default,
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
    let has_image = blocks.iter().any(
        |b| matches!(b, ContentBlock::Image { source } if image_source_to_url(source).is_some()),
    );
    if !has_image {
        return Value::String(flatten_text(blocks));
    }
    let mut parts = Vec::new();
    for b in blocks {
        match b {
            ContentBlock::Text { text } if !text.is_empty() => {
                parts.push(json!({ "type": "input_text", "text": text }));
            }
            ContentBlock::Image { source } => {
                if let Some(url) = image_source_to_url(source) {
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

fn text_part(role: &Role, text: &str) -> Value {
    if role.is_assistant() {
        json!({ "type": "output_text", "text": text, "annotations": [] })
    } else {
        json!({ "type": "input_text", "text": text })
    }
}

/// Converts provider-neutral messages into Responses API input items.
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
                    parts.push(text_part(&m.role, text));
                    text.clear();
                }
                if !parts.is_empty() {
                    out.push(InputItem {
                        r#type: if structured_messages { "message" } else { "" },
                        role: m.role.as_str().to_owned(),
                        content: Some(Value::Array(std::mem::take(parts))),
                        ..Default::default()
                    });
                }
                *use_parts = structured_messages;
            } else if !text.is_empty() {
                out.push(InputItem {
                    role: m.role.as_str().to_owned(),
                    content: Some(Value::String(std::mem::take(text))),
                    ..Default::default()
                });
            }
        };

        for b in m.blocks() {
            match b {
                ContentBlock::Text { text: t } => {
                    if use_parts {
                        if !t.is_empty() {
                            parts.push(text_part(&m.role, t));
                        }
                    } else {
                        text.push_str(t);
                    }
                }
                ContentBlock::Image { source } => {
                    if let Some(url) = image_source_to_url(source) {
                        if !use_parts {
                            use_parts = true;
                            if !text.is_empty() {
                                parts.push(text_part(&m.role, &text));
                                text.clear();
                            }
                        }
                        parts.push(json!({
                            "type": "input_image",
                            "image_url": url,
                        }));
                    }
                }
                ContentBlock::ToolUse {
                    id, name, input, ..
                } => {
                    flush(&mut text, &mut parts, &mut use_parts, &mut out);
                    let args = input.as_deref().map_or("", |r| r.get());
                    out.push(InputItem {
                        r#type: "function_call",
                        call_id: sanitize_call_id(id, call_id_max_len),
                        name: name.clone(),
                        arguments: if args.trim().is_empty() {
                            "{}".into()
                        } else {
                            args.to_owned()
                        },
                        ..Default::default()
                    });
                }
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    ..
                } => {
                    flush(&mut text, &mut parts, &mut use_parts, &mut out);
                    out.push(InputItem {
                        r#type: "function_call_output",
                        call_id: sanitize_call_id(tool_use_id, call_id_max_len),
                        output: Some(encode_tool_result_output(content)),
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
    #[serde(deserialize_with = "de_null_default")]
    pub(crate) cached_tokens: u64,
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct OrUsage {
    #[serde(deserialize_with = "de_null_default")]
    pub(crate) input_tokens: u64,
    #[serde(deserialize_with = "de_null_default")]
    pub(crate) output_tokens: u64,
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
pub(crate) fn response_stop(status: &str, details: Option<&Reason>, tool: bool) -> &'static str {
    match (status, details.map(|d| d.reason.as_str())) {
        ("cancelled", _) => "cancelled",
        (_, Some("max_output_tokens")) => "max_tokens",
        (_, Some("content_filter")) => "content_filter",
        _ if tool => "tool_use",
        _ => "end_turn",
    }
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
#[derive(Default)]
pub(crate) struct ResponsesStreamState {
    seen_tool_call: bool,
    tool_index_by_output: HashMap<i64, usize>,
    tool_has_args: HashSet<usize>,
    seen_text_delta: HashSet<i64>,
    seen_reasoning_delta: HashSet<i64>,
    next_tool_index: usize,
}

impl ResponsesStreamState {
    pub(crate) fn parse_frame(
        &mut self,
        event: &str,
        data: &str,
        err_prefix: &str,
    ) -> Result<Vec<StreamEvent>> {
        let f = match serde_json::from_str::<Frame>(data) {
            Ok(f) => f,
            Err(_) => {
                if event == "error" || event == "response.failed" {
                    return Err(LlmError::provider(err_prefix, data.trim()));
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
                Ok(vec![StreamEvent::ToolUseStart {
                    index: idx,
                    id: f.item.call_id,
                    name: f.item.name,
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
                        out.push(StreamEvent::ToolUseStart {
                            index: idx,
                            id: f.item.call_id,
                            name: f.item.name,
                        });
                        idx
                    }
                };
                if !f.item.arguments.is_empty() && self.tool_has_args.insert(idx) {
                    out.push(StreamEvent::ToolInputJson {
                        index: idx,
                        partial_json: f.item.arguments,
                    });
                }
                Ok(out)
            }
            "response.output_text.delta" | "response.refusal.delta" if !f.delta.is_empty() => {
                self.seen_text_delta.insert(f.output_index.unwrap_or(-1));
                Ok(vec![StreamEvent::TextDelta(f.delta)])
            }
            "response.output_text.done" | "response.refusal.done" => {
                let txt = if !f.text.is_empty() {
                    f.text
                } else {
                    f.refusal
                };
                let oi = f.output_index.unwrap_or(-1);
                if !txt.is_empty() && self.seen_text_delta.insert(oi) {
                    Ok(vec![StreamEvent::TextDelta(txt)])
                } else {
                    Ok(Vec::new())
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta"
                if !f.delta.is_empty() =>
            {
                self.seen_reasoning_delta
                    .insert(f.output_index.unwrap_or(-1));
                Ok(vec![StreamEvent::ThinkingDelta(f.delta)])
            }
            "response.reasoning_summary_text.done" | "response.reasoning_text.done" => {
                let oi = f.output_index.unwrap_or(-1);
                if !f.text.is_empty() && self.seen_reasoning_delta.insert(oi) {
                    Ok(vec![StreamEvent::ThinkingDelta(f.text)])
                } else {
                    Ok(Vec::new())
                }
            }
            "response.function_call_arguments.delta" if !f.delta.is_empty() => {
                let tool_index = f
                    .output_index
                    .and_then(|oi| self.tool_index_by_output.get(&oi).copied())
                    .unwrap_or_else(|| self.next_tool_index.saturating_sub(1));
                self.tool_has_args.insert(tool_index);
                Ok(vec![StreamEvent::ToolInputJson {
                    index: tool_index,
                    partial_json: f.delta,
                }])
            }
            "response.function_call_arguments.done" if !f.arguments.is_empty() => {
                let tool_index = f
                    .output_index
                    .and_then(|oi| self.tool_index_by_output.get(&oi).copied())
                    .unwrap_or_else(|| self.next_tool_index.saturating_sub(1));
                if self.tool_has_args.insert(tool_index) {
                    Ok(vec![StreamEvent::ToolInputJson {
                        index: tool_index,
                        partial_json: f.arguments,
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
                    return Err(LlmError::provider(err_prefix, msg));
                }
                let stop_reason = response_stop(
                    &f.response.status,
                    f.response.incomplete_details.as_ref(),
                    self.seen_tool_call,
                );
                Ok(vec![
                    StreamEvent::MessageDelta {
                        stop_reason: Some(stop_reason.to_owned()),
                        usage: f
                            .response
                            .usage
                            .as_ref()
                            .map(OrUsage::norm)
                            .unwrap_or_default(),
                    },
                    StreamEvent::MessageStop,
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
                Err(LlmError::provider(err_prefix, msg))
            }
            _ => Ok(Vec::new()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            Role::User,
            vec![
                ContentBlock::tool_result_text("c1", "", false),
                ContentBlock::tool_result(
                    "c2",
                    vec![ContentBlock::image(json!({
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "AAAA"
                    }))],
                    false,
                ),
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
        assert!(matches!(evs[0], StreamEvent::ToolUseStart { .. }));
        let done = st
            .parse_frame(
                "response.completed",
                r#"{"response":{"usage":{"input_tokens":3,"output_tokens":4}}}"#,
                "openai-codex",
            )
            .unwrap();
        assert_eq!(done.len(), 2);
        assert!(matches!(
            &done[0],
            StreamEvent::MessageDelta {
                stop_reason: Some(r),
                ..
            } if r == "tool_use"
        ));
        assert_eq!(done[1], StreamEvent::MessageStop);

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
