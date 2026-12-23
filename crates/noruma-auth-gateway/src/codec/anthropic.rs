//! Anthropic Messages API (`POST /v1/messages`) codec.

use std::collections::{BTreeSet, HashMap};
use std::io::Write as _;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures::StreamExt as _;
use http::header::CONTENT_TYPE;
use http::{HeaderMap, HeaderValue};
use noruma_llm::context::{BoxStream, CancelFn};
use noruma_llm::types::{empty_raw_json, raw_json_or_empty};
use noruma_llm::{
    CacheRetention, Completion, CompletionRequest, ContentBlock, Message, Role, StreamEvent,
    ToolChoice, ToolSchema, Usage,
};
use serde_json::{Map, Value, json};
use uuid::Uuid;

use super::{ParsedRequest, StreamDropGuard};
use crate::clients::ClientScope;
use crate::error::{GatewayError, Result, classify_error};
use crate::session::extract_client_session_key;

const PING_INTERVAL: Duration = Duration::from_secs(15);

/// Parses a `POST /v1/messages` request body into [`ParsedRequest`].
pub fn parse(body: &Value, headers: &HeaderMap) -> Result<ParsedRequest> {
    let obj = body
        .as_object()
        .ok_or_else(|| GatewayError::invalid_request("request body must be a JSON object"))?;

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| GatewayError::invalid_request("missing top-level `model` field"))?
        .to_owned();

    if obj.get("output_format").is_some_and(|v| !v.is_null())
        || obj
            .get("output_config")
            .and_then(|v| v.get("format"))
            .is_some_and(|v| !v.is_null())
    {
        return Err(GatewayError::invalid_request(
            "structured output (`output_config.format` / `output_format`) is not supported by this route",
        ));
    }

    let mut req = CompletionRequest::default();

    // `system`: string or array of `{type: "text", text, cache_control?}` blocks.
    let mut saw_long_ttl = false;
    if let Some(sys) = obj.get("system") {
        match sys {
            Value::String(s) if !s.is_empty() => req.system.push(s.clone()),
            Value::Array(arr) => {
                let mut last_cc_boundary = None;
                for item in arr {
                    if let Some(t) = item.get("text").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        req.system.push(t.to_owned());
                        if let Some(cc) = item.get("cache_control").and_then(Value::as_object) {
                            last_cc_boundary = Some(req.system.len());
                            if cc.get("ttl").and_then(Value::as_str) == Some("1h") {
                                saw_long_ttl = true;
                            }
                        }
                    }
                }
                req.dynamic_boundary = last_cc_boundary;
            }
            Value::Null | Value::String(_) => {}
            _ => {
                return Err(GatewayError::invalid_request(
                    "`system` must be a string or array of text blocks",
                ));
            }
        }
    }

    // `messages`
    let raw_messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| GatewayError::invalid_request("missing or invalid `messages` array"))?;

    for msg in raw_messages {
        let m_obj = msg.as_object().ok_or_else(|| {
            GatewayError::invalid_request("each entry in `messages` must be an object")
        })?;
        let role = m_obj
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| GatewayError::invalid_request("message missing `role`"))?;
        let content_val = m_obj.get("content");
        if let Some(arr) = content_val.and_then(Value::as_array) {
            for blk in arr {
                if blk
                    .get("cache_control")
                    .and_then(|c| c.get("ttl"))
                    .and_then(Value::as_str)
                    == Some("1h")
                {
                    saw_long_ttl = true;
                }
            }
        }

        match role {
            "system" | "developer" => {
                let text = flatten_text(content_val);
                if !text.is_empty() {
                    req.system.push(text);
                }
            }
            "user" => {
                let blocks = parse_user_blocks(content_val);
                req.messages.push(Message::new(Role::User, blocks));
            }
            "assistant" => {
                let blocks = parse_assistant_blocks(content_val);
                req.messages.push(Message::new(Role::Assistant, blocks));
            }
            other => {
                return Err(GatewayError::invalid_request(format!(
                    "unsupported message role: {other}"
                )));
            }
        }
    }

    // `tools`
    if let Some(tools_val) = obj.get("tools")
        && let Some(arr) = tools_val.as_array()
    {
        for tool in arr {
            let Some(tobj) = tool.as_object() else {
                continue;
            };
            if tobj
                .get("cache_control")
                .and_then(|c| c.get("ttl"))
                .and_then(Value::as_str)
                == Some("1h")
            {
                saw_long_ttl = true;
            }
            let Some(name) = tobj.get("name").and_then(Value::as_str) else {
                continue;
            };
            let description = tobj
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let input_schema = tobj
                .get("input_schema")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            req.tools.push(ToolSchema {
                name: name.to_owned(),
                description,
                input_schema,
            });
        }
    }
    if saw_long_ttl {
        req.cache_retention = Some(CacheRetention::Long);
    }

    // `tool_choice`
    if let Some(tc) = obj.get("tool_choice").and_then(Value::as_object)
        && let Some(kind) = tc.get("type").and_then(Value::as_str)
    {
        req.tool_choice = match kind {
            "auto" => Some(ToolChoice::Auto),
            "any" => Some(ToolChoice::Any),
            "none" => Some(ToolChoice::None),
            "tool" => tc
                .get("name")
                .and_then(Value::as_str)
                .map(|n| ToolChoice::Tool(n.to_owned())),
            _ => None,
        };
    }

    // `thinking` & `output_config.effort`
    if let Some(thinking) = obj.get("thinking").and_then(Value::as_object)
        && let Some(kind) = thinking.get("type").and_then(Value::as_str)
    {
        match kind {
            "enabled" | "adaptive" | "disabled" | "between_tools" => {
                req.thinking = Some(kind.to_owned());
                if kind == "enabled" {
                    req.thinking_budget_tokens = thinking
                        .get("budget_tokens")
                        .and_then(Value::as_i64)
                        .filter(|&v| v > 0)
                        .and_then(|v| u32::try_from(v).ok());
                }
            }
            _ => {}
        }
    }
    if let Some(effort) = obj
        .get("output_config")
        .and_then(|o| o.get("effort"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        req.reasoning_effort = Some(effort.to_owned());
    }

    // `metadata.user_id`
    if let Some(user_id) = obj
        .get("metadata")
        .and_then(|m| m.get("user_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        req.metadata_user_id = Some(user_id.to_owned());
    }

    // Sampling & limits
    req.max_tokens = obj
        .get("max_tokens")
        .and_then(Value::as_i64)
        .filter(|&v| v > 0)
        .and_then(|v| u32::try_from(v).ok());
    req.temperature = obj.get("temperature").and_then(Value::as_f64);
    req.top_p = obj.get("top_p").and_then(Value::as_f64);
    req.top_k = obj
        .get("top_k")
        .and_then(Value::as_i64)
        .and_then(|v| u32::try_from(v).ok());
    if let Some(stops) = obj.get("stop_sequences").and_then(Value::as_array) {
        req.stop = stops
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
    }

    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let session_key = extract_client_session_key(body, headers).unwrap_or_default();

    Ok(ParsedRequest {
        model,
        req,
        stream,
        session_key,
        include_stream_usage: false,
    })
}

fn flatten_text(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn parse_user_blocks(val: Option<&Value>) -> Vec<ContentBlock> {
    let Some(val) = val else {
        return Vec::new();
    };
    if let Some(s) = val.as_str() {
        return vec![ContentBlock::text(s)];
    }
    let Some(arr) = val.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for block in arr {
        let Some(bobj) = block.as_object() else {
            continue;
        };
        let btype = bobj.get("type").and_then(Value::as_str).unwrap_or_default();
        match btype {
            "text" => {
                let text = bobj.get("text").and_then(Value::as_str).unwrap_or_default();
                out.push(ContentBlock::text(text));
            }
            "image" => {
                if let Some(source) = bobj.get("source") {
                    out.push(ContentBlock::image(source.clone()));
                }
            }
            "tool_result" => {
                let tool_use_id = bobj
                    .get("tool_use_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let is_error = bobj
                    .get("is_error")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let nested = parse_tool_result_content(bobj.get("content"));
                out.push(ContentBlock::tool_result(tool_use_id, nested, is_error));
            }
            other => {
                out.push(ContentBlock::text(describe_unknown(other, block)));
            }
        }
    }
    out
}

fn parse_tool_result_content(val: Option<&Value>) -> Vec<ContentBlock> {
    let Some(val) = val else {
        return Vec::new();
    };
    if let Some(s) = val.as_str() {
        return vec![ContentBlock::text(s)];
    }
    let Some(arr) = val.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        match obj.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    out.push(ContentBlock::text(t));
                }
            }
            Some("image") => {
                if let Some(src) = obj.get("source") {
                    out.push(ContentBlock::image(src.clone()));
                }
            }
            _ => {}
        }
    }
    out
}

fn parse_assistant_blocks(val: Option<&Value>) -> Vec<ContentBlock> {
    let Some(val) = val else {
        return Vec::new();
    };
    if let Some(s) = val.as_str() {
        return vec![ContentBlock::text(s)];
    }
    let Some(arr) = val.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for block in arr {
        let Some(bobj) = block.as_object() else {
            continue;
        };
        let btype = bobj.get("type").and_then(Value::as_str).unwrap_or_default();
        match btype {
            "text" => {
                let text = bobj.get("text").and_then(Value::as_str).unwrap_or_default();
                out.push(ContentBlock::text(text));
            }
            "thinking" => {
                let thinking = bobj
                    .get("thinking")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let signature = bobj
                    .get("signature")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                out.push(ContentBlock::thinking(thinking, signature));
            }
            "redacted_thinking" => {
                let data = bobj.get("data").and_then(Value::as_str).unwrap_or_default();
                out.push(ContentBlock::redacted_thinking(data));
            }
            "tool_use" => {
                let id = bobj.get("id").and_then(Value::as_str).unwrap_or_default();
                let name = bobj.get("name").and_then(Value::as_str).unwrap_or_default();
                let input = bobj
                    .get("input")
                    .and_then(|v| serde_json::to_string(v).ok())
                    .map_or_else(empty_raw_json, |s| raw_json_or_empty(&s));
                out.push(ContentBlock::tool_use(id, name, Some(input)));
            }
            other => {
                out.push(ContentBlock::text(describe_unknown(other, block)));
            }
        }
    }
    out
}

fn describe_unknown(kind: &str, block: &Value) -> String {
    if let Ok(s) = serde_json::to_string(block)
        && s.len() <= 200
    {
        return format!("[{kind}: {s}]");
    }
    format!("[{kind}]")
}

/// Encodes a non-streaming [`Completion`] as an Anthropic `message` JSON object.
#[must_use]
pub fn encode_response(comp: &Completion, requested_model: &str) -> Value {
    let mut content = Vec::with_capacity(comp.message.blocks().len());
    let mut has_tool_use = false;

    for block in comp.message.blocks() {
        match block {
            ContentBlock::Text { text } => {
                content.push(json!({ "type": "text", "text": text }));
            }
            ContentBlock::Thinking {
                thinking,
                signature,
            } => {
                let mut m = Map::new();
                m.insert("type".into(), json!("thinking"));
                m.insert("thinking".into(), json!(thinking));
                if !signature.is_empty() {
                    m.insert("signature".into(), json!(signature));
                }
                content.push(Value::Object(m));
            }
            ContentBlock::RedactedThinking { data } => {
                content.push(json!({ "type": "redacted_thinking", "data": data }));
            }
            ContentBlock::ToolUse {
                id, name, input, ..
            } => {
                has_tool_use = true;
                let input_val: Value = input
                    .as_deref()
                    .and_then(|r| serde_json::from_str(r.get()).ok())
                    .unwrap_or_else(|| json!({}));
                content.push(json!({
                    "type": "tool_use",
                    "id": id,
                    "name": name,
                    "input": input_val,
                }));
            }
            ContentBlock::Image { source } if !source.is_null() => {
                content.push(json!({ "type": "image", "source": source }));
            }
            _ => {}
        }
    }

    json!({
        "id": new_message_id(),
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content,
        "stop_reason": map_stop_reason(&comp.stop_reason, has_tool_use),
        "stop_sequence": null,
        "usage": encode_usage(comp.usage),
    })
}

/// Encodes a stream of [`StreamEvent`]s (with `first` already polled to allow pre-first-byte error
/// status handling) as an Anthropic SSE [`Body`].
pub fn encode_stream(
    first: Option<StreamEvent>,
    mut rest: BoxStream<StreamEvent>,
    requested_model: String,
    cancel: CancelFn,
    client_hold: Option<Arc<ClientScope>>,
) -> Body {
    let stream = async_stream::stream! {
        let _guard = StreamDropGuard::new(cancel, client_hold);
        let msg_id = new_message_id();
        let mut started = false;
        let mut next_index: usize = 0;
        let mut active_text: Option<usize> = None;
        let mut active_thinking: Option<usize> = None;
        // The open thinking block has its signature: more thinking is another block.
        let mut thinking_signed = false;
        let mut open_tools: HashMap<usize, usize> = HashMap::new();
        let mut open_indices: BTreeSet<usize> = BTreeSet::new();
        let mut has_tool_use = false;
        let mut stop_reason = String::new();
        let mut usage = Usage::default();
        let mut last_tool_wire_idx: Option<usize> = None;

        let mut pending_first = first;
        let mut ping = tokio::time::interval(PING_INTERVAL);
        ping.tick().await; // skip immediate tick

        loop {
            let next_item = if let Some(ev) = pending_first.take() {
                Some(Ok(ev))
            } else {
                tokio::select! {
                    item = rest.next() => item,
                    _ = ping.tick() => {
                        yield Ok::<Bytes, std::io::Error>(sse_frame("ping", &json!({ "type": "ping" })));
                        continue;
                    }
                }
            };

            let Some(item) = next_item else {
                break;
            };

            match item {
                Ok(ev) => match ev {
                    StreamEvent::MessageStart { usage: start_usage } => {
                        usage += start_usage;
                        if !started {
                            started = true;
                            yield Ok(sse_frame("message_start", &message_start_payload(&msg_id, &requested_model, usage)));
                        }
                    }
                    StreamEvent::TextDelta(text) => {
                        if !started {
                            started = true;
                            yield Ok(sse_frame("message_start", &message_start_payload(&msg_id, &requested_model, usage)));
                        }
                        if let Some(idx) = active_thinking.take() {
                            open_indices.remove(&idx);
                            yield Ok(sse_frame("content_block_stop", &json!({ "type": "content_block_stop", "index": idx })));
                        }
                        let idx = match active_text {
                            Some(i) => i,
                            None => {
                                // Close any open tool blocks before opening text.
                                for tidx in std::mem::take(&mut open_indices) {
                                    yield Ok(sse_frame("content_block_stop", &json!({ "type": "content_block_stop", "index": tidx })));
                                }
                                open_tools.clear();
                                let i = next_index;
                                next_index += 1;
                                active_text = Some(i);
                                open_indices.insert(i);
                                yield Ok(sse_frame("content_block_start", &json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": { "type": "text", "text": "" }
                                })));
                                i
                            }
                        };
                        if !text.is_empty() {
                            yield Ok(sse_frame("content_block_delta", &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "text_delta", "text": text }
                            })));
                        }
                    }
                    StreamEvent::ThinkingDelta(thinking) => {
                        if !started {
                            started = true;
                            yield Ok(sse_frame("message_start", &message_start_payload(&msg_id, &requested_model, usage)));
                        }
                        if let Some(idx) = active_text.take() {
                            open_indices.remove(&idx);
                            yield Ok(sse_frame("content_block_stop", &json!({ "type": "content_block_stop", "index": idx })));
                        }
                        if std::mem::take(&mut thinking_signed)
                            && let Some(idx) = active_thinking.take()
                        {
                            open_indices.remove(&idx);
                            yield Ok(sse_frame("content_block_stop", &json!({ "type": "content_block_stop", "index": idx })));
                        }
                        let idx = match active_thinking {
                            Some(i) => i,
                            None => {
                                for tidx in std::mem::take(&mut open_indices) {
                                    yield Ok(sse_frame("content_block_stop", &json!({ "type": "content_block_stop", "index": tidx })));
                                }
                                open_tools.clear();
                                let i = next_index;
                                next_index += 1;
                                active_thinking = Some(i);
                                open_indices.insert(i);
                                yield Ok(sse_frame("content_block_start", &json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": { "type": "thinking", "thinking": "" }
                                })));
                                i
                            }
                        };
                        if !thinking.is_empty() {
                            yield Ok(sse_frame("content_block_delta", &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "thinking_delta", "thinking": thinking }
                            })));
                        }
                    }
                    StreamEvent::ThinkingSignature(signature) => {
                        if !started {
                            started = true;
                            yield Ok(sse_frame("message_start", &message_start_payload(&msg_id, &requested_model, usage)));
                        }
                        let idx = match active_thinking {
                            Some(i) => i,
                            None => {
                                if let Some(tidx) = active_text.take() {
                                    open_indices.remove(&tidx);
                                    yield Ok(sse_frame("content_block_stop", &json!({ "type": "content_block_stop", "index": tidx })));
                                }
                                for (_, tidx) in std::mem::take(&mut open_tools) {
                                    if open_indices.remove(&tidx) {
                                        yield Ok(sse_frame("content_block_stop", &json!({ "type": "content_block_stop", "index": tidx })));
                                    }
                                }
                                let i = next_index;
                                next_index += 1;
                                active_thinking = Some(i);
                                open_indices.insert(i);
                                yield Ok(sse_frame("content_block_start", &json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": { "type": "thinking", "thinking": "" }
                                })));
                                i
                            }
                        };
                        yield Ok(sse_frame("content_block_delta", &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": { "type": "signature_delta", "signature": signature }
                        })));
                        thinking_signed = true;
                    }
                    StreamEvent::RedactedThinking(data) => {
                        if !started {
                            started = true;
                            yield Ok(sse_frame("message_start", &message_start_payload(&msg_id, &requested_model, usage)));
                        }
                        active_text = None;
                        active_thinking = None;
                        open_tools.clear();
                        for idx in std::mem::take(&mut open_indices) {
                            yield Ok(sse_frame("content_block_stop", &json!({ "type": "content_block_stop", "index": idx })));
                        }
                        let idx = next_index;
                        next_index += 1;
                        yield Ok(sse_frame("content_block_start", &json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": { "type": "redacted_thinking", "data": data }
                        })));
                        yield Ok(sse_frame("content_block_stop", &json!({
                            "type": "content_block_stop",
                            "index": idx
                        })));
                    }
                    StreamEvent::ToolUseStart { index, id, name } => {
                        if !started {
                            started = true;
                            yield Ok(sse_frame("message_start", &message_start_payload(&msg_id, &requested_model, usage)));
                        }
                        if let Some(idx) = active_text.take() {
                            open_indices.remove(&idx);
                            yield Ok(sse_frame("content_block_stop", &json!({ "type": "content_block_stop", "index": idx })));
                        }
                        if let Some(idx) = active_thinking.take() {
                            open_indices.remove(&idx);
                            yield Ok(sse_frame("content_block_stop", &json!({ "type": "content_block_stop", "index": idx })));
                        }
                        if let Some(prev_idx) = open_tools.remove(&index)
                            && open_indices.remove(&prev_idx)
                        {
                            yield Ok(sse_frame("content_block_stop", &json!({ "type": "content_block_stop", "index": prev_idx })));
                        }
                        let idx = next_index;
                        next_index += 1;
                        has_tool_use = true;
                        open_tools.insert(index, idx);
                        open_indices.insert(idx);
                        last_tool_wire_idx = Some(idx);
                        yield Ok(sse_frame("content_block_start", &json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": id,
                                "name": name,
                                "input": {}
                            }
                        })));
                    }
                    StreamEvent::ToolInputJson { index, partial_json } => {
                        if let Some(idx) = open_tools.get(&index).copied().or(last_tool_wire_idx)
                            && !partial_json.is_empty()
                        {
                            yield Ok(sse_frame("content_block_delta", &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "input_json_delta", "partial_json": partial_json }
                            })));
                        }
                    }
                    StreamEvent::MessageDelta {
                        stop_reason: delta_stop,
                        usage: delta_usage,
                    } => {
                        if let Some(reason) = delta_stop
                            && !reason.is_empty()
                        {
                            stop_reason = reason;
                        }
                        usage.merge_echo(delta_usage);
                    }
                    StreamEvent::MessageStop => break,
                    _ => {}
                },
                Err(err) => {
                    let classified = classify_error(&err);
                    yield Ok(sse_frame("error", &json!({
                        "type": "error",
                        "error": {
                            "type": classified.error_type,
                            "message": classified.message,
                        }
                    })));
                    return;
                }
            }
        }

        if !started {
            yield Ok(sse_frame("message_start", &message_start_payload(&msg_id, &requested_model, usage)));
        }
        for idx in open_indices {
            yield Ok(sse_frame("content_block_stop", &json!({ "type": "content_block_stop", "index": idx })));
        }
        yield Ok(sse_frame("message_delta", &json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": map_stop_reason(&stop_reason, has_tool_use),
                "stop_sequence": null
            },
            "usage": encode_usage(usage),
        })));
        yield Ok(sse_frame("message_stop", &json!({ "type": "message_stop" })));
    };

    Body::from_stream(stream)
}

/// Formats an Anthropic error envelope: `{"type":"error","error":{"type","message"}}`.
#[must_use]
pub fn error_response(status: u16, err_type: &str, message: &str) -> Response {
    let code = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
    let body = serde_json::to_string(&json!({
        "type": "error",
        "error": {
            "type": err_type,
            "message": message,
        }
    }))
    .unwrap_or_else(|_| {
        r#"{"type":"error","error":{"type":"api_error","message":"internal error"}}"#.to_owned()
    });
    (
        code,
        [(CONTENT_TYPE, HeaderValue::from_static("application/json"))],
        body,
    )
        .into_response()
}

fn new_message_id() -> String {
    let mut buf = [0u8; uuid::fmt::Simple::LENGTH];
    let hex = Uuid::new_v4().simple().encode_lower(&mut buf);
    format!("msg_{}", &hex[..24])
}

fn sse_frame(event: &str, data: &Value) -> Bytes {
    let mut buf = Vec::with_capacity(event.len() + 128);
    let _ = write!(buf, "event: {event}\ndata: ");
    let prefix_len = buf.len();
    if serde_json::to_writer(&mut buf, data).is_err() {
        buf.truncate(prefix_len);
        buf.extend_from_slice(b"{}");
    }
    buf.extend_from_slice(b"\n\n");
    Bytes::from(buf)
}

fn message_start_payload(id: &str, model: &str, usage: Usage) -> Value {
    json!({
        "type": "message_start",
        "message": {
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": encode_usage(usage),
        }
    })
}

fn encode_usage(usage: Usage) -> Value {
    // Internal `Usage.input_tokens` is total input tokens (cached included); Anthropic wire
    // specifies `input_tokens` as uncached input tokens only.
    let uncached = usage
        .input_tokens
        .saturating_sub(usage.cache_read_tokens)
        .saturating_sub(usage.cache_write_tokens);
    json!({
        "input_tokens": uncached,
        "output_tokens": usage.output_tokens,
        "cache_read_input_tokens": usage.cache_read_tokens,
        "cache_creation_input_tokens": usage.cache_write_tokens,
    })
}

fn map_stop_reason(reason: &str, has_tool_use: bool) -> &'static str {
    match reason {
        "max_tokens" | "length" => "max_tokens",
        "tool_use" => "tool_use",
        "stop_sequence" => "stop_sequence",
        _ if has_tool_use => "tool_use",
        _ => "end_turn",
    }
}

#[cfg(test)]
mod tests {
    use noruma_llm::{Ctx, CtxError, Result as LlmResult};
    use serde_json::value::RawValue;

    use super::super::test_support::{
        Frame, delta, fail, frames, ok_stream, start, stream_of, tool_input, tool_start,
    };
    use super::*;

    fn parse_ok(body: &Value) -> ParsedRequest {
        parse(body, &HeaderMap::new()).unwrap()
    }

    fn parse_err(body: &Value) -> String {
        parse(body, &HeaderMap::new()).unwrap_err().to_string()
    }

    fn completion(blocks: Vec<ContentBlock>, stop_reason: &str) -> Completion {
        Completion {
            message: Message::new(Role::Assistant, blocks),
            stop_reason: stop_reason.to_owned(),
            usage: Usage::default(),
        }
    }

    fn tool_use(id: &str, name: &str, input: Option<&str>) -> ContentBlock {
        ContentBlock::tool_use(id, name, input.map(raw_json_or_empty))
    }

    async fn run(first: Option<StreamEvent>, rest: Vec<LlmResult<StreamEvent>>) -> Vec<Frame> {
        let (_ctx, cancel) = Ctx::background().with_cancel();
        frames(encode_stream(
            first,
            stream_of(rest),
            "m".into(),
            cancel,
            None,
        ))
        .await
    }

    fn names(frames: &[Frame]) -> Vec<&str> {
        frames.iter().map(|f| f.event.as_deref().unwrap()).collect()
    }

    #[test]
    fn parse_rejects_bad_bodies() {
        assert_eq!(parse_err(&json!([])), "request body must be a JSON object");
        assert_eq!(
            parse_err(&json!({"messages": []})),
            "missing top-level `model` field"
        );
        assert_eq!(
            parse_err(&json!({"model": "  ", "messages": []})),
            "missing top-level `model` field"
        );
        assert_eq!(
            parse_err(&json!({"model": "m"})),
            "missing or invalid `messages` array"
        );
        assert_eq!(
            parse_err(&json!({"model": "m", "messages": [{"role": "tool", "content": "x"}]})),
            "unsupported message role: tool"
        );
        assert_eq!(
            parse_err(&json!({"model": "m", "messages": [{"content": "x"}]})),
            "message missing `role`"
        );
        assert_eq!(
            parse_err(&json!({"model": "m", "system": 5, "messages": []})),
            "`system` must be a string or array of text blocks"
        );
    }

    #[test]
    fn parse_rejects_structured_output() {
        let e = parse_err(&json!(
            {"model": "m", "messages": [], "output_config": {"format": {"type": "json"}}}
        ));
        assert!(e.starts_with("structured output"), "{e}");
        let e = parse_err(&json!({"model": "m", "messages": [], "output_format": {}}));
        assert!(e.starts_with("structured output"), "{e}");
        let p = parse_ok(&json!({"model": " m ", "messages": [], "output_format": null}));
        assert_eq!(p.model, "m");
    }

    #[test]
    fn parse_system_variants() {
        let p = parse_ok(&json!({"model": "m", "system": "S", "messages": []}));
        assert_eq!(p.req.system, ["S"]);

        let p = parse_ok(&json!({
            "model": "m",
            "system": [{"type": "text", "text": "a"}, {"text": ""}, {"text": "b"}],
            "messages": []
        }));
        assert_eq!(p.req.system, ["a", "b"]);

        for sys in [json!(""), Value::Null] {
            let p = parse_ok(&json!({"model": "m", "system": sys, "messages": []}));
            assert!(p.req.system.is_empty());
        }

        let p = parse_ok(&json!({
            "model": "m",
            "messages": [{"role": "developer", "content": [{"text": "x"}, {"text": "y"}]}]
        }));
        assert_eq!(p.req.system, ["x\ny"]);
        assert!(p.req.messages.is_empty());
    }

    #[test]
    fn parse_user_blocks() {
        let source = json!({"type": "base64", "media_type": "image/png", "data": "AA"});
        let p = parse_ok(&json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "hi"},
                {"type": "image", "source": source},
                {"type": "tool_result", "tool_use_id": "t1", "is_error": true, "content": "oops"},
                {"type": "weird", "a": 1},
                {"type": "weird", "pad": "x".repeat(300)}
            ]}]
        }));
        let msg = &p.req.messages[0];
        assert_eq!(msg.role, Role::User);
        let b = msg.blocks();
        assert_eq!(b.len(), 5);
        assert_eq!(b[0], ContentBlock::text("hi"));
        assert_eq!(b[1], ContentBlock::image(source));
        assert_eq!(b[2], ContentBlock::tool_result_text("t1", "oops", true));
        let weird_text = b[3].as_text().expect("unknown block rendered as text");
        assert!(weird_text.starts_with("[weird: {"), "{weird_text}");
        assert!(weird_text.contains(r#""a":1"#));
        assert!(weird_text.contains(r#""type":"weird""#));
        assert_eq!(b[4], ContentBlock::text("[weird]"));

        let p =
            parse_ok(&json!({"model": "m", "messages": [{"role": "user", "content": "plain"}]}));
        assert_eq!(p.req.messages[0].blocks(), [ContentBlock::text("plain")]);
    }

    #[test]
    fn parse_assistant_blocks() {
        let p = parse_ok(&json!({
            "model": "m",
            "messages": [{"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "sig"},
                {"type": "redacted_thinking", "data": "ENC"},
                {"type": "tool_use", "id": "t1", "name": "N", "input": {"a": 1}},
                {"type": "tool_use", "id": "t2", "name": "M"}
            ]}]
        }));
        let msg = &p.req.messages[0];
        assert_eq!(msg.role, Role::Assistant);
        let b = msg.blocks();
        assert_eq!(b.len(), 4);
        assert_eq!(b[0], ContentBlock::thinking("hmm", "sig"));
        assert_eq!(b[1], ContentBlock::redacted_thinking("ENC"));
        assert_eq!(b[2], tool_use("t1", "N", Some(r#"{"a":1}"#)));
        // A missing `input` falls back to an empty object.
        let ContentBlock::ToolUse { ref input, .. } = b[3] else {
            panic!("expected tool_use");
        };
        assert_eq!(input.as_deref().map(RawValue::get), Some("{}"));
    }

    #[test]
    fn parse_tool_choice_thinking_effort_metadata() {
        let tc = |choice: Value| {
            parse_ok(&json!({"model": "m", "messages": [], "tool_choice": choice}))
                .req
                .tool_choice
        };
        assert_eq!(tc(json!({"type": "any"})), Some(ToolChoice::Any));
        assert_eq!(tc(json!({"type": "auto"})), Some(ToolChoice::Auto));
        assert_eq!(tc(json!({"type": "none"})), Some(ToolChoice::None));
        assert_eq!(
            tc(json!({"type": "tool", "name": "X"})),
            Some(ToolChoice::Tool("X".into()))
        );
        assert_eq!(tc(json!({"type": "tool"})), None);
        assert_eq!(tc(json!({"type": "bogus"})), None);

        let thinking = |kind: &str| {
            parse_ok(&json!({"model": "m", "messages": [], "thinking": {"type": kind}}))
                .req
                .thinking
        };
        assert_eq!(thinking("adaptive").as_deref(), Some("adaptive"));
        assert_eq!(thinking("weird"), None);

        let p = parse_ok(&json!({
            "model": "m",
            "messages": [],
            "output_config": {"effort": "high"},
            "metadata": {"user_id": "u-1"}
        }));
        assert_eq!(p.req.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(p.req.metadata_user_id.as_deref(), Some("u-1"));
    }

    #[test]
    fn parse_limits_and_stop() {
        let max = |v: Value| {
            parse_ok(&json!({"model": "m", "messages": [], "max_tokens": v}))
                .req
                .max_tokens
        };
        assert_eq!(max(json!(0)), None);
        assert_eq!(max(json!(-5)), None);
        assert_eq!(max(json!(256)), Some(256));

        let p = parse_ok(&json!({
            "model": "m",
            "messages": [],
            "stop_sequences": ["a", 3, "b"],
            "top_k": 40,
            "stream": true,
            "metadata": {"session_id": "s1"}
        }));
        assert_eq!(p.req.stop, ["a", "b"]);
        assert_eq!(p.req.top_k, Some(40));
        assert!(p.stream);
        assert!(!p.include_stream_usage);
        assert_eq!(p.session_key, "s1");
    }

    #[test]
    fn parse_tools_skips_nameless() {
        let p = parse_ok(&json!({
            "model": "m",
            "messages": [],
            "tools": [{"description": "d"}, {"name": "T", "input_schema": {"type": "object"}}]
        }));
        assert_eq!(p.req.tools.len(), 1);
        let t = &p.req.tools[0];
        assert_eq!(t.name, "T");
        assert_eq!(t.description, "");
        assert_eq!(
            Value::Object(t.input_schema.clone()),
            json!({"type": "object"})
        );
    }

    #[test]
    fn encode_response_blocks_and_stop_reason() {
        let comp = completion(
            vec![
                ContentBlock::text("hi"),
                ContentBlock::thinking("t1", "s"),
                ContentBlock::thinking("t2", ""),
                ContentBlock::redacted_thinking("D"),
                tool_use("tu", "N", Some(r#"{"x":1}"#)),
            ],
            "end_turn",
        );
        let v = encode_response(&comp, "req-model");
        assert_eq!(v["type"], "message");
        assert_eq!(v["role"], "assistant");
        assert_eq!(v["model"], "req-model");
        let id = v["id"].as_str().unwrap();
        assert!(id.starts_with("msg_"), "{id}");
        assert_eq!(id.len(), 28);
        assert_eq!(v["stop_reason"], "tool_use");
        let c = v["content"].as_array().unwrap();
        assert_eq!(c[0], json!({"type": "text", "text": "hi"}));
        assert_eq!(
            c[1],
            json!({"type": "thinking", "thinking": "t1", "signature": "s"})
        );
        assert_eq!(c[2], json!({"type": "thinking", "thinking": "t2"}));
        assert_eq!(c[3], json!({"type": "redacted_thinking", "data": "D"}));
        assert_eq!(
            c[4],
            json!({"type": "tool_use", "id": "tu", "name": "N", "input": {"x": 1}})
        );
    }

    #[test]
    fn encode_response_tool_use_bad_input_defaults_to_empty_object() {
        let v = encode_response(&completion(vec![tool_use("t", "N", None)], ""), "m");
        assert_eq!(v["content"][0]["input"], json!({}));
    }

    #[test]
    fn encode_response_usage_keys() {
        let mut comp = completion(vec![ContentBlock::text("x")], "end_turn");
        comp.usage = Usage {
            input_tokens: 10,
            output_tokens: 2,
            cache_read_tokens: 3,
            cache_write_tokens: 4,
        };
        let v = encode_response(&comp, "m");
        assert_eq!(
            v["usage"],
            json!({
                "input_tokens": 3,
                "output_tokens": 2,
                "cache_read_input_tokens": 3,
                "cache_creation_input_tokens": 4
            })
        );
        assert_eq!(v["stop_reason"], "end_turn");
        // Underflow clamps to 0.
        comp.usage.input_tokens = 1;
        let clamped = encode_response(&comp, "m");
        assert_eq!(clamped["usage"]["input_tokens"], 0);
    }

    #[test]
    fn map_stop_reason_table() {
        assert_eq!(map_stop_reason("max_tokens", false), "max_tokens");
        assert_eq!(map_stop_reason("length", false), "max_tokens");
        assert_eq!(map_stop_reason("tool_use", false), "tool_use");
        assert_eq!(map_stop_reason("stop_sequence", true), "stop_sequence");
        assert_eq!(map_stop_reason("end_turn", true), "tool_use");
        assert_eq!(map_stop_reason("", false), "end_turn");
        assert_eq!(map_stop_reason("weird", false), "end_turn");
    }

    #[tokio::test]
    async fn error_response_shape() {
        let resp = error_response(400, "invalid_request_error", "m");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            v,
            json!({"type": "error", "error": {"type": "invalid_request_error", "message": "m"}})
        );
    }

    #[tokio::test]
    async fn stream_text_then_tool_use_block_sequence() {
        let f = run(
            Some(start(10, 0)),
            vec![
                Ok(StreamEvent::TextDelta("hi".into())),
                Ok(tool_start(1, "t", "N")),
                Ok(tool_input(1, r#"{"a":1}"#)),
                Ok(delta("end_turn", 5)),
                Ok(StreamEvent::MessageStop),
            ],
        )
        .await;
        assert_eq!(
            names(&f),
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        let start_msg = f[0].json();
        assert_eq!(start_msg["message"]["model"], "m");
        assert_eq!(start_msg["message"]["usage"]["input_tokens"], 10);
        assert_eq!(
            f[1].json(),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        );
        assert_eq!(
            f[2].json()["delta"],
            json!({"type": "text_delta", "text": "hi"})
        );
        assert_eq!(f[3].json()["index"], 0);
        assert_eq!(
            f[4].json(),
            json!({
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "t", "name": "N", "input": {}}
            })
        );
        let d = f[5].json();
        assert_eq!(d["index"], 1);
        assert_eq!(
            d["delta"],
            json!({"type": "input_json_delta", "partial_json": r#"{"a":1}"#})
        );
        assert_eq!(f[6].json()["index"], 1);
        let md = f[7].json();
        assert_eq!(md["delta"]["stop_reason"], "tool_use");
        assert_eq!(md["usage"]["input_tokens"], 10);
        assert_eq!(md["usage"]["output_tokens"], 5);
        assert_eq!(f[8].json(), json!({"type": "message_stop"}));
    }

    #[tokio::test]
    async fn stream_thinking_signature_then_text() {
        let f = run(
            None,
            vec![
                Ok(StreamEvent::ThinkingDelta("a".into())),
                Ok(StreamEvent::ThinkingSignature("SIG".into())),
                Ok(StreamEvent::TextDelta("b".into())),
            ],
        )
        .await;
        assert_eq!(
            names(&f),
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(f[1].json()["content_block"]["type"], "thinking");
        assert_eq!(
            f[2].json()["delta"],
            json!({"type": "thinking_delta", "thinking": "a"})
        );
        assert_eq!(
            f[3].json()["delta"],
            json!({"type": "signature_delta", "signature": "SIG"})
        );
        assert_eq!(f[3].json()["index"], 0);
        assert_eq!(f[4].json()["index"], 0);
        assert_eq!(f[5].json()["index"], 1);
        assert_eq!(f[5].json()["content_block"]["type"], "text");
        assert_eq!(f[7].json()["index"], 1);
        assert_eq!(f[8].json()["delta"]["stop_reason"], "end_turn");
    }

    #[tokio::test]
    async fn stream_keeps_consecutive_thinking_blocks_apart() {
        let f = run(
            None,
            vec![
                Ok(StreamEvent::ThinkingDelta("a".into())),
                Ok(StreamEvent::ThinkingSignature("S1".into())),
                Ok(StreamEvent::ThinkingDelta(String::new())),
                Ok(StreamEvent::ThinkingSignature("S2".into())),
            ],
        )
        .await;
        let signed: Vec<_> = f
            .iter()
            .map(Frame::json)
            .filter(|v| v["delta"]["type"] == "signature_delta")
            .map(|v| (v["index"].clone(), v["delta"]["signature"].clone()))
            .collect();
        assert_eq!(signed, [(json!(0), json!("S1")), (json!(1), json!("S2"))]);
    }

    #[test]
    fn parse_keeps_every_thinking_type_the_api_has() {
        for kind in ["enabled", "adaptive", "disabled", "between_tools"] {
            let body = json!({"model": "m", "messages": [], "thinking": {"type": kind}});
            let parsed = parse(&body, &HeaderMap::new()).unwrap();
            assert_eq!(parsed.req.thinking.as_deref(), Some(kind));
        }
    }

    #[tokio::test]
    async fn stream_redacted_thinking_opens_and_closes_immediately() {
        let f = run(
            None,
            vec![
                Ok(StreamEvent::RedactedThinking("ENC".into())),
                Ok(StreamEvent::TextDelta("x".into())),
            ],
        )
        .await;
        assert_eq!(
            names(&f),
            [
                "message_start",
                "content_block_start",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(
            f[1].json()["content_block"],
            json!({"type": "redacted_thinking", "data": "ENC"})
        );
        assert_eq!(f[1].json()["index"], 0);
        assert_eq!(f[2].json()["index"], 0);
        assert_eq!(f[3].json()["index"], 1);
    }

    #[tokio::test]
    async fn stream_without_message_start_still_emits_message_start() {
        let f = run(None, Vec::new()).await;
        assert_eq!(
            names(&f),
            ["message_start", "message_delta", "message_stop"]
        );
        assert_eq!(f[1].json()["delta"]["stop_reason"], "end_turn");
    }

    #[tokio::test]
    async fn stream_error_emits_error_frame_and_no_message_stop() {
        let f = run(
            None,
            vec![
                Ok(StreamEvent::TextDelta("x".into())),
                fail("HTTP 429 rate limited"),
            ],
        )
        .await;
        let last = f.last().unwrap();
        assert_eq!(last.event.as_deref(), Some("error"));
        let v = last.json();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "rate_limit_error");
        assert!(v["error"]["message"].as_str().unwrap().contains("429"));
        assert!(!names(&f).contains(&"message_stop"));
        assert!(!names(&f).contains(&"message_delta"));
    }

    #[tokio::test]
    async fn stream_tool_input_without_matching_index_uses_last_tool() {
        let f = run(
            None,
            vec![
                Ok(tool_start(1, "t", "N")),
                Ok(tool_input(99, "{}")),
                Ok(StreamEvent::TextDelta(String::new())),
            ],
        )
        .await;
        assert_eq!(
            names(&f),
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        let d = f[2].json();
        assert_eq!(d["index"], 0);
        assert_eq!(d["delta"]["partial_json"], "{}");
        assert_eq!(f[4].json()["content_block"]["type"], "text");
        assert_eq!(f[6].json()["delta"]["stop_reason"], "tool_use");
    }

    #[tokio::test]
    async fn stream_drop_cancels() {
        let (ctx, cancel) = Ctx::background().with_cancel();
        let rest = ok_stream(Vec::new())
            .chain(futures::stream::pending())
            .boxed();
        let body = encode_stream(
            Some(StreamEvent::TextDelta("x".into())),
            rest,
            "m".into(),
            cancel,
            None,
        );
        let mut data = body.into_data_stream();
        assert!(data.next().await.is_some());
        assert_eq!(ctx.err(), None);
        drop(data);
        assert_eq!(ctx.err(), Some(CtxError::Canceled));
    }

    #[test]
    fn parse_detects_long_cache_ttl_on_tools_and_messages() {
        let with_tool_ttl = json!({
            "model": "claude-sonnet-4-6",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "name": "Read",
                "description": "read",
                "input_schema": {"type": "object"},
                "cache_control": {"type": "ephemeral", "ttl": "1h"}
            }]
        });
        let p1 = parse(&with_tool_ttl, &HeaderMap::new()).unwrap();
        assert_eq!(p1.req.cache_retention, Some(CacheRetention::Long));

        let with_msg_ttl = json!({
            "model": "claude-sonnet-4-6",
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": "hi",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"}
                }]
            }]
        });
        let p2 = parse(&with_msg_ttl, &HeaderMap::new()).unwrap();
        assert_eq!(p2.req.cache_retention, Some(CacheRetention::Long));
    }
}
