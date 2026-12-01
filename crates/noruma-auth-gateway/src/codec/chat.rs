//! OpenAI Chat Completions API (`POST /v1/chat/completions`) codec.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::response::Response;
use bytes::Bytes;
use futures::StreamExt as _;
use http::HeaderMap;
use noruma_llm::context::{BoxStream, CancelFn};
use noruma_llm::types::{
    BLOCK_REDACTED_THINKING, BLOCK_TEXT, BLOCK_THINKING, BLOCK_TOOL_RESULT, BLOCK_TOOL_USE,
    ContentBlock, Message, ROLE_ASSISTANT, ROLE_USER, StreamEvent, Usage, image_block,
    raw_json_or_empty, se, text_block,
};
use noruma_llm::{Completion, CompletionRequest, ToolChoice, ToolSchema};
use serde_json::{Map, Value, json};
use uuid::Uuid;

use super::{
    ParsedRequest, StreamDropGuard, image_source_from_url, now_unix_secs, openai_error_response,
    wire_call_id,
};
use crate::clients::ClientScope;
use crate::error::classify_error;
use crate::session::extract_client_session_key;

const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);

/// Parses a `POST /v1/chat/completions` request body into [`ParsedRequest`].
pub fn parse(body: &Value, headers: &HeaderMap) -> Result<ParsedRequest, String> {
    let obj = body
        .as_object()
        .ok_or_else(|| "request body must be a JSON object".to_owned())?;

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing top-level `model` field".to_owned())?
        .to_owned();

    let raw_messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "missing or invalid `messages` array".to_owned())?;

    let mut req = CompletionRequest::default();

    for msg in raw_messages {
        let mobj = msg
            .as_object()
            .ok_or_else(|| "each entry in `messages` must be an object".to_owned())?;
        let role = mobj
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| "message missing `role`".to_owned())?;

        match role {
            "system" | "developer" => {
                let text = stringify_content(mobj.get("content"));
                if !text.is_empty() {
                    req.system.push(text);
                }
            }
            "user" => {
                let blocks = parse_user_parts(mobj.get("content"));
                req.messages.push(Message::new(ROLE_USER, blocks));
            }
            "assistant" => {
                let mut blocks = Vec::new();
                if let Some(rc) = mobj.get("reasoning_content").and_then(Value::as_str)
                    && !rc.is_empty()
                {
                    blocks.push(ContentBlock {
                        r#type: BLOCK_THINKING.into(),
                        thinking: rc.to_owned(),
                        signature: "reasoning_content".into(),
                        ..Default::default()
                    });
                }
                let text = stringify_content(mobj.get("content"));
                if !text.is_empty() {
                    blocks.push(text_block(text));
                }
                if let Some(tool_calls) = mobj.get("tool_calls").and_then(Value::as_array) {
                    for tc in tool_calls {
                        let Some(tc_obj) = tc.as_object() else {
                            continue;
                        };
                        let Some(func) = tc_obj.get("function").and_then(Value::as_object) else {
                            continue;
                        };
                        let id = tc_obj
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let name = func
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let args = func
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}");
                        blocks.push(ContentBlock {
                            r#type: BLOCK_TOOL_USE.into(),
                            id,
                            name,
                            input: Some(raw_json_or_empty(args)),
                            ..Default::default()
                        });
                    }
                }
                req.messages.push(Message::new(ROLE_ASSISTANT, blocks));
            }
            "tool" | "function" => {
                let tool_call_id = mobj
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let mut nested = parse_user_parts(mobj.get("content"));
                if nested.is_empty() {
                    nested.push(text_block(""));
                }
                let block = ContentBlock {
                    r#type: BLOCK_TOOL_RESULT.into(),
                    tool_use_id: tool_call_id,
                    content: nested,
                    ..Default::default()
                };
                if let Some(last) = req.messages.last_mut()
                    && last.role == ROLE_USER
                    && last.blocks().iter().all(|b| b.r#type == BLOCK_TOOL_RESULT)
                {
                    last.content.get_or_insert_with(Vec::new).push(block);
                } else {
                    req.messages.push(Message::new(ROLE_USER, vec![block]));
                }
            }
            other => {
                return Err(format!("unsupported message role: {other}"));
            }
        }
    }

    // `tools`
    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        for t in tools {
            let Some(tobj) = t.as_object() else {
                continue;
            };
            if tobj.get("type").and_then(Value::as_str) != Some("function") {
                continue;
            }
            let Some(func) = tobj.get("function").and_then(Value::as_object) else {
                continue;
            };
            let Some(name) = func.get("name").and_then(Value::as_str) else {
                continue;
            };
            let description = func
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let input_schema = func
                .get("parameters")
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

    // `tool_choice`
    if let Some(tc) = obj.get("tool_choice") {
        req.tool_choice = match tc {
            Value::String(s) => match s.as_str() {
                "auto" => Some(ToolChoice::Auto),
                "none" => Some(ToolChoice::None),
                "required" => Some(ToolChoice::Any),
                _ => None,
            },
            Value::Object(map) => {
                if let Some(name) = map
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                {
                    Some(ToolChoice::Tool(name.to_owned()))
                } else if map.get("type").and_then(Value::as_str) == Some("tool") {
                    map.get("name")
                        .and_then(Value::as_str)
                        .map(|n| ToolChoice::Tool(n.to_owned()))
                } else {
                    None
                }
            }
            _ => None,
        };
    }

    // Prefer `max_completion_tokens` over `max_tokens`.
    if let Some(max_tok) = obj
        .get("max_completion_tokens")
        .or_else(|| obj.get("max_tokens"))
        .and_then(Value::as_i64)
        && max_tok > 0
    {
        req.max_tokens = max_tok;
    }

    req.temperature = obj.get("temperature").and_then(Value::as_f64);
    req.top_p = obj.get("top_p").and_then(Value::as_f64);
    if let Some(stop) = obj.get("stop") {
        match stop {
            Value::String(s) => req.stop.push(s.clone()),
            Value::Array(arr) => {
                req.stop = arr
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect();
            }
            _ => {}
        }
    }

    if let Some(effort) = obj.get("reasoning_effort").and_then(Value::as_str) {
        if effort == "none" {
            req.thinking = "disabled".to_owned();
        } else {
            req.reasoning_effort = effort.to_owned();
        }
    }

    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_stream_usage = obj
        .get("stream_options")
        .and_then(|s| s.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let session_key = extract_client_session_key(body, headers).unwrap_or_default();

    Ok(ParsedRequest {
        model,
        req,
        stream,
        session_key,
        include_stream_usage,
    })
}

fn stringify_content(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|p| {
                if p.get("type").and_then(Value::as_str) == Some("text") {
                    p.get("text").and_then(Value::as_str)
                } else {
                    None
                }
            })
            .collect::<String>(),
        _ => String::new(),
    }
}

fn parse_user_parts(val: Option<&Value>) -> Vec<ContentBlock> {
    let Some(val) = val else {
        return Vec::new();
    };
    if let Some(s) = val.as_str() {
        return vec![text_block(s)];
    }
    let Some(arr) = val.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for part in arr {
        let Some(pobj) = part.as_object() else {
            continue;
        };
        match pobj.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = pobj.get("text").and_then(Value::as_str) {
                    out.push(text_block(t));
                }
            }
            Some("image_url") => {
                let url = match pobj.get("image_url") {
                    Some(Value::String(s)) => Some(s.as_str()),
                    Some(Value::Object(m)) => m.get("url").and_then(Value::as_str),
                    _ => None,
                };
                if let Some(u) = url
                    && let Some(src) = image_source_from_url(u)
                {
                    out.push(image_block(src));
                }
            }
            _ => {}
        }
    }
    out
}

/// Encodes a non-streaming [`Completion`] as an OpenAI `chat.completion` JSON object.
pub fn encode_response(comp: &Completion, requested_model: &str) -> Value {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();

    for block in comp.message.blocks() {
        match block.r#type.as_str() {
            BLOCK_TEXT => text.push_str(&block.text),
            BLOCK_THINKING => reasoning.push_str(&block.thinking),
            BLOCK_REDACTED_THINKING => reasoning.push_str(&block.data),
            BLOCK_TOOL_USE => {
                let args = block
                    .input
                    .as_deref()
                    .map(|r| r.get())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("{}");
                tool_calls.push(json!({
                    "id": wire_call_id(&block.id),
                    "type": "function",
                    "function": {
                        "name": block.name,
                        "arguments": args,
                    }
                }));
            }
            _ => {}
        }
    }

    let mut message = Map::new();
    message.insert("role".into(), json!("assistant"));
    message.insert(
        "content".into(),
        if text.is_empty() {
            Value::Null
        } else {
            Value::String(text)
        },
    );
    message.insert("refusal".into(), Value::Null);
    if !reasoning.is_empty() {
        message.insert("reasoning_content".into(), Value::String(reasoning));
    }
    let has_tool_calls = !tool_calls.is_empty();
    if has_tool_calls {
        message.insert("tool_calls".into(), Value::Array(tool_calls));
    }

    json!({
        "id": format!("chatcmpl-{}", Uuid::new_v4()),
        "object": "chat.completion",
        "created": now_unix_secs(),
        "model": requested_model,
        "system_fingerprint": null,
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": map_finish_reason(&comp.stop_reason, has_tool_calls),
            "logprobs": null,
        }],
        "usage": build_usage(comp.usage),
    })
}

/// Encodes a stream of [`StreamEvent`]s as `chat.completion.chunk` SSE frames + `data: [DONE]`.
pub fn encode_stream(
    first: Option<StreamEvent>,
    mut rest: BoxStream<StreamEvent>,
    requested_model: String,
    include_usage: bool,
    cancel: CancelFn,
    client_hold: Option<Arc<ClientScope>>,
) -> Body {
    let stream = async_stream::stream! {
        let _guard = StreamDropGuard::new(cancel, client_hold);
        let id = format!("chatcmpl-{}", Uuid::new_v4());
        let created = now_unix_secs();

        let make_chunk = |delta: Value, finish_reason: Option<&str>| {
            let mut obj = Map::new();
            obj.insert("id".into(), json!(id));
            obj.insert("object".into(), json!("chat.completion.chunk"));
            obj.insert("created".into(), json!(created));
            obj.insert("model".into(), json!(requested_model));
            obj.insert("system_fingerprint".into(), Value::Null);
            obj.insert("choices".into(), json!([{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
                "logprobs": null
            }]));
            if include_usage {
                obj.insert("usage".into(), Value::Null);
            }
            sse_data(Value::Object(obj))
        };

        // Initial assistant role chunk.
        yield Ok::<Bytes, std::io::Error>(make_chunk(json!({ "role": "assistant" }), None));

        let mut tool_wire_idx: HashMap<i64, usize> = HashMap::new();
        let mut next_tool_idx: usize = 0;
        let mut last_tool_wire: Option<usize> = None;
        let mut has_tool_calls = false;
        let mut stop_reason = String::new();
        let mut usage = Usage::default();

        let mut pending_first = first;
        let mut keepalive = tokio::time::interval(KEEPALIVE_INTERVAL);
        keepalive.tick().await;

        loop {
            let next_item = if let Some(ev) = pending_first.take() {
                Some(Ok(ev))
            } else {
                tokio::select! {
                    item = rest.next() => item,
                    _ = keepalive.tick() => {
                        yield Ok(Bytes::from_static(b": keepalive\n\n"));
                        continue;
                    }
                }
            };

            let Some(item) = next_item else {
                break;
            };

            match item {
                Ok(ev) => match &*ev.r#type {
                    se::MESSAGE_START => usage.add(ev.usage),
                    se::TEXT_DELTA if !ev.text.is_empty() => {
                        yield Ok(make_chunk(json!({ "content": ev.text }), None));
                    }
                    se::THINKING_DELTA if !ev.text.is_empty() => {
                        yield Ok(make_chunk(json!({ "reasoning_content": ev.text }), None));
                    }
                    se::TOOL_USE_START => {
                        has_tool_calls = true;
                        let idx = next_tool_idx;
                        next_tool_idx += 1;
                        tool_wire_idx.insert(ev.tool_index, idx);
                        last_tool_wire = Some(idx);
                        yield Ok(make_chunk(json!({
                            "tool_calls": [{
                                "index": idx,
                                "id": wire_call_id(&ev.tool_id),
                                "type": "function",
                                "function": {
                                    "name": ev.tool_name,
                                    "arguments": ""
                                }
                            }]
                        }), None));
                    }
                    se::TOOL_INPUT_JSON if !ev.text.is_empty() => {
                        if let Some(idx) = tool_wire_idx.get(&ev.tool_index).copied().or(last_tool_wire) {
                            yield Ok(make_chunk(json!({
                                "tool_calls": [{
                                    "index": idx,
                                    "function": { "arguments": ev.text }
                                }]
                            }), None));
                        }
                    }
                    se::MESSAGE_DELTA => {
                        if !ev.stop_reason.is_empty() {
                            stop_reason.clone_from(&ev.stop_reason);
                        }
                        usage.merge_echo(ev.usage);
                    }
                    se::MESSAGE_STOP => break,
                    _ => {}
                },
                Err(err) => {
                    let classified = classify_error(&err);
                    yield Ok(sse_data(json!({
                        "error": {
                            "message": classified.message,
                            "type": classified.error_type
                        }
                    })));
                    yield Ok(Bytes::from_static(b"data: [DONE]\n\n"));
                    return;
                }
            }
        }

        let finish = map_finish_reason(&stop_reason, has_tool_calls);
        yield Ok(make_chunk(json!({}), Some(finish)));
        if include_usage {
            yield Ok(sse_data(json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": requested_model,
                "system_fingerprint": null,
                "choices": [],
                "usage": build_usage(usage),
            })));
        }
        yield Ok(Bytes::from_static(b"data: [DONE]\n\n"));
    };

    Body::from_stream(stream)
}

/// Formats an OpenAI error envelope for `/v1/chat/completions`.
pub fn error_response(status: u16, err_type: &str, message: &str) -> Response {
    openai_error_response(status, err_type, message)
}

fn sse_data(payload: Value) -> Bytes {
    let body = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_owned());
    Bytes::from(format!("data: {body}\n\n"))
}

fn map_finish_reason(stop_reason: &str, has_tool_calls: bool) -> &'static str {
    if stop_reason == "tool_use"
        || (has_tool_calls
            && (stop_reason.is_empty() || stop_reason == "end_turn" || stop_reason == "stop"))
    {
        "tool_calls"
    } else if stop_reason == "max_tokens" || stop_reason == "length" {
        "length"
    } else {
        "stop"
    }
}

fn build_usage(u: Usage) -> Value {
    let prompt_tokens = u.input_tokens;
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": u.output_tokens,
        "total_tokens": prompt_tokens.saturating_add(u.output_tokens),
        "prompt_tokens_details": { "cached_tokens": u.cache_read_tokens },
    })
}
