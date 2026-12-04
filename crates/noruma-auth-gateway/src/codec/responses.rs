//! OpenAI Responses API (`POST /v1/responses`) codec.

use std::collections::HashMap;
use std::io::Write as _;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::response::Response;
use bytes::Bytes;
use futures::StreamExt as _;
use http::HeaderMap;
use noruma_llm::context::{BoxStream, CancelFn};
use noruma_llm::types::{empty_raw_json, raw_json_or_empty};
use noruma_llm::{
    Completion, CompletionRequest, ContentBlock, Message, Role, StreamEvent, ToolChoice,
    ToolSchema, Usage,
};
use serde_json::value::RawValue;
use serde_json::{Value, json};
use uuid::Uuid;

use super::{
    ParsedRequest, StreamDropGuard, image_source_from_url, now_unix_secs, openai_error_response,
    wire_call_id,
};
use crate::clients::ClientScope;
use crate::error::{GatewayError, Result, classify_error};
use crate::session::extract_client_session_key;

const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);

/// Parses a `POST /v1/responses` request body into [`ParsedRequest`].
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

    let mut req = CompletionRequest::default();

    if let Some(instructions) = obj.get("instructions").and_then(Value::as_str)
        && !instructions.is_empty()
    {
        req.system.push(instructions.to_owned());
    }

    if let Some(input) = obj.get("input") {
        match input {
            Value::String(s) => {
                req.messages.push(Message::user_text(s));
            }
            Value::Array(items) => {
                parse_input_items(items, &mut req)?;
            }
            Value::Null => {}
            _ => {
                return Err(GatewayError::invalid_request(
                    "`input` must be a string or array of items",
                ));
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
            let Some(name) = tobj.get("name").and_then(Value::as_str) else {
                continue;
            };
            let description = tobj
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let input_schema = tobj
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
            Value::Object(map) => match map.get("type").and_then(Value::as_str) {
                Some("function" | "custom") => map
                    .get("name")
                    .and_then(Value::as_str)
                    .map(|n| ToolChoice::Tool(n.to_owned())),
                _ => None,
            },
            _ => None,
        };
    }

    req.max_tokens = obj
        .get("max_output_tokens")
        .and_then(Value::as_i64)
        .filter(|&v| v > 0)
        .and_then(|v| u32::try_from(v).ok());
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

    if let Some(effort) = obj
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        if effort == "none" {
            req.thinking = Some("disabled".to_owned());
        } else {
            req.reasoning_effort = Some(effort.to_owned());
        }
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

fn parse_input_items(items: &[Value], req: &mut CompletionRequest) -> Result<()> {
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let item_type = obj
            .get("type")
            .and_then(Value::as_str)
            .or_else(|| obj.get("role").and_then(Value::as_str).map(|_| "message"))
            .unwrap_or_default();

        match item_type {
            "message" => {
                let role = obj.get("role").and_then(Value::as_str).unwrap_or("user");
                match role {
                    "system" | "developer" => {
                        let text = collect_message_text(obj.get("content"));
                        if !text.is_empty() {
                            req.system.push(text);
                        }
                    }
                    "user" => {
                        let blocks = parse_user_content(obj.get("content"));
                        req.messages.push(Message::new(Role::User, blocks));
                    }
                    "assistant" => {
                        let blocks = parse_assistant_content(obj.get("content"));
                        req.messages.push(Message::new(Role::Assistant, blocks));
                    }
                    _ => {}
                }
            }
            "reasoning" => {
                let text = extract_reasoning_text(obj);
                let signature = serde_json::to_string(item).unwrap_or_default();
                append_assistant_block(&mut req.messages, ContentBlock::thinking(text, signature));
            }
            "function_call" => {
                let call_id = obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let name = obj.get("name").and_then(Value::as_str).ok_or_else(|| {
                    GatewayError::invalid_request("function_call item missing `name`")
                })?;
                let args_raw = obj.get("arguments").and_then(Value::as_str).unwrap_or("{}");
                let parsed: Value = serde_json::from_str(args_raw).map_err(|_| {
                    GatewayError::invalid_request(format!(
                        "function_call `{call_id}` has invalid JSON arguments"
                    ))
                })?;
                let input_json = if parsed.is_object() {
                    raw_json_or_empty(args_raw)
                } else {
                    empty_raw_json()
                };
                append_assistant_block(
                    &mut req.messages,
                    ContentBlock::tool_use(call_id, name, Some(input_json)),
                );
            }
            "function_call_output" => {
                let call_id = obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let content = parse_function_output(obj.get("output"));
                let block = ContentBlock::tool_result(call_id, content, false);
                append_tool_result_block(&mut req.messages, block);
            }
            _ => {}
        }
    }
    Ok(())
}

fn append_assistant_block(messages: &mut Vec<Message>, block: ContentBlock) {
    if let Some(last) = messages.last_mut()
        && last.role.is_assistant()
    {
        last.content.push(block);
        return;
    }
    messages.push(Message::new(Role::Assistant, vec![block]));
}

fn append_tool_result_block(messages: &mut Vec<Message>, block: ContentBlock) {
    if let Some(last) = messages.last_mut()
        && last.role.is_user()
        && last.blocks().iter().all(ContentBlock::is_tool_result)
    {
        last.content.push(block);
        return;
    }
    messages.push(Message::new(Role::User, vec![block]));
}

fn collect_message_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<String>(),
        _ => String::new(),
    }
}

fn parse_user_content(content: Option<&Value>) -> Vec<ContentBlock> {
    let Some(content) = content else {
        return Vec::new();
    };
    if let Some(s) = content.as_str() {
        return vec![ContentBlock::text(s)];
    }
    let Some(arr) = content.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for part in arr {
        let Some(pobj) = part.as_object() else {
            continue;
        };
        match pobj.get("type").and_then(Value::as_str) {
            Some("input_text" | "text") => {
                if let Some(t) = pobj.get("text").and_then(Value::as_str) {
                    out.push(ContentBlock::text(t));
                }
            }
            Some("input_image") => {
                if let Some(url) = pobj.get("image_url").and_then(Value::as_str)
                    && let Some(src) = image_source_from_url(url)
                {
                    out.push(ContentBlock::image(src));
                }
            }
            _ => {}
        }
    }
    out
}

fn parse_assistant_content(content: Option<&Value>) -> Vec<ContentBlock> {
    let Some(content) = content else {
        return Vec::new();
    };
    if let Some(s) = content.as_str() {
        return if s.is_empty() {
            Vec::new()
        } else {
            vec![ContentBlock::text(s)]
        };
    }
    let Some(arr) = content.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for part in arr {
        let Some(pobj) = part.as_object() else {
            continue;
        };
        match pobj.get("type").and_then(Value::as_str) {
            Some("output_text" | "text") => {
                if let Some(t) = pobj.get("text").and_then(Value::as_str) {
                    out.push(ContentBlock::text(t));
                }
            }
            Some("refusal") => {
                if let Some(r) = pobj.get("refusal").and_then(Value::as_str) {
                    out.push(ContentBlock::text(format!("[refusal: {r}]")));
                }
            }
            _ => {}
        }
    }
    out
}

fn extract_reasoning_text(obj: &serde_json::Map<String, Value>) -> String {
    let join_arr = |key: &str| -> String {
        obj.get(key)
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect::<String>()
            })
            .unwrap_or_default()
    };
    let summary = join_arr("summary");
    if !summary.is_empty() {
        summary
    } else {
        join_arr("content")
    }
}

fn parse_function_output(output: Option<&Value>) -> Vec<ContentBlock> {
    let Some(output) = output else {
        return vec![ContentBlock::text("")];
    };
    if let Some(s) = output.as_str() {
        return vec![ContentBlock::text(s)];
    }
    let Some(arr) = output.as_array() else {
        return vec![ContentBlock::text("")];
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        match obj.get("type").and_then(Value::as_str) {
            Some("input_text" | "output_text" | "text") => {
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    out.push(ContentBlock::text(t));
                }
            }
            Some("input_image") => {
                if let Some(url) = obj.get("image_url").and_then(Value::as_str)
                    && let Some(src) = image_source_from_url(url)
                {
                    out.push(ContentBlock::image(src));
                }
            }
            _ => {}
        }
    }
    if out.is_empty() {
        out.push(ContentBlock::text(""));
    }
    out
}

/// Encodes a non-streaming [`Completion`] as an OpenAI Responses JSON object.
#[must_use]
pub fn encode_response(comp: &Completion, requested_model: &str) -> Value {
    let status = response_status(&comp.stop_reason);
    let output = build_output_items(comp);
    json!({
        "id": make_id("resp"),
        "object": "response",
        "created_at": now_unix_secs(),
        "status": status,
        "model": requested_model,
        "output": output,
        "usage": build_usage(comp.usage),
        "incomplete_details": incomplete_details(status),
    })
}

struct OpenMsg {
    item_id: String,
    output_index: usize,
    text: String,
}

struct OpenReason {
    item_id: String,
    output_index: usize,
    text: String,
}

struct OpenCall {
    item_id: String,
    output_index: usize,
    call_id: String,
    name: String,
    args: String,
}

/// Encodes a stream of [`StreamEvent`]s as OpenAI Responses `response.*` SSE frames + `data: [DONE]`.
pub fn encode_stream(
    first: Option<StreamEvent>,
    mut rest: BoxStream<StreamEvent>,
    requested_model: String,
    cancel: CancelFn,
    client_hold: Option<Arc<ClientScope>>,
) -> Body {
    let stream = async_stream::stream! {
        let _guard = StreamDropGuard::new(cancel, client_hold);
        let resp_id = make_id("resp");
        let created_at = now_unix_secs();
        let mut seq: u64 = 0;
        let mut next_output_index: usize = 0;

        let mut next_seq = || {
            let s = seq;
            seq += 1;
            s
        };

        let snapshot = |status: &str, output: Value, usage: Value| {
            json!({
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": status,
                "model": requested_model,
                "output": output,
                "usage": usage,
                "incomplete_details": incomplete_details(status),
            })
        };

        yield Ok::<Bytes, std::io::Error>(sse_event(
            "response.created",
            next_seq(),
            json!({ "response": snapshot("in_progress", json!([]), Value::Null) }),
        ));
        yield Ok(sse_event(
            "response.in_progress",
            next_seq(),
            json!({ "response": snapshot("in_progress", json!([]), Value::Null) }),
        ));

        let mut open_msg: Option<OpenMsg> = None;
        let mut open_reason: Option<OpenReason> = None;
        let mut open_calls: HashMap<usize, OpenCall> = HashMap::new();
        let mut call_order: Vec<usize> = Vec::new();
        let mut last_tool_idx: Option<usize> = None;
        let mut finished_items: Vec<Value> = Vec::new();
        let mut usage = Usage::default();
        let mut stop_reason = String::new();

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
                Ok(ev) => match ev {
                    StreamEvent::MessageStart { usage: start_usage } => {
                        usage += start_usage;
                    }
                    StreamEvent::ThinkingDelta(thinking) => {
                        for k in call_order.drain(..) {
                            if let Some(c) = open_calls.remove(&k) {
                                for frame in close_call_frames(&c, &mut next_seq, &mut finished_items) {
                                    yield Ok(frame);
                                }
                            }
                        }
                        if let Some(m) = open_msg.take() {
                            for frame in close_msg_frames(&m, &mut next_seq, &mut finished_items) {
                                yield Ok(frame);
                            }
                        }
                        if open_reason.is_none() {
                            let item_id = make_id("rs");
                            let output_index = next_output_index;
                            next_output_index += 1;
                            yield Ok(sse_event("response.output_item.added", next_seq(), json!({
                                "output_index": output_index,
                                "item": { "type": "reasoning", "id": item_id, "summary": [] }
                            })));
                            yield Ok(sse_event("response.reasoning_summary_part.added", next_seq(), json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "summary_index": 0,
                                "part": { "type": "summary_text", "text": "" }
                            })));
                            open_reason = Some(OpenReason {
                                item_id,
                                output_index,
                                text: String::new(),
                            });
                        }
                        if let Some(ref mut r) = open_reason
                            && !thinking.is_empty()
                        {
                            r.text.push_str(&thinking);
                            yield Ok(sse_event("response.reasoning_summary_text.delta", next_seq(), json!({
                                "item_id": r.item_id,
                                "output_index": r.output_index,
                                "summary_index": 0,
                                "delta": thinking,
                            })));
                        }
                    }
                    StreamEvent::TextDelta(text) => {
                        for k in call_order.drain(..) {
                            if let Some(c) = open_calls.remove(&k) {
                                for frame in close_call_frames(&c, &mut next_seq, &mut finished_items) {
                                    yield Ok(frame);
                                }
                            }
                        }
                        if let Some(r) = open_reason.take() {
                            for frame in close_reason_frames(&r, &mut next_seq, &mut finished_items) {
                                yield Ok(frame);
                            }
                        }
                        if open_msg.is_none() {
                            let item_id = make_id("msg");
                            let output_index = next_output_index;
                            next_output_index += 1;
                            yield Ok(sse_event("response.output_item.added", next_seq(), json!({
                                "output_index": output_index,
                                "item": {
                                    "type": "message",
                                    "id": item_id,
                                    "status": "in_progress",
                                    "role": "assistant",
                                    "content": []
                                }
                            })));
                            yield Ok(sse_event("response.content_part.added", next_seq(), json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "content_index": 0,
                                "part": { "type": "output_text", "text": "", "annotations": [] }
                            })));
                            open_msg = Some(OpenMsg {
                                item_id,
                                output_index,
                                text: String::new(),
                            });
                        }
                        if let Some(ref mut m) = open_msg
                            && !text.is_empty()
                        {
                            m.text.push_str(&text);
                            yield Ok(sse_event("response.output_text.delta", next_seq(), json!({
                                "item_id": m.item_id,
                                "output_index": m.output_index,
                                "content_index": 0,
                                "delta": text,
                                "logprobs": []
                            })));
                        }
                    }
                    StreamEvent::ToolUseStart { index, id, name } => {
                        if let Some(r) = open_reason.take() {
                            for frame in close_reason_frames(&r, &mut next_seq, &mut finished_items) {
                                yield Ok(frame);
                            }
                        }
                        if let Some(m) = open_msg.take() {
                            for frame in close_msg_frames(&m, &mut next_seq, &mut finished_items) {
                                yield Ok(frame);
                            }
                        }
                        if let Some(prev) = open_calls.remove(&index) {
                            call_order.retain(|k| *k != index);
                            for frame in close_call_frames(&prev, &mut next_seq, &mut finished_items) {
                                yield Ok(frame);
                            }
                        }
                        let item_id = make_id("fc");
                        let output_index = next_output_index;
                        next_output_index += 1;
                        let call_id = wire_call_id(&id).to_owned();
                        yield Ok(sse_event("response.output_item.added", next_seq(), json!({
                            "output_index": output_index,
                            "item": {
                                "type": "function_call",
                                "id": item_id,
                                "call_id": call_id,
                                "name": name,
                                "arguments": "",
                                "status": "in_progress"
                            }
                        })));
                        open_calls.insert(
                            index,
                            OpenCall {
                                item_id,
                                output_index,
                                call_id,
                                name,
                                args: String::new(),
                            },
                        );
                        call_order.push(index);
                        last_tool_idx = Some(index);
                    }
                    StreamEvent::ToolInputJson { index, partial_json } => {
                        let key = if open_calls.contains_key(&index) {
                            Some(index)
                        } else {
                            last_tool_idx
                        };
                        if let Some(k) = key
                            && let Some(call) = open_calls.get_mut(&k)
                            && !partial_json.is_empty()
                        {
                            call.args.push_str(&partial_json);
                            yield Ok(sse_event("response.function_call_arguments.delta", next_seq(), json!({
                                "item_id": call.item_id,
                                "output_index": call.output_index,
                                "delta": partial_json,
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
                    if let Some(r) = open_reason.take() {
                        for frame in close_reason_frames(&r, &mut next_seq, &mut finished_items) {
                            yield Ok(frame);
                        }
                    }
                    if let Some(m) = open_msg.take() {
                        for frame in close_msg_frames(&m, &mut next_seq, &mut finished_items) {
                            yield Ok(frame);
                        }
                    }
                    for k in call_order.drain(..) {
                        if let Some(c) = open_calls.remove(&k) {
                            for frame in close_call_frames(&c, &mut next_seq, &mut finished_items) {
                                yield Ok(frame);
                            }
                        }
                    }
                    let mut failed_resp = snapshot("failed", Value::Array(finished_items), Value::Null);
                    if let Some(obj) = failed_resp.as_object_mut() {
                        obj.insert("error".into(), json!({ "message": classified.message, "type": classified.error_type }));
                    }
                    yield Ok(sse_event("response.failed", next_seq(), json!({ "response": failed_resp })));
                    yield Ok(Bytes::from_static(b"data: [DONE]\n\n"));
                    return;
                }
            }
        }

        if let Some(r) = open_reason.take() {
            for frame in close_reason_frames(&r, &mut next_seq, &mut finished_items) {
                yield Ok(frame);
            }
        }
        if let Some(m) = open_msg.take() {
            for frame in close_msg_frames(&m, &mut next_seq, &mut finished_items) {
                yield Ok(frame);
            }
        }
        for k in call_order {
            if let Some(c) = open_calls.remove(&k) {
                for frame in close_call_frames(&c, &mut next_seq, &mut finished_items) {
                    yield Ok(frame);
                }
            }
        }

        let status = response_status(&stop_reason);
        let terminal = if status == "incomplete" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        yield Ok(sse_event(
            terminal,
            next_seq(),
            json!({ "response": snapshot(status, Value::Array(finished_items), build_usage(usage)) }),
        ));
        yield Ok(Bytes::from_static(b"data: [DONE]\n\n"));
    };

    Body::from_stream(stream)
}

/// Formats an OpenAI error envelope for `/v1/responses`.
#[must_use]
pub fn error_response(status: u16, err_type: &str, message: &str) -> Response {
    openai_error_response(status, err_type, message)
}

fn close_msg_frames<F: FnMut() -> u64>(
    msg: &OpenMsg,
    next_seq: &mut F,
    finished: &mut Vec<Value>,
) -> Vec<Bytes> {
    let part = json!({ "type": "output_text", "text": msg.text, "annotations": [] });
    let item = json!({
        "type": "message",
        "id": msg.item_id,
        "status": "completed",
        "role": "assistant",
        "content": [part.clone()],
    });
    finished.push(item.clone());
    vec![
        sse_event(
            "response.output_text.done",
            next_seq(),
            json!({
                "item_id": msg.item_id,
                "output_index": msg.output_index,
                "content_index": 0,
                "text": msg.text,
                "logprobs": []
            }),
        ),
        sse_event(
            "response.content_part.done",
            next_seq(),
            json!({
                "item_id": msg.item_id,
                "output_index": msg.output_index,
                "content_index": 0,
                "part": part
            }),
        ),
        sse_event(
            "response.output_item.done",
            next_seq(),
            json!({
                "output_index": msg.output_index,
                "item": item
            }),
        ),
    ]
}

fn close_reason_frames<F: FnMut() -> u64>(
    reason: &OpenReason,
    next_seq: &mut F,
    finished: &mut Vec<Value>,
) -> Vec<Bytes> {
    let part = json!({ "type": "summary_text", "text": reason.text });
    let item = json!({
        "type": "reasoning",
        "id": reason.item_id,
        "summary": [part.clone()],
    });
    finished.push(item.clone());
    vec![
        sse_event(
            "response.reasoning_summary_text.done",
            next_seq(),
            json!({
                "item_id": reason.item_id,
                "output_index": reason.output_index,
                "summary_index": 0,
                "text": reason.text,
            }),
        ),
        sse_event(
            "response.reasoning_summary_part.done",
            next_seq(),
            json!({
                "item_id": reason.item_id,
                "output_index": reason.output_index,
                "summary_index": 0,
                "part": part,
            }),
        ),
        sse_event(
            "response.output_item.done",
            next_seq(),
            json!({
                "output_index": reason.output_index,
                "item": item
            }),
        ),
    ]
}

fn close_call_frames<F: FnMut() -> u64>(
    call: &OpenCall,
    next_seq: &mut F,
    finished: &mut Vec<Value>,
) -> Vec<Bytes> {
    let arguments = if call.args.is_empty() {
        "{}"
    } else {
        &call.args
    };
    let item = json!({
        "type": "function_call",
        "id": call.item_id,
        "call_id": call.call_id,
        "name": call.name,
        "arguments": arguments,
        "status": "completed",
    });
    finished.push(item.clone());
    vec![
        sse_event(
            "response.function_call_arguments.done",
            next_seq(),
            json!({
                "item_id": call.item_id,
                "output_index": call.output_index,
                "arguments": arguments,
                "name": call.name,
            }),
        ),
        sse_event(
            "response.output_item.done",
            next_seq(),
            json!({
                "output_index": call.output_index,
                "item": item,
            }),
        ),
    ]
}

fn build_output_items(comp: &Completion) -> Vec<Value> {
    let mut out = Vec::new();
    let mut pending_text: Vec<Value> = Vec::new();

    let flush_msg = |pending: &mut Vec<Value>, out: &mut Vec<Value>| {
        if !pending.is_empty() {
            out.push(json!({
                "type": "message",
                "id": make_id("msg"),
                "role": "assistant",
                "status": "completed",
                "content": std::mem::take(pending),
            }));
        }
    };

    for block in comp.message.blocks() {
        match block {
            ContentBlock::Text { text } => {
                pending_text.push(json!({
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                }));
            }
            ContentBlock::Thinking { thinking, .. } => {
                flush_msg(&mut pending_text, &mut out);
                out.push(json!({
                    "type": "reasoning",
                    "id": make_id("rs"),
                    "summary": [{ "type": "summary_text", "text": thinking }],
                }));
            }
            ContentBlock::ToolUse {
                id, name, input, ..
            } => {
                flush_msg(&mut pending_text, &mut out);
                let args = input
                    .as_deref()
                    .map(RawValue::get)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("{}");
                out.push(json!({
                    "type": "function_call",
                    "id": make_id("fc"),
                    "call_id": wire_call_id(id),
                    "name": name,
                    "arguments": args,
                    "status": "completed",
                }));
            }
            _ => {}
        }
    }
    flush_msg(&mut pending_text, &mut out);
    out
}

fn make_id(prefix: &str) -> String {
    format!("{prefix}_{}", Uuid::new_v4().simple())
}

fn sse_event(name: &str, sequence_number: u64, mut payload: Value) -> Bytes {
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("type".into(), json!(name));
        obj.insert("sequence_number".into(), json!(sequence_number));
    }
    let mut buf = Vec::with_capacity(name.len() + 128);
    let _ = write!(buf, "event: {name}\ndata: ");
    let prefix_len = buf.len();
    if serde_json::to_writer(&mut buf, &payload).is_err() {
        buf.truncate(prefix_len);
        buf.extend_from_slice(b"{}");
    }
    buf.extend_from_slice(b"\n\n");
    Bytes::from(buf)
}

fn response_status(stop_reason: &str) -> &'static str {
    if stop_reason == "max_tokens" || stop_reason == "length" {
        "incomplete"
    } else {
        "completed"
    }
}

fn incomplete_details(status: &str) -> Value {
    if status == "incomplete" {
        json!({ "reason": "max_output_tokens" })
    } else {
        Value::Null
    }
}

fn build_usage(u: Usage) -> Value {
    let input_tokens = u.input_tokens;
    json!({
        "input_tokens": input_tokens,
        "input_tokens_details": { "cached_tokens": u.cache_read_tokens },
        "output_tokens": u.output_tokens,
        "output_tokens_details": { "reasoning_tokens": 0 },
        "total_tokens": input_tokens.saturating_add(u.output_tokens),
    })
}

#[cfg(test)]
mod tests {
    use noruma_llm::{Ctx, Result as LlmResult};

    use super::super::test_support::{
        Frame, delta, fail, frames, start, stream_of, tool_input, tool_start,
    };
    use super::*;

    fn parse_ok(body: &Value) -> ParsedRequest {
        parse(body, &HeaderMap::new()).unwrap()
    }

    fn parse_err(body: &Value) -> String {
        parse(body, &HeaderMap::new()).unwrap_err().to_string()
    }

    fn input(items: &Value) -> CompletionRequest {
        parse_ok(&json!({"model": "m", "input": items})).req
    }

    fn tool_use(id: &str, name: &str, input: &str) -> ContentBlock {
        ContentBlock::tool_use(id, name, Some(raw_json_or_empty(input)))
    }

    fn tool_result(id: &str, content: Vec<ContentBlock>) -> ContentBlock {
        ContentBlock::tool_result(id, content, false)
    }

    fn thinking(text: &str) -> ContentBlock {
        ContentBlock::thinking(text, "")
    }

    fn completion(blocks: Vec<ContentBlock>, stop_reason: &str) -> Completion {
        Completion {
            message: Message::new(Role::Assistant, blocks),
            stop_reason: stop_reason.to_owned(),
            usage: Usage::default(),
        }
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

    /// Event names of all frames; the trailing `[DONE]` frame maps to `"[DONE]"`.
    fn names(frames: &[Frame]) -> Vec<&str> {
        frames
            .iter()
            .map(|f| f.event.as_deref().unwrap_or(&f.data))
            .collect()
    }

    fn assert_sequence_contiguous(frames: &[Frame]) {
        let evented: Vec<&Frame> = frames.iter().filter(|f| f.event.is_some()).collect();
        for (i, f) in evented.iter().enumerate() {
            let v = f.json();
            assert_eq!(v["type"], f.event.as_deref().unwrap());
            assert_eq!(v["sequence_number"], i as u64, "{}", f.data);
        }
    }

    #[test]
    fn parse_basic_errors() {
        assert_eq!(
            parse_err(&json!({"input": "x"})),
            "missing top-level `model` field"
        );
        assert_eq!(
            parse_err(&json!({"model": "m", "input": 5})),
            "`input` must be a string or array of items"
        );
        assert!(input(&Value::Null).messages.is_empty());
        assert!(parse_ok(&json!({"model": "m"})).req.messages.is_empty());
    }

    #[test]
    fn parse_instructions_and_string_input() {
        let p = parse_ok(&json!({"model": "m", "instructions": "I", "input": "hi"}));
        assert_eq!(p.req.system, ["I"]);
        assert_eq!(p.req.messages, [Message::user_text("hi")]);
        let p = parse_ok(&json!({"model": "m", "instructions": "", "input": "hi"}));
        assert!(p.req.system.is_empty());
    }

    #[test]
    fn parse_message_roles() {
        let req = input(&json!([
            {"role": "system", "content": "s"},
            {"role": "system", "content": [{"type": "input_text", "text": "x"}, {"text": "y"}]},
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "dev"}]},
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "d"},
                {"type": "input_image", "image_url": "data:image/png;base64,QQ=="}
            ]},
            {"role": "assistant", "content": [
                {"type": "output_text", "text": "a"},
                {"type": "refusal", "refusal": "no"}
            ]},
            {"role": "tool"},
            {"role": "assistant", "content": ""}
        ]));
        assert_eq!(req.system, ["s", "xy", "dev"]);
        assert_eq!(
            req.messages,
            [
                Message::new(
                    Role::User,
                    vec![
                        ContentBlock::text("d"),
                        ContentBlock::image(
                            json!({"type": "base64", "media_type": "image/png", "data": "QQ=="})
                        ),
                    ]
                ),
                Message::new(
                    Role::Assistant,
                    vec![ContentBlock::text("a"), ContentBlock::text("[refusal: no]"),]
                ),
                Message::new(Role::Assistant, Vec::new()),
            ]
        );
    }

    #[test]
    fn parse_function_call_and_output_round_trip() {
        let req = input(&json!([
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{\"a\":1}"},
            {"type": "function_call", "call_id": "c2", "name": "g", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "r1"},
            {"type": "function_call_output", "call_id": "c2", "output": [
                {"type": "output_text", "text": "r2"}
            ]}
        ]));
        assert_eq!(
            req.messages,
            [
                Message::new(
                    Role::Assistant,
                    vec![tool_use("c1", "f", r#"{"a":1}"#), tool_use("c2", "g", "{}")]
                ),
                Message::new(
                    Role::User,
                    vec![
                        tool_result("c1", vec![ContentBlock::text("r1")]),
                        tool_result("c2", vec![ContentBlock::text("r2")]),
                    ]
                ),
            ]
        );
    }

    #[test]
    fn parse_function_call_errors() {
        assert_eq!(
            parse_err(&json!({"model": "m", "input": [{"type": "function_call", "call_id": "c"}]})),
            "function_call item missing `name`"
        );
        assert_eq!(
            parse_err(&json!({"model": "m", "input": [
                {"type": "function_call", "call_id": "c9", "name": "f", "arguments": "nope"}
            ]})),
            "function_call `c9` has invalid JSON arguments"
        );
        let req = input(&json!([
            {"type": "function_call", "call_id": "a", "name": "f", "arguments": "[1]"},
            {"type": "function_call", "call_id": "b", "name": "f"}
        ]));
        let b = req.messages[0].blocks();
        let ContentBlock::ToolUse { input: ref i0, .. } = b[0] else {
            panic!("expected tool_use");
        };
        let ContentBlock::ToolUse { input: ref i1, .. } = b[1] else {
            panic!("expected tool_use");
        };
        assert_eq!(i0.as_deref().map(RawValue::get), Some("{}"));
        assert_eq!(i1.as_deref().map(RawValue::get), Some("{}"));
    }

    #[test]
    fn parse_function_output_defaults() {
        let out = |output: Option<Value>| {
            let mut item = json!({"type": "function_call_output", "call_id": "c"});
            if let Some(o) = output {
                item["output"] = o;
            }
            let ContentBlock::ToolResult { content, .. } =
                input(&json!([item])).messages[0].blocks()[0].clone()
            else {
                panic!("expected tool_result");
            };
            content
        };
        assert_eq!(out(None), [ContentBlock::text("")]);
        assert_eq!(out(Some(json!(5))), [ContentBlock::text("")]);
        assert_eq!(
            out(Some(json!([{"type": "mystery", "text": "x"}]))),
            [ContentBlock::text("")]
        );
        assert_eq!(
            out(Some(
                json!([{"type": "input_image", "image_url": "https://x/i.png"}])
            )),
            [ContentBlock::image(
                json!({"type": "url", "url": "https://x/i.png"})
            )]
        );
    }

    #[test]
    fn parse_reasoning_item() {
        let item = json!({"type": "reasoning", "summary": [{"text": "a"}, {"text": "b"}]});
        let req = input(&json!([item]));
        let b = &req.messages[0].blocks()[0];
        assert_eq!(req.messages[0].role, Role::Assistant);
        assert_eq!(
            b,
            &ContentBlock::thinking("ab", serde_json::to_string(&item).unwrap())
        );

        let req = input(&json!([
            {"type": "reasoning", "summary": [], "content": [{"text": "c"}]}
        ]));
        assert_eq!(req.messages[0].blocks()[0].as_thinking(), Some("c"));

        // Appends to the preceding assistant message; after a user message it opens a new one.
        let req = input(&json!([
            {"role": "assistant", "content": "x"},
            {"type": "reasoning", "summary": [{"text": "r1"}]},
            {"role": "user", "content": "u"},
            {"type": "reasoning", "summary": [{"text": "r2"}]}
        ]));
        assert_eq!(req.messages.len(), 3);
        let first = req.messages[0].blocks();
        assert_eq!(first.len(), 2);
        assert_eq!(first[1].as_thinking(), Some("r1"));
        assert_eq!(req.messages[2].role, Role::Assistant);
        assert_eq!(req.messages[2].blocks()[0].as_thinking(), Some("r2"));
    }

    #[test]
    fn parse_tools_tool_choice_misc() {
        let p = parse_ok(&json!({
            "model": "m",
            "tools": [
                {"type": "web_search"},
                {"type": "function"},
                {"type": "function", "name": "f", "description": "d", "parameters": {"type": "object"}}
            ],
            "max_output_tokens": 99,
            "stop": "s",
            "prompt_cache_key": "pk",
            "stream": true
        }));
        assert_eq!(p.req.tools.len(), 1);
        assert_eq!(p.req.tools[0].name, "f");
        assert_eq!(p.req.tools[0].description, "d");
        assert_eq!(
            Value::Object(p.req.tools[0].input_schema.clone()),
            json!({"type": "object"})
        );
        assert_eq!(p.req.max_tokens, Some(99));
        assert_eq!(p.req.stop, ["s"]);
        assert_eq!(p.session_key, "pk");
        assert!(p.stream);
        assert!(!p.include_stream_usage);

        let tc = |choice: Value| {
            parse_ok(&json!({"model": "m", "tool_choice": choice}))
                .req
                .tool_choice
        };
        assert_eq!(tc(json!("required")), Some(ToolChoice::Any));
        assert_eq!(tc(json!("auto")), Some(ToolChoice::Auto));
        assert_eq!(tc(json!("none")), Some(ToolChoice::None));
        assert_eq!(
            tc(json!({"type": "function", "name": "f"})),
            Some(ToolChoice::Tool("f".into()))
        );
        assert_eq!(
            tc(json!({"type": "custom", "name": "f"})),
            Some(ToolChoice::Tool("f".into()))
        );
        assert_eq!(tc(json!({"type": "web_search"})), None);

        let p = parse_ok(&json!({"model": "m", "max_output_tokens": 0, "stop": ["a", 1, "b"]}));
        assert_eq!(p.req.max_tokens, None);
        assert_eq!(p.req.stop, ["a", "b"]);

        let p = parse_ok(&json!({"model": "m", "reasoning": {"effort": "none"}}));
        assert_eq!(p.req.thinking.as_deref(), Some("disabled"));
        assert_eq!(p.req.reasoning_effort, None);
        let p = parse_ok(&json!({"model": "m", "reasoning": {"effort": "medium"}}));
        assert_eq!(p.req.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(p.req.thinking, None);
    }

    #[test]
    fn encode_response_item_ordering() {
        let comp = completion(
            vec![
                ContentBlock::text("a"),
                ContentBlock::text("b"),
                thinking("t"),
                ContentBlock::text("c"),
                ContentBlock::tool_use("call|fc", "n", None),
                ContentBlock::Other {
                    block_type: "mystery".into(),
                    fields: Default::default(),
                },
            ],
            "end_turn",
        );
        let v = encode_response(&comp, "req-model");
        assert_eq!(v["object"], "response");
        assert_eq!(v["status"], "completed");
        assert_eq!(v["model"], "req-model");
        assert!(v["incomplete_details"].is_null());
        assert!(v["id"].as_str().unwrap().starts_with("resp_"));
        let out = v["output"].as_array().unwrap();
        assert_eq!(out.len(), 4);
        assert_eq!(out[0]["type"], "message");
        assert_eq!(out[0]["role"], "assistant");
        assert_eq!(out[0]["status"], "completed");
        assert!(out[0]["id"].as_str().unwrap().starts_with("msg_"));
        assert_eq!(
            out[0]["content"],
            json!([
                {"type": "output_text", "text": "a", "annotations": []},
                {"type": "output_text", "text": "b", "annotations": []}
            ])
        );
        assert_eq!(out[1]["type"], "reasoning");
        assert!(out[1]["id"].as_str().unwrap().starts_with("rs_"));
        assert_eq!(
            out[1]["summary"],
            json!([{"type": "summary_text", "text": "t"}])
        );
        assert_eq!(out[2]["content"][0]["text"], "c");
        assert_eq!(out[2]["content"].as_array().unwrap().len(), 1);
        assert_eq!(out[3]["type"], "function_call");
        assert!(out[3]["id"].as_str().unwrap().starts_with("fc_"));
        assert_eq!(out[3]["call_id"], "call");
        assert_eq!(out[3]["name"], "n");
        assert_eq!(out[3]["arguments"], "{}");
        assert_eq!(out[3]["status"], "completed");
    }

    #[test]
    fn encode_response_incomplete_on_max_tokens() {
        for reason in ["max_tokens", "length"] {
            let v = encode_response(&completion(vec![ContentBlock::text("x")], reason), "m");
            assert_eq!(v["status"], "incomplete");
            assert_eq!(
                v["incomplete_details"],
                json!({"reason": "max_output_tokens"})
            );
        }
        for reason in ["end_turn", "", "tool_use"] {
            let v = encode_response(&completion(vec![ContentBlock::text("x")], reason), "m");
            assert_eq!(v["status"], "completed");
            assert!(v["incomplete_details"].is_null());
        }
    }

    #[test]
    fn build_usage_shape() {
        let u = Usage {
            input_tokens: 7,
            output_tokens: 3,
            cache_read_tokens: 2,
            ..Usage::default()
        };
        assert_eq!(
            build_usage(u),
            json!({
                "input_tokens": 7,
                "input_tokens_details": {"cached_tokens": 2},
                "output_tokens": 3,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 10
            })
        );
        let u = Usage {
            input_tokens: u64::MAX,
            output_tokens: 1,
            ..Usage::default()
        };
        assert_eq!(build_usage(u)["total_tokens"], u64::MAX);
    }

    #[test]
    fn sse_event_inserts_type_and_sequence() {
        let bytes = sse_event("response.x", 3, json!({"a": 1}));
        let text = std::str::from_utf8(&bytes).unwrap();
        let data = text
            .strip_prefix("event: response.x\ndata: ")
            .and_then(|s| s.strip_suffix("\n\n"))
            .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(data).unwrap(),
            json!({"a": 1, "type": "response.x", "sequence_number": 3})
        );
    }

    #[tokio::test]
    async fn stream_text_frame_order() {
        let f = run(
            Some(start(0, 0)),
            vec![
                Ok(StreamEvent::TextDelta("he".into())),
                Ok(StreamEvent::TextDelta("llo".into())),
                Ok(delta("end_turn", 0)),
                Ok(StreamEvent::MessageStop),
            ],
        )
        .await;
        assert_eq!(
            names(&f),
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
                "[DONE]"
            ]
        );
        assert_sequence_contiguous(&f);
        for snap in [f[0].json(), f[1].json()] {
            assert_eq!(snap["response"]["status"], "in_progress");
            assert!(snap["response"]["usage"].is_null());
            assert_eq!(snap["response"]["output"], json!([]));
        }
        assert_eq!(f[4].json()["delta"], "he");
        assert_eq!(f[5].json()["delta"], "llo");
        assert_eq!(f[6].json()["text"], "hello");
        let done = f[9].json();
        assert_eq!(done["response"]["status"], "completed");
        assert_eq!(done["response"]["id"], f[0].json()["response"]["id"]);
        assert_eq!(done["response"]["output"][0]["content"][0]["text"], "hello");
    }

    #[tokio::test]
    async fn stream_reasoning_then_text_then_tool() {
        let f = run(
            None,
            vec![
                Ok(StreamEvent::ThinkingDelta("t".into())),
                Ok(StreamEvent::TextDelta("x".into())),
                Ok(tool_start(3, "call_1|fc_9", "f")),
                Ok(tool_input(42, "{\"a\":1}")),
            ],
        )
        .await;
        assert_eq!(
            names(&f),
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.reasoning_summary_part.added",
                "response.reasoning_summary_text.delta",
                "response.reasoning_summary_text.done",
                "response.reasoning_summary_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.completed",
                "[DONE]"
            ]
        );
        assert_sequence_contiguous(&f);
        let added = f[2].json();
        assert_eq!(added["output_index"], 0);
        assert_eq!(added["item"]["type"], "reasoning");
        assert_eq!(f[4].json()["delta"], "t");
        assert_eq!(f[5].json()["text"], "t");
        let msg = f[8].json();
        assert_eq!(msg["output_index"], 1);
        assert_eq!(msg["item"]["type"], "message");
        let call = f[14].json();
        assert_eq!(call["output_index"], 2);
        assert_eq!(call["item"]["type"], "function_call");
        assert_eq!(call["item"]["call_id"], "call_1");
        assert_eq!(call["item"]["arguments"], "");
        assert_eq!(call["item"]["status"], "in_progress");
        let d = f[15].json();
        assert_eq!(d["output_index"], 2);
        assert_eq!(d["delta"], "{\"a\":1}");
        assert_eq!(f[16].json()["arguments"], "{\"a\":1}");
        let out = f[18].json()["response"]["output"].clone();
        let types: Vec<&str> = out
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["type"].as_str().unwrap())
            .collect();
        assert_eq!(types, ["reasoning", "message", "function_call"]);
        assert_eq!(out[2]["arguments"], "{\"a\":1}");
        assert_eq!(out[2]["status"], "completed");
    }

    #[tokio::test]
    async fn stream_tool_call_empty_args_defaults_to_braces() {
        let f = run(None, vec![Ok(tool_start(0, "c", "f"))]).await;
        let args_done = f
            .iter()
            .find(|f| f.event.as_deref() == Some("response.function_call_arguments.done"))
            .unwrap()
            .json();
        assert_eq!(args_done["arguments"], "{}");
        assert_eq!(args_done["name"], "f");
        let item_done = f
            .iter()
            .find(|f| f.event.as_deref() == Some("response.output_item.done"))
            .unwrap()
            .json();
        assert_eq!(item_done["item"]["arguments"], "{}");
    }

    #[tokio::test]
    async fn stream_max_tokens_emits_response_incomplete() {
        let f = run(
            None,
            vec![
                Ok(StreamEvent::TextDelta("x".into())),
                Ok(delta("max_tokens", 1)),
            ],
        )
        .await;
        let n = names(&f);
        assert_eq!(n[n.len() - 2], "response.incomplete");
        assert!(!n.contains(&"response.completed"));
        let resp = f[f.len() - 2].json()["response"].clone();
        assert_eq!(resp["status"], "incomplete");
        assert_eq!(resp["incomplete_details"]["reason"], "max_output_tokens");
    }

    #[tokio::test]
    async fn stream_error_emits_failed_with_partial_output() {
        let f = run(
            None,
            vec![
                Ok(StreamEvent::TextDelta("x".into())),
                fail("HTTP 429 rate limited"),
            ],
        )
        .await;
        assert_eq!(
            names(&f)[f.len() - 5..],
            [
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.failed",
                "[DONE]"
            ]
        );
        assert_sequence_contiguous(&f);
        assert!(!names(&f).contains(&"response.completed"));
        let resp = f[f.len() - 2].json()["response"].clone();
        assert_eq!(resp["status"], "failed");
        assert_eq!(resp["error"]["type"], "rate_limit_error");
        assert!(resp["error"]["message"].as_str().unwrap().contains("429"));
        assert!(resp["usage"].is_null());
        assert_eq!(resp["output"][0]["type"], "message");
        assert_eq!(resp["output"][0]["content"][0]["text"], "x");
    }

    #[tokio::test]
    async fn stream_usage_accounting() {
        let f = run(
            Some(start(4, 1)),
            vec![
                Ok(StreamEvent::TextDelta("x".into())),
                Ok(delta("end_turn", 6)),
                Ok(StreamEvent::MessageStop),
            ],
        )
        .await;
        let usage = f[f.len() - 2].json()["response"]["usage"].clone();
        assert_eq!(usage["total_tokens"], 10);
        assert_eq!(usage["input_tokens"], 4);
        assert_eq!(usage["output_tokens"], 6);
        assert_eq!(usage["input_tokens_details"]["cached_tokens"], 1);
    }
}
