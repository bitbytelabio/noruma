//! OpenAI Responses API (`POST /v1/responses`) codec.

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
    BLOCK_TEXT, BLOCK_THINKING, BLOCK_TOOL_RESULT, BLOCK_TOOL_USE, ContentBlock, Message,
    ROLE_ASSISTANT, ROLE_USER, StreamEvent, Usage, image_block, raw_json_or_empty, se, text_block,
};
use noruma_llm::{Completion, CompletionRequest, ToolChoice, ToolSchema};
use serde_json::{Value, json};
use uuid::Uuid;

use super::{
    ParsedRequest, StreamDropGuard, image_source_from_url, now_unix_secs, openai_error_response,
    wire_call_id,
};
use crate::clients::ClientScope;
use crate::error::classify_error;
use crate::session::extract_client_session_key;

const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);

/// Parses a `POST /v1/responses` request body into [`ParsedRequest`].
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

    let mut req = CompletionRequest::default();

    if let Some(instructions) = obj.get("instructions").and_then(Value::as_str)
        && !instructions.is_empty()
    {
        req.system.push(instructions.to_owned());
    }

    if let Some(input) = obj.get("input") {
        match input {
            Value::String(s) => {
                req.messages
                    .push(Message::new(ROLE_USER, vec![text_block(s)]));
            }
            Value::Array(items) => {
                parse_input_items(items, &mut req)?;
            }
            Value::Null => {}
            _ => return Err("`input` must be a string or array of items".to_owned()),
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

    if let Some(max_out) = obj.get("max_output_tokens").and_then(Value::as_i64)
        && max_out > 0
    {
        req.max_tokens = max_out;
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

    if let Some(effort) = obj
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str)
    {
        if effort == "none" {
            req.thinking = "disabled".to_owned();
        } else {
            req.reasoning_effort = effort.to_owned();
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

fn parse_input_items(items: &[Value], req: &mut CompletionRequest) -> Result<(), String> {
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
                    "system" => {
                        let text = collect_message_text(obj.get("content"));
                        if !text.is_empty() {
                            req.system.push(text);
                        }
                    }
                    "developer" | "user" => {
                        let blocks = parse_user_content(obj.get("content"));
                        req.messages.push(Message::new(ROLE_USER, blocks));
                    }
                    "assistant" => {
                        let blocks = parse_assistant_content(obj.get("content"));
                        req.messages.push(Message::new(ROLE_ASSISTANT, blocks));
                    }
                    _ => {}
                }
            }
            "reasoning" => {
                let text = extract_reasoning_text(obj);
                let signature = serde_json::to_string(item).unwrap_or_default();
                append_assistant_block(
                    &mut req.messages,
                    ContentBlock {
                        r#type: BLOCK_THINKING.into(),
                        thinking: text,
                        signature,
                        ..Default::default()
                    },
                );
            }
            "function_call" => {
                let call_id = obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "function_call item missing `name`".to_owned())?
                    .to_owned();
                let args_raw = obj.get("arguments").and_then(Value::as_str).unwrap_or("{}");
                let parsed: Value = serde_json::from_str(args_raw)
                    .map_err(|_| format!("function_call `{call_id}` has invalid JSON arguments"))?;
                let input_json = if parsed.is_object() { args_raw } else { "{}" };
                append_assistant_block(
                    &mut req.messages,
                    ContentBlock {
                        r#type: BLOCK_TOOL_USE.into(),
                        id: call_id,
                        name,
                        input: Some(raw_json_or_empty(input_json)),
                        ..Default::default()
                    },
                );
            }
            "function_call_output" => {
                let call_id = obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let content = parse_function_output(obj.get("output"));
                let block = ContentBlock {
                    r#type: BLOCK_TOOL_RESULT.into(),
                    tool_use_id: call_id,
                    content,
                    ..Default::default()
                };
                append_tool_result_block(&mut req.messages, block);
            }
            _ => {}
        }
    }
    Ok(())
}

fn append_assistant_block(messages: &mut Vec<Message>, block: ContentBlock) {
    if let Some(last) = messages.last_mut()
        && last.role == ROLE_ASSISTANT
    {
        last.content.get_or_insert_with(Vec::new).push(block);
        return;
    }
    messages.push(Message::new(ROLE_ASSISTANT, vec![block]));
}

fn append_tool_result_block(messages: &mut Vec<Message>, block: ContentBlock) {
    if let Some(last) = messages.last_mut()
        && last.role == ROLE_USER
        && last.blocks().iter().all(|b| b.r#type == BLOCK_TOOL_RESULT)
    {
        last.content.get_or_insert_with(Vec::new).push(block);
        return;
    }
    messages.push(Message::new(ROLE_USER, vec![block]));
}

fn collect_message_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn parse_user_content(content: Option<&Value>) -> Vec<ContentBlock> {
    let Some(content) = content else {
        return Vec::new();
    };
    if let Some(s) = content.as_str() {
        return vec![text_block(s)];
    }
    let Some(arr) = content.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for part in arr {
        let Some(pobj) = part.as_object() else {
            continue;
        };
        match pobj.get("type").and_then(Value::as_str) {
            Some("input_text" | "text") => {
                if let Some(t) = pobj.get("text").and_then(Value::as_str) {
                    out.push(text_block(t));
                }
            }
            Some("input_image") => {
                if let Some(url) = pobj.get("image_url").and_then(Value::as_str)
                    && let Some(src) = image_source_from_url(url)
                {
                    out.push(image_block(src));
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
            vec![text_block(s)]
        };
    }
    let Some(arr) = content.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for part in arr {
        let Some(pobj) = part.as_object() else {
            continue;
        };
        match pobj.get("type").and_then(Value::as_str) {
            Some("output_text" | "text") => {
                if let Some(t) = pobj.get("text").and_then(Value::as_str) {
                    out.push(text_block(t));
                }
            }
            Some("refusal") => {
                if let Some(r) = pobj.get("refusal").and_then(Value::as_str) {
                    out.push(text_block(format!("[refusal: {r}]")));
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
        return vec![text_block("")];
    };
    if let Some(s) = output.as_str() {
        return vec![text_block(s)];
    }
    let Some(arr) = output.as_array() else {
        return vec![text_block("")];
    };
    let mut out = Vec::new();
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        match obj.get("type").and_then(Value::as_str) {
            Some("input_text" | "output_text" | "text") => {
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    out.push(text_block(t));
                }
            }
            Some("input_image") => {
                if let Some(url) = obj.get("image_url").and_then(Value::as_str)
                    && let Some(src) = image_source_from_url(url)
                {
                    out.push(image_block(src));
                }
            }
            _ => {}
        }
    }
    if out.is_empty() {
        out.push(text_block(""));
    }
    out
}

/// Encodes a non-streaming [`Completion`] as an OpenAI Responses JSON object.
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
        let mut open_calls: HashMap<i64, OpenCall> = HashMap::new();
        let mut call_order: Vec<i64> = Vec::new();
        let mut last_tool_idx: Option<i64> = None;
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
                Ok(ev) => match &*ev.r#type {
                    se::MESSAGE_START => {
                        usage.add(ev.usage);
                    }
                    se::THINKING_DELTA => {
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
                            && !ev.text.is_empty()
                        {
                            r.text.push_str(&ev.text);
                            yield Ok(sse_event("response.reasoning_summary_text.delta", next_seq(), json!({
                                "item_id": r.item_id,
                                "output_index": r.output_index,
                                "summary_index": 0,
                                "delta": ev.text,
                            })));
                        }
                    }
                    se::TEXT_DELTA => {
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
                            && !ev.text.is_empty()
                        {
                            m.text.push_str(&ev.text);
                            yield Ok(sse_event("response.output_text.delta", next_seq(), json!({
                                "item_id": m.item_id,
                                "output_index": m.output_index,
                                "content_index": 0,
                                "delta": ev.text,
                                "logprobs": []
                            })));
                        }
                    }
                    se::TOOL_USE_START => {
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
                        let item_id = make_id("fc");
                        let output_index = next_output_index;
                        next_output_index += 1;
                        let call_id = wire_call_id(&ev.tool_id).to_owned();
                        yield Ok(sse_event("response.output_item.added", next_seq(), json!({
                            "output_index": output_index,
                            "item": {
                                "type": "function_call",
                                "id": item_id,
                                "call_id": call_id,
                                "name": ev.tool_name,
                                "arguments": "",
                                "status": "in_progress"
                            }
                        })));
                        open_calls.insert(
                            ev.tool_index,
                            OpenCall {
                                item_id,
                                output_index,
                                call_id,
                                name: ev.tool_name,
                                args: String::new(),
                            },
                        );
                        call_order.push(ev.tool_index);
                        last_tool_idx = Some(ev.tool_index);
                    }
                    se::TOOL_INPUT_JSON => {
                        let key = if open_calls.contains_key(&ev.tool_index) {
                            Some(ev.tool_index)
                        } else {
                            last_tool_idx
                        };
                        if let Some(k) = key
                            && let Some(call) = open_calls.get_mut(&k)
                            && !ev.text.is_empty()
                        {
                            call.args.push_str(&ev.text);
                            yield Ok(sse_event("response.function_call_arguments.delta", next_seq(), json!({
                                "item_id": call.item_id,
                                "output_index": call.output_index,
                                "delta": ev.text,
                            })));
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
        match block.r#type.as_str() {
            BLOCK_TEXT => {
                pending_text.push(json!({
                    "type": "output_text",
                    "text": block.text,
                    "annotations": [],
                }));
            }
            BLOCK_THINKING => {
                flush_msg(&mut pending_text, &mut out);
                out.push(json!({
                    "type": "reasoning",
                    "id": make_id("rs"),
                    "summary": [{ "type": "summary_text", "text": block.thinking }],
                }));
            }
            BLOCK_TOOL_USE => {
                flush_msg(&mut pending_text, &mut out);
                let args = block
                    .input
                    .as_deref()
                    .map(|r| r.get())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("{}");
                out.push(json!({
                    "type": "function_call",
                    "id": make_id("fc"),
                    "call_id": wire_call_id(&block.id),
                    "name": block.name,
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
    let body = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_owned());
    Bytes::from(format!("event: {name}\ndata: {body}\n\n"))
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
