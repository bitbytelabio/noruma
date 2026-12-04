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
                    "system" | "developer" => {
                        let text = collect_message_text(obj.get("content"));
                        if !text.is_empty() {
                            req.system.push(text);
                        }
                    }
                    "user" => {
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
                        if let Some(prev) = open_calls.remove(&ev.tool_index) {
                            call_order.retain(|k| *k != ev.tool_index);
                            for frame in close_call_frames(&prev, &mut next_seq, &mut finished_items) {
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

#[cfg(test)]
mod tests {
    use noruma_llm::context::{Ctx, Error};

    use super::super::test_support::{
        Frame, delta, ev, fail, frames, start, stream_of, tool_input, tool_start,
    };
    use super::*;

    fn parse_ok(body: Value) -> ParsedRequest {
        parse(&body, &HeaderMap::new()).unwrap()
    }

    fn parse_err(body: Value) -> String {
        parse(&body, &HeaderMap::new()).unwrap_err()
    }

    fn input(items: Value) -> CompletionRequest {
        parse_ok(json!({"model": "m", "input": items})).req
    }

    fn tool_use(id: &str, name: &str, input: &str) -> ContentBlock {
        ContentBlock {
            r#type: BLOCK_TOOL_USE.into(),
            id: id.to_owned(),
            name: name.to_owned(),
            input: Some(raw_json_or_empty(input)),
            ..Default::default()
        }
    }

    fn tool_result(id: &str, content: Vec<ContentBlock>) -> ContentBlock {
        ContentBlock {
            r#type: BLOCK_TOOL_RESULT.into(),
            tool_use_id: id.to_owned(),
            content,
            ..Default::default()
        }
    }

    fn thinking(text: &str) -> ContentBlock {
        ContentBlock {
            r#type: BLOCK_THINKING.into(),
            thinking: text.to_owned(),
            ..Default::default()
        }
    }

    fn completion(blocks: Vec<ContentBlock>, stop_reason: &str) -> Completion {
        Completion {
            message: Message::new(ROLE_ASSISTANT, blocks),
            stop_reason: stop_reason.to_owned(),
            usage: Usage::default(),
        }
    }

    async fn run(first: Option<StreamEvent>, rest: Vec<Result<StreamEvent, Error>>) -> Vec<Frame> {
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
            parse_err(json!({"input": "x"})),
            "missing top-level `model` field"
        );
        assert_eq!(
            parse_err(json!({"model": "m", "input": 5})),
            "`input` must be a string or array of items"
        );
        assert!(input(Value::Null).messages.is_empty());
        assert!(parse_ok(json!({"model": "m"})).req.messages.is_empty());
    }

    #[test]
    fn parse_instructions_and_string_input() {
        let p = parse_ok(json!({"model": "m", "instructions": "I", "input": "hi"}));
        assert_eq!(p.req.system, ["I"]);
        assert_eq!(
            p.req.messages,
            [Message::new(ROLE_USER, vec![text_block("hi")])]
        );
        let p = parse_ok(json!({"model": "m", "instructions": "", "input": "hi"}));
        assert!(p.req.system.is_empty());
    }

    #[test]
    fn parse_message_roles() {
        let req = input(json!([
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
                    ROLE_USER,
                    vec![
                        text_block("d"),
                        image_block(
                            json!({"type": "base64", "media_type": "image/png", "data": "QQ=="})
                        ),
                    ]
                ),
                Message::new(
                    ROLE_ASSISTANT,
                    vec![text_block("a"), text_block("[refusal: no]")]
                ),
                Message::new(ROLE_ASSISTANT, Vec::new()),
            ]
        );
    }

    #[test]
    fn parse_function_call_and_output_round_trip() {
        let req = input(json!([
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
                    ROLE_ASSISTANT,
                    vec![tool_use("c1", "f", r#"{"a":1}"#), tool_use("c2", "g", "{}")]
                ),
                Message::new(
                    ROLE_USER,
                    vec![
                        tool_result("c1", vec![text_block("r1")]),
                        tool_result("c2", vec![text_block("r2")]),
                    ]
                ),
            ]
        );
    }

    #[test]
    fn parse_function_call_errors() {
        assert_eq!(
            parse_err(json!({"model": "m", "input": [{"type": "function_call", "call_id": "c"}]})),
            "function_call item missing `name`"
        );
        assert_eq!(
            parse_err(json!({"model": "m", "input": [
                {"type": "function_call", "call_id": "c9", "name": "f", "arguments": "nope"}
            ]})),
            "function_call `c9` has invalid JSON arguments"
        );
        let req = input(json!([
            {"type": "function_call", "call_id": "a", "name": "f", "arguments": "[1]"},
            {"type": "function_call", "call_id": "b", "name": "f"}
        ]));
        let b = req.messages[0].blocks();
        assert_eq!(b[0].input.as_deref().map(|r| r.get()), Some("{}"));
        assert_eq!(b[1].input.as_deref().map(|r| r.get()), Some("{}"));
    }

    #[test]
    fn parse_function_output_defaults() {
        let out = |output: Option<Value>| {
            let mut item = json!({"type": "function_call_output", "call_id": "c"});
            if let Some(o) = output {
                item["output"] = o;
            }
            input(json!([item])).messages[0].blocks()[0].content.clone()
        };
        assert_eq!(out(None), [text_block("")]);
        assert_eq!(out(Some(json!(5))), [text_block("")]);
        assert_eq!(
            out(Some(json!([{"type": "mystery", "text": "x"}]))),
            [text_block("")]
        );
        assert_eq!(
            out(Some(
                json!([{"type": "input_image", "image_url": "https://x/i.png"}])
            )),
            [image_block(
                json!({"type": "url", "url": "https://x/i.png"})
            )]
        );
    }

    #[test]
    fn parse_reasoning_item() {
        let item = json!({"type": "reasoning", "summary": [{"text": "a"}, {"text": "b"}]});
        let req = input(json!([item]));
        let b = &req.messages[0].blocks()[0];
        assert_eq!(req.messages[0].role, ROLE_ASSISTANT);
        assert_eq!(b.r#type, BLOCK_THINKING);
        assert_eq!(b.thinking, "ab");
        assert_eq!(b.signature, serde_json::to_string(&item).unwrap());

        let req = input(json!([
            {"type": "reasoning", "summary": [], "content": [{"text": "c"}]}
        ]));
        assert_eq!(req.messages[0].blocks()[0].thinking, "c");

        // Appends to the preceding assistant message; after a user message it opens a new one.
        let req = input(json!([
            {"role": "assistant", "content": "x"},
            {"type": "reasoning", "summary": [{"text": "r1"}]},
            {"role": "user", "content": "u"},
            {"type": "reasoning", "summary": [{"text": "r2"}]}
        ]));
        assert_eq!(req.messages.len(), 3);
        let first = req.messages[0].blocks();
        assert_eq!(first.len(), 2);
        assert_eq!(first[1].thinking, "r1");
        assert_eq!(req.messages[2].role, ROLE_ASSISTANT);
        assert_eq!(req.messages[2].blocks()[0].thinking, "r2");
    }

    #[test]
    fn parse_tools_tool_choice_misc() {
        let p = parse_ok(json!({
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
        assert_eq!(p.req.max_tokens, 99);
        assert_eq!(p.req.stop, ["s"]);
        assert_eq!(p.session_key, "pk");
        assert!(p.stream);
        assert!(!p.include_stream_usage);

        let tc = |choice: Value| {
            parse_ok(json!({"model": "m", "tool_choice": choice}))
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

        let p = parse_ok(json!({"model": "m", "max_output_tokens": 0, "stop": ["a", 1, "b"]}));
        assert_eq!(p.req.max_tokens, 0);
        assert_eq!(p.req.stop, ["a", "b"]);

        let p = parse_ok(json!({"model": "m", "reasoning": {"effort": "none"}}));
        assert_eq!(p.req.thinking, "disabled");
        assert_eq!(p.req.reasoning_effort, "");
        let p = parse_ok(json!({"model": "m", "reasoning": {"effort": "medium"}}));
        assert_eq!(p.req.reasoning_effort, "medium");
        assert_eq!(p.req.thinking, "");
    }

    #[test]
    fn encode_response_item_ordering() {
        let comp = completion(
            vec![
                text_block("a"),
                text_block("b"),
                thinking("t"),
                text_block("c"),
                ContentBlock {
                    r#type: BLOCK_TOOL_USE.into(),
                    id: "call|fc".into(),
                    name: "n".into(),
                    ..Default::default()
                },
                ContentBlock {
                    r#type: "mystery".into(),
                    ..Default::default()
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
            let v = encode_response(&completion(vec![text_block("x")], reason), "m");
            assert_eq!(v["status"], "incomplete");
            assert_eq!(
                v["incomplete_details"],
                json!({"reason": "max_output_tokens"})
            );
        }
        for reason in ["end_turn", "", "tool_use"] {
            let v = encode_response(&completion(vec![text_block("x")], reason), "m");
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
            input_tokens: i64::MAX,
            output_tokens: 1,
            ..Usage::default()
        };
        assert_eq!(build_usage(u)["total_tokens"], i64::MAX);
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
                Ok(ev(se::TEXT_DELTA, "he")),
                Ok(ev(se::TEXT_DELTA, "llo")),
                Ok(delta("end_turn", 0)),
                Ok(StreamEvent::of(se::MESSAGE_STOP)),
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
                Ok(ev(se::THINKING_DELTA, "t")),
                Ok(ev(se::TEXT_DELTA, "x")),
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
            vec![Ok(ev(se::TEXT_DELTA, "x")), Ok(delta("max_tokens", 1))],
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
            vec![Ok(ev(se::TEXT_DELTA, "x")), fail("HTTP 429 rate limited")],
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
                Ok(ev(se::TEXT_DELTA, "x")),
                Ok(delta("end_turn", 6)),
                Ok(StreamEvent::of(se::MESSAGE_STOP)),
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
