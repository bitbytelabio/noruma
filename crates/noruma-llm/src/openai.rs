//! OpenAI Chat Completions API provider adapter.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bytes::Bytes;
use futures::future::BoxFuture;
use http::HeaderMap;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::anthropic::{TypeOnly, body_msg};
use super::context::{BoxStream, Ctx, Error, errorf, wrap};
use super::credentials::ResolvedKey;
use super::provider::{Completion, Core, Provider, join_system};
use super::responses_common::image_source_to_url;
use super::retry::{BuiltRequest, backoff_sleep, do_stream};
use super::sse::SseScanner;
use super::types::{
    BLOCK_IMAGE, BLOCK_TEXT, BLOCK_THINKING, BLOCK_TOOL_RESULT, BLOCK_TOOL_USE, CompletionRequest,
    ContentBlock, FORMAT_OPENAI, JsonObject, MAX_TOKENS_FIELD_COMPLETION, Message, ROLE_ASSISTANT,
    ROLE_USER, StreamEvent, ToolChoice, Usage, de_null_default, raw_json_or_empty, se, text_block,
};

pub(crate) struct OpenAiProvider(Arc<Core>);

impl OpenAiProvider {
    pub(crate) fn new(core: Core) -> OpenAiProvider {
        OpenAiProvider(Arc::new(core))
    }
}

#[derive(Serialize, Default, Clone)]
struct OaMessage {
    role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<Value>,
    #[serde(skip_serializing_if = "String::is_empty")]
    reasoning_content: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<OaToolCall>,
    #[serde(skip_serializing_if = "String::is_empty")]
    tool_call_id: String,
}

#[derive(Serialize, Deserialize, Default, Clone)]
#[serde(default)]
struct OaFunction {
    #[serde(deserialize_with = "de_null_default")]
    name: String,
    #[serde(deserialize_with = "de_null_default")]
    arguments: String,
}

#[derive(Serialize, Deserialize, Default, Clone)]
#[serde(default)]
struct OaToolCall {
    #[serde(deserialize_with = "de_null_default")]
    id: String,
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    #[serde(skip_serializing_if = "is_zero", deserialize_with = "de_null_default")]
    index: i64,
    #[serde(deserialize_with = "de_null_default")]
    function: OaFunction,
    #[serde(skip_serializing_if = "Option::is_none")]
    extra_content: Option<OaExtraContent>,
}

#[derive(Serialize, Deserialize, Default, Clone)]
#[serde(default)]
struct OaExtraContent {
    #[serde(skip_serializing_if = "Option::is_none")]
    google: Option<OaGoogleExtra>,
}

#[derive(Serialize, Deserialize, Default, Clone)]
#[serde(default)]
struct OaGoogleExtra {
    #[serde(
        skip_serializing_if = "String::is_empty",
        deserialize_with = "de_null_default"
    )]
    thought_signature: String,
}

fn is_zero(n: &i64) -> bool {
    *n == 0
}

#[derive(Serialize)]
struct OaToolFunction<'a> {
    name: &'a str,
    description: &'a str,
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    parameters: &'a JsonObject,
}

#[derive(Serialize)]
struct OaTool<'a> {
    r#type: &'static str,
    function: OaToolFunction<'a>,
}

#[derive(Serialize)]
struct OaStreamOpts {
    include_usage: bool,
}

#[derive(Serialize)]
struct OaReq<'a> {
    model: &'a str,
    messages: Vec<OaMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<OaTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "is_zero")]
    max_tokens: i64,
    #[serde(skip_serializing_if = "is_zero")]
    max_completion_tokens: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stop: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<TypeOnly<'a>>,
    #[serde(skip_serializing_if = "str::is_empty")]
    reasoning_effort: &'a str,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<OaStreamOpts>,
}

fn encode_chat_tool_choice(tc: &ToolChoice) -> Value {
    match tc {
        ToolChoice::Auto => Value::String("auto".into()),
        ToolChoice::Any => Value::String("required".into()),
        ToolChoice::None => Value::String("none".into()),
        ToolChoice::Tool(name) => json!({ "type": "function", "function": { "name": name } }),
    }
}

fn to_openai_messages(system: String, msgs: &[Message]) -> Vec<OaMessage> {
    let mut out = Vec::with_capacity(msgs.len() + 1);
    if !system.is_empty() {
        out.push(OaMessage {
            role: "system",
            content: Some(Value::String(system)),
            ..Default::default()
        });
    }
    for m in msgs {
        if m.role == ROLE_ASSISTANT {
            let mut om = OaMessage {
                role: "assistant",
                ..Default::default()
            };
            let mut content = String::new();
            for b in m.blocks() {
                match b.r#type.as_str() {
                    BLOCK_TEXT => content.push_str(&b.text),
                    BLOCK_THINKING => om.reasoning_content.push_str(&b.thinking),
                    BLOCK_TOOL_USE => {
                        let args = b.input.as_deref().map_or("", |r| r.get());
                        om.tool_calls.push(OaToolCall {
                            id: b.id.clone(),
                            r#type: "function".into(),
                            index: 0,
                            function: OaFunction {
                                name: b.name.clone(),
                                arguments: if args.is_empty() {
                                    "{}".into()
                                } else {
                                    args.to_owned()
                                },
                            },
                            extra_content: (!b.thought_signature.is_empty()).then(|| {
                                OaExtraContent {
                                    google: Some(OaGoogleExtra {
                                        thought_signature: b.thought_signature.clone(),
                                    }),
                                }
                            }),
                        });
                    }
                    _ => {}
                }
            }
            if !content.is_empty() {
                om.content = Some(Value::String(content));
            } else if om.tool_calls.is_empty() {
                om.content = Some(Value::String("…".into()));
            }
            out.push(om);
        } else if m.role == ROLE_USER {
            let mut text = String::new();
            let mut parts: Vec<Value> = Vec::new();
            let mut has_image = false;
            let mut deferred_tool_images: Vec<Value> = Vec::new();
            for b in m.blocks() {
                match b.r#type.as_str() {
                    BLOCK_TEXT => {
                        if has_image {
                            if !b.text.is_empty() {
                                parts.push(json!({ "type": "text", "text": b.text }));
                            }
                        } else {
                            text.push_str(&b.text);
                        }
                    }
                    BLOCK_IMAGE => {
                        if let Some(src) = &b.source
                            && let Some(url) = image_source_to_url(src)
                        {
                            if !has_image {
                                has_image = true;
                                if !text.is_empty() {
                                    parts.push(json!({
                                        "type": "text",
                                        "text": std::mem::take(&mut text),
                                    }));
                                }
                            }
                            parts.push(json!({
                                "type": "image_url",
                                "image_url": { "url": url },
                            }));
                        }
                    }
                    BLOCK_TOOL_RESULT => {
                        let mut tr_text = String::new();
                        let mut tr_has_image = false;
                        for child in &b.content {
                            match child.r#type.as_str() {
                                BLOCK_TEXT => tr_text.push_str(&child.text),
                                BLOCK_IMAGE => {
                                    if let Some(src) = &child.source
                                        && let Some(url) = image_source_to_url(src)
                                    {
                                        tr_has_image = true;
                                        deferred_tool_images.push(json!({
                                            "type": "image_url",
                                            "image_url": { "url": url },
                                        }));
                                    }
                                }
                                _ => {}
                            }
                        }
                        if tr_text.is_empty() && tr_has_image {
                            tr_text.push_str("(see attached image)");
                        }
                        out.push(OaMessage {
                            role: "tool",
                            tool_call_id: b.tool_use_id.clone(),
                            content: Some(Value::String(tr_text)),
                            ..Default::default()
                        });
                    }
                    _ => {}
                }
            }
            if !deferred_tool_images.is_empty() {
                if !has_image && !text.is_empty() {
                    parts.push(json!({
                        "type": "text",
                        "text": std::mem::take(&mut text),
                    }));
                }
                has_image = true;
                parts.extend(deferred_tool_images);
            }
            if has_image {
                if !text.is_empty() {
                    parts.push(json!({ "type": "text", "text": text }));
                }
                if !parts.is_empty() {
                    out.push(OaMessage {
                        role: "user",
                        content: Some(Value::Array(parts)),
                        ..Default::default()
                    });
                }
            } else if !text.is_empty() {
                out.push(OaMessage {
                    role: "user",
                    content: Some(Value::String(text)),
                    ..Default::default()
                });
            }
        }
    }
    out
}

const REASONING_ELIDED_PLACEHOLDER: &str = "(reasoning elided by context compaction)";

fn sanitize_openai_messages(mut msgs: Vec<OaMessage>, thinking: bool) -> Vec<OaMessage> {
    let responded: HashSet<String> = msgs
        .iter()
        .filter(|m| m.role == "tool" && !m.tool_call_id.is_empty())
        .map(|m| m.tool_call_id.clone())
        .collect();
    for m in &mut msgs {
        if m.role != "assistant" || m.tool_calls.is_empty() {
            continue;
        }
        m.tool_calls.retain(|tc| responded.contains(&tc.id));
        if thinking && !m.tool_calls.is_empty() && m.reasoning_content.is_empty() {
            m.reasoning_content = REASONING_ELIDED_PLACEHOLDER.into();
        }
        if m.content.is_none() && m.tool_calls.is_empty() {
            m.content = Some(Value::String("…".into()));
        }
    }
    let surviving: HashSet<String> = msgs
        .iter()
        .filter(|m| m.role == "assistant")
        .flat_map(|m| m.tool_calls.iter().map(|tc| tc.id.clone()))
        .collect();
    msgs.retain(|m| {
        !(m.role == "tool" && !m.tool_call_id.is_empty() && !surviving.contains(&m.tool_call_id))
    });
    msgs
}

pub(crate) fn flatten_text(blocks: &[ContentBlock]) -> String {
    blocks
        .iter()
        .filter(|b| b.r#type == BLOCK_TEXT)
        .map(|b| b.text.as_str())
        .collect()
}

fn build_body(core: &Core, req: &CompletionRequest, stream: bool) -> Result<Bytes, Error> {
    let thinking_type = if req.thinking.is_empty() {
        core.cfg.thinking_type.as_str()
    } else if req.thinking == "disabled" && core.cfg.thinking_type.is_empty() {
        // Standard OpenAI Chat Completions rejects an unknown top-level `thinking` field.
        // Only emit `thinking: {"type":"disabled"}` when the provider explicitly configures
        // a `thinking_type` dialect (e.g. DeepSeek / GLM / Kimi).
        ""
    } else {
        req.thinking.as_str()
    };
    let effort = if req.thinking == "disabled" || thinking_type == "disabled" {
        ""
    } else if req.reasoning_effort.is_empty() {
        core.cfg.reasoning_effort.as_str()
    } else {
        req.reasoning_effort.as_str()
    };
    let thinking = (!thinking_type.is_empty() && thinking_type != "disabled") || !effort.is_empty();
    let msgs = sanitize_openai_messages(
        to_openai_messages(join_system(&req.system), &req.messages),
        thinking,
    );
    let completion = core.cfg.max_tokens_field == MAX_TOKENS_FIELD_COMPLETION;
    let tools: Vec<OaTool<'_>> = req
        .tools
        .iter()
        .map(|t| OaTool {
            r#type: "function",
            function: OaToolFunction {
                name: &t.name,
                description: &t.description,
                parameters: &t.input_schema,
            },
        })
        .collect();
    let tool_choice = (!tools.is_empty())
        .then_some(req.tool_choice.as_ref())
        .flatten()
        .map(encode_chat_tool_choice);
    let body = OaReq {
        model: &core.cfg.model,
        messages: msgs,
        tools,
        tool_choice,
        max_tokens: if completion { 0 } else { req.max_tokens },
        max_completion_tokens: if completion { req.max_tokens } else { 0 },
        temperature: req.temperature,
        top_p: req.top_p,
        stop: &req.stop,
        thinking: (!thinking_type.is_empty()).then_some(TypeOnly {
            r#type: thinking_type,
        }),
        reasoning_effort: effort,
        stream,
        stream_options: stream.then_some(OaStreamOpts {
            include_usage: true,
        }),
    };
    serde_json::to_vec(&body)
        .map(Bytes::from)
        .map_err(|e| Box::new(e) as Error)
}

fn is_empty_response_retryable(stop_reason: &str) -> bool {
    stop_reason == "end_turn" || stop_reason.is_empty()
}

fn build_headers(req: &CompletionRequest, key: &ResolvedKey, accept: &str) -> HeaderMap {
    let mut h = req.extra_headers.clone();
    h.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if let Ok(v) = HeaderValue::from_str(&format!("Bearer {}", key.token)) {
        h.insert(AUTHORIZATION, v);
    }
    if let Ok(v) = HeaderValue::from_str(accept) {
        h.insert(ACCEPT, v);
    }
    h
}

impl Provider for OpenAiProvider {
    fn stream(&self, ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        let (core, ctx) = (Arc::clone(&self.0), ctx.clone());
        Box::pin(async_stream::stream! {
            let body = match build_body(&core, &req, true) {
                Ok(b) => b,
                Err(e) => { yield Err(e); return; }
            };
            let url = format!("{}/chat/completions", core.cfg.base_url.trim_end_matches('/'));
            let mut attempt: i64 = 0;
            loop {
                let build = |key: &ResolvedKey| Ok(BuiltRequest {
                    url: url.clone(),
                    headers: build_headers(&req, key, "text/event-stream"),
                    body: body.clone(),
                    sent_cc_version: None,
                });
                let (resp, _) = match do_stream(&ctx, &core, FORMAT_OPENAI, &req.session_id, build, "openai").await {
                    Ok(r) => r,
                    Err(e) => { yield Err(e); return; }
                };
                let mut scan = SseScanner::new(resp.body);
                let mut started = HashMap::new();
                let mut stop_reason = String::new();
                let mut usage = Usage::default();
                let mut emitted = false;
                loop {
                    let frame = match scan.next().await {
                        Ok(Some(f)) => f,
                        Ok(None) => break,
                        Err(e) => { yield Err(e); return; }
                    };
                    let data = frame.data.trim();
                    if data.is_empty() {
                        continue;
                    }
                    if data == "[DONE]" {
                        break;
                    }
                    let parsed = match parse_frame(data, &mut started) {
                        Ok(p) => p,
                        Err(e) => {
                            yield Err(e);
                            return;
                        }
                    };
                    if !parsed.stop_reason.is_empty() {
                        stop_reason = parsed.stop_reason;
                    }
                    if let Some(u) = parsed.usage {
                        usage = u;
                    }
                    for ev in parsed.events {
                        emitted = true;
                        yield Ok(ev);
                    }
                }
                drop(scan);
                if !emitted && is_empty_response_retryable(&stop_reason) && attempt < core.cfg.empty_retries() {
                    if !backoff_sleep(&ctx, core.cfg.empty_retry_delay(attempt)).await {
                        yield Err(ctx.err_boxed());
                        return;
                    }
                    attempt += 1;
                    continue;
                }
                yield Ok(StreamEvent { stop_reason, usage, ..StreamEvent::of(se::MESSAGE_DELTA) });
                yield Ok(StreamEvent::of(se::MESSAGE_STOP));
                return;
            }
        })
    }

    fn complete<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, Result<Completion, Error>> {
        Box::pin(async move {
            let core = &self.0;
            let body = build_body(core, &req, false)?;
            let url = format!(
                "{}/chat/completions",
                core.cfg.base_url.trim_end_matches('/')
            );
            let mut attempt: i64 = 0;
            loop {
                let build = |key: &ResolvedKey| {
                    Ok(BuiltRequest {
                        url: url.clone(),
                        headers: build_headers(&req, key, "application/json"),
                        body: body.clone(),
                        sent_cc_version: None,
                    })
                };
                let (mut resp, _) =
                    do_stream(ctx, core, FORMAT_OPENAI, &req.session_id, build, "openai").await?;
                let (raw, err) = resp.read_all().await;
                drop(resp);
                if let Some(e) = err {
                    return Err(e);
                }
                let c = parse_response(&raw)?;
                if c.message.blocks().is_empty()
                    && is_empty_response_retryable(&c.stop_reason)
                    && attempt < core.cfg.empty_retries()
                {
                    if !backoff_sleep(ctx, core.cfg.empty_retry_delay(attempt)).await {
                        return Err(ctx.err_boxed());
                    }
                    attempt += 1;
                    continue;
                }
                return Ok(c);
            }
        })
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ChoiceMessage {
    #[serde(deserialize_with = "de_null_default")]
    content: String,
    #[serde(deserialize_with = "de_null_default")]
    reasoning_content: String,
    #[serde(deserialize_with = "de_null_default")]
    reasoning: String,
    #[serde(deserialize_with = "de_null_default")]
    reasoning_text: String,
    #[serde(deserialize_with = "de_null_default")]
    refusal: String,
    #[serde(deserialize_with = "de_null_default")]
    tool_calls: Vec<OaToolCall>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Choice {
    #[serde(deserialize_with = "de_null_default")]
    message: ChoiceMessage,
    #[serde(deserialize_with = "de_null_default")]
    finish_reason: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ChunkChoice {
    #[serde(deserialize_with = "de_null_default")]
    delta: ChoiceMessage,
    #[serde(deserialize_with = "de_null_default")]
    finish_reason: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct PromptDetails {
    cached_tokens: i64,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct OaUsage {
    prompt_tokens: i64,
    completion_tokens: i64,
    #[serde(deserialize_with = "de_null_default")]
    prompt_tokens_details: PromptDetails,
}

impl OaUsage {
    fn norm(&self) -> Usage {
        Usage {
            input_tokens: self.prompt_tokens,
            output_tokens: self.completion_tokens,
            cache_read_tokens: self.prompt_tokens_details.cached_tokens,
            cache_write_tokens: 0,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct OaError {
    #[serde(deserialize_with = "de_null_default")]
    message: String,
    code: Option<Value>,
}

impl OaError {
    fn format(&self) -> String {
        let code = self.code.as_ref().and_then(|v| match v {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        });
        match (code, !self.message.is_empty()) {
            (Some(c), true) => format!("({c}) {}", self.message),
            (None, true) => self.message.clone(),
            (Some(c), false) => c,
            (None, false) => "stream error".to_owned(),
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct OaResponse {
    #[serde(deserialize_with = "de_null_default")]
    choices: Vec<Choice>,
    usage: Option<OaUsage>,
    error: Option<OaError>,
}

fn pick_reasoning(fields: [&str; 3]) -> &str {
    fields.into_iter().find(|f| !f.is_empty()).unwrap_or("")
}

fn thought_signature(tc: &OaToolCall) -> &str {
    tc.extra_content
        .as_ref()
        .and_then(|e| e.google.as_ref())
        .map_or("", |g| g.thought_signature.as_str())
}

fn parse_response(raw: &[u8]) -> Result<Completion, Error> {
    let r: OaResponse = serde_json::from_slice(raw).map_err(|e| {
        wrap(
            body_msg(format!("openai: decode response: {e} (body: "), raw),
            Box::new(e),
        )
    })?;
    if let Some(e) = r.error {
        return Err(errorf(format!("openai: {}", e.format())));
    }
    let usage = r.usage.as_ref().map(OaUsage::norm).unwrap_or_default();
    let Some(ch) = r.choices.into_iter().next() else {
        let msg = body_msg("openai: empty response (no choices; body: ".to_owned(), raw);
        return Err(errorf(msg));
    };
    let m = ch.message;
    let mut blocks = Vec::new();
    let think = pick_reasoning([&m.reasoning_content, &m.reasoning, &m.reasoning_text]);
    if !think.is_empty() {
        blocks.push(ContentBlock {
            r#type: BLOCK_THINKING.into(),
            thinking: think.to_owned(),
            ..Default::default()
        });
    }
    if !m.content.is_empty() {
        blocks.push(text_block(m.content));
    } else if !m.refusal.is_empty() {
        blocks.push(text_block(m.refusal));
    }
    for tc in &m.tool_calls {
        blocks.push(ContentBlock {
            r#type: BLOCK_TOOL_USE.into(),
            id: tc.id.clone(),
            name: tc.function.name.clone(),
            input: Some(raw_json_or_empty(&tc.function.arguments)),
            thought_signature: thought_signature(tc).to_owned(),
            ..Default::default()
        });
    }
    Ok(Completion {
        message: Message {
            role: ROLE_ASSISTANT.into(),
            content: (!blocks.is_empty()).then_some(blocks),
        },
        stop_reason: map_finish(&ch.finish_reason),
        usage,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ChunkFrame {
    #[serde(deserialize_with = "de_null_default")]
    choices: Vec<ChunkChoice>,
    usage: Option<OaUsage>,
    error: Option<OaError>,
}

struct ParsedFrame {
    events: Vec<StreamEvent>,
    stop_reason: String,
    usage: Option<Usage>,
}

fn parse_frame(data: &str, started: &mut HashMap<i64, bool>) -> Result<ParsedFrame, Error> {
    let mut out = ParsedFrame {
        events: Vec::new(),
        stop_reason: String::new(),
        usage: None,
    };
    let Ok(f) = serde_json::from_str::<ChunkFrame>(data) else {
        return Ok(out);
    };
    if let Some(err) = f.error {
        return Err(errorf(format!("openai: {}", err.format())));
    }
    out.usage = f.usage.as_ref().map(OaUsage::norm);
    let Some(ch) = f.choices.into_iter().next() else {
        return Ok(out);
    };
    let d = ch.delta;
    let think = pick_reasoning([&d.reasoning_content, &d.reasoning, &d.reasoning_text]);
    if !think.is_empty() {
        out.events
            .push(StreamEvent::text(se::THINKING_DELTA, think));
    }
    if !d.content.is_empty() {
        out.events
            .push(StreamEvent::text(se::TEXT_DELTA, d.content));
    }
    if !d.refusal.is_empty() {
        out.events
            .push(StreamEvent::text(se::TEXT_DELTA, d.refusal));
    }
    for tc in &d.tool_calls {
        if !started.get(&tc.index).copied().unwrap_or(false)
            && (!tc.id.is_empty() || !tc.function.name.is_empty())
        {
            started.insert(tc.index, true);
            out.events.push(StreamEvent {
                tool_id: tc.id.clone(),
                tool_name: tc.function.name.clone(),
                tool_index: tc.index,
                ..StreamEvent::of(se::TOOL_USE_START)
            });
        }
        if !tc.function.arguments.is_empty() {
            out.events.push(StreamEvent {
                tool_index: tc.index,
                ..StreamEvent::text(se::TOOL_INPUT_JSON, tc.function.arguments.clone())
            });
        }
        let sig = thought_signature(tc);
        if !sig.is_empty() {
            out.events.push(StreamEvent {
                tool_index: tc.index,
                ..StreamEvent::text(se::TOOL_USE_SIGNATURE, sig)
            });
        }
    }
    if !ch.finish_reason.is_empty() {
        out.stop_reason = map_finish(&ch.finish_reason);
    }
    Ok(out)
}

fn map_finish(r: &str) -> String {
    match r {
        "tool_calls" => "tool_use",
        "stop" => "end_turn",
        "length" => "max_tokens",
        other => other,
    }
    .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{tool_result_text, user_text};

    fn tool_use(id: &str) -> ContentBlock {
        ContentBlock {
            r#type: BLOCK_TOOL_USE.into(),
            id: id.into(),
            name: "Bash".into(),
            input: Some(raw_json_or_empty("{\"command\":\"ls\"}")),
            ..Default::default()
        }
    }

    #[test]
    fn threads_tool_results() {
        let msgs = vec![
            user_text("hi"),
            Message::new(ROLE_ASSISTANT, vec![text_block("calling"), tool_use("c1")]),
            Message::new(ROLE_USER, vec![tool_result_text("c1", "file.txt", false)]),
        ];
        let oa = to_openai_messages("sys".into(), &msgs);
        let roles: Vec<&str> = oa.iter().map(|m| m.role).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool"]);
        assert_eq!(oa[3].tool_call_id, "c1");
    }

    #[test]
    fn sanitize_drops_unanswered_and_fills_reasoning() {
        let msgs = vec![
            Message::new(ROLE_ASSISTANT, vec![tool_use("a"), tool_use("b")]),
            Message::new(
                ROLE_USER,
                vec![
                    tool_result_text("a", "ok", false),
                    tool_result_text("zz", "orphan", false),
                ],
            ),
        ];
        let oa = sanitize_openai_messages(to_openai_messages(String::new(), &msgs), true);
        assert_eq!(oa[0].tool_calls.len(), 1);
        assert_eq!(oa[0].reasoning_content, REASONING_ELIDED_PLACEHOLDER);
        assert_eq!(oa.len(), 2, "orphan tool message dropped");
    }

    #[test]
    fn frames_and_finish() {
        let mut started = HashMap::new();
        let f = parse_frame(
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"Read","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
            &mut started,
        )
        .unwrap();
        assert_eq!(f.events.len(), 2);
        assert_eq!(f.stop_reason, "tool_use");
        assert!(
            parse_frame("garbage", &mut started)
                .unwrap()
                .events
                .is_empty()
        );
        assert!(
            parse_frame(
                r#"{"error":{"message":"upstream down","code":502}}"#,
                &mut started
            )
            .is_err()
        );
        assert_eq!(map_finish("weird"), "weird");
    }

    #[test]
    fn parallel_tool_results_with_image_keep_tool_run_contiguous() {
        let img = crate::types::image_block(json!({
            "type": "base64",
            "media_type": "image/png",
            "data": "QQ=="
        }));
        let msgs = vec![
            Message::new(ROLE_ASSISTANT, vec![tool_use("c1"), tool_use("c2")]),
            Message::new(
                ROLE_USER,
                vec![
                    ContentBlock {
                        r#type: BLOCK_TOOL_RESULT.into(),
                        tool_use_id: "c1".into(),
                        content: vec![img],
                        ..Default::default()
                    },
                    tool_result_text("c2", "ok", false),
                ],
            ),
        ];
        let oa = to_openai_messages(String::new(), &msgs);
        assert_eq!(oa.len(), 4);
        assert_eq!(oa[0].role, "assistant");
        assert_eq!(oa[1].role, "tool");
        assert_eq!(oa[1].tool_call_id, "c1");
        assert_eq!(
            oa[1].content,
            Some(Value::String("(see attached image)".into()))
        );
        assert_eq!(oa[2].role, "tool");
        assert_eq!(oa[2].tool_call_id, "c2");
        assert_eq!(oa[3].role, "user");
    }
}
