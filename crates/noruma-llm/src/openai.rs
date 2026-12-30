//! OpenAI Chat Completions API provider adapter.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bytes::Bytes;
use futures::future::BoxFuture;
use http::HeaderMap;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::anthropic::body_msg;
use crate::boundary::paired_for_wire;
use crate::context::{BoxStream, Ctx};
use crate::credentials::ResolvedKey;
use crate::error::{LlmError, Result};
use crate::provider::{Completion, Core, Provider, ProviderConfig, RequestThinking, join_system};
use crate::responses_common::image_source_to_url;
use crate::retry::{BuiltRequest, backoff_sleep, do_stream};
use crate::sse::SseScanner;
use crate::thinking::{
    DisablePolicy, OpenAiChatDialect, ResolvedThinking, ThinkingLevel, ThinkingTagSplitter,
};
use crate::types::synth_tool_call_id;
use crate::types::{
    CompletionRequest, ContentBlock, JsonObject, MaxTokensField, Message, ProviderFormat, Role,
    StreamEvent, ToolChoice, Usage, de_null_default, raw_json_or_empty,
};

pub(crate) struct OpenAiProvider(Arc<Core>);

impl OpenAiProvider {
    pub(crate) fn new(core: Core) -> Self {
        Self(Arc::new(core))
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
    #[serde(
        skip_serializing_if = "is_zero_usize",
        deserialize_with = "de_null_default"
    )]
    index: usize,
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

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero_usize(n: &usize) -> bool {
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
struct OaThinking<'a> {
    r#type: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    effort: Option<&'a str>,
}

#[derive(Serialize)]
struct OaReq<'a> {
    model: &'a str,
    messages: Vec<OaMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<OaTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stop: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<OaThinking<'a>>,
    #[serde(skip_serializing_if = "str::is_empty")]
    reasoning_effort: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    enable_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<Value>,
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
        if m.role.is_assistant() {
            let mut om = OaMessage {
                role: "assistant",
                ..Default::default()
            };
            let mut content = String::new();
            for b in m.blocks() {
                match b {
                    ContentBlock::Text { text } => content.push_str(text),
                    ContentBlock::Thinking { thinking, .. } => {
                        om.reasoning_content.push_str(thinking);
                    }
                    ContentBlock::ToolUse {
                        id,
                        name,
                        input,
                        thought_signature,
                    } => {
                        let args = input.as_deref().map_or("", |r| r.get());
                        om.tool_calls.push(OaToolCall {
                            id: id.clone(),
                            r#type: "function".into(),
                            index: 0,
                            function: OaFunction {
                                name: name.clone(),
                                arguments: if args.is_empty() {
                                    "{}".into()
                                } else {
                                    args.to_owned()
                                },
                            },
                            extra_content: (!thought_signature.is_empty()).then(|| {
                                OaExtraContent {
                                    google: Some(OaGoogleExtra {
                                        thought_signature: thought_signature.clone(),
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
        } else if m.role.is_user() {
            let mut text = String::new();
            let mut parts: Vec<Value> = Vec::new();
            let mut has_image = false;
            let mut deferred_tool_images: Vec<Value> = Vec::new();
            for b in m.blocks() {
                match b {
                    ContentBlock::Text { text: t } => {
                        if has_image {
                            if !t.is_empty() {
                                parts.push(json!({ "type": "text", "text": t }));
                            }
                        } else {
                            text.push_str(t);
                        }
                    }
                    ContentBlock::Image { source } => {
                        if let Some(url) = image_source_to_url(source) {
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
                    ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        ..
                    } => {
                        let mut tr_text = String::new();
                        let mut tr_has_image = false;
                        for child in content {
                            match child {
                                ContentBlock::Text { text: t } => tr_text.push_str(t),
                                ContentBlock::Image { source } => {
                                    if let Some(url) = image_source_to_url(source) {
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
                            tool_call_id: tool_use_id.clone(),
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
        !(m.role == "tool" && (m.tool_call_id.is_empty() || !surviving.contains(&m.tool_call_id)))
    });
    msgs
}

pub(crate) fn flatten_text(blocks: &[ContentBlock]) -> String {
    let cap: usize = blocks
        .iter()
        .filter_map(ContentBlock::as_text)
        .map(str::len)
        .sum();
    let mut out = String::with_capacity(cap);
    for t in blocks.iter().filter_map(ContentBlock::as_text) {
        out.push_str(t);
    }
    out
}

fn build_body(core: &Core, req: &CompletionRequest, stream: bool) -> Result<Bytes> {
    let RequestThinking {
        profile,
        unified_level,
        legacy_effort,
    } = core.cfg.request_thinking(req)?;
    let req_thinking = req.thinking.as_deref().unwrap_or("");
    let cfg_thinking = core.cfg.thinking_type_str();

    let mut thinking_type: Option<String> = None;
    let mut thinking_effort_in_obj: Option<String> = None;
    let mut effort_owned = String::new();
    let mut enable_thinking: Option<bool> = None;
    let mut chat_template_kwargs: Option<Value> = None;
    let mut reasoning_obj: Option<Value> = None;
    let mut thinking_active = false;

    let effective_unified = unified_level.or_else(|| {
        if req_thinking.is_empty() && cfg_thinking.is_empty() {
            legacy_effort.and_then(|s| s.parse::<ThinkingLevel>().ok())
        } else {
            None
        }
    });

    if let Some(level) = effective_unified {
        match profile.resolve(level) {
            ResolvedThinking::Unsupported => {}
            ResolvedThinking::Off(policy) => match policy {
                DisablePolicy::NoneEffort => {
                    effort_owned = "none".to_owned();
                }
                DisablePolicy::ThinkingDisabled => {
                    thinking_type = Some("disabled".to_owned());
                }
                DisablePolicy::QwenDisable => {
                    enable_thinking = Some(false);
                }
                DisablePolicy::QwenChatTemplateDisable => {
                    chat_template_kwargs = Some(json!({ "enable_thinking": false }));
                }
                DisablePolicy::OpenRouterDisabled => {
                    reasoning_obj = Some(json!({ "enabled": false }));
                }
                _ => {}
            },
            ResolvedThinking::Enabled { level: clamped, .. } => {
                let wire = profile.wire_effort(clamped);
                thinking_active = wire != "none";
                match profile.openai_dialect {
                    OpenAiChatDialect::Standard => {
                        effort_owned = wire.to_owned();
                    }
                    OpenAiChatDialect::Zai => {
                        thinking_type = Some(
                            if wire == "none" {
                                "disabled"
                            } else {
                                "enabled"
                            }
                            .to_owned(),
                        );
                    }
                    OpenAiChatDialect::ZaiEffort => {
                        if wire == "none" {
                            thinking_type = Some("disabled".to_owned());
                        } else {
                            thinking_type = Some("enabled".to_owned());
                            effort_owned = wire.to_owned();
                        }
                    }
                    OpenAiChatDialect::Kimi => {
                        if wire == "none" {
                            thinking_type = Some("disabled".to_owned());
                        } else {
                            thinking_type = Some("enabled".to_owned());
                            thinking_effort_in_obj = Some(wire.to_owned());
                        }
                    }
                    OpenAiChatDialect::Qwen => {
                        enable_thinking = Some(true);
                    }
                    OpenAiChatDialect::QwenChatTemplate => {
                        chat_template_kwargs = Some(json!({
                            "enable_thinking": true,
                            "reasoning_effort": wire,
                        }));
                    }
                    OpenAiChatDialect::OpenRouter => {
                        reasoning_obj = Some(json!({ "effort": wire }));
                    }
                }
            }
        }
    } else {
        let raw_thinking_type = if req_thinking.is_empty() {
            cfg_thinking
        } else if req_thinking == "disabled" && cfg_thinking.is_empty() {
            ""
        } else {
            req_thinking
        };
        if !raw_thinking_type.is_empty() {
            thinking_type = Some(raw_thinking_type.to_owned());
        }
        if req_thinking != "disabled"
            && raw_thinking_type != "disabled"
            && let Some(e) = legacy_effort
        {
            effort_owned = e.to_owned();
        }
        thinking_active = (!raw_thinking_type.is_empty() && raw_thinking_type != "disabled")
            || !effort_owned.is_empty();
    }

    let wire_msgs = paired_for_wire(&req.messages);
    let msgs = sanitize_openai_messages(
        to_openai_messages(join_system(&req.system), &wire_msgs),
        thinking_active,
    );
    let completion_cap = core.cfg.max_tokens_field == MaxTokensField::MaxCompletionTokens;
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
    let allow_sampling = profile.supports_sampling_params;
    let body = OaReq {
        model: core.cfg.model_for(req),
        messages: msgs,
        tools,
        tool_choice,
        max_tokens: (!completion_cap).then_some(req.max_tokens).flatten(),
        max_completion_tokens: completion_cap.then_some(req.max_tokens).flatten(),
        temperature: allow_sampling.then_some(req.temperature).flatten(),
        top_p: allow_sampling.then_some(req.top_p).flatten(),
        stop: &req.stop,
        thinking: thinking_type.as_deref().map(|t| OaThinking {
            r#type: t,
            effort: thinking_effort_in_obj.as_deref(),
        }),
        reasoning_effort: &effort_owned,
        enable_thinking,
        chat_template_kwargs,
        reasoning: reasoning_obj,
        stream,
        stream_options: stream.then_some(OaStreamOpts {
            include_usage: true,
        }),
    };
    Ok(Bytes::from(serde_json::to_vec(&body)?))
}

fn is_empty_response_retryable(stop_reason: &str) -> bool {
    stop_reason == "end_turn" || stop_reason.is_empty()
}

/// Logs that a response held nothing and waits before the call is made again; `false` when
/// `ctx` ends first.
pub(crate) async fn wait_after_empty(
    ctx: &Ctx,
    cfg: &ProviderConfig,
    provider: &str,
    stop_reason: &str,
    attempt: u32,
) -> bool {
    let delay = cfg.empty_retry_delay(attempt);
    tracing::warn!(
        provider,
        model = %cfg.model,
        stop_reason,
        wait_ms = delay.as_millis() as u64,
        attempt = attempt + 1,
        max_retries = cfg.resolved_empty_retries(),
        reason = "empty response",
        "[llm] waiting before a retry"
    );
    backoff_sleep(ctx, delay).await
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
            let url = format!("{}/chat/completions", core.cfg.base_url_str().trim_end_matches('/'));
            let session_id = req.session_id.as_deref().unwrap_or("");
            let mut attempt: u32 = 0;
            loop {
                let build = |key: &ResolvedKey| Ok(BuiltRequest {
                    url: url.clone(),
                    headers: build_headers(&req, key, "text/event-stream"),
                    body: body.clone(),
                    sent_cc_version: None,
                });
                let (resp, _) = match do_stream(&ctx, &core, ProviderFormat::OpenAi, session_id, build, "openai").await {
                    Ok(r) => r,
                    Err(e) => { yield Err(e); return; }
                };
                let mut scan = SseScanner::new(resp.body);
                let mut calls = ToolCalls::default();
                let mut done = false;
                let mut stop_reason = String::new();
                let mut usage = Usage::default();
                let mut emitted = false;
                let mut tag_splitter = ThinkingTagSplitter::new();
                let mut saw_structured_thinking = false;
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
                        done = true;
                        break;
                    }
                    let parsed = match parse_frame(data, &mut calls) {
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
                        match ev {
                            StreamEvent::ThinkingDelta(_) => {
                                saw_structured_thinking = true;
                                emitted = true;
                                yield Ok(ev);
                            }
                            StreamEvent::TextDelta(txt) if !saw_structured_thinking => {
                                for split_ev in tag_splitter.feed(&txt) {
                                    emitted = true;
                                    yield Ok(split_ev);
                                }
                            }
                            other => {
                                emitted = true;
                                yield Ok(other);
                            }
                        }
                    }
                }
                for tail_ev in tag_splitter.finish() {
                    emitted = true;
                    yield Ok(tail_ev);
                }
                drop(scan);
                if !emitted && is_empty_response_retryable(&stop_reason) && attempt < core.cfg.resolved_empty_retries() {
                    if !wait_after_empty(&ctx, &core.cfg, "openai", &stop_reason, attempt).await {
                        yield Err(ctx.into_error());
                        return;
                    }
                    attempt += 1;
                    continue;
                }
                if !done && stop_reason.is_empty() {
                    yield Err(LlmError::unexpected_eof("openai"));
                    return;
                }
                yield Ok(StreamEvent::MessageDelta {
                    stop_reason: (!stop_reason.is_empty()).then_some(stop_reason),
                    usage,
                });
                yield Ok(StreamEvent::MessageStop);
                return;
            }
        })
    }

    fn complete<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, Result<Completion>> {
        Box::pin(async move {
            let core = &self.0;
            let body = build_body(core, &req, false)?;
            let url = format!(
                "{}/chat/completions",
                core.cfg.base_url_str().trim_end_matches('/')
            );
            let session_id = req.session_id.as_deref().unwrap_or("");
            let mut attempt: u32 = 0;
            loop {
                let build = |key: &ResolvedKey| {
                    Ok(BuiltRequest {
                        url: url.clone(),
                        headers: build_headers(&req, key, "application/json"),
                        body: body.clone(),
                        sent_cc_version: None,
                    })
                };
                let (mut resp, _) = do_stream(
                    ctx,
                    core,
                    ProviderFormat::OpenAi,
                    session_id,
                    build,
                    "openai",
                )
                .await?;
                let raw = resp.read_all().await?;
                drop(resp);
                let c = parse_response(&raw)?;
                if c.message.blocks().is_empty()
                    && is_empty_response_retryable(&c.stop_reason)
                    && attempt < core.cfg.resolved_empty_retries()
                {
                    if !wait_after_empty(ctx, &core.cfg, "openai", &c.stop_reason, attempt).await {
                        return Err(ctx.into_error());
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
    #[serde(deserialize_with = "de_null_default")]
    cached_tokens: u64,
    #[serde(deserialize_with = "de_null_default")]
    cache_write_tokens: u64,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct OaUsage {
    #[serde(deserialize_with = "de_null_default")]
    prompt_tokens: u64,
    #[serde(deserialize_with = "de_null_default")]
    completion_tokens: u64,
    #[serde(deserialize_with = "de_null_default")]
    prompt_tokens_details: PromptDetails,
}

impl OaUsage {
    fn norm(&self) -> Usage {
        Usage {
            input_tokens: self.prompt_tokens,
            output_tokens: self.completion_tokens,
            cache_read_tokens: self.prompt_tokens_details.cached_tokens,
            cache_write_tokens: self.prompt_tokens_details.cache_write_tokens,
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

fn parse_response(raw: &[u8]) -> Result<Completion> {
    let r: OaResponse = serde_json::from_slice(raw).map_err(|e| {
        let msg = body_msg(&format!("openai: decode response: {e} (body: "), raw);
        LlmError::Json(e).with_context(msg)
    })?;
    if let Some(e) = r.error {
        return Err(LlmError::provider("openai", e.format()));
    }
    let usage = r.usage.as_ref().map(OaUsage::norm).unwrap_or_default();
    let Some(ch) = r.choices.into_iter().next() else {
        let msg = body_msg("openai: empty response (no choices; body: ", raw);
        return Err(LlmError::message(msg));
    };
    let stop_reason = map_finish(&ch.finish_reason)?;
    let m = ch.message;
    let mut blocks = Vec::new();
    let think = pick_reasoning([&m.reasoning_content, &m.reasoning, &m.reasoning_text]);
    if !think.is_empty() {
        blocks.push(ContentBlock::thinking(think, ""));
    }
    if !m.content.is_empty() {
        if think.is_empty() {
            let mut sp = ThinkingTagSplitter::new();
            let mut events = sp.feed(&m.content);
            events.extend(sp.finish());
            for ev in events {
                match ev {
                    StreamEvent::ThinkingDelta(t) if !t.is_empty() => {
                        blocks.push(ContentBlock::thinking(t, ""));
                    }
                    StreamEvent::TextDelta(t) if !t.is_empty() => {
                        blocks.push(ContentBlock::text(t));
                    }
                    _ => {}
                }
            }
        } else {
            blocks.push(ContentBlock::text(m.content));
        }
    } else if !m.refusal.is_empty() {
        blocks.push(ContentBlock::text(m.refusal));
    }
    for tc in &m.tool_calls {
        blocks.push(ContentBlock::ToolUse {
            id: if tc.id.is_empty() {
                synth_tool_call_id()
            } else {
                tc.id.clone()
            },
            name: tc.function.name.clone(),
            input: Some(raw_json_or_empty(&tc.function.arguments)),
            thought_signature: thought_signature(tc).to_owned(),
        });
    }
    Ok(Completion {
        message: Message::new(Role::Assistant, blocks),
        stop_reason,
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

/// The tool calls of one stream.
#[derive(Default)]
struct ToolCalls {
    /// The call an index of the wire stands for: its place in the answer, and its id.
    by_index: HashMap<usize, (usize, String)>,
    count: usize,
}

impl ToolCalls {
    /// The place of the call `tc` belongs to, and whether `tc` starts it. Some endpoints send
    /// every parallel call under index 0: another id with a name is another call.
    fn place(&mut self, tc: &OaToolCall) -> (usize, bool) {
        let named = !tc.function.name.is_empty();
        let starts = match self.by_index.get(&tc.index) {
            Some((_, id)) => named && !tc.id.is_empty() && tc.id != *id,
            None => named || !tc.id.is_empty(),
        };
        if starts {
            self.by_index.insert(tc.index, (self.count, tc.id.clone()));
            self.count += 1;
        }
        let place = self
            .by_index
            .get(&tc.index)
            .map_or(self.count.saturating_sub(1), |(place, _)| *place);
        (place, starts)
    }
}

fn parse_frame(data: &str, calls: &mut ToolCalls) -> Result<ParsedFrame> {
    let mut out = ParsedFrame {
        events: Vec::new(),
        stop_reason: String::new(),
        usage: None,
    };
    let Ok(f) = serde_json::from_str::<ChunkFrame>(data) else {
        return Ok(out);
    };
    if let Some(err) = f.error {
        return Err(LlmError::provider("openai", err.format()));
    }
    out.usage = f.usage.as_ref().map(OaUsage::norm);
    let Some(ch) = f.choices.into_iter().next() else {
        return Ok(out);
    };
    let d = ch.delta;
    let think = pick_reasoning([&d.reasoning_content, &d.reasoning, &d.reasoning_text]);
    if !think.is_empty() {
        out.events
            .push(StreamEvent::ThinkingDelta(think.to_owned()));
    }
    if !d.content.is_empty() {
        out.events.push(StreamEvent::TextDelta(d.content));
    }
    if !d.refusal.is_empty() {
        out.events.push(StreamEvent::TextDelta(d.refusal));
    }
    for tc in &d.tool_calls {
        let (index, starts) = calls.place(tc);
        if starts {
            out.events.push(StreamEvent::ToolUseStart {
                index,
                id: if tc.id.is_empty() {
                    synth_tool_call_id()
                } else {
                    tc.id.clone()
                },
                name: tc.function.name.clone(),
            });
        }
        if !tc.function.arguments.is_empty() {
            out.events.push(StreamEvent::ToolInputJson {
                index,
                partial_json: tc.function.arguments.clone(),
            });
        }
        let sig = thought_signature(tc);
        if !sig.is_empty() {
            out.events.push(StreamEvent::ToolUseSignature {
                index,
                signature: sig.to_owned(),
            });
        }
    }
    if !ch.finish_reason.is_empty() {
        out.stop_reason = map_finish(&ch.finish_reason)?;
    }
    Ok(out)
}

/// The normalized stop reason; an error when the endpoint broke the generation off (DeepSeek's
/// `insufficient_system_resource` and `aborted`, OpenRouter's `error`), since what arrived is no
/// answer.
fn map_finish(r: &str) -> Result<String> {
    Ok(match r {
        "tool_calls" => "tool_use",
        "stop" => "end_turn",
        "length" => "max_tokens",
        "insufficient_system_resource" | "aborted" | "error" => {
            return Err(LlmError::provider(
                "openai",
                format!("generation interrupted with finish_reason: {r}"),
            ));
        }
        other => other,
    }
    .to_owned())
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;
    use std::sync::Mutex;
    use std::time::Duration;

    use futures::StreamExt as _;

    use super::*;
    use crate::context::{HttpClient, Request, Response, RoundTripper};

    /// Answers every call with nothing in it.
    struct Empty(&'static str);

    impl RoundTripper for Empty {
        fn round_trip<'a>(
            &'a self,
            _ctx: &'a Ctx,
            _req: Request,
        ) -> BoxFuture<'a, Result<Response>> {
            let body = Bytes::from_static(self.0.as_bytes());
            Box::pin(async move {
                Ok(Response {
                    status: 200,
                    header: HeaderMap::new(),
                    body: futures::stream::once(async move { Ok(body) }).boxed(),
                })
            })
        }
    }

    /// Keeps the waits that [`wait_after_empty`] logs, one `name=value` list each.
    #[derive(Clone, Default)]
    struct Waits(Arc<Mutex<Vec<String>>>);

    impl tracing::Subscriber for Waits {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            if event.metadata().target() != "noruma_llm::openai" {
                return;
            }
            let mut line = String::new();
            event.record(
                &mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                    let _ = write!(line, "{field}={value:?} ");
                },
            );
            self.0.lock().unwrap().push(line);
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    #[tokio::test(start_paused = true)]
    async fn a_wait_after_an_empty_response_is_logged() {
        let waits = Waits::default();
        // While only one subscriber exists, tracing asks the thread that logs first whether an
        // event is wanted, which can be the one of another test. A second one avoids that.
        let _second = tracing::Dispatch::new(waits.clone());
        let _guard = tracing::subscriber::set_default(waits.clone());
        for (format, provider, whole, stream) in [
            (
                ProviderFormat::OpenAi,
                "openai",
                r#"{"choices":[{"message":{"content":""},"finish_reason":"stop"}]}"#,
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
            ),
            (
                ProviderFormat::Gemini,
                "gemini",
                r#"{"candidates":[{"content":{"parts":[]},"finishReason":"STOP"}]}"#,
                "data: {\"candidates\":[{\"content\":{\"parts\":[]},\"finishReason\":\"STOP\"}]}\n\n",
            ),
        ] {
            for (body, streams) in [(whole, false), (stream, true)] {
                let provider_of_empty = ProviderConfig {
                    format,
                    base_url: Some("http://llm.test".to_owned()),
                    api_key: Some("k".to_owned()),
                    model: "m".to_owned(),
                    http_client: Some(HttpClient::new(Arc::new(Empty(body)))),
                    empty_response_interval: Some(Duration::from_secs(3)),
                    ..ProviderConfig::default()
                }
                .build()
                .unwrap();
                let req = CompletionRequest {
                    messages: vec![Message::user_text("hi")],
                    ..Default::default()
                };
                let ctx = Ctx::background();
                if streams {
                    provider_of_empty.stream(&ctx, req).count().await;
                } else {
                    let _ = provider_of_empty.complete(&ctx, req).await;
                }
                let logged = std::mem::take(&mut *waits.0.lock().unwrap());
                assert_eq!(logged.len(), 2, "{provider} streams={streams}: {logged:?}");
                for field in [
                    &format!("provider=\"{provider}\""),
                    "model=m",
                    "stop_reason=\"end_turn\"",
                    "wait_ms=3000",
                    "attempt=1",
                    "max_retries=2",
                    "reason=\"empty response\"",
                ] {
                    assert!(logged[0].contains(field), "{field} in {}", logged[0]);
                }
            }
        }
    }

    fn tool_use(id: &str) -> ContentBlock {
        ContentBlock::tool_use(id, "Bash", Some(raw_json_or_empty("{\"command\":\"ls\"}")))
    }

    #[test]
    fn threads_tool_results() {
        let msgs = vec![
            Message::user_text("hi"),
            Message::new(
                Role::Assistant,
                vec![ContentBlock::text("calling"), tool_use("c1")],
            ),
            Message::new(
                Role::User,
                vec![ContentBlock::tool_result_text("c1", "file.txt", false)],
            ),
        ];
        let oa = to_openai_messages("sys".into(), &msgs);
        let roles: Vec<&str> = oa.iter().map(|m| m.role).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool"]);
        assert_eq!(oa[3].tool_call_id, "c1");
    }

    #[test]
    fn sanitize_drops_unanswered_and_fills_reasoning() {
        let msgs = vec![
            Message::new(Role::Assistant, vec![tool_use("a"), tool_use("b")]),
            Message::new(
                Role::User,
                vec![
                    ContentBlock::tool_result_text("a", "ok", false),
                    ContentBlock::tool_result_text("zz", "orphan", false),
                ],
            ),
        ];
        let oa = sanitize_openai_messages(to_openai_messages(String::new(), &msgs), true);
        assert_eq!(oa[0].tool_calls.len(), 1);
        assert_eq!(oa[0].reasoning_content, REASONING_ELIDED_PLACEHOLDER);
        assert_eq!(oa.len(), 2, "orphan tool message dropped");
    }

    #[test]
    fn summary_between_call_and_result_keeps_tool_message_adjacent() {
        let msgs = vec![
            Message::new(Role::Assistant, vec![tool_use("c1")]),
            Message::user_text("summary"),
            Message::new(
                Role::User,
                vec![ContentBlock::tool_result_text("c1", "ok", false)],
            ),
        ];
        let wire = crate::boundary::paired_for_wire(&msgs);
        let oa = sanitize_openai_messages(to_openai_messages(String::new(), &wire), false);
        let roles: Vec<&str> = oa.iter().map(|m| m.role).collect();
        assert_eq!(roles, ["assistant", "tool", "user"]);
        assert_eq!(oa[0].tool_calls.len(), 1);
    }

    #[test]
    fn frames_and_finish() {
        let mut calls = ToolCalls::default();
        let f = parse_frame(
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"Read","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
            &mut calls,
        )
        .unwrap();
        assert_eq!(f.events.len(), 2);
        assert_eq!(f.stop_reason, "tool_use");
        assert!(
            parse_frame("garbage", &mut calls)
                .unwrap()
                .events
                .is_empty()
        );
        assert!(
            parse_frame(
                r#"{"error":{"message":"upstream down","code":502}}"#,
                &mut calls
            )
            .is_err()
        );
        assert_eq!(map_finish("weird").unwrap(), "weird");
    }

    #[test]
    fn parallel_tool_results_with_image_keep_tool_run_contiguous() {
        let img = ContentBlock::image(json!({
            "type": "base64",
            "media_type": "image/png",
            "data": "QQ=="
        }));
        let msgs = vec![
            Message::new(Role::Assistant, vec![tool_use("c1"), tool_use("c2")]),
            Message::new(
                Role::User,
                vec![
                    ContentBlock::tool_result("c1", vec![img], false),
                    ContentBlock::tool_result_text("c2", "ok", false),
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
