//! OpenAI Responses API provider adapter (stateless: `store: false`, full history every call).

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
use crate::provider::{Completion, Core, Provider, join_system};
use crate::responses_common::{
    ErrMsg, InputItem, OrTool, OrUsage, Reason, ResponsesStreamState, encode_responses_tool_choice,
    to_responses_input,
};
use crate::retry::{BuiltRequest, do_stream};
use crate::sse::SseScanner;
use crate::thinking::{DisablePolicy, ResolvedThinking, ThinkingLevel};
use crate::types::{
    CompletionRequest, ContentBlock, Message, ProviderFormat, Role, StreamEvent, de_null_default,
    raw_json_or_empty,
};

pub(crate) struct OpenAiResponsesProvider(Arc<Core>);

impl OpenAiResponsesProvider {
    pub(crate) fn new(core: Core) -> Self {
        Self(Arc::new(core))
    }
}

#[derive(Serialize)]
struct OrReq<'a> {
    model: &'a str,
    #[serde(skip_serializing_if = "String::is_empty")]
    instructions: String,
    input: Vec<InputItem>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<OrTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<Value>,
    #[serde(skip_serializing_if = "<[&str]>::is_empty")]
    include: &'static [&'static str],
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "str::is_empty")]
    prompt_cache_key: &'a str,
    stream: bool,
    store: bool,
}

fn build_body(core: &Core, req: &CompletionRequest, stream: bool) -> Result<Bytes> {
    let profile = core.cfg.resolved_thinking_profile();
    let unified_level = req.thinking_level.or(core.cfg.thinking_level);
    let legacy_effort = req
        .reasoning_effort
        .as_deref()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            core.cfg
                .reasoning_effort
                .as_deref()
                .filter(|s| !s.is_empty())
        });

    let mut reasoning: Option<Value> = None;
    let mut include: &'static [&'static str] = &[];

    if let Some(level) = unified_level {
        match profile.resolve(level) {
            ResolvedThinking::Unsupported => {}
            ResolvedThinking::Off(policy) => match policy {
                DisablePolicy::NoneEffort => {
                    reasoning = Some(json!({ "effort": "none" }));
                }
                DisablePolicy::OpenRouterDisabled => {
                    reasoning = Some(json!({ "enabled": false }));
                }
                _ => {}
            },
            ResolvedThinking::Enabled { level: clamped, .. } => {
                let wire = profile.wire_effort(clamped);
                if wire == "none" {
                    reasoning = Some(json!({ "effort": "none" }));
                } else if req.hide_thinking_summary {
                    reasoning = Some(json!({ "effort": wire }));
                    include = &["reasoning.encrypted_content"];
                } else {
                    reasoning = Some(json!({ "effort": wire, "summary": "auto" }));
                    include = &["reasoning.encrypted_content"];
                }
            }
        }
    } else if req.thinking.as_deref() != Some("disabled")
        && let Some(raw_effort) = legacy_effort
    {
        if let Ok(parsed) = raw_effort.parse::<ThinkingLevel>() {
            match profile.resolve(parsed) {
                ResolvedThinking::Unsupported => {}
                ResolvedThinking::Off(DisablePolicy::NoneEffort) => {
                    reasoning = Some(json!({ "effort": "none" }));
                }
                ResolvedThinking::Off(DisablePolicy::OpenRouterDisabled) => {
                    reasoning = Some(json!({ "enabled": false }));
                }
                ResolvedThinking::Off(_) => {}
                ResolvedThinking::Enabled { level: clamped, .. } => {
                    let wire = profile.wire_effort(clamped);
                    reasoning = Some(json!({ "effort": wire }));
                }
            }
        } else {
            reasoning = Some(json!({ "effort": raw_effort }));
        }
    }

    let tools: Vec<OrTool<'_>> = req
        .tools
        .iter()
        .map(|t| OrTool {
            r#type: "function",
            name: &t.name,
            description: &t.description,
            parameters: &t.input_schema,
            strict: false,
        })
        .collect();
    let tool_choice = (!tools.is_empty())
        .then_some(req.tool_choice.as_ref())
        .flatten()
        .map(encode_responses_tool_choice);
    let allow_sampling = profile.supports_sampling_params;
    let wire_msgs = paired_for_wire(&req.messages);
    let body = OrReq {
        model: &core.cfg.model,
        instructions: join_system(&req.system),
        input: to_responses_input(&wire_msgs, None, false),
        tools,
        tool_choice,
        max_output_tokens: req.max_tokens,
        reasoning,
        include,
        temperature: allow_sampling.then_some(req.temperature).flatten(),
        top_p: allow_sampling.then_some(req.top_p).flatten(),
        prompt_cache_key: req.session_id.as_deref().unwrap_or(""),
        stream,
        store: false,
    };
    Ok(Bytes::from(serde_json::to_vec(&body)?))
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

impl Provider for OpenAiResponsesProvider {
    fn stream(&self, ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        let (core, ctx) = (Arc::clone(&self.0), ctx.clone());
        Box::pin(async_stream::stream! {
            let body = match build_body(&core, &req, true) {
                Ok(b) => b,
                Err(e) => { yield Err(e); return; }
            };
            let url = format!("{}/responses", core.cfg.base_url_str().trim_end_matches('/'));
            let session_id = req.session_id.as_deref().unwrap_or("");
            let build = |key: &ResolvedKey| Ok(BuiltRequest {
                url: url.clone(),
                headers: build_headers(&req, key, "text/event-stream"),
                body: body.clone(),
                sent_cc_version: None,
            });
            let (resp, _) = match do_stream(
                &ctx,
                &core,
                ProviderFormat::OpenAiResponses,
                session_id,
                build,
                "openai-responses",
            )
            .await
            {
                Ok(r) => r,
                Err(e) => { yield Err(e); return; }
            };
            let mut scan = SseScanner::new(resp.body);
            let mut state = ResponsesStreamState::default();
            loop {
                let frame = match scan.next().await {
                    Ok(Some(f)) => f,
                    Ok(None) => return,
                    Err(e) => { yield Err(e); return; }
                };
                if frame.data.is_empty() || frame.data.trim() == "[DONE]" {
                    continue;
                }
                match state.parse_frame(&frame.event, &frame.data, "openai-responses") {
                    Err(e) => { yield Err(e); return; }
                    Ok(events) => {
                        let mut stopped = false;
                        for ev in events {
                            if ev.is_stop() {
                                stopped = true;
                            }
                            yield Ok(ev);
                        }
                        if stopped {
                            return;
                        }
                    }
                }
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
                "{}/responses",
                core.cfg.base_url_str().trim_end_matches('/')
            );
            let session_id = req.session_id.as_deref().unwrap_or("");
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
                ProviderFormat::OpenAiResponses,
                session_id,
                build,
                "openai-responses",
            )
            .await?;
            let raw = resp.read_all().await?;
            parse_response(&raw)
        })
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Part {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    #[serde(deserialize_with = "de_null_default")]
    text: String,
    #[serde(deserialize_with = "de_null_default")]
    refusal: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct OutputItem {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    #[serde(deserialize_with = "de_null_default")]
    content: Vec<Part>,
    #[serde(deserialize_with = "de_null_default")]
    summary: Vec<Part>,
    #[serde(deserialize_with = "de_null_default")]
    call_id: String,
    #[serde(deserialize_with = "de_null_default")]
    name: String,
    #[serde(deserialize_with = "de_null_default")]
    arguments: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct OrResponse {
    #[serde(deserialize_with = "de_null_default")]
    status: String,
    #[serde(deserialize_with = "de_null_default")]
    output: Vec<OutputItem>,
    incomplete_details: Option<Reason>,
    usage: Option<OrUsage>,
    error: Option<ErrMsg>,
}

fn parse_response(raw: &[u8]) -> Result<Completion> {
    let r: OrResponse = serde_json::from_slice(raw).map_err(|e| {
        let msg = body_msg(
            &format!("openai-responses: decode response: {e} (body: "),
            raw,
        );
        LlmError::Json(e).with_context(msg)
    })?;
    if let Some(e) = r.error {
        return Err(LlmError::provider("openai-responses", e.message));
    }
    let usage = r.usage.as_ref().map(OrUsage::norm).unwrap_or_default();
    let mut blocks = Vec::new();
    let mut has_tool_call = false;
    for item in r.output {
        match item.r#type.as_str() {
            "message" => {
                blocks.extend(
                    item.content
                        .into_iter()
                        .filter_map(|c| match c.r#type.as_str() {
                            "output_text" if !c.text.is_empty() => Some(ContentBlock::text(c.text)),
                            "refusal" if !c.refusal.is_empty() => {
                                Some(ContentBlock::text(c.refusal))
                            }
                            _ => None,
                        }),
                );
            }
            "reasoning" => {
                let mut think: String = item.summary.iter().map(|s| s.text.as_str()).collect();
                think.extend(
                    item.content
                        .iter()
                        .filter(|c| c.r#type == "reasoning_text")
                        .map(|c| c.text.as_str()),
                );
                if !think.is_empty() {
                    blocks.push(ContentBlock::thinking(think, ""));
                }
            }
            "function_call" => {
                blocks.push(ContentBlock::tool_use(
                    item.call_id,
                    item.name,
                    Some(raw_json_or_empty(&item.arguments)),
                ));
                has_tool_call = true;
            }
            _ => {}
        }
    }
    let stop = crate::responses_common::response_stop(
        &r.status,
        r.incomplete_details.as_ref(),
        has_tool_call,
    );
    Ok(Completion {
        message: Message::new(Role::Assistant, blocks),
        stop_reason: stop.to_owned(),
        usage,
    })
}

#[cfg(test)]
mod tests {

    #[test]
    fn response_stop_status() {
        for (status, reason, want) in [
            ("incomplete", "content_filter", "content_filter"),
            ("cancelled", "", "cancelled"),
            ("incomplete", "max_output_tokens", "max_tokens"),
        ] {
            let raw = serde_json::json!({"status":status,"incomplete_details":{"reason":reason}});
            assert_eq!(
                parse_response(raw.to_string().as_bytes())
                    .unwrap()
                    .stop_reason,
                want
            );
        }
    }

    use super::*;
    use crate::provider::ProviderConfig;

    #[test]
    fn input_items_keep_block_order() {
        let msgs = vec![
            Message::user_text("hi"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::thinking("dropped", ""),
                    ContentBlock::text("calling"),
                    ContentBlock::tool_use("c1", "Bash", None),
                ],
            ),
            Message::new(
                Role::User,
                vec![ContentBlock::tool_result_text("c1", "file.txt", false)],
            ),
        ];
        let items = to_responses_input(&msgs, None, false);
        let kinds: Vec<(&str, &str)> = items.iter().map(|i| (i.r#type, i.role.as_str())).collect();
        assert_eq!(
            kinds,
            [
                ("", "user"),
                ("", "assistant"),
                ("function_call", ""),
                ("function_call_output", "")
            ]
        );
        assert_eq!(items[2].arguments, "{}");
        assert!(to_responses_input(&[], None, false).is_empty());
    }

    #[test]
    fn frames() {
        let mut state = ResponsesStreamState::default();
        let ev = state
            .parse_frame(
                "",
                r#"{"type":"response.output_text.delta","delta":"x"}"#,
                "openai-responses",
            )
            .unwrap();
        assert_eq!(ev, vec![StreamEvent::TextDelta("x".into())]);
        let ev = state
            .parse_frame(
                "response.incomplete",
                r#"{"response":{"incomplete_details":{"reason":"max_output_tokens"}}}"#,
                "openai-responses",
            )
            .unwrap();
        assert!(matches!(
            &ev[0],
            StreamEvent::MessageDelta {
                stop_reason: Some(r),
                ..
            } if r == "max_tokens"
        ));
        let e = state
            .parse_frame("error", "{}", "openai-responses")
            .unwrap_err();
        assert_eq!(e.to_string(), "openai-responses: stream error");
    }

    fn core() -> Core {
        Core {
            cfg: ProviderConfig {
                model: "m".into(),
                ..Default::default()
            },
            client: crate::provider::default_http_client(None).unwrap(),
            limiter: None,
        }
    }

    fn parse(js: &str) -> Completion {
        parse_response(js.as_bytes()).unwrap()
    }

    #[test]
    fn parse_response_edges() {
        let c = parse(r#"{"output":null}"#);
        assert!(c.message.content.is_empty());
        assert_eq!(c.stop_reason, "end_turn");

        let call = r#"{"type":"function_call","call_id":"c","name":"n","arguments":"{\"a\":1}"}"#;
        let c = parse(&format!(r#"{{"output":[{call}]}}"#));
        assert!(matches!(
            &c.message.content[0],
            ContentBlock::ToolUse { id, name, input: Some(raw), .. }
                if id == "c" && name == "n" && raw.get() == r#"{"a":1}"#
        ));
        assert_eq!(c.stop_reason, "tool_use");

        let c = parse(&format!(
            r#"{{"output":[{call}],"incomplete_details":{{"reason":"max_output_tokens"}}}}"#
        ));
        assert_eq!(c.stop_reason, "max_tokens");

        let c = parse(
            r#"{"output":[{"type":"reasoning","summary":[{"text":"a"},{"text":"b"}],"content":[{"type":"reasoning_text","text":"c"},{"type":"other","text":"z"}]}]}"#,
        );
        assert_eq!(c.message.content.len(), 1);
        assert_eq!(c.message.content[0].as_thinking(), Some("abc"));

        let c = parse(
            r#"{"output":[{"type":"message","content":[{"type":"output_text","text":""},{"type":"refusal","text":"r"},{"type":"output_text","text":"ok"}]}]}"#,
        );
        assert_eq!(c.message.content.len(), 1);
        assert_eq!(c.message.content[0].as_text(), Some("ok"));
        assert_eq!(c.stop_reason, "end_turn");

        assert_eq!(
            parse_response(br#"{"error":{"message":"bad"}}"#)
                .unwrap_err()
                .to_string(),
            "openai-responses: bad"
        );
        let err = parse_response(b"{").unwrap_err().to_string();
        assert!(
            err.starts_with("openai-responses: decode response:"),
            "{err}"
        );
    }

    #[test]
    fn build_body_omissions() {
        let req = CompletionRequest {
            thinking: Some("disabled".into()),
            reasoning_effort: Some("high".into()),
            ..Default::default()
        };
        for stream in [true, false] {
            let b: Value =
                serde_json::from_slice(&build_body(&core(), &req, stream).unwrap()).unwrap();
            assert!(b.get("max_output_tokens").is_none());
            assert!(b.get("instructions").is_none());
            assert!(b.get("reasoning").is_none());
            assert_eq!(b["stream"], stream);
            assert_eq!(b["store"], false);
        }
        let req = CompletionRequest {
            max_tokens: Some(9),
            system: vec!["S".into()],
            reasoning_effort: Some("high".into()),
            ..Default::default()
        };
        let b: Value = serde_json::from_slice(&build_body(&core(), &req, true).unwrap()).unwrap();
        assert_eq!(b["max_output_tokens"], 9);
        assert_eq!(b["instructions"], "S");
        assert_eq!(b["reasoning"], serde_json::json!({"effort":"high"}));
    }

    #[test]
    fn build_headers_overrides() {
        let mut extra = HeaderMap::new();
        extra.insert(AUTHORIZATION, HeaderValue::from_static("Bearer old"));
        extra.insert("x-custom", HeaderValue::from_static("kept"));
        let req = CompletionRequest {
            extra_headers: extra,
            ..Default::default()
        };
        let h = build_headers(
            &req,
            &ResolvedKey {
                token: "tok".into(),
                ..Default::default()
            },
            "application/json",
        );
        let get = |n: &str| h.get(n).and_then(|v| v.to_str().ok());
        assert_eq!(get("authorization"), Some("Bearer tok"));
        assert_eq!(get("accept"), Some("application/json"));
        assert_eq!(get("content-type"), Some("application/json"));
        assert_eq!(get("x-custom"), Some("kept"));
    }
}
