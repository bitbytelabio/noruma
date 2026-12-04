//! OpenAI Responses API provider adapter (stateless: `store: false`, full history every call).

use std::sync::Arc;

use bytes::Bytes;
use futures::future::BoxFuture;
use http::HeaderMap;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::anthropic::{Effort, body_msg};
use super::context::{BoxStream, Ctx, Error, errorf, wrap};
use super::credentials::ResolvedKey;
use super::provider::{Completion, Core, Provider, join_system};
use super::responses_common::{
    ErrMsg, InputItem, OrTool, OrUsage, Reason, ResponsesStreamState, encode_responses_tool_choice,
    to_responses_input,
};
use super::retry::{BuiltRequest, do_stream};
use super::sse::SseScanner;
use super::types::{
    BLOCK_THINKING, BLOCK_TOOL_USE, CompletionRequest, ContentBlock, FORMAT_OPENAI_RESPONSES,
    Message, ROLE_ASSISTANT, StreamEvent, de_null_default, raw_json_or_empty, se, text_block,
};

pub(crate) struct OpenAiResponsesProvider(Arc<Core>);

impl OpenAiResponsesProvider {
    pub(crate) fn new(core: Core) -> OpenAiResponsesProvider {
        OpenAiResponsesProvider(Arc::new(core))
    }
}

fn is_zero(n: &i64) -> bool {
    *n == 0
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
    #[serde(skip_serializing_if = "is_zero")]
    max_output_tokens: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<Effort<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "str::is_empty")]
    prompt_cache_key: &'a str,
    stream: bool,
    store: bool,
}

fn build_body(core: &Core, req: &CompletionRequest, stream: bool) -> Result<Bytes, Error> {
    let effort = if req.reasoning_effort.is_empty() {
        core.cfg.reasoning_effort.as_str()
    } else {
        req.reasoning_effort.as_str()
    };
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
    let body = OrReq {
        model: &core.cfg.model,
        instructions: join_system(&req.system),
        input: to_responses_input(&req.messages, None, false),
        tools,
        tool_choice,
        max_output_tokens: req.max_tokens,
        reasoning: (req.thinking != "disabled" && !effort.is_empty()).then_some(Effort { effort }),
        temperature: req.temperature,
        top_p: req.top_p,
        prompt_cache_key: &req.session_id,
        stream,
        store: false,
    };
    serde_json::to_vec(&body)
        .map(Bytes::from)
        .map_err(|e| Box::new(e) as Error)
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
            let url = format!("{}/responses", core.cfg.base_url.trim_end_matches('/'));
            let build = |key: &ResolvedKey| Ok(BuiltRequest {
                url: url.clone(),
                headers: build_headers(&req, key, "text/event-stream"),
                body: body.clone(),
                sent_cc_version: None,
            });
            let (resp, _) = match do_stream(
                &ctx,
                &core,
                FORMAT_OPENAI_RESPONSES,
                &req.session_id,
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
                            if ev.r#type == se::MESSAGE_STOP {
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
    ) -> BoxFuture<'a, Result<Completion, Error>> {
        Box::pin(async move {
            let core = &self.0;
            let body = build_body(core, &req, false)?;
            let url = format!("{}/responses", core.cfg.base_url.trim_end_matches('/'));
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
                FORMAT_OPENAI_RESPONSES,
                &req.session_id,
                build,
                "openai-responses",
            )
            .await?;
            let (raw, err) = resp.read_all().await;
            if let Some(e) = err {
                return Err(e);
            }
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
    output: Vec<OutputItem>,
    incomplete_details: Option<Reason>,
    usage: Option<OrUsage>,
    error: Option<ErrMsg>,
}

fn parse_response(raw: &[u8]) -> Result<Completion, Error> {
    let r: OrResponse = serde_json::from_slice(raw).map_err(|e| {
        wrap(
            body_msg(
                format!("openai-responses: decode response: {e} (body: "),
                raw,
            ),
            Box::new(e),
        )
    })?;
    if let Some(e) = r.error {
        return Err(errorf(format!("openai-responses: {}", e.message)));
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
                            "output_text" if !c.text.is_empty() => Some(text_block(c.text)),
                            "refusal" if !c.refusal.is_empty() => Some(text_block(c.refusal)),
                            _ => None,
                        }),
                )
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
                    blocks.push(ContentBlock {
                        r#type: BLOCK_THINKING.into(),
                        thinking: think,
                        ..Default::default()
                    });
                }
            }
            "function_call" => {
                blocks.push(ContentBlock {
                    r#type: BLOCK_TOOL_USE.into(),
                    id: item.call_id,
                    name: item.name,
                    input: Some(raw_json_or_empty(&item.arguments)),
                    ..Default::default()
                });
                has_tool_call = true;
            }
            _ => {}
        }
    }
    let mut stop = if has_tool_call {
        "tool_use"
    } else {
        "end_turn"
    };
    if r.incomplete_details
        .is_some_and(|d| d.reason == "max_output_tokens")
    {
        stop = "max_tokens";
    }
    Ok(Completion {
        message: Message {
            role: ROLE_ASSISTANT.into(),
            content: (!blocks.is_empty()).then_some(blocks),
        },
        stop_reason: stop.into(),
        usage,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ROLE_USER, tool_result_text, user_text};

    #[test]
    fn input_items_keep_block_order() {
        let msgs = vec![
            user_text("hi"),
            Message::new(
                ROLE_ASSISTANT,
                vec![
                    ContentBlock {
                        r#type: BLOCK_THINKING.into(),
                        thinking: "dropped".into(),
                        ..Default::default()
                    },
                    text_block("calling"),
                    ContentBlock {
                        r#type: BLOCK_TOOL_USE.into(),
                        id: "c1".into(),
                        name: "Bash".into(),
                        ..Default::default()
                    },
                ],
            ),
            Message::new(ROLE_USER, vec![tool_result_text("c1", "file.txt", false)]),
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
        let ev = state.parse_frame(
            "",
            r#"{"type":"response.output_text.delta","delta":"x"}"#,
            "openai-responses",
        );
        assert_eq!(
            ev.ok().and_then(|v| v.into_iter().next()).map(|e| e.text),
            Some("x".into())
        );
        let ev = state.parse_frame(
            "response.incomplete",
            r#"{"response":{"incomplete_details":{"reason":"max_output_tokens"}}}"#,
            "openai-responses",
        );
        assert_eq!(
            ev.ok()
                .and_then(|v| v.into_iter().next())
                .map(|e| e.stop_reason),
            Some("max_tokens".into())
        );
        let e = state
            .parse_frame("error", "{}", "openai-responses")
            .err()
            .map(|e| e.to_string());
        assert_eq!(e.as_deref(), Some("openai-responses: stream error"));
    }

    fn core() -> Core {
        Core {
            cfg: crate::provider::Config {
                model: "m".into(),
                ..Default::default()
            },
            client: crate::provider::default_http_client("").unwrap(),
            limiter: None,
        }
    }

    fn parse(js: &str) -> Completion {
        parse_response(js.as_bytes()).unwrap()
    }

    #[test]
    fn parse_response_edges() {
        let c = parse(r#"{"output":null}"#);
        assert!(c.message.content.is_none());
        assert_eq!(c.stop_reason, "end_turn");

        let call = r#"{"type":"function_call","call_id":"c","name":"n","arguments":"{\"a\":1}"}"#;
        let c = parse(&format!(r#"{{"output":[{call}]}}"#));
        let blocks = c.message.content.unwrap();
        assert_eq!(blocks[0].r#type, BLOCK_TOOL_USE);
        assert_eq!((blocks[0].id.as_str(), blocks[0].name.as_str()), ("c", "n"));
        assert_eq!(blocks[0].input.as_ref().unwrap().get(), r#"{"a":1}"#);
        assert_eq!(c.stop_reason, "tool_use");

        let c = parse(&format!(
            r#"{{"output":[{call}],"incomplete_details":{{"reason":"max_output_tokens"}}}}"#
        ));
        assert_eq!(c.stop_reason, "max_tokens");

        let c = parse(
            r#"{"output":[{"type":"reasoning","summary":[{"text":"a"},{"text":"b"}],"content":[{"type":"reasoning_text","text":"c"},{"type":"other","text":"z"}]}]}"#,
        );
        let blocks = c.message.content.unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].r#type, BLOCK_THINKING);
        assert_eq!(blocks[0].thinking, "abc");

        let c = parse(
            r#"{"output":[{"type":"message","content":[{"type":"output_text","text":""},{"type":"refusal","text":"r"},{"type":"output_text","text":"ok"}]}]}"#,
        );
        let blocks = c.message.content.unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].text, "ok");
        assert_eq!(c.stop_reason, "end_turn");

        assert_eq!(
            parse_response(br#"{"error":{"message":"bad"}}"#)
                .err()
                .map(|e| e.to_string())
                .as_deref(),
            Some("openai-responses: bad")
        );
        let err = parse_response(b"{").err().unwrap().to_string();
        assert!(
            err.starts_with("openai-responses: decode response:"),
            "{err}"
        );
    }

    #[test]
    fn build_body_omissions() {
        let req = CompletionRequest {
            thinking: "disabled".into(),
            reasoning_effort: "high".into(),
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
            max_tokens: 9,
            system: vec!["S".into()],
            reasoning_effort: "high".into(),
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
