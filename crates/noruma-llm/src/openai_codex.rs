//! OpenAI Codex (ChatGPT OAuth) Responses API provider adapter.

use std::sync::Arc;

use base64::Engine as _;
use bytes::Bytes;
use futures::StreamExt as _;
use futures::future::BoxFuture;
use http::HeaderMap;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderName, HeaderValue, USER_AGENT};
use serde::Serialize;
use serde_json::Value;

use super::accumulate::Accumulator;
use super::context::{BoxStream, Ctx, Error};
use super::credentials::ResolvedKey;
use super::provider::{Completion, Core, Provider};
use super::responses_common::{
    InputItem, OrTool, encode_responses_tool_choice, parse_responses_frame, to_responses_input,
};
use super::retry::{BuiltRequest, do_stream};
use super::sse::SseScanner;
use super::types::{CompletionRequest, FORMAT_OPENAI_CODEX, StreamEvent};

/// Default ChatGPT backend-api base URL for Codex.
pub const CODEX_BASE_URL: &str = "https://chatgpt.com/backend-api";
/// Originator header sent to the Codex backend.
pub const CODEX_ORIGINATOR: &str = "codex_cli_rs";
/// Pinned Codex client version header.
pub const CODEX_CLIENT_VERSION: &str = "0.172.0";

const JWT_AUTH_CLAIM: &str = "https://api.openai.com/auth";
const CODEX_CALL_ID_MAX_LEN: usize = 64;

pub(crate) struct OpenAiCodexProvider(Arc<Core>);

impl OpenAiCodexProvider {
    pub(crate) fn new(core: Core) -> OpenAiCodexProvider {
        OpenAiCodexProvider(Arc::new(core))
    }
}

/// Extracts `https://api.openai.com/auth.chatgpt_account_id` from a JWT access token.
pub fn codex_account_id_from_jwt(token: &str) -> Option<String> {
    let payload_b64 = token.split('.').nth(1)?;
    let decoded = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload_b64)
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(payload_b64))
        .or_else(|_| base64::engine::general_purpose::STANDARD.decode(payload_b64))
        .ok()?;
    let payload: Value = serde_json::from_slice(&decoded).ok()?;
    payload
        .get(JWT_AUTH_CLAIM)
        .and_then(|a| a.get("chatgpt_account_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

#[derive(Serialize)]
struct CodexReasoning<'a> {
    effort: &'a str,
    summary: &'static str,
}

#[derive(Serialize)]
struct CodexReq<'a> {
    model: &'a str,
    instructions: String,
    input: Vec<InputItem>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<OrTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<CodexReasoning<'a>>,
    include: &'static [&'static str],
    #[serde(skip_serializing_if = "str::is_empty")]
    prompt_cache_key: &'a str,
    stream: bool,
    store: bool,
}

fn build_body(core: &Core, req: &CompletionRequest) -> Result<Bytes, Error> {
    let effort = if req.reasoning_effort.is_empty() {
        core.cfg.reasoning_effort.as_str()
    } else {
        req.reasoning_effort.as_str()
    };

    let non_empty_sys: Vec<&str> = req
        .system
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    let instructions = non_empty_sys
        .first()
        .copied()
        .unwrap_or("You are a helpful coding assistant.")
        .to_owned();

    let mut input = Vec::new();
    for dev in non_empty_sys.iter().skip(1) {
        input.push(InputItem {
            role: "developer".into(),
            content: Some(Value::String((*dev).to_owned())),
            ..Default::default()
        });
    }
    if let Some(items) = to_responses_input(&req.messages, Some(CODEX_CALL_ID_MAX_LEN)) {
        input.extend(items);
    }

    let body = CodexReq {
        model: &core.cfg.model,
        instructions,
        input,
        tools: req
            .tools
            .iter()
            .map(|t| OrTool {
                r#type: "function",
                name: &t.name,
                description: &t.description,
                parameters: &t.input_schema,
            })
            .collect(),
        tool_choice: req.tool_choice.as_ref().map(encode_responses_tool_choice),
        reasoning: (req.thinking != "disabled" && !effort.is_empty()).then_some(CodexReasoning {
            effort,
            summary: "auto",
        }),
        include: &["reasoning.encrypted_content"],
        prompt_cache_key: &req.session_id,
        stream: true,
        store: false,
    };
    serde_json::to_vec(&body)
        .map(Bytes::from)
        .map_err(|e| Box::new(e) as Error)
}

fn insert_hdr(h: &mut HeaderMap, name: HeaderName, val: &str) {
    if let Ok(v) = HeaderValue::from_str(val) {
        h.insert(name, v);
    }
}

fn build_headers(core: &Core, req: &CompletionRequest, key: &ResolvedKey) -> HeaderMap {
    let mut h = req.extra_headers.clone();
    h.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    h.insert(ACCEPT, HeaderValue::from_static("text/event-stream"));
    insert_hdr(&mut h, AUTHORIZATION, &format!("Bearer {}", key.token));

    let account_id = key
        .account_id
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| codex_account_id_from_jwt(&key.token));
    if let Some(acct) = account_id {
        insert_hdr(&mut h, HeaderName::from_static("chatgpt-account-id"), &acct);
    }
    h.insert(
        HeaderName::from_static("originator"),
        HeaderValue::from_static(CODEX_ORIGINATOR),
    );
    h.insert(
        HeaderName::from_static("version"),
        HeaderValue::from_static(CODEX_CLIENT_VERSION),
    );
    insert_hdr(
        &mut h,
        USER_AGENT,
        &format!("noruma/{}", env!("CARGO_PKG_VERSION")),
    );
    if !req.session_id.is_empty() {
        insert_hdr(
            &mut h,
            HeaderName::from_static("session_id"),
            &req.session_id,
        );
        insert_hdr(
            &mut h,
            HeaderName::from_static("conversation_id"),
            &req.session_id,
        );
        insert_hdr(
            &mut h,
            HeaderName::from_static("x-client-request-id"),
            &req.session_id,
        );
    }
    insert_hdr(
        &mut h,
        HeaderName::from_static("x-codex-routing-hint"),
        &format!("model={}", core.cfg.model),
    );
    h
}

impl Provider for OpenAiCodexProvider {
    fn stream(&self, ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        let (core, ctx) = (Arc::clone(&self.0), ctx.clone());
        Box::pin(async_stream::stream! {
            let body = match build_body(&core, &req) {
                Ok(b) => b,
                Err(e) => { yield Err(e); return; }
            };
            let url = format!("{}/codex/responses", core.cfg.base_url.trim_end_matches('/'));
            let build = |key: &ResolvedKey| Ok(BuiltRequest {
                url: url.clone(),
                headers: build_headers(&core, &req, key),
                body: body.clone(),
                sent_cc_version: None,
            });
            let (resp, _) = match do_stream(
                &ctx,
                &core,
                FORMAT_OPENAI_CODEX,
                &req.session_id,
                build,
                "openai-codex",
            )
            .await
            {
                Ok(r) => r,
                Err(e) => { yield Err(e); return; }
            };
            let mut scan = SseScanner::new(resp.body);
            loop {
                let frame = match scan.next().await {
                    Ok(Some(f)) => f,
                    Ok(None) => return,
                    Err(e) => { yield Err(e); return; }
                };
                if frame.data.is_empty() || frame.data.trim() == "[DONE]" {
                    continue;
                }
                match parse_responses_frame(&frame.event, &frame.data, "openai-codex") {
                    Err(e) => { yield Err(e); return; }
                    Ok(Some(ev)) => yield Ok(ev),
                    Ok(None) => {}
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
            let mut s = self.stream(ctx, req);
            let mut acc = Accumulator::new();
            while let Some(item) = s.next().await {
                let ev = item?;
                acc.add(&ev);
            }
            Ok(Completion {
                message: acc.message(),
                stop_reason: acc.stop_reason,
                usage: acc.usage,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::context::{HttpClient, Request, Response, RoundTripper};
    use crate::provider::{Config, new_provider};
    use crate::types::user_text;

    struct CaptureTransport {
        seen: Arc<Mutex<Vec<Request>>>,
        body: Vec<u8>,
    }

    impl RoundTripper for CaptureTransport {
        fn round_trip<'a>(
            &'a self,
            _ctx: &'a Ctx,
            req: Request,
        ) -> BoxFuture<'a, Result<Response, Error>> {
            self.seen.lock().unwrap().push(req);
            let body = self.body.clone();
            let stream = futures::stream::once(async move { Ok(Bytes::from(body)) }).boxed();
            Box::pin(async move {
                Ok(Response {
                    status: 200,
                    header: HeaderMap::new(),
                    body: stream,
                })
            })
        }
    }

    fn fake_jwt(account_id: &str) -> String {
        let hdr = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(r#"{"alg":"none"}"#);
        let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(format!(
            r#"{{"https://api.openai.com/auth":{{"chatgpt_account_id":"{account_id}"}}}}"#
        ));
        format!("{hdr}.{payload}.sig")
    }

    #[tokio::test]
    async fn codex_body_and_headers() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sse = concat!(
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi codex\"}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":2}}}\n\n",
        );
        let transport = Arc::new(CaptureTransport {
            seen: Arc::clone(&seen),
            body: sse.as_bytes().to_vec(),
        });
        let p = new_provider(Config {
            format: FORMAT_OPENAI_CODEX.into(),
            api_key: fake_jwt("acct_xyz"),
            model: "gpt-5.1-codex".into(),
            http_client: Some(HttpClient::new(transport)),
            ..Config::default()
        })
        .unwrap();

        let comp = p
            .complete(
                &Ctx::background(),
                CompletionRequest {
                    system: vec!["Primary instructions".into(), "Developer note".into()],
                    messages: vec![user_text("hello")],
                    max_tokens: 1024,
                    temperature: Some(0.7),
                    top_p: Some(0.9),
                    top_k: Some(40),
                    session_id: "sid-1".into(),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(comp.message.text(), "hi codex");

        let sent = seen.lock().unwrap();
        let req = &sent[0];
        assert_eq!(
            req.url.as_str(),
            "https://chatgpt.com/backend-api/codex/responses"
        );
        assert_eq!(
            req.header
                .get("chatgpt-account-id")
                .and_then(|v| v.to_str().ok()),
            Some("acct_xyz")
        );
        assert_eq!(
            req.header.get("originator").and_then(|v| v.to_str().ok()),
            Some(CODEX_ORIGINATOR)
        );
        assert_eq!(
            req.header
                .get("x-codex-routing-hint")
                .and_then(|v| v.to_str().ok()),
            Some("model=gpt-5.1-codex")
        );

        let body: Value = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(body["store"], Value::Bool(false));
        assert_eq!(body["stream"], Value::Bool(true));
        assert_eq!(body["instructions"], Value::String("Primary instructions".into()));
        assert!(body.get("temperature").is_none());
        assert!(body.get("max_output_tokens").is_none());
        assert!(body.get("top_p").is_none());
        assert!(body.get("top_k").is_none());
        let input = body["input"].as_array().unwrap();
        assert_eq!(input[0]["role"], Value::String("developer".into()));
        assert_eq!(input[0]["content"], Value::String("Developer note".into()));
    }
}
