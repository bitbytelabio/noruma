//! OpenAI Codex (ChatGPT OAuth) Responses API provider adapter.

use std::sync::Arc;

use base64::Engine as _;
use bytes::Bytes;
use futures::StreamExt as _;
use futures::future::BoxFuture;
use http::HeaderMap;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderName, HeaderValue, USER_AGENT};
use serde::Serialize;
use serde_json::{Value, json};

use crate::accumulate::Accumulator;
use crate::boundary::paired_for_wire;
use crate::context::{BoxStream, Ctx};
use crate::credentials::ResolvedKey;
use crate::error::Result;
use crate::provider::{Completion, Core, Provider, RequestThinking};
use crate::responses_common::{
    InputItem, OrTool, ResponsesStreamState, encode_responses_tool_choice, to_responses_input,
};
use crate::retry::{BuiltRequest, do_stream};
use crate::sse::SseScanner;
use crate::thinking::{DisablePolicy, ResolvedThinking, ThinkingLevel};
use crate::types::{CompletionRequest, ProviderFormat, StreamEvent};

/// Default ChatGPT backend-api base URL for Codex.
pub const CODEX_BASE_URL: &str = "https://chatgpt.com/backend-api";
/// Originator header sent to the Codex backend.
pub const CODEX_ORIGINATOR: &str = "codex_cli_rs";
/// Pinned Codex client version header.
pub const CODEX_CLIENT_VERSION: &str = "0.172.0";

const JWT_AUTH_CLAIM: &str = "https://api.openai.com/auth";
const CODEX_CALL_ID_MAX_LEN: usize = 64;

/// Input window for Codex models with distinct standard and extended tiers.
#[must_use]
pub fn context_window(model: &str, extended: bool) -> Option<u64> {
    let id = model.strip_prefix("openai-codex/").unwrap_or(model);
    let standard = match id.strip_suffix("-wm").unwrap_or(id) {
        "gpt-6-astra" | "gpt-6.2-astra" | "gpt-6.3-astra" => 272_000,
        "gpt-6.1-sol" | "gpt-6.1-terra" | "gpt-6.2-sol" => 500_000,
        _ => return None,
    };
    Some(if extended { 922_000 } else { standard })
}

pub(crate) struct OpenAiCodexProvider(Arc<Core>);

impl OpenAiCodexProvider {
    pub(crate) fn new(core: Core) -> Self {
        Self(Arc::new(core))
    }
}

fn decode_jwt_payload(token: &str) -> Option<Value> {
    let mut parts = token.split('.');
    let _header = parts.next()?;
    let payload_b64 = parts.next()?;
    let _sig = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let decoded = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload_b64)
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(payload_b64))
        .or_else(|_| base64::engine::general_purpose::STANDARD.decode(payload_b64))
        .ok()?;
    serde_json::from_slice::<Value>(&decoded).ok()
}

/// Extracts `https://api.openai.com/auth.chatgpt_account_id` from a JWT access token.
#[must_use]
pub fn codex_account_id_from_jwt(token: &str) -> Option<String> {
    let payload = decode_jwt_payload(token)?;
    payload
        .get(JWT_AUTH_CLAIM)
        .and_then(|a| a.get("chatgpt_account_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn extract_residency_claim(auth: &Value, key: &str) -> Option<String> {
    auth.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("no_constraint"))
        .map(str::to_owned)
}

fn codex_residency_from_jwt(token: &str) -> Option<String> {
    let payload = decode_jwt_payload(token)?;
    let auth = payload.get(JWT_AUTH_CLAIM)?;
    extract_residency_claim(auth, "chatgpt_data_residency")
        .or_else(|| extract_residency_claim(auth, "chatgpt_compute_residency"))
}

fn resolve_codex_url(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if trimmed.ends_with("/codex/responses") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/codex") {
        format!("{trimmed}/responses")
    } else {
        format!("{trimmed}/codex/responses")
    }
}

#[derive(Serialize)]
struct CodexReasoning<'a> {
    effort: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    summary: Option<&'static str>,
}

#[derive(Serialize)]
struct CodexReq<'a> {
    model: &'a str,
    stream: bool,
    store: bool,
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
}

fn build_body(core: &Core, req: &CompletionRequest) -> Result<Bytes> {
    let RequestThinking {
        profile,
        unified_level,
        legacy_effort,
    } = core.cfg.request_thinking(req)?;
    let resolve = |level| match profile.resolve(level) {
        ResolvedThinking::Off(DisablePolicy::NoneEffort) => Some("none"),
        ResolvedThinking::Enabled { level, .. } => Some(profile.wire_effort(level)),
        ResolvedThinking::Unsupported | ResolvedThinking::Off(_) => None,
    };
    let reasoning_effort = if let Some(level) = unified_level {
        resolve(level)
    } else if req.thinking.as_deref() == Some("disabled") {
        None
    } else if let Some(raw_effort) = legacy_effort {
        if raw_effort.eq_ignore_ascii_case("none") {
            Some("none")
        } else if let Ok(parsed) = raw_effort.parse::<ThinkingLevel>() {
            resolve(parsed)
        } else {
            Some(raw_effort)
        }
    } else {
        None
    };

    let non_empty_sys: Vec<&str> = req
        .system
        .iter()
        .map(String::as_str)
        .map(str::trim)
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
            r#type: "message",
            role: "developer".into(),
            content: Some(json!([{ "type": "input_text", "text": *dev }])),
            ..Default::default()
        });
    }
    let wire_msgs = paired_for_wire(&req.messages);
    input.extend(to_responses_input(
        &wire_msgs,
        Some(CODEX_CALL_ID_MAX_LEN),
        true,
    ));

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

    let body = CodexReq {
        model: &core.cfg.model,
        stream: true,
        store: false,
        instructions,
        input,
        tools,
        tool_choice,
        reasoning: reasoning_effort.map(|effort| CodexReasoning {
            effort,
            summary: (effort != "none" && !req.hide_thinking_summary).then_some("auto"),
        }),
        include: &["reasoning.encrypted_content"],
        prompt_cache_key: req.session_id.as_deref().unwrap_or(""),
    };
    Ok(Bytes::from(serde_json::to_vec(&body)?))
}

fn insert_hdr(h: &mut HeaderMap, name: HeaderName, val: &str) {
    if let Ok(v) = HeaderValue::from_str(val) {
        h.insert(name, v);
    }
}

fn build_headers(core: &Core, req: &CompletionRequest, key: &ResolvedKey) -> HeaderMap {
    let mut h = HeaderMap::new();
    for (k, v) in &req.extra_headers {
        if matches!(
            k.as_str(),
            "authorization"
                | "x-api-key"
                | "content-type"
                | "accept"
                | "chatgpt-account-id"
                | "originator"
                | "version"
                | "user-agent"
                | "session_id"
                | "session-id"
                | "conversation_id"
                | "x-client-request-id"
                | "x-codex-routing-hint"
                | "x-openai-internal-codex-residency"
        ) {
            continue;
        }
        h.insert(k.clone(), v.clone());
    }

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
    if let Some(residency) = codex_residency_from_jwt(&key.token) {
        insert_hdr(
            &mut h,
            HeaderName::from_static("x-openai-internal-codex-residency"),
            &residency,
        );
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
    if let Some(sid) = req.session_id.as_deref().filter(|s| !s.is_empty()) {
        insert_hdr(&mut h, HeaderName::from_static("session-id"), sid);
        insert_hdr(&mut h, HeaderName::from_static("session_id"), sid);
        insert_hdr(&mut h, HeaderName::from_static("conversation_id"), sid);
        insert_hdr(&mut h, HeaderName::from_static("x-client-request-id"), sid);
    }
    insert_hdr(
        &mut h,
        HeaderName::from_static("x-codex-routing-hint"),
        &format!("model={}", core.cfg.model),
    );
    h
}

impl Provider for OpenAiCodexProvider {
    fn context_window(&self, extended: bool) -> Option<u64> {
        context_window(&self.0.cfg.model, extended)
    }

    fn stream(&self, ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        let (core, ctx) = (Arc::clone(&self.0), ctx.clone());
        Box::pin(async_stream::stream! {
            let body = match build_body(&core, &req) {
                Ok(b) => b,
                Err(e) => { yield Err(e); return; }
            };
            let url = resolve_codex_url(core.cfg.base_url_str());
            let session_id = req.session_id.as_deref().unwrap_or("");
            let build = |key: &ResolvedKey| Ok(BuiltRequest {
                url: url.clone(),
                headers: build_headers(&core, &req, key),
                body: body.clone(),
                sent_cc_version: None,
            });
            let (resp, _) = match do_stream(
                &ctx,
                &core,
                ProviderFormat::OpenAiCodex,
                session_id,
                build,
                "openai-codex",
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
                    Ok(None) => {
                        yield Err(crate::LlmError::message("openai-codex: unexpected EOF before terminal response"));
                        return;
                    }
                    Err(e) => { yield Err(e); return; }
                };
                if frame.data.is_empty() || frame.data.trim() == "[DONE]" {
                    continue;
                }
                match state.parse_frame(&frame.event, &frame.data, "openai-codex") {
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
            let mut s = self.stream(ctx, req);
            let mut acc = Accumulator::new();
            while let Some(item) = s.next().await {
                acc.add_owned(item?);
            }
            let (message, stop_reason, usage) = acc.finish();
            Ok(Completion {
                message,
                stop_reason,
                usage,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::context::{HttpClient, Request, Response, RoundTripper};
    use crate::provider::ProviderConfig;
    use crate::types::{ContentBlock, Message, ToolChoice, ToolSchema};

    struct CaptureTransport {
        seen: Arc<Mutex<Vec<Request>>>,
        body: Vec<u8>,
    }

    impl RoundTripper for CaptureTransport {
        fn round_trip<'a>(
            &'a self,
            _ctx: &'a Ctx,
            req: Request,
        ) -> BoxFuture<'a, Result<Response>> {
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
    async fn truncated_response_is_not_a_completion() {
        let p = ProviderConfig {
            format: ProviderFormat::OpenAiCodex,
            api_key: Some(fake_jwt("acct")),
            model: "gpt-5.1-codex".into(),
            http_client: Some(HttpClient::new(Arc::new(CaptureTransport {
                seen: Arc::default(),
                body: b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n"
                    .to_vec(),
            }))),
            ..Default::default()
        }
        .build()
        .unwrap();
        let err = p
            .complete(&Ctx::background(), CompletionRequest::default())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("unexpected EOF"));
    }

    #[tokio::test]
    async fn codex_body_headers_and_tool_stop_reason() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sse = concat!(
            "event: response.output_item.added\n",
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"Read\"}}\n\n",
            "event: response.function_call_arguments.delta\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":2}}}\n\n",
        );
        let transport = Arc::new(CaptureTransport {
            seen: Arc::clone(&seen),
            body: sse.as_bytes().to_vec(),
        });
        let p = ProviderConfig {
            format: ProviderFormat::OpenAiCodex,
            api_key: Some(fake_jwt("acct_xyz")),
            model: "gpt-5.1-codex".into(),
            http_client: Some(HttpClient::new(transport)),
            ..ProviderConfig::default()
        }
        .build()
        .unwrap();

        let mut extra = HeaderMap::new();
        extra.insert(
            HeaderName::from_static("x-api-key"),
            HeaderValue::from_static("leaked"),
        );

        let comp = p
            .complete(
                &Ctx::background(),
                CompletionRequest {
                    system: vec!["Primary instructions".into(), "Developer note".into()],
                    messages: vec![Message::user_text("hello")],
                    tools: vec![ToolSchema {
                        name: "Read".into(),
                        description: "read file".into(),
                        ..Default::default()
                    }],
                    tool_choice: Some(ToolChoice::Auto),
                    max_tokens: Some(1024),
                    temperature: Some(0.7),
                    top_p: Some(0.9),
                    top_k: Some(40),
                    reasoning_effort: Some("medium".into()),
                    session_id: Some("sid-1".into()),
                    extra_headers: extra,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(comp.stop_reason, "tool_use");
        let uses: Vec<&ContentBlock> = comp.message.tool_uses().collect();
        assert_eq!(uses.len(), 1);
        assert!(matches!(uses[0], ContentBlock::ToolUse { name, .. } if name == "Read"));

        let sent = seen.lock().unwrap();
        let req = &sent[0];
        assert_eq!(
            req.url.as_str(),
            "https://chatgpt.com/backend-api/codex/responses"
        );
        assert!(req.header.get("x-api-key").is_none());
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
            req.header.get("version").and_then(|v| v.to_str().ok()),
            Some(CODEX_CLIENT_VERSION)
        );
        assert_eq!(
            req.header.get("session_id").and_then(|v| v.to_str().ok()),
            Some("sid-1")
        );
        assert_eq!(
            req.header
                .get("conversation_id")
                .and_then(|v| v.to_str().ok()),
            Some("sid-1")
        );
        assert_eq!(
            req.header
                .get("x-client-request-id")
                .and_then(|v| v.to_str().ok()),
            Some("sid-1")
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
        assert_eq!(
            body["instructions"],
            Value::String("Primary instructions".into())
        );
        assert_eq!(body["prompt_cache_key"], Value::String("sid-1".into()));
        assert_eq!(body["reasoning"]["effort"], Value::String("medium".into()));
        assert_eq!(body["reasoning"]["summary"], Value::String("auto".into()));
        assert!(body.get("temperature").is_none());
        assert!(body.get("max_output_tokens").is_none());
        assert!(body.get("top_p").is_none());
        assert!(body.get("top_k").is_none());
        let input = body["input"].as_array().unwrap();
        assert_eq!(input[0]["type"], Value::String("message".into()));
        assert_eq!(input[0]["role"], Value::String("developer".into()));
        assert_eq!(
            input[0]["content"][0]["type"],
            Value::String("input_text".into())
        );
        assert_eq!(
            input[0]["content"][0]["text"],
            Value::String("Developer note".into())
        );
        assert_eq!(input[1]["type"], Value::String("message".into()));
        assert_eq!(input[1]["role"], Value::String("user".into()));
        assert_eq!(
            input[1]["content"][0]["text"],
            Value::String("hello".into())
        );
    }

    #[test]
    fn resolve_codex_url_does_not_double_path() {
        assert_eq!(
            resolve_codex_url("https://chatgpt.com/backend-api"),
            "https://chatgpt.com/backend-api/codex/responses"
        );
        assert_eq!(
            resolve_codex_url("https://chatgpt.com/backend-api/codex"),
            "https://chatgpt.com/backend-api/codex/responses"
        );
        assert_eq!(
            resolve_codex_url("https://chatgpt.com/backend-api/codex/responses"),
            "https://chatgpt.com/backend-api/codex/responses"
        );
    }

    #[test]
    fn jwt_requires_three_segments() {
        let two_seg = format!(
            "{}.{}",
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode("{}"),
            base64::engine::general_purpose::URL_SAFE_NO_PAD
                .encode(r#"{"https://api.openai.com/auth":{"chatgpt_account_id":"bad"}}"#)
        );
        assert_eq!(codex_account_id_from_jwt(&two_seg), None);
        assert_eq!(
            codex_account_id_from_jwt(&fake_jwt("acct_ok")).as_deref(),
            Some("acct_ok")
        );
    }

    fn core() -> Core {
        Core {
            cfg: ProviderConfig {
                model: "gpt-x".into(),
                reasoning_effort: Some("low".into()),
                ..ProviderConfig::default()
            },
            client: crate::provider::default_http_client(None).unwrap(),
            limiter: None,
        }
    }

    fn jwt(payload: &str, engine: &base64::engine::GeneralPurpose) -> String {
        let hdr = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(r#"{"alg":"none"}"#);
        format!("{hdr}.{}.sig", engine.encode(payload))
    }

    fn auth_jwt(auth: &str) -> String {
        jwt(
            &format!(r#"{{"https://api.openai.com/auth":{auth}}}"#),
            &base64::engine::general_purpose::URL_SAFE_NO_PAD,
        )
    }

    fn body(req: &CompletionRequest) -> Value {
        serde_json::from_slice(&build_body(&core(), req).unwrap()).unwrap()
    }

    fn hdr<'a>(h: &'a HeaderMap, name: &str) -> Option<&'a str> {
        h.get(name).and_then(|v| v.to_str().ok())
    }

    #[test]
    fn residency_precedence_and_trim() {
        assert_eq!(
            codex_residency_from_jwt(&auth_jwt(r#"{"chatgpt_compute_residency":"  eu "}"#))
                .as_deref(),
            Some("eu")
        );
        assert_eq!(
            codex_residency_from_jwt(&auth_jwt(
                r#"{"chatgpt_compute_residency":"eu","chatgpt_data_residency":"us"}"#
            ))
            .as_deref(),
            Some("us")
        );
        assert_eq!(
            codex_residency_from_jwt(&auth_jwt(r#"{"chatgpt_data_residency":"us"}"#)).as_deref(),
            Some("us")
        );
        assert_eq!(
            codex_residency_from_jwt(&auth_jwt(
                r#"{"chatgpt_compute_residency":"","chatgpt_data_residency":"us"}"#
            ))
            .as_deref(),
            Some("us")
        );
        assert_eq!(
            codex_residency_from_jwt(&auth_jwt(
                r#"{"chatgpt_compute_residency":null,"chatgpt_data_residency":"us"}"#
            ))
            .as_deref(),
            Some("us")
        );
        assert_eq!(
            codex_residency_from_jwt(&auth_jwt(
                r#"{"chatgpt_data_residency":"no_constraint","chatgpt_compute_residency":"NO_CONSTRAINT"}"#
            )),
            None
        );
        assert_eq!(
            codex_residency_from_jwt(&auth_jwt(
                r#"{"chatgpt_data_residency":"no_constraint","chatgpt_compute_residency":"eu"}"#
            ))
            .as_deref(),
            Some("eu")
        );
    }

    #[test]
    fn jwt_payload_decoders_and_empty_id() {
        let payload = r#"{"https://api.openai.com/auth":{"chatgpt_account_id":"acct>?~"}}"#;
        for engine in [
            &base64::engine::general_purpose::STANDARD,
            &base64::engine::general_purpose::URL_SAFE,
        ] {
            assert_eq!(
                codex_account_id_from_jwt(&jwt(payload, engine)).as_deref(),
                Some("acct>?~")
            );
        }
        assert_eq!(
            codex_account_id_from_jwt(&format!("{}.x", fake_jwt("a"))),
            None
        );
        assert_eq!(codex_account_id_from_jwt("garbage"), None);
        assert_eq!(
            codex_account_id_from_jwt(&jwt(
                "not json",
                &base64::engine::general_purpose::URL_SAFE_NO_PAD
            )),
            None
        );
        assert_eq!(codex_account_id_from_jwt(&fake_jwt("")), None);
    }

    #[test]
    fn persistent_rejects_a_missing_or_incorrect_wire_mapping() {
        let mut core = core();
        core.cfg = ProviderConfig::new(ProviderFormat::OpenAiCodex, "gpt-6.3-astra");
        core.cfg.thinking_level = Some(ThinkingLevel::Persistent);
        for mapping in [None, Some("none")] {
            let mut profile = crate::thinking::ThinkingProfile::default();
            profile.efforts.push(ThinkingLevel::Persistent);
            if let Some(wire) = mapping {
                profile
                    .effort_map
                    .insert(ThinkingLevel::Persistent, wire.into());
            }
            core.cfg.thinking_profile = Some(profile);
            let err = build_body(&core, &CompletionRequest::default()).unwrap_err();
            assert!(err.to_string().contains("persistent reasoning mapping"));
        }
    }

    #[test]
    fn build_body_instruction_fallbacks() {
        for system in [vec![], vec!["  ".to_owned()]] {
            let b = body(&CompletionRequest {
                system,
                ..Default::default()
            });
            assert_eq!(b["instructions"], "You are a helpful coding assistant.");
        }

        let b = body(&CompletionRequest {
            system: vec!["  ".into(), "A".into(), "B".into()],
            ..Default::default()
        });
        assert_eq!(b["instructions"], "A");
        assert_eq!(b["input"][0]["role"], "developer");
        assert_eq!(b["input"][0]["content"][0]["text"], "B");
        assert_eq!(b["include"], json!(["reasoning.encrypted_content"]));
        assert_eq!(b["reasoning"], json!({"effort":"low","summary":"auto"}));
        assert!(b.get("prompt_cache_key").is_none());

        let b = body(&CompletionRequest {
            thinking: Some("disabled".into()),
            reasoning_effort: Some("high".into()),
            ..Default::default()
        });
        assert!(b.get("reasoning").is_none());

        let b = body(&CompletionRequest {
            reasoning_effort: Some("none".into()),
            ..Default::default()
        });
        assert_eq!(b["reasoning"], json!({"effort":"none"}));

        let b = body(&CompletionRequest {
            tool_choice: Some(ToolChoice::Auto),
            ..Default::default()
        });
        assert!(b.get("tool_choice").is_none());
        assert!(b.get("tools").is_none());
    }

    #[test]
    fn build_headers_filters_and_precedence() {
        let mut extra = HeaderMap::new();
        extra.insert(AUTHORIZATION, HeaderValue::from_static("Bearer leaked"));
        extra.insert(
            HeaderName::from_static("x-custom"),
            HeaderValue::from_static("kept"),
        );
        let req = CompletionRequest {
            extra_headers: extra,
            ..Default::default()
        };
        let token = fake_jwt("acct_jwt");
        let h = build_headers(
            &core(),
            &req,
            &ResolvedKey {
                token: token.clone(),
                account_id: Some("acct_key".into()),
                ..Default::default()
            },
        );
        assert_eq!(
            hdr(&h, "authorization"),
            Some(format!("Bearer {token}").as_str())
        );
        assert_eq!(h.get_all("authorization").iter().count(), 1);
        assert_eq!(hdr(&h, "x-custom"), Some("kept"));
        assert_eq!(hdr(&h, "chatgpt-account-id"), Some("acct_key"));
        for name in ["session_id", "conversation_id", "x-client-request-id"] {
            assert!(
                h.get(name).is_none(),
                "{name} must be omitted without a session"
            );
        }
        let ua = format!("noruma/{}", env!("CARGO_PKG_VERSION"));
        assert_eq!(hdr(&h, "user-agent"), Some(ua.as_str()));

        let h = build_headers(
            &core(),
            &req,
            &ResolvedKey {
                token: "bad\ntoken".into(),
                ..Default::default()
            },
        );
        assert!(h.get("authorization").is_none());
        assert!(h.get("chatgpt-account-id").is_none());

        let h = build_headers(
            &core(),
            &req,
            &ResolvedKey {
                token: auth_jwt(r#"{"chatgpt_account_id":"a","chatgpt_compute_residency":"eu"}"#),
                ..Default::default()
            },
        );
        assert_eq!(hdr(&h, "chatgpt-account-id"), Some("a"));
        assert_eq!(hdr(&h, "x-openai-internal-codex-residency"), Some("eu"));
    }
}
