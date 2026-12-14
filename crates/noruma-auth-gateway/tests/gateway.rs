//! End-to-end gateway tests against in-process mock upstreams (Anthropic & OpenAI Codex).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use noruma_auth::store::now_ms;
use noruma_auth::{AuthProvider, OAuthCredential, Pool, PoolOptions};
use noruma_auth_gateway::token::sha256_hex;
use noruma_auth_gateway::{ClientTable, GatewayState, ModelCatalog, build_router};
use serde_json::{Value, json};
use uuid::Uuid;

struct CapturedRequest {
    headers: HeaderMap,
    body: Value,
}

#[derive(Default)]
struct MockUpstream {
    anthropic_requests: Mutex<Vec<CapturedRequest>>,
    codex_requests: Mutex<Vec<CapturedRequest>>,
    /// Token -> forced HTTP status (e.g., 429) for rotation tests.
    force_status: Mutex<HashMap<String, u16>>,
}

impl MockUpstream {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
}

async fn anthropic_messages_handler(
    State(mock): State<Arc<MockUpstream>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let token = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or_default()
        .to_owned();

    mock.anthropic_requests
        .lock()
        .unwrap()
        .push(CapturedRequest {
            headers: headers.clone(),
            body: body.clone(),
        });

    if let Some(&code) = mock.force_status.lock().unwrap().get(&token) {
        return (
            StatusCode::from_u16(code).unwrap(),
            [("retry-after", "30"), ("x-should-retry", "false")],
            Json(json!({
                "type": "error",
                "error": { "type": "rate_limit_error", "message": "rate limited" }
            })),
        )
            .into_response();
    }

    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let has_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|t| !t.is_empty());

    if !stream {
        return Json(json!({
            "id": "msg_mock_1",
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "text", "text": "hello from claude" }],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": 10, "output_tokens": 5 }
        }))
        .into_response();
    }

    let sse = if has_tools {
        // Upstream echoes `_Read` (encoded builtin name); `noruma-llm` decodes back to `Read`.
        concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":12,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"_Read\",\"input\":{}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"/tmp/a\\\"}\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":9}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        )
    } else {
        concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello from claude\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        )
    };

    (StatusCode::OK, [("content-type", "text/event-stream")], sse).into_response()
}

async fn anthropic_usage_handler() -> Json<Value> {
    Json(json!({
        "five_hour": { "utilization": 10.0, "resets_at": "2099-01-01T00:00:00Z" },
        "seven_day": { "utilization": 20.0, "resets_at": "2099-01-07T00:00:00Z" }
    }))
}

async fn codex_responses_handler(
    State(mock): State<Arc<MockUpstream>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    mock.codex_requests.lock().unwrap().push(CapturedRequest {
        headers: headers.clone(),
        body,
    });

    let sse = concat!(
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello from codex\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":15,\"output_tokens\":7}}}\n\n",
    );

    (StatusCode::OK, [("content-type", "text/event-stream")], sse).into_response()
}

async fn codex_usage_handler() -> Json<Value> {
    Json(json!({
        "plan_type": "pro",
        "rate_limit": {
            "allowed": true,
            "limit_reached": false,
            "primary_window": { "used_percent": 5, "limit_window_seconds": 18000 }
        }
    }))
}

async fn spawn_upstream(mock: Arc<MockUpstream>) -> String {
    let app = Router::new()
        .route("/v1/messages", post(anthropic_messages_handler))
        .route("/api/oauth/usage", get(anthropic_usage_handler))
        .route("/codex/responses", post(codex_responses_handler))
        .route("/wham/usage", get(codex_usage_handler))
        .with_state(mock);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind upstream");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

fn make_codex_jwt(account_id: &str) -> String {
    let hdr = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(r#"{"alg":"none"}"#);
    let payload = json!({
        "https://api.openai.com/auth": {
            "chatgpt_account_id": account_id,
            "chatgpt_plan_type": "pro"
        },
        "https://api.openai.com/profile": {
            "email": "codex@example.com"
        }
    });
    let body = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .encode(serde_json::to_vec(&payload).unwrap());
    format!("{hdr}.{body}.sig")
}

struct TestEnv {
    gateway_url: String,
    gateway_token: String,
    scoped_token: String,
    upstream: Arc<MockUpstream>,
    pool: Pool,
    http: reqwest::Client,
}

async fn spawn_gateway(seed_two_anthropic: bool) -> TestEnv {
    let upstream = MockUpstream::new();
    let upstream_base = spawn_upstream(Arc::clone(&upstream)).await;

    let home = std::env::temp_dir().join(format!("noruma-gw-test-{}", Uuid::new_v4()));
    let pool = Pool::open_with(
        &home,
        PoolOptions {
            anthropic_api_base: upstream_base.clone(),
            anthropic_oauth_base: upstream_base.clone(),
            codex_auth_base: upstream_base.clone(),
            codex_backend_base: upstream_base.clone(),
        },
    )
    .await
    .expect("open pool");

    let far_future = now_ms() + 86_400_000;
    pool.store()
        .upsert(
            AuthProvider::Anthropic,
            &OAuthCredential {
                access: "sk-ant-oat01-account-a".into(),
                refresh: "ref-a".into(),
                expires: far_future,
                email: Some("a@example.com".into()),
                org_id: Some("org-a".into()),
                org_name: Some("Org A".into()),
                ..Default::default()
            },
        )
        .await
        .expect("seed anthropic a");

    if seed_two_anthropic {
        pool.store()
            .upsert(
                AuthProvider::Anthropic,
                &OAuthCredential {
                    access: "sk-ant-oat01-account-b".into(),
                    refresh: "ref-b".into(),
                    expires: far_future,
                    email: Some("b@example.com".into()),
                    org_id: Some("org-b".into()),
                    org_name: Some("Org B".into()),
                    ..Default::default()
                },
            )
            .await
            .expect("seed anthropic b");
    }

    let codex_jwt = make_codex_jwt("acct-codex-123");
    pool.store()
        .upsert(
            AuthProvider::OpenAiCodex,
            &OAuthCredential {
                access: codex_jwt,
                refresh: "ref-codex".into(),
                expires: far_future,
                email: Some("codex@example.com".into()),
                account_id: Some("acct-codex-123".into()),
                org_id: Some("acct-codex-123".into()),
                org_name: Some("pro".into()),
            },
        )
        .await
        .expect("seed codex");

    let gateway_token = "gw-master-secret-token".to_owned();
    let scoped_token = "scoped-ci-token".to_owned();
    let clients = Arc::new(ClientTable::new(
        pool.clone(),
        std::slice::from_ref(&gateway_token),
    ));
    let clients_json = json!({
        "ci": {
            "tokenSha256": sha256_hex(&scoped_token),
            "models": ["anthropic/*"],
            "accounts": {
                "anthropic": ["email:a@example.com|org:org-a"]
            }
        }
    })
    .to_string();
    clients.reload_text(&clients_json).expect("load clients");

    let state = Arc::new(GatewayState {
        pool: pool.clone(),
        catalog: ModelCatalog::default(),
        gateway_token: Some(gateway_token.clone()),
        clients: Some(clients),
        no_auth: false,
        trust_proxy_headers: false,
        version: "0.1.0",
    });

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind gateway");
    let addr = listener.local_addr().expect("gateway addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    TestEnv {
        gateway_url: format!("http://{addr}"),
        gateway_token,
        scoped_token,
        upstream,
        pool,
        http: reqwest::Client::new(),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn messages_stream_shapes_oauth_and_decodes_builtin_tool_name() {
    let env = spawn_gateway(false).await;
    let resp = env
        .http
        .post(format!("{}/v1/messages", env.gateway_url))
        .header("x-api-key", &env.gateway_token)
        .json(&json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 128,
            "stream": true,
            "system": "Be helpful.",
            "tools": [{
                "name": "Read",
                "description": "Read a file",
                "input_schema": { "type": "object", "properties": { "path": { "type": "string" } } }
            }],
            "messages": [{ "role": "user", "content": "read /tmp/a" }]
        }))
        .send()
        .await
        .expect("post /v1/messages");

    assert_eq!(resp.status(), StatusCode::OK);
    assert!(resp.headers().contains_key("x-request-id"));
    assert!(resp.headers().contains_key("request-id"));
    assert_eq!(
        resp.headers()
            .get("x-litellm-model-id")
            .and_then(|v| v.to_str().ok()),
        Some("claude-sonnet-4-6")
    );

    let sse = resp.text().await.expect("read sse");

    // Verify SSE event ordering: message_start ... content_block_start(tool_use Read) ... message_stop.
    let events: Vec<&str> = sse
        .lines()
        .filter_map(|l| l.strip_prefix("event: "))
        .collect();
    assert_eq!(events.first().copied(), Some("message_start"));
    assert_eq!(events.last().copied(), Some("message_stop"));
    assert!(events.contains(&"content_block_start"));
    assert!(events.contains(&"content_block_delta"));
    assert!(events.contains(&"content_block_stop"));
    assert!(events.contains(&"message_delta"));
    assert!(
        sse.contains(r#""name":"Read""#),
        "client SSE must receive decoded tool name Read, got:\n{sse}"
    );
    assert!(
        !sse.contains(r#""name":"_Read""#),
        "client SSE must not leak encoded _Read"
    );

    // Verify mock upstream saw OAuth Bearer, billing header in system[0], and encoded `_Read`.
    let captured = env.upstream.anthropic_requests.lock().unwrap();
    assert_eq!(captured.len(), 1);
    let up = &captured[0];
    let auth = up
        .headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    assert!(
        auth.starts_with("Bearer sk-ant-oat"),
        "expected OAuth bearer, got {auth}"
    );
    let sys0 = up.body["system"][0]["text"].as_str().unwrap_or_default();
    assert!(
        sys0.starts_with("x-anthropic-billing-header:"),
        "expected billing header in system[0], got {sys0}"
    );
    assert_eq!(up.body["tools"][0]["name"].as_str(), Some("_Read"));
}

#[tokio::test(flavor = "multi_thread")]
async fn codex_persistent_translates_both_openai_request_formats() {
    let env = spawn_gateway(false).await;
    for (path, body) in [
        (
            "responses",
            json!({
                "model": "openai-codex/gpt-6.3-astra", "input": "hi",
                "reasoning": {"effort": "persistent"}
            }),
        ),
        (
            "chat/completions",
            json!({
                "model": "gpt-6.3-astra", "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "persistent"
            }),
        ),
    ] {
        let resp = env
            .http
            .post(format!("{}/v1/{path}", env.gateway_url))
            .bearer_auth(&env.gateway_token)
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }
    let resp = env
        .http
        .post(format!("{}/v1/responses", env.gateway_url))
        .bearer_auth(&env.gateway_token)
        .json(&json!({
            "model": "gpt-6.2-astra", "input": "hi", "reasoning": {"effort": "persistent"}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let captured = env.upstream.codex_requests.lock().unwrap();
    assert_eq!(captured.len(), 2);
    for up in captured.iter() {
        assert_eq!(up.body["model"], "gpt-6.3-astra");
        assert_eq!(
            up.body["reasoning"],
            json!({"effort": "disabled", "summary": "auto"})
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn responses_codex_sets_store_false_account_id_and_strips_temperature() {
    let env = spawn_gateway(false).await;
    let resp = env
        .http
        .post(format!("{}/v1/responses", env.gateway_url))
        .header("authorization", format!("Bearer {}", env.gateway_token))
        .json(&json!({
            "model": "openai-codex/gpt-5.1-codex",
            "instructions": "You are a coder.",
            "input": "say hello",
            "temperature": 0.7,
            "stream": false
        }))
        .send()
        .await
        .expect("post /v1/responses");

    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.expect("responses json");
    assert_eq!(body["object"].as_str(), Some("response"));
    assert_eq!(body["status"].as_str(), Some("completed"));
    assert_eq!(
        body["output"][0]["content"][0]["text"].as_str(),
        Some("hello from codex")
    );

    let captured = env.upstream.codex_requests.lock().unwrap();
    assert_eq!(captured.len(), 1);
    let up = &captured[0];
    assert_eq!(up.body["store"].as_bool(), Some(false));
    assert!(
        up.body.get("temperature").is_none(),
        "Codex payload must not include temperature"
    );
    assert_eq!(
        up.headers
            .get("chatgpt-account-id")
            .and_then(|v| v.to_str().ok()),
        Some("acct-codex-123")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn chat_completions_non_stream_returns_chat_completion_json() {
    let env = spawn_gateway(false).await;
    let resp = env
        .http
        .post(format!("{}/v1/chat/completions", env.gateway_url))
        .header("authorization", format!("Bearer {}", env.gateway_token))
        .json(&json!({
            "model": "claude-sonnet-4-6",
            "messages": [
                { "role": "system", "content": "Be brief." },
                { "role": "user", "content": "hi" }
            ],
            "stream": false
        }))
        .send()
        .await
        .expect("post /v1/chat/completions");

    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.expect("chat json");
    assert_eq!(body["object"].as_str(), Some("chat.completion"));
    assert_eq!(body["model"].as_str(), Some("claude-sonnet-4-6"));
    assert_eq!(
        body["choices"][0]["message"]["content"].as_str(),
        Some("hello from claude")
    );
    assert_eq!(body["choices"][0]["finish_reason"].as_str(), Some("stop"));
    assert_eq!(body["usage"]["prompt_tokens"].as_i64(), Some(10));
    assert_eq!(body["usage"]["completion_tokens"].as_i64(), Some(5));
}

#[tokio::test(flavor = "multi_thread")]
async fn rotation_switches_to_account_b_when_account_a_returns_429() {
    let env = spawn_gateway(true).await;

    // First pin `rotation-sess-1` to account A by forcing account B to 429? No, even cleaner:
    // force a specific account after resolving which account `rotation-sess-1` picks first!
    let first = env
        .pool
        .resolve(
            AuthProvider::Anthropic,
            "claude-sonnet-4-6",
            "rotation-sess-1",
            false,
        )
        .await
        .expect("initial resolve");
    let expected_second = if first.token == "sk-ant-oat01-account-a" {
        "sk-ant-oat01-account-b"
    } else {
        "sk-ant-oat01-account-a"
    };

    env.upstream
        .force_status
        .lock()
        .unwrap()
        .insert(first.token.clone(), 429);

    let resp = env
        .http
        .post(format!("{}/v1/chat/completions", env.gateway_url))
        .header("authorization", format!("Bearer {}", env.gateway_token))
        .header("x-session-id", "rotation-sess-1")
        .json(&json!({
            "model": "claude-sonnet-4-6",
            "messages": [{ "role": "user", "content": "ping" }],
            "stream": false
        }))
        .send()
        .await
        .expect("post with rotation");

    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.expect("json");
    assert_eq!(
        body["choices"][0]["message"]["content"].as_str(),
        Some("hello from claude")
    );

    // Confirm the pinned first account hit 429 and rotated to the sibling account.
    let captured = env.upstream.anthropic_requests.lock().unwrap();
    assert_eq!(
        captured.len(),
        2,
        "expected 1st attempt 429 + 2nd attempt 200"
    );
    assert_eq!(
        captured[0]
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok()),
        Some(format!("Bearer {}", first.token).as_str())
    );
    assert_eq!(
        captured[1]
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok()),
        Some(format!("Bearer {expected_second}").as_str())
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn responses_and_chat_streams_and_pre_first_byte_429_json() {
    let env = spawn_gateway(false).await;

    // 1. Streaming /v1/responses -> response.created ... response.completed + data: [DONE].
    let resp = env
        .http
        .post(format!("{}/v1/responses", env.gateway_url))
        .header("authorization", format!("Bearer {}", env.gateway_token))
        .json(&json!({
            "model": "openai-codex/gpt-5.1-codex",
            "input": "stream please",
            "stream": true
        }))
        .send()
        .await
        .expect("stream /v1/responses");
    assert_eq!(resp.status(), StatusCode::OK);
    let sse = resp.text().await.expect("responses sse");
    assert!(sse.contains("event: response.created"));
    assert!(sse.contains("event: response.output_text.delta"));
    assert!(sse.contains("hello from codex"));
    assert!(sse.contains("event: response.completed"));
    assert!(sse.contains("data: [DONE]"));

    // 2. Streaming /v1/chat/completions with include_usage -> chunks + usage + data: [DONE].
    let chat = env
        .http
        .post(format!("{}/v1/chat/completions", env.gateway_url))
        .header("authorization", format!("Bearer {}", env.gateway_token))
        .json(&json!({
            "model": "claude-sonnet-4-6",
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": true,
            "stream_options": { "include_usage": true }
        }))
        .send()
        .await
        .expect("stream /v1/chat/completions");
    assert_eq!(chat.status(), StatusCode::OK);
    let chat_sse = chat.text().await.expect("chat sse");
    assert!(chat_sse.contains("chat.completion.chunk"));
    assert!(chat_sse.contains("hello from claude"));
    assert!(chat_sse.contains(r#""prompt_tokens":10"#));
    assert!(chat_sse.contains("data: [DONE]"));

    // 3. Pre-first-byte upstream 429 on stream -> JSON 429 error instead of HTTP 200 SSE.
    env.upstream
        .force_status
        .lock()
        .unwrap()
        .insert("sk-ant-oat01-account-a".into(), 429);
    let err_resp = env
        .http
        .post(format!("{}/v1/messages", env.gateway_url))
        .header("x-api-key", &env.gateway_token)
        .json(&json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "stream": true,
            "messages": [{ "role": "user", "content": "boom" }]
        }))
        .send()
        .await
        .expect("429 stream");
    assert_eq!(err_resp.status(), StatusCode::TOO_MANY_REQUESTS);
    let err_json: Value = err_resp.json().await.expect("429 json");
    assert_eq!(err_json["type"].as_str(), Some("error"));
    assert_eq!(err_json["error"]["type"].as_str(), Some("rate_limit_error"));
}

#[tokio::test(flavor = "multi_thread")]
async fn auth_checks_bearer_x_api_key_and_scoped_client_permissions() {
    let env = spawn_gateway(false).await;

    // 1. /healthz works without auth; OPTIONS preflight returns 204 with CORS.
    let health = env
        .http
        .get(format!("{}/healthz", env.gateway_url))
        .send()
        .await
        .expect("healthz");
    assert_eq!(health.status(), StatusCode::OK);

    let preflight = env
        .http
        .request(
            reqwest::Method::OPTIONS,
            format!("{}/v1/messages", env.gateway_url),
        )
        .send()
        .await
        .expect("options");
    assert_eq!(preflight.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        preflight
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("*")
    );

    // 2. No bearer -> 401.
    let unauth = env
        .http
        .get(format!("{}/v1/models", env.gateway_url))
        .send()
        .await
        .expect("unauth");
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // 3. `x-api-key: <gateway_token>` -> 200.
    let via_api_key = env
        .http
        .get(format!("{}/v1/models", env.gateway_url))
        .header("x-api-key", &env.gateway_token)
        .send()
        .await
        .expect("x-api-key");
    assert_eq!(via_api_key.status(), StatusCode::OK);

    // 4. Scoped client hitting `/v1/usage` and `/v1/credentials/check` -> 403.
    let scoped_usage = env
        .http
        .get(format!("{}/v1/usage", env.gateway_url))
        .header("authorization", format!("Bearer {}", env.scoped_token))
        .send()
        .await
        .expect("scoped usage");
    assert_eq!(scoped_usage.status(), StatusCode::FORBIDDEN);

    let scoped_check = env
        .http
        .get(format!("{}/v1/credentials/check", env.gateway_url))
        .header("authorization", format!("Bearer {}", env.scoped_token))
        .send()
        .await
        .expect("scoped check");
    assert_eq!(scoped_check.status(), StatusCode::FORBIDDEN);

    // 5. Unscoped token hitting `/v1/usage` and `/v1/credentials/check` -> 200 with expected schema.
    let usage_ok = env
        .http
        .get(format!("{}/v1/usage", env.gateway_url))
        .header("authorization", format!("Bearer {}", env.gateway_token))
        .send()
        .await
        .expect("usage ok");
    assert_eq!(usage_ok.status(), StatusCode::OK);
    let usage_json: Value = usage_ok.json().await.expect("usage json");
    assert!(usage_json["generatedAt"].is_i64());
    assert!(usage_json["reports"].is_array());

    let check_ok = env
        .http
        .get(format!("{}/v1/credentials/check", env.gateway_url))
        .header("authorization", format!("Bearer {}", env.gateway_token))
        .send()
        .await
        .expect("check ok");
    assert_eq!(check_ok.status(), StatusCode::OK);
    let check_json: Value = check_ok.json().await.expect("check json");
    assert!(check_json["generatedAt"].is_i64());
    assert_eq!(check_json["credentials"].as_array().map(Vec::len), Some(2));

    // 6. Scoped client calling disallowed provider (openai-codex) -> 404, allowed (anthropic) -> 200.
    let disallowed = env
        .http
        .post(format!("{}/v1/responses", env.gateway_url))
        .header("authorization", format!("Bearer {}", env.scoped_token))
        .json(&json!({ "model": "openai-codex/gpt-5.1-codex", "input": "hi" }))
        .send()
        .await
        .expect("disallowed");
    assert_eq!(disallowed.status(), StatusCode::NOT_FOUND);

    let allowed = env
        .http
        .post(format!("{}/v1/chat/completions", env.gateway_url))
        .header("authorization", format!("Bearer {}", env.scoped_token))
        .json(&json!({
            "model": "claude-sonnet-4-6",
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .send()
        .await
        .expect("allowed");
    assert_eq!(allowed.status(), StatusCode::OK);

    // 7. Unknown route -> 404 {"error":"No route: GET /v1/nope"}.
    let missing = env
        .http
        .get(format!("{}/v1/nope", env.gateway_url))
        .header("authorization", format!("Bearer {}", env.gateway_token))
        .send()
        .await
        .expect("missing route");
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    let missing_json: Value = missing.json().await.expect("404 json");
    assert_eq!(
        missing_json["error"].as_str(),
        Some("No route: GET /v1/nope")
    );
}
