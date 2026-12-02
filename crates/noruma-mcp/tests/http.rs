//! End-to-end Streamable HTTP integration tests against a real local `axum` MCP 2.0 server.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use futures::stream;
use noruma_llm::context::{Ctx, HttpClient};
use noruma_llm::provider::ReqwestTransport;
use noruma_mcp::http::{HttpConfig, new_http_client};
use noruma_mcp::mcp::ClientConfig;
use noruma_mcp::protocol::{
    NegotiatedProtocol, PROTOCOL_VERSION_2_0, SubscriptionEvent, SubscriptionFilter, error_code,
    header, meta_key,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::Notify;

#[derive(Default)]
struct ServerState {
    saw_cancelled_notif: AtomicBool,
    sub_disconnected: Notify,
}

async fn mcp_handler(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let method = body.get("method").and_then(Value::as_str).unwrap_or("");
    if method == "notifications/cancelled" {
        state.saw_cancelled_notif.store(true, Ordering::SeqCst);
        return StatusCode::ACCEPTED.into_response();
    }
    let id = body.get("id").cloned().unwrap_or(json!(1));
    let params = body.get("params").cloned().unwrap_or(json!({}));

    let hdr_ver = headers
        .get(header::PROTOCOL_VERSION)
        .and_then(|v| v.to_str().ok());
    let body_ver = params
        .get("_meta")
        .and_then(|m| m.get(meta_key::PROTOCOL_VERSION))
        .and_then(Value::as_str);
    let hdr_method = headers.get(header::METHOD).and_then(|v| v.to_str().ok());

    if hdr_ver != Some(PROTOCOL_VERSION_2_0)
        || body_ver != Some(PROTOCOL_VERSION_2_0)
        || hdr_method != Some(method)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": error_code::HEADER_MISMATCH, "message": "Header mismatch" }
            })),
        )
            .into_response();
    }

    match method {
        "server/discover" => Json(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "resultType": "complete",
                "supportedVersions": [PROTOCOL_VERSION_2_0],
                "capabilities": { "tools": { "listChanged": true } },
                "ttlMs": 30000,
                "cacheScope": "public",
                "_meta": {
                    "io.modelcontextprotocol/serverInfo": {
                        "name": "axum-mcp-2",
                        "version": "2.0.0"
                    }
                }
            }
        }))
        .into_response(),
        "tools/list" => Json(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "resultType": "complete",
                "tools": [{
                    "name": "greet",
                    "description": "greets a tenant",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "tenant": { "type": "string", "x-mcp-header": "Tenant" }
                        }
                    }
                }],
                "ttlMs": 30000,
                "cacheScope": "public"
            }
        }))
        .into_response(),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            if headers.get(header::NAME).and_then(|v| v.to_str().ok()) != Some(name) {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": error_code::HEADER_MISMATCH, "message": "Mcp-Name mismatch" }
                    })),
                )
                    .into_response();
            }
            let tenant = headers
                .get("mcp-param-tenant")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("missing");
            Json(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "resultType": "complete",
                    "content": [{ "type": "text", "text": format!("hello {tenant}") }]
                }
            }))
            .into_response()
        }
        "subscriptions/listen" => {
            let ack = json!({
                "jsonrpc": "2.0",
                "method": "notifications/subscriptions/acknowledged",
                "params": {
                    "notifications": { "toolsListChanged": true },
                    "_meta": { "io.modelcontextprotocol/subscriptionId": id }
                }
            })
            .to_string();
            let ev = json!({
                "jsonrpc": "2.0",
                "method": "notifications/tools/list_changed",
                "params": {
                    "_meta": { "io.modelcontextprotocol/subscriptionId": id }
                }
            })
            .to_string();

            struct DropNotify(Arc<ServerState>);
            impl Drop for DropNotify {
                fn drop(&mut self) {
                    self.0.sub_disconnected.notify_waiters();
                }
            }
            let guard = DropNotify(Arc::clone(&state));
            let s = stream::unfold((0u8, Some(guard)), move |(step, g)| {
                let ack = ack.clone();
                let ev = ev.clone();
                async move {
                    match step {
                        0 => Some((Ok::<Event, Infallible>(Event::default().data(ack)), (1, g))),
                        1 => Some((Ok::<Event, Infallible>(Event::default().data(ev)), (2, g))),
                        _ => {
                            // Keep stream open until client disconnects.
                            tokio::time::sleep(Duration::from_secs(30)).await;
                            let _ = g;
                            None
                        }
                    }
                }
            });
            Sse::new(s).into_response()
        }
        _ => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": error_code::METHOD_NOT_FOUND, "message": "not found" }
            })),
        )
            .into_response(),
    }
}

#[tokio::test]
async fn streamable_http_roundtrip_and_subscription_disconnect() {
    let state = Arc::new(ServerState::default());
    let app = Router::new()
        .route("/mcp", post(mcp_handler))
        .with_state(Arc::clone(&state));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let raw_http = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("reqwest client");
    let mut headers = HeaderMap::new();
    headers.insert("x-api-key", "secret".parse().unwrap());
    let client = new_http_client(
        &Ctx::background(),
        HttpConfig {
            server: "edge".into(),
            endpoint: format!("http://{addr}/mcp"),
            headers,
            http_client: Some(HttpClient::new(Arc::new(ReqwestTransport::new(raw_http)))),
            client: ClientConfig::default(),
            ..Default::default()
        },
    )
    .await
    .expect("connect");

    assert_eq!(
        client.protocol(),
        NegotiatedProtocol::Stateless2026(PROTOCOL_VERSION_2_0.into())
    );
    assert_eq!(client.server_info().unwrap().name, "axum-mcp-2");

    // Tool discovery + Mcp-Param-Tenant header projection over real TCP.
    let tools = client.tools(&Ctx::background()).await.expect("tools");
    assert_eq!(tools[0].name(), "mcp__edge__greet");
    let input = serde_json::value::RawValue::from_string(r#"{"tenant":"acme"}"#.into()).unwrap();
    let res = tools[0]
        .call(&Ctx::background(), &input, None)
        .await
        .expect("call");
    assert_eq!(res.flatten(), "hello acme");

    // Subscriptions over real SSE: dropping Subscription closes TCP stream without sending notifications/cancelled.
    let mut sub = client
        .subscribe(
            &Ctx::background(),
            SubscriptionFilter {
                tools_list_changed: Some(true),
                ..Default::default()
            },
        )
        .await
        .expect("subscribe");
    assert_eq!(sub.acknowledged().tools_list_changed, Some(true));
    let ev = sub.recv(&Ctx::background()).await.expect("ev").expect("ok");
    assert!(matches!(ev, SubscriptionEvent::ToolsListChanged));

    drop(sub);
    tokio::time::timeout(Duration::from_secs(3), state.sub_disconnected.notified())
        .await
        .expect("server observed SSE disconnect");
    assert!(
        !state.saw_cancelled_notif.load(Ordering::SeqCst),
        "HTTP transport must cancel subscriptions by closing stream, not via notifications/cancelled"
    );

    // Unused BTreeMap sanity check for prompt API ergonomics.
    let _ = BTreeMap::<String, String>::new();
    client.close().expect("close");
}
