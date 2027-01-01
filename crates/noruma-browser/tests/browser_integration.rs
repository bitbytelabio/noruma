//! Hermetic unit tests, mock CDP WebSocket server integration tests, and an opt-in
//! (`#[ignore]`) live ShardX multi-profile smoke test for `noruma-browser`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use futures::{SinkExt as _, StreamExt as _};
use noruma_browser::cdp::CdpClient;
use noruma_browser::profiles::{
    NOISE_VECTORS, ProfileStore, normalize_import_cookies, validate_alias, validate_noise_vectors,
    write_secret_json,
};
use noruma_browser::session::{BrowserManager, BrowserOptions, check_origin_policy};
use noruma_browser::shardx::Profile;
use noruma_browser::snapshot::build_snapshot;
use noruma_browser::tls::{TrustedCaConfig, validate_spki_hash};
use noruma_llm::context::Ctx;
use noruma_llm::types::ContentBlock;
use noruma_permission::pipeline::{Behavior, Context as PermissionContext, Decision};
use noruma_tool::tool::{Tool, ToolContext, ToolResult};
use rustls::pki_types::pem::PemObject as _;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use serde_json::value::RawValue;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_tungstenite::accept_async;
use tokio_tungstenite::tungstenite::Message;

const TLS_FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../noruma-tool/tests/fixtures/tls"
);
const FIXTURE_CA_SPKI: &str = "yudAL4C8Yqbhi/j4MceZDj6+2Ag5QrcEowNTOPw5JLk=";

// ---------------------------------------------------------------- Mock CDP Server

#[derive(Clone, Debug)]
struct RecordedCall {
    method: String,
    params: Value,
    session_id: Option<String>,
}

struct MockCdpState {
    calls: Vec<RecordedCall>,
    cookies: Vec<Value>,
    storage: HashMap<String, String>,
    motion_enabled: bool,
    delay_ms_by_method: HashMap<String, u64>,
    next_target_seq: u64,
    event_tx: Option<mpsc::UnboundedSender<Value>>,
}

impl Default for MockCdpState {
    fn default() -> Self {
        Self {
            calls: Vec::new(),
            cookies: Vec::new(),
            storage: HashMap::new(),
            motion_enabled: true,
            delay_ms_by_method: HashMap::new(),
            next_target_seq: 1,
            event_tx: None,
        }
    }
}

struct MockCdpServer {
    ws_url: String,
    state: Arc<Mutex<MockCdpState>>,
    handle: tokio::task::JoinHandle<()>,
}

impl MockCdpServer {
    async fn start(motion_enabled: bool) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock CDP");
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(Mutex::new(MockCdpState {
            motion_enabled,
            ..MockCdpState::default()
        }));
        let server_state = Arc::clone(&state);

        let handle = tokio::spawn(async move {
            let Ok((stream, _)) = listener.accept().await else {
                return;
            };
            let Ok(ws) = accept_async(stream).await else {
                return;
            };
            let (mut sink, mut rx) = ws.split();
            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<Value>();
            server_state.lock().unwrap().event_tx = Some(ev_tx.clone());

            let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();
            let writer = tokio::spawn(async move {
                while let Some(msg) = out_rx.recv().await {
                    if sink.send(Message::Text(msg.into())).await.is_err() {
                        break;
                    }
                }
            });

            let fwd_tx = out_tx.clone();
            let ev_fwd = tokio::spawn(async move {
                while let Some(ev) = ev_rx.recv().await {
                    if fwd_tx.send(ev.to_string()).is_err() {
                        break;
                    }
                }
            });

            while let Some(Ok(frame)) = rx.next().await {
                let Message::Text(text) = frame else {
                    continue;
                };
                let Ok(req) = serde_json::from_str::<Value>(text.as_str()) else {
                    continue;
                };
                let id = req.get("id").and_then(Value::as_u64).unwrap_or(0);
                let method = req
                    .get("method")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let params = req.get("params").cloned().unwrap_or_else(|| json!({}));
                let session_id = req
                    .get("sessionId")
                    .and_then(Value::as_str)
                    .map(str::to_owned);

                let delay_ms = {
                    let mut st = server_state.lock().unwrap();
                    st.calls.push(RecordedCall {
                        method: method.clone(),
                        params: params.clone(),
                        session_id: session_id.clone(),
                    });
                    st.delay_ms_by_method.get(&method).copied().unwrap_or(0)
                };

                let st_clone = Arc::clone(&server_state);
                let out = out_tx.clone();
                let ev_sender = ev_tx.clone();
                tokio::spawn(async move {
                    if delay_ms > 0 {
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    }
                    // Like Chrome, the closed event precedes the handleJavaScriptDialog reply.
                    if method == "Page.handleJavaScriptDialog"
                        && let Some(sid) = session_id.as_deref()
                    {
                        let _ = out.send(
                            json!({
                                "method": "Page.javascriptDialogClosed",
                                "sessionId": sid,
                                "params": { "result": params["accept"], "userInput": "" },
                            })
                            .to_string(),
                        );
                    }
                    let resp = handle_mock_cdp(
                        &st_clone,
                        id,
                        &method,
                        &params,
                        session_id.as_deref(),
                        &ev_sender,
                    );
                    let _ = out.send(resp.to_string());
                });
            }

            ev_fwd.abort();
            writer.abort();
        });

        Self {
            ws_url: format!("ws://{addr}/devtools/browser/mock"),
            state,
            handle,
        }
    }

    fn push_event(&self, ev: Value) {
        if let Some(tx) = self.state.lock().unwrap().event_tx.as_ref() {
            let _ = tx.send(ev);
        }
    }

    fn recorded_methods(&self) -> Vec<String> {
        self.state
            .lock()
            .unwrap()
            .calls
            .iter()
            .map(|c| c.method.clone())
            .collect()
    }
}

impl Drop for MockCdpServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

fn handle_mock_cdp(
    state: &Arc<Mutex<MockCdpState>>,
    id: u64,
    method: &str,
    params: &Value,
    session_id: Option<&str>,
    ev_tx: &mpsc::UnboundedSender<Value>,
) -> Value {
    let ok = |res: Value| json!({ "id": id, "result": res });
    let err = |code: i64, msg: &str| json!({ "id": id, "error": { "code": code, "message": msg } });

    if method.starts_with("Motion.") {
        let enabled = state.lock().unwrap().motion_enabled;
        if !enabled {
            return err(-32601, &format!("'{method}' wasn't found"));
        }
        return match method {
            "Motion.setOrientation" => ok(json!({
                "angle": params["angle"],
                "type": "landscape-primary",
                "screenWidth": 844,
                "screenHeight": 390,
                "durationMs": 120.0,
            })),
            _ => ok(json!({ "durationMs": 42.5 })),
        };
    }

    match method {
        "Target.getTargets" => ok(json!({
            "targetInfos": [{
                "targetId": "T1",
                "type": "page",
                "title": "Mock Home",
                "url": "https://example.com/"
            }]
        })),
        "Target.createTarget" => {
            let mut st = state.lock().unwrap();
            st.next_target_seq += 1;
            let tid = format!("T{}", st.next_target_seq);
            ok(json!({ "targetId": tid }))
        }
        "Target.attachToTarget" => {
            let tid = params["targetId"].as_str().unwrap_or("T1");
            ok(json!({ "sessionId": format!("S-{tid}") }))
        }
        "Target.activateTarget" | "Target.closeTarget" => ok(json!({ "success": true })),
        "Page.enable"
        | "Runtime.enable"
        | "Network.enable"
        | "DOM.enable"
        | "Accessibility.enable"
        | "Log.enable"
        | "DOM.scrollIntoViewIfNeeded"
        | "Input.dispatchMouseEvent"
        | "Input.insertText"
        | "Input.dispatchKeyEvent"
        | "Input.dispatchTouchEvent"
        | "Page.handleJavaScriptDialog"
        | "Network.setExtraHTTPHeaders"
        | "Emulation.setDeviceMetricsOverride"
        | "Security.setIgnoreCertificateErrors"
        | "Browser.close" => ok(json!({})),
        "Page.navigate" => {
            let url = params["url"].as_str().unwrap_or("about:blank");
            if let Some(sid) = session_id {
                let _ = ev_tx.send(json!({
                    "method": "Page.loadEventFired",
                    "sessionId": sid,
                    "params": { "timestamp": 1.0 }
                }));
            }
            ok(json!({ "frameId": "F1", "url": url }))
        }
        "Page.reload" => {
            if let Some(sid) = session_id {
                let _ = ev_tx.send(json!({
                    "method": "Page.frameNavigated",
                    "sessionId": sid,
                    "params": { "frame": { "id": "F1", "url": "https://example.com/" } }
                }));
            }
            ok(json!({}))
        }
        "Page.getNavigationHistory" => ok(json!({
            "currentIndex": 1,
            "entries": [
                { "id": 10, "url": "https://example.com/start", "title": "Start" },
                { "id": 11, "url": "https://example.com/page2", "title": "Page 2" }
            ]
        })),
        "Page.navigateToHistoryEntry" => {
            if let Some(sid) = session_id {
                let _ = ev_tx.send(json!({
                    "method": "Page.frameNavigated",
                    "sessionId": sid,
                    "params": { "frame": { "id": "F1", "url": "https://example.com/start" } }
                }));
            }
            ok(json!({}))
        }
        "Page.getLayoutMetrics" => ok(json!({
            "cssVisualViewport": {
                "pageX": 0, "pageY": 0, "clientWidth": 1280, "clientHeight": 800
            },
            "cssContentSize": { "x": 0, "y": 0, "width": 1280, "height": 800 }
        })),
        "Accessibility.getFullAXTree" => ok(json!({
            "nodes": [
                {
                    "nodeId": "1",
                    "role": { "value": "RootWebArea" },
                    "name": { "value": "Mock Login" },
                    "childIds": ["2", "3", "4"]
                },
                {
                    "nodeId": "2",
                    "parentId": "1",
                    "role": { "value": "textbox" },
                    "name": { "value": "Email" },
                    "backendDOMNodeId": 101,
                    "properties": [{ "name": "focused", "value": { "value": true } }]
                },
                {
                    "nodeId": "3",
                    "parentId": "1",
                    "role": { "value": "button" },
                    "name": { "value": "Sign In" },
                    "backendDOMNodeId": 102
                },
                {
                    "nodeId": "4",
                    "parentId": "1",
                    "ignored": true,
                    "role": { "value": "generic" },
                    "childIds": []
                }
            ]
        })),
        "DOM.getBoxModel" => ok(json!({
            "model": {
                "border": [100.0, 200.0, 260.0, 200.0, 260.0, 240.0, 100.0, 240.0]
            }
        })),
        "DOM.resolveNode" => ok(json!({
            "object": { "objectId": "OBJ-1" }
        })),
        "Runtime.callFunctionOn" => {
            let decl = params["functionDeclaration"].as_str().unwrap_or("");
            if decl.contains("this.options") {
                ok(json!({ "result": { "value": ["opt_b"] } }))
            } else if decl.contains("outerHTML") {
                ok(json!({ "result": { "value": "<button>Sign In</button>" } }))
            } else if decl.contains("innerText") {
                ok(json!({ "result": { "value": "Sign In" } }))
            } else {
                ok(json!({ "result": { "value": null } }))
            }
        }
        "Runtime.evaluate" => {
            let expr = params["expression"].as_str().unwrap_or("");
            if expr.contains("location.href") {
                ok(json!({
                    "result": { "value": { "url": "https://example.com/login", "title": "Mock Login" } }
                }))
            } else if expr.contains("getBoundingClientRect") {
                ok(json!({
                    "result": { "value": { "left": 10.0, "top": 20.0, "width": 120.0, "height": 30.0 } }
                }))
            } else if expr.contains("localStorage.setItem") {
                state
                    .lock()
                    .unwrap()
                    .storage
                    .insert("theme".into(), "dark".into());
                ok(json!({ "result": { "value": true } }))
            } else if expr.contains("localStorage.getItem") {
                let v = state.lock().unwrap().storage.get("theme").cloned();
                ok(json!({ "result": { "value": v } }))
            } else if expr.contains("localStorage") && expr.contains("s.length") {
                let map = state.lock().unwrap().storage.clone();
                ok(json!({ "result": { "value": map } }))
            } else if expr.contains("Boolean(") {
                ok(json!({ "result": { "value": true } }))
            } else if expr == "1 + 41" {
                ok(json!({ "result": { "value": 42 } }))
            } else if expr == "await answer()" && params["replMode"] != true {
                let said = "SyntaxError: await is only valid in async functions and the top level bodies of modules";
                ok(json!({ "exceptionDetails": { "exception": { "description": said } } }))
            } else if expr == "await answer()" {
                ok(json!({ "result": { "value": "answered" } }))
            } else if expr.contains("innerText") {
                ok(json!({ "result": { "value": "Hello Mock Page" } }))
            } else if expr.contains("outerHTML") {
                ok(json!({ "result": { "value": "<html><body>Hello</body></html>" } }))
            } else {
                ok(json!({ "result": { "value": "ok" } }))
            }
        }
        "Page.captureScreenshot" => {
            // 1x1 valid PNG bytes base64-encoded.
            let png = BASE64.encode([
                0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
                0x44, 0x52,
            ]);
            ok(json!({ "data": png }))
        }
        "Storage.getCookies" | "Network.getCookies" => {
            let cookies = state.lock().unwrap().cookies.clone();
            ok(json!({ "cookies": cookies }))
        }
        "Storage.setCookies" | "Network.setCookies" => {
            if let Some(arr) = params["cookies"].as_array() {
                let mut st = state.lock().unwrap();
                for c in arr {
                    let name = c["name"].as_str().unwrap_or("");
                    st.cookies.retain(|e| e["name"].as_str() != Some(name));
                    st.cookies.push(c.clone());
                }
            }
            ok(json!({}))
        }
        "Network.deleteCookies" => {
            let name = params["name"].as_str().unwrap_or("");
            state
                .lock()
                .unwrap()
                .cookies
                .retain(|e| e["name"].as_str() != Some(name));
            ok(json!({}))
        }
        "Network.clearBrowserCookies" | "Storage.clearCookies" => {
            state.lock().unwrap().cookies.clear();
            ok(json!({}))
        }
        "Network.getResponseBody" => ok(json!({
            "body": r#"{"status":"ok"}"#,
            "base64Encoded": false
        })),
        "Test.echo" => ok(params.clone()),
        "Test.bigFrame" => {
            let payload = "A".repeat(2 * 1024 * 1024);
            ok(json!({ "size": payload.len(), "data": payload }))
        }
        other => ok(json!({ "echo_method": other })),
    }
}

async fn run_tool(tool: &Tool, tc: Option<&ToolContext>, body: Value) -> ToolResult {
    let raw = RawValue::from_string(body.to_string()).unwrap();
    tool.call(&Ctx::background(), &raw, tc).await.unwrap()
}

fn temp_dir(label: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!(
        "noruma-browser-test-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

// ---------------------------------------------------------------- Unit Tests

#[test]
fn profile_store_aliases_noise_validation_and_cookie_jar() {
    let dir = temp_dir("profiles");
    let store = ProfileStore::new(Some(dir.join("cache")), Some(dir.clone()));

    // Noise allowlist validation prevents `shardx::Profile::set_noise` panics.
    assert_eq!(
        validate_noise_vectors(&["canvas".into(), "webgl".into(), "canvas".into()]).unwrap(),
        vec!["canvas", "webgl"]
    );
    assert!(validate_noise_vectors(&["bogus_vector".into()]).is_err());
    assert_eq!(NOISE_VECTORS.len(), 6);

    // Alias validation rejects unsafe / traversal names.
    assert!(validate_alias("work-1.eu").is_ok());
    assert!(validate_alias("").is_err());
    assert!(validate_alias("../evil").is_err());
    assert!(validate_alias("a/b").is_err());

    // Save custom profile + alias + update + delete lifecycle.
    let profile = Profile::new(
        json!({
            "name": "p1",
            "navigator": { "platform": "MacIntel" }
        }),
        Some("deadbeef01".into()),
    );
    store.save_custom_profile(&profile, Some("work")).unwrap();

    let (opened, alias) = store.open_profile("work").unwrap();
    assert_eq!(opened.id, "deadbeef01");
    assert_eq!(alias.as_deref(), Some("work"));

    let (updated, renamed) = store
        .update_profile(
            "work",
            Some(&["canvas".into(), "audio".into()]),
            Some(json!({ "timezone": "UTC" })),
            Some("work-main"),
        )
        .unwrap();
    assert_eq!(updated.id, "deadbeef01");
    assert_eq!(renamed.as_deref(), Some("work-main"));
    assert_eq!(updated.config["noise"]["canvas"]["enabled"], json!(true));
    assert_eq!(updated.config["noise"]["webgl"]["enabled"], json!(false));
    assert_eq!(updated.config["timezone"], json!("UTC"));

    // Delete removes folder + alias.
    assert_eq!(store.delete_profile("work-main").unwrap(), "deadbeef01");
    assert!(store.open_profile("work-main").is_err());

    // Cookie JSON normalization (EditThisCookie + wrapper format) + 0600 permissions.
    let cookies = normalize_import_cookies(&json!({
        "cookies": [{
            "name": "sid",
            "value": "abc",
            "domain": ".example.com",
            "path": "/",
            "secure": true,
            "httpOnly": true,
            "sameSite": "no_restriction",
            "expirationDate": 1_893_456_000.0
        }]
    }))
    .unwrap();
    assert_eq!(cookies.len(), 1);
    assert_eq!(cookies[0]["sameSite"], json!("None"));
    assert_eq!(cookies[0]["expires"], json!(1_893_456_000.0));

    let jar = dir.join("cookies.json");
    write_secret_json(&jar, &Value::Array(cookies)).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(&jar).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn snapshot_formats_ax_tree_and_assigns_refs() {
    let ax = json!({
        "nodes": [
            {
                "nodeId": "root",
                "role": { "value": "RootWebArea" },
                "name": { "value": "Example" },
                "childIds": ["wrap", "btn"]
            },
            {
                "nodeId": "wrap",
                "parentId": "root",
                "role": { "value": "generic" },
                "childIds": ["inp"]
            },
            {
                "nodeId": "inp",
                "parentId": "wrap",
                "role": { "value": "textbox" },
                "name": { "value": "Search" },
                "value": { "value": "rust" },
                "backendDOMNodeId": 44,
                "properties": [{ "name": "focused", "value": { "value": true } }]
            },
            {
                "nodeId": "btn",
                "parentId": "root",
                "role": { "value": "button" },
                "name": { "value": "Go" },
                "backendDOMNodeId": 55
            }
        ]
    });

    let snap = build_snapshot(&ax, true, 4096);
    assert_eq!(snap.total_refs, 2);
    assert_eq!(snap.refs.get("@e1"), Some(&44));
    assert_eq!(snap.refs.get("@e2"), Some(&55));
    assert!(snap.text.contains("textbox \"Search\" [@e1]"));
    assert!(snap.text.contains("button \"Go\" [@e2]"));
    assert!(!snap.text.contains("generic"));
}

#[test]
fn origin_policy_enforces_allow_and_block() {
    let allowed = vec!["https://*.example.com".into(), "localhost:8080".into()];
    let blocked = vec!["https://evil.example.com".into()];

    assert!(check_origin_policy("about:blank", &allowed, &blocked).is_ok());
    assert!(check_origin_policy("https://app.example.com/home", &allowed, &blocked).is_ok());
    assert!(check_origin_policy("http://localhost:8080/api", &allowed, &blocked).is_ok());
    // Blocked overrides allowed.
    assert!(check_origin_policy("https://evil.example.com/", &allowed, &blocked).is_err());
    // Unlisted origin denied when allowlist is non-empty.
    assert!(check_origin_policy("https://other.org/", &allowed, &blocked).is_err());
}

#[test]
fn browser_tool_permissions_and_read_only_classification() {
    let mgr = BrowserManager::new(BrowserOptions::default());
    let tool = mgr.tool();
    let pc = PermissionContext::default();

    let raw = |s: &str| RawValue::from_string(s.to_owned()).unwrap();

    // Read actions auto-allow.
    assert_eq!(
        tool.check_permissions(&Ctx::background(), &raw(r#"{"action":"snapshot"}"#), &pc),
        Decision::allow()
    );
    assert_eq!(
        tool.check_permissions(&Ctx::background(), &raw(r#"{"action":"screenshot"}"#), &pc),
        Decision::allow()
    );

    // Screenshot with file write path requires confirmation.
    let ss_save = tool.check_permissions(
        &Ctx::background(),
        &raw(r#"{"action":"screenshot","path":"/tmp/out.png"}"#),
        &pc,
    );
    assert_eq!(ss_save.behavior, Behavior::Ask);

    // Mutating actions require confirmation and redact proxy credentials.
    let proxy_dec = tool.check_permissions(
        &Ctx::background(),
        &raw(r#"{"action":"check_proxy","proxy":"socks5://alice:secret@1.2.3.4:1080"}"#),
        &pc,
    );
    assert_eq!(proxy_dec.behavior, Behavior::Ask);
    assert!(!proxy_dec.message.contains("secret"));
    assert!(proxy_dec.message.contains("1.2.3.4:1080"));
}

// ---------------------------------------------------------------- Mock CDP Integration Tests

#[tokio::test]
async fn cdp_client_multiplexing_timeout_cancel_and_large_frame() {
    let srv = MockCdpServer::start(true).await;
    srv.state
        .lock()
        .unwrap()
        .delay_ms_by_method
        .insert("Test.slow".into(), 250);

    let client = CdpClient::connect(&srv.ws_url, Duration::from_secs(5), None)
        .await
        .unwrap();
    let ctx = Ctx::background();

    // Concurrent calls complete out-of-order and route to the right caller.
    let slow = client.call(
        &ctx,
        None,
        "Test.slow",
        json!({ "k": "slow" }),
        Duration::from_secs(5),
    );
    let fast = client.call(
        &ctx,
        None,
        "Test.echo",
        json!({ "k": "fast" }),
        Duration::from_secs(5),
    );
    let (slow_res, fast_res) = tokio::join!(slow, fast);
    assert!(slow_res.is_ok());
    assert_eq!(fast_res.unwrap()["k"], json!("fast"));

    // Large 2 MiB frame works cleanly.
    let big = client
        .call(
            &ctx,
            None,
            "Test.bigFrame",
            json!({}),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
    assert_eq!(big["size"], json!(2 * 1024 * 1024));

    // Timeout works cleanly.
    let to = client
        .call(
            &ctx,
            None,
            "Test.slow",
            json!({}),
            Duration::from_millis(30),
        )
        .await;
    assert!(to.is_err());

    // Ctx cancel aborts in-flight call immediately.
    let (c_ctx, cancel) = ctx.with_cancel();
    let cancel_task = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(25)).await;
        cancel.cancel();
    });
    let cancelled = client
        .call(&c_ctx, None, "Test.slow", json!({}), Duration::from_secs(5))
        .await;
    cancel_task.await.unwrap();
    assert!(cancelled.is_err());

    client.close();
    assert!(client.is_closed());
}

#[tokio::test]
async fn browser_tool_full_flow_motion_fallback_multimodal_and_isolation() {
    let dir = temp_dir("mock-flow");
    let srv_motion = MockCdpServer::start(true).await;
    let srv_plain = MockCdpServer::start(false).await;

    let mgr = BrowserManager::new(BrowserOptions {
        cache_dir: Some(dir.join("cache")),
        profiles_dir: Some(dir.join("profiles")),
        allowed_origins: vec!["https://*.example.com".into()],
        blocked_origins: vec!["https://blocked.example.com".into()],
        human_motion: true,
        ..BrowserOptions::default()
    });
    let tool = mgr.tool();
    let tc = ToolContext {
        working_dir: Some(dir.clone()),
        ..ToolContext::default()
    };

    // 1. Connect two concurrent profiles (one with Motion.*, one plain Chromium).
    let r = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "connect", "profile": "shardx-sim", "url": srv_motion.ws_url }),
    )
    .await;
    assert!(!r.is_error, "connect shardx-sim failed: {}", r.flatten());

    let r = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "connect", "profile": "plain-chrome", "url": srv_plain.ws_url }),
    )
    .await;
    assert!(!r.is_error, "connect plain-chrome failed: {}", r.flatten());

    // 2. Origin policy blocks disallowed & blocked URLs.
    let blocked = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "navigate", "profile": "shardx-sim", "url": "https://blocked.example.com/" }),
    )
    .await;
    assert!(blocked.is_error);

    let nav = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "navigate", "profile": "shardx-sim", "url": "https://app.example.com/login" }),
    )
    .await;
    assert!(!nav.is_error, "navigate failed: {}", nav.flatten());

    // 3. Snapshot produces @e1/@e2 refs; click & fill with `human: true` use `Motion.*` on shardx-sim.
    let snap = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "snapshot", "profile": "shardx-sim" }),
    )
    .await;
    assert!(!snap.is_error);
    assert!(snap.flatten().contains("@e1"));
    assert!(snap.flatten().contains("@e2"));

    let click_motion = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "click", "profile": "shardx-sim", "ref": "@e2", "human": true }),
    )
    .await;
    assert!(
        !click_motion.is_error,
        "click motion failed: {}",
        click_motion.flatten()
    );
    assert!(click_motion.flatten().contains("\"motion\": true"));

    let fill_motion = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "fill", "profile": "shardx-sim", "ref": "@e1", "value": "alice@example.com", "human": true }),
    )
    .await;
    assert!(!fill_motion.is_error);

    let touch_pinch = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "touch", "profile": "shardx-sim", "gesture": "pinch", "x": 150.0, "y": 250.0, "scale": 1.5 }),
    )
    .await;
    assert!(!touch_pinch.is_error);

    let recorded = srv_motion.state.lock().unwrap().calls.clone();
    let motion_methods: Vec<&str> = recorded.iter().map(|c| c.method.as_str()).collect();
    assert!(motion_methods.contains(&"Motion.createPointer"));
    assert!(motion_methods.contains(&"Motion.glideTo"));
    assert!(motion_methods.contains(&"Motion.tap"));
    assert!(motion_methods.contains(&"Motion.enterText"));
    assert!(motion_methods.contains(&"Motion.pinch"));
    // Verify Motion.* commands target the attached page sessionId (not browser target) and pass exact wire params.
    let tap_call = recorded.iter().find(|c| c.method == "Motion.tap").unwrap();
    assert_eq!(tap_call.session_id.as_deref(), Some("S-T1"));
    assert_eq!(tap_call.params["button"], json!("left"));
    assert_eq!(tap_call.params["clickCount"], json!(1));
    let text_call = recorded
        .iter()
        .find(|c| c.method == "Motion.enterText")
        .unwrap();
    assert_eq!(text_call.session_id.as_deref(), Some("S-T1"));
    assert_eq!(text_call.params["text"], json!("alice@example.com"));

    // 4. On plain-chrome where Motion.* returns -32601, click transparently falls back to Input.dispatchMouseEvent!
    let _ = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "snapshot", "profile": "plain-chrome" }),
    )
    .await;
    let click_fallback = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "click", "profile": "plain-chrome", "ref": "@e2", "human": true }),
    )
    .await;
    assert!(
        !click_fallback.is_error,
        "fallback click failed: {}",
        click_fallback.flatten()
    );
    assert!(click_fallback.flatten().contains("\"motion\": false"));
    assert!(
        srv_plain
            .recorded_methods()
            .iter()
            .any(|m| m == "Input.dispatchMouseEvent")
    );

    // 5. Screenshot returns multimodal ContentBlock::Image AND saves file when `path` is given.
    let ss = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "screenshot", "profile": "shardx-sim", "path": "shot.png" }),
    )
    .await;
    assert!(!ss.is_error);
    assert!(
        ss.content
            .iter()
            .any(|b| matches!(b, ContentBlock::Image { .. }))
    );
    assert!(dir.join("shot.png").exists());

    // 6. Multi-profile cookie isolation + JSON export/import.
    let set_c = run_tool(
        &tool,
        Some(&tc),
        json!({
            "action": "cookies",
            "profile": "shardx-sim",
            "op": "set",
            "name": "session_token",
            "value": "secret-a",
            "domain": "example.com"
        }),
    )
    .await;
    assert!(!set_c.is_error);

    let cookies_a = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "cookies", "profile": "shardx-sim", "op": "get" }),
    )
    .await;
    assert!(cookies_a.flatten().contains("secret-a"));

    let cookies_b = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "cookies", "profile": "plain-chrome", "op": "get" }),
    )
    .await;
    assert!(!cookies_b.flatten().contains("secret-a"));

    // Export from profile A and import into profile B.
    let exp = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "cookies", "profile": "shardx-sim", "op": "export", "path": "jar.json" }),
    )
    .await;
    assert!(!exp.is_error);
    assert!(dir.join("jar.json").exists());

    let imp = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "cookies", "profile": "plain-chrome", "op": "import", "path": "jar.json" }),
    )
    .await;
    assert!(!imp.is_error);
    let cookies_b_after = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "cookies", "profile": "plain-chrome", "op": "get" }),
    )
    .await;
    assert!(cookies_b_after.flatten().contains("secret-a"));

    // 7. Storage, evaluate, tabs, console, network + getResponseBody, dialog, raw cdp.
    let _ = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "storage", "profile": "shardx-sim", "op": "set", "key": "theme", "value": "dark" }),
    )
    .await;
    let st_get = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "storage", "profile": "shardx-sim", "op": "get", "key": "theme" }),
    )
    .await;
    assert!(st_get.flatten().contains("dark"));

    let eval_res = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "evaluate", "profile": "shardx-sim", "expression": "1 + 41" }),
    )
    .await;
    assert_eq!(eval_res.flatten().trim(), "42");
    let awaited = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "evaluate", "profile": "shardx-sim", "expression": "await answer()" }),
    )
    .await;
    assert_eq!(awaited.flatten().trim(), "\"answered\"");

    // Push console, network, and dialog events from the mock server.
    srv_motion.push_event(json!({
        "method": "Runtime.consoleAPICalled",
        "sessionId": "S-T1",
        "params": { "type": "error", "args": [{ "value": "boom!" }] }
    }));
    srv_motion.push_event(json!({
        "method": "Network.requestWillBeSent",
        "sessionId": "S-T1",
        "params": { "requestId": "R1", "request": { "url": "https://app.example.com/api", "method": "GET" } }
    }));
    srv_motion.push_event(json!({
        "method": "Network.responseReceived",
        "sessionId": "S-T1",
        "params": { "requestId": "R1", "response": { "status": 200, "statusText": "OK", "mimeType": "application/json" } }
    }));
    srv_motion.push_event(json!({
        "method": "Page.javascriptDialogOpening",
        "sessionId": "S-T1",
        "params": { "type": "confirm", "message": "Proceed?", "url": "https://app.example.com/" }
    }));
    tokio::time::sleep(Duration::from_millis(50)).await;

    let cons = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "console", "profile": "shardx-sim", "level": "error" }),
    )
    .await;
    assert!(cons.flatten().contains("boom!"));

    let net = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "network", "profile": "shardx-sim", "filter": "/api" }),
    )
    .await;
    assert!(net.flatten().contains("\"status\": 200"));

    let net_body = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "network", "profile": "shardx-sim", "request_id": "R1" }),
    )
    .await;
    assert!(net_body.flatten().contains("status"));

    let dlg = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "handle_dialog", "profile": "shardx-sim", "accept": true }),
    )
    .await;
    assert!(dlg.flatten().contains("Proceed?"));

    // Multi-tab lifecycle.
    let nt = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "new_tab", "profile": "shardx-sim", "url": "https://app.example.com/tab2" }),
    )
    .await;
    assert!(!nt.is_error);
    let tabs = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "tabs", "profile": "shardx-sim" }),
    )
    .await;
    assert!(tabs.flatten().contains("T2"));

    // Raw CDP escape hatch.
    let raw_cdp = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "cdp", "profile": "shardx-sim", "method": "Test.echo", "params": { "ping": 7 } }),
    )
    .await;
    assert!(raw_cdp.flatten().contains("\"ping\": 7"));

    // Shutdown cleanly tears down all profiles.
    mgr.shutdown();
    let after = run_tool(&tool, Some(&tc), json!({ "action": "tabs" })).await;
    assert!(after.is_error);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn open_dialog_fails_page_actions_fast_until_handled() {
    let dir = temp_dir("dialog");
    let srv = MockCdpServer::start(true).await;
    let mgr = BrowserManager::new(BrowserOptions {
        cache_dir: Some(dir.join("cache")),
        profiles_dir: Some(dir.join("profiles")),
        allowed_origins: vec!["https://*.example.com".into()],
        ..BrowserOptions::default()
    });
    let tool = mgr.tool();
    let tc = ToolContext {
        working_dir: Some(dir.clone()),
        ..ToolContext::default()
    };

    let r = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "connect", "profile": "dlg-sim", "url": srv.ws_url }),
    )
    .await;
    assert!(!r.is_error, "connect failed: {}", r.flatten());

    // A navigation that raises `beforeunload` is aborted when the dialog opens, not at its timeout.
    srv.state
        .lock()
        .unwrap()
        .delay_ms_by_method
        .insert("Page.navigate".into(), 10_000);
    let started = Instant::now();
    let (nav, ()) = tokio::join!(
        run_tool(
            &tool,
            Some(&tc),
            json!({ "action": "navigate", "profile": "dlg-sim", "url": "https://app.example.com/logout", "timeout": 30 }),
        ),
        async {
            tokio::time::sleep(Duration::from_millis(150)).await;
            srv.push_event(json!({
                "method": "Page.javascriptDialogOpening",
                "sessionId": "S-T1",
                "params": { "type": "beforeunload", "message": "", "url": "https://app.example.com/edit" }
            }));
        }
    );
    assert!(nav.is_error, "navigate should fail: {}", nav.flatten());
    assert!(nav.flatten().contains("beforeunload"), "{}", nav.flatten());
    assert!(nav.flatten().contains("handle_dialog"), "{}", nav.flatten());
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "navigate must abort on dialog open, took {:?}",
        started.elapsed()
    );

    // While the dialog is open, page actions fail without sending anything to the page.
    let blocked = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "evaluate", "profile": "dlg-sim", "expression": "1 + 41" }),
    )
    .await;
    assert!(blocked.is_error);
    assert!(blocked.flatten().contains("beforeunload"));
    assert!(
        !srv.state
            .lock()
            .unwrap()
            .calls
            .iter()
            .any(|c| c.params["expression"] == "1 + 41"),
        "the dialog pre-check must not send the evaluate to the page"
    );

    let dlg = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "handle_dialog", "profile": "dlg-sim", "accept": true }),
    )
    .await;
    assert!(!dlg.is_error, "handle_dialog failed: {}", dlg.flatten());
    assert!(dlg.flatten().contains("beforeunload"), "{}", dlg.flatten());

    let eval_res = run_tool(
        &tool,
        Some(&tc),
        json!({ "action": "evaluate", "profile": "dlg-sim", "expression": "1 + 41" }),
    )
    .await;
    assert_eq!(eval_res.flatten().trim(), "42");

    mgr.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------- Trusted CA & MITM TLS Tests

/// A manager connected to `server` as profile `p`, and its tool.
async fn connected(server: &MockCdpServer) -> (Arc<BrowserManager>, Tool) {
    let mgr = BrowserManager::new(BrowserOptions {
        default_timeout: Duration::from_secs(5),
        human_motion: false,
        ..BrowserOptions::default()
    });
    let tool = mgr.tool();
    let connect = json!({ "action": "connect", "profile": "p", "url": server.ws_url });
    let out = run_tool(&tool, None, connect).await;
    assert!(!out.is_error, "{}", out.flatten());
    (mgr, tool)
}

/// Runs `body` until its result satisfies `done`: events arrive on their own.
async fn eventually(tool: &Tool, body: Value, done: impl Fn(&str, bool) -> bool) -> String {
    let until = Instant::now() + Duration::from_secs(5);
    loop {
        let out = run_tool(tool, None, body.clone()).await;
        if done(&out.flatten(), out.is_error) || Instant::now() > until {
            return out.flatten();
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn events_of_a_foreign_session_leave_the_tab_alone() {
    let server = MockCdpServer::start(false).await;
    let (_mgr, tool) = connected(&server).await;
    // A session the host attached itself, on this page or on a pop-up.
    server.push_event(json!({
        "method": "Page.javascriptDialogOpening",
        "sessionId": "HOST",
        "params": { "type": "alert", "message": "hi", "url": "https://other.test/" }
    }));
    server.push_event(json!({
        "method": "Runtime.consoleAPICalled",
        "sessionId": "S-T1",
        "params": { "type": "log", "args": [{ "value": "own" }] }
    }));
    let console = eventually(&tool, json!({ "action": "console" }), |out, _| {
        out.contains("own")
    })
    .await;
    assert!(console.contains("own"), "{console}");
    let out = run_tool(&tool, None, json!({ "action": "get_text" })).await;
    assert!(!out.is_error, "{}", out.flatten());
}

#[tokio::test]
async fn refs_end_with_their_document() {
    let server = MockCdpServer::start(false).await;
    let (_mgr, tool) = connected(&server).await;
    let click = json!({ "action": "click", "ref": "@e2" });
    run_tool(&tool, None, json!({ "action": "snapshot" })).await;
    let out = run_tool(&tool, None, click.clone()).await;
    assert!(!out.is_error, "{}", out.flatten());
    // The page went elsewhere by itself: node 102 is another element now.
    server.push_event(json!({
        "method": "Page.frameNavigated",
        "sessionId": "S-T1",
        "params": { "frame": { "id": "F1", "url": "https://example.com/next" } }
    }));
    let out = eventually(&tool, click, |_, failed| failed).await;
    assert!(out.contains("unknown element ref"), "{out}");
}

#[tokio::test]
async fn network_log_keeps_the_status_of_a_redirect() {
    let server = MockCdpServer::start(false).await;
    let (_mgr, tool) = connected(&server).await;
    let sent = |url: &str, redirect: Value| {
        json!({
            "method": "Network.requestWillBeSent",
            "sessionId": "S-T1",
            "params": {
                "requestId": "R1",
                "request": { "url": url, "method": "GET" },
                "redirectResponse": redirect
            }
        })
    };
    server.push_event(sent("https://example.com/login", Value::Null));
    server.push_event(sent(
        "https://example.com/home",
        json!({ "status": 302, "statusText": "Found", "mimeType": "" }),
    ));
    let log = eventually(&tool, json!({ "action": "network" }), |out, _| {
        out.contains("/home")
    })
    .await;
    let log: Value = serde_json::from_str(&log).unwrap();
    assert_eq!(log["entries"][0]["url"], "https://example.com/login");
    assert_eq!(log["entries"][0]["status"], 302);
    assert_eq!(log["entries"][1]["status"], Value::Null);
}

#[tokio::test]
async fn a_tab_its_page_closed_is_gone() {
    let server = MockCdpServer::start(false).await;
    let (mgr, tool) = connected(&server).await;
    run_tool(&tool, None, json!({ "action": "new_tab" })).await;
    server.push_event(json!({
        "method": "Target.detachedFromTarget",
        "params": { "sessionId": "S-T2", "targetId": "T2" }
    }));
    let text = eventually(&tool, json!({ "action": "tabs" }), |out, _| {
        !out.contains("T2")
    })
    .await;
    assert!(!text.contains("T2"), "{text}");
    let tabs = mgr.session_tabs(None).unwrap();
    assert_eq!((tabs[0].target_id.as_str(), tabs[0].active), ("T1", true));
}

#[tokio::test]
async fn a_dead_session_does_not_block_its_profile() {
    let first = MockCdpServer::start(false).await;
    let (_mgr, tool) = connected(&first).await;
    let second = MockCdpServer::start(false).await;
    let again = json!({ "action": "connect", "profile": "p", "url": second.ws_url });
    let out = run_tool(&tool, None, again.clone()).await;
    assert!(
        out.flatten().contains("already running"),
        "{}",
        out.flatten()
    );
    drop(first);
    let out = eventually(&tool, again, |_, failed| !failed).await;
    assert!(out.contains("cdp_url"), "{out}");
}

#[tokio::test]
async fn a_profile_is_started_once() {
    let (a, b) = (
        MockCdpServer::start(false).await,
        MockCdpServer::start(false).await,
    );
    let mgr = BrowserManager::new(BrowserOptions::default());
    let tool = mgr.tool();
    let connect = |url: &str| {
        let body = json!({ "action": "connect", "profile": "p", "url": url });
        run_tool(&tool, None, body)
    };
    let (one, two) = tokio::join!(connect(&a.ws_url), connect(&b.ws_url));
    assert_ne!(one.is_error, two.is_error, "both runs hold the profile");
}

#[tokio::test]
async fn punctuation_is_not_pressed_as_another_key() {
    let server = MockCdpServer::start(false).await;
    let (_mgr, tool) = connected(&server).await;
    for key in [".", "'", "A"] {
        run_tool(&tool, None, json!({ "action": "press", "key": key })).await;
    }
    let state = server.state.lock().unwrap();
    let codes: Vec<i64> = state
        .calls
        .iter()
        .filter(|c| c.params["type"] == "keyDown")
        .map(|c| c.params["windowsVirtualKeyCode"].as_i64().unwrap())
        .collect();
    // 46 is Delete, 39 the right arrow.
    assert_eq!(codes, [0, 0, 65]);
}

#[test]
fn snapshot_of_a_very_deep_tree() {
    let depth = 50_000;
    let nodes: Vec<Value> = (0..depth)
        .map(|i| {
            json!({
                "nodeId": i.to_string(),
                "role": { "value": "generic" },
                "childIds": [(i + 1).to_string()],
                "parentId": (i > 0).then(|| (i - 1).to_string()),
            })
        })
        .chain([json!({
            "nodeId": depth.to_string(),
            "parentId": (depth - 1).to_string(),
            "role": { "value": "button" },
            "name": { "value": "Deep" },
            "backendDOMNodeId": 7
        })])
        .collect();
    let mut tree = json!({});
    tree["nodes"] = Value::Array(nodes);
    let snap = build_snapshot(&tree, false, 24_000);
    assert_eq!(snap.refs["@e1"], 7);
}

#[test]
fn trusted_ca_spki_matches_openssl_der_pem_bundle_and_launch_args() {
    let dir = temp_dir("trusted-ca");
    let ca_pem_path = std::path::PathBuf::from(format!("{TLS_FIXTURES}/ca.pem"));

    // 1. PEM file produces exact OpenSSL SPKI SHA-256 Base64 pin.
    let cfg = TrustedCaConfig::from_cert_file(&ca_pem_path);
    let resolved = cfg.resolve(None).unwrap();
    assert_eq!(resolved.spki_hashes, vec![FIXTURE_CA_SPKI]);
    assert_eq!(resolved.cert_ders.len(), 1);
    assert_eq!(resolved.pem_blocks.len(), 1);
    assert!(!resolved.ignore_cert_errors);

    // 2. Raw DER certificate file (e.g. Burp Suite `cacert.der`) yields identical SPKI pin.
    let der_path = dir.join("cacert.der");
    std::fs::write(&der_path, &resolved.cert_ders[0]).unwrap();
    let from_der = TrustedCaConfig::from_cert_file(&der_path)
        .resolve(None)
        .unwrap();
    assert_eq!(from_der.spki_hashes, vec![FIXTURE_CA_SPKI]);
    assert_eq!(from_der.cert_ders, resolved.cert_ders);

    // 3. SPKI hash validation normalizes `sha256/` prefixes and rejects invalid pins.
    assert_eq!(
        validate_spki_hash(&format!("sha256/{FIXTURE_CA_SPKI}")).unwrap(),
        FIXTURE_CA_SPKI
    );
    assert_eq!(
        validate_spki_hash(&format!("sha256//{FIXTURE_CA_SPKI}")).unwrap(),
        FIXTURE_CA_SPKI
    );
    assert!(validate_spki_hash("not-base64!!!").is_err());
    assert!(validate_spki_hash(&BASE64.encode([0u8; 16])).is_err());

    // 4. Invalid inputs fail fast (private key, missing path, garbage).
    assert!(
        TrustedCaConfig::from_cert_file(format!("{TLS_FIXTURES}/srv.key"))
            .resolve(None)
            .is_err()
    );
    assert!(
        TrustedCaConfig::from_cert_file("/nonexistent/mitm-ca.pem")
            .resolve(None)
            .is_err()
    );
    assert!(
        TrustedCaConfig::from_pem("not a certificate")
            .resolve(None)
            .is_err()
    );

    // 5. Chromium launch arg injection merges cleanly with existing SPKI flag & deduplicates.
    let other_pin = BASE64.encode([7u8; 32]);
    let merged_cfg = cfg.merge(&TrustedCaConfig {
        spki_hashes: vec![other_pin.clone()],
        ignore_cert_errors: true,
        ..TrustedCaConfig::default()
    });
    let merged_resolved = merged_cfg.resolve(None).unwrap();

    let existing_pin = BASE64.encode([3u8; 32]);
    let mut extra_args = vec![
        "--disable-gpu".to_owned(),
        format!("--ignore-certificate-errors-spki-list={existing_pin},{FIXTURE_CA_SPKI}"),
    ];
    merged_resolved.apply_to_launch_args(&mut extra_args);
    assert_eq!(
        extra_args,
        vec![
            "--disable-gpu".to_owned(),
            format!(
                "--ignore-certificate-errors-spki-list={existing_pin},{FIXTURE_CA_SPKI},{other_pin}"
            ),
            "--ignore-certificate-errors".to_owned(),
        ]
    );

    // 6. Combined PEM bundle writes valid PEM text.
    let bundle_path = dir.join("noruma-trusted-ca.pem");
    assert_eq!(
        merged_resolved.write_pem_bundle(&bundle_path).unwrap(),
        Some(bundle_path.clone())
    );
    let bundle_text = std::fs::read_to_string(&bundle_path).unwrap();
    assert!(bundle_text.contains("-----BEGIN CERTIFICATE-----"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn trusted_ca_persists_in_profile_sidecar_without_polluting_fingerprint() {
    let dir = temp_dir("trusted-ca-profile");
    let mgr = BrowserManager::new(BrowserOptions {
        cache_dir: Some(dir.join("cache")),
        profiles_dir: Some(dir.join("profiles")),
        ..BrowserOptions::default()
    });
    let tool = mgr.tool();

    // Save a custom profile directly without hitting CDN.
    let profile = Profile::new(
        json!({
            "name": "burp-fp",
            "navigator": { "platform": "MacIntel" }
        }),
        Some("ca11cafe01".into()),
    );
    mgr.profiles()
        .save_custom_profile(&profile, Some("mitm"))
        .unwrap();

    // Attach trusted CA via `update_profile` using a single string path.
    let ca_path = format!("{TLS_FIXTURES}/ca.pem");
    let upd = run_tool(
        &tool,
        None,
        json!({
            "action": "update_profile",
            "profile": "mitm",
            "trusted_ca": ca_path,
            "ignore_cert_errors": true
        }),
    )
    .await;
    assert!(!upd.is_error, "update_profile failed: {}", upd.flatten());
    assert!(upd.flatten().contains("\"ignore_cert_errors\": true"));

    // Verify sidecar `noruma_config.json` exists while ShardX's `profile.json` stays untouched.
    let pdir = dir.join("profiles").join("ca11cafe01");
    assert!(pdir.join("noruma_config.json").exists());
    let fp_json = std::fs::read_to_string(pdir.join("profile.json")).unwrap();
    assert!(!fp_json.contains("trusted_ca"));

    // Updating unrelated noise preserves saved trusted_ca.
    let upd_noise = run_tool(
        &tool,
        None,
        json!({ "action": "update_profile", "profile": "mitm", "noise": ["canvas"] }),
    )
    .await;
    assert!(!upd_noise.is_error);
    let listed = run_tool(&tool, None, json!({ "action": "list_profiles" })).await;
    assert!(listed.flatten().contains("ca.pem"));

    // Passing invalid CA file fails fast.
    let bad = run_tool(
        &tool,
        None,
        json!({ "action": "update_profile", "profile": "mitm", "trusted_ca": "/does/not/exist.pem" }),
    )
    .await;
    assert!(bad.is_error);

    // Clearing trusted_ca removes sidecar file.
    let cleared = run_tool(
        &tool,
        None,
        json!({ "action": "update_profile", "profile": "mitm", "trusted_ca": [], "ignore_cert_errors": false }),
    )
    .await;
    assert!(!cleared.is_error);
    assert!(!pdir.join("noruma_config.json").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn wss_cdp_server_enforces_trusted_ca_and_cdp_ignore_cert_errors() {
    let pem = std::fs::read(format!("{TLS_FIXTURES}/srv.pem")).unwrap();
    let key = std::fs::read(format!("{TLS_FIXTURES}/srv.key")).unwrap();
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(&pem)
        .collect::<std::result::Result<_, _>>()
        .unwrap();
    let key = PrivateKeyDer::from_pem_slice(&key).unwrap();
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let tls_cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .unwrap();
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(tls_cfg));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(Mutex::new(MockCdpState::default()));
    let srv_state = Arc::clone(&state);

    let srv_task = tokio::spawn(async move {
        loop {
            let Ok((tcp, _)) = listener.accept().await else {
                return;
            };
            let acc = acceptor.clone();
            let st = Arc::clone(&srv_state);
            tokio::spawn(async move {
                let Ok(tls) = acc.accept(tcp).await else {
                    return;
                };
                let Ok(ws) = accept_async(tls).await else {
                    return;
                };
                let (mut sink, mut rx) = ws.split();
                let (ev_tx, _) = mpsc::unbounded_channel();
                while let Some(Ok(frame)) = rx.next().await {
                    let Message::Text(text) = frame else {
                        continue;
                    };
                    let Ok(req) = serde_json::from_str::<Value>(text.as_str()) else {
                        continue;
                    };
                    let id = req.get("id").and_then(Value::as_u64).unwrap_or(0);
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));
                    let sid = req.get("sessionId").and_then(Value::as_str);
                    st.lock().unwrap().calls.push(RecordedCall {
                        method: method.to_owned(),
                        params: params.clone(),
                        session_id: sid.map(str::to_owned),
                    });
                    let resp = handle_mock_cdp(&st, id, method, &params, sid, &ev_tx);
                    if sink
                        .send(Message::Text(resp.to_string().into()))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
            });
        }
    });

    let wss_url = format!("wss://127.0.0.1:{}/devtools/browser/tls", addr.port());
    let dir = temp_dir("wss-tls");

    // 1. Without trusted_ca, WSS connect to self-signed CA MUST fail.
    let mgr_plain = BrowserManager::new(BrowserOptions {
        cache_dir: Some(dir.join("cache")),
        profiles_dir: Some(dir.join("profiles")),
        ..BrowserOptions::default()
    });
    let r_fail = run_tool(
        &mgr_plain.tool(),
        None,
        json!({ "action": "connect", "url": wss_url }),
    )
    .await;
    assert!(r_fail.is_error, "untrusted CA must fail WSS handshake");

    // 2. With `trusted_ca` pointing to `ca.pem`, WSS connect succeeds and reports SPKI hash.
    let r_trusted = run_tool(
        &mgr_plain.tool(),
        None,
        json!({
            "action": "connect",
            "profile": "ca-pinned",
            "url": wss_url,
            "trusted_ca": format!("{TLS_FIXTURES}/ca.pem")
        }),
    )
    .await;
    assert!(
        !r_trusted.is_error,
        "trusted CA connect failed: {}",
        r_trusted.flatten()
    );
    assert!(r_trusted.flatten().contains(FIXTURE_CA_SPKI));

    let eval_ok = run_tool(
        &mgr_plain.tool(),
        None,
        json!({ "action": "evaluate", "profile": "ca-pinned", "expression": "1 + 41" }),
    )
    .await;
    assert_eq!(eval_ok.flatten().trim(), "42");

    // 3. With `ignore_cert_errors: true`, WSS succeeds AND sends CDP `Security.setIgnoreCertificateErrors`.
    let r_ignore = run_tool(
        &mgr_plain.tool(),
        None,
        json!({
            "action": "connect",
            "profile": "mitm-ignore",
            "url": wss_url,
            "ignore_cert_errors": true
        }),
    )
    .await;
    assert!(
        !r_ignore.is_error,
        "ignore_cert_errors connect failed: {}",
        r_ignore.flatten()
    );
    let recorded = state.lock().unwrap().calls.clone();
    assert!(recorded.iter().any(|c| {
        c.method == "Security.setIgnoreCertificateErrors" && c.params["ignore"] == json!(true)
    }));

    mgr_plain.shutdown();
    srv_task.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------- Live ShardX Smoke Test (opt-in)

#[tokio::test]
#[ignore = "downloads ShardX Chromium binary (~200 MB) and launches real headless browsers; run with `-- --ignored --nocapture`"]
async fn shardx_live_multi_profile_cookie_persistence_and_motion() {
    let dir = temp_dir("shardx-live");
    let mgr = BrowserManager::new(BrowserOptions {
        profiles_dir: Some(dir.join("profiles")),
        headless: true,
        human_motion: true,
        ..BrowserOptions::default()
    });
    let tool = mgr.tool();

    // 1. Create two persistent profiles.
    let a = run_tool(
        &tool,
        None,
        json!({ "action": "create_profile", "name": "smoke-a", "noise": ["canvas", "audio"] }),
    )
    .await;
    assert!(!a.is_error, "create smoke-a failed: {}", a.flatten());

    let b = run_tool(
        &tool,
        None,
        json!({ "action": "create_profile", "name": "smoke-b" }),
    )
    .await;
    assert!(!b.is_error, "create smoke-b failed: {}", b.flatten());

    // 2. Launch both headless, set a cookie in smoke-a, verify isolation from smoke-b.
    let la = run_tool(
        &tool,
        None,
        json!({ "action": "launch", "profile": "smoke-a", "headless": true }),
    )
    .await;
    assert!(!la.is_error, "launch smoke-a failed: {}", la.flatten());

    let lb = run_tool(
        &tool,
        None,
        json!({ "action": "launch", "profile": "smoke-b", "headless": true }),
    )
    .await;
    assert!(!lb.is_error, "launch smoke-b failed: {}", lb.flatten());

    let set_cookie = run_tool(
        &tool,
        None,
        json!({
            "action": "cookies",
            "profile": "smoke-a",
            "op": "set",
            "name": "noruma_persist",
            "value": "profile_a_only",
            "url": "https://example.com/",
            "expires": 1_893_456_000.0
        }),
    )
    .await;
    assert!(
        !set_cookie.is_error,
        "set cookie failed: {}",
        set_cookie.flatten()
    );

    let b_cookies = run_tool(
        &tool,
        None,
        json!({ "action": "cookies", "profile": "smoke-b", "op": "get" }),
    )
    .await;
    assert!(!b_cookies.flatten().contains("profile_a_only"));

    // 3. Close smoke-a cleanly so Chromium flushes user_data_dir, then relaunch and confirm cookie persisted!
    let _ = run_tool(
        &tool,
        None,
        json!({ "action": "close", "profile": "smoke-a" }),
    )
    .await;
    let rela = run_tool(
        &tool,
        None,
        json!({ "action": "launch", "profile": "smoke-a", "headless": true }),
    )
    .await;
    assert!(
        !rela.is_error,
        "relaunch smoke-a failed: {}",
        rela.flatten()
    );

    let a_cookies = run_tool(
        &tool,
        None,
        json!({ "action": "cookies", "profile": "smoke-a", "op": "get" }),
    )
    .await;
    assert!(
        a_cookies.flatten().contains("profile_a_only"),
        "expected persisted cookie across relaunch, got: {}",
        a_cookies.flatten()
    );

    // 4. Screenshot returns multimodal image.
    let ss = run_tool(
        &tool,
        None,
        json!({ "action": "screenshot", "profile": "smoke-a" }),
    )
    .await;
    assert!(!ss.is_error);
    assert!(
        ss.content
            .iter()
            .any(|c| matches!(c, ContentBlock::Image { .. }))
    );

    // 5. Close all & delete temp profiles.
    mgr.shutdown_async().await;
    let _ = run_tool(
        &tool,
        None,
        json!({ "action": "delete_profile", "profile": "smoke-a" }),
    )
    .await;
    let _ = run_tool(
        &tool,
        None,
        json!({ "action": "delete_profile", "profile": "smoke-b" }),
    )
    .await;
    let _ = std::fs::remove_dir_all(&dir);
}
