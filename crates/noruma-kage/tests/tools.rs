//! End to end: a local HTTP target, traffic recorded through the kage proxy, every tool called
//! the way the agent calls it.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use noruma_kage::{KageConfig, KageHandle, KageRuntime, ScopePolicy, tools};
use noruma_llm::context::Ctx;
use noruma_permission::{Context as PermissionContext, Decision};
use noruma_tool::tool::Tool;
use serde_json::value::RawValue;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Request heads the target received.
type Seen = Arc<Mutex<Vec<String>>>;

/// HTTP/1 target answering every request `200 {"ok":true}` and closing.
async fn target() -> (SocketAddr, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind target");
    let addr = listener.local_addr().expect("target addr");
    let seen: Seen = Arc::default();
    let log = Arc::clone(&seen);
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let log = Arc::clone(&log);
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let head_end = loop {
                    let Ok(n) = sock.read(&mut chunk).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break i;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
                let body_len = head
                    .lines()
                    .find_map(|l| {
                        let (n, v) = l.split_once(':')?;
                        n.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while buf.len() < head_end + 4 + body_len {
                    match sock.read(&mut chunk).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                    }
                }
                log.lock().expect("seen lock").push(head);
                let body = br#"{"ok":true}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.write_all(body).await;
                let _ = sock.shutdown().await;
            });
        }
    });
    (addr, seen)
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .expect("free port")
        .port()
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "noruma-kage-{name}-{}-{}",
        std::process::id(),
        free_port()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

struct Harness {
    tools: Vec<Tool>,
}

impl Harness {
    fn tool(&self, name: &str) -> &Tool {
        self.tools
            .iter()
            .find(|t| t.name() == name)
            .unwrap_or_else(|| panic!("tool {name} registered"))
    }

    async fn call(&self, name: &str, input: serde_json::Value) -> (bool, String) {
        let raw = RawValue::from_string(input.to_string()).expect("raw input");
        let res = self
            .tool(name)
            .call(&Ctx::background(), &raw, None)
            .await
            .expect("tool call");
        let text = res
            .content
            .iter()
            .filter_map(|c| c.as_text())
            .collect::<Vec<_>>()
            .join("");
        assert!(
            text.len() <= 4096,
            "{name} output exceeds 4 KiB: {}",
            text.len()
        );
        (res.is_error, text)
    }

    async fn ok(&self, name: &str, input: serde_json::Value) -> String {
        let (is_error, text) = self.call(name, input).await;
        assert!(!is_error, "{name} failed: {text}");
        text
    }

    fn permission(&self, name: &str, input: &serde_json::Value) -> Decision {
        let raw = RawValue::from_string(input.to_string()).expect("raw input");
        self.tool(name)
            .check_permissions(&Ctx::background(), &raw, &PermissionContext::default())
    }
}

fn first_flow(text: &str) -> String {
    text.split_whitespace()
        .find(|w| w.starts_with("kage://flow/"))
        .unwrap_or_else(|| panic!("no flow URI in {text}"))
        .to_owned()
}

/// Sends one request through the proxy and waits until the store has it.
async fn record(h: &Harness, target: SocketAddr, proxy: SocketAddr) -> String {
    let client = reqwest::Client::builder()
        .proxy(reqwest::Proxy::http(format!("http://{proxy}")).expect("proxy url"))
        .build()
        .expect("client");
    let resp = client
        .get(format!("http://{target}/hello?x=1"))
        .send()
        .await
        .expect("request through the proxy");
    assert_eq!(resp.status(), 200);
    for _ in 0..50 {
        let text = h
            .ok("kage_query", serde_json::json!({"host": "127.0.0.1"}))
            .await;
        if text.contains("kage://flow/") {
            return first_flow(&text);
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("the proxied request was never recorded");
}

fn start(dir: &Path) -> (KageRuntime, KageHandle) {
    let mut cfg = KageConfig::new(dir);
    cfg.proxy_addr = format!("127.0.0.1:{}", free_port());
    cfg.scope = ScopePolicy {
        hosts: vec!["127.0.0.1".into()],
        allow_private_cidrs: vec!["127.0.0.0/8".into()],
    };
    let rt = KageRuntime::start(cfg).expect("kage starts");
    let handle = rt.handle();
    (rt, handle)
}

#[tokio::test(flavor = "multi_thread")]
async fn tools_end_to_end() {
    let (target, seen) = target().await;
    let dir = temp_dir("e2e");
    let (rt, handle) = start(&dir);
    let h = Harness {
        tools: tools(&handle),
    };
    let flow = record(&h, target, handle.proxy_addr()).await;

    // Reading.
    let decoded = h
        .ok(
            "kage_inspect",
            serde_json::json!({"uri": flow, "view": "decoded"}),
        )
        .await;
    assert!(decoded.contains(r#"{"ok":true}"#), "{decoded}");
    let ptr = h
        .ok(
            "kage_inspect",
            serde_json::json!({"uri": flow, "view": "decoded", "json_pointer": "/ok"}),
        )
        .await;
    assert_eq!(ptr, "true");
    let (is_error, text) = h
        .call("kage_inspect", serde_json::json!({"uri": "kage://job/999"}))
        .await;
    assert!(is_error && text.contains("not found"), "{text}");

    // Repeater: in scope, so no prompt; the edit reaches the target.
    let replay = serde_json::json!({"base_uri": flow, "set_headers": ["X-Kage-Test: 1"]});
    assert!(h.permission("kage_repeater", &replay).is_allow());
    let out = h.ok("kage_repeater", replay.clone()).await;
    assert!(out.starts_with("status=200"), "{out}");
    assert_ne!(first_flow(&out), flow, "the replay is a new flow");
    assert!(
        seen.lock()
            .expect("seen")
            .iter()
            .any(|head| head.to_ascii_lowercase().contains("x-kage-test: 1")),
        "the target never saw the edited header"
    );
    let out_of_scope = serde_json::json!({"base_uri": flow, "url": "http://example.org/"});
    assert!(h.permission("kage_repeater", &out_of_scope).is_ask());

    // Without the private-network allowance the guard refuses loopback, before any connection.
    let before = seen.lock().expect("seen").len();
    handle
        .guard()
        .set_policy(&ScopePolicy {
            hosts: vec!["127.0.0.1".into()],
            allow_private_cidrs: Vec::new(),
        })
        .expect("policy");
    let (is_error, text) = h.call("kage_repeater", replay.clone()).await;
    assert!(is_error && text.contains("reserved_address"), "{text}");
    assert_eq!(
        seen.lock().expect("seen").len(),
        before,
        "a refused replay reached the target"
    );
    handle
        .guard()
        .set_policy(&ScopePolicy {
            hosts: vec!["127.0.0.1".into()],
            allow_private_cidrs: vec!["127.0.0.0/8".into()],
        })
        .expect("policy");

    // The recording proxy itself is never a target: it would forward the request ungated.
    let via_proxy = serde_json::json!({
        "base_uri": flow,
        "url": format!("http://{}/", handle.proxy_addr()),
        "raw_request": "GET http://169.254.169.254/ HTTP/1.1\r\nHost: 169.254.169.254\r\n\r\n",
    });
    let (is_error, text) = h.call("kage_repeater", via_proxy).await;
    assert!(is_error && text.contains("self_proxy"), "{text}");

    // Hooks.
    let (is_error, text) = h
        .call(
            "kage_hook_reload",
            serde_json::json!({"slot": "bad", "phase": "request", "source": "fn on_request(req) {", "activate": false}),
        )
        .await;
    assert!(is_error && text.contains("line 1"), "{text}");
    let hook = r#"fn on_request(req) { req.set_header("X-Hooked", "1"); }"#;
    let dry = h
        .ok(
            "kage_hook_reload",
            serde_json::json!({"slot": "tag", "phase": "request", "source": hook, "dry_run_uri": flow, "activate": false}),
        )
        .await;
    assert!(dry.contains("changed=true"), "{dry}");
    assert!(handle.traffic().tamper_hooks().is_none());
    let install =
        serde_json::json!({"slot": "tag", "phase": "request", "source": hook, "activate": true});
    assert!(h.permission("kage_hook_reload", &install).is_ask());
    let out = h.ok("kage_hook_reload", install).await;
    assert!(
        out.starts_with("kage://hook/tag rev=1 phase=request active=true"),
        "{out}"
    );
    assert!(handle.traffic().tamper_hooks().is_some());
    let (is_error, text) = h
        .call(
            "kage_hook_reload",
            serde_json::json!({"slot": "tag", "phase": "scan_rule", "source": "", "activate": true}),
        )
        .await;
    assert!(is_error && text.contains("holds phase request"), "{text}");
    h.ok("kage_repeater", serde_json::json!({"base_uri": flow}))
        .await;
    assert!(
        seen.lock()
            .expect("seen")
            .iter()
            .any(|head| head.to_ascii_lowercase().contains("x-hooked: 1")),
        "the active hook did not apply to the replay"
    );
    h.ok(
        "kage_hook_reload",
        serde_json::json!({"slot": "tag", "phase": "request", "source": "", "activate": true}),
    )
    .await;
    assert!(handle.traffic().tamper_hooks().is_none());

    // Intruder.
    let script = r#"
fn queue_requests(target, wordlists) {
    let engine = request_engine(#{ endpoint: target.endpoint, concurrent_connections: 1 });
    let req = target.req;
    req.replace("/hello", "/%s");
    for word in wordlists.custom { engine.queue(req, word); }
}
fn handle_response(req, interesting) { table.add(req); }
"#;
    let run = serde_json::json!({"base_uri": flow, "script": script, "wordlist": ["a", "b"], "wait_ms": 10000});
    assert!(h.permission("kage_intruder_run", &run).is_ask());
    let out = h.ok("kage_intruder_run", run).await;
    assert!(out.contains("state=done rows=2"), "{out}");
    let job = out
        .split_whitespace()
        .find(|w| w.starts_with("kage://job/"))
        .expect("job URI")
        .to_owned();
    let again = h.ok("kage_inspect", serde_json::json!({"uri": job})).await;
    assert_eq!(again, out);

    // OAST is off unless configured.
    let (is_error, text) = h
        .call("kage_oast_poll", serde_json::json!({"action": "mint"}))
        .await;
    assert!(
        is_error && text.contains("OAST is not configured"),
        "{text}"
    );

    // Site map.
    let map = h
        .ok(
            "kage_api_recover",
            serde_json::json!({"strategy": "sitemap", "target": "127.0.0.1"}),
        )
        .await;
    assert!(
        map.contains("/hello") && map.contains("kage://schema/"),
        "{map}"
    );

    tokio::task::spawn_blocking(move || rt.shutdown())
        .await
        .expect("shutdown");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn start_rejects_port_zero() {
    let mut cfg = KageConfig::new(temp_dir("port0"));
    cfg.proxy_addr = "127.0.0.1:0".into();
    assert!(KageRuntime::start(cfg).is_err());
}
