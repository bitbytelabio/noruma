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

#[cfg(feature = "tui")]
mod tui {
    //! The Proxy and Repeater tabs driven like the runner drives them: feeder events pumped into
    //! the plugins, keys pressed, frames rendered on a test backend.

    use std::time::Instant;

    use noruma_tui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use noruma_tui::ratatui::Terminal;
    use noruma_tui::ratatui::backend::TestBackend;
    use noruma_tui::{PluginAction, PluginCtx, PluginEvent, PluginSender, TuiTabPlugin};
    use tokio::sync::mpsc::UnboundedReceiver;

    use super::*;

    type Tabs = Vec<Box<dyn TuiTabPlugin>>;

    fn screen(tab: &mut dyn TuiTabPlugin, terminal: &mut Terminal<TestBackend>) -> String {
        terminal
            .draw(|f| tab.render(f, f.area(), true))
            .expect("draw");
        let buf = terminal.backend().buffer();
        let mut out = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    /// Feeds plugin events to their tabs until `done` holds, for at most 5 s.
    async fn pump_until(
        tabs: &mut Tabs,
        rx: &mut UnboundedReceiver<PluginEvent>,
        what: &str,
        mut done: impl FnMut(&mut Tabs) -> bool,
    ) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !done(tabs) {
            let left = deadline.saturating_duration_since(Instant::now());
            match tokio::time::timeout(left, rx.recv()).await {
                Ok(Some(ev)) => {
                    tabs[ev.tab - 1].on_event(ev.payload);
                }
                _ => panic!("timed out waiting for {what}"),
            }
        }
    }

    fn press(tab: &mut dyn TuiTabPlugin, code: KeyCode, modifiers: KeyModifiers) -> PluginCtx {
        let mut ctx = PluginCtx::new();
        assert!(
            tab.on_key(KeyEvent::new(code, modifiers), &mut ctx),
            "{} ignored {code:?}",
            tab.title()
        );
        ctx
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn tui_tabs_end_to_end() {
        let (target, seen) = target().await;
        let dir = temp_dir("tui");
        let (rt, handle) = start(&dir);
        let h = Harness {
            tools: tools(&handle),
        };
        let flow = record(&h, target, handle.proxy_addr()).await;
        let id = flow.trim_start_matches("kage://flow/").to_owned();

        let mut tabs = noruma_kage::tui::plugins(&handle);
        assert_eq!(
            tabs.iter().map(|t| t.title()).collect::<Vec<_>>(),
            ["Proxy", "Repeater"]
        );
        let (sender, mut rx) = PluginSender::channel();
        for (i, tab) in tabs.iter_mut().enumerate() {
            tab.start(sender.for_tab(1 + i));
        }
        let mut terminal = Terminal::new(TestBackend::new(140, 30)).expect("test terminal");

        // The flow table lists the recorded request.
        pump_until(&mut tabs, &mut rx, "the flow table", |t| {
            screen(t[0].as_mut(), &mut terminal).contains("/hello")
        })
        .await;

        // `a` cites the flow in the composer; `r` loads it into Repeater.
        let ctx = press(tabs[0].as_mut(), KeyCode::Char('a'), KeyModifiers::NONE);
        assert!(
            ctx.actions()
                .contains(&PluginAction::InsertComposer(format!("kage://flow/{id} "))),
            "{:?}",
            ctx.actions()
        );
        assert!(ctx.actions().contains(&PluginAction::FocusComposer));
        let ctx = press(tabs[0].as_mut(), KeyCode::Char('r'), KeyModifiers::NONE);
        assert_eq!(
            ctx.actions(),
            [PluginAction::ActivateTab("Repeater".into())]
        );
        pump_until(&mut tabs, &mut rx, "the repeater editor", |t| {
            screen(t[1].as_mut(), &mut terminal).contains("GET /hello")
        })
        .await;

        // Ctrl+S replays the edited request against the target.
        let before = seen.lock().expect("seen lock").len();
        press(tabs[1].as_mut(), KeyCode::Char('s'), KeyModifiers::CONTROL);
        pump_until(&mut tabs, &mut rx, "the replay", |t| {
            screen(t[1].as_mut(), &mut terminal).contains("status=200")
        })
        .await;
        assert_eq!(seen.lock().expect("seen lock").len(), before + 1);

        // `i` holds untagged traffic; `F` forwards the held request.
        let ctx = press(tabs[0].as_mut(), KeyCode::Char('i'), KeyModifiers::NONE);
        assert_eq!(ctx.actions(), [PluginAction::Toast("intercept on".into())]);
        assert!(handle.intercept().config().sources.contains(""));
        let proxy = handle.proxy_addr();
        let held = tokio::spawn(async move {
            reqwest::Client::builder()
                .proxy(reqwest::Proxy::http(format!("http://{proxy}")).expect("proxy url"))
                .build()
                .expect("client")
                .get(format!("http://{target}/held"))
                .send()
                .await
                .map(|r| r.status())
        });
        pump_until(&mut tabs, &mut rx, "the held request", |t| {
            t[0].badge().is_some_and(|b| b.starts_with("HOLD:1"))
        })
        .await;
        assert!(tabs[0].attention().is_some());
        assert!(screen(tabs[0].as_mut(), &mut terminal).contains("HOLD #"));
        press(tabs[0].as_mut(), KeyCode::Char('F'), KeyModifiers::SHIFT);
        let status = tokio::time::timeout(Duration::from_secs(5), held)
            .await
            .expect("forwarded request completes")
            .expect("request task")
            .expect("held request succeeds");
        assert_eq!(status, 200);
        assert!(tabs[0].badge().is_none());

        drop(tabs);
        tokio::task::spawn_blocking(move || rt.shutdown())
            .await
            .expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
