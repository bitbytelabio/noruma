//! The `Browser` tool against a real headless Chromium, named by `NORUMA_TEST_CHROMIUM`:
//! `NORUMA_TEST_CHROMIUM=/path/to/chrome cargo test -p noruma-browser --test chromium -- --ignored`

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use noruma_browser::session::{BrowserManager, BrowserOptions};
use noruma_llm::context::Ctx;
use noruma_llm::types::ContentBlock;
use noruma_tool::tool::{Tool, ToolResult};
use serde_json::value::RawValue;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpListener;

/// A Chromium of its own, killed and removed at the end.
struct Chromium {
    child: Child,
    dir: PathBuf,
    endpoint: String,
}

impl Chromium {
    async fn start() -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let bin = std::env::var("NORUMA_TEST_CHROMIUM").expect("NORUMA_TEST_CHROMIUM");
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("noruma-chromium-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let child = Command::new(bin)
            .args(["--headless", "--no-sandbox", "--remote-debugging-port=0"])
            .args(["--window-size=1280,800", "about:blank"])
            .arg(format!("--user-data-dir={}", dir.display()))
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let port_file = dir.join("DevToolsActivePort");
        let until = Instant::now() + Duration::from_secs(20);
        let port = loop {
            let text = std::fs::read_to_string(&port_file).unwrap_or_default();
            if let Some((port, _)) = text.split_once('\n') {
                break port.to_owned();
            }
            assert!(Instant::now() < until, "Chromium did not start");
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        Self {
            child,
            dir,
            endpoint: format!("http://127.0.0.1:{port}"),
        }
    }

    /// The pids of the renderer processes.
    fn renderers(&self) -> Vec<String> {
        let out = Command::new("ps")
            .args(["-eo", "pid=,ppid=,args="])
            .output()
            .unwrap();
        let table = String::from_utf8_lossy(&out.stdout).into_owned();
        let rows: Vec<Vec<&str>> = table
            .lines()
            .map(|l| l.split_whitespace().collect())
            .collect();
        let mut open = vec![self.child.id().to_string()];
        let mut found = Vec::new();
        while let Some(parent) = open.pop() {
            for row in rows.iter().filter(|r| r.get(1) == Some(&parent.as_str())) {
                open.push(row[0].to_owned());
                if row.contains(&"--type=renderer") {
                    found.push(row[0].to_owned());
                }
            }
        }
        found
    }
}

impl Drop for Chromium {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

const PAGES: [(&str, &str); 11] = [
    (
        "/one",
        "<title>one</title><button>One</button><p>page one</p>",
    ),
    (
        "/two",
        "<title>two</title><button>Two</button><p>page two</p>",
    ),
    ("/slow", "<title>slow</title><p>slow page</p>"),
    (
        "/tall",
        "<body style='margin:0'><div style='height:5000px;background:red'></div>\
         <div id=b style='width:100px;height:50px;background:blue'></div>\
         <div style='height:9000px;background:red'></div>",
    ),
    (
        "/hidden",
        "<div id=h style='display:none'>h</div><button id=p>p</button>",
    ),
    (
        "/alert",
        "<script>console.log('early');setTimeout(() => alert('stop'), 50)</script>",
    ),
    ("/input", "<input id=i value=abcdef>"),
    (
        "/noise",
        "<body style='margin:0'><canvas id=c style='display:block'></canvas><script>\
         c.width = 1280; c.height = 3200; const x = c.getContext('2d');\
         const d = x.createImageData(1280, 3200); const p = new Uint32Array(d.data.buffer);\
         for (let i = 0; i < p.length; i++) p[i] = Math.random() * 2 ** 32 | 0xff000000;\
         x.putImageData(d, 0, 0)</script>",
    ),
    (
        "/late",
        "<title>late</title><p id=t>wait</p><script>addEventListener('load', () =>\
         setTimeout(async () => { await fetch('/slow'); t.textContent = 'here' }, 100))</script>",
    ),
    (
        "/poll",
        "<title>poll</title><script>fetch('/never')</script>",
    ),
    ("/opener", "<a id=a target=_blank href=/two>open</a>"),
];

/// Serves [`PAGES`], `/slow` after a second, `/never` not at all and `/moved` as a redirect to
/// `/one`.
async fn serve() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        while let Ok((mut conn, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buf = vec![0; 8192];
                let n = conn.read(&mut buf).await.unwrap_or(0);
                let request = String::from_utf8_lossy(&buf[..n]).into_owned();
                let path = request.split(' ').nth(1).unwrap_or("/");
                if path == "/slow" {
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
                if path == "/never" {
                    std::future::pending::<()>().await;
                }
                let (status, body) = match PAGES.iter().find(|(p, _)| *p == path) {
                    _ if path == "/moved" => ("302 Found\r\nLocation: /one", ""),
                    Some((_, body)) => ("200 OK", *body),
                    None => ("404 Not Found", ""),
                };
                let reply = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: text/html\r\nCache-Control: no-store\r\n\
                     Connection: close\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                let _ = conn.write_all(reply.as_bytes()).await;
            });
        }
    });
    origin
}

struct Fixture {
    chromium: Chromium,
    origin: String,
    tool: Tool,
    _mgr: Arc<BrowserManager>,
}

impl Fixture {
    async fn new() -> Self {
        let chromium = Chromium::start().await;
        let mgr = BrowserManager::new(BrowserOptions {
            default_timeout: Duration::from_secs(10),
            human_motion: false,
            ..BrowserOptions::default()
        });
        let fx = Self {
            tool: mgr.tool(),
            origin: serve().await,
            chromium,
            _mgr: mgr,
        };
        fx.ok(json!({ "action": "connect", "url": fx.chromium.endpoint }))
            .await;
        fx
    }

    async fn run(&self, body: Value) -> ToolResult {
        let raw = RawValue::from_string(body.to_string()).unwrap();
        self.tool
            .call(&Ctx::background(), &raw, None)
            .await
            .unwrap()
    }

    /// The text of an action that has to work.
    async fn ok(&self, body: Value) -> String {
        let out = self.run(body.clone()).await;
        assert!(!out.is_error, "{body}: {}", out.flatten());
        out.flatten()
    }

    /// The error of an action that has to fail.
    async fn err(&self, body: Value) -> String {
        let out = self.run(body.clone()).await;
        assert!(out.is_error, "{body}: {}", out.flatten());
        out.flatten()
    }

    async fn go(&self, path: &str) -> Value {
        let url = format!("{}{path}", self.origin);
        let out = self.ok(json!({ "action": "navigate", "url": url })).await;
        serde_json::from_str(&out).unwrap()
    }

    async fn eval(&self, expression: &str) -> Value {
        let out = self
            .ok(json!({ "action": "evaluate", "expression": expression }))
            .await;
        serde_json::from_str(&out).unwrap()
    }

    /// Size and colour at (50, 40) of the image in `out`, decoded by the browser.
    async fn picture(&self, out: &ToolResult) -> Value {
        let source = out.content.iter().find_map(|b| match b {
            ContentBlock::Image { source } => Some(source),
            _ => None,
        });
        let source = source.expect("an image");
        let (mime, data) = (&source["media_type"], &source["data"]);
        self.eval(&format!(
            "new Promise(done => {{ const i = new Image(); i.onload = () => {{\
             const c = document.createElement('canvas'); c.width = i.width; c.height = i.height;\
             const x = c.getContext('2d'); x.drawImage(i, 0, 0);\
             done([i.width, i.height, ...x.getImageData(50, 40, 1, 1).data.slice(0, 3)]) }};\
             i.src = 'data:' + {mime} + ';base64,' + {data} }})"
        ))
        .await
    }
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn page_text_with_half_an_emoji() {
    let fx = Fixture::new().await;
    assert_eq!(
        fx.eval(r#""\ud83d\ude00".slice(0, 1) + "x""#).await,
        "\u{fffd}x"
    );
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn screenshots_of_elements_and_long_pages() {
    let fx = Fixture::new().await;
    fx.go("/tall").await;
    // Scrolled to the element, whose place in the viewport is not its place in the page.
    let out = fx
        .run(json!({ "action": "screenshot", "selector": "#b" }))
        .await;
    assert_eq!(fx.picture(&out).await, json!([100, 50, 0, 0, 255]));

    let path = fx.chromium.dir.join("full.png");
    let out = fx
        .run(json!({ "action": "screenshot", "full_page": true, "path": path }))
        .await;
    let shown = fx.picture(&out).await;
    assert_eq!(shown[1], 3000, "{shown}");
    assert!(
        out.flatten().contains("first 3000 of 14050"),
        "{}",
        out.flatten()
    );
    let file = std::fs::read(&path).unwrap();
    assert_eq!(u32::from_be_bytes(file[20..24].try_into().unwrap()), 14_050);

    // A phone's three pixels per CSS pixel.
    fx.ok(json!({
        "action": "set_viewport", "width": 412, "height": 1200, "device_scale_factor": 3.0
    }))
    .await;
    for format in ["png", "jpeg", "webp"] {
        let out = fx
            .run(json!({ "action": "screenshot", "format": format }))
            .await;
        let shown = fx.picture(&out).await;
        assert_eq!(shown[1], 3000, "{format} {shown}");
    }
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn a_screenshot_shows_the_page_while_a_navigation_is_pending() {
    let fx = Fixture::new().await;
    fx.go("/one").await;
    let url = format!("{}/never", fx.origin);
    fx.err(json!({ "action": "navigate", "url": url, "timeout": 1 }))
        .await;
    fx.ok(json!({ "action": "screenshot", "timeout": 5 })).await;
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn a_picture_too_heavy_for_a_provider_is_shown_lighter() {
    let fx = Fixture::new().await;
    fx.go("/noise").await;
    let size = |out: &ToolResult| {
        out.content.iter().find_map(|b| match b {
            ContentBlock::Image { source } => Some(source["data"].as_str().unwrap().len()),
            _ => None,
        })
    };
    let path = fx.chromium.dir.join("noise.png");
    let out = fx
        .run(json!({ "action": "screenshot", "full_page": true, "path": path }))
        .await;
    assert!(size(&out).unwrap() <= 5_000_000, "{:?}", size(&out));
    assert_eq!(fx.picture(&out).await[0], 1280);
    let file = std::fs::read(&path).unwrap();
    assert!(file.starts_with(b"\x89PNG"));
    assert_eq!(u32::from_be_bytes(file[20..24].try_into().unwrap()), 3200);

    fx.ok(json!({
        "action": "set_viewport", "width": 1000, "height": 1000, "device_scale_factor": 3.0
    }))
    .await;
    for shot in [
        json!({ "action": "screenshot" }),
        json!({ "action": "screenshot", "format": "jpeg", "quality": 100 }),
    ] {
        let out = fx.run(shot.clone()).await;
        assert!(!out.is_error, "{shot}: {}", out.flatten());
        assert!(size(&out).unwrap() <= 5_000_000, "{shot} {:?}", size(&out));
        fx.picture(&out).await;
    }
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn a_new_tab_shows_its_page_and_nothing_before_it() {
    let fx = Fixture::new().await;
    let url = format!("{}/one", fx.origin);
    for round in 0..30 {
        fx.ok(json!({ "action": "new_tab", "url": url })).await;
        let text = fx.ok(json!({ "action": "get_text" })).await;
        assert!(text.contains("page one"), "{round}: {text:?}");
        let history = fx
            .ok(json!({ "action": "cdp", "method": "Page.getNavigationHistory" }))
            .await;
        assert!(!history.contains("about:blank"), "{round}: {history}");
        fx.ok(json!({ "action": "close_tab" })).await;
    }
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn navigation_waits_for_what_it_started() {
    let fx = Fixture::new().await;
    let slow = fx.go("/slow").await;
    assert_eq!(slow["loaded"], true);
    fx.go("/one").await;
    let start = Instant::now();
    fx.go("/one#part").await;
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "waited for a load that does not come"
    );
    fx.ok(json!({ "action": "back" })).await;
    fx.ok(json!({ "action": "back" })).await;
    let text = fx.ok(json!({ "action": "get_text" })).await;
    assert_eq!(text, "slow page");
    fx.ok(json!({ "action": "reload" })).await;
    assert_eq!(fx.eval("document.readyState").await, "complete");
    let text = fx.ok(json!({ "action": "get_text" })).await;
    assert_eq!(text, "slow page");
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn refs_do_not_outlive_their_page() {
    let fx = Fixture::new().await;
    fx.go("/one").await;
    let snap = fx.ok(json!({ "action": "snapshot" })).await;
    assert!(snap.contains("button \"One\" [@e2]"), "{snap}");
    fx.eval("void (location.href = '/two')").await;
    fx.ok(json!({ "action": "wait_for", "text": "page two" }))
        .await;
    let err = fx.err(json!({ "action": "get_text", "ref": "@e2" })).await;
    assert!(err.contains("unknown element ref"), "{err}");
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn hidden_and_removed_elements_are_not_clicked() {
    let fx = Fixture::new().await;
    fx.go("/hidden").await;
    fx.eval("void addEventListener('click', e => { window.hit = [e.clientX, e.clientY] })")
        .await;
    let err = fx.err(json!({ "action": "click", "selector": "#h" })).await;
    assert!(err.contains("not shown"), "{err}");
    let snap = fx.ok(json!({ "action": "snapshot" })).await;
    let tag = snap.lines().find(|l| l.contains("button"));
    let tag = tag.and_then(|l| l.split(['[', ']']).nth(1));
    let tag = tag.map_or_else(|| panic!("no ref in {snap}"), str::to_owned);
    fx.eval("window.keep = document.querySelector('#p'); void keep.remove()")
        .await;
    let err = fx.err(json!({ "action": "click", "ref": tag })).await;
    assert!(err.contains("the page changed"), "{err}");
    assert_eq!(fx.eval("window.hit ?? null").await, Value::Null);
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn tabs_opened_and_closed_by_the_page() {
    let fx = Fixture::new().await;
    fx.go("/opener").await;
    fx.ok(json!({ "action": "click", "selector": "#a" })).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let tabs: Value = serde_json::from_str(&fx.ok(json!({ "action": "tabs" })).await).unwrap();
    let tabs = tabs["tabs"].as_array().unwrap().clone();
    let popup = tabs
        .iter()
        .find(|t| t["url"].as_str().unwrap().ends_with("/two"))
        .unwrap_or_else(|| panic!("no pop-up in {tabs:?}"));
    fx.ok(json!({ "action": "switch_tab", "target_id": popup["target_id"] }))
        .await;
    assert!(
        fx.ok(json!({ "action": "get_text" }))
            .await
            .contains("page two")
    );
    fx.ok(json!({ "action": "cdp", "method": "Page.close" }))
        .await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(fx.ok(json!({ "action": "get_text" })).await, "open");
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn a_new_tab_is_recorded_from_its_first_request() {
    let fx = Fixture::new().await;
    let url = format!("{}/alert", fx.origin);
    fx.ok(json!({ "action": "new_tab", "url": url })).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let log = fx.ok(json!({ "action": "network" })).await;
    assert!(log.contains("/alert"), "{log}");
    assert!(
        fx.ok(json!({ "action": "console" }))
            .await
            .contains("early")
    );
    let err = fx.err(json!({ "action": "get_text" })).await;
    assert!(err.contains("stop"), "{err}");
    fx.ok(json!({ "action": "handle_dialog" })).await;
    fx.ok(json!({ "action": "get_text" })).await;
    let url = format!("{}/moved", fx.origin);
    fx.ok(json!({ "action": "navigate", "url": url })).await;
    assert!(fx.ok(json!({ "action": "network" })).await.contains("302"));
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn waits_go_on_while_the_page_is_busy_or_changes() {
    let fx = Fixture::new().await;
    fx.go("/one").await;
    fx.eval("void setTimeout(() => { const t = Date.now(); while (Date.now() - t < 6000); location.href = '/two' }, 50)")
        .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    fx.ok(json!({ "action": "wait_for", "text": "page two", "timeout": 20 }))
        .await;
    // A promise counts as what it resolves to.
    let never = json!({
        "action": "wait_for", "expression": "Promise.resolve(false)", "timeout": 1
    });
    assert!(fx.err(never).await.contains("wait_for"));
    // An endless loop ends with its action.
    fx.err(json!({ "action": "evaluate", "expression": "while (true);", "timeout": 1 }))
        .await;
    assert_eq!(fx.eval("1 + 1").await, 2);
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn a_script_may_await_at_the_top_level() {
    let fx = Fixture::new().await;
    fx.go("/one").await;
    let value = fx.eval("const a = await Promise.resolve(6); await Promise.resolve(a + 1)");
    assert_eq!(value.await, 7);
    assert_eq!(fx.eval("({ a: 1 })").await, json!({ "a": 1 }));
    // The same error out of a script that ran is no reason to run it again.
    let script = "window.runs = (window.runs || 0) + 1; (0, eval)('await 1')";
    fx.err(json!({ "action": "evaluate", "expression": script }))
        .await;
    assert_eq!(fx.eval("window.runs").await, 1);
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn waiting_for_nothing_waits_until_the_page_settled() {
    let fx = Fixture::new().await;
    fx.go("/late").await;
    let out = fx
        .ok(json!({ "action": "wait_for", "state": "visible", "timeout": 10 }))
        .await;
    let out: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(out["settled"], true, "{out}");
    assert_eq!(out["title"], "late");
    assert_eq!(fx.ok(json!({ "action": "get_text" })).await, "here");

    fx.go("/poll").await;
    let out = fx.ok(json!({ "action": "wait_for", "timeout": 1 })).await;
    let out: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(out["settled"], false, "{out}");
    assert!(out["busy_with"].to_string().contains("/never"), "{out}");
    assert_eq!(out["title"], "poll");
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn a_wait_that_fails_says_what_the_page_is() {
    let fx = Fixture::new().await;
    fx.go("/one").await;
    fx.ok(json!({ "action": "wait_for", "text": "PAGE  One", "timeout": 1 }))
        .await;
    let err = fx
        .err(json!({ "action": "wait_for", "text": "Password", "timeout": 1 }))
        .await;
    for part in [
        "timed out after 1s",
        "/one",
        "\"one\"",
        "complete",
        "page one",
    ] {
        assert!(err.contains(part), "{part}: {err}");
    }
    fx.go("/hidden").await;
    let err = fx
        .err(json!({ "action": "wait_for", "selector": "#h", "timeout": 1 }))
        .await;
    assert!(err.contains("1 element matches, none visible"), "{err}");
    // The first match is hidden, the second is not.
    fx.eval("void document.body.insertAdjacentHTML('beforeend', '<div class=v hidden>a</div><div class=v>b</div>')")
        .await;
    fx.ok(json!({ "action": "wait_for", "selector": ".v", "timeout": 1 }))
        .await;
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn a_ref_the_page_replaced_comes_with_the_new_ones() {
    let fx = Fixture::new().await;
    fx.go("/one").await;
    let tag_of = |text: &str| {
        let line = text.lines().find(|l| l.contains("button"));
        let tag = line.and_then(|l| l.split(['[', ']']).nth(1));
        tag.map_or_else(|| panic!("no ref in {text}"), str::to_owned)
    };
    let old = tag_of(&fx.ok(json!({ "action": "snapshot" })).await);
    fx.eval("void (document.body.innerHTML = '<button onclick=\"window.hit = 1\">New</button>')")
        .await;
    // Its node is gone once nothing holds it.
    fx.ok(json!({ "action": "cdp", "method": "HeapProfiler.collectGarbage" }))
        .await;
    // The second time the ref is not one of the page's either.
    for (action, why) in [
        ("click", "the page changed"),
        ("get_text", "unknown element ref"),
    ] {
        let err = fx.err(json!({ "action": action, "ref": old })).await;
        assert!(err.contains(why), "{action}: {err}");
        assert!(err.contains("button \"New\""), "{action}: {err}");
        assert!(!err.contains("given id"), "{err}");
        if action == "get_text" {
            fx.ok(json!({ "action": "click", "ref": tag_of(&err) }))
                .await;
        }
    }
    assert_eq!(fx.eval("window.hit").await, 1);
    let err = fx
        .err(json!({ "action": "click", "ref": "input[type=email]" }))
        .await;
    assert!(err.contains("`selector`"), "{err}");
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn a_crashed_page_is_reported_and_reloads() {
    let fx = Fixture::new().await;
    fx.go("/one").await;
    let start = Instant::now();
    let waiting = json!({ "action": "evaluate", "expression": "new Promise(() => {})" });
    let (err, ()) = tokio::join!(fx.err(waiting), async {
        tokio::time::sleep(Duration::from_millis(300)).await;
        for pid in fx.chromium.renderers() {
            let _ = Command::new("kill").args(["-9", &pid]).status();
        }
    });
    assert!(err.contains("crashed"), "{err}");
    let err = fx.err(json!({ "action": "get_text" })).await;
    assert!(err.contains("reload"), "{err}");
    assert!(start.elapsed() < Duration::from_secs(5));
    fx.ok(json!({ "action": "reload" })).await;
    assert!(
        fx.ok(json!({ "action": "get_text" }))
            .await
            .contains("page one")
    );
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn a_browser_that_dies_ends_the_action() {
    let mut fx = Fixture::new().await;
    let start = Instant::now();
    let slow = json!({ "action": "navigate", "url": format!("{}/slow", fx.origin) });
    let raw = RawValue::from_string(slow.to_string()).unwrap();
    let ctx = Ctx::background();
    let action = fx.tool.call(&ctx, &raw, None);
    let (out, ()) = tokio::join!(action, async {
        tokio::time::sleep(Duration::from_millis(300)).await;
        fx.chromium.child.kill().unwrap();
    });
    assert!(out.unwrap().is_error);
    assert!(start.elapsed() < Duration::from_secs(5));
    let err = fx.err(json!({ "action": "get_text" })).await;
    assert!(err.contains("`launch`"), "{err}");
}

#[tokio::test]
#[ignore = "needs NORUMA_TEST_CHROMIUM"]
async fn a_full_stop_types_a_full_stop() {
    let fx = Fixture::new().await;
    fx.go("/input").await;
    fx.eval("i.focus(); void i.setSelectionRange(2, 2)").await;
    fx.ok(json!({ "action": "press", "key": "." })).await;
    assert_eq!(fx.eval("i.value").await, "ab.cdef");
}
