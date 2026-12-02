//! Behavior of the public session API the recorded cases cannot reach: the real hook registry
//! stored as the session's runner, a consumer that drops the prompt stream, context values
//! crossing into tools and the model, provider error types surviving `run`, the environment
//! switch for background tasks (against the Go oracle), WebFetch options reaching the tool over a
//! real socket, Go's crash when the built-in compaction has no provider, `run` closing its
//! session when the host drops it mid-flight, and a dropped session keeping its background tasks.

use std::io::{BufRead as _, BufReader, Write as _};
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use futures::StreamExt as _;
use noruma_agentcore::{Options, Session, run};
use noruma_compaction::Config as CompactionConfig;
use noruma_dap::DebugOptions;
use noruma_harness::QueryDeps;
use noruma_harness::event::{KIND_RESULT, KIND_TOOL_RESULT, KIND_TOOL_USE};
use noruma_harness::query::CallModelFn;
use noruma_hook::hook::{self, HookResult, Registry};
use noruma_llm::context::{Ctx, Error, find_in_chain};
use noruma_llm::types::{StreamEvent, se};
use noruma_permission::pipeline::{allowed, mode};
use noruma_tool::schema::{map, s};
use noruma_tool::sys::Sys;
use noruma_tool::tool::{self as tool, Spec, run_fn, text};
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use serde::Deserialize;

fn tool_turn(id: &str, name: &str, input: &str) -> Vec<StreamEvent> {
    vec![
        StreamEvent {
            tool_id: id.into(),
            tool_name: name.into(),
            ..StreamEvent::of(se::TOOL_USE_START)
        },
        StreamEvent::text(se::TOOL_INPUT_JSON, input),
        StreamEvent {
            stop_reason: "tool_use".into(),
            ..StreamEvent::of(se::MESSAGE_DELTA)
        },
        StreamEvent::of(se::MESSAGE_STOP),
    ]
}

fn text_turn(t: &str) -> Vec<StreamEvent> {
    vec![
        StreamEvent::text(se::TEXT_DELTA, t),
        StreamEvent {
            stop_reason: "end_turn".into(),
            ..StreamEvent::of(se::MESSAGE_DELTA)
        },
        StreamEvent::of(se::MESSAGE_STOP),
    ]
}

/// A model answering call `i` with `turns[i]`, the last turn after that.
fn scripted(turns: Vec<Vec<StreamEvent>>) -> CallModelFn {
    let n = AtomicUsize::new(0);
    Arc::new(move |_ctx, _req| {
        let i = n.fetch_add(1, Ordering::SeqCst).min(turns.len() - 1);
        let items: Vec<Result<StreamEvent, Error>> = turns[i].iter().cloned().map(Ok).collect();
        futures::stream::iter(items).boxed()
    })
}

fn quiet(call_model: CallModelFn) -> Options {
    Options {
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: mode::BYPASS.to_owned(),
        deps: QueryDeps {
            call_model: Some(call_model),
            ..QueryDeps::default()
        },
        ..Options::default()
    }
}

async fn drain(s: &mut Session, input: &str) -> Vec<String> {
    let mut kinds = Vec::new();
    let mut events = s.prompt(&Ctx::background(), input).await;
    while let Some(ev) = events.next().await {
        kinds.push(
            ev.map(|e| e.kind.to_string())
                .unwrap_or_else(|e| e.to_string()),
        );
    }
    kinds
}

// Trap 17: the session stores the runner as `Arc<dyn HookRunner>`; the real hook registry must
// still be found as a `hookFirer`, firing SessionStart once per conversation and appending the
// UserPromptSubmit context.
#[tokio::test]
async fn hook_registry_fires_through_the_stored_runner() {
    let fired: Arc<Mutex<Vec<String>>> = Arc::default();
    let mut reg = Registry::new();
    for t in [hook::SESSION_START, hook::USER_PROMPT_SUBMIT] {
        let fired = Arc::clone(&fired);
        reg.on(
            t,
            hook::func(move |_ctx, ev| {
                fired.lock().unwrap().push(ev.r#type.clone());
                let additional_context = if ev.r#type == hook::USER_PROMPT_SUBMIT {
                    "from hook".to_owned()
                } else {
                    String::new()
                };
                Box::pin(async move {
                    HookResult {
                        additional_context,
                        ..HookResult::default()
                    }
                })
            }),
        );
    }
    let mut s = Session::new(Options {
        hooks: Some(Arc::new(reg)),
        ..quiet(scripted(vec![text_turn("one"), text_turn("two")]))
    });
    drain(&mut s, "p1").await;
    drain(&mut s, "p2").await;
    assert_eq!(
        *fired.lock().unwrap(),
        ["SessionStart", "UserPromptSubmit", "UserPromptSubmit"],
        "SessionStart fires only while the conversation is empty"
    );
    assert_eq!(
        s.messages()[0].text(),
        "p1\n\nfrom hook\n",
        "hook.Registry ends each context with a newline"
    );
    s.reset();
    drain(&mut s, "p3").await;
    assert_eq!(
        fired.lock().unwrap().len(),
        5,
        "a reset conversation starts a session again"
    );
}

// Traps 1 and 2: a consumer that stops early keeps only the user message (the state update
// waits for the result event), and the session takes the next prompt normally.
#[tokio::test]
async fn dropped_prompt_stream_keeps_only_the_user_message() {
    let echo = tool::build(Spec {
        name: "Echo".into(),
        description: "Echo.".into(),
        prompt: String::new(),
        schema: Some(map([("type", s("object"))])),
        read_only: None,
        concurrent: None,
        permissions: Some(Arc::new(|_: &Ctx, _: &_, _: &_| allowed())),
        run: run_fn(|_ctx, _input, _tc| Box::pin(async { Ok(text("echoed")) })),
        raw_input: false,
    });
    let mut s = Session::new(Options {
        tools: Some(vec![echo]),
        ..quiet(scripted(vec![
            tool_turn("e1", "Echo", "{}"),
            text_turn("done"),
            text_turn("next"),
        ]))
    });
    {
        let mut events = s.prompt(&Ctx::background(), "first").await;
        while let Some(ev) = events.next().await {
            if ev.unwrap().kind == KIND_TOOL_USE {
                break;
            }
        }
    }
    assert_eq!(s.messages().len(), 1);
    assert_eq!(s.messages()[0].text(), "first");
    let kinds = drain(&mut s, "second").await;
    assert_eq!(kinds.last().map(String::as_str), Some(KIND_RESULT));
    assert!(
        s.messages().len() >= 3,
        "the second run's result replaced the history"
    );
}

#[derive(Clone, Debug, PartialEq)]
struct Marker(&'static str);

// Trap 3: a context value the host sets reaches the tools and the model through the session.
#[tokio::test]
async fn context_values_reach_tools_and_the_model() {
    let seen: Arc<Mutex<Vec<String>>> = Arc::default();
    let tool_seen = Arc::clone(&seen);
    let probe = tool::build(Spec {
        name: "Probe".into(),
        description: "Probe.".into(),
        prompt: String::new(),
        schema: Some(map([("type", s("object"))])),
        read_only: None,
        concurrent: None,
        permissions: Some(Arc::new(|_: &Ctx, _: &_, _: &_| allowed())),
        run: run_fn(move |ctx, _input, _tc| {
            tool_seen
                .lock()
                .unwrap()
                .push(format!("tool:{:?}", ctx.value::<Marker>()));
            Box::pin(async { Ok(text("ok")) })
        }),
        raw_input: false,
    });
    let model_seen = Arc::clone(&seen);
    let inner = scripted(vec![tool_turn("p1", "Probe", "{}"), text_turn("done")]);
    let call_model: CallModelFn = Arc::new(move |ctx, req| {
        model_seen
            .lock()
            .unwrap()
            .push(format!("model:{:?}", ctx.value::<Marker>()));
        inner(ctx, req)
    });
    let mut s = Session::new(Options {
        tools: Some(vec![probe]),
        ..quiet(call_model)
    });
    let ctx = Ctx::background().with_value(Marker("host"));
    let mut events = s.prompt(&ctx, "go").await;
    while events.next().await.is_some() {}
    drop(events);
    assert_eq!(
        *seen.lock().unwrap(),
        [
            r#"model:Some(Marker("host"))"#,
            r#"tool:Some(Marker("host"))"#,
            r#"model:Some(Marker("host"))"#
        ]
    );
}

#[derive(Debug)]
struct GatewayError(u16);

impl std::fmt::Display for GatewayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "gateway status {}", self.0)
    }
}

impl std::error::Error for GatewayError {}

// Trap 4: `errors.As` on Run's error finds the provider's own error type, next to the text
// streamed before it.
#[tokio::test]
async fn run_keeps_the_provider_error_type_and_the_text() {
    let call_model: CallModelFn = Arc::new(|_ctx, _req| {
        let items: Vec<Result<StreamEvent, Error>> = vec![
            Ok(StreamEvent::text(se::TEXT_DELTA, "partial")),
            Err(Box::new(GatewayError(529))),
        ];
        futures::stream::iter(items).boxed()
    });
    let (text, err) = run(&Ctx::background(), quiet(call_model), "go").await;
    let err = err.expect("the model error ends the run");
    assert_eq!(
        find_in_chain::<GatewayError>(err.as_ref()).map(|e| e.0),
        Some(529)
    );
    assert!(
        text.is_empty() || text == "partial",
        "text is the terminal text: {text:?}"
    );
}

struct EnvSys(String);

impl Sys for EnvSys {
    fn getenv(&self, key: &str) -> Option<String> {
        if key == "AGENT_CORE_DISABLE_BACKGROUND_TASKS" {
            Some(self.0.clone())
        } else {
            None
        }
    }

    fn getwd(&self) -> std::io::Result<PathBuf> {
        Ok(PathBuf::from("/"))
    }

    fn environ(&self) -> Vec<(String, String)> {
        Vec::new()
    }
}

#[derive(Deserialize)]
struct EnvCase {
    env: String,
    tools: Option<Vec<String>>,
}

// `NewSession` reads AGENT_CORE_DISABLE_BACKGROUND_TASKS: each value against the Go oracle
// (`.ref/oracle/agentcore`, the tool names the first request offers).
#[tokio::test]
async fn background_task_env_switch() {
    let fixture = include_str!("fixtures/background_env.jsonl");
    for line in fixture.lines() {
        let case: EnvCase = serde_json::from_str(line).unwrap();
        let names: Arc<Mutex<Vec<String>>> = Arc::default();
        let seen = Arc::clone(&names);
        let inner = scripted(vec![text_turn("ok")]);
        let call_model: CallModelFn = Arc::new(move |ctx, req| {
            seen.lock()
                .unwrap()
                .extend(req.tools.iter().map(|t| t.name.clone()));
            inner(ctx, req)
        });
        let opts = Options {
            disable_background_tasks: false,
            ..quiet(call_model)
        };
        let mut s = Session::new_with(opts, &EnvSys(case.env.clone()));
        drain(&mut s, "tools?").await;
        s.close().unwrap();
        assert_eq!(
            *names.lock().unwrap(),
            case.tools.unwrap_or_default(),
            "env {:?}",
            case.env
        );
    }
}

/// Serves `/a` as a redirect to `/b` and `/b` as "final page", counting requests.
fn serve(hits: Arc<AtomicUsize>) -> SocketAddr {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    thread::spawn(move || {
        for conn in l.incoming() {
            let Ok(mut conn) = conn else { return };
            let mut line = String::new();
            let mut r = BufReader::new(conn.try_clone().unwrap());
            r.read_line(&mut line).unwrap();
            loop {
                let mut h = String::new();
                if r.read_line(&mut h).unwrap() == 0 || h == "\r\n" {
                    break;
                }
            }
            hits.fetch_add(1, Ordering::SeqCst);
            let resp = if line.starts_with("GET /a ") {
                "HTTP/1.1 302 Found\r\nLocation: /b\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            } else {
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 10\r\nConnection: close\r\n\r\nfinal page"
            };
            conn.write_all(resp.as_bytes()).unwrap();
        }
    });
    addr
}

async fn fetch(opts: Options, url: &str) -> (bool, String) {
    let input = format!(r#"{{"url":"{url}"}}"#);
    let call_model = scripted(vec![tool_turn("w1", "WebFetch", &input), text_turn("done")]);
    let mut s = Session::new(Options {
        enable_web_fetch: true,
        ..opts.clone_with(call_model)
    });
    let mut events = s.prompt(&Ctx::background(), "fetch").await;
    let mut out = (false, String::new());
    while let Some(ev) = events.next().await {
        let ev = ev.unwrap();
        if ev.kind == KIND_TOOL_RESULT {
            let b = ev.tool_result.unwrap();
            let txt: String = b.content.iter().map(|c| c.text.as_str()).collect();
            out = (b.is_error, txt);
        }
    }
    out
}

trait CloneWith {
    fn clone_with(&self, call_model: CallModelFn) -> Options;
}

impl CloneWith for Options {
    fn clone_with(&self, call_model: CallModelFn) -> Options {
        let mut o = self.clone();
        o.tools = Some(Vec::new());
        o.disable_background_tasks = true;
        o.permission_mode = mode::BYPASS.to_owned();
        o.deps = QueryDeps {
            call_model: Some(call_model),
            ..QueryDeps::default()
        };
        o
    }
}

struct CountingResolver {
    target: SocketAddr,
    calls: Arc<AtomicUsize>,
}

impl Resolve for CountingResolver {
    fn resolve(&self, _name: Name) -> Resolving {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let addr = self.target;
        Box::pin(async move {
            let addrs: Addrs = Box::new(std::iter::once(addr));
            Ok(addrs)
        })
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn web_fetch_options_reach_the_tool() {
    let hits = Arc::new(AtomicUsize::new(0));
    let addr = serve(Arc::clone(&hits));
    let (resolves, hops) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let h = Arc::clone(&hops);
    let opts = Options {
        web_fetch_resolver: Some(Arc::new(CountingResolver {
            target: addr,
            calls: Arc::clone(&resolves),
        })),
        web_fetch_check_redirect: Some(Arc::new(move |_, _| {
            h.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })),
        ..Options::default()
    };
    let (is_err, body) = fetch(opts, &format!("http://fetch.test:{}/a", addr.port())).await;
    assert!(!is_err && body.contains("final page"), "{body:?}");
    assert!(resolves.load(Ordering::SeqCst) > 0);
    assert_eq!(hops.load(Ordering::SeqCst), 1);

    let before = hits.load(Ordering::SeqCst);
    let opts = Options {
        web_fetch_proxy: "http://127.0.0.1:1".into(),
        web_fetch_disable_direct_retry: true,
        ..Options::default()
    };
    let (is_err, body) = fetch(opts, &format!("http://{addr}/a")).await;
    assert!(is_err, "{body:?}");
    assert_eq!(hits.load(Ordering::SeqCst), before);
}

// `compaction.ProviderSummarizer(nil, ...)`: a session with Compaction and no Provider crashes
// once a summary is needed, as Go's nil interface call does.
#[tokio::test]
#[should_panic(expected = "nil pointer dereference")]
async fn compaction_without_a_provider_crashes_like_go() {
    let mut s = Session::new(Options {
        compaction: Some(CompactionConfig {
            context_window: 1500,
            max_output_tokens: 100,
            keep_recent: 1,
        }),
        ..quiet(scripted(vec![text_turn("a1"), text_turn("a2")]))
    });
    drain(&mut s, &"x".repeat(8000)).await;
    drain(&mut s, "again").await;
}

// `Options::debug` adds the Debug tool even when the host passes its own (empty) tool list.
#[tokio::test]
async fn debug_options_expose_the_debug_tool() {
    let call_model = scripted(vec![
        tool_turn("d1", "Debug", r#"{"action":"sessions"}"#),
        text_turn("done"),
    ]);
    let mut s = Session::new(Options {
        debug: Some(DebugOptions::default()),
        ..quiet(call_model)
    });
    let mut events = s.prompt(&Ctx::background(), "debug").await;
    let mut result = None;
    while let Some(ev) = events.next().await {
        let ev = ev.unwrap();
        if ev.kind == KIND_TOOL_RESULT {
            let b = ev.tool_result.unwrap();
            let txt: String = b.content.iter().map(|c| c.text.as_str()).collect();
            result = Some((b.is_error, txt));
        }
    }
    drop(events);
    s.close().unwrap();
    assert_eq!(result, Some((false, "No debug sessions.".to_owned())));
}

/// A test-owned working folder; on drop it kills the background sleep whose pid the model's
/// command wrote there, if still alive, and removes the folder.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("fa-agentcore-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    /// The pid the background command wrote to `pid`, waiting up to 5 s for the shell to start.
    fn pid(&self) -> String {
        let end = Instant::now() + Duration::from_secs(5);
        loop {
            let pid = std::fs::read_to_string(self.0.join("pid")).unwrap_or_default();
            if pid.ends_with('\n') {
                return pid.trim().to_owned();
            }
            assert!(
                Instant::now() < end,
                "the background command never wrote its pid"
            );
            thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Ok(pid) = std::fs::read_to_string(self.0.join("pid"))
            && alive(pid.trim())
        {
            kill(pid.trim());
        }
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Whether process `pid` exists.
fn alive(pid: &str) -> bool {
    Command::new("kill")
        .args(["-0", pid])
        .stderr(Stdio::null())
        .status()
        .unwrap()
        .success()
}

fn kill(pid: &str) {
    Command::new("kill").args(["-9", pid]).status().unwrap();
}

/// Waits up to 5 s for process `pid` to exit (and be reaped).
fn gone(pid: &str) -> bool {
    let end = Instant::now() + Duration::from_secs(5);
    while alive(pid) {
        if Instant::now() >= end {
            return false;
        }
        thread::sleep(Duration::from_millis(20));
    }
    true
}

/// A model that has Bash start `sleep 600` in the background (the shell writes its pid to
/// `pid` in the working folder, then becomes the sleep) and answers every later call with
/// `then`. `output` receives the task's output file from the tool result the model is sent.
fn background_sleep(output: Arc<Mutex<String>>, then: CallModelFn) -> CallModelFn {
    let start = scripted(vec![tool_turn(
        "b1",
        "Bash",
        r#"{"command":"echo $$ > pid; exec sleep 600","run_in_background":true}"#,
    )]);
    let n = AtomicUsize::new(0);
    Arc::new(move |ctx, req| {
        if n.fetch_add(1, Ordering::SeqCst) == 0 {
            return start(ctx, req);
        }
        let results = req
            .messages
            .iter()
            .flat_map(|m| m.blocks())
            .flat_map(|b| &b.content);
        for c in results {
            if let Some((_, rest)) = c.text.split_once("Output file: ") {
                *output.lock().unwrap() = rest.lines().next().unwrap_or_default().to_owned();
            }
        }
        then(ctx, req)
    })
}

/// The default tools with background tasks, working in `dir`.
fn with_tasks(dir: &Path, call_model: CallModelFn) -> Options {
    Options {
        tools: None,
        disable_background_tasks: false,
        working_dir: dir.to_string_lossy().into_owned(),
        ..quiet(call_model)
    }
}

/// The background task folder (`<tmp>/norma/<session>/tasks`) holding `output`.
fn task_dir(output: &Mutex<String>) -> PathBuf {
    let out = PathBuf::from(output.lock().unwrap().as_str());
    let dir = out.parent().expect("the tool result names the output file");
    assert!(dir.ends_with("tasks"), "{out:?}");
    dir.to_path_buf()
}

// Go's `defer s.Close()` in Run: a host that gives up on `run` (a timeout drops its future
// while the model is still answering, as a cancelled context makes Go's Run return) gets the
// background task killed and its folder removed.
#[tokio::test]
async fn dropped_run_closes_its_session() {
    let scratch = Scratch::new("dropped-run");
    let output: Arc<Mutex<String>> = Arc::default();
    let hang: CallModelFn = Arc::new(|_ctx, _req| futures::stream::pending().boxed());
    let opts = with_tasks(&scratch.0, background_sleep(Arc::clone(&output), hang));
    let res = tokio::time::timeout(
        Duration::from_secs(2),
        run(&Ctx::background(), opts, "start"),
    )
    .await;
    assert!(
        res.is_err(),
        "the model never answers the second call, so the timeout drops run"
    );
    let pid = scratch.pid();
    let tasks = task_dir(&output);
    assert!(gone(&pid), "the background sleep {pid} outlived run");
    assert!(
        !tasks.parent().unwrap().exists(),
        "Close removes the session's task folder {tasks:?}"
    );
}

// Go's NewSession has no finalizer: a session the host drops without Close leaves its
// background tasks running and their folder in place (only `run` closes its own session).
#[tokio::test]
async fn dropped_session_keeps_its_background_tasks() {
    let scratch = Scratch::new("dropped-session");
    let output: Arc<Mutex<String>> = Arc::default();
    let done = scripted(vec![text_turn("started")]);
    let mut s = Session::new(with_tasks(
        &scratch.0,
        background_sleep(Arc::clone(&output), done),
    ));
    let kinds = drain(&mut s, "start").await;
    assert_eq!(kinds.last().map(String::as_str), Some(KIND_RESULT));
    drop(s);
    let pid = scratch.pid();
    let tasks = task_dir(&output);
    thread::sleep(Duration::from_millis(200));
    assert!(
        alive(&pid),
        "dropping the session must not kill the background sleep {pid}"
    );
    assert!(
        tasks.is_dir(),
        "dropping the session must not remove {tasks:?}"
    );
    kill(&pid);
    assert!(gone(&pid), "kill -9 {pid} ends the test's background sleep");
    std::fs::remove_dir_all(tasks.parent().unwrap()).unwrap();
}

// A leading `/skill:<name> [args]` loads a manual-only skill the model cannot see; an unknown
// name warns and goes through as plain text.
#[tokio::test]
async fn slash_skill_injects_manual_skill() {
    let warnings: Arc<Mutex<Vec<String>>> = Arc::default();
    let w = Arc::clone(&warnings);
    let skills = noruma_skill::Registry::new([noruma_skill::Skill {
        name: "deploy".into(),
        hide: true,
        instructions: "1. build".into(),
        ..noruma_skill::Skill::default()
    }]);
    let mut s = Session::new(Options {
        skills: Some(Arc::new(skills)),
        on_warn: Some(Arc::new(move |m: &str| {
            w.lock().unwrap().push(m.to_owned());
        })),
        ..quiet(scripted(vec![text_turn("ok"), text_turn("ok2")]))
    });

    drain(&mut s, "/skill:deploy v2").await;
    let msgs = s.messages();
    assert_eq!(
        noruma_llm::skillmsg::skill_invocation_name(&msgs[0]).as_deref(),
        Some("deploy")
    );
    assert!(msgs[0].text().contains("1. build"), "{}", msgs[0].text());
    let user = msgs[1].text();
    assert!(user.contains("deploy") && user.contains("v2"), "{user}");
    assert!(!user.contains("/skill:"), "{user}");

    s.reset();
    drain(&mut s, "/skill:nope x").await;
    assert_eq!(s.messages()[0].text(), "/skill:nope x");
    let warned = warnings.lock().unwrap();
    assert!(
        warned.iter().any(|m| m.contains(r#"unknown skill "nope""#)),
        "{warned:?}"
    );
}
