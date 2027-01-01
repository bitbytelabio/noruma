//! Behavior of the public session API: the real hook registry stored as the session's runner,
//! a consumer that drops the prompt stream, context values crossing into tools and the model,
//! provider error types surviving `run`, the environment switch for background tasks, WebFetch
//! options reaching the tool over a real socket, built-in compaction without a provider, `run`
//! closing its session when the host drops it mid-flight, and a dropped session keeping its
//! background tasks.

use std::error::Error as StdError;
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
use noruma_harness::query::CallModelFn;
use noruma_harness::{Event, QueryDeps};
use noruma_hook::{HookEventKind, HookResult, Registry, func as hook_func};
use noruma_llm::context::Ctx;
use noruma_llm::error::LlmError;
use noruma_llm::types::{ContentBlock, StreamEvent, Usage};
use noruma_permission::{Decision, PermissionMode};
use noruma_tool::schema::{map, s};
use noruma_tool::sys::Sys;
use noruma_tool::tool::{self as tool, Spec, run_fn, text};
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use serde::Deserialize;
use tokio::sync::Notify;

fn tool_turn(id: &str, name: &str, input: &str) -> Vec<StreamEvent> {
    vec![
        StreamEvent::ToolUseStart {
            index: 0,
            id: id.into(),
            name: name.into(),
        },
        StreamEvent::ToolInputJson {
            index: 0,
            partial_json: input.into(),
        },
        StreamEvent::MessageDelta {
            stop_reason: Some("tool_use".into()),
            usage: Usage::default(),
        },
        StreamEvent::MessageStop,
    ]
}

fn text_turn(t: &str) -> Vec<StreamEvent> {
    vec![
        StreamEvent::TextDelta(t.into()),
        StreamEvent::MessageDelta {
            stop_reason: Some("end_turn".into()),
            usage: Usage::default(),
        },
        StreamEvent::MessageStop,
    ]
}

/// A model answering call `i` with `turns[i]`, the last turn after that.
fn scripted(turns: Vec<Vec<StreamEvent>>) -> CallModelFn {
    let n = AtomicUsize::new(0);
    Arc::new(move |_ctx, _req| {
        let i = n.fetch_add(1, Ordering::SeqCst).min(turns.len() - 1);
        let items: Vec<Result<StreamEvent, LlmError>> = turns[i].iter().cloned().map(Ok).collect();
        futures::stream::iter(items).boxed()
    })
}

fn quiet(call_model: CallModelFn) -> Options {
    Options {
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: PermissionMode::BypassPermissions,
        deps: QueryDeps {
            call_model: Some(call_model),
            ..QueryDeps::default()
        },
        ..Options::default()
    }
}

async fn drain(s: &mut Session, input: &str) -> Vec<&'static str> {
    let mut kinds = Vec::new();
    let mut events = s.prompt(&Ctx::background(), input).await;
    while let Some(ev) = events.next().await {
        kinds.push(ev.kind());
    }
    kinds
}

fn find_in_chain<'a, T: StdError + 'static>(
    mut err: &'a (dyn StdError + 'static),
) -> Option<&'a T> {
    loop {
        if let Some(found) = err.downcast_ref::<T>() {
            return Some(found);
        }
        err = err.source()?;
    }
}

#[tokio::test]
async fn hook_registry_fires_through_the_stored_runner() {
    let fired: Arc<Mutex<Vec<HookEventKind>>> = Arc::default();
    let mut reg = Registry::new();
    for kind in [HookEventKind::SessionStart, HookEventKind::UserPromptSubmit] {
        let fired = Arc::clone(&fired);
        reg.on(
            kind,
            hook_func(move |_ctx, ev| {
                fired.lock().unwrap().push(ev.kind);
                let additional_context = if ev.kind == HookEventKind::UserPromptSubmit {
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
        [
            HookEventKind::SessionStart,
            HookEventKind::UserPromptSubmit,
            HookEventKind::UserPromptSubmit
        ],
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

#[tokio::test]
async fn dropped_prompt_stream_keeps_only_the_user_message() {
    let echo = tool::build(Spec {
        name: "Echo".into(),
        description: "Echo.".into(),
        prompt: String::new(),
        schema: Some(map([("type", s("object"))])),
        read_only: None,
        concurrent: None,
        permissions: Some(Arc::new(|_: &Ctx, _: &_, _: &_| Decision::allow())),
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
            if matches!(ev, Event::ToolUse(_)) {
                break;
            }
        }
    }
    assert_eq!(s.messages().len(), 1);
    assert_eq!(s.messages()[0].text(), "first");
    let kinds = drain(&mut s, "second").await;
    assert_eq!(kinds.last().copied(), Some("result"));
    assert!(
        s.messages().len() >= 3,
        "the second run's result replaced the history"
    );
}

#[derive(Clone, Debug, PartialEq)]
struct Marker(&'static str);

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
        permissions: Some(Arc::new(|_: &Ctx, _: &_, _: &_| Decision::allow())),
        run: run_fn(move |ctx, _input, _tc| {
            tool_seen
                .lock()
                .unwrap()
                .push(format!("tool:{:?}", ctx.extension::<Marker>()));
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
            .push(format!("model:{:?}", ctx.extension::<Marker>()));
        inner(ctx, req)
    });
    let mut s = Session::new(Options {
        tools: Some(vec![probe]),
        ..quiet(call_model)
    });
    let ctx = Ctx::background().with_extension(Marker("host"));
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

#[tokio::test]
async fn run_keeps_the_provider_error_type_and_the_text() {
    let call_model: CallModelFn = Arc::new(|_ctx, _req| {
        let items: Vec<Result<StreamEvent, LlmError>> = vec![
            Ok(StreamEvent::TextDelta("partial".into())),
            Err(LlmError::external(GatewayError(529))),
        ];
        futures::stream::iter(items).boxed()
    });
    let (text, err) = run(&Ctx::background(), quiet(call_model), "go").await;
    let err = err.expect("the model error ends the run");
    assert_eq!(find_in_chain::<GatewayError>(&err).map(|e| e.0), Some(529));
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
        s.close();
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
        if let Event::ToolResult(ContentBlock::ToolResult {
            content, is_error, ..
        }) = ev
        {
            let txt: String = content.iter().filter_map(ContentBlock::as_text).collect();
            out = (is_error, txt);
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
        o.permission_mode = PermissionMode::BypassPermissions;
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

#[tokio::test]
async fn goal_verdict_events_and_cancellation_are_prompt_scoped() {
    use noruma_harness::event::{GoalEventKind, TerminalReason};
    use noruma_plan::goal::{VerificationOutcome, goal_verifier};
    for mode in ["auto", "explicit", "blocked", "cancel", "pending"] {
        let (ctx, cancel) = Ctx::background().with_cancel();
        let turns = match mode {
            "explicit" => vec![
                tool_turn(
                    "complete",
                    "CompleteGoal",
                    r#"{"status":"completed","summary":"done"}"#,
                ),
                text_turn("done"),
            ],
            "blocked" => vec![
                tool_turn(
                    "block",
                    "CompleteGoal",
                    r#"{"status":"blocked","summary":"blocked"}"#,
                ),
                text_turn("plain"),
            ],
            _ => vec![text_turn("done")],
        };
        let mut s = Session::new(Options {
            max_turns: (mode == "blocked").then_some(1),
            goal: Some(noruma_agentcore::GoalOptions {
                objective: Some("finish".into()),
                require_explicit_complete: Some(mode == "explicit" || mode == "blocked"),
                verifier: Some(goal_verifier(move |ctx, _| {
                    let c = cancel.clone();
                    Box::pin(async move {
                        if matches!(mode, "cancel" | "pending") {
                            c.cancel();
                            ctx.done().await;
                            if mode == "pending" {
                                std::future::pending::<()>().await;
                            }
                            VerificationOutcome::Blocked {
                                reason: "late".into(),
                            }
                        } else {
                            VerificationOutcome::Passed {
                                notes: "checked".into(),
                            }
                        }
                    })
                })),
                ..Default::default()
            }),
            ..quiet(scripted(turns))
        });
        let evs = tokio::time::timeout(
            Duration::from_secs(2),
            s.prompt(&ctx, "start").await.collect::<Vec<_>>(),
        )
        .await
        .unwrap();
        let completed = |events: &[Event]| {
            events
                .iter()
                .filter(|e| matches!(e,Event::Goal(g) if g.kind==GoalEventKind::Completed))
                .count()
        };
        assert_eq!(
            completed(&evs),
            usize::from(matches!(mode, "auto" | "explicit")),
            "{mode}"
        );
        if matches!(mode, "cancel" | "pending") {
            assert!(matches!(evs.last(),Some(Event::Result(t)) if t.reason.is_aborted()));
            assert!(s.goal().unwrap().is_active());
            continue;
        }
        if mode == "blocked" {
            assert!(
                matches!(evs.last(),Some(Event::Result(t)) if t.reason==TerminalReason::MaxTurns)
            );
        }
        let next = s.prompt(&ctx, "continue").await.collect::<Vec<_>>().await;
        assert_eq!(completed(&next), 0);
        assert!(
            matches!(next.last(),Some(Event::Result(t)) if t.reason==TerminalReason::Completed)
        );
    }
}

#[tokio::test]
async fn micro_only_rewind_preserves_results_live_and_resumed() {
    for resume in [false, true] {
        let dir = std::env::temp_dir().join(noruma_transcript::generate_session_id());
        let tool = tool::build(Spec {
            name: "Read".into(),
            description: String::new(),
            prompt: String::new(),
            schema: Some(map([("type", s("object"))])),
            read_only: None,
            concurrent: None,
            permissions: None,
            raw_input: false,
            run: run_fn(|_, _, _| Box::pin(async { Ok(text("original".repeat(2000))) })),
        });
        let mut turns = Vec::new();
        for i in 0..6 {
            turns.extend([tool_turn(&format!("r{i}"), "Read", "{}"), text_turn("ok")]);
        }
        let mut sess = Session::new(Options {
            tools: Some(vec![tool]),
            session_id: Some("micro".into()),
            transcript: Some(Arc::new(noruma_transcript::Store::open(&dir))),
            checkpoints: Some(Default::default()),
            compactor: Some(Arc::new(noruma_agentcore::BuiltinCompactor::new(
                noruma_compaction::Compactor::new(
                    CompactionConfig {
                        context_window: 40000,
                        max_output_tokens: 1000,
                        ..Default::default()
                    },
                    None,
                ),
            ))),
            ..quiet(scripted(turns))
        });
        for _ in 0..5 {
            drain(&mut sess, "read").await;
        }
        let before = sess.messages().to_vec();
        assert!(format!("{before:?}").contains("originaloriginal"));
        let cp = sess.checkpoint("five").unwrap();
        drain(&mut sess, "sixth").await;
        if resume {
            sess.resume("micro").await.unwrap();
        }
        sess.rewind(&cp.id, noruma_agentcore::RewindMode::Both)
            .await
            .unwrap();
        assert_eq!(sess.messages(), before);
        sess.close_async().await;
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[tokio::test]
async fn proactive_compaction_accounts_for_system_schema_and_tool_growth() {
    for source in ["system", "schema", "result"] {
        let mut o = quiet(scripted(vec![text_turn("unused")]));
        let body = "x".repeat(120000);
        if source == "system" {
            o.system_prompt = vec![body.clone()];
        }
        let tool = tool::build(Spec {
            name: "Bulk".into(),
            description: if source == "schema" {
                body.clone()
            } else {
                String::new()
            },
            prompt: String::new(),
            schema: Some(map([("type", s("object"))])),
            read_only: None,
            concurrent: None,
            permissions: None,
            raw_input: false,
            run: run_fn(move |_, _, _| {
                let body = body.clone();
                Box::pin(async move { Ok(text(body)) })
            }),
        });
        o.tools = Some(vec![tool]);
        o.max_tool_output_chars = Some(200000);
        o.compactor = Some(Arc::new(noruma_agentcore::BuiltinCompactor::new(
            noruma_compaction::Compactor::new(
                CompactionConfig {
                    context_window: 40000,
                    keep_recent: 1,
                    max_output_tokens: 1000,
                    ..Default::default()
                },
                Some(noruma_compaction::summarizer(|_, _| {
                    Box::pin(async { Ok("condensed".into()) })
                })),
            ),
        )));
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        o.deps.call_model = Some(Arc::new(move |_, req| {
            let n = seen.fetch_add(1, Ordering::SeqCst);
            let events = if n == 0 {
                text_turn("ready")
            } else if source == "result" && n == 1 {
                let mut ev = tool_turn("bulk", "Bulk", "{}");
                ev.insert(
                    0,
                    StreamEvent::MessageStart {
                        usage: Usage {
                            input_tokens: 1000,
                            ..Default::default()
                        },
                    },
                );
                ev
            } else {
                assert!(
                    req.messages.iter().any(|m| m.text().contains("condensed")),
                    "{source}"
                );
                text_turn("done")
            };
            futures::stream::iter(events.into_iter().map(Ok)).boxed()
        }));
        let mut sess = Session::new(o);
        drain(&mut sess, &"q".repeat(2000)).await;
        drain(&mut sess, "next").await;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            if source == "result" { 3 } else { 2 }
        );
    }
}

#[tokio::test]
async fn missing_summary_provider_is_a_configuration_error() {
    for non_streaming in [false, true] {
        let mut s = Session::new(Options {
            non_streaming,
            compaction: Some(CompactionConfig {
                context_window: 1500,
                max_output_tokens: 100,
                keep_recent: 1,
                ..CompactionConfig::default()
            }),
            ..quiet(scripted(vec![text_turn("a1"), text_turn("a2")]))
        });
        let ev = s
            .prompt(&Ctx::background(), "first")
            .await
            .next()
            .await
            .unwrap();
        assert!(
            matches!(ev, Event::Result(t) if matches!(t.err, Some(noruma_harness::HarnessError::MissingSummaryProvider)))
        );
    }
}

/// Records each request; answers a handoff prompt with a handoff document, anything else "ok".
#[derive(Default)]
struct HandoffRec(Mutex<Vec<noruma_llm::types::CompletionRequest>>);

impl noruma_llm::Provider for HandoffRec {
    fn stream(
        &self,
        _: &Ctx,
        req: noruma_llm::types::CompletionRequest,
    ) -> noruma_llm::context::BoxStream<StreamEvent> {
        let handoff = req
            .messages
            .last()
            .is_some_and(|m| m.text().contains("write a handoff document"));
        self.0.lock().expect("requests lock").push(req);
        let reply = if handoff {
            "## Goal\nFinish\n\n## Next Steps\n1. Continue"
        } else {
            "ok"
        };
        futures::stream::iter(text_turn(reply).into_iter().map(Ok)).boxed()
    }

    fn complete<'a>(
        &'a self,
        _: &'a Ctx,
        _: noruma_llm::types::CompletionRequest,
    ) -> noruma_llm::context::BoxFuture<'a, Result<noruma_llm::provider::Completion, LlmError>>
    {
        Box::pin(async { Err(LlmError::message("not used")) })
    }
}

#[tokio::test]
async fn builtin_compaction_defaults_to_cache_shaped_handoff() {
    let p = Arc::new(HandoffRec::default());
    let mut s = Session::new(Options {
        provider: Some(Arc::clone(&p) as Arc<dyn noruma_llm::Provider>),
        compaction: Some(CompactionConfig {
            context_window: 40_000,
            max_output_tokens: 1_000,
            keep_recent: 1,
            ..CompactionConfig::default()
        }),
        system_prompt: vec!["SYS".into()],
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: PermissionMode::BypassPermissions,
        ..Options::default()
    });
    drain(&mut s, &"q".repeat(120_000)).await;
    drain(&mut s, "next").await;
    let reqs = p.0.lock().expect("requests lock");
    assert_eq!(reqs.len(), 3, "first prompt, handoff, second prompt");
    let (handoff, sent) = (&reqs[1], &reqs[2]);
    assert!(
        handoff
            .messages
            .last()
            .expect("a prompt")
            .text()
            .contains("write a handoff document"),
        "request 1 is the handoff"
    );
    assert_eq!(handoff.system, sent.system);
    assert_eq!(handoff.tools, sent.tools);
    assert_ne!(handoff.thinking.as_deref(), Some("disabled"));
    let n = handoff.messages.len();
    assert_eq!(handoff.messages[n - 2].text(), "next");
    assert!(
        sent.messages
            .iter()
            .any(|m| m.text().contains("<handoff>\n## Goal\nFinish")),
        "the handoff document replaces the head"
    );
    assert!(
        !sent
            .messages
            .iter()
            .any(|m| m.text().contains("being continued")),
        "a successful handoff skips the summary fallback"
    );
}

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
        if let Event::ToolResult(ContentBlock::ToolResult {
            content, is_error, ..
        }) = ev
        {
            let txt: String = content.iter().filter_map(ContentBlock::as_text).collect();
            result = Some((is_error, txt));
        }
    }
    drop(events);
    s.close();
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
    async fn pid(&self) -> String {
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
            tokio::time::sleep(Duration::from_millis(10)).await;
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
        for m in &req.messages {
            for b in m.blocks() {
                if let ContentBlock::ToolResult { content, .. } = b {
                    for c in content {
                        if let Some(txt) = c.as_text()
                            && let Some((_, rest)) = txt.split_once("Output file: ")
                        {
                            *output.lock().unwrap() =
                                rest.lines().next().unwrap_or_default().to_owned();
                        }
                    }
                }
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
        working_dir: Some(dir.to_path_buf()),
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

#[tokio::test]
async fn dropped_run_closes_its_session() {
    let scratch = Scratch::new("dropped-run");
    let output: Arc<Mutex<String>> = Arc::default();
    let called = Arc::new(Notify::new());
    let second = Arc::clone(&called);
    let hang: CallModelFn = Arc::new(move |_, _| {
        second.notify_one();
        futures::stream::pending().boxed()
    });
    let opts = with_tasks(&scratch.0, background_sleep(Arc::clone(&output), hang));
    let ctx = Ctx::background();
    let pid = tokio::select! {
        _ = run(&ctx, opts, "start") => panic!("the second model call should hang"),
        pid = async {
            tokio::time::timeout(Duration::from_secs(5), called.notified())
                .await
                .expect("the model receives the task output");
            scratch.pid().await
        } => pid,
    };
    let tasks = task_dir(&output);
    assert!(gone(&pid), "the background sleep {pid} outlived run");
    assert!(
        !tasks.parent().unwrap().exists(),
        "close removes the session's task folder {tasks:?}"
    );
}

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
    assert_eq!(kinds.last().copied(), Some("result"));
    drop(s);
    let pid = scratch.pid().await;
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
