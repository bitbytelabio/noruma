//! Agent loop integration tests.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt as _;
use noruma_harness::query::{CallModelFn, query};
use noruma_harness::{Compactor, Event, QueryDeps, QueryInput, Terminal, TerminalReason};
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::error::LlmError;
use noruma_llm::types::{ContentBlock, Message, StreamEvent, Usage};
use noruma_permission::pipeline::Context;
use noruma_permission::{Decision, PermissionMode};
use noruma_tool::Result as ToolCallResult;
use noruma_tool::registry::Registry;
use noruma_tool::schema::{Schema, Value, any_strings, map, s};
use noruma_tool::sys::{OsSys, Sys};
use noruma_tool::tool::{self as tool, CoreTool, Spec, ToolContext, ToolResult, run_fn, text};
use serde_json::value::RawValue;
use tokio::sync::{Notify, mpsc};

fn stop(reason: &str, output_tokens: u64) -> StreamEvent {
    StreamEvent::MessageDelta {
        stop_reason: Some(reason.into()),
        usage: Usage {
            output_tokens,
            ..Usage::default()
        },
    }
}

fn tool_start(id: &str, name: &str) -> StreamEvent {
    StreamEvent::ToolUseStart {
        index: 0,
        id: id.into(),
        name: name.into(),
    }
}

fn tool_input(json: &str) -> StreamEvent {
    StreamEvent::ToolInputJson {
        index: 0,
        partial_json: json.into(),
    }
}

fn scripted(turns: Vec<Vec<StreamEvent>>, calls: Arc<AtomicUsize>) -> CallModelFn {
    Arc::new(move |_ctx, _req| {
        let i = calls.fetch_add(1, Ordering::SeqCst).min(turns.len() - 1);
        let items: Vec<Result<StreamEvent, LlmError>> = turns[i].iter().cloned().map(Ok).collect();
        futures::stream::iter(items).boxed()
    })
}

#[tokio::test]
async fn interleaved_inputs_match_events_execution_and_history() {
    let tool = tool::build(Spec {
        name: "Lookup".into(),
        description: String::new(),
        prompt: String::new(),
        schema: Some(object_schema()),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(|_, raw, _| Box::pin(async move { Ok(text(raw.get())) })),
        raw_input: false,
    });
    let a = r#"{"city":"Paris"}"#;
    let b = r#"{"city":"Tokyo"}"#;
    let model = scripted(
        vec![
            vec![
                tool_start("a", "Lookup"),
                StreamEvent::ToolUseStart {
                    index: 1,
                    id: "b".into(),
                    name: "Lookup".into(),
                },
                tool_input(a),
                StreamEvent::ToolInputJson {
                    index: 1,
                    partial_json: b.into(),
                },
                stop("tool_use", 0),
            ],
            vec![stop("end_turn", 0)],
        ],
        Arc::default(),
    );
    let evs = drain(tool_input_query(vec![tool], None), deps_with(model)).await;
    for (key, want) in [("a", a), ("b", b)] {
        let matches = |block: &ContentBlock| matches!(block,ContentBlock::ToolUse{id,input:Some(raw),..} if id==key && raw.get()==want);
        assert!(
            evs.iter()
                .any(|e| matches!(e,Event::ToolUse(b) if matches(b)))
        );
        assert!(
            terminal(&evs)
                .messages
                .iter()
                .flat_map(|m| &m.content)
                .any(matches)
        );
        assert_eq!(block_text(result_of(&evs, key).0), want);
    }
}
#[tokio::test]
async fn cancel_does_not_dispatch_incomplete_tools() {
    let (ctx, cancel) = Ctx::background().with_cancel();
    let tool = exec_tool("Lookup", false, |_, _| panic!("cancelled tool ran"));
    let model: CallModelFn = Arc::new(move |_, _| {
        let c = cancel.clone();
        futures::stream::iter([Ok(tool_start("X", "Lookup")), Ok(tool_input("{"))])
            .chain(futures::stream::once(async move {
                c.cancel();
                Err(LlmError::message("cancelled"))
            }))
            .boxed()
    });
    let evs: Vec<_> = query(&ctx, tool_input_query(vec![tool], None), deps_with(model))
        .collect()
        .await;
    assert_eq!(terminal(&evs).reason, TerminalReason::AbortedStreaming);
    assert!(!evs.iter().any(|ev| matches!(ev, Event::ToolUse(_))));
}
#[tokio::test]
async fn cancel_buffered_text() {
    let (ctx, cancel) = Ctx::background().with_cancel();
    let mut s = query(
        &ctx,
        QueryInput::default(),
        deps_with(scripted(
            vec![vec![
                StreamEvent::TextDelta("A".into()),
                StreamEvent::TextDelta("B".into()),
                stop("end_turn", 0),
            ]],
            Arc::default(),
        )),
    );
    assert!(matches!(s.next().await,Some(Event::Text(t)) if t=="A"));
    cancel.cancel();
    let rest: Vec<_> = s.collect().await;
    assert!(!rest.iter().any(|e| matches!(e, Event::Text(_))));
    assert_eq!(terminal(&rest).reason, TerminalReason::AbortedStreaming);
    assert!(terminal(&rest).err.is_some());
}
#[tokio::test]
async fn recover_text() {
    for (escalate_max_tokens, max_tokens) in [
        (false, None),
        (true, Some(1000)),
        (true, Some(64000)),
        (true, Some(80000)),
    ] {
        let evs = drain(
            QueryInput {
                escalate_max_tokens,
                max_tokens,
                ..Default::default()
            },
            deps_with(scripted(
                vec![
                    vec![
                        StreamEvent::TextDelta("Hello ".into()),
                        stop("max_tokens", 1),
                    ],
                    vec![StreamEvent::TextDelta("world".into()), stop("end_turn", 1)],
                ],
                Arc::default(),
            )),
        )
        .await;
        assert_eq!(terminal(&evs).text, "Hello world");
        assert!(
            terminal(&evs)
                .messages
                .iter()
                .any(|m| m.text().contains("Resume directly"))
        );
    }
}
#[tokio::test]
async fn escalation_keeps_prefix_and_does_not_lower_the_cap() {
    for initial in [1000, 64000, 80000] {
        let calls = AtomicUsize::new(0);
        let model: CallModelFn = Arc::new(move |_, req| {
            let n = calls.fetch_add(1, Ordering::SeqCst);
            if n > 0 {
                assert_eq!(req.max_tokens, Some(initial.max(64000)));
                assert!(
                    req.messages
                        .last()
                        .unwrap()
                        .text()
                        .contains("Resume directly")
                );
                assert_eq!(
                    req.messages[req.messages.len() - 2].text(),
                    ["Hello ", "wide "][n - 1]
                );
            }
            futures::stream::iter([
                Ok(StreamEvent::TextDelta(
                    ["Hello ", "wide ", "world"][n].into(),
                )),
                Ok(stop(if n == 2 { "end_turn" } else { "max_tokens" }, 1)),
            ])
            .boxed()
        });
        let evs = drain(
            QueryInput {
                escalate_max_tokens: true,
                max_tokens: Some(initial),
                ..Default::default()
            },
            deps_with(model),
        )
        .await;
        assert_eq!(terminal(&evs).text, "Hello wide world");
    }
}
#[tokio::test]
async fn deadline_precedes_token_budget() {
    for settle in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let c = calls.clone();
        let model: CallModelFn = Arc::new(move |_, req| {
            let n = c.fetch_add(1, Ordering::SeqCst);
            if n > 0 {
                assert_eq!(req.messages.last().unwrap().text(), "wrap up");
            }
            futures::stream::once(async move {
                if n == 0 {
                    tokio::time::sleep(Duration::from_millis(150)).await;
                }
                Ok(StreamEvent::TextDelta("done".into()))
            })
            .chain(futures::stream::iter([Ok(stop("end_turn", 500))]))
            .boxed()
        });
        let evs = drain(
            QueryInput {
                settlement: settle.then(|| noruma_harness::query::Settlement {
                    prompt: "wrap up".into(),
                    ..Default::default()
                }),
                max_duration: Some(Duration::from_millis(100)),
                token_budget: Some(1000),
                ..Default::default()
            },
            deps_with(model),
        )
        .await;
        assert_eq!(terminal(&evs).reason, TerminalReason::Timeout);
        assert_eq!(calls.load(Ordering::SeqCst), if settle { 2 } else { 1 });
    }
}
fn object_schema() -> Schema {
    map([("type", s("object"))])
}

fn allow_all() -> tool::PermissionsFn {
    Arc::new(|_: &Ctx, _: &RawValue, _: &Context| Decision::allow())
}

async fn drain(input: QueryInput, deps: QueryDeps) -> Vec<Event> {
    let mut out = Vec::new();
    let mut stream = query(&Ctx::background(), input, deps);
    while let Some(ev) = stream.next().await {
        out.push(ev);
    }
    out
}

fn terminal(evs: &[Event]) -> &Terminal {
    let last = evs.last().and_then(Event::as_terminal);
    last.unwrap_or_else(|| panic!("the run must end with a terminal event, got {evs:?}"))
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_turn_without_hooks_or_recorder() {
    let bash = tool::build(Spec {
        name: "Bash".into(),
        description: String::new(),
        prompt: String::new(),
        schema: Some(object_schema()),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(|_, _, _| Box::pin(async { Ok(text("hi\n")) })),
        raw_input: false,
    });
    let calls = Arc::new(AtomicUsize::new(0));
    let model = scripted(
        vec![
            vec![
                tool_start("c1", "Bash"),
                tool_input(r#"{"command":"echo hi"}"#),
                stop("tool_use", 0),
            ],
            vec![StreamEvent::TextDelta("done".into()), stop("end_turn", 0)],
        ],
        Arc::clone(&calls),
    );
    let input = QueryInput {
        messages: vec![Message::user_text("go")],
        tools: Some(Arc::new(Registry::new([bash]))),
        permission_mode: PermissionMode::BypassPermissions,
        ..QueryInput::default()
    };
    let evs = drain(
        input,
        QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
    )
    .await;
    let kinds: Vec<&str> = evs.iter().map(Event::kind).collect();
    assert_eq!(kinds, ["tool_use", "tool_result", "text", "result"]);
    let t = terminal(&evs);
    assert_eq!(
        (t.reason, t.text.as_str(), t.turns),
        (TerminalReason::Completed, "done", 2)
    );
    assert_eq!(t.messages.len(), 4);
    match &t.messages[2].content[0] {
        ContentBlock::ToolResult {
            tool_use_id,
            content,
            ..
        } => {
            assert_eq!(tool_use_id, "c1");
            assert_eq!(content[0].as_text(), Some("hi\n"));
        }
        other => panic!("expected tool_result, got {other:?}"),
    }
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn mis_cased_tool_name_runs_registered_tool() {
    let bash = tool::build(Spec {
        name: "Bash".into(),
        description: String::new(),
        prompt: String::new(),
        schema: Some(object_schema()),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(|_, _, _| Box::pin(async { Ok(text("hi\n")) })),
        raw_input: false,
    });
    let model = scripted(
        vec![
            vec![
                tool_start("c1", "bash"),
                tool_input(r#"{"command":"echo hi"}"#),
                stop("tool_use", 0),
            ],
            vec![StreamEvent::TextDelta("done".into()), stop("end_turn", 0)],
        ],
        Arc::new(AtomicUsize::new(0)),
    );
    let input = QueryInput {
        messages: vec![Message::user_text("go")],
        tools: Some(Arc::new(Registry::new([bash]))),
        permission_mode: PermissionMode::BypassPermissions,
        ..QueryInput::default()
    };
    let evs = drain(
        input,
        QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
    )
    .await;
    let kinds: Vec<&str> = evs.iter().map(Event::kind).collect();
    assert_eq!(kinds, ["tool_use", "tool_result", "text", "result"]);
    let used = evs.iter().find_map(|e| match e {
        Event::ToolUse(ContentBlock::ToolUse { name, .. }) => Some(name.as_str()),
        _ => None,
    });
    assert_eq!(used, Some("Bash"));
    let t = terminal(&evs);
    let asst = t.messages[1].content.iter().find_map(|b| match b {
        ContentBlock::ToolUse { name, .. } => Some(name.as_str()),
        _ => None,
    });
    assert_eq!(asst, Some("Bash"));
    match &t.messages[2].content[0] {
        ContentBlock::ToolResult {
            content, is_error, ..
        } => {
            assert!(!is_error);
            assert_eq!(content[0].as_text(), Some("hi\n"));
        }
        other => panic!("expected tool_result, got {other:?}"),
    }
}

struct EmptyView;

impl Compactor for EmptyView {
    fn pre<'a>(&'a self, _: &'a Ctx, msgs: Vec<Message>, _: u64) -> BoxFuture<'a, Vec<Message>> {
        Box::pin(async move { msgs })
    }
    fn reactive<'a>(&'a self, _: &'a Ctx, _: &[Message]) -> BoxFuture<'a, Option<Vec<Message>>> {
        Box::pin(async move { None })
    }
    fn is_overflow(&self, _: &(dyn std::error::Error + 'static)) -> bool {
        false
    }
    fn view(&self, _: &Ctx, _: &[Message]) -> Option<Vec<Message>> {
        Some(Vec::new())
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn iteration_backstop_ends_with_max_turns() {
    let calls = Arc::new(AtomicUsize::new(0));
    let model = scripted(
        vec![vec![
            StreamEvent::TextDelta("x".into()),
            stop("end_turn", 1000),
        ]],
        Arc::clone(&calls),
    );
    let input = QueryInput {
        token_budget: Some(u64::MAX),
        compactor: Some(Arc::new(EmptyView)),
        ..QueryInput::default()
    };
    let mut stream = query(
        &Ctx::background(),
        input,
        QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
    );
    let mut last = None;
    while let Some(ev) = stream.next().await {
        last = Some(ev);
    }
    let t = last.and_then(Event::into_terminal).unwrap_or_default();
    assert_eq!(t.reason, TerminalReason::MaxTurns);
    assert_eq!(calls.load(Ordering::SeqCst), 10000);
    assert_eq!(t.turns, 1);
    assert_eq!(t.messages.len(), 20000);
}

#[tokio::test(flavor = "multi_thread")]
#[should_panic(expected = "QueryInput.tools is None")]
async fn tool_call_without_registry_panics() {
    let calls = Arc::new(AtomicUsize::new(0));
    let model = scripted(
        vec![vec![tool_start("c1", "Bash"), stop("tool_use", 0)]],
        calls,
    );
    drain(
        QueryInput::default(),
        QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[should_panic(expected = "no QueryDeps.call_model")]
async fn model_call_without_provider_panics() {
    drain(QueryInput::default(), QueryDeps::default()).await;
}

#[tokio::test(flavor = "multi_thread")]
#[should_panic(expected = "no QueryDeps.call_model_sync")]
async fn sync_model_call_without_provider_panics() {
    drain(
        QueryInput {
            non_streaming: true,
            ..QueryInput::default()
        },
        QueryDeps::default(),
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn dropped_stream_leaves_tools_running_and_ends_the_deadline_context() {
    let release = Arc::new(Notify::new());
    let (tx, mut rx) = mpsc::unbounded_channel::<&'static str>();
    let slow = {
        let (release, tx) = (Arc::clone(&release), tx.clone());
        tool::build(Spec {
            name: "Slow".into(),
            description: String::new(),
            prompt: String::new(),
            schema: Some(object_schema()),
            read_only: None,
            concurrent: None,
            permissions: Some(allow_all()),
            run: run_fn(move |ctx, _, _| {
                let (release, tx) = (Arc::clone(&release), tx.clone());
                Box::pin(async move {
                    let _ = tx.send("started");
                    ctx.done().await;
                    let _ = tx.send("tool context ended");
                    release.notified().await;
                    let _ = tx.send("finished");
                    Ok(text("late"))
                })
            }),
            raw_input: false,
        })
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let model = scripted(
        vec![vec![tool_start("s", "Slow"), stop("tool_use", 0)]],
        calls,
    );
    let input = QueryInput {
        tools: Some(Arc::new(Registry::new([slow]))),
        max_duration: Some(Duration::from_secs(3600)),
        ..QueryInput::default()
    };
    let mut stream = query(
        &Ctx::background(),
        input,
        QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
    );
    let first = stream.next().await.expect("first event");
    assert_eq!(first.kind(), "tool_use");
    let next = tokio::time::timeout(Duration::from_millis(200), stream.next()).await;
    assert!(next.is_err(), "the run waits for the tool");
    assert_eq!(rx.recv().await, Some("started"));
    drop(stream);
    assert_eq!(rx.recv().await, Some("tool context ended"));
    release.notify_one();
    assert_eq!(rx.recv().await, Some("finished"));
}

#[test]
fn query_deps_defaults() {
    let mut deps = QueryDeps::default();
    deps.with_defaults(&QueryInput::default());
    let Some(new_id) = deps.new_id.clone() else {
        panic!("with_defaults installs NewID");
    };
    assert_eq!((new_id(), new_id()), ("id_1".to_owned(), "id_2".to_owned()));
    assert!(deps.call_model.is_none() && deps.call_model_sync.is_none());
}

struct InW;

impl Sys for InW {
    fn getenv(&self, key: &str) -> Option<String> {
        OsSys.getenv(key)
    }
    fn getwd(&self) -> std::io::Result<PathBuf> {
        Ok(PathBuf::from("/w"))
    }
    fn environ(&self) -> Vec<(String, String)> {
        OsSys.environ()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn relative_output_dir_resolves_against_deps_sys() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let probe = {
        let seen = Arc::clone(&seen);
        tool::build(Spec {
            name: "Probe".into(),
            description: String::new(),
            prompt: String::new(),
            schema: Some(object_schema()),
            read_only: None,
            concurrent: None,
            permissions: Some(allow_all()),
            run: run_fn(move |_, _, tc| {
                if let (Ok(mut s), Some(tc)) = (seen.lock(), tc) {
                    s.push((tc.max_output_chars, tc.output_dir.clone()));
                }
                Box::pin(async { Ok(text("ok")) })
            }),
            raw_input: false,
        })
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let model = scripted(
        vec![
            vec![tool_start("p", "Probe"), stop("tool_use", 0)],
            vec![StreamEvent::TextDelta("x".into()), stop("end_turn", 0)],
        ],
        calls,
    );
    let input = QueryInput {
        tools: Some(Arc::new(Registry::new([probe]))),
        tool_output_dir: Some(PathBuf::from("rel")),
        untrusted_output_boundary: true,
        ..QueryInput::default()
    };
    let deps = QueryDeps {
        call_model: Some(model),
        sys: Some(Arc::new(InW)),
        ..QueryDeps::default()
    };
    let evs = drain(input, deps).await;
    assert_eq!(terminal(&evs).reason, TerminalReason::Completed);
    let seen = seen.lock().map(|s| s.clone()).unwrap_or_default();
    assert_eq!(
        seen,
        [(Some(30000 - (256 + 192 + 6)), Some(PathBuf::from("rel")))]
    );
}

struct Bare;

impl CoreTool for Bare {
    fn name(&self) -> &str {
        "Bare"
    }
    fn description(&self) -> &str {
        ""
    }
    fn prompt(&self) -> &str {
        ""
    }
    fn input_schema(&self) -> Option<&Schema> {
        static SCHEMA: std::sync::LazyLock<Schema> = std::sync::LazyLock::new(|| {
            map([
                ("type", s("object")),
                ("required", any_strings(&["content"])),
            ])
        });
        Some(&SCHEMA)
    }
    fn is_read_only(&self, _: &RawValue) -> bool {
        false
    }
    fn is_concurrency_safe(&self, _: &RawValue) -> bool {
        false
    }
    fn check_permissions(&self, _: &Ctx, _: &RawValue, _: &Context) -> Decision {
        Decision::allow()
    }
    fn call<'a>(
        &'a self,
        _: &'a Ctx,
        _: &'a RawValue,
        _: Option<&'a ToolContext>,
    ) -> BoxFuture<'a, ToolCallResult<ToolResult>> {
        Box::pin(async { Ok(text("ran")) })
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn tools_without_the_optional_interface_are_validated() {
    let calls = Arc::new(AtomicUsize::new(0));
    let model = scripted(
        vec![
            vec![
                tool_start("b", "Bare"),
                tool_input(r#"{"content":[{"a"#),
                stop("tool_use", 0),
            ],
            vec![StreamEvent::TextDelta("x".into()), stop("end_turn", 0)],
        ],
        calls,
    );
    let input = QueryInput {
        tools: Some(Arc::new(Registry::new([Arc::new(Bare) as tool::Tool]))),
        ..QueryInput::default()
    };
    let evs = drain(
        input,
        QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
    )
    .await;
    let res = evs
        .iter()
        .find_map(|e| match e {
            Event::ToolResult(b) => Some(b),
            _ => None,
        })
        .expect("tool result event");
    match res {
        ContentBlock::ToolResult {
            is_error, content, ..
        } => {
            assert!(
                *is_error,
                "a host tool without AcceptsRawInput is schema-checked"
            );
            assert!(
                content[0]
                    .as_text()
                    .is_some_and(|t| t.contains("invalid tool input"))
            );
        }
        other => panic!("expected tool_result, got {other:?}"),
    }
    assert_eq!(evs.last().map(Event::kind), Some("result"));
    assert_eq!(
        Bare.input_schema().and_then(|s| s.get("type")),
        Some(&Value::String("object".into()))
    );
}

type Requests = Arc<Mutex<Vec<noruma_llm::types::CompletionRequest>>>;

fn recording(turns: Vec<Vec<StreamEvent>>, reqs: Requests) -> CallModelFn {
    Arc::new(move |_ctx, req| {
        let mut g = reqs.lock().expect("requests lock");
        let i = g.len().min(turns.len() - 1);
        g.push(req);
        let items: Vec<Result<StreamEvent, LlmError>> = turns[i].iter().cloned().map(Ok).collect();
        futures::stream::iter(items).boxed()
    })
}

fn deps_with(model: CallModelFn) -> QueryDeps {
    QueryDeps {
        call_model: Some(model),
        ..QueryDeps::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn inbox_message_reaches_next_request() {
    let inbox = noruma_harness::Inbox::new();
    let tool_inbox = Arc::clone(&inbox);
    let poke = tool::build(Spec {
        name: "Poke".into(),
        description: String::new(),
        prompt: String::new(),
        schema: Some(object_schema()),
        read_only: None,
        concurrent: None,
        permissions: Some(allow_all()),
        run: run_fn(move |_, _, _| {
            tool_inbox.push("<message from=\"scout-1\">hello main</message>".into());
            Box::pin(async { Ok(text("ok")) })
        }),
        raw_input: false,
    });
    let reqs = Requests::default();
    let model = recording(
        vec![
            vec![
                tool_start("c1", "Poke"),
                tool_input("{}"),
                stop("tool_use", 0),
            ],
            vec![StreamEvent::TextDelta("done".into()), stop("end_turn", 0)],
        ],
        Arc::clone(&reqs),
    );
    let input = QueryInput {
        messages: vec![Message::user_text("go")],
        tools: Some(Arc::new(Registry::new([poke]))),
        inbox: Some(inbox),
        ..QueryInput::default()
    };
    let evs = drain(input, deps_with(model)).await;
    assert_eq!(terminal(&evs).reason, TerminalReason::Completed);
    let reqs = reqs.lock().expect("requests lock");
    assert_eq!(reqs.len(), 2);
    let last = reqs[1].messages.last().expect("a message");
    assert_eq!(
        last.text(),
        "<message from=\"scout-1\">hello main</message>"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn held_background_task_delays_stop() {
    let mgr = Arc::new(
        noruma_tool::task::Manager::new(&format!("harness-hold-{}", std::process::id()))
            .expect("task manager"),
    );
    let ext = mgr
        .register_external(noruma_tool::task::ExternalSpec {
            id: "scout-1".into(),
            output_path: "/tmp/scout-1.md".into(),
            hold_stop: true,
            ..noruma_tool::task::ExternalSpec::default()
        })
        .expect("register");
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        ext.finish(true, "Agent scout-1 done");
    });
    let reqs = Requests::default();
    let model = recording(
        vec![
            vec![
                StreamEvent::TextDelta("waiting".into()),
                stop("end_turn", 0),
            ],
            vec![StreamEvent::TextDelta("final".into()), stop("end_turn", 0)],
        ],
        Arc::clone(&reqs),
    );
    let input = QueryInput {
        messages: vec![Message::user_text("go")],
        tools: Some(Arc::new(Registry::default())),
        tasks: Some(Arc::clone(&mgr)),
        ..QueryInput::default()
    };
    let evs = drain(input, deps_with(model)).await;
    let t = terminal(&evs);
    assert_eq!(
        (t.reason, t.text.as_str()),
        (TerminalReason::Completed, "final")
    );
    let reqs = reqs.lock().expect("requests lock");
    assert_eq!(reqs.len(), 2, "the tool-less first turn must be held");
    let last = reqs[1].messages.last().expect("a message").text();
    assert!(
        last.contains("<task-notification>") && last.contains("<task-type>agent</task-type>"),
        "second request must carry the agent notification, got {last}"
    );
    mgr.cleanup();
}

#[tokio::test(flavor = "multi_thread")]
async fn reasoning_effort_reaches_request() {
    let reqs = Requests::default();
    let model = recording(
        vec![vec![
            StreamEvent::TextDelta("ok".into()),
            stop("end_turn", 0),
        ]],
        Arc::clone(&reqs),
    );
    let input = QueryInput {
        messages: vec![Message::user_text("go")],
        reasoning_effort: Some("high".into()),
        ..QueryInput::default()
    };
    drain(input, deps_with(model)).await;
    assert_eq!(
        reqs.lock().expect("requests lock")[0]
            .reasoning_effort
            .as_deref(),
        Some("high")
    );
}

/// Records the live request shape each `prepare` receives; leaves history untouched.
struct LiveShape(Requests);

impl Compactor for LiveShape {
    fn prepare<'a>(
        &'a self,
        _: &'a Ctx,
        msgs: Vec<Message>,
        _: u64,
        _: usize,
        _: u64,
        live: &'a noruma_llm::types::CompletionRequest,
    ) -> BoxFuture<'a, Vec<Message>> {
        self.0.lock().expect("live lock").push(live.clone());
        Box::pin(async move { msgs })
    }
    fn pre<'a>(&'a self, _: &'a Ctx, msgs: Vec<Message>, _: u64) -> BoxFuture<'a, Vec<Message>> {
        Box::pin(async move { msgs })
    }
    fn reactive<'a>(&'a self, _: &'a Ctx, _: &[Message]) -> BoxFuture<'a, Option<Vec<Message>>> {
        Box::pin(async move { None })
    }
    fn is_overflow(&self, _: &(dyn std::error::Error + 'static)) -> bool {
        false
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn compactor_sees_the_live_request_shape() {
    let reqs = Requests::default();
    let model = recording(
        vec![vec![
            StreamEvent::TextDelta("ok".into()),
            stop("end_turn", 0),
        ]],
        Arc::clone(&reqs),
    );
    let shapes = Requests::default();
    let input = QueryInput {
        messages: vec![Message::user_text("go")],
        system: vec!["SYS".into()],
        system_reminder: "<system-reminder>r</system-reminder>".into(),
        reasoning_effort: Some("high".into()),
        compactor: Some(Arc::new(LiveShape(Arc::clone(&shapes)))),
        ..QueryInput::default()
    };
    drain(input, deps_with(model)).await;
    let shapes = shapes.lock().expect("live lock");
    let reqs = reqs.lock().expect("requests lock");
    assert_eq!((shapes.len(), reqs.len()), (1, 1));
    let (live, sent) = (&shapes[0], &reqs[0]);
    let n = live.messages.len();
    assert_eq!(sent.messages[..n], live.messages[..]);
    assert_eq!(sent.messages[n].text(), "go");
    assert_eq!(
        noruma_llm::types::CompletionRequest {
            messages: vec![],
            ..sent.clone()
        },
        noruma_llm::types::CompletionRequest {
            messages: vec![],
            ..live.clone()
        }
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn held_stop_ends_with_timeout_at_the_deadline() {
    let mgr = Arc::new(
        noruma_tool::task::Manager::new(&format!("harness-deadline-{}", std::process::id()))
            .expect("task manager"),
    );
    let _never = mgr
        .register_external(noruma_tool::task::ExternalSpec {
            id: "stuck-1".into(),
            hold_stop: true,
            ..noruma_tool::task::ExternalSpec::default()
        })
        .expect("register");
    let reqs = Requests::default();
    let model = recording(
        vec![vec![
            StreamEvent::TextDelta("waiting".into()),
            stop("end_turn", 0),
        ]],
        Arc::clone(&reqs),
    );
    let input = QueryInput {
        messages: vec![Message::user_text("go")],
        tools: Some(Arc::new(Registry::default())),
        tasks: Some(Arc::clone(&mgr)),
        max_duration: Some(Duration::from_millis(200)),
        ..QueryInput::default()
    };
    let evs = tokio::time::timeout(Duration::from_secs(5), drain(input, deps_with(model)))
        .await
        .expect("the deadline must end the held stop");
    assert_eq!(terminal(&evs).reason, TerminalReason::Timeout);
    mgr.cleanup();
}

// ---- Streaming tool executor: concurrency, FIFO exclusivity, ordering, interrupts. ----

const BOUND: Duration = Duration::from_secs(10);

fn exec_tool(
    name: &str,
    safe: bool,
    run: impl for<'a> Fn(&'a Ctx, Option<&'a ToolContext>) -> BoxFuture<'a, ToolCallResult<ToolResult>>
    + Send
    + Sync
    + 'static,
) -> tool::Tool {
    tool::build(Spec {
        name: name.into(),
        description: String::new(),
        prompt: String::new(),
        schema: Some(object_schema()),
        read_only: None,
        concurrent: Some(Arc::new(move |_: &RawValue| safe)),
        permissions: None,
        run: run_fn(move |ctx, _, tc| run(ctx, tc)),
        raw_input: false,
    })
}

fn multi_tool_model(calls: &[(&str, &str)]) -> CallModelFn {
    let mut first = Vec::new();
    for (id, name) in calls {
        first.push(tool_start(id, name));
        first.push(tool_input("{}"));
    }
    first.push(stop("tool_use", 0));
    scripted(
        vec![
            first,
            vec![StreamEvent::TextDelta("done".into()), stop("end_turn", 0)],
        ],
        Arc::new(AtomicUsize::new(0)),
    )
}

fn tool_input_query(tools: Vec<tool::Tool>, max_concurrency: Option<usize>) -> QueryInput {
    QueryInput {
        messages: vec![Message::user_text("go")],
        tools: Some(Arc::new(Registry::new(tools))),
        permission_mode: PermissionMode::BypassPermissions,
        max_concurrency,
        ..QueryInput::default()
    }
}

async fn run_bounded(ctx: &Ctx, input: QueryInput, model: CallModelFn) -> Vec<Event> {
    let deps = QueryDeps {
        call_model: Some(model),
        ..QueryDeps::default()
    };
    let fut = async {
        let mut out = Vec::new();
        let mut stream = query(ctx, input, deps);
        while let Some(ev) = stream.next().await {
            out.push(ev);
        }
        out
    };
    tokio::time::timeout(BOUND, fut)
        .await
        .expect("query must finish within the bound")
}

fn result_ids(evs: &[Event]) -> Vec<String> {
    evs.iter()
        .filter_map(|e| match e {
            Event::ToolResult(ContentBlock::ToolResult { tool_use_id, .. }) => {
                Some(tool_use_id.clone())
            }
            _ => None,
        })
        .collect()
}

fn terminal_result_ids(t: &Terminal) -> Vec<String> {
    t.messages
        .iter()
        .flat_map(|m| m.content.iter())
        .filter_map(|b| match b {
            ContentBlock::ToolResult { tool_use_id, .. } => Some(tool_use_id.clone()),
            _ => None,
        })
        .collect()
}

#[derive(Default)]
struct Gauge {
    now: AtomicUsize,
    peak: AtomicUsize,
}

impl Gauge {
    fn enter(&self) {
        let n = self.now.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(n, Ordering::SeqCst);
    }
    fn leave(&self) {
        self.now.fetch_sub(1, Ordering::SeqCst);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_safe_tools_overlap() {
    let gauge = Arc::new(Gauge::default());
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let mk = |name: &str| {
        let (g, b) = (Arc::clone(&gauge), Arc::clone(&barrier));
        exec_tool(name, true, move |_, _| {
            let (g, b) = (Arc::clone(&g), Arc::clone(&b));
            Box::pin(async move {
                g.enter();
                let _ = tokio::time::timeout(BOUND, b.wait()).await;
                g.leave();
                Ok(text("ok"))
            })
        })
    };
    let evs = run_bounded(
        &Ctx::background(),
        tool_input_query(vec![mk("A"), mk("B")], None),
        multi_tool_model(&[("c1", "A"), ("c2", "B")]),
    )
    .await;
    assert_eq!(terminal(&evs).reason, TerminalReason::Completed);
    assert_eq!(gauge.peak.load(Ordering::SeqCst), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn stream_error_settles_tools_without_dispatching_queued_work() {
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let done = Arc::new(Notify::new());
    let ran = Arc::new(AtomicUsize::new(0));
    let a = exec_tool("A", true, {
        let (start, gate, done) = (started.clone(), release.clone(), done.clone());
        move |_, _| {
            let (start, gate, done) = (start.clone(), gate.clone(), done.clone());
            Box::pin(async move {
                start.notify_one();
                gate.notified().await;
                done.notify_one();
                Ok(text("late"))
            })
        }
    });
    let b = exec_tool("B", false, {
        let ran = ran.clone();
        move |_, _| {
            ran.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok(text("B")) })
        }
    });
    let model: CallModelFn = Arc::new(move |_, _| {
        let started = started.clone();
        futures::stream::iter(
            [
                tool_start("a", "A"),
                tool_input("{}"),
                tool_start("b", "B"),
                tool_input("{}"),
                stop("tool_use", 0),
            ]
            .into_iter()
            .map(Ok),
        )
        .chain(futures::stream::once(async move {
            started.notified().await;
            Err(LlmError::message("disconnected"))
        }))
        .boxed()
    });
    let evs = run_bounded(
        &Ctx::background(),
        tool_input_query(vec![a, b], None),
        model,
    )
    .await;
    assert_eq!(terminal(&evs).reason, TerminalReason::ModelError);
    assert_eq!(result_ids(&evs), ["a", "b"]);
    assert_eq!(terminal_result_ids(terminal(&evs)), ["a", "b"]);
    release.notify_one();
    tokio::time::timeout(BOUND, done.notified()).await.unwrap();
    tokio::task::yield_now().await;
    assert_eq!(ran.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn unsafe_tool_waits_for_earlier_and_blocks_later() {
    let log = Arc::new(Mutex::new(Vec::<String>::new()));
    let mk = |name: &'static str, safe: bool| {
        let log = Arc::clone(&log);
        exec_tool(name, safe, move |_, _| {
            let log = Arc::clone(&log);
            Box::pin(async move {
                log.lock().unwrap().push(format!("{name} start"));
                tokio::time::sleep(Duration::from_millis(5)).await;
                log.lock().unwrap().push(format!("{name} end"));
                Ok(text(name))
            })
        })
    };
    let evs = run_bounded(
        &Ctx::background(),
        tool_input_query(vec![mk("A", true), mk("B", false), mk("C", true)], None),
        multi_tool_model(&[("c1", "A"), ("c2", "B"), ("c3", "C")]),
    )
    .await;
    assert_eq!(terminal(&evs).reason, TerminalReason::Completed);
    assert_eq!(
        *log.lock().unwrap(),
        ["A start", "A end", "B start", "B end", "C start", "C end"]
    );
    assert_eq!(result_ids(&evs), ["c1", "c2", "c3"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn results_are_recorded_in_call_order_even_if_later_finishes_first() {
    let second_done = Arc::new(Notify::new());
    let slow = {
        let done = Arc::clone(&second_done);
        exec_tool("Slow", true, move |_, _| {
            let done = Arc::clone(&done);
            Box::pin(async move {
                let _ = tokio::time::timeout(BOUND, done.notified()).await;
                Ok(text("slow"))
            })
        })
    };
    let fast = {
        let done = Arc::clone(&second_done);
        exec_tool("Fast", true, move |_, _| {
            let done = Arc::clone(&done);
            Box::pin(async move {
                done.notify_one();
                Ok(text("fast"))
            })
        })
    };
    let evs = run_bounded(
        &Ctx::background(),
        tool_input_query(vec![slow, fast], None),
        multi_tool_model(&[("c1", "Slow"), ("c2", "Fast")]),
    )
    .await;
    let t = terminal(&evs);
    assert_eq!(t.reason, TerminalReason::Completed);
    assert_eq!(terminal_result_ids(t), ["c1", "c2"]);
    let mut streamed = result_ids(&evs);
    streamed.sort();
    assert_eq!(
        streamed,
        ["c1", "c2"],
        "every result is streamed exactly once"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn max_concurrency_one_serializes_safe_tools() {
    let gauge = Arc::new(Gauge::default());
    let mk = |name: &str| {
        let g = Arc::clone(&gauge);
        exec_tool(name, true, move |_, _| {
            let g = Arc::clone(&g);
            Box::pin(async move {
                g.enter();
                tokio::time::sleep(Duration::from_millis(5)).await;
                g.leave();
                Ok(text("ok"))
            })
        })
    };
    let evs = run_bounded(
        &Ctx::background(),
        tool_input_query(vec![mk("A"), mk("B"), mk("C")], Some(1)),
        multi_tool_model(&[("c1", "A"), ("c2", "B"), ("c3", "C")]),
    )
    .await;
    assert_eq!(terminal(&evs).reason, TerminalReason::Completed);
    assert_eq!(gauge.peak.load(Ordering::SeqCst), 1);
    assert_eq!(terminal_result_ids(terminal(&evs)), ["c1", "c2", "c3"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn cancel_mid_tools_yields_interrupted_results() {
    let (ctx, cancel) = Ctx::background().with_cancel();
    let blocker = exec_tool("Block", true, move |_, _| {
        let cancel = cancel.clone();
        Box::pin(async move {
            cancel.cancel();
            futures::future::pending::<()>().await;
            Ok(text("unreachable"))
        })
    });
    let queued = exec_tool("Mut", false, |_, _| Box::pin(async { Ok(text("ran")) }));
    let evs = run_bounded(
        &ctx,
        tool_input_query(vec![blocker, queued], None),
        multi_tool_model(&[("c1", "Block"), ("c2", "Mut")]),
    )
    .await;
    assert_eq!(terminal(&evs).reason, TerminalReason::AbortedTools);
    let results: Vec<&ContentBlock> = evs
        .iter()
        .filter_map(|e| match e {
            Event::ToolResult(b) => Some(b),
            _ => None,
        })
        .collect();
    assert_eq!(results.len(), 2);
    for r in results {
        match r {
            ContentBlock::ToolResult {
                tool_use_id,
                is_error,
                content,
            } => {
                assert!(*is_error, "{tool_use_id}");
                assert_eq!(content[0].as_text(), Some("tool execution interrupted"));
            }
            other => panic!("expected tool_result, got {other:?}"),
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn progress_emit_surfaces_as_progress_event() {
    let t = exec_tool("Prog", false, |_, tc| {
        Box::pin(async move {
            tool::progress(tc, "working");
            Ok(text("ok"))
        })
    });
    let evs = run_bounded(
        &Ctx::background(),
        tool_input_query(vec![t], None),
        multi_tool_model(&[("c1", "Prog")]),
    )
    .await;
    let kinds: Vec<&str> = evs.iter().map(Event::kind).collect();
    let prog = kinds
        .iter()
        .position(|k| *k == "progress")
        .expect("progress event");
    let res = kinds
        .iter()
        .position(|k| *k == "tool_result")
        .expect("tool result");
    assert!(prog < res, "{kinds:?}");
    assert!(matches!(&evs[prog], Event::Progress(msg) if msg == "working"));
}

// ---- Nested dispatch: tools calling tools through the full pipeline. ----

fn nesting_tools() -> Vec<tool::Tool> {
    let outer = exec_tool("Outer", false, |ctx, tc| {
        let dispatch = tc.and_then(|t| t.dispatch.clone()).expect("dispatch");
        let ctx = ctx.clone();
        Box::pin(async move {
            let input = RawValue::from_string("{}".into()).expect("valid json");
            Ok(dispatch(ctx, "Inner".into(), input).await)
        })
    });
    let inner = exec_tool("Inner", true, |_, _| {
        Box::pin(async { Ok(text("inner-ok")) })
    });
    vec![outer, inner]
}

fn result_of<'e>(evs: &'e [Event], id: &str) -> (&'e [ContentBlock], bool) {
    evs.iter()
        .find_map(|e| match e {
            Event::ToolResult(ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            }) if tool_use_id == id => Some((content.as_slice(), *is_error)),
            _ => None,
        })
        .expect("tool result for the call")
}

fn block_text(content: &[ContentBlock]) -> String {
    content.iter().filter_map(ContentBlock::as_text).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn nested_dispatch_runs_inner_tool() {
    // `max_concurrency = 1`: the nested call must not wait for the parent's permit.
    let evs = run_bounded(
        &Ctx::background(),
        tool_input_query(nesting_tools(), Some(1)),
        multi_tool_model(&[("c1", "Outer")]),
    )
    .await;
    let (content, is_error) = result_of(&evs, "c1");
    assert!(!is_error, "{content:?}");
    assert_eq!(block_text(content), "inner-ok");
}

#[tokio::test(flavor = "multi_thread")]
async fn nested_dispatch_respects_deny_rules() {
    let evs = run_bounded(
        &Ctx::background(),
        QueryInput {
            disallowed: vec!["Inner".into()],
            ..tool_input_query(nesting_tools(), None)
        },
        multi_tool_model(&[("c1", "Outer")]),
    )
    .await;
    let (content, is_error) = result_of(&evs, "c1");
    assert!(is_error, "{content:?}");
    assert_eq!(
        block_text(content),
        "Tool call was not permitted: denied: tool 'Inner' is disallowed by policy"
    );
}

/// A tool result that trips the provider's content policy (a planted "context bomb") is
/// withheld and the turn retried, instead of the provider error ending the session.
#[tokio::test]
async fn content_policy_rejection_withholds_tool_output_and_continues() {
    let tool = tool::build(Spec {
        name: "Lookup".into(),
        description: String::new(),
        prompt: String::new(),
        schema: Some(object_schema()),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(|_, _, _| Box::pin(async move { Ok(text("SECRET=BOMB")) })),
        raw_input: false,
    });
    let calls = Arc::new(AtomicUsize::new(0));
    let c = Arc::clone(&calls);
    let model: CallModelFn = Arc::new(move |_ctx, req| {
        let n = c.fetch_add(1, Ordering::SeqCst);
        let bombed = serde_json::to_string(&req.messages)
            .unwrap()
            .contains("BOMB");
        let items: Vec<Result<StreamEvent, LlmError>> = if n == 0 {
            vec![
                Ok(tool_start("a", "Lookup")),
                Ok(tool_input(r#"{"city":"x"}"#)),
                Ok(stop("tool_use", 0)),
            ]
        } else if bombed {
            vec![Err(LlmError::message(
                "deepseek: status 400: Content Exists Risk",
            ))]
        } else {
            vec![
                Ok(StreamEvent::TextDelta("done".into())),
                Ok(stop("end_turn", 0)),
            ]
        };
        futures::stream::iter(items).boxed()
    });
    let evs = drain(tool_input_query(vec![tool], None), deps_with(model)).await;
    let t = terminal(&evs);
    assert_eq!(t.reason, TerminalReason::Completed, "{:?}", t.err);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        3,
        "tool turn, rejected turn, retried turn"
    );
    let history = serde_json::to_string(t.messages.as_slice()).unwrap();
    assert!(
        !history.contains("BOMB") && history.contains("withheld"),
        "{history}"
    );
}

/// The wrap-up turn sends the same tool schemas as the turns before it (they open the request,
/// so a changed list voids the provider's prompt cache) and refuses a disabled tool when called.
#[tokio::test(flavor = "multi_thread")]
async fn wrap_up_keeps_the_tool_schemas_and_refuses_disabled_tools() {
    let bash = tool::build(Spec {
        name: "Bash".into(),
        description: String::new(),
        prompt: String::new(),
        schema: Some(object_schema()),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(|_, _, _| Box::pin(async { Ok(text("ran\n")) })),
        raw_input: false,
    });
    let seen: Arc<std::sync::Mutex<Vec<Vec<String>>>> = Arc::default();
    let seen_model = Arc::clone(&seen);
    let model: CallModelFn = Arc::new(move |_, req| {
        let mut seen = seen_model.lock().unwrap();
        seen.push(req.tools.iter().map(|t| t.name.clone()).collect());
        let turn = match seen.len() {
            n @ 1..=3 => vec![
                tool_start(&format!("c{n}"), "Bash"),
                tool_input("{}"),
                stop("tool_use", 0),
            ],
            _ => vec![StreamEvent::TextDelta("done".into()), stop("end_turn", 0)],
        };
        futures::stream::iter(turn.into_iter().map(Ok)).boxed()
    });
    let evs = drain(
        QueryInput {
            messages: vec![Message::user_text("go")],
            tools: Some(Arc::new(Registry::new([bash]))),
            permission_mode: PermissionMode::BypassPermissions,
            max_turns: Some(1),
            settlement: Some(noruma_harness::query::Settlement {
                prompt: "wrap up".into(),
                max_turns: Some(3),
                disabled_tools: vec!["Bash".into()],
                ..Default::default()
            }),
            ..QueryInput::default()
        },
        QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
    )
    .await;
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 4);
    assert!(
        seen.iter().all(|tools| tools == &seen[0]),
        "the wrap-up requests keep every tool schema: {seen:?}"
    );
    let results: Vec<(bool, String)> = evs
        .iter()
        .filter_map(|e| match e {
            Event::ToolResult(ContentBlock::ToolResult {
                is_error, content, ..
            }) => Some((
                *is_error,
                content[0].as_text().unwrap_or_default().to_owned(),
            )),
            _ => None,
        })
        .collect();
    assert_eq!(results.len(), 3);
    assert!(!results[0].0, "before the wrap-up the tool runs");
    assert!(
        results[2].0 && results[2].1.contains("off during wrap-up"),
        "{results:?}"
    );
    assert_eq!(terminal(&evs).reason, TerminalReason::MaxTurns);
}
