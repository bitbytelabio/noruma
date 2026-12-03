//! Agent loop integration tests.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt as _;
use noruma_harness::event::{
    KIND_RESULT, KIND_TOOL_RESULT, KIND_TOOL_USE, REASON_COMPLETED, REASON_MAX_TURNS,
};
use noruma_harness::query::{CallModelFn, query};
use noruma_harness::{Compactor, Event, QueryDeps, QueryInput, Terminal};
use noruma_llm::context::{BoxFuture, Ctx, Error};
use noruma_llm::types::{Message, StreamEvent, Usage, se, user_text};
use noruma_permission::pipeline::{self as permission, Context, Decision};
use noruma_tool::registry::Registry;
use noruma_tool::schema::{Schema, Value, any_strings, map, s};
use noruma_tool::sys::{OsSys, Sys};
use noruma_tool::tool::{self as tool, CoreTool, Spec, ToolContext, ToolResult, run_fn, text};
use serde_json::value::RawValue;
use tokio::sync::{Notify, mpsc};

fn ev(t: &'static str, text: &str) -> StreamEvent {
    StreamEvent::text(t, text)
}

fn stop(reason: &str, output_tokens: i64) -> StreamEvent {
    StreamEvent {
        stop_reason: reason.into(),
        usage: Usage {
            output_tokens,
            ..Usage::default()
        },
        ..StreamEvent::of(se::MESSAGE_DELTA)
    }
}

fn tool_start(id: &str, name: &str) -> StreamEvent {
    StreamEvent {
        tool_id: id.into(),
        tool_name: name.into(),
        ..StreamEvent::of(se::TOOL_USE_START)
    }
}

fn scripted(turns: Vec<Vec<StreamEvent>>, calls: Arc<AtomicUsize>) -> CallModelFn {
    Arc::new(move |_ctx, _req| {
        let i = calls.fetch_add(1, Ordering::SeqCst).min(turns.len() - 1);
        let items: Vec<Result<StreamEvent, Error>> = turns[i].iter().cloned().map(Ok).collect();
        futures::stream::iter(items).boxed()
    })
}

fn object_schema() -> Option<Schema> {
    Some(map([("type", s("object"))]))
}

fn allow_all() -> Option<tool::PermissionsFn> {
    Some(Arc::new(|_: &Ctx, _: &RawValue, _: &Context| {
        permission::allowed()
    }))
}

async fn drain(input: QueryInput, deps: QueryDeps) -> Vec<Event> {
    let mut out = Vec::new();
    let mut stream = query(&Ctx::background(), input, deps);
    while let Some(item) = stream.next().await {
        out.push(item.unwrap_or_default());
    }
    out
}

fn terminal(evs: &[Event]) -> &Terminal {
    let last = evs.last().and_then(|e| e.terminal.as_deref());
    last.unwrap_or_else(|| panic!("the run must end with a terminal event, got {evs:?}"))
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_turn_without_hooks_or_recorder() {
    let bash = tool::build(Spec {
        name: "Bash".into(),
        description: String::new(),
        prompt: String::new(),
        schema: object_schema(),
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
                ev(se::TOOL_INPUT_JSON, r#"{"command":"echo hi"}"#),
                stop("tool_use", 0),
            ],
            vec![ev(se::TEXT_DELTA, "done"), stop("end_turn", 0)],
        ],
        Arc::clone(&calls),
    );
    let input = QueryInput {
        messages: vec![user_text("go")],
        tools: Some(Arc::new(Registry::new([bash]))),
        permission_mode: permission::mode::BYPASS.into(),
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
    let kinds: Vec<&str> = evs.iter().map(|e| e.kind.as_ref()).collect();
    assert_eq!(kinds, ["tool_use", "tool_result", "text", "result"]);
    let t = terminal(&evs);
    assert_eq!(
        (t.reason.as_ref(), t.text.as_str(), t.turns),
        (REASON_COMPLETED, "done", 2)
    );
    assert_eq!(t.messages.len(), 4);
    let res = &t.messages[2].blocks()[0];
    assert_eq!(
        (res.tool_use_id.as_str(), res.content[0].text.as_str()),
        ("c1", "hi\n")
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

struct EmptyView;

impl Compactor for EmptyView {
    fn pre<'a>(&'a self, _: &'a Ctx, msgs: Vec<Message>, _: i64) -> BoxFuture<'a, Vec<Message>> {
        Box::pin(async move { msgs })
    }
    fn reactive<'a>(
        &'a self,
        _: &'a Ctx,
        msgs: Vec<Message>,
    ) -> BoxFuture<'a, (Vec<Message>, bool)> {
        Box::pin(async move { (msgs, false) })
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
        vec![vec![ev(se::TEXT_DELTA, "x"), stop("end_turn", 1000)]],
        Arc::clone(&calls),
    );
    let input = QueryInput {
        token_budget: i64::MAX,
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
    while let Some(item) = stream.next().await {
        last = item.ok();
    }
    let t = last.and_then(|e| e.terminal).unwrap_or_default();
    assert_eq!(t.reason, REASON_MAX_TURNS);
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
            schema: object_schema(),
            read_only: None,
            concurrent: None,
            permissions: allow_all(),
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
    let first = stream.next().await.and_then(Result::ok).unwrap_or_default();
    assert_eq!(first.kind, KIND_TOOL_USE);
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
            schema: object_schema(),
            read_only: None,
            concurrent: None,
            permissions: allow_all(),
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
            vec![ev(se::TEXT_DELTA, "x"), stop("end_turn", 0)],
        ],
        calls,
    );
    let input = QueryInput {
        tools: Some(Arc::new(Registry::new([probe]))),
        tool_output_dir: "rel".into(),
        untrusted_output_boundary: true,
        ..QueryInput::default()
    };
    let deps = QueryDeps {
        call_model: Some(model),
        sys: Some(Arc::new(InW)),
        ..QueryDeps::default()
    };
    let evs = drain(input, deps).await;
    assert_eq!(terminal(&evs).reason, REASON_COMPLETED);
    let seen = seen.lock().map(|s| s.clone()).unwrap_or_default();
    assert_eq!(seen, [(30000 - (256 + 192 + 6), "rel".to_owned())]);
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
        permission::allowed()
    }
    fn call<'a>(
        &'a self,
        _: &'a Ctx,
        _: &'a RawValue,
        _: Option<&'a ToolContext>,
    ) -> BoxFuture<'a, Result<ToolResult, Error>> {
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
                ev(se::TOOL_INPUT_JSON, r#"{"content":[{"a"#),
                stop("tool_use", 0),
            ],
            vec![ev(se::TEXT_DELTA, "x"), stop("end_turn", 0)],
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
        .find(|e| e.kind == KIND_TOOL_RESULT)
        .and_then(|e| e.tool_result.clone())
        .unwrap_or_default();
    assert!(
        res.is_error,
        "a host tool without AcceptsRawInput is schema-checked"
    );
    assert!(res.content[0].text.contains("invalid tool input"));
    assert_eq!(evs.last().map(|e| e.kind.as_ref()), Some(KIND_RESULT));
    assert_eq!(
        Bare.input_schema().and_then(|s| s.get("type")),
        Some(&Value::String("object".into()))
    );
}

type Requests = Arc<Mutex<Vec<noruma_llm::types::CompletionRequest>>>;

/// Like [`scripted`], recording each request.
fn recording(turns: Vec<Vec<StreamEvent>>, reqs: Requests) -> CallModelFn {
    Arc::new(move |_ctx, req| {
        let mut g = reqs.lock().expect("requests lock");
        let i = g.len().min(turns.len() - 1);
        g.push(req);
        let items: Vec<Result<StreamEvent, Error>> = turns[i].iter().cloned().map(Ok).collect();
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
        schema: object_schema(),
        read_only: None,
        concurrent: None,
        permissions: allow_all(),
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
                ev(se::TOOL_INPUT_JSON, "{}"),
                stop("tool_use", 0),
            ],
            vec![ev(se::TEXT_DELTA, "done"), stop("end_turn", 0)],
        ],
        Arc::clone(&reqs),
    );
    let input = QueryInput {
        messages: vec![user_text("go")],
        tools: Some(Arc::new(Registry::new([poke]))),
        inbox: Some(inbox),
        ..QueryInput::default()
    };
    let evs = drain(input, deps_with(model)).await;
    assert_eq!(terminal(&evs).reason.as_ref(), REASON_COMPLETED);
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
            vec![ev(se::TEXT_DELTA, "waiting"), stop("end_turn", 0)],
            vec![ev(se::TEXT_DELTA, "final"), stop("end_turn", 0)],
        ],
        Arc::clone(&reqs),
    );
    let input = QueryInput {
        messages: vec![user_text("go")],
        tools: Some(Arc::new(Registry::default())),
        tasks: Some(Arc::clone(&mgr)),
        ..QueryInput::default()
    };
    let evs = drain(input, deps_with(model)).await;
    let t = terminal(&evs);
    assert_eq!(
        (t.reason.as_ref(), t.text.as_str()),
        (REASON_COMPLETED, "final")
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
        vec![vec![ev(se::TEXT_DELTA, "ok"), stop("end_turn", 0)]],
        Arc::clone(&reqs),
    );
    let input = QueryInput {
        messages: vec![user_text("go")],
        reasoning_effort: "high".into(),
        ..QueryInput::default()
    };
    drain(input, deps_with(model)).await;
    assert_eq!(
        reqs.lock().expect("requests lock")[0].reasoning_effort,
        "high"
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
        vec![vec![ev(se::TEXT_DELTA, "waiting"), stop("end_turn", 0)]],
        Arc::clone(&reqs),
    );
    let input = QueryInput {
        messages: vec![user_text("go")],
        tools: Some(Arc::new(Registry::default())),
        tasks: Some(Arc::clone(&mgr)),
        max_duration: Some(Duration::from_millis(200)),
        ..QueryInput::default()
    };
    let evs = tokio::time::timeout(Duration::from_secs(5), drain(input, deps_with(model)))
        .await
        .expect("the deadline must end the held stop");
    assert_eq!(terminal(&evs).reason.as_ref(), "timeout");
    mgr.cleanup();
}

// ---- Streaming tool executor: concurrency, FIFO exclusivity, ordering, interrupts. ----

const BOUND: Duration = Duration::from_secs(10);

fn exec_tool(
    name: &str,
    safe: bool,
    run: impl for<'a> Fn(&'a Ctx, Option<&'a ToolContext>) -> BoxFuture<'a, Result<ToolResult, Error>>
    + Send
    + Sync
    + 'static,
) -> tool::Tool {
    tool::build(Spec {
        name: name.into(),
        description: String::new(),
        prompt: String::new(),
        schema: object_schema(),
        read_only: None,
        concurrent: Some(Arc::new(move |_: &RawValue| safe)),
        permissions: None,
        run: run_fn(move |ctx, _, tc| run(ctx, tc)),
        raw_input: false,
    })
}

/// One model turn calling `tools` as `(id, name)` in order, then a final text turn.
fn multi_tool_model(calls: &[(&str, &str)]) -> CallModelFn {
    let mut first = Vec::new();
    for (id, name) in calls {
        first.push(tool_start(id, name));
        first.push(ev(se::TOOL_INPUT_JSON, "{}"));
    }
    first.push(stop("tool_use", 0));
    scripted(
        vec![first, vec![ev(se::TEXT_DELTA, "done"), stop("end_turn", 0)]],
        Arc::new(AtomicUsize::new(0)),
    )
}

fn tool_input(tools: Vec<tool::Tool>, max_concurrency: i64) -> QueryInput {
    QueryInput {
        messages: vec![user_text("go")],
        tools: Some(Arc::new(Registry::new(tools))),
        permission_mode: permission::mode::BYPASS.into(),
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
        while let Some(item) = stream.next().await {
            out.push(item.unwrap_or_default());
        }
        out
    };
    tokio::time::timeout(BOUND, fut)
        .await
        .expect("query must finish within the bound")
}

fn result_ids(evs: &[Event]) -> Vec<String> {
    evs.iter()
        .filter_map(|e| e.tool_result.as_ref())
        .map(|b| b.tool_use_id.clone())
        .collect()
}

fn terminal_result_ids(t: &Terminal) -> Vec<String> {
    t.messages
        .iter()
        .flat_map(|m| m.blocks().iter())
        .filter(|b| b.r#type == noruma_llm::types::BLOCK_TOOL_RESULT)
        .map(|b| b.tool_use_id.clone())
        .collect()
}

/// Tracks the number of tools running at once and its high-water mark.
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
                // Bounded rendezvous: a serialized executor times out here instead of hanging.
                let _ = tokio::time::timeout(BOUND, b.wait()).await;
                g.leave();
                Ok(text("ok"))
            })
        })
    };
    let evs = run_bounded(
        &Ctx::background(),
        tool_input(vec![mk("A"), mk("B")], 0),
        multi_tool_model(&[("c1", "A"), ("c2", "B")]),
    )
    .await;
    assert_eq!(terminal(&evs).reason, REASON_COMPLETED);
    assert_eq!(gauge.peak.load(Ordering::SeqCst), 2);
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
        tool_input(vec![mk("A", true), mk("B", false), mk("C", true)], 0),
        multi_tool_model(&[("c1", "A"), ("c2", "B"), ("c3", "C")]),
    )
    .await;
    assert_eq!(terminal(&evs).reason, REASON_COMPLETED);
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
        tool_input(vec![slow, fast], 0),
        multi_tool_model(&[("c1", "Slow"), ("c2", "Fast")]),
    )
    .await;
    let t = terminal(&evs);
    assert_eq!(t.reason, REASON_COMPLETED);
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
        tool_input(vec![mk("A"), mk("B"), mk("C")], 1),
        multi_tool_model(&[("c1", "A"), ("c2", "B"), ("c3", "C")]),
    )
    .await;
    assert_eq!(terminal(&evs).reason, REASON_COMPLETED);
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
            // Never finishes on its own; the executor must synthesize its result.
            futures::future::pending::<()>().await;
            Ok(text("unreachable"))
        })
    });
    let queued = exec_tool("Mut", false, |_, _| Box::pin(async { Ok(text("ran")) }));
    let evs = run_bounded(
        &ctx,
        tool_input(vec![blocker, queued], 0),
        multi_tool_model(&[("c1", "Block"), ("c2", "Mut")]),
    )
    .await;
    assert_eq!(
        terminal(&evs).reason,
        noruma_harness::event::REASON_ABORTED_TOOLS
    );
    let results: Vec<&noruma_llm::types::ContentBlock> =
        evs.iter().filter_map(|e| e.tool_result.as_ref()).collect();
    assert_eq!(results.len(), 2);
    for r in results {
        assert!(r.is_error, "{}", r.tool_use_id);
        assert_eq!(r.content[0].text, "tool execution interrupted");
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
        tool_input(vec![t], 0),
        multi_tool_model(&[("c1", "Prog")]),
    )
    .await;
    let kinds: Vec<&str> = evs.iter().map(|e| e.kind.as_ref()).collect();
    let prog = kinds
        .iter()
        .position(|k| *k == noruma_harness::event::KIND_PROGRESS)
        .expect("progress event");
    let res = kinds
        .iter()
        .position(|k| *k == KIND_TOOL_RESULT)
        .expect("tool result");
    assert!(prog < res, "{kinds:?}");
    assert_eq!(evs[prog].text, "working");
}
