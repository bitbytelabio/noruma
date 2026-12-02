//! Integration tests for `noruma-ttsr` wired into `noruma-harness::query`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use noruma_harness::event::{
    KIND_RESULT, KIND_TEXT, KIND_TOOL_RESULT, KIND_TOOL_USE, KIND_TTSR, REASON_COMPLETED,
    TtsrAction,
};
use noruma_harness::query::{CallModelFn, call_model_sync_fn, query};
use noruma_harness::{Event, QueryDeps, QueryInput, Recorder, Terminal};
use noruma_llm::boundary::BoundaryMeta;
use noruma_llm::context::{Ctx, Error};
use noruma_llm::provider::Completion;
use noruma_llm::types::{
    BLOCK_TOOL_USE, CompletionRequest, ContentBlock, Message, ROLE_ASSISTANT, StreamEvent, Usage,
    raw_json_or_empty, se, text_block, user_text,
};
use noruma_permission::pipeline::mode;
use noruma_tool::registry::Registry;
use noruma_tool::schema::{Schema, map, s};
use noruma_tool::tool::{Spec, build, run_fn, text};
use noruma_ttsr::{ContextMode, InterruptMode, RepeatMode, Rule, Settings, TtsrManager};

fn ev(t: &'static str, body: &str) -> StreamEvent {
    StreamEvent::text(t, body)
}

fn stop(reason: &str) -> StreamEvent {
    StreamEvent {
        stop_reason: reason.into(),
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

fn object_schema() -> Option<Schema> {
    Some(map([("type", s("object"))]))
}

fn recording_model(
    turns: Vec<Vec<StreamEvent>>,
) -> (CallModelFn, Arc<Mutex<Vec<CompletionRequest>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen);
    let idx = AtomicUsize::new(0);
    let f: CallModelFn = Arc::new(move |_ctx, req| {
        seen_clone.lock().unwrap().push(req);
        let i = idx.fetch_add(1, Ordering::SeqCst).min(turns.len() - 1);
        let items: Vec<Result<StreamEvent, Error>> = turns[i].iter().cloned().map(Ok).collect();
        futures::stream::iter(items).boxed()
    });
    (f, seen)
}

#[derive(Default)]
struct SpyRecorder {
    injected: Mutex<Vec<Vec<String>>>,
}

impl Recorder for SpyRecorder {
    fn record_message(&self, _m: &Message, _usage: Usage) {}
    fn record_compaction(&self, _meta: &BoundaryMeta, _snapshot: &[Message]) {}
    fn record_ttsr_injection(&self, rule_names: &[String]) {
        self.injected.lock().unwrap().push(rule_names.to_vec());
    }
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
    evs.last()
        .and_then(|e| e.terminal.as_deref())
        .expect("terminal event")
}

#[tokio::test(flavor = "multi_thread")]
async fn mid_stream_text_interrupt_discard_rewinds_and_retries() {
    let mgr = Arc::new(TtsrManager::new(Settings {
        context_mode: ContextMode::Discard,
        ..Settings::default()
    }));
    assert!(mgr.add_rule(Rule::ttsr(
        "no-leak",
        r"\bBox::leak\b",
        "Use Arc<str> instead of Box::leak."
    )));

    let (model, reqs) = recording_model(vec![
        vec![
            ev(se::TEXT_DELTA, "Let us reach for "),
            ev(se::TEXT_DELTA, "Box::leak(s)"),
            ev(se::TEXT_DELTA, " right now."),
            stop("end_turn"),
        ],
        vec![
            ev(se::TEXT_DELTA, "Use Arc<str> instead."),
            stop("end_turn"),
        ],
    ]);
    let spy = Arc::new(SpyRecorder::default());
    let evs = drain(
        QueryInput {
            messages: vec![user_text("Fix lifetime")],
            ttsr: Some(Arc::clone(&mgr) as _),
            recorder: Some(Arc::clone(&spy) as _),
            ..QueryInput::default()
        },
        QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
    )
    .await;

    let ttsr_evs: Vec<_> = evs.iter().filter(|e| e.kind == KIND_TTSR).collect();
    assert_eq!(ttsr_evs.len(), 1);
    let te = ttsr_evs[0].ttsr.as_ref().unwrap();
    assert_eq!(te.action, TtsrAction::Interrupt);
    assert!(te.discarded);
    assert_eq!(te.rules[0].name, "no-leak");

    // Offending chunk was not emitted to the caller.
    let emitted_text: String = evs
        .iter()
        .filter(|e| e.kind == KIND_TEXT)
        .map(|e| e.text.as_str())
        .collect();
    assert!(!emitted_text.contains("Box::leak"), "{emitted_text}");

    let t = terminal(&evs);
    assert_eq!(t.reason.as_ref(), REASON_COMPLETED);
    assert_eq!(t.turns, 1, "retry does not advance turn_count");
    assert_eq!(t.text, "Use Arc<str> instead.");

    // In discard mode, the partial assistant output is absent from messages and retry request.
    let sent = reqs.lock().unwrap();
    assert_eq!(sent.len(), 2);
    assert!(
        sent[1].messages.iter().all(|m| m.role != ROLE_ASSISTANT),
        "discard dropped partial assistant turn: {:?}",
        sent[1].messages
    );
    assert!(
        sent[1]
            .messages
            .iter()
            .any(|m| m.text().contains("<system-interrupt") && m.text().contains("Arc<str>"))
    );
    assert_eq!(
        *spy.injected.lock().unwrap(),
        vec![vec!["no-leak".to_owned()]]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn mid_stream_text_interrupt_keep_retains_partial_output() {
    let mgr = Arc::new(TtsrManager::new(Settings {
        context_mode: ContextMode::Keep,
        ..Settings::default()
    }));
    assert!(mgr.add_rule(Rule::ttsr("no-leak", r"\bBox::leak\b", "Use Arc<str>.")));

    let (model, reqs) = recording_model(vec![
        vec![
            ev(se::TEXT_DELTA, "Prefix before violation. "),
            ev(se::TEXT_DELTA, "Box::leak(s)"),
            stop("end_turn"),
        ],
        vec![ev(se::TEXT_DELTA, "Corrected."), stop("end_turn")],
    ]);

    let evs = drain(
        QueryInput {
            messages: vec![user_text("Fix")],
            ttsr: Some(mgr),
            ..QueryInput::default()
        },
        QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
    )
    .await;

    let te = evs
        .iter()
        .find(|e| e.kind == KIND_TTSR)
        .and_then(|e| e.ttsr.as_ref())
        .unwrap();
    assert!(!te.discarded);

    let sent = reqs.lock().unwrap();
    assert_eq!(sent.len(), 2);
    assert!(
        sent[1]
            .messages
            .iter()
            .any(|m| m.role == ROLE_ASSISTANT && m.text().contains("Prefix before violation.")),
        "keep retains emitted partial assistant text: {:?}",
        sent[1].messages
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_interrupt_prevents_side_effects_and_ghost_writes() {
    let executed = Arc::new(Mutex::new(Vec::<String>::new()));
    let exec_log = Arc::clone(&executed);
    let edit_tool = build(Spec {
        name: "Edit".into(),
        description: String::new(),
        prompt: String::new(),
        schema: object_schema(),
        read_only: None,
        concurrent: None, // mutating (!safe) -> deferred while TTSR is active
        permissions: None,
        run: run_fn(move |_, input, _| {
            let log = Arc::clone(&exec_log);
            let raw = input.get().to_owned();
            Box::pin(async move {
                log.lock().unwrap().push(raw);
                Ok(text("edited"))
            })
        }),
        raw_input: false,
    });

    let mgr = Arc::new(TtsrManager::new(Settings::default()));
    let mut rule = Rule::ttsr(
        "no-any",
        r"\bas\s+any\b",
        "Narrow unknown instead of as any.",
    );
    rule.scope = Some(vec!["tool:edit(*.ts)".into()]);
    assert!(mgr.add_rule(rule));

    let (model, _) = recording_model(vec![
        // Attempt 1: Edit #1 is clean, Edit #2 violates `no-any` mid-stream!
        // Because `defer_mutating` holds Edit #1 until stream EOF, NEITHER Edit #1 nor Edit #2 runs!
        vec![
            tool_start("c1", "Edit"),
            ev(
                se::TOOL_INPUT_JSON,
                r#"{"file_path":"src/a.ts","old_string":"a","new_string":"b"}"#,
            ),
            tool_start("c2", "Edit"),
            ev(
                se::TOOL_INPUT_JSON,
                r#"{"file_path":"src/b.ts","old_string":"x","#,
            ),
            ev(
                se::TOOL_INPUT_JSON,
                r#""new_string":"const v = y as any;"}"#,
            ),
            stop("tool_use"),
        ],
        // Attempt 2 (retry): clean edit on b.ts.
        vec![
            tool_start("c3", "Edit"),
            ev(
                se::TOOL_INPUT_JSON,
                r#"{"file_path":"src/b.ts","old_string":"x","new_string":"const v: unknown = y;"}"#,
            ),
            stop("tool_use"),
        ],
        vec![ev(se::TEXT_DELTA, "All clean."), stop("end_turn")],
    ]);

    let evs = drain(
        QueryInput {
            messages: vec![user_text("Refactor")],
            tools: Some(Arc::new(Registry::new([edit_tool]))),
            permission_mode: mode::BYPASS.into(),
            ttsr: Some(mgr),
            ..QueryInput::default()
        },
        QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
    )
    .await;

    let ran = executed.lock().unwrap().clone();
    assert_eq!(
        ran.len(),
        1,
        "neither ghost Edit #1 nor violating Edit #2 may execute; got {ran:?}"
    );
    assert!(ran[0].contains("unknown"));
    assert_eq!(terminal(&evs).text, "All clean.");
}

#[tokio::test(flavor = "multi_thread")]
async fn non_interrupting_tool_reminder_preserves_tool_result_and_appends_guidance() {
    let edit_tool = build(Spec {
        name: "Edit".into(),
        description: String::new(),
        prompt: String::new(),
        schema: object_schema(),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(|_, _, _| Box::pin(async { Ok(text("ok-edit-result")) })),
        raw_input: false,
    });

    let mgr = Arc::new(TtsrManager::new(Settings {
        interrupt_mode: InterruptMode::Never,
        ..Settings::default()
    }));
    let mut rule = Rule::ttsr("style-rule", r"\bas\s+any\b", "Prefer explicit narrowing.");
    rule.scope = Some(vec!["tool:edit(*.ts)".into()]);
    assert!(mgr.add_rule(rule));

    let (model, reqs) = recording_model(vec![
        vec![
            tool_start("c1", "Edit"),
            ev(
                se::TOOL_INPUT_JSON,
                r#"{"file_path":"src/a.ts","old_string":"x","new_string":"x as any"}"#,
            ),
            stop("tool_use"),
        ],
        vec![ev(se::TEXT_DELTA, "Noted and fixed."), stop("end_turn")],
    ]);
    let spy = Arc::new(SpyRecorder::default());
    let evs = drain(
        QueryInput {
            messages: vec![user_text("Edit file")],
            tools: Some(Arc::new(Registry::new([edit_tool]))),
            permission_mode: mode::BYPASS.into(),
            ttsr: Some(mgr),
            recorder: Some(Arc::clone(&spy) as _),
            ..QueryInput::default()
        },
        QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
    )
    .await;

    let kinds: Vec<&str> = evs.iter().map(|e| e.kind.as_ref()).collect();
    assert!(kinds.contains(&KIND_TTSR));
    assert!(kinds.contains(&KIND_TOOL_USE));
    assert!(kinds.contains(&KIND_TOOL_RESULT));
    assert!(kinds.contains(&KIND_RESULT));

    let te = evs
        .iter()
        .find(|e| e.kind == KIND_TTSR)
        .and_then(|e| e.ttsr.as_ref())
        .unwrap();
    assert_eq!(te.action, TtsrAction::ToolReminder);
    assert!(!te.discarded);

    let sent = reqs.lock().unwrap();
    assert_eq!(sent.len(), 2);
    let last_msg = sent[1].messages.last().unwrap();
    assert!(last_msg.text().contains("<system-reminder"));
    assert!(last_msg.text().contains("Prefer explicit narrowing."));
    assert_eq!(
        *spy.injected.lock().unwrap(),
        vec![vec!["style-rule".to_owned()]]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn non_interrupting_prose_notice_runs_followup_and_always_does_not_loop() {
    let mgr = Arc::new(TtsrManager::new(Settings {
        interrupt_mode: InterruptMode::Never,
        ..Settings::default()
    }));
    let mut rule = Rule::ttsr("concise", "VERBOSE_PHRASE", "Stay concise.");
    rule.repeat_mode = Some(RepeatMode::Always);
    assert!(mgr.add_rule(rule));

    let (model, reqs) = recording_model(vec![
        vec![
            ev(se::TEXT_DELTA, "Here is a VERBOSE_PHRASE."),
            stop("end_turn"),
        ],
        // Even if the follow-up turn repeats the phrase, `repeatMode: Always` must exempt the
        // follow-up turn itself so it never loops infinitely.
        vec![
            ev(se::TEXT_DELTA, "Acknowledged VERBOSE_PHRASE."),
            stop("end_turn"),
        ],
    ]);

    let evs = drain(
        QueryInput {
            messages: vec![user_text("Explain")],
            ttsr: Some(mgr),
            ..QueryInput::default()
        },
        QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
    )
    .await;

    assert_eq!(reqs.lock().unwrap().len(), 2);
    let te = evs
        .iter()
        .find(|e| e.kind == KIND_TTSR)
        .and_then(|e| e.ttsr.as_ref())
        .unwrap();
    assert_eq!(te.action, TtsrAction::DeferProse);
    assert_eq!(terminal(&evs).text, "Acknowledged VERBOSE_PHRASE.");
}

#[tokio::test(flavor = "multi_thread")]
async fn non_streaming_mode_interrupts_tool_call_before_execution() {
    let ran = Arc::new(AtomicUsize::new(0));
    let ran_clone = Arc::clone(&ran);
    let write_tool = build(Spec {
        name: "Write".into(),
        description: String::new(),
        prompt: String::new(),
        schema: object_schema(),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(move |_, _, _| {
            ran_clone.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok(text("written")) })
        }),
        raw_input: false,
    });

    let mgr = Arc::new(TtsrManager::new(Settings::default()));
    let mut rule = Rule::ttsr("no-leak", r"\bBox::leak\b", "Do not use Box::leak.");
    rule.scope = Some(vec!["tool:write(*.rs)".into()]);
    assert!(mgr.add_rule(rule));

    let call_n = Arc::new(AtomicUsize::new(0));
    let sync_model = call_model_sync_fn(move |_ctx, _req| {
        let n = call_n.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if n == 0 {
                Ok(Completion {
                    message: Message::new(
                        ROLE_ASSISTANT,
                        vec![ContentBlock {
                            r#type: BLOCK_TOOL_USE.into(),
                            id: "t1".into(),
                            name: "Write".into(),
                            input: Some(raw_json_or_empty(
                                r#"{"file_path":"src/lib.rs","content":"Box::leak(x)"}"#,
                            )),
                            ..ContentBlock::default()
                        }],
                    ),
                    stop_reason: "tool_use".into(),
                    usage: Usage::default(),
                })
            } else {
                Ok(Completion {
                    message: Message::new(ROLE_ASSISTANT, vec![text_block("Used Arc instead.")]),
                    stop_reason: "end_turn".into(),
                    usage: Usage::default(),
                })
            }
        })
    });

    let evs = drain(
        QueryInput {
            messages: vec![user_text("Write helper")],
            tools: Some(Arc::new(Registry::new([write_tool]))),
            permission_mode: mode::BYPASS.into(),
            non_streaming: true,
            ttsr: Some(mgr),
            ..QueryInput::default()
        },
        QueryDeps {
            call_model_sync: Some(sync_model),
            ..QueryDeps::default()
        },
    )
    .await;

    assert_eq!(ran.load(Ordering::SeqCst), 0, "Write must never execute");
    assert_eq!(terminal(&evs).text, "Used Arc instead.");
    assert!(evs.iter().any(|e| e.kind == KIND_TTSR));
}
