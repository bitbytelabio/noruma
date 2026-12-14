//! Integration tests for `noruma-ttsr` wired into `noruma-harness::query`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use noruma_harness::event::{TerminalReason, TtsrAction};
use noruma_harness::query::{CallModelFn, call_model_sync_fn, query};
use noruma_harness::{Event, QueryDeps, QueryInput, Recorder, Terminal};
use noruma_llm::LlmError;
use noruma_llm::boundary::BoundaryMeta;
use noruma_llm::context::Ctx;
use noruma_llm::provider::Completion;
use noruma_llm::types::{
    CompletionRequest, ContentBlock, Message, Role, StreamEvent, Usage, raw_json_or_empty,
};
use noruma_permission::PermissionMode;
use noruma_tool::registry::Registry;
use noruma_tool::schema::{Schema, map, s};
use noruma_tool::tool::{Spec, build, run_fn, text};
use noruma_ttsr::{ContextMode, InterruptMode, RepeatMode, Rule, Settings, TtsrManager};

fn stop(reason: &str) -> StreamEvent {
    StreamEvent::MessageDelta {
        stop_reason: Some(reason.into()),
        usage: Usage::default(),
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

fn object_schema() -> Schema {
    map([("type", s("object"))])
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
        let items: Vec<Result<StreamEvent, LlmError>> = turns[i].iter().cloned().map(Ok).collect();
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
    while let Some(ev) = stream.next().await {
        out.push(ev);
    }
    out
}

fn terminal(evs: &[Event]) -> &Terminal {
    evs.last()
        .and_then(Event::as_terminal)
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
            StreamEvent::TextDelta("Let us reach for ".into()),
            StreamEvent::TextDelta("Box::leak(s)".into()),
            StreamEvent::TextDelta(" right now.".into()),
            stop("end_turn"),
        ],
        vec![
            StreamEvent::TextDelta("Use Arc<str> instead.".into()),
            stop("end_turn"),
        ],
    ]);
    let spy = Arc::new(SpyRecorder::default());
    let evs = drain(
        QueryInput {
            messages: vec![Message::user_text("Fix lifetime")],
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

    let ttsr_evs: Vec<_> = evs
        .iter()
        .filter_map(|e| match e {
            Event::Ttsr(te) => Some(te),
            _ => None,
        })
        .collect();
    assert_eq!(ttsr_evs.len(), 1);
    let te = ttsr_evs[0];
    assert_eq!(te.action, TtsrAction::Interrupt);
    assert!(te.discarded);
    assert_eq!(te.rules[0].name, "no-leak");

    // Offending chunk was not emitted to the caller.
    let emitted_text: String = evs
        .iter()
        .filter_map(|e| match e {
            Event::Text(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert!(!emitted_text.contains("Box::leak"), "{emitted_text}");

    let t = terminal(&evs);
    assert_eq!(t.reason, TerminalReason::Completed);
    assert_eq!(t.turns, 1, "retry does not advance turn_count");
    assert_eq!(t.text, "Use Arc<str> instead.");

    // In discard mode, the partial assistant output is absent from messages and retry request.
    let sent = reqs.lock().unwrap();
    assert_eq!(sent.len(), 2);
    assert!(
        sent[1].messages.iter().all(|m| m.role != Role::Assistant),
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
            StreamEvent::TextDelta("Prefix before violation. ".into()),
            StreamEvent::TextDelta("Box::leak(s)".into()),
            stop("end_turn"),
        ],
        vec![
            StreamEvent::TextDelta("Corrected.".into()),
            stop("end_turn"),
        ],
    ]);

    let evs = drain(
        QueryInput {
            messages: vec![Message::user_text("Fix")],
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
        .find_map(|e| match e {
            Event::Ttsr(te) => Some(te),
            _ => None,
        })
        .unwrap();
    assert!(!te.discarded);

    let sent = reqs.lock().unwrap();
    assert_eq!(sent.len(), 2);
    assert!(
        sent[1]
            .messages
            .iter()
            .any(|m| m.role == Role::Assistant && m.text().contains("Prefix before violation.")),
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
        schema: Some(object_schema()),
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

    let mut soft = Rule::ttsr("soft", "SOFT_MATCH", "Keep the original spelling.");
    soft.scope = Some(vec!["tool:edit(*.ts)".into()]);
    soft.interrupt_mode = Some(InterruptMode::Never);
    assert!(mgr.add_rule(soft));
    let (model, requests) = recording_model(vec![
        // Attempt 1: Edit #1 is clean, Edit #2 violates `no-any` mid-stream!
        // Because `defer_mutating` holds Edit #1 until stream EOF, NEITHER Edit #1 nor Edit #2 runs!
        vec![
            tool_start("c1", "Edit"),
            tool_input(r#"{"file_path":"src/a.ts","old_string":"a","new_string":"SOFT_MATCH"}"#),
            tool_start("c2", "Edit"),
            tool_input(r#"{"file_path":"src/b.ts","old_string":"x","#),
            tool_input(r#""new_string":"const v = y as any;"}"#),
            stop("tool_use"),
        ],
        // Attempt 2 (retry): clean edit on b.ts.
        vec![
            tool_start("c3", "Edit"),
            tool_input(
                r#"{"file_path":"src/b.ts","old_string":"x","new_string":"const v: unknown = y; // SOFT_MATCH"}"#,
            ),
            stop("tool_use"),
        ],
        vec![
            StreamEvent::TextDelta("All clean.".into()),
            stop("end_turn"),
        ],
    ]);

    let evs = drain(
        QueryInput {
            messages: vec![Message::user_text("Refactor")],
            tools: Some(Arc::new(Registry::new([edit_tool]))),
            permission_mode: PermissionMode::BypassPermissions,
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
    let requests = requests.lock().unwrap();
    assert_eq!(
        requests
            .iter()
            .flat_map(|req| &req.messages)
            .filter(|m| m.text().contains("Keep the original spelling."))
            .count(),
        1
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn non_interrupting_tool_reminder_preserves_tool_result_and_appends_guidance() {
    let edit_tool = build(Spec {
        name: "Edit".into(),
        description: String::new(),
        prompt: String::new(),
        schema: Some(object_schema()),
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
            tool_input(r#"{"file_path":"src/a.ts","old_string":"x","new_string":"x as any"}"#),
            stop("tool_use"),
        ],
        vec![
            StreamEvent::TextDelta("Noted and fixed.".into()),
            stop("end_turn"),
        ],
    ]);
    let spy = Arc::new(SpyRecorder::default());
    let evs = drain(
        QueryInput {
            messages: vec![Message::user_text("Edit file")],
            tools: Some(Arc::new(Registry::new([edit_tool]))),
            permission_mode: PermissionMode::BypassPermissions,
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

    let kinds: Vec<&str> = evs.iter().map(Event::kind).collect();
    assert!(kinds.contains(&"ttsr"));
    assert!(kinds.contains(&"tool_use"));
    assert!(kinds.contains(&"tool_result"));
    assert!(kinds.contains(&"result"));

    let te = evs
        .iter()
        .find_map(|e| match e {
            Event::Ttsr(te) => Some(te),
            _ => None,
        })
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
async fn alternating_always_rules_end_after_two_followups() {
    for sync in [false, true] {
        let mgr = Arc::new(TtsrManager::new(Settings {
            interrupt_mode: InterruptMode::Never,
            ..Default::default()
        }));
        for name in ["ALPHA", "BETA"] {
            let mut rule = Rule::ttsr(name, name, "guide");
            rule.repeat_mode = Some(RepeatMode::Always);
            assert!(mgr.add_rule(rule));
        }
        let calls = Arc::new(AtomicUsize::new(0));
        let next = {
            let calls = calls.clone();
            move || {
                let n = calls.fetch_add(1, Ordering::SeqCst);
                assert!(n < 3);
                if n == 0 { "ALPHA" } else { "ALPHA BETA" }
            }
        };
        let mut deps = QueryDeps::default();
        if sync {
            deps.call_model_sync = Some(call_model_sync_fn(move |_, _| {
                let text = next();
                Box::pin(async move {
                    Ok(Completion {
                        message: Message::assistant_text(text),
                        stop_reason: "end_turn".into(),
                        usage: Usage::default(),
                    })
                })
            }));
        } else {
            deps.call_model = Some(Arc::new(move |_, _| {
                futures::stream::iter([
                    Ok(StreamEvent::TextDelta(next().into())),
                    Ok(stop("end_turn")),
                ])
                .boxed()
            }));
        }
        let evs = drain(
            QueryInput {
                non_streaming: sync,
                ttsr: Some(mgr),
                messages: vec![Message::user_text("go")],
                ..Default::default()
            },
            deps,
        )
        .await;
        assert_eq!(terminal(&evs).reason, TerminalReason::Completed);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }
}

#[tokio::test]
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
            StreamEvent::TextDelta("Here is a VERBOSE_PHRASE.".into()),
            stop("end_turn"),
        ],
        // Even if the follow-up turn repeats the phrase, `repeatMode: Always` must exempt the
        // follow-up turn itself so it never loops infinitely.
        vec![
            StreamEvent::TextDelta("Acknowledged VERBOSE_PHRASE.".into()),
            stop("end_turn"),
        ],
    ]);

    let evs = drain(
        QueryInput {
            messages: vec![Message::user_text("Explain")],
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
        .find_map(|e| match e {
            Event::Ttsr(te) => Some(te),
            _ => None,
        })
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
        schema: Some(object_schema()),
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
                        Role::Assistant,
                        vec![ContentBlock::ToolUse {
                            id: "t1".into(),
                            name: "Write".into(),
                            input: Some(raw_json_or_empty(
                                r#"{"file_path":"src/lib.rs","content":"Box::leak(x)"}"#,
                            )),
                            thought_signature: String::new(),
                        }],
                    ),
                    stop_reason: "tool_use".into(),
                    usage: Usage::default(),
                })
            } else {
                Ok(Completion {
                    message: Message::new(
                        Role::Assistant,
                        vec![ContentBlock::text("Used Arc instead.")],
                    ),
                    stop_reason: "end_turn".into(),
                    usage: Usage::default(),
                })
            }
        })
    });

    let evs = drain(
        QueryInput {
            messages: vec![Message::user_text("Write helper")],
            tools: Some(Arc::new(Registry::new([write_tool]))),
            permission_mode: PermissionMode::BypassPermissions,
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
    assert!(evs.iter().any(|e| matches!(e, Event::Ttsr(_))));
}
