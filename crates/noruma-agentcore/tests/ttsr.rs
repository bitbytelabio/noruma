//! End-to-end integration tests for TTSR + 3-bucket rule pipeline + compaction + transcript
//! resume on `noruma_agentcore::Session`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use noruma_agentcore::{Options, Session, TtsrOptions};
use noruma_harness::query::CallModelFn;
use noruma_harness::{Event, QueryDeps};
use noruma_llm::context::Ctx;
use noruma_llm::error::LlmError;
use noruma_llm::skillmsg::{loaded_skills, skill_invocation_name};
use noruma_llm::types::{CompletionRequest, ContentBlock, Message, Role, StreamEvent, Usage};
use noruma_permission::PermissionMode;
use noruma_skill::skill::{Registry as Skills, Skill};
use noruma_transcript::Store as TranscriptStore;
use noruma_ttsr::{DiscoveryOptions, DiscoverySources, InterruptMode, RepeatMode, Rule, Settings};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "noruma-agentcore-ttsr-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn text_turn(body: &str) -> Vec<StreamEvent> {
    vec![
        StreamEvent::TextDelta(body.into()),
        StreamEvent::MessageDelta {
            stop_reason: Some("end_turn".into()),
            usage: Usage::default(),
        },
        StreamEvent::MessageStop,
    ]
}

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

fn recording_script(
    turns: Vec<Vec<StreamEvent>>,
) -> (CallModelFn, Arc<Mutex<Vec<CompletionRequest>>>) {
    let reqs = Arc::new(Mutex::new(Vec::new()));
    let r = Arc::clone(&reqs);
    let idx = AtomicUsize::new(0);
    let f: CallModelFn = Arc::new(move |_ctx, req| {
        r.lock().unwrap().push(req);
        let i = idx.fetch_add(1, Ordering::SeqCst).min(turns.len() - 1);
        let items: Vec<Result<StreamEvent, LlmError>> = turns[i].iter().cloned().map(Ok).collect();
        futures::stream::iter(items).boxed()
    });
    (f, reqs)
}

async fn run_prompt(session: &mut Session, prompt: &str) -> (Vec<&'static str>, String) {
    let mut kinds = Vec::new();
    let mut final_text = String::new();
    let mut stream = session.prompt(&Ctx::background(), prompt).await;
    while let Some(ev) = stream.next().await {
        kinds.push(ev.kind());
        if let Event::Result(t) = ev {
            final_text = t.text;
        }
    }
    (kinds, final_text)
}

#[tokio::test(flavor = "multi_thread")]
async fn discovers_omp_rules_wires_3_buckets_and_survives_resume_and_reset() {
    let root = temp_dir("e2e");
    let repo = root.join("repo");
    let home = root.join("home");
    let user_dir = root.join("noruma-home");
    let transcript_dir = root.join("transcripts");
    fs::create_dir_all(repo.join(".git")).unwrap();
    fs::create_dir_all(repo.join(".omp/rules")).unwrap();

    // 1. Native OMP-format TTSR rule.
    fs::write(
        repo.join(".omp/rules/no-box-leak.md"),
        r#"---
description: Forbid Box::leak
condition: '\bBox::leak\b'
scope:
  - text
  - tool:edit(*.rs)
  - tool:write(*.rs)
---
Don't reach for Box::leak in production code paths; use Arc<str> instead."#,
    )
    .unwrap();

    // 2. alwaysApply rule.
    fs::write(
        repo.join(".omp/rules/rust-edition.md"),
        "---\nalwaysApply: true\n---\nAlways target Rust 2024 edition.",
    )
    .unwrap();

    // 3. rulebook rule (loaded on demand via ReadRule).
    fs::write(
        repo.join(".omp/rules/error-style.md"),
        "---\ndescription: Error handling conventions\nglobs: '**/*.rs'\n---\nReturn Result with clear context.",
    )
    .unwrap();

    let store = Arc::new(TranscriptStore::open(&transcript_dir));

    let make_opts = |call_model: CallModelFn, repeat_mode: RepeatMode, repeat_gap: u64| Options {
        working_dir: Some(repo.clone()),
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: PermissionMode::BypassPermissions,
        transcript: Some(Arc::clone(&store)),
        ttsr: Some(TtsrOptions {
            discover: true,
            discovery: DiscoveryOptions {
                cwd: repo.clone(),
                user_dir: Some(user_dir.clone()),
                home_dir: Some(home.clone()),
                sources: DiscoverySources::native_only(),
                extra_dirs: Vec::new(),
            },
            settings: Settings {
                repeat_mode,
                repeat_gap,
                ..Settings::default()
            },
            ..TtsrOptions::default()
        }),
        deps: QueryDeps {
            call_model: Some(call_model),
            ..QueryDeps::default()
        },
        ..Options::default()
    };

    let (model1, reqs1) = recording_script(vec![
        tool_turn("r1", "ReadRule", r#"{"name":"rule://error-style"}"#),
        text_turn("We can allocate with Box::leak(s)."),
        text_turn("Use Arc<str> instead."),
    ]);

    let mut s1 = Session::new(make_opts(model1, RepeatMode::Once, 10));
    assert!(
        s1.active_rules()
            .unwrap()
            .resolve("rule://no-box-leak")
            .is_some()
    );
    assert!(
        s1.active_rules()
            .unwrap()
            .resolve("rule://error-style")
            .is_some()
    );

    let (kinds1, final1) = run_prompt(&mut s1, "Fix lifetime and check error conventions").await;
    assert_eq!(final1, "Use Arc<str> instead.");
    assert!(kinds1.contains(&"ttsr"));

    {
        let sent1 = reqs1.lock().unwrap();
        let sys_joined = sent1[0].system.join("\n");
        assert!(sys_joined.contains("Always target Rust 2024 edition."));
        assert!(sys_joined.contains("<domain-rules>"));
        assert!(sys_joined.contains("- error-style (**/*.rs): Error handling conventions"));
        assert!(!sys_joined.contains("Don't reach for Box::leak"));

        assert!(sent1[1].messages.iter().any(|m| {
            m.blocks().iter().any(|b| match b {
                ContentBlock::ToolResult { content, .. } => content.iter().any(|c| {
                    c.as_text()
                        .is_some_and(|t| t.contains("Return Result with clear context."))
                }),
                _ => false,
            })
        }));
    }

    let session_id = s1.session_id().to_owned();

    let (model2, reqs2) = recording_script(vec![text_turn("Mentioning Box::leak again.")]);
    let mut s2 = Session::new(make_opts(model2, RepeatMode::Once, 10));
    s2.resume(&session_id).await.unwrap();
    let (kinds2, final2) = run_prompt(&mut s2, "Follow up").await;
    assert_eq!(final2, "Mentioning Box::leak again.");
    assert!(
        !kinds2.contains(&"ttsr"),
        "Once suppression must survive resume"
    );
    assert_eq!(reqs2.lock().unwrap().len(), 1);

    let (model3, _) = recording_script(vec![
        text_turn("Back to Box::leak."),
        text_turn("Fixed after reset."),
    ]);
    let mut s3 = Session::new(make_opts(model3, RepeatMode::Once, 10));
    s3.resume(&session_id).await.unwrap();
    s3.reset();
    let (kinds3, final3) = run_prompt(&mut s3, "Fresh start").await;
    assert!(kinds3.contains(&"ttsr"));
    assert_eq!(final3, "Fixed after reset.");

    let (model4, _) = recording_script(vec![
        text_turn("Turn 0 Box::leak suppressed."),
        text_turn("Turn 1 Box::leak suppressed."),
        text_turn("Turn 2 Box::leak triggers!"),
        text_turn("Turn 2 retried cleanly."),
    ]);
    let mut s4 = Session::new(make_opts(model4, RepeatMode::AfterGap, 2));
    s4.resume(&session_id).await.unwrap();
    let (k_t0, _) = run_prompt(&mut s4, "p0").await;
    assert!(!k_t0.contains(&"ttsr"));
    let (k_t1, _) = run_prompt(&mut s4, "p1").await;
    assert!(!k_t1.contains(&"ttsr"));
    let (k_t2, f_t2) = run_prompt(&mut s4, "p2").await;
    assert!(k_t2.contains(&"ttsr"));
    assert_eq!(f_t2, "Turn 2 retried cleanly.");

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test(flavor = "multi_thread")]
async fn continuation_and_cumulative_usage() {
    let mut first = text_turn("Hello ");
    first[1] = StreamEvent::MessageDelta {
        stop_reason: Some("max_tokens".into()),
        usage: Usage::default(),
    };
    let (model, _) = recording_script(vec![first, text_turn("world")]);
    let (answer, err) = noruma_agentcore::run(
        &Ctx::background(),
        Options {
            tools: Some(vec![]),
            escalate_max_tokens: false,
            deps: QueryDeps {
                call_model: Some(model),
                ..Default::default()
            },
            ..Default::default()
        },
        "go",
    )
    .await;
    assert!(err.is_none());
    assert_eq!(answer, "Hello world");
    let root = temp_dir("usage");
    let turns = [10, 20].map(|n| {
        vec![
            StreamEvent::TextDelta("reply".into()),
            StreamEvent::MessageDelta {
                stop_reason: Some("end_turn".into()),
                usage: Usage {
                    input_tokens: n,
                    ..Default::default()
                },
            },
            StreamEvent::MessageStop,
        ]
    });
    let (model, _) = recording_script(turns.into());
    let mut s = Session::new(Options {
        tools: Some(vec![]),
        transcript: Some(Arc::new(TranscriptStore::open(&root))),
        session_id: Some("usage".into()),
        checkpoints: Some(Default::default()),
        deps: QueryDeps {
            call_model: Some(model),
            ..Default::default()
        },
        ..Default::default()
    });
    for n in [10, 20] {
        let mut stream = s.prompt(&Ctx::background(), "go").await;
        while let Some(ev) = stream.next().await {
            if let Event::Result(t) = ev {
                assert_eq!(t.usage.input_tokens, n);
            }
        }
    }
    assert_eq!(s.usage().input_tokens, 30);
    assert_eq!(s.checkpoint("end").unwrap().usage.input_tokens, 30);
    s.resume("usage").await.unwrap();
    assert_eq!(s.usage().input_tokens, 30);
    s.close_async().await;
    fs::remove_dir_all(root).unwrap();
}
#[tokio::test]
async fn text_block_isolation() {
    for split in [false, true] {
        let mut events = vec![StreamEvent::TextDelta("back".into())];
        if split {
            events.push(StreamEvent::ThinkingDelta("reasoning".into()));
        }
        events.extend(text_turn("ground"));
        let (model, reqs) = recording_script(vec![events, text_turn("retry")]);
        let mut s = Session::new(Options {
            tools: Some(vec![]),
            disable_background_tasks: true,
            ttsr: Some(TtsrOptions {
                rules: Some(vec![noruma_ttsr::Rule::ttsr("match", "background", "stop")]),
                ..Default::default()
            }),
            deps: QueryDeps {
                call_model: Some(model),
                ..Default::default()
            },
            ..Default::default()
        });
        let _ = run_prompt(&mut s, "go").await;
        assert_eq!(reqs.lock().unwrap().len(), if split { 1 } else { 2 });
    }
}
#[tokio::test]
async fn discarded_tokens_persist() {
    let root = temp_dir("discard");
    let n = AtomicUsize::new(0);
    let model = noruma_harness::query::call_model_sync_fn(move |_, _| {
        let first = n.fetch_add(1, Ordering::SeqCst) == 0;
        Box::pin(async move {
            Ok(noruma_llm::provider::Completion {
                message: noruma_llm::types::Message::assistant_text(if first {
                    "discarded"
                } else {
                    "ok"
                }),
                stop_reason: "end_turn".into(),
                usage: Usage {
                    input_tokens: if first { 100 } else { 120 },
                    output_tokens: if first { 10 } else { 5 },
                    ..Default::default()
                },
            })
        })
    });
    let mut s = Session::new(Options {
        tools: Some(vec![]),
        disable_background_tasks: true,
        non_streaming: true,
        transcript: Some(Arc::new(TranscriptStore::open(&root))),
        session_id: Some("discard".into()),
        ttsr: Some(TtsrOptions {
            rules: Some(vec![noruma_ttsr::Rule::ttsr("match", "discarded", "stop")]),
            ..Default::default()
        }),
        deps: QueryDeps {
            call_model_sync: Some(model),
            ..Default::default()
        },
        ..Default::default()
    });
    assert_eq!(run_prompt(&mut s, "go").await.1, "ok");
    let u = s.usage();
    assert_eq!((u.input_tokens, u.output_tokens), (220, 15));
    s.resume("discard").await.unwrap();
    assert_eq!(s.usage(), u);
    assert!(!s.messages().iter().any(|m| m.text() == "discarded"));
    s.close_async().await;
    fs::remove_dir_all(root).unwrap();
}
#[tokio::test]
async fn compaction_reinjects_triggered_ttsr_rule_inside_live_session() {
    use noruma_agentcore::BuiltinCompactor;
    use noruma_compaction::compaction::summarizer;
    use noruma_compaction::{Compactor as BuiltinEngine, Config as CompactionConfig};
    use noruma_ttsr::Rule;

    let root = temp_dir("compact-e2e");
    let store = Arc::new(TranscriptStore::open(root.join("transcripts")));

    let sum = summarizer(|_ctx, _msgs| Box::pin(async { Ok("CONCISE SUMMARY".into()) }));
    let compactor = Arc::new(BuiltinCompactor::new(BuiltinEngine::new(
        CompactionConfig {
            context_window: 16_000,
            max_output_tokens: 1_000,
            keep_recent: 2,
            ..CompactionConfig::default()
        },
        Some(sum),
    )));

    let big_reply = "y".repeat(60_000);
    let (model, reqs) = recording_script(vec![
        text_turn("Calling Box::leak here."),
        text_turn(&big_reply),
        text_turn("Still following Arc<str> rule."),
    ]);

    let mut s = Session::new(Options {
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: PermissionMode::BypassPermissions,
        transcript: Some(Arc::clone(&store)),
        compactor: Some(compactor),
        ttsr: Some(TtsrOptions {
            rules: Some(vec![Rule::ttsr(
                "no-box-leak",
                r"\bBox::leak\b",
                "Use Arc<str> instead of Box::leak.",
            )]),
            ..TtsrOptions::default()
        }),
        deps: QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
        ..Options::default()
    });

    let (k1, _) = run_prompt(&mut s, &"First prompt".repeat(100)).await;
    assert!(k1.contains(&"ttsr"));

    let (_, final2) = run_prompt(&mut s, &"z".repeat(40_000)).await;
    assert_eq!(final2, "Still following Arc<str> rule.");

    let post_compact_req = reqs.lock().unwrap().last().cloned().unwrap();
    assert!(
        post_compact_req
            .messages
            .iter()
            .any(|m| m.text().contains("CONCISE SUMMARY")),
        "compaction should have run before the second prompt"
    );
    assert!(
        post_compact_req
            .messages
            .iter()
            .any(|m| m.text().contains("Use Arc<str> instead of Box::leak.")),
        "triggered TTSR rule must be re-injected behind the compact boundary"
    );

    let recs = store.load(s.session_id(), "").await.unwrap();
    assert_eq!(
        noruma_transcript::injected_ttsr_rules(&recs),
        vec!["no-box-leak"]
    );
    let boundaries: Vec<_> = recs.iter().filter_map(|r| r.boundary.as_ref()).collect();
    assert_eq!(boundaries.len(), 1);
    assert_eq!(boundaries[0].active_rules, vec!["no-box-leak"]);

    let (model2, reqs2) = recording_script(vec![text_turn("Resumed.")]);
    let mut s2 = Session::new(Options {
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: PermissionMode::BypassPermissions,
        transcript: Some(Arc::clone(&store)),
        deps: QueryDeps {
            call_model: Some(model2),
            ..QueryDeps::default()
        },
        ..Options::default()
    });
    s2.resume(s.session_id()).await.unwrap();
    assert!(
        noruma_llm::boundary::is_boundary_marker(&s2.messages()[0]),
        "resumed history starts at the boundary marker"
    );
    let (_, final3) = run_prompt(&mut s2, "After resume").await;
    assert_eq!(final3, "Resumed.");
    let sent2 = reqs2.lock().unwrap();
    let req = &sent2[0];
    assert!(
        req.messages
            .iter()
            .any(|m| m.text().contains("CONCISE SUMMARY"))
    );
    assert!(
        !req.messages.iter().any(|m| m.text() == "First prompt"),
        "pre-compaction history must not be resent"
    );

    let _ = fs::remove_dir_all(&root);
}

/// The SQLite backend persists a prompt (flushed at its end, no explicit flush) and resumes it.
#[tokio::test(flavor = "multi_thread")]
async fn sqlite_transcript_persists_and_resumes() {
    let root = temp_dir("sqlite");
    let store = Arc::new(
        TranscriptStore::open_sqlite(root.join("t.db"))
            .await
            .unwrap(),
    );
    let opts = |model| Options {
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: PermissionMode::BypassPermissions,
        transcript: Some(Arc::clone(&store)),
        deps: QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
        ..Options::default()
    };

    let (model, _) = recording_script(vec![text_turn("hi there")]);
    let mut s = Session::new(opts(model));
    let (_, final1) = run_prompt(&mut s, "hello").await;
    assert_eq!(final1, "hi there");
    let sid = s.session_id().to_owned();
    assert_eq!(store.load(&sid, "").await.unwrap().len(), 2);

    let (model2, reqs2) = recording_script(vec![text_turn("again")]);
    let mut s2 = Session::new(opts(model2));
    s2.resume(&sid).await.unwrap();
    assert_eq!(s2.messages().len(), 2);
    run_prompt(&mut s2, "more").await;
    let sent: Vec<String> = reqs2.lock().unwrap()[0]
        .messages
        .iter()
        .map(noruma_llm::types::Message::text)
        .filter(|t| !t.starts_with("<system-reminder>"))
        .collect();
    assert_eq!(sent, ["hello", "hi there", "more"]);

    let _ = fs::remove_dir_all(&root);
}

/// Regression: a call that ran when the process was killed was dropped on resume, and the model made
/// the same change twice.
#[tokio::test(flavor = "multi_thread")]
async fn a_resumed_session_tells_of_the_calls_that_were_never_answered() {
    let root = temp_dir("lost_calls");
    let store = Arc::new(TranscriptStore::open(&root));
    let call = |id: &str| ContentBlock::tool_use(id, "Bash", None);
    let w = store.new_writer("s1", "");
    for m in [
        Message::user_text("go"),
        Message::new(Role::Assistant, vec![call("a"), call("b")]),
        Message::new(
            Role::User,
            vec![ContentBlock::tool_result_text("b", "done", false)],
        ),
    ] {
        w.record_message(&m, Usage::default());
    }
    w.flush().await.unwrap();

    let mut s = Session::new(Options {
        tools: Some(Vec::new()),
        transcript: Some(store),
        ..Options::default()
    });
    s.resume("s1").await.unwrap();
    let msgs = s.messages();
    assert_eq!(msgs[1].blocks().len(), 2, "both calls stay: {msgs:?}");
    let told = |at: usize| match &msgs[2].blocks()[at] {
        ContentBlock::ToolResult {
            tool_use_id,
            content,
            ..
        } => (tool_use_id.as_str(), content[0].as_text().unwrap()),
        other => panic!("not a result: {other:?}"),
    };
    assert_eq!(told(1), ("b", "done"));
    let (id, text) = told(0);
    assert_eq!(id, "a");
    assert!(text.contains("may have taken effect"), "{text}");
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test(flavor = "multi_thread")]
async fn ttsr_rule_loads_manual_skill() {
    let skills = noruma_skill::Registry::new([noruma_skill::Skill {
        name: "deploy-checklist".into(),
        hide: true,
        instructions: "1. run smoke tests".into(),
        ..noruma_skill::Skill::default()
    }]);
    let (model, reqs) = recording_script(vec![
        text_turn("I will deploy now."),
        text_turn("Checklist done."),
    ]);
    let mut s = Session::new(Options {
        skills: Some(Arc::new(skills)),
        ttsr: Some(TtsrOptions {
            rules: Some(vec![noruma_ttsr::Rule {
                skills: Some(vec!["deploy-checklist".into()]),
                ..noruma_ttsr::Rule::ttsr(
                    "deploy-guard",
                    r"\bdeploy\b",
                    "Deploys need the checklist.",
                )
            }]),
            ..TtsrOptions::default()
        }),
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: PermissionMode::BypassPermissions,
        deps: QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
        ..Options::default()
    });

    let (kinds, final_text) = run_prompt(&mut s, "Ship it").await;
    assert_eq!(final_text, "Checklist done.");
    assert!(kinds.contains(&"ttsr"), "{kinds:?}");

    let sent = reqs.lock().unwrap();
    let tools = format!("{:?}", sent[0].tools);
    assert!(tools.contains("Skill"), "Skill tool missing: {tools}");
    assert!(
        !tools.contains("deploy-checklist"),
        "hidden skill listed: {tools}"
    );
    assert!(!sent[0].system.join("\n").contains("deploy-checklist"));

    let msgs = &sent[1].messages;
    let rule_at = msgs
        .iter()
        .position(|m| m.text().contains("Deploys need the checklist."))
        .expect("rule reminder injected");
    let skill_at = msgs
        .iter()
        .position(|m| {
            noruma_llm::skillmsg::skill_invocation_name(m).as_deref() == Some("deploy-checklist")
        })
        .expect("skill injected");
    assert!(skill_at > rule_at, "skill must follow the rule reminder");
    assert!(msgs[skill_at].text().contains("1. run smoke tests"));
}

/// A rule that loads the skill `skill` when `condition` matches in `scope`.
fn skill_rule(name: &str, condition: &str, scope: &str, skill: &str) -> Rule {
    let mut rule = Rule::ttsr(name, condition, format!("Follow {skill}."));
    rule.scope = Some(vec![scope.into()]);
    rule.interrupt_mode = Some(InterruptMode::Never);
    rule.skills = Some(vec![skill.into()]);
    rule
}

/// [`tool_turn`] that says `text` before the call.
fn said_tool_turn(text: &str, id: &str, name: &str, input: &str) -> Vec<StreamEvent> {
    let mut events = vec![StreamEvent::TextDelta(text.into())];
    events.extend(tool_turn(id, name, input));
    events
}

fn skill_session(names: &[&str], rules: Vec<Rule>, brief: &str, model: CallModelFn) -> Session {
    let skills = names.iter().map(|&name| Skill {
        name: name.into(),
        instructions: format!("STEPS OF {name}"),
        ..Skill::default()
    });
    Session::new(Options {
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: PermissionMode::BypassPermissions,
        skills: Some(Arc::new(Skills::new(skills))),
        ttsr: Some(TtsrOptions {
            rules: Some(rules),
            prompt_text: Some(brief.into()),
            ..TtsrOptions::default()
        }),
        deps: QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
        ..Options::default()
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn prompt_rules_load_their_skills_before_the_first_request_and_only_once() {
    let (model, reqs) = recording_script(vec![
        tool_turn("t1", "Skill", r#"{"name":"sqli"}"#),
        said_tool_turn(
            "Testing for IDOR and SQLi.",
            "t2",
            "Skill",
            r#"{"name":"none"}"#,
        ),
        text_turn("No SSRF found."),
        text_turn("Second answer."),
    ]);
    let rules = vec![
        skill_rule("load-authz", r"(?m)^technique: authz", "prompt", "authz"),
        skill_rule("again-authz", "IDOR", "text", "authz"),
        skill_rule("again-sqli", "SQLi", "text", "sqli"),
        skill_rule("load-ssrf", "SSRF", "text", "ssrf"),
    ];
    let brief = "technique: authz\nRead the order of another user";
    let mut s = skill_session(&["authz", "sqli", "ssrf"], rules, brief, model);

    let (kinds, answer) = run_prompt(&mut s, "The graph so far, then the task.").await;
    assert_eq!(kinds.first(), Some(&"ttsr"), "{kinds:?}");
    assert_eq!(answer, "No SSRF found.", "a finished answer stays");
    let (again, answer) = run_prompt(&mut s, "Go on.").await;
    assert!(!again.contains(&"ttsr"), "{again:?}");
    assert_eq!(answer, "Second answer.");

    let reqs = reqs.lock().unwrap();
    let [.., rule, skill, prompt] = reqs[0].messages.as_slice() else {
        panic!("{:?}", reqs[0].messages);
    };
    assert!(rule.text().contains("Follow authz."));
    assert_eq!(skill_invocation_name(skill).as_deref(), Some("authz"));
    assert!(skill.text().contains("STEPS OF authz"));
    assert_eq!(prompt.text(), "The graph so far, then the task.");
    let last = &reqs.last().unwrap().messages;
    assert_eq!(loaded_skills(last), ["authz", "sqli"]);
    assert!(last.iter().any(|m| m.text().contains("Follow sqli.")));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_that_names_every_class_loads_the_four_it_names_best() {
    let names = ["a", "b", "c", "d", "e", "f"];
    let mut rules: Vec<_> = names
        .iter()
        .map(|n| skill_rule(&format!("load-{n}"), &format!(r"\b{n}\b"), "prompt", n))
        .collect();
    // What the prompt only suggests comes after what it names, wherever it stands.
    for r in &mut rules[4..] {
        r.prompt_condition = r.condition.take();
    }
    let (model, reqs) = recording_script(vec![text_turn("Done."), text_turn("Done.")]);
    let mut s = skill_session(&names, rules, "f e c b a", model);
    run_prompt(&mut s, "Go.").await;
    s.set_rule_prompt("");
    let (again, _) = run_prompt(&mut s, "Go on.").await;
    assert!(!again.contains(&"ttsr"), "{again:?}");
    let reqs = reqs.lock().unwrap();
    assert_eq!(loaded_skills(&reqs[0].messages), ["c", "b", "a", "f"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_scoped_rules_fire_once_for_deferred_eval_loops() {
    use noruma_tool::eval::{EvalOptions, eval_tool};
    use noruma_tool::tool::{Spec, build, run_fn, text};

    for (language, code) in [
        (
            "python",
            "for i in range(1, 201):\n    await tool.graphql(query='{ me }', n=i)\nprint('done')",
        ),
        (
            "rhai",
            "for i in 1..=200 { tool.graphql(#{query: \"{ me }\", n: i}); }\nprint(\"done\");",
        ),
    ] {
        let graphql = build(Spec {
            name: "graphql".into(),
            description: "Send a GraphQL query.".into(),
            prompt: String::new(),
            schema: None,
            read_only: None,
            concurrent: None,
            permissions: None,
            run: run_fn(|_, _, _| Box::pin(async { Ok(text("{}")) })),
            raw_input: false,
        });
        let input = serde_json::json!({
            "language": language,
            "code": code,
            "timeout": 60,
        })
        .to_string();
        let (model, reqs) = recording_script(vec![
            tool_turn("call_eval", "Eval", &input),
            text_turn("Done."),
        ]);
        let skills = Skills::new([Skill {
            name: "api-security".into(),
            instructions: "API CHECKLIST".into(),
            ..Skill::default()
        }]);
        let mut s = Session::new(Options {
            tools: Some(vec![eval_tool(EvalOptions {
                // No venv, which would need uv.
                python: "python3".into(),
                ..EvalOptions::default()
            })]),
            extra_tools: vec![graphql],
            deferred_tools: vec!["graphql".into()],
            disable_background_tasks: true,
            permission_mode: PermissionMode::BypassPermissions,
            skills: Some(Arc::new(skills)),
            ttsr: Some(TtsrOptions {
                rules: Some(vec![skill_rule(
                    "skill-api-security",
                    "me",
                    "tool:graphql",
                    "api-security",
                )]),
                ..TtsrOptions::default()
            }),
            deps: QueryDeps {
                call_model: Some(model),
                ..QueryDeps::default()
            },
            ..Options::default()
        });
        let (kinds, final_text) = run_prompt(&mut s, "Run it.").await;
        assert_eq!(final_text, "Done.", "{language}");
        assert_eq!(
            kinds.iter().filter(|&&k| k == "ttsr").count(),
            1,
            "{language}: {kinds:?}"
        );
        let msgs = reqs.lock().unwrap()[1].messages.clone();
        assert_eq!(loaded_skills(&msgs), ["api-security"], "{language}");
        assert_eq!(
            msgs.iter()
                .filter(|m| m.text().contains("Follow api-security."))
                .count(),
            1,
            "{language}"
        );
        s.close_async().await;
    }
}
