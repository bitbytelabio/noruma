//! End-to-end integration tests for TTSR + 3-bucket rule pipeline + compaction + transcript
//! resume on `noruma_agentcore::Session`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use noruma_agentcore::{Options, Session, TtsrOptions};
use noruma_harness::QueryDeps;
use noruma_harness::event::{KIND_RESULT, KIND_TTSR};
use noruma_harness::query::CallModelFn;
use noruma_llm::context::{Ctx, Error};
use noruma_llm::types::{CompletionRequest, StreamEvent, se};
use noruma_permission::pipeline::mode;
use noruma_transcript::new_store;
use noruma_ttsr::{DiscoveryOptions, DiscoverySources, RepeatMode, Settings};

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
        StreamEvent::text(se::TEXT_DELTA, body),
        StreamEvent {
            stop_reason: "end_turn".into(),
            ..StreamEvent::of(se::MESSAGE_DELTA)
        },
        StreamEvent::of(se::MESSAGE_STOP),
    ]
}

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

fn recording_script(
    turns: Vec<Vec<StreamEvent>>,
) -> (CallModelFn, Arc<Mutex<Vec<CompletionRequest>>>) {
    let reqs = Arc::new(Mutex::new(Vec::new()));
    let r = Arc::clone(&reqs);
    let idx = AtomicUsize::new(0);
    let f: CallModelFn = Arc::new(move |_ctx, req| {
        r.lock().unwrap().push(req);
        let i = idx.fetch_add(1, Ordering::SeqCst).min(turns.len() - 1);
        let items: Vec<Result<StreamEvent, Error>> = turns[i].iter().cloned().map(Ok).collect();
        futures::stream::iter(items).boxed()
    });
    (f, reqs)
}

async fn run_prompt(session: &mut Session, prompt: &str) -> (Vec<String>, String) {
    let mut kinds = Vec::new();
    let mut final_text = String::new();
    let mut stream = session.prompt(&Ctx::background(), prompt).await;
    while let Some(item) = stream.next().await {
        let ev = item.unwrap();
        kinds.push(ev.kind.to_string());
        if ev.kind == KIND_RESULT
            && let Some(t) = ev.terminal
        {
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

    let store = new_store(&transcript_dir);

    let make_opts = |call_model: CallModelFn, repeat_mode: RepeatMode, repeat_gap: u64| Options {
        working_dir: repo.to_string_lossy().into_owned(),
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: mode::BYPASS.to_owned(),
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

    // Session 1:
    // - Turn 1 calls ReadRule("rule://error-style") to verify rulebook tool works.
    // - Turn 2 tries to emit Box::leak -> TTSR interrupts, discards, injects rule -> retries with Arc<str>.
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
    assert!(kinds1.iter().any(|k| k == KIND_TTSR));

    // Verify system prompt contains alwaysApply and rulebook, NOT TTSR rule body, and that
    // ReadRule returned the rulebook body on the second model request.
    {
        let sent1 = reqs1.lock().unwrap();
        let sys_joined = sent1[0].system.join("\n");
        assert!(sys_joined.contains("Always target Rust 2024 edition."));
        assert!(sys_joined.contains("<domain-rules>"));
        assert!(sys_joined.contains("- error-style (**/*.rs): Error handling conventions"));
        assert!(!sys_joined.contains("Don't reach for Box::leak"));

        assert!(sent1[1].messages.iter().any(|m| {
            m.blocks().iter().any(|b| {
                b.content
                    .iter()
                    .any(|c| c.text.contains("Return Result with clear context."))
            })
        }));
    }

    let session_id = s1.session_id().to_owned();

    // Session 2 (resumed with RepeatMode::Once): Box::leak must NOT trigger again because
    // `ttsr_injection` was persisted and restored on `resume()`.
    let (model2, reqs2) = recording_script(vec![text_turn("Mentioning Box::leak again.")]);
    let mut s2 = Session::new(make_opts(model2, RepeatMode::Once, 10));
    s2.resume(&session_id).await.unwrap();
    let (kinds2, final2) = run_prompt(&mut s2, "Follow up").await;
    assert_eq!(final2, "Mentioning Box::leak again.");
    assert!(
        !kinds2.iter().any(|k| k == KIND_TTSR),
        "Once suppression must survive resume"
    );
    assert_eq!(reqs2.lock().unwrap().len(), 1);

    // After Session::reset(), suppression clears and Box::leak triggers again!
    let (model3, _) = recording_script(vec![
        text_turn("Back to Box::leak."),
        text_turn("Fixed after reset."),
    ]);
    let mut s3 = Session::new(make_opts(model3, RepeatMode::Once, 10));
    s3.resume(&session_id).await.unwrap();
    s3.reset();
    let (kinds3, final3) = run_prompt(&mut s3, "Fresh start").await;
    assert!(kinds3.iter().any(|k| k == KIND_TTSR));
    assert_eq!(final3, "Fixed after reset.");

    // Session 4 (resumed with RepeatMode::AfterGap, repeat_gap = 2):
    // Restored at turn_count = 0 -> turns 0 and 1 suppressed; turn 2 eligible again!
    let (model4, _) = recording_script(vec![
        text_turn("Turn 0 Box::leak suppressed."),
        text_turn("Turn 1 Box::leak suppressed."),
        text_turn("Turn 2 Box::leak triggers!"),
        text_turn("Turn 2 retried cleanly."),
    ]);
    let mut s4 = Session::new(make_opts(model4, RepeatMode::AfterGap, 2));
    s4.resume(&session_id).await.unwrap();
    let (k_t0, _) = run_prompt(&mut s4, "p0").await;
    assert!(!k_t0.iter().any(|k| k == KIND_TTSR));
    let (k_t1, _) = run_prompt(&mut s4, "p1").await;
    assert!(!k_t1.iter().any(|k| k == KIND_TTSR));
    let (k_t2, f_t2) = run_prompt(&mut s4, "p2").await;
    assert!(k_t2.iter().any(|k| k == KIND_TTSR));
    assert_eq!(f_t2, "Turn 2 retried cleanly.");

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test(flavor = "multi_thread")]
async fn compaction_reinjects_triggered_ttsr_rule_inside_live_session() {
    use noruma_agentcore::BuiltinCompactor;
    use noruma_compaction::compaction::new_summarizer;
    use noruma_compaction::{Compactor as BuiltinEngine, Config as CompactionConfig};
    use noruma_ttsr::Rule;

    let root = temp_dir("compact-e2e");
    let store = new_store(root.join("transcripts"));

    let summarizer = new_summarizer(|_ctx, _msgs| Box::pin(async { Ok("CONCISE SUMMARY".into()) }));
    let compactor = Arc::new(BuiltinCompactor::new(BuiltinEngine::new(
        CompactionConfig {
            context_window: 16_000,
            max_output_tokens: 1_000,
            keep_recent: 2,
        },
        Some(summarizer),
    )));

    let big_reply = "y".repeat(60_000);
    let (model, reqs) = recording_script(vec![
        // Prompt 1: violates rule -> interrupted -> retries with big text
        text_turn("Calling Box::leak here."),
        text_turn(&big_reply),
        // Prompt 2: triggers proactive compaction before call; check re-injected rule in request!
        text_turn("Still following Arc<str> rule."),
    ]);

    let mut s = Session::new(Options {
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: mode::BYPASS.to_owned(),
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

    let (k1, _) = run_prompt(&mut s, "First prompt").await;
    assert!(k1.iter().any(|k| k == KIND_TTSR));

    // Push enough extra history so the TTSR injection message falls behind `keep_recent = 2`.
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

    // A resume starts at the compaction unit: the pre-compaction prompt is never reloaded.
    let (model2, reqs2) = recording_script(vec![text_turn("Resumed.")]);
    let mut s2 = Session::new(Options {
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: mode::BYPASS.to_owned(),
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
        noruma_transcript::Store::open_sqlite(root.join("t.db"))
            .await
            .unwrap(),
    );
    let opts = |model| Options {
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        permission_mode: mode::BYPASS.to_owned(),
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
    // The request is the date reminder, then the resumed history and the new prompt.
    let sent: Vec<String> = reqs2.lock().unwrap()[0]
        .messages
        .iter()
        .map(|m| m.text())
        .filter(|t| !t.starts_with("<system-reminder>"))
        .collect();
    assert_eq!(sent, ["hello", "hi there", "more"]);

    let _ = fs::remove_dir_all(&root);
}

// A TTSR rule with `skills` injects a manual-only skill right after its own reminder, while the
// skill stays out of the model-facing Skill listing.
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
        permission_mode: mode::BYPASS.to_owned(),
        deps: QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        },
        ..Options::default()
    });

    let (kinds, final_text) = run_prompt(&mut s, "Ship it").await;
    assert_eq!(final_text, "Checklist done.");
    assert!(kinds.iter().any(|k| k == KIND_TTSR), "{kinds:?}");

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
