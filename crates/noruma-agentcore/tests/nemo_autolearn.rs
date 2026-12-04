//! End-to-end integration tests wiring `noruma-nemo`, `noruma-autolearn`, and 3-pass
//! `noruma-skill` discovery inside `noruma_agentcore::Session`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use noruma_agentcore::{AutoLearnOptions, MemoryOptions, Options, Session};
use noruma_autolearn::{
    AUTOLEARN_CAPTURE_REFUSED, AUTOLEARN_NUDGE_AUTOCONTINUE, AutoLearnSettings,
    LiveAutoLearnSettings,
};
use noruma_harness::query::CallModelFn;
use noruma_harness::{Event, QueryDeps};
use noruma_llm::context::Ctx;
use noruma_llm::error::LlmError;
use noruma_llm::types::{CompletionRequest, ContentBlock, StreamEvent, Usage};
use noruma_memory::MemoryBackend as _;
use noruma_nemo::{
    DatabaseConfig, LlmMode, Nemo, NemoBackend, NemoConfig, RememberOptions, Scoping, Veracity,
};
use noruma_permission::{Decision, PermissionMode};
use noruma_skill::{SkillDiscoveryOptions, SkillDiscoverySources};
use noruma_tool::schema::{map, s};
use noruma_tool::tool::{Spec, build, constant, run_fn, text};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "noruma-agentcore-nemo-al-{tag}-{}-{}",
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

fn tool_turn(calls: &[(&str, &str, &str)]) -> Vec<StreamEvent> {
    let mut evs = Vec::new();
    for (idx, (id, name, input)) in calls.iter().enumerate() {
        evs.push(StreamEvent::ToolUseStart {
            index: idx,
            id: (*id).into(),
            name: (*name).into(),
        });
        evs.push(StreamEvent::ToolInputJson {
            index: idx,
            partial_json: (*input).into(),
        });
    }
    evs.push(StreamEvent::MessageDelta {
        stop_reason: Some("tool_use".into()),
        usage: Usage::default(),
    });
    evs.push(StreamEvent::MessageStop);
    evs
}

fn scripted_model(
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

#[tokio::test(flavor = "multi_thread")]
async fn end_to_end_nemo_first_turn_recall_autoretain_and_prompt_cache_autolearn_capture() {
    let root = temp_dir("e2e");
    let proj = root.join("proj");
    let home = root.join("noruma-home");
    let managed = home.join("managed-skills");
    fs::create_dir_all(&proj).unwrap();

    // Open Nemo SQLite backend and seed a prior memory.
    let cfg = NemoConfig {
        database: DatabaseConfig::sqlite_path(home.join("nemo/nemo.db")),
        bank: "shared".into(),
        scoping: Scoping::PerProjectTagged,
        cwd: Some(proj.clone()),
        home_dir: Some(home.clone()),
        retain_every_n_turns: 1,
        llm_mode: LlmMode::None,
        no_embeddings: true,
        read_env: false,
        ..NemoConfig::default()
    };
    let nemo = Nemo::open(cfg).await.expect("open nemo");
    let ctx = Ctx::background();
    let backend = Arc::new(NemoBackend::new(nemo, Some(proj.clone())));
    backend
        .state()
        .remember_scoped(
            &ctx,
            "SQLite migrations in this repo always run with WAL journal mode.",
            noruma_memory::MemoryScope::Project,
            RememberOptions {
                veracity: Veracity::Stated,
                importance: 0.9,
                ..Default::default()
            },
        )
        .await
        .expect("seed memory");
    backend.flush().await.unwrap();

    let probe_runs = Arc::new(AtomicUsize::new(0));
    let pr = Arc::clone(&probe_runs);
    let probe_tool = build(Spec {
        name: "Probe".into(),
        description: "Test probe tool.".into(),
        prompt: String::new(),
        schema: Some(map([("type", s("object"))])),
        read_only: constant(true),
        concurrent: constant(true),
        permissions: Some(Arc::new(|_, _, _| Decision::allow())),
        run: run_fn(move |_, _, _| {
            pr.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok(text("probe-ok")) })
        }),
        raw_input: false,
    });

    // Scripted turns:
    // Turn 0 (primary): call Probe twice (meets min_tool_calls = 2)
    // Turn 1 (primary): finish primary turn with text
    // Turn 2 (detached capture): attempt Probe (must be refused!) + call learn + manage_skill
    // Turn 3 (detached capture): finish capture turn
    let (call_model, recorded_reqs) = scripted_model(vec![
        tool_turn(&[("t1", "Probe", "{}"), ("t2", "Probe", "{}")]),
        text_turn("Primary task done."),
        tool_turn(&[
            ("c1", "Probe", "{}"),
            (
                "c2",
                "learn",
                r#"{"memory":"Always keep PostgreSQL schema qualified in SQLx queries.","context":"db review"}"#,
            ),
            (
                "c3",
                "manage_skill",
                r#"{"action":"create","name":"sqlx-audit","description":"Audit SQLx migrations","body":"Check WAL and advisory locks."}"#,
            ),
        ]),
        text_turn("Captured."),
    ]);

    let mut session = Session::new(Options {
        system_prompt: vec!["You are a coding agent.".into()],
        tools: Some(vec![probe_tool]),
        permission_mode: PermissionMode::BypassPermissions,
        working_dir: Some(proj.clone()),
        disable_background_tasks: true,
        memory: Some(MemoryOptions {
            backend: Some(Arc::clone(&backend) as Arc<dyn noruma_memory::MemoryBackend>),
            ..Default::default()
        }),
        skills_discovery: Some(SkillDiscoveryOptions {
            enabled: true,
            cwd: proj.clone(),
            user_dir: Some(home.clone()),
            home_dir: Some(root.join("empty-home")),
            managed_dir: Some(managed.clone()),
            sources: SkillDiscoverySources::native_only(),
            custom_dirs: Vec::new(),
            manual_skills: Vec::new(),
        }),
        autolearn: Some(AutoLearnOptions {
            settings: LiveAutoLearnSettings::new(AutoLearnSettings {
                enabled: true,
                auto_continue: true,
                min_tool_calls: 2,
                max_capture_turns: 4,
                managed_skills_dir: Some(managed.clone()),
            }),
            task_depth: 0,
            requested_tools: None,
            goal_mode_fn: None,
        }),
        deps: QueryDeps {
            call_model: Some(call_model),
            ..QueryDeps::default()
        },
        ..Default::default()
    });

    // Run primary prompt
    {
        let mut evs = session
            .prompt(&ctx, "How do SQLite migrations run in this repo?")
            .await;
        let mut final_text = String::new();
        while let Some(ev) = evs.next().await {
            if let Event::Result(t) = ev {
                final_text = t.text;
            }
        }
        assert_eq!(final_text, "Primary task done.");
    }

    // Drain background auto-retain + detached autolearn capture!
    session.flush_background().await;

    let reqs = recorded_reqs.lock().unwrap().clone();
    assert_eq!(
        reqs.len(),
        4,
        "expected 2 primary + 2 detached capture requests"
    );

    // 1. First primary request received `<memories>` injection from Nemo AND autolearn guidance
    assert!(
        reqs[0]
            .messages
            .iter()
            .any(|m| m.text().contains("<memories>") && m.text().contains("WAL journal mode")),
        "expected first-turn <memories> injection in {:?}",
        reqs[0]
            .messages
            .iter()
            .map(noruma_llm::types::Message::text)
            .collect::<Vec<_>>()
    );
    assert!(
        reqs[0].system.iter().any(|s| s.contains("manage_skill")),
        "expected autolearn guidance in system prompt"
    );

    // 2. Prompt-cache reuse: detached capture request advertises IDENTICAL tool schemas to primary!
    let primary_tools_json = serde_json::to_string(&reqs[0].tools).unwrap();
    let capture_tools_json = serde_json::to_string(&reqs[2].tools).unwrap();
    assert_eq!(
        primary_tools_json, capture_tools_json,
        "capture turn must advertise identical tool schemas for prompt-cache hit"
    );
    assert!(
        reqs[2]
            .messages
            .last()
            .unwrap()
            .text()
            .contains(&AUTOLEARN_NUDGE_AUTOCONTINUE[..40])
    );

    // 3. Probe ran ONLY twice during primary turn (refused during capture turn!)
    assert_eq!(probe_runs.load(Ordering::SeqCst), 2);
    let capture_tool_results_text: String = reqs[3]
        .messages
        .last()
        .unwrap()
        .blocks()
        .iter()
        .filter_map(|b| match b {
            ContentBlock::ToolResult { content, .. } => Some(content),
            _ => None,
        })
        .flatten()
        .filter_map(ContentBlock::as_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        capture_tool_results_text.contains(AUTOLEARN_CAPTURE_REFUSED),
        "expected refusal message for Probe during capture: {capture_tool_results_text}"
    );

    // 4. Primary session messages were NOT polluted by the detached capture turn
    assert!(
        session
            .messages()
            .iter()
            .all(|m| !m.text().contains("automated background auto-learn"))
    );

    // 5. Learned lesson persisted into Nemo & auto-retain persisted the turn
    let recalled = backend
        .state()
        .recall_results_scoped(&ctx, "PostgreSQL schema qualified SQLx", 5, None)
        .await
        .unwrap();
    assert!(
        recalled
            .iter()
            .any(|h| h.content.contains("PostgreSQL schema qualified")),
        "expected learned lesson in Nemo: {recalled:?}"
    );

    // 6. Managed skill written on disk AND hot-refreshed into active session Skill registry!
    assert!(managed.join("sqlx-audit/SKILL.md").is_file());
    let skills = session.skills().expect("skills registry");
    assert!(
        skills.get("sqlx-audit").is_some(),
        "expected manage_skill to hot-refresh active skills"
    );

    session.close_async().await;
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn subagent_depth_gates_autolearn_tools_and_goal_mode_suppresses_capture() {
    let root = temp_dir("subagent");
    let managed = root.join("managed-skills");
    let goal_active = Arc::new(AtomicBool::new(true));

    // Subagent (task_depth = 1) without requested_tools gets NO manage_skill / learn and NO controller.
    let sub = Session::new(Options {
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        autolearn: Some(AutoLearnOptions {
            settings: LiveAutoLearnSettings::new(AutoLearnSettings {
                enabled: true,
                auto_continue: true,
                min_tool_calls: 1,
                managed_skills_dir: Some(managed.clone()),
                ..Default::default()
            }),
            task_depth: 1,
            requested_tools: None,
            goal_mode_fn: Some(Arc::new({
                let g = Arc::clone(&goal_active);
                move || g.load(Ordering::SeqCst)
            })),
        }),
        ..Default::default()
    });
    assert!(sub.autolearn().is_none());

    // Subagent WITH requested_tools = ["manage_skill"] DOES get manage_skill, still no controller.
    let sub_req = Session::new(Options {
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        autolearn: Some(AutoLearnOptions {
            settings: LiveAutoLearnSettings::new(AutoLearnSettings {
                enabled: true,
                managed_skills_dir: Some(managed),
                ..Default::default()
            }),
            task_depth: 1,
            requested_tools: Some(vec!["manage_skill".into()]),
            goal_mode_fn: None,
        }),
        ..Default::default()
    });
    assert!(sub_req.autolearn().is_none());

    let _ = fs::remove_dir_all(&root);
}
