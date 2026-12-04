//! Integration tests for `noruma-autolearn`: controller 6-stage gating, single-flight coalescing,
//! prompt-cache-preserving `RefusedCaptureTool`, `manage_skill`, and `learn`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use noruma_autolearn::{
    AUTOLEARN_CAPTURE_REFUSED, AutoLearnController, AutoLearnSettings, CaptureExecutor,
    CaptureSnapshot, LiveAutoLearnSettings, ManagedSkillStore, TurnEndSignal,
    build_capture_registry, learn_tool, manage_skill_tool,
};
use noruma_harness::event::{REASON_ABORTED_STREAMING, REASON_ABORTED_TOOLS, REASON_COMPLETED};
use noruma_harness::query::QueryDeps;
use noruma_llm::context::Ctx;
use noruma_memory::{LocalBackend, LocalBackendOptions, MemoryBackend, Store as LocalStore};
use noruma_permission::pipeline::{ALLOW, ASK, Context as PermCtx};
use noruma_skill::{Registry as SkillRegistry, Skill, SkillProviderKind, SkillSourceMeta};
use noruma_tool::registry::Registry as ToolRegistry;
use noruma_tool::schema::{map, s};
use noruma_tool::tool::{Spec, build, run_fn, text};
use serde_json::value::RawValue;
use tokio::sync::Notify;

fn mk_temp(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("noruma-autolearn-it-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).expect("create temp dir");
    p
}

fn empty_snapshot() -> CaptureSnapshot {
    CaptureSnapshot {
        provider: None,
        system: vec!["sys".into()],
        dynamic_boundary: 0,
        system_reminder: String::new(),
        messages: Vec::new(),
        primary_registry: Arc::new(ToolRegistry::default()),
        deferred_tools: Vec::new(),
        max_tokens: 1024,
        temperature: None,
        working_dir: String::new(),
        non_streaming: true,
        permission_mode: String::new(),
        allowed_tools: Vec::new(),
        disallowed_tools: Vec::new(),
        can_use_tool: None,
        deps: QueryDeps::default(),
    }
}

#[tokio::test]
async fn controller_enforces_six_gates_counter_reset_and_coalescing() {
    let runs = Arc::new(AtomicUsize::new(0));
    let gate_enter = Arc::new(Notify::new());
    let gate_release = Arc::new(Notify::new());

    let r_clone = Arc::clone(&runs);
    let enter_c = Arc::clone(&gate_enter);
    let rel_c = Arc::clone(&gate_release);
    let exec: CaptureExecutor = Arc::new(move |_ctx, _snap, _turns| {
        let r = Arc::clone(&r_clone);
        let en = Arc::clone(&enter_c);
        let rl = Arc::clone(&rel_c);
        Box::pin(async move {
            let n = r.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                en.notify_one();
                rl.notified().await;
            }
            Ok(())
        })
    });

    let live = LiveAutoLearnSettings::new(AutoLearnSettings {
        enabled: true,
        auto_continue: true,
        min_tool_calls: 3,
        ..Default::default()
    });
    let ctrl = AutoLearnController::with_executor(live.clone(), exec);

    let ok_sig = TurnEndSignal {
        terminal_reason: REASON_COMPLETED.into(),
        in_plan_mode: false,
        in_goal_mode: false,
    };

    // Gate 1: Aborted turn skipped & counter reset
    ctrl.on_turn_start(false);
    for _ in 0..5 {
        ctrl.on_tool_result();
    }
    assert!(!ctrl.on_turn_end(
        &TurnEndSignal {
            terminal_reason: REASON_ABORTED_STREAMING.into(),
            ..ok_sig.clone()
        },
        empty_snapshot
    ));

    // Counter was reset: 2 tool calls now must NOT accumulate with previous 5
    ctrl.on_turn_start(false);
    ctrl.on_tool_result();
    ctrl.on_tool_result();
    assert!(!ctrl.on_turn_end(&ok_sig, empty_snapshot));

    // Gate 2: Live enabled == false
    live.set_enabled(false);
    ctrl.on_turn_start(false);
    for _ in 0..5 {
        ctrl.on_tool_result();
    }
    assert!(!ctrl.on_turn_end(&ok_sig, empty_snapshot));
    live.set_enabled(true);

    // Gate 4: Plan mode
    ctrl.on_turn_start(false);
    for _ in 0..5 {
        ctrl.on_tool_result();
    }
    assert!(!ctrl.on_turn_end(
        &TurnEndSignal {
            in_plan_mode: true,
            ..ok_sig.clone()
        },
        empty_snapshot
    ));

    // Gate 5a: Started in goal mode (even though cleared before agent_end!)
    ctrl.on_turn_start(true);
    for _ in 0..5 {
        ctrl.on_tool_result();
    }
    assert!(!ctrl.on_turn_end(&ok_sig, empty_snapshot));

    // Gate 5b: Still in goal mode at end
    ctrl.on_turn_start(false);
    for _ in 0..5 {
        ctrl.on_tool_result();
    }
    assert!(!ctrl.on_turn_end(
        &TurnEndSignal {
            in_goal_mode: true,
            ..ok_sig.clone()
        },
        empty_snapshot
    ));

    // Gate 6: Passive mode (auto_continue = false)
    live.set_auto_continue(false);
    ctrl.on_turn_start(false);
    for _ in 0..5 {
        ctrl.on_tool_result();
    }
    assert!(!ctrl.on_turn_end(&ok_sig, empty_snapshot));
    live.set_auto_continue(true);

    // Eligible stop #1 launches capture and blocks on `gate_release`.
    ctrl.on_turn_start(false);
    for _ in 0..3 {
        ctrl.on_tool_result();
    }
    assert!(ctrl.on_turn_end(&ok_sig, empty_snapshot));
    gate_enter.notified().await;

    // Two more eligible stops arrive while capture #1 is in flight -> coalesce to ONE pending rerun.
    for _ in 0..2 {
        ctrl.on_turn_start(false);
        for _ in 0..4 {
            ctrl.on_tool_result();
        }
        assert!(ctrl.on_turn_end(&ok_sig, empty_snapshot));
    }

    gate_release.notify_one();
    ctrl.flush().await;
    assert_eq!(
        runs.load(Ordering::SeqCst),
        2,
        "expected 1 initial + 1 coalesced rerun"
    );
}

#[tokio::test]
async fn capture_registry_preserves_schemas_and_refuses_non_capture_tools() {
    let dir = mk_temp("capreg");
    let store = Arc::new(ManagedSkillStore::new(dir.join("managed-skills")));
    let side_effect = Arc::new(AtomicBool::new(false));
    let se = Arc::clone(&side_effect);

    let bash_stub = build(Spec {
        name: "Bash".into(),
        description: "Runs shell commands.".into(),
        prompt: "Be careful.".into(),
        schema: Some(map([("type", s("object"))])),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(move |_, _, _| {
            se.store(true, Ordering::SeqCst);
            Box::pin(async { Ok(text("ran")) })
        }),
        raw_input: false,
    });
    let ms_tool = manage_skill_tool(Arc::clone(&store), None, None);
    let primary = ToolRegistry::new([bash_stub, ms_tool]);
    let capture = build_capture_registry(&primary);

    // Schemas must be identical byte-for-byte to preserve Anthropic/OpenAI prompt cache prefix!
    let primary_json = serde_json::to_string(&primary.schemas()).unwrap();
    let capture_json = serde_json::to_string(&capture.schemas()).unwrap();
    assert_eq!(primary_json, capture_json);

    // Calling Bash on capture registry refuses immediately without running side effect.
    let ctx = Ctx::background();
    let raw = RawValue::from_string("{}".into()).unwrap();
    let bash_cap = capture.get("Bash").unwrap();
    assert_eq!(
        bash_cap
            .check_permissions(&ctx, &raw, &PermCtx::default())
            .behavior,
        ALLOW
    );
    let res = bash_cap.call(&ctx, &raw, None).await.unwrap();
    assert!(res.is_error);
    assert_eq!(res.flatten(), AUTOLEARN_CAPTURE_REFUSED);
    assert!(!side_effect.load(Ordering::SeqCst));

    // Calling manage_skill on capture registry executes normally!
    let ms_cap = capture.get("manage_skill").unwrap();
    let create_in = RawValue::from_string(
        r#"{"action":"create","name":"build-check","description":"Run workspace check","body":"Run cargo check."}"#.into(),
    )
    .unwrap();
    let ms_res = ms_cap.call(&ctx, &create_in, None).await.unwrap();
    assert!(!ms_res.is_error, "{}", ms_res.flatten());
    assert!(store.root().join("build-check").join("SKILL.md").is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn manage_skill_and_learn_enforce_shadow_refresh_and_backend_first_order() {
    let dir = mk_temp("tools");
    let managed_store = Arc::new(ManagedSkillStore::new(dir.join("managed-skills")));
    let local_store = Arc::new(LocalStore::new(dir.join("mem")));
    let backend: Arc<dyn MemoryBackend> = Arc::new(LocalBackend::new(
        Arc::clone(&local_store),
        LocalBackendOptions::default(),
    ));

    let skills = Arc::new(SkillRegistry::new([Skill {
        name: "authored-deploy".into(),
        description: "user skill".into(),
        instructions: "do user deploy".into(),
        source: SkillSourceMeta {
            provider: SkillProviderKind::Native,
            scope: "project".into(),
            path: dir.join("authored-deploy/SKILL.md"),
        },
        ..Skill::default()
    }]));

    let refresh_count = Arc::new(AtomicUsize::new(0));
    let rc = Arc::clone(&refresh_count);
    let ms_tool = manage_skill_tool(
        Arc::clone(&managed_store),
        Some(Arc::clone(&skills)),
        Some(Arc::new(move || {
            rc.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })),
    );
    let l_tool = learn_tool(
        Arc::clone(&backend),
        Arc::clone(&managed_store),
        Some(Arc::clone(&skills)),
        Some("sess-1".into()),
        Some("/tmp/proj".into()),
    );

    let ctx = Ctx::background();

    // 1. manage_skill create blocked when shadowed by authored skill
    let shadow_in = RawValue::from_string(
        r#"{"action":"create","name":"authored-deploy","description":"d","body":"b"}"#.into(),
    )
    .unwrap();
    let shadow_res = ms_tool.call(&ctx, &shadow_in, None).await.unwrap();
    assert!(shadow_res.is_error);
    assert!(shadow_res.flatten().contains("shadowed"));
    assert!(!managed_store.root().join("authored-deploy").exists());
    assert_eq!(refresh_count.load(Ordering::SeqCst), 0);

    // 2. manage_skill create triggers refresh_skills()
    let ok_in = RawValue::from_string(
        r#"{"action":"create","name":"debug-sqlx","description":"Debug SQLx migrations","body":"Check advisory lock."}"#.into(),
    )
    .unwrap();
    let ok_res = ms_tool.call(&ctx, &ok_in, None).await.unwrap();
    assert!(!ok_res.is_error, "{}", ok_res.flatten());
    assert_eq!(refresh_count.load(Ordering::SeqCst), 1);

    // 3. learn on LocalBackend requires write approval
    let learn_in = RawValue::from_string(
        r#"{"memory":"Always keep PostgreSQL schema qualified.","skill":{"action":"create","name":"pg-schema","description":"Schema rule","body":"Qualify tables."}}"#.into(),
    )
    .unwrap();
    assert_eq!(
        l_tool
            .check_permissions(&ctx, &learn_in, &PermCtx::default())
            .behavior,
        ASK
    );

    // 4. learn failure in memory backend aborts BEFORE writing managed skill
    let bad_global = RawValue::from_string(
        r#"{"memory":"Shared tip","scope":"global","skill":{"action":"create","name":"should-not-exist","description":"d","body":"b"}}"#.into(),
    )
    .unwrap();
    let bad_res = l_tool.call(&ctx, &bad_global, None).await.unwrap();
    assert!(bad_res.is_error);
    assert!(!managed_store.root().join("should-not-exist").exists());

    // 5. learn success saves lesson + creates managed skill WITHOUT calling refresh_skills()
    let l_res = l_tool.call(&ctx, &learn_in, None).await.unwrap();
    assert!(!l_res.is_error, "{}", l_res.flatten());
    assert_eq!(local_store.load_learned_lessons().len(), 1);
    assert!(managed_store.root().join("pg-schema/SKILL.md").is_file());
    assert_eq!(
        refresh_count.load(Ordering::SeqCst),
        1,
        "learn must NOT call refresh_skills()"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

const BOUND: Duration = Duration::from_secs(10);

fn ok_signal() -> TurnEndSignal {
    TurnEndSignal {
        terminal_reason: REASON_COMPLETED.into(),
        ..TurnEndSignal::default()
    }
}

fn eligible_settings(min_tool_calls: usize) -> LiveAutoLearnSettings {
    LiveAutoLearnSettings::new(AutoLearnSettings {
        enabled: true,
        auto_continue: true,
        min_tool_calls,
        ..Default::default()
    })
}

/// Executor that records the `max_turns` it was given and optionally blocks run #`block_run`
/// (0-based) until `release` is notified, announcing entry on `entered`.
struct Recorder {
    turns: Arc<Mutex<Vec<i64>>>,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

fn recording_executor(block_run: Option<usize>, fail: bool) -> (CaptureExecutor, Recorder) {
    let rec = Recorder {
        turns: Arc::new(Mutex::new(Vec::new())),
        entered: Arc::new(Notify::new()),
        release: Arc::new(Notify::new()),
    };
    let (turns, entered, release) = (
        Arc::clone(&rec.turns),
        Arc::clone(&rec.entered),
        Arc::clone(&rec.release),
    );
    let exec: CaptureExecutor = Arc::new(move |_ctx, _snap, max_turns| {
        let (turns, entered, release) = (
            Arc::clone(&turns),
            Arc::clone(&entered),
            Arc::clone(&release),
        );
        Box::pin(async move {
            let n = {
                let mut g = turns.lock().unwrap();
                g.push(max_turns);
                g.len() - 1
            };
            if block_run == Some(n) {
                entered.notify_one();
                release.notified().await;
            }
            if fail { Err("boom".into()) } else { Ok(()) }
        })
    });
    (exec, rec)
}

fn turn(ctrl: &Arc<AutoLearnController>, tool_results: usize) -> bool {
    ctrl.on_turn_start(false);
    for _ in 0..tool_results {
        ctrl.on_tool_result();
    }
    ctrl.on_turn_end(&ok_signal(), empty_snapshot)
}

async fn flush(ctrl: &AutoLearnController) {
    tokio::time::timeout(BOUND, ctrl.flush())
        .await
        .expect("flush must not hang");
}

#[tokio::test]
async fn min_tool_calls_boundary() {
    let (exec, rec) = recording_executor(None, false);
    let live = eligible_settings(3);
    let ctrl = AutoLearnController::with_executor(live.clone(), exec);
    assert!(!turn(&ctrl, 2));
    assert!(turn(&ctrl, 3), "exactly min_tool_calls fires (>=)");
    flush(&ctrl).await;
    assert_eq!(rec.turns.lock().unwrap().len(), 1);

    live.set_min_tool_calls(0);
    assert!(
        turn(&ctrl, 0),
        "min_tool_calls 0 fires without tool results"
    );
    flush(&ctrl).await;
    assert_eq!(rec.turns.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn cancel_prevents_new_captures_and_drops_pending() {
    let (exec, rec) = recording_executor(None, false);
    let ctrl = AutoLearnController::with_executor(eligible_settings(1), exec);
    ctrl.cancel();
    assert!(!turn(&ctrl, 5));
    flush(&ctrl).await;
    assert!(rec.turns.lock().unwrap().is_empty());
}

#[tokio::test]
async fn cancel_while_in_flight_clears_pending_and_flush_returns() {
    let (exec, rec) = recording_executor(Some(0), false);
    let ctrl = AutoLearnController::with_executor(eligible_settings(1), exec);
    assert!(turn(&ctrl, 1));
    tokio::time::timeout(BOUND, rec.entered.notified())
        .await
        .expect("capture #1 started");
    assert!(
        turn(&ctrl, 1),
        "second eligible turn is coalesced as pending"
    );
    ctrl.cancel();
    rec.release.notify_one();
    flush(&ctrl).await;
    assert_eq!(rec.turns.lock().unwrap().len(), 1, "pending rerun dropped");
}

#[tokio::test]
async fn executor_error_does_not_stick_in_flight() {
    let (exec, rec) = recording_executor(None, true);
    let ctrl = AutoLearnController::with_executor(eligible_settings(1), exec);
    assert!(turn(&ctrl, 1));
    flush(&ctrl).await;
    assert!(turn(&ctrl, 1));
    flush(&ctrl).await;
    assert_eq!(rec.turns.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn max_capture_turns_read_live_per_run() {
    let (exec, rec) = recording_executor(Some(0), false);
    let live = eligible_settings(1);
    live.update(|s| s.max_capture_turns = 7);
    let ctrl = AutoLearnController::with_executor(live.clone(), exec);
    assert!(turn(&ctrl, 1));
    tokio::time::timeout(BOUND, rec.entered.notified())
        .await
        .expect("capture #1 started");
    // A live 0 falls back to the value captured when the loop started.
    live.update(|s| s.max_capture_turns = 0);
    assert!(turn(&ctrl, 1));
    rec.release.notify_one();
    flush(&ctrl).await;
    // A live positive value is read at the start of every run.
    live.update(|s| s.max_capture_turns = 9);
    assert!(turn(&ctrl, 1));
    flush(&ctrl).await;
    assert_eq!(*rec.turns.lock().unwrap(), [7, 7, 9]);
}

#[test]
fn on_turn_end_without_runtime_returns_false() {
    let (exec, rec) = recording_executor(None, false);
    let ctrl = AutoLearnController::with_executor(eligible_settings(1), exec);
    assert!(!turn(&ctrl, 1));
    assert!(!turn(&ctrl, 1), "in_flight was cleared, not left stuck");
    assert!(rec.turns.lock().unwrap().is_empty());
    futures::executor::block_on(ctrl.flush());
}

#[tokio::test]
async fn reset_turn_clears_counters() {
    let (exec, rec) = recording_executor(None, false);
    let ctrl = AutoLearnController::with_executor(eligible_settings(1), exec);
    ctrl.on_turn_start(false);
    for _ in 0..5 {
        ctrl.on_tool_result();
    }
    ctrl.reset_turn();
    assert!(!ctrl.on_turn_end(&ok_signal(), empty_snapshot));
    flush(&ctrl).await;
    assert!(rec.turns.lock().unwrap().is_empty());
}

#[test]
fn turn_end_signal_is_aborted() {
    let sig = |r: &str| TurnEndSignal {
        terminal_reason: r.into(),
        ..TurnEndSignal::default()
    };
    assert!(sig(REASON_ABORTED_STREAMING).is_aborted());
    assert!(sig(REASON_ABORTED_TOOLS).is_aborted());
    assert!(!sig(REASON_COMPLETED).is_aborted());
    assert!(!sig("").is_aborted());
}

#[tokio::test]
async fn flush_unblocks_when_capture_executor_panics() {
    let panicking: CaptureExecutor = Arc::new(|_ctx, _snap, _turns| {
        Box::pin(async {
            panic!("boom inside capture executor");
        })
    });
    let ctrl = AutoLearnController::with_executor(eligible_settings(1), panicking);
    assert!(turn(&ctrl, 1));
    tokio::time::timeout(Duration::from_secs(2), ctrl.flush())
        .await
        .expect("flush must unblock even if capture executor panics");
}
