//! Per-model system prompt segments on the main session: selection, runtime switch, resume and
//! the global switch.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use noruma_agentcore::{ModelEntry, Options, Session};
use noruma_harness::QueryDeps;
use noruma_llm::Provider;
use noruma_llm::context::{BoxFuture, BoxStream, Ctx};
use noruma_llm::error::LlmError;
use noruma_llm::provider::Completion;
use noruma_llm::types::{CompletionRequest, StreamEvent, Usage};
use noruma_transcript::Store as TranscriptStore;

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

/// Records each request and answers with one text turn.
#[derive(Default)]
struct Rec(Mutex<Vec<CompletionRequest>>);

impl Rec {
    fn calls(&self) -> usize {
        self.0.lock().expect("requests lock").len()
    }

    fn last(&self) -> CompletionRequest {
        self.0
            .lock()
            .expect("requests lock")
            .last()
            .cloned()
            .expect("a request")
    }
}

impl Provider for Rec {
    fn stream(&self, _: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        self.0.lock().expect("requests lock").push(req);
        futures::stream::iter(text_turn("ok").into_iter().map(Ok)).boxed()
    }

    fn complete<'a>(
        &'a self,
        _: &'a Ctx,
        _: CompletionRequest,
    ) -> BoxFuture<'a, Result<Completion, LlmError>> {
        Box::pin(async { Err(LlmError::message("not used")) })
    }
}

fn scratch() -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    std::env::temp_dir().join(format!(
        "noruma-agentcore-model-prompt-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::SeqCst)
    ))
}

fn entry(p: &Arc<Rec>, prompt: &str) -> ModelEntry {
    ModelEntry {
        provider: Arc::clone(p) as Arc<dyn Provider>,
        prompt: vec![prompt.to_owned()],
    }
}

fn opts(a: &Arc<Rec>, b: &Arc<Rec>, dir: &Path) -> Options {
    Options {
        models: HashMap::from([
            ("a".to_owned(), entry(a, "PROFILE-A")),
            ("b".to_owned(), entry(b, "PROFILE-B")),
        ]),
        model: Some("a".into()),
        system_prompt: vec!["host".into()],
        dynamic_boundary: Some(1),
        transcript: Some(Arc::new(TranscriptStore::open(dir))),
        session_id: Some("s1".into()),
        tools: Some(Vec::new()),
        disable_background_tasks: true,
        ..Options::default()
    }
}

async fn prompt(s: &mut Session, input: &str) {
    let mut events = s.prompt(&Ctx::background(), input).await;
    while events.next().await.is_some() {}
}

fn has_profile(req: &CompletionRequest) -> bool {
    req.system.iter().any(|s| s.contains("PROFILE"))
}

#[tokio::test]
async fn dynamic_goal_belongs_to_its_transcript() {
    let dir = scratch();
    let (a, b) = (Arc::new(Rec::default()), Arc::new(Rec::default()));
    let mut s = Session::new(opts(&a, &b, &dir));
    prompt(&mut s, "seed").await;
    s.start_goal(noruma_plan::GoalSpec::new("only-session-a", vec![]));
    s.resume("s1").await.unwrap();
    assert!(s.goal().unwrap().is_active());
    s.resume("s2").await.unwrap();
    prompt(&mut s, "plain").await;
    assert!(!a.last().system.join(" ").contains("only-session-a"));
    assert_eq!(a.calls(), 2);
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn rewind_unnamed_and_resume() {
    let dir = scratch();
    let (a, b) = (Arc::new(Rec::default()), Arc::new(Rec::default()));
    let mut o = opts(&a, &b, &dir);
    o.model = None;
    o.provider = Some(a.clone());
    o.checkpoints = Some(Default::default());
    let mut s = Session::new(o);
    let cp = s.checkpoint("before switch").unwrap();
    s.set_model("b").unwrap();
    prompt(&mut s, "B").await;
    s.rewind(&cp.id, noruma_agentcore::RewindMode::FilesOnly)
        .await
        .unwrap();
    assert_eq!(s.model(), "b");
    s.rewind(&cp.id, noruma_agentcore::RewindMode::Both)
        .await
        .unwrap();
    prompt(&mut s, "default").await;
    s.set_model("b").unwrap();
    s.resume("s1").await.unwrap();
    prompt(&mut s, "default again").await;
    assert_eq!((a.calls(), b.calls()), (2, 1));
    assert!(!has_profile(&a.last()));
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn rewound_model_persists() {
    let dir = scratch();
    let (a, b) = (Arc::new(Rec::default()), Arc::new(Rec::default()));
    let mut o = opts(&a, &b, &dir);
    o.checkpoints = Some(Default::default());
    let mut s = Session::new(o);
    prompt(&mut s, "one").await;
    let cp = s.checkpoint("first").unwrap();
    s.set_model("b").unwrap();
    prompt(&mut s, "two").await;
    s.rewind(&cp.id, noruma_agentcore::RewindMode::Both)
        .await
        .unwrap();
    assert_eq!(s.model(), "a");
    s.resume("s1").await.unwrap();
    assert_eq!(s.model(), "a");
    s.close_async().await;
    std::fs::remove_dir_all(dir).unwrap();
}
#[tokio::test]
async fn explicit_compaction_follows_model_switch() {
    let dir = scratch();
    let (a, b) = (Arc::new(Rec::default()), Arc::new(Rec::default()));
    let mut o = opts(&a, &b, &dir);
    o.compaction = Some(noruma_compaction::Config {
        context_window: 40_000,
        max_output_tokens: 1_000,
        keep_recent: 1,
        ..noruma_compaction::Config::default()
    });
    let mut s = Session::new(o);
    s.set_model("b").expect("known model");
    prompt(&mut s, &"q".repeat(120_000)).await;
    prompt(&mut s, "next").await;
    // b: first prompt, handoff (rejected: no `## Goal`), the summary asked for in the conversation
    // (rejected: no heading), the standalone summary, second prompt.
    assert_eq!(
        (a.calls(), b.calls()),
        (0, 5),
        "compaction requests follow the selected model"
    );
    s.close_async().await;
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn model_prompt_follows_switch_and_resume() {
    let dir = scratch();
    let (a, b) = (Arc::new(Rec::default()), Arc::new(Rec::default()));
    let mut s = Session::new(opts(&a, &b, &dir));
    assert_eq!(s.model(), "a");
    prompt(&mut s, "one").await;
    let req = a.last();
    assert_eq!(req.system, ["host", "PROFILE-A"]);
    assert_eq!(
        req.dynamic_boundary,
        Some(2),
        "the model prompt stays in the cached prefix"
    );

    s.set_model("b").expect("known model");
    prompt(&mut s, "two").await;
    assert_eq!((a.calls(), b.calls()), (1, 1));
    let sys = b.last().system;
    assert!(sys.iter().any(|s| s == "PROFILE-B"), "{sys:?}");
    assert!(!sys.iter().any(|s| s == "PROFILE-A"), "{sys:?}");

    assert!(s.set_model("zzz").is_err());
    assert_eq!(s.model(), "b");
    s.close();

    let mut resumed = Session::new(opts(&a, &b, &dir));
    resumed.resume("s1").await.expect("resume");
    assert_eq!(resumed.model(), "b");
    prompt(&mut resumed, "three").await;
    assert_eq!((a.calls(), b.calls()), (1, 2));
    resumed.close();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn resume_on_the_same_model_keeps_injected_call_model() {
    let dir = scratch();
    let (a, b) = (Arc::new(Rec::default()), Arc::new(Rec::default()));
    let injected = Arc::new(AtomicUsize::new(0));
    let with_hook = || {
        let n = Arc::clone(&injected);
        Options {
            deps: QueryDeps {
                call_model: Some(Arc::new(move |_, _| {
                    n.fetch_add(1, Ordering::SeqCst);
                    futures::stream::iter(text_turn("hooked").into_iter().map(Ok)).boxed()
                })),
                ..QueryDeps::default()
            },
            ..opts(&a, &b, &dir)
        }
    };
    let mut s = Session::new(with_hook());
    prompt(&mut s, "one").await;
    s.close();
    let mut resumed = Session::new(with_hook());
    resumed.resume("s1").await.expect("resume");
    assert_eq!(resumed.model(), "a");
    prompt(&mut resumed, "two").await;
    assert_eq!(injected.load(Ordering::SeqCst), 2);
    assert_eq!(a.calls(), 0, "the injected call_model still wins");
    resumed.close();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn global_switch_drops_model_prompts() {
    let dir = scratch();
    let (a, b) = (Arc::new(Rec::default()), Arc::new(Rec::default()));
    let mut s = Session::new(Options {
        disable_model_prompts: true,
        ..opts(&a, &b, &dir)
    });
    prompt(&mut s, "one").await;
    let req = a.last();
    assert!(!has_profile(&req), "{:?}", req.system);
    assert_eq!(req.dynamic_boundary, Some(1));
    s.close();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn unknown_initial_model_falls_back_to_provider() {
    let dir = scratch();
    let (a, b, plain) = (
        Arc::new(Rec::default()),
        Arc::new(Rec::default()),
        Arc::new(Rec::default()),
    );
    let warnings = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&warnings);
    let mut s = Session::new(Options {
        model: Some("ghost".into()),
        provider: Some(Arc::clone(&plain) as Arc<dyn Provider>),
        on_warn: Some(Arc::new(move |w: &str| {
            seen.lock().expect("warnings lock").push(w.to_owned());
        })),
        ..opts(&a, &b, &dir)
    });
    assert_eq!(s.model(), "");
    prompt(&mut s, "one").await;
    assert_eq!((plain.calls(), a.calls(), b.calls()), (1, 0, 0));
    assert!(!has_profile(&plain.last()));
    assert!(
        warnings
            .lock()
            .expect("warnings lock")
            .iter()
            .any(|w| w.contains("unknown model \"ghost\"")),
        "{warnings:?}"
    );
    s.close();
    let _ = std::fs::remove_dir_all(&dir);
}
