//! A debate of two scripted sessions: turns, budgets, failures, and going on after a crash.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use noruma_agentcore::debate::{Debate, DebateError, DebateEvent, DebateOptions, Side, spent};
use noruma_agentcore::{Options, generate_session_id};
use noruma_harness::Event;
use noruma_llm::context::{BoxFuture, BoxStream, Ctx};
use noruma_llm::provider::{Completion, Provider};
use noruma_llm::types::{CompletionRequest, Message, StreamEvent, Usage};
use noruma_transcript::Store as TranscriptStore;
use serde_json::{Value, json};
use tokio::sync::mpsc::unbounded_channel;

/// One scripted answer of the model.
enum Say {
    Text(&'static str),
    Submit(Value),
    /// The provider breaks.
    Break,
    /// The provider never answers.
    Hang,
}

struct Script {
    lines: Mutex<VecDeque<Say>>,
    /// The messages of every request, as JSON.
    heard: Mutex<Vec<String>>,
}

impl Script {
    fn new(lines: Vec<Say>) -> Arc<Self> {
        Arc::new(Self {
            lines: Mutex::new(lines.into()),
            heard: Mutex::default(),
        })
    }

    fn heard(&self) -> Vec<String> {
        self.heard.lock().unwrap().clone()
    }
}

impl Provider for Script {
    fn stream(&self, _: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        let messages = serde_json::to_string(&req.messages).unwrap();
        self.heard.lock().unwrap().push(messages);
        let line = self.lines.lock().unwrap().pop_front();
        let mut events = Vec::new();
        match line.unwrap_or(Say::Text("done")) {
            Say::Text(text) => events.push(Ok(StreamEvent::TextDelta(text.into()))),
            Say::Submit(input) => {
                events.push(Ok(StreamEvent::ToolUseStart {
                    index: 0,
                    id: generate_session_id(),
                    name: "SubmitResult".into(),
                }));
                events.push(Ok(StreamEvent::ToolInputJson {
                    index: 0,
                    partial_json: input.to_string(),
                }));
            }
            Say::Break => {
                return futures::stream::iter([Err(noruma_llm::LlmError::message(
                    "no such model",
                ))])
                .boxed();
            }
            Say::Hang => return futures::stream::pending().boxed(),
        }
        events.push(Ok(StreamEvent::MessageDelta {
            stop_reason: Some("end_turn".into()),
            usage: Usage {
                input_tokens: 100,
                output_tokens: 10,
                cache_read_tokens: 60,
                ..Usage::default()
            },
        }));
        events.push(Ok(StreamEvent::MessageStop));
        futures::stream::iter(events).boxed()
    }

    fn complete<'a>(
        &'a self,
        _: &'a Ctx,
        _: CompletionRequest,
    ) -> BoxFuture<'a, noruma_llm::Result<Completion>> {
        Box::pin(async {
            Ok(Completion {
                message: Message::assistant_text("ok"),
                stop_reason: "end_turn".into(),
                usage: Usage::default(),
            })
        })
    }
}

struct Logs(PathBuf);

impl Logs {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!("noruma-debate-{}", generate_session_id())))
    }

    fn side(&self, name: &str, script: &Arc<Script>) -> Options {
        Options {
            provider: Some(Arc::clone(script) as Arc<dyn Provider>),
            tools: Some(Vec::new()),
            disable_background_tasks: true,
            transcript: Some(Arc::new(TranscriptStore::open(&self.0))),
            session_id: Some(name.to_owned()),
            ..Options::default()
        }
    }

    async fn open(&self, author: &Arc<Script>, critic: &Arc<Script>) -> Debate {
        self.open_with(author, critic, DebateOptions::default())
            .await
    }

    async fn open_with(
        &self,
        author: &Arc<Script>,
        critic: &Arc<Script>,
        opts: DebateOptions,
    ) -> Debate {
        let (author, critic) = (self.side("author", author), self.side("critic", critic));
        Debate::open(author, critic, opts).await.expect("open")
    }
}

impl Drop for Logs {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn number() -> Value {
    json!({"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}})
}

#[expect(clippy::unnecessary_wraps, reason = "the shape of a check")]
fn any(_: &Value) -> Result<(), String> {
    Ok(())
}

fn submit(turn: &str, n: i64) -> Say {
    Say::Submit(json!({"turn": turn, "data": {"n": n}}))
}

#[tokio::test]
async fn the_host_carries_everything_between_two_separate_sessions() {
    let logs = Logs::new();
    let author = Script::new(vec![
        submit("plan", 1),
        Say::Text("ok"),
        submit("repair", 3),
    ]);
    let critic = Script::new(vec![submit("attack", 2)]);
    let (tx, mut rx) = unbounded_channel::<DebateEvent>();
    let opts = DebateOptions {
        events: Some(tx),
        ..DebateOptions::default()
    };
    let mut debate = logs.open_with(&author, &critic, opts).await;
    let ctx = Ctx::background();

    let plan = debate
        .turn(&ctx, Side::Author, "plan", "PLAN-THE-WORK", &number(), &any)
        .await
        .unwrap();
    assert_eq!((plan.value["n"].as_i64(), plan.replayed), (Some(1), false));
    assert_eq!(
        spent(plan.usage),
        100,
        "two calls of 40 new input and 10 output"
    );
    let attack = debate
        .turn(
            &ctx,
            Side::Critic,
            "attack",
            "FACTS-OF-THE-HOST",
            &number(),
            &any,
        )
        .await
        .unwrap();
    assert_eq!(attack.value["n"], 2);
    let repair = debate
        .turn(&ctx, Side::Author, "repair", "REPAIR", &number(), &any)
        .await
        .unwrap();
    assert_eq!(repair.value["n"], 3);

    assert!(
        author
            .heard()
            .iter()
            .all(|m| !m.contains("FACTS-OF-THE-HOST"))
    );
    assert!(critic.heard().iter().all(|m| !m.contains("PLAN-THE-WORK")));
    assert!(author.heard().last().unwrap().contains("PLAN-THE-WORK"));
    debate.close().await;

    let mut ends = Vec::new();
    while let Some(e) = rx.recv().await {
        if matches!(e.event, Event::Result(_)) {
            ends.push((e.side, e.turn));
        }
    }
    let want = [
        (Side::Author, "plan"),
        (Side::Critic, "attack"),
        (Side::Author, "repair"),
    ];
    assert_eq!(ends, want.map(|(side, turn)| (side, turn.to_owned())));
}

#[tokio::test]
async fn after_a_crash_answered_turns_replay_and_the_open_one_goes_on() {
    let logs = Logs::new();
    let ctx = Ctx::background();
    {
        let author = Script::new(vec![submit("plan", 1)]);
        let critic = Script::new(vec![Say::Text("HALF-A-THOUGHT"), Say::Hang]);
        let mut debate = logs.open(&author, &critic).await;
        debate
            .turn(&ctx, Side::Author, "plan", "plan", &number(), &any)
            .await
            .unwrap();
        // The process dies while the critic is thinking: the future is dropped in mid-turn.
        let schema = number();
        let attack = debate.turn(&ctx, Side::Critic, "attack", "ATTACK", &schema, &any);
        let died = tokio::time::timeout(std::time::Duration::from_millis(500), attack).await;
        assert!(died.is_err(), "the critic was still at it");
    }

    let author = Script::new(Vec::new());
    let critic = Script::new(vec![submit("attack", 2)]);
    let mut debate = logs.open(&author, &critic).await;
    let used = spent(debate.usage(Side::Author));
    assert!(used > 0, "usage of the first run counts");
    let plan = debate
        .turn(&ctx, Side::Author, "plan", "plan", &number(), &any)
        .await
        .unwrap();
    assert!(plan.replayed && author.heard().is_empty());
    assert_eq!(plan.value, json!({"n": 1}));
    let attack = debate
        .turn(&ctx, Side::Critic, "attack", "ATTACK", &number(), &any)
        .await
        .unwrap();
    assert!(!attack.replayed);
    let first = &critic.heard()[0];
    assert!(
        first.contains("HALF-A-THOUGHT") && first.contains("You were interrupted"),
        "{first}"
    );

    // A value the host's schema of today refuses is asked for again.
    let stricter = json!({"type": "object", "required": ["n", "why"]});
    let again = debate
        .turn(&ctx, Side::Critic, "attack", "ATTACK", &stricter, &any)
        .await;
    assert!(
        matches!(&again, Err(DebateError::Malformed { reason, .. }) if reason.contains("why")),
        "{again:?}"
    );
    debate.close().await;
}

/// Runs one author turn of `lines` and returns its error, having checked that the debate is over.
async fn failing(lines: Vec<Say>, budget: Option<u64>) -> (DebateError, usize) {
    let logs = Logs::new();
    let author = Script::new(lines);
    let critic = Script::new(vec![submit("verdict", 1)]);
    let opts = DebateOptions {
        author_budget: budget,
        ..DebateOptions::default()
    };
    let mut debate = logs.open_with(&author, &critic, opts).await;
    let ctx = Ctx::background();
    let error = debate
        .turn(&ctx, Side::Author, "plan", "plan", &number(), &any)
        .await
        .expect_err("the turn has no value");
    let after = debate
        .turn(&ctx, Side::Critic, "verdict", "agree?", &number(), &any)
        .await;
    assert!(matches!(after, Err(DebateError::Over(_))), "{after:?}");
    assert!(
        critic.heard().is_empty(),
        "nobody is asked to agree any more"
    );
    debate.close().await;
    (error, author.heard().len())
}

#[tokio::test]
async fn a_side_without_a_valid_value_ends_the_debate_as_an_error() {
    let (e, calls) = failing(vec![Say::Text("I think it is fine.")], None).await;
    assert!(matches!(e, DebateError::Silent { .. }), "{e}");
    assert_eq!(calls, 4, "the prompt and three reminders");

    let wrong = || Say::Submit(json!({"turn": "plan", "data": {"n": "many"}}));
    let (e, _) = failing((0..20).map(|_| wrong()).collect(), None).await;
    assert!(
        matches!(&e, DebateError::Malformed { reason, .. } if reason.contains("integer")),
        "{e}"
    );

    let other = Say::Submit(json!({"turn": "verdict", "data": {"n": 1}}));
    let (e, _) = failing(vec![other], None).await;
    assert!(matches!(e, DebateError::Silent { .. }), "{e}");

    let blocked = Say::Submit(json!({"turn": "plan", "error": "no data"}));
    let (e, _) = failing(vec![blocked], None).await;
    assert!(
        matches!(&e, DebateError::Blocked { reason, .. } if reason == "no data"),
        "{e}"
    );

    let (e, _) = failing(vec![Say::Break], None).await;
    assert!(
        matches!(&e, DebateError::Failed { message, .. } if message.contains("no such model")),
        "{e}"
    );
}

#[tokio::test]
async fn a_side_that_spends_its_budget_ends_the_debate_as_an_error() {
    let (e, calls) = failing((0..9).map(|_| Say::Text("hm")).collect(), Some(90)).await;
    assert!(
        matches!(
            e,
            DebateError::OverBudget {
                used: 100,
                budget: 90,
                ..
            }
        ),
        "{e}"
    );
    assert_eq!(calls, 2);
}

#[tokio::test]
async fn a_cancelled_turn_is_no_agreement() {
    let logs = Logs::new();
    let author = Script::new(vec![Say::Hang]);
    let mut debate = logs.open(&author, &Script::new(Vec::new())).await;
    let (ctx, cancel) = Ctx::background().with_cancel();
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        cancel.cancel();
    });
    let e = debate
        .turn(&ctx, Side::Author, "plan", "plan", &number(), &any)
        .await
        .expect_err("cancelled");
    assert!(matches!(e, DebateError::Cancelled { .. }), "{e}");
}

#[tokio::test]
async fn a_raised_budget_lets_the_debate_go_on() {
    let logs = Logs::new();
    let opts = DebateOptions {
        critic_budget: Some(90),
        ..DebateOptions::default()
    };
    let critic = Script::new(vec![Say::Text("hm"), Say::Text("hm"), submit("verdict", 1)]);
    let mut debate = logs
        .open_with(&Script::new(Vec::new()), &critic, opts)
        .await;
    let ctx = Ctx::background();
    let attack = debate
        .turn(&ctx, Side::Critic, "attack", "attack", &number(), &any)
        .await;
    assert!(matches!(attack, Err(DebateError::OverBudget { .. })));
    debate.set_budget(Side::Author, None);
    let over = debate
        .turn(&ctx, Side::Critic, "verdict", "judge", &number(), &any)
        .await;
    assert!(matches!(over, Err(DebateError::Over(_))), "not his budget");
    debate.set_budget(Side::Critic, Some(1_000));
    let verdict = debate
        .turn(&ctx, Side::Critic, "verdict", "judge", &number(), &any)
        .await
        .unwrap();
    assert_eq!(verdict.value["n"], 1);
}

#[tokio::test]
async fn the_hosts_check_sends_a_value_back_live_and_after_a_restart() {
    let logs = Logs::new();
    let ctx = Ctx::background();
    let small = |v: &Value| match v["n"].as_i64() {
        Some(n) if n < 5 => Ok(()),
        _ => Err("n must be below five".to_owned()),
    };
    let large = || (0..8).map(|_| submit("plan", 7)).collect();
    let author = Script::new(large());
    let nobody = Script::new(Vec::new());
    let mut debate = logs.open(&author, &nobody).await;
    let e = debate
        .turn(&ctx, Side::Author, "plan", "plan", &number(), &small)
        .await
        .expect_err("never below five");
    assert!(
        matches!(&e, DebateError::Malformed { reason, .. } if reason.contains("below five")),
        "{e}"
    );
    let told = author.heard();
    assert!(told.last().unwrap().contains("n must be below five"));
    debate.close().await;

    // The refused value is in the transcript, and no reason to give the turn up for good.
    let author = Script::new(vec![submit("plan", 9), Say::Text("ok"), submit("plan", 3)]);
    let mut debate = logs.open(&author, &nobody).await;
    let plan = debate
        .turn(&ctx, Side::Author, "plan", "plan", &number(), &small)
        .await
        .unwrap();
    assert_eq!((&plan.value["n"], plan.replayed), (&json!(3), false));
    assert!(author.heard()[0].contains("cannot be used: n must be below five"));
    debate.close().await;

    let mut debate = logs.open(&nobody, &nobody).await;
    let plan = debate
        .turn(&ctx, Side::Author, "plan", "plan", &number(), &small)
        .await
        .unwrap();
    assert_eq!((&plan.value["n"], plan.replayed), (&json!(3), true));
}

#[tokio::test]
async fn both_sides_need_transcripts_of_their_own() {
    let logs = Logs::new();
    let script = Script::new(Vec::new());
    let side = || logs.side("same", &script);
    let opened = Debate::open(side(), side(), DebateOptions::default()).await;
    assert!(matches!(opened, Err(DebateError::Setup(_))));
}

#[tokio::test]
async fn a_result_repeated_by_a_compaction_stays_with_its_turn() {
    // The transcript after a compaction: the kept tail repeats the first turn's submission behind
    // the opening of the second turn.
    let logs = Logs::new();
    let author = Script::new(vec![submit("plan", 1), Say::Text("ok"), Say::Hang]);
    let mut debate = logs.open(&author, &Script::new(Vec::new())).await;
    let ctx = Ctx::background();
    debate
        .turn(&ctx, Side::Author, "plan", "plan", &number(), &any)
        .await
        .unwrap();
    let tail: Vec<Message> = debate.session(Side::Author).messages().to_vec();
    drop(debate);
    let store = TranscriptStore::open(&logs.0);
    let last = store.resume("author").await.unwrap().last_uuid;
    let writer = store.resume_writer("author", &last);
    let opening = Message::user_text("<turn key=\"repair\">\nrepair\n</turn>");
    for m in std::iter::once(&opening).chain(&tail[1..]) {
        writer.record_message(m, Usage::default());
    }
    writer.flush().await.unwrap();

    let author = Script::new(vec![submit("repair", 7)]);
    let mut debate = logs.open(&author, &Script::new(Vec::new())).await;
    let plan = debate
        .turn(&ctx, Side::Author, "plan", "plan", &number(), &any)
        .await
        .unwrap();
    assert!(plan.replayed);
    let repair = debate
        .turn(&ctx, Side::Author, "repair", "repair", &number(), &any)
        .await
        .unwrap();
    assert_eq!((repair.replayed, repair.value), (false, json!({"n": 7})));
    let asked = author.heard();
    assert!(asked[0].contains("You were interrupted"));
}
