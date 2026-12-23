//! End-to-end integration tests for host-driven Session + File Snapshot checkpointing and rewind.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use noruma_agentcore::{AgentError, CheckpointOptions, Options, RewindMode, Session};
use noruma_llm::context::{BoxFuture, BoxStream, Ctx};
use noruma_llm::provider::{Completion, Provider};
use noruma_llm::types::{CompletionRequest, ContentBlock, Message, StreamEvent, Usage};
use noruma_permission::PermissionMode;
use noruma_tool::edit::{EditMode, EditSettings};
use noruma_transcript::{Store as TranscriptStore, generate_session_id};
use serde_json::json;
use serde_json::value::RawValue;

struct ScriptedProvider {
    turns: Mutex<VecDeque<Vec<ContentBlock>>>,
}

impl ScriptedProvider {
    fn new(turns: Vec<Vec<ContentBlock>>) -> Arc<Self> {
        Arc::new(Self {
            turns: Mutex::new(turns.into()),
        })
    }
}

impl Provider for ScriptedProvider {
    fn stream(&self, _ctx: &Ctx, _req: CompletionRequest) -> BoxStream<StreamEvent> {
        let blocks = self
            .turns
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| vec![ContentBlock::text("done")]);
        let mut events: Vec<noruma_llm::Result<StreamEvent>> = Vec::new();
        let mut tool_idx = 0usize;
        for b in blocks {
            match b {
                ContentBlock::Text { text } => events.push(Ok(StreamEvent::TextDelta(text))),
                ContentBlock::ToolUse {
                    id, name, input, ..
                } => {
                    let idx = tool_idx;
                    tool_idx += 1;
                    events.push(Ok(StreamEvent::ToolUseStart {
                        index: idx,
                        id,
                        name,
                    }));
                    let raw = input.map_or_else(|| "{}".to_owned(), |r| r.get().to_owned());
                    events.push(Ok(StreamEvent::ToolInputJson {
                        index: idx,
                        partial_json: raw,
                    }));
                }
                _ => {}
            }
        }
        events.push(Ok(StreamEvent::MessageDelta {
            stop_reason: Some("end_turn".into()),
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
                ..Usage::default()
            },
        }));
        events.push(Ok(StreamEvent::MessageStop));
        futures::stream::iter(events).boxed()
    }

    fn complete<'a>(
        &'a self,
        _ctx: &'a Ctx,
        _req: CompletionRequest,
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

fn tool_call(id: &str, name: &str, args: &serde_json::Value) -> ContentBlock {
    ContentBlock::tool_use(
        id,
        name,
        Some(RawValue::from_string(args.to_string()).unwrap()),
    )
}

fn temp_ws(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "noruma-ckpt-{tag}-{}-{}",
        std::process::id(),
        generate_session_id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[tokio::test]
async fn overflow_retries_preserve_usage_and_terminal_reason() {
    use noruma_harness::{Event, TerminalReason};
    for (enabled, retry_ok) in [(true, true), (true, false), (false, false)] {
        let ws = temp_ws("overflow");
        let mut opts = Options {
            provider: Some(ScriptedProvider::new(vec![vec![ContentBlock::text(
                "## Goal\ndigest",
            )]])),
            session_id: Some("usage".into()),
            transcript: Some(Arc::new(TranscriptStore::open(&ws))),
            compaction: Some(noruma_compaction::Config {
                context_window: if enabled { 200_000 } else { 0 },
                keep_recent: 1,
                ..Default::default()
            }),
            tools: Some(vec![]),
            disable_background_tasks: true,
            ..Default::default()
        };
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = calls.clone();
        opts.deps.call_model = Some(Arc::new(move |_, req| {
            let n = seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut stream = vec![Ok(StreamEvent::MessageStart {
                usage: Usage {
                    input_tokens: 100,
                    ..Default::default()
                },
            })];
            if n == 2 {
                assert!(req.messages.iter().any(|m| m.text().contains("digest")));
            }
            if n == 0 || (n == 2 && retry_ok) {
                stream.push(Ok(StreamEvent::TextDelta("ok".into())));
                stream.push(Ok(StreamEvent::MessageStop));
            } else {
                stream.push(Err(noruma_llm::LlmError::message(
                    "context_window_exceeded",
                )));
            }
            futures::stream::iter(stream).boxed()
        }));
        let mut s = Session::new(opts);
        drain_prompt(&mut s, &"a".repeat(2000)).await;
        let ev = s
            .prompt(&Ctx::background(), "next")
            .await
            .filter_map(|e| futures::future::ready(matches!(e, Event::Result(_)).then_some(e)))
            .next()
            .await
            .unwrap();
        let expected = if !enabled {
            TerminalReason::ModelError
        } else if retry_ok {
            TerminalReason::Completed
        } else {
            TerminalReason::PromptTooLong
        };
        assert!(matches!(ev, Event::Result(t) if t.reason==expected));
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            if enabled { 3 } else { 2 }
        );
        let usage = s.usage();
        assert_eq!(usage.input_tokens, if enabled { 310 } else { 200 });
        assert_eq!(usage.output_tokens, if enabled { 5 } else { 0 });
        s.resume("usage").await.unwrap();
        assert_eq!(s.usage(), usage);
        s.close_async().await;
        std::fs::remove_dir_all(ws).unwrap();
    }
}

#[tokio::test]
async fn drop_after_successful_write_retains_undo() {
    for existing in [true, false] {
        let ws = temp_ws("drop-write");
        let path = ws.join("file.txt");
        if existing {
            std::fs::write(&path, b"original").unwrap();
        }
        let mut s = Session::new(Options {
            provider: Some(ScriptedProvider::new(vec![vec![tool_call(
                "w",
                "Write",
                &json!({"file_path":"file.txt","content":"replacement"}),
            )]])),
            session_id: Some("drop".into()),
            transcript: Some(Arc::new(TranscriptStore::open(ws.join("log")))),
            working_dir: Some(ws.clone()),
            permission_mode: PermissionMode::BypassPermissions,
            checkpoints: Some(Default::default()),
            disable_background_tasks: true,
            ..Default::default()
        });
        {
            let mut stream = s.prompt(&Ctx::background(), "write").await;
            loop {
                if let noruma_harness::Event::ToolResult(ContentBlock::ToolResult {
                    is_error: false,
                    ..
                }) = stream.next().await.unwrap()
                {
                    break;
                }
            }
        }
        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        s.resume("drop").await.unwrap();
        let id = s.checkpoints()[0].id.clone();
        s.rewind(&id, RewindMode::Both).await.unwrap();
        if existing {
            assert_eq!(std::fs::read(path).unwrap(), b"original");
        } else {
            assert!(!path.exists());
        }
        s.close_async().await;
        std::fs::remove_dir_all(ws).unwrap();
    }
}

#[tokio::test]
async fn rewind_directory_and_retry() {
    for (obstruct, child) in [(true, "item"), (false, "item"), (false, "deep/item")] {
        let ws = temp_ws("directory");
        let file = ws.join("notes");
        std::fs::write(&file, "original\n").unwrap();
        let opts = Options {
            provider: Some(ScriptedProvider::new(vec![vec![tool_call(
                "p",
                "apply_patch",
                &json!({"input":format!("*** Begin Patch\n*** Delete File: notes\n*** Add File: notes/{child}\n+new\n*** End Patch")}),
            )]])),
            working_dir: Some(ws.clone()),
            permission_mode: PermissionMode::BypassPermissions,
            edit: EditSettings {
                mode: EditMode::ApplyPatch,
                ..Default::default()
            },
            transcript: Some(Arc::new(TranscriptStore::open(ws.join("log")))),
            session_id: Some("directory".into()),
            checkpoints: Some(Default::default()),
            disable_background_tasks: true,
            ..Default::default()
        };
        let mut s = Session::new(opts);
        drain_prompt(&mut s, "change").await;
        assert_eq!(std::fs::read(file.join(child)).unwrap(), b"new\n");
        let id = s.checkpoints()[0].id.clone();
        if obstruct {
            std::fs::write(file.join("other"), "keep").unwrap();
            let r = s.rewind(&id, RewindMode::Both).await.unwrap();
            assert_eq!(r.skipped_files[0].0, file);
            s.resume("directory").await.unwrap();
            std::fs::remove_file(file.join("other")).unwrap();
        }
        let r = s.rewind(&id, RewindMode::Both).await.unwrap();
        assert!(r.skipped_files.is_empty());
        assert_eq!(std::fs::read(file).unwrap(), b"original\n");
        s.close_async().await;
        std::fs::remove_dir_all(ws).unwrap();
    }
}
async fn drain_prompt(s: &mut Session, p: &str) {
    let mut stream = s.prompt(&Ctx::background(), p).await;
    while stream.next().await.is_some() {}
}
#[tokio::test]
async fn rewind_chat_preserves_files() {
    for resume in [false, true] {
        let ws = temp_ws("chat");
        std::fs::write(ws.join("x"), "v0").unwrap();
        let mut s = Session::new(Options {
            provider: Some(ScriptedProvider::new(vec![
                vec![ContentBlock::text("ok")],
                vec![tool_call(
                    "w",
                    "Write",
                    &json!({"file_path":"x","content":"v1"}),
                )],
            ])),
            working_dir: Some(ws.clone()),
            permission_mode: PermissionMode::BypassPermissions,
            transcript: Some(Arc::new(TranscriptStore::open(ws.join("log")))),
            session_id: Some("chat".into()),
            checkpoints: Some(Default::default()),
            disable_background_tasks: true,
            ..Default::default()
        });
        drain_prompt(&mut s, "a").await;
        drain_prompt(&mut s, "b").await;
        let id = s.checkpoints()[0].id.clone();
        s.rewind(&id, RewindMode::ConversationOnly).await.unwrap();
        assert_eq!(std::fs::read(ws.join("x")).unwrap(), b"v1");
        if resume {
            s.resume("chat").await.unwrap();
        }
        s.rewind(&id, RewindMode::FilesOnly).await.unwrap();
        assert_eq!(std::fs::read(ws.join("x")).unwrap(), b"v0");
        s.close_async().await;
        std::fs::remove_dir_all(ws).unwrap();
    }
}
/// Counts its resets.
#[derive(Default)]
struct ResetSpy(AtomicUsize);

impl noruma_harness::Compactor for ResetSpy {
    fn reset(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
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

#[tokio::test]
async fn a_conversation_rewind_resets_the_compactor() {
    for (mode, resets) in [
        (RewindMode::FilesOnly, 0),
        (RewindMode::ConversationOnly, 1),
        (RewindMode::Both, 1),
    ] {
        let spy = Arc::new(ResetSpy::default());
        let mut s = Session::new(Options {
            provider: Some(ScriptedProvider::new(Vec::new())),
            tools: Some(Vec::new()),
            compactor: Some(Arc::clone(&spy) as _),
            checkpoints: Some(Default::default()),
            disable_background_tasks: true,
            ..Default::default()
        });
        drain_prompt(&mut s, "a").await;
        let id = s.checkpoints()[0].id.clone();
        s.rewind(&id, mode).await.unwrap();
        assert_eq!(spy.0.load(Ordering::SeqCst), resets, "{mode:?}");
        s.close_async().await;
    }
}

#[tokio::test]
async fn large_delta_roundtrip() {
    let ws = temp_ws("large");
    let store = Arc::new(TranscriptStore::open(ws.join("log")));
    let mut writes = Vec::new();
    for i in 0..5u8 {
        let name = format!("file{i}");
        std::fs::write(ws.join(&name), vec![b'a' + i; 10 * 1024 * 1024]).unwrap();
        writes.push(tool_call(
            &format!("w{i}"),
            "Write",
            &json!({"file_path":name,"content":"v1"}),
        ));
    }
    let mut s = Session::new(Options {
        provider: Some(ScriptedProvider::new(vec![writes])),
        working_dir: Some(ws.clone()),
        permission_mode: PermissionMode::BypassPermissions,
        transcript: Some(store.clone()),
        session_id: Some("large".into()),
        checkpoints: Some(Default::default()),
        disable_background_tasks: true,
        ..Default::default()
    });
    drain_prompt(&mut s, "write").await;
    s.resume("large").await.unwrap();
    assert_eq!(store.list_sessions(None).await.unwrap().len(), 1);
    let cp = &s.checkpoints()[0];
    assert_eq!(cp.touched_files.len(), 5);
    let r = s.rewind(&cp.id, RewindMode::Both).await.unwrap();
    assert_eq!(r.restored_files.len(), 5);
    for i in 0..5u8 {
        let data = std::fs::read(ws.join(format!("file{i}"))).unwrap();
        assert!(data.len() == 10 * 1024 * 1024 && data.iter().all(|&b| b == b'a' + i));
    }
    s.close_async().await;
    std::fs::remove_dir_all(ws).unwrap();
}
#[tokio::test]
async fn evicted_before_rewind_stays_evicted() {
    let ws = temp_ws("cap");
    let mut s = Session::new(Options {
        session_id: Some("cap".into()),
        transcript: Some(Arc::new(TranscriptStore::open(ws.join("log")))),
        checkpoints: Some(CheckpointOptions {
            max_checkpoints: Some(2),
            ..Default::default()
        }),
        ..Default::default()
    });
    s.checkpoint("A").unwrap();
    let b = s.checkpoint("B").unwrap();
    s.checkpoint("C").unwrap();
    s.rewind(&b.id, RewindMode::ConversationOnly).await.unwrap();
    s.resume("cap").await.unwrap();
    let cps = s.checkpoints();
    assert_eq!(cps.len(), 1);
    assert_eq!(cps[0].id, b.id);
    s.close_async().await;
    std::fs::remove_dir_all(ws).unwrap();
}
#[tokio::test]
async fn file_recovery_survives_transcript_failure() {
    let ws = temp_ws("failedlog");
    let file = ws.join("x");
    std::fs::write(&file, "v0").unwrap();
    let mut s = Session::new(Options {
        working_dir: Some(ws.clone()),
        permission_mode: PermissionMode::BypassPermissions,
        provider: Some(ScriptedProvider::new(vec![vec![tool_call(
            "w",
            "Write",
            &json!({"file_path":"x","content":"v1"}),
        )]])),
        transcript: Some(Arc::new(TranscriptStore::open(&file))),
        checkpoints: Some(Default::default()),
        ..Default::default()
    });
    drain_prompt(&mut s, "update").await;
    assert_eq!(std::fs::read(&file).unwrap(), b"v1");
    let cp = s.checkpoints()[0].id.clone();
    s.rewind(&cp, RewindMode::FilesOnly).await.unwrap();
    assert_eq!(std::fs::read(file).unwrap(), b"v0");
    s.close_async().await;
    std::fs::remove_dir_all(ws).unwrap();
}
#[tokio::test]
async fn reset_cap_and_usage() {
    for sql in [false, true] {
        let ws = temp_ws("reset");
        let store = if sql {
            TranscriptStore::open_sqlite(ws.join("db")).await.unwrap()
        } else {
            TranscriptStore::open(ws.join("log"))
        };
        let mut s = Session::new(Options {
            provider: Some(ScriptedProvider::new(vec![])),
            transcript: Some(Arc::new(store)),
            session_id: Some("reset".into()),
            checkpoints: Some(CheckpointOptions {
                max_checkpoints: Some(1),
                ..Default::default()
            }),
            disable_background_tasks: true,
            ..Default::default()
        });
        drain_prompt(&mut s, "A").await;
        s.reset();
        drain_prompt(&mut s, "B").await;
        s.resume("reset").await.unwrap();
        assert_eq!(s.messages()[0].text(), "B");
        assert_eq!(s.usage().input_tokens, 10);
        drain_prompt(&mut s, "C").await;
        let last = s.checkpoints();
        assert_eq!(last.len(), 1);
        assert_eq!(last[0].usage.input_tokens, 10);
        assert_eq!(s.usage().input_tokens, 20);
        s.resume("reset").await.unwrap();
        assert_eq!(s.usage().input_tokens, 20);
        assert_eq!(s.checkpoints().len(), 1);
        assert_eq!(s.checkpoints()[0].id, last[0].id);
        s.close_async().await;
        std::fs::remove_dir_all(ws).unwrap();
    }
}
#[tokio::test]
async fn compacted_checkpoint_and_memory() {
    use noruma_agentcore::{BuiltinCompactor, MemoryOptions};
    use noruma_compaction::{Compactor, Config, compaction::summarizer};
    use noruma_memory::*;
    #[derive(Default)]
    struct Spy(Mutex<Vec<Vec<Message>>>);
    impl MemoryBackend for Spy {
        fn kind(&self) -> &'static str {
            "spy"
        }
        fn before_agent_start<'a>(
            &'a self,
            _: &'a Ctx,
            _: &'a [Message],
            _: &'a str,
            _: bool,
        ) -> BoxFuture<'a, Result<Option<String>>> {
            Box::pin(async { Ok(None) })
        }
        fn on_turn_complete<'a>(
            &'a self,
            _: &'a Ctx,
            msgs: Vec<Message>,
        ) -> BoxFuture<'a, Result<()>> {
            self.0.lock().unwrap().push(msgs);
            Box::pin(async { Ok(()) })
        }
        fn save_learned_lesson<'a>(
            &'a self,
            _: &'a Ctx,
            _: LearnedLessonRequest,
        ) -> BoxFuture<'a, Result<LearnedLessonOutcome>> {
            unreachable!()
        }
    }
    for resume in [true, false] {
        let ws = temp_ws("compact");
        let spy = Arc::new(Spy::default());
        let sum = summarizer(|_, _| Box::pin(async { Ok("SUMMARY".into()) }));
        let mut s = Session::new(Options {
            tools: Some(vec![]),
            provider: Some(ScriptedProvider::new(
                (1..=4)
                    .map(|n| vec![ContentBlock::text(format!("a{n}"))])
                    .collect(),
            )),
            memory: Some(MemoryOptions {
                backend: Some(spy.clone()),
                ..Default::default()
            }),
            compactor: Some(Arc::new(BuiltinCompactor::new(Compactor::new(
                Config {
                    context_window: 16000,
                    max_output_tokens: 1000,
                    keep_recent: 3,
                    ..Config::default()
                },
                Some(sum),
            )))),
            transcript: Some(Arc::new(TranscriptStore::open(ws.join("log")))),
            session_id: Some("compact".into()),
            checkpoints: Some(Default::default()),
            disable_background_tasks: true,
            ..Default::default()
        });
        for p in [&"u1".repeat(500)[..], "u2", "u3"] {
            drain_prompt(&mut s, p).await;
        }
        let before = s.messages().to_vec();
        let cp = s.checkpoint("before").unwrap();
        let u4 = "u4".repeat(50000);
        drain_prompt(&mut s, &u4).await;
        s.flush_background().await;
        assert!(
            s.messages()
                .iter()
                .any(noruma_llm::boundary::is_boundary_marker)
        );
        let delta = spy.0.lock().unwrap().last().unwrap().clone();
        assert_eq!(delta.len(), 2);
        assert_eq!(delta[0].text(), u4);
        assert_eq!(delta[1].text(), "a4");
        if resume {
            s.resume("compact").await.unwrap();
        }
        s.rewind(&cp.id, RewindMode::ConversationOnly)
            .await
            .unwrap();
        assert_eq!(s.messages(), before);
        s.close_async().await;
        std::fs::remove_dir_all(ws).unwrap();
    }
}
#[tokio::test]
async fn checkpoint_and_rewind_modes_restore_files_and_conversation() {
    let ws = temp_ws("modes");
    let foo = ws.join("foo.txt");
    let bar = ws.join("bar.txt");
    std::fs::write(&foo, "v0\n").unwrap();

    // Turn 1: Edit foo.txt v0 -> v1, then Edit again v1 -> v2 (first-write-wins must keep v0!),
    //         and Write new file bar.txt.
    // Turn 2: Edit foo.txt v2 -> v3.
    let provider = ScriptedProvider::new(vec![
        vec![
            tool_call(
                "e1",
                "Edit",
                &json!({"file_path": "foo.txt", "old_string": "v0", "new_string": "v1"}),
            ),
            tool_call(
                "e2",
                "Edit",
                &json!({"file_path": "foo.txt", "old_string": "v1", "new_string": "v2"}),
            ),
            tool_call(
                "w1",
                "Write",
                &json!({"file_path": "bar.txt", "content": "created\n"}),
            ),
        ],
        vec![ContentBlock::text("turn 1 done")],
        vec![tool_call(
            "e3",
            "Edit",
            &json!({"file_path": "foo.txt", "old_string": "v2", "new_string": "v3"}),
        )],
        vec![ContentBlock::text("turn 2 done")],
    ]);

    let mut session = Session::new(Options {
        provider: Some(provider),
        working_dir: Some(ws.clone()),
        permission_mode: PermissionMode::BypassPermissions,
        edit: EditSettings {
            mode: EditMode::Replace,
            model_variants: Default::default(),
            ..EditSettings::default()
        },
        checkpoints: Some(CheckpointOptions::default()),
        disable_background_tasks: true,
        ..Default::default()
    });

    {
        let mut ev = session.prompt(&Ctx::background(), "first edit").await;
        while ev.next().await.is_some() {}
    }
    assert_eq!(std::fs::read_to_string(&foo).unwrap(), "v2\n");
    assert_eq!(std::fs::read_to_string(&bar).unwrap(), "created\n");
    let msg_len_after_t1 = session.messages().len();

    {
        let mut ev = session.prompt(&Ctx::background(), "second edit").await;
        while ev.next().await.is_some() {}
    }
    assert_eq!(std::fs::read_to_string(&foo).unwrap(), "v3\n");
    let msg_len_after_t2 = session.messages().len();
    assert!(msg_len_after_t2 > msg_len_after_t1);

    let cps = session.checkpoints();
    assert_eq!(cps.len(), 2);
    assert_eq!(cps[0].label, "first edit");
    assert_eq!(cps[1].label, "second edit");

    // 1. FilesOnly rewind to cp[1]: restores foo.txt back to v2, keeps bar.txt and all messages.
    let rep1 = session
        .rewind(&cps[1].id, RewindMode::FilesOnly)
        .await
        .unwrap();
    assert_eq!(rep1.truncated_messages, 0);
    assert_eq!(rep1.restored_files, vec![foo.clone()]);
    assert!(rep1.deleted_files.is_empty());
    assert_eq!(std::fs::read_to_string(&foo).unwrap(), "v2\n");
    assert!(bar.exists());
    assert_eq!(session.messages().len(), msg_len_after_t2);

    // 2. ConversationOnly rewind to cp[1]: truncates Turn 2 messages, leaves disk untouched.
    let rep2 = session
        .rewind(&cps[1].id, RewindMode::ConversationOnly)
        .await
        .unwrap();
    assert!(rep2.truncated_messages > 0);
    assert!(rep2.restored_files.is_empty());
    assert_eq!(session.messages().len(), msg_len_after_t1);
    assert_eq!(std::fs::read_to_string(&foo).unwrap(), "v2\n");

    // 3. Both rewind to cp[0]: restores foo.txt to v0, deletes newly created bar.txt, clears messages.
    let rep3 = session.rewind(&cps[0].id, RewindMode::Both).await.unwrap();
    assert_eq!(session.messages().len(), 0);
    assert_eq!(rep3.restored_files, vec![foo.clone()]);
    assert_eq!(rep3.deleted_files, vec![bar.clone()]);
    assert_eq!(std::fs::read_to_string(&foo).unwrap(), "v0\n");
    assert!(!bar.exists());

    session.close();
    let _ = std::fs::remove_dir_all(&ws);
}

#[tokio::test]
async fn checkpoint_persists_across_resume_and_rewinds_jsonl_and_sqlite() {
    for use_sqlite in [false, true] {
        let ws = temp_ws(if use_sqlite { "sqlite" } else { "jsonl" });
        let target = ws.join("app.rs");
        std::fs::write(&target, "fn main() { println!(\"v0\"); }\n").unwrap();
        let blobs = ws.join(".blobs");
        let store = if use_sqlite {
            Arc::new(
                TranscriptStore::open_sqlite(ws.join("transcript.db"))
                    .await
                    .unwrap(),
            )
        } else {
            Arc::new(TranscriptStore::open(ws.join("transcripts")))
        };

        let p1 = ScriptedProvider::new(vec![
            vec![tool_call(
                "w1",
                "Write",
                &json!({"file_path": "app.rs", "content": "fn main() { println!(\"v1\"); }\n"}),
            )],
            vec![ContentBlock::text("updated to v1")],
        ]);
        let mut s1 = Session::new(Options {
            provider: Some(p1),
            working_dir: Some(ws.clone()),
            permission_mode: PermissionMode::BypassPermissions,
            transcript: Some(Arc::clone(&store)),
            session_id: Some("sess-resume-ckpt".into()),
            checkpoints: Some(CheckpointOptions {
                blob_dir: use_sqlite.then(|| blobs.clone()),
                ..Default::default()
            }),
            disable_background_tasks: true,
            ..Default::default()
        });
        {
            let mut ev = s1.prompt(&Ctx::background(), "change main").await;
            while ev.next().await.is_some() {}
        }
        let cp_id = s1.checkpoints()[0].id.clone();
        s1.close_async().await;
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "fn main() { println!(\"v1\"); }\n"
        );

        // Fresh session resumes the transcript and rewinds both conversation and app.rs to v0.
        let mut s2 = Session::new(Options {
            working_dir: Some(ws.clone()),
            permission_mode: PermissionMode::BypassPermissions,
            transcript: Some(Arc::clone(&store)),
            checkpoints: Some(CheckpointOptions {
                blob_dir: use_sqlite.then(|| blobs.clone()),
                ..Default::default()
            }),
            disable_background_tasks: true,
            ..Default::default()
        });
        s2.resume("sess-resume-ckpt").await.unwrap();
        assert_eq!(s2.checkpoints().len(), 1);
        assert_eq!(s2.checkpoints()[0].id, cp_id);

        let report = s2.rewind(&cp_id, RewindMode::Both).await.unwrap();
        assert_eq!(report.restored_files, vec![target.clone()]);
        assert_eq!(s2.messages().len(), 0);
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "fn main() { println!(\"v0\"); }\n"
        );

        // Resuming a third session sees the rewound (empty) conversation!
        let mut s3 = Session::new(Options {
            transcript: Some(Arc::clone(&store)),
            checkpoints: Some(CheckpointOptions::default()),
            disable_background_tasks: true,
            ..Default::default()
        });
        s3.resume("sess-resume-ckpt").await.unwrap();
        assert!(s3.messages().is_empty());

        s2.close();
        s3.close();
        let _ = std::fs::remove_dir_all(&ws);
    }
}

#[tokio::test]
async fn checkpoint_errors_when_disabled_or_unknown() {
    let mut disabled = Session::new(Options {
        disable_background_tasks: true,
        ..Default::default()
    });
    assert!(matches!(
        disabled.checkpoint("x"),
        Err(AgentError::CheckpointsDisabled)
    ));
    assert!(matches!(
        disabled.rewind("cp_0", RewindMode::Both).await,
        Err(AgentError::CheckpointsDisabled)
    ));

    let mut enabled = Session::new(Options {
        checkpoints: Some(CheckpointOptions {
            auto_checkpoint: false,
            ..Default::default()
        }),
        disable_background_tasks: true,
        ..Default::default()
    });
    let cp = enabled.checkpoint("manual").unwrap();
    assert_eq!(cp.label, "manual");
    assert!(matches!(
        enabled.rewind("missing", RewindMode::Both).await,
        Err(AgentError::CheckpointNotFound(_))
    ));
}
