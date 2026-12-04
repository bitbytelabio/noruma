//! End-to-end integration tests for host-driven Session + File Snapshot checkpointing and rewind.

use std::collections::VecDeque;
use std::path::PathBuf;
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
