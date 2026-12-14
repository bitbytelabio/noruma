//! The same scenarios against every backend: JSONL, SQLite and, when `NORUMA_TEST_PG_DSN` is
//! set, PostgreSQL, e.g.:
//! `NORUMA_TEST_PG_DSN='postgres://postgres:postgres@127.0.0.1:5432/noruma?sslmode=disable' cargo test -p noruma-transcript --test backends -- --nocapture`

#![cfg(feature = "sqlite")]

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::time::Duration;

use noruma_llm::boundary::{BoundaryMeta, boundary_message, is_boundary_marker};
use noruma_llm::types::{Message, Usage};
use noruma_transcript::{
    CheckpointRecord, FileSnapshotEntry, Record, RecordKind, Resumed, RewindMode, RewindRecord,
    Store, TranscriptError, generate_session_id, last_uuid, messages,
};

type Case = for<'a> fn(&'a Store) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>>;

fn temp_dir(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("ftr-backends-{tag}-{}", generate_session_id()))
}

fn usage(input: u64, output: u64) -> Usage {
    Usage {
        input_tokens: input,
        output_tokens: output,
        ..Usage::default()
    }
}

fn texts(msgs: &[Message]) -> Vec<String> {
    msgs.iter().map(Message::text).collect()
}

/// Runs `case` against each backend, each on a fresh store.
async fn on_backends(case: Case) {
    let dir = temp_dir("store");
    let jsonl = Store::open(dir.join("jsonl"));
    case(&jsonl).await;
    let sqlite = Store::open_sqlite(dir.join("t.db"))
        .await
        .expect("open sqlite");
    case(&sqlite).await;
    on_postgres(case).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "postgres")]
async fn on_postgres(case: Case) {
    use sqlx::AssertSqlSafe;
    use sqlx::postgres::PgPoolOptions;

    let Some(dsn) = std::env::var("NORUMA_TEST_PG_DSN")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
    else {
        eprintln!("skipping postgres backend (NORUMA_TEST_PG_DSN not set)");
        return;
    };
    let schema = format!(
        "noruma_transcript_test_{}_{}",
        std::process::id(),
        &generate_session_id()[..8]
    );
    let pool = PgPoolOptions::new()
        .max_connections(5)
        .connect(&dsn)
        .await
        .expect("connect postgres");
    let pg = Store::from_pg_pool(pool.clone(), &schema)
        .await
        .expect("open postgres");
    case(&pg).await;
    sqlx::query(AssertSqlSafe(format!(
        "DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"
    )))
    .execute(&pool)
    .await
    .expect("drop schema");
}

#[cfg(not(feature = "postgres"))]
async fn on_postgres(_case: Case) {}

macro_rules! backend_tests {
    ($($name:ident),* $(,)?) => {$(
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn $name() {
            on_backends(|s| Box::pin(cases::$name(s))).await;
        }
    )*};
}

backend_tests!(
    tail_resume,
    round_trip,
    resume_missing_session,
    resume_writer_continues_chain,
    sidechain,
    list_sessions,
    fork,
    import_session,
    model_resume,
);

mod cases {
    use super::*;

    pub(super) async fn tail_resume(s: &Store) {
        let sid = generate_session_id();
        let w = s.new_writer(&sid, "");
        w.record_message(&Message::user_text("old-1"), Usage::default());
        w.record_message(&Message::assistant_text("old-2"), usage(10, 5));
        w.record_ttsr_injection(&["r1".into()]);
        let meta = BoundaryMeta {
            trigger: "auto".into(),
            pre_tokens: 500,
            ..BoundaryMeta::default()
        };
        w.record_compaction(
            &meta,
            &[
                boundary_message(&meta),
                Message::user_text("summary"),
                Message::user_text("kept"),
            ],
        );
        w.record_message(&Message::assistant_text("new"), usage(3, 1));
        w.record_ttsr_injection(&["r2".into(), "r1".into()]);
        w.flush().await.expect("flush");

        let r = s.resume(&sid).await.expect("resume");
        assert!(
            is_boundary_marker(&r.messages[0]),
            "tail starts at the marker"
        );
        assert_eq!(texts(&r.messages[1..]), ["summary", "kept", "new"]);
        assert_eq!(r.usage, usage(13, 6));
        assert_eq!(r.injected_rules, ["r1", "r2"]);
        let recs = s.load(&sid, "").await.expect("load");
        assert_eq!(recs.len(), 9);
        assert_eq!(Some(r.last_uuid.as_str()), last_uuid(&recs));
    }

    pub(super) async fn round_trip(s: &Store) {
        let sid = generate_session_id();
        let w = s.new_writer(&sid, "");
        w.record_message(&Message::user_text("hi"), Usage::default());
        w.record_message(&Message::assistant_text("yo"), usage(10, 5));
        w.flush().await.expect("flush");
        let recs = s.load(&sid, "").await.expect("load");
        assert_eq!(recs.len(), 2);
        assert!(recs.iter().all(|r| r.session_id == sid));
        let (msgs, total) = messages(&recs);
        assert_eq!(texts(&msgs), ["hi", "yo"]);
        assert_eq!(total, usage(10, 5));
    }

    pub(super) async fn resume_missing_session(s: &Store) {
        let sid = generate_session_id();
        assert_eq!(s.resume(&sid).await.expect("resume"), Resumed::default());
        assert!(s.load(&sid, "").await.expect("load").is_empty());
        assert!(s.agent_ids(&sid).await.expect("agent ids").is_empty());
    }

    pub(super) async fn resume_writer_continues_chain(s: &Store) {
        let sid = generate_session_id();
        let w = s.new_writer(&sid, "");
        w.record_message(&Message::user_text("first"), Usage::default());
        w.flush().await.expect("flush");
        let r = s.resume(&sid).await.expect("resume");
        let w2 = s.resume_writer(&sid, &r.last_uuid);
        w2.record_message(&Message::user_text("second"), Usage::default());
        w2.flush().await.expect("flush");
        let recs = s.load(&sid, "").await.expect("load");
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[1].parent_uuid, recs[0].uuid);
        let r2 = s.resume(&sid).await.expect("resume");
        assert_eq!(texts(&r2.messages), ["first", "second"]);
        assert_eq!(r2.last_uuid, recs[1].uuid);
    }

    pub(super) async fn sidechain(s: &Store) {
        let sid = generate_session_id();
        let w = s.new_writer(&sid, "agent1");
        w.record_message(&Message::user_text("sub"), Usage::default());
        w.flush().await.expect("flush");
        let side = s.load(&sid, "agent1").await.expect("load");
        assert_eq!(side.len(), 1);
        assert!(side[0].is_sidechain);
        assert_eq!(side[0].agent_id, "agent1");
        assert!(s.load(&sid, "").await.expect("load").is_empty());
        assert_eq!(s.agent_ids(&sid).await.expect("agent ids"), ["agent1"]);
    }

    pub(super) async fn list_sessions(s: &Store) {
        let (a, b) = (generate_session_id(), generate_session_id());
        let wa = s.new_writer(&a, "");
        wa.record_message(&Message::user_text("hello A"), Usage::default());
        wa.record_message(&Message::assistant_text("reply"), usage(7, 2));
        wa.flush().await.expect("flush");
        tokio::time::sleep(Duration::from_millis(5)).await;
        let wb = s.new_writer(&b, "");
        wb.record_message(&Message::user_text("hello B"), Usage::default());
        wb.flush().await.expect("flush");

        let all = s.list_sessions(None).await.expect("list");
        let pos = |id: &str| all.iter().position(|i| i.session_id == id).expect("listed");
        assert!(pos(&b) < pos(&a), "newest first: {all:?}");
        let info = &all[pos(&a)];
        assert_eq!(info.preview, "hello A");
        assert_eq!(info.records, 2);
        assert_eq!(info.usage, usage(7, 2));
        assert_eq!(info.parent_session, "");
        assert!(info.created_at_ms > 0 && info.created_at_ms <= info.updated_at_ms);
        assert_eq!(s.list_sessions(Some(1)).await.expect("list").len(), 1);
        assert!(s.list_sessions(Some(0)).await.expect("list").is_empty());
    }

    pub(super) async fn fork(s: &Store) {
        let sid = generate_session_id();
        let w = s.new_writer(&sid, "");
        w.record_message(&Message::user_text("u1"), Usage::default());
        w.record_message(&Message::assistant_text("a1"), Usage::default());
        w.record_message(&Message::user_text("u2"), Usage::default());
        w.record_message(&Message::assistant_text("a2"), Usage::default());
        w.flush().await.expect("flush");
        let src = s.load(&sid, "").await.expect("load");
        let at = src[1].uuid.clone();

        let new = generate_session_id();
        assert_eq!(s.fork(&sid, Some(&at), &new).await.expect("fork"), 2);
        let r = s.resume(&new).await.expect("resume");
        assert_eq!(texts(&r.messages), ["u1", "a1"]);
        let recs = s.load(&new, "").await.expect("load");
        assert_eq!(recs.len(), 3);
        let marker = &recs[2];
        assert_eq!(marker.kind, RecordKind::Fork);
        assert_eq!(marker.parent_session, sid);
        assert_eq!(marker.parent_uuid, at);
        assert!(recs.iter().all(|r| r.session_id == new));
        let listed = s.list_sessions(None).await.expect("list");
        let info = listed
            .iter()
            .find(|i| i.session_id == new)
            .expect("fork listed");
        assert_eq!(info.parent_session, sid);

        let err = s
            .fork(&sid, Some("nope"), &generate_session_id())
            .await
            .expect_err("unknown uuid");
        assert!(matches!(err, TranscriptError::NotFound(_)), "{err:?}");
        assert!(err.to_string().contains("not found"), "{err}");
        let err = s.fork(&sid, None, &new).await.expect_err("target exists");
        assert!(matches!(err, TranscriptError::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("already exists"), "{err}");
        assert_eq!(
            s.fork(&sid, None, &generate_session_id())
                .await
                .expect("fork"),
            4
        );
    }

    pub(super) async fn import_session(s: &Store) {
        let dir = temp_dir("import-src");
        let src = Store::open(&dir);
        let sid = generate_session_id();
        let w = src.new_writer(&sid, "");
        w.record_message(&Message::user_text("main"), Usage::default());
        w.record_message(&Message::assistant_text("reply"), usage(4, 2));
        src.new_writer(&sid, "agent1")
            .record_message(&Message::user_text("side"), Usage::default());

        assert_eq!(s.import_session(&src, &sid).await.expect("import"), 3);
        for agent in ["", "agent1"] {
            assert_eq!(
                s.load(&sid, agent).await.expect("load dst"),
                src.load(&sid, agent).await.expect("load src"),
                "chain {agent:?} copied verbatim"
            );
        }
        assert_eq!(s.import_session(&src, &sid).await.expect("reimport"), 0);
        let r = s.resume(&sid).await.expect("resume");
        assert_eq!(r.usage, usage(4, 2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    pub(super) async fn model_resume(s: &Store) {
        let sid = generate_session_id();
        let w = s.new_writer(&sid, "");
        w.record_message(&Message::user_text("a"), Usage::default());
        w.record_model("opus");
        w.record_message(&Message::assistant_text("b"), Usage::default());
        w.record_model("deepseek");
        let meta = BoundaryMeta {
            trigger: "auto".into(),
            ..BoundaryMeta::default()
        };
        w.record_compaction(
            &meta,
            &[boundary_message(&meta), Message::user_text("summary")],
        );
        w.record_message(&Message::assistant_text("c"), Usage::default());
        w.flush().await.expect("flush");
        let r = s.resume(&sid).await.expect("resume");
        assert_eq!(r.model, "deepseek", "the last switch survives the boundary");
        assert_eq!(texts(&r.messages[1..]), ["summary", "c"]);

        let plain = generate_session_id();
        let w = s.new_writer(&plain, "");
        w.record_message(&Message::user_text("a"), Usage::default());
        w.flush().await.expect("flush");
        assert!(!s.resume(&plain).await.unwrap().model_recorded);
        for key in ["@model:literal", ""] {
            w.record_model(key);
            w.flush().await.unwrap();
            let r = s.resume(&plain).await.unwrap();
            assert!(r.model_recorded);
            assert_eq!(r.model, key);
        }
    }
}

/// A v1 SQLite file (no `transcript_chains.model`) gains the column on open and keeps working.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sqlite_v1_db_migrates() {
    use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};

    const V1_SCHEMA: &str = "
CREATE TABLE transcript_schema_version (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL
);
INSERT INTO transcript_schema_version (id, version) VALUES (1, 1);
CREATE TABLE transcript_chains (
    session_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    created_at_ms BIGINT NOT NULL,
    updated_at_ms BIGINT NOT NULL,
    records BIGINT NOT NULL,
    boundary_seq BIGINT NOT NULL,
    last_uuid TEXT NOT NULL,
    usage TEXT NOT NULL,
    injected_rules TEXT NOT NULL,
    preview TEXT NOT NULL,
    parent_session TEXT NOT NULL,
    PRIMARY KEY (session_id, agent_id)
);
CREATE INDEX idx_transcript_chains_recent ON transcript_chains (agent_id, updated_at_ms);
CREATE TABLE transcript_records (
    session_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    seq BIGINT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (session_id, agent_id, seq)
);
";
    let dir = temp_dir("v1");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("t.db");
    let pool = SqlitePoolOptions::new()
        .max_connections(1)
        .connect_with(
            SqliteConnectOptions::new()
                .filename(&path)
                .create_if_missing(true),
        )
        .await
        .expect("create v1 db");
    sqlx::raw_sql(V1_SCHEMA)
        .execute(&pool)
        .await
        .expect("v1 schema");
    let sid = "sv1";
    let rec = Record {
        uuid: "u1".into(),
        session_id: sid.into(),
        timestamp: "2024-01-01T00:00:00Z".into(),
        kind: RecordKind::Message,
        message: Some(Message::user_text("hi")),
        ..Record::default()
    };
    sqlx::query(
        "INSERT INTO transcript_records (session_id, agent_id, seq, payload) VALUES (?1, '', 0, ?2)",
    )
    .bind(sid)
    .bind(serde_json::to_string(&rec).expect("encode record"))
    .execute(&pool)
    .await
    .expect("insert record");
    sqlx::query(
        "INSERT INTO transcript_chains VALUES (?1, '', 1, 1, 1, -1, 'u1', ?2, '[]', 'hi', '')",
    )
    .bind(sid)
    .bind(serde_json::to_string(&Usage::default()).expect("encode usage"))
    .execute(&pool)
    .await
    .expect("insert head");

    let s = Store::open_sqlite(&path).await.expect("open migrated");
    let r = s.resume(sid).await.expect("resume v1 chain");
    assert_eq!(texts(&r.messages), ["hi"]);
    assert_eq!(r.model, "");
    let w = s.resume_writer(sid, &r.last_uuid);
    w.record_model("x");
    w.flush().await.expect("flush");
    let r = s.resume(sid).await.expect("resume");
    assert_eq!(r.model, "x");
    assert_eq!(texts(&r.messages), ["hi"]);
    let version: i64 = sqlx::query_scalar("SELECT version FROM transcript_schema_version")
        .fetch_one(&pool)
        .await
        .expect("version");
    assert_eq!(version, 3);
    let again = Store::open_sqlite(&path)
        .await
        .expect("reopen is idempotent");
    assert_eq!(again.resume(sid).await.expect("resume").model, "x");
    pool.close().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn checkpoint_and_rewind_parity() {
    on_backends(|store| {
        Box::pin(async move {
            let sid = "s-ckpt";
            let w = store.new_writer(sid, "");
            w.record_checkpoint(&CheckpointRecord {
                id: "cp1".into(),
                label: "turn 1".into(),
                index: 0,
                message_count: 0,
                model: "claude".into(),
                usage: Usage::default(),
                files: Vec::new(),
            });
            w.record_message(&Message::user_text("u1"), Usage::default());
            w.record_message(&Message::assistant_text("a1"), usage(10, 5));
            // Incremental file delta for cp1 (first entry wins per path).
            w.record_checkpoint(&CheckpointRecord {
                id: "cp1".into(),
                files: vec![
                    FileSnapshotEntry {
                        path: "/repo/a.rs".into(),
                        sha256: Some("h0".into()),
                        content_b64: Some("djA=".into()),
                        mode: Some(0o644),
                    },
                    FileSnapshotEntry {
                        path: "/repo/new.rs".into(),
                        sha256: None,
                        content_b64: None,
                        mode: None,
                    },
                ],
                ..Default::default()
            });
            w.record_checkpoint(&CheckpointRecord {
                id: "cp2".into(),
                label: "turn 2".into(),
                index: 1,
                message_count: 2,
                model: "claude".into(),
                usage: usage(10, 5),
                files: vec![FileSnapshotEntry {
                    path: "/repo/a.rs".into(),
                    sha256: Some("h1".into()),
                    content_b64: Some("djE=".into()),
                    mode: Some(0o644),
                }],
            });
            w.record_message(&Message::user_text("u2"), Usage::default());
            w.record_message(&Message::assistant_text("a2"), usage(20, 8));
            w.flush().await.expect("flush initial");

            let cps = store.checkpoints(sid).await.expect("load checkpoints");
            assert_eq!(cps.len(), 2);
            assert_eq!(cps[0].files.len(), 2);
            assert_eq!(cps[0].files[0].sha256.as_deref(), Some("h0"));

            // 1. FilesOnly rewind does NOT reset resumed messages, clears file deltas from cp2 on.
            w.record_rewind(
                &RewindRecord {
                    checkpoint_id: "cp2".into(),
                    mode: RewindMode::FilesOnly,
                    restored_files: vec!["/repo/a.rs".into()],
                    deleted_files: Vec::new(),
                    truncated_messages: 0,
                    ..Default::default()
                },
                None,
            );
            w.flush().await.expect("flush files-only rewind");
            let r1 = store.resume(sid).await.expect("resume after files-only");
            assert_eq!(texts(&r1.messages), ["u1", "a1", "u2", "a2"]);
            let cps1 = store.checkpoints(sid).await.expect("cps after files-only");
            assert_eq!(cps1.len(), 2);
            assert_eq!(cps1[0].files.len(), 2);
            assert!(cps1[1].files.is_empty());

            // 2. Both rewind resets resumed tail to the rewound snapshot and trims checkpoints.
            let snap = [Message::user_text("u1"), Message::assistant_text("a1")];
            w.record_rewind(
                &RewindRecord {
                    checkpoint_id: "cp1".into(),
                    mode: RewindMode::Both,
                    restored_files: vec!["/repo/a.rs".into()],
                    deleted_files: vec!["/repo/new.rs".into()],
                    truncated_messages: 2,
                    ..Default::default()
                },
                Some(&snap),
            );
            w.record_message(&Message::user_text("u3"), Usage::default());
            w.flush().await.expect("flush both rewind");

            let r2 = store.resume(sid).await.expect("resume after both rewind");
            assert_eq!(texts(&r2.messages), ["u1", "a1", "u3"]);
            let cps2 = store.checkpoints(sid).await.expect("cps after both rewind");
            assert_eq!(cps2.len(), 1);
            assert_eq!(cps2[0].id, "cp1");
            assert!(cps2[0].files.is_empty());
        })
    })
    .await;
}
