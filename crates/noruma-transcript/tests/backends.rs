//! The same scenarios against every backend: JSONL, SQLite and, when `NORUMA_TEST_PG_DSN` is
//! set, PostgreSQL, e.g.:
//! `NORUMA_TEST_PG_DSN='postgres://postgres:postgres@127.0.0.1:5432/noruma?sslmode=disable' cargo test -p noruma-transcript --test backends -- --nocapture`

#![cfg(feature = "sqlite")]

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use noruma_llm::boundary::{BoundaryMeta, boundary_message, is_boundary_marker};
use noruma_llm::types::{Message, ROLE_ASSISTANT, Usage, text_block, user_text};
use noruma_transcript::{
    Resumed, Store, TYPE_FORK, last_uuid, messages, new_session_id, new_store,
};

type Case = for<'a> fn(&'a Arc<Store>) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>>;

fn temp_dir(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("ftr-backends-{tag}-{}", new_session_id()))
}

fn assistant(text: &str) -> Message {
    Message::new(ROLE_ASSISTANT, vec![text_block(text)])
}

fn usage(input: i64, output: i64) -> Usage {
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
    let jsonl = new_store(dir.join("jsonl"));
    case(&jsonl).await;
    let sqlite = Arc::new(
        Store::open_sqlite(dir.join("t.db"))
            .await
            .expect("open sqlite"),
    );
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
        &new_session_id()[..8]
    );
    let pool = PgPoolOptions::new()
        .max_connections(5)
        .connect(&dsn)
        .await
        .expect("connect postgres");
    let pg = Arc::new(
        Store::from_pg_pool(pool.clone(), &schema)
            .await
            .expect("open postgres"),
    );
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
);

mod cases {
    use super::*;

    pub(super) async fn tail_resume(s: &Arc<Store>) {
        let sid = new_session_id();
        let w = s.new_writer(&sid, "");
        w.record_message(&user_text("old-1"), Usage::default());
        w.record_message(&assistant("old-2"), usage(10, 5));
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
                user_text("summary"),
                user_text("kept"),
            ],
        );
        w.record_message(&assistant("new"), usage(3, 1));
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
        assert_eq!(r.last_uuid, last_uuid(&recs));
    }

    pub(super) async fn round_trip(s: &Arc<Store>) {
        let sid = new_session_id();
        let w = s.new_writer(&sid, "");
        w.record_message(&user_text("hi"), Usage::default());
        w.record_message(&assistant("yo"), usage(10, 5));
        w.flush().await.expect("flush");
        let recs = s.load(&sid, "").await.expect("load");
        assert_eq!(recs.len(), 2);
        assert!(recs.iter().all(|r| r.session_id == sid));
        let (msgs, total) = messages(&recs);
        assert_eq!(texts(&msgs), ["hi", "yo"]);
        assert_eq!(total, usage(10, 5));
    }

    pub(super) async fn resume_missing_session(s: &Arc<Store>) {
        let sid = new_session_id();
        assert_eq!(s.resume(&sid).await.expect("resume"), Resumed::default());
        assert!(s.load(&sid, "").await.expect("load").is_empty());
        assert!(s.agent_ids(&sid).await.expect("agent ids").is_empty());
    }

    pub(super) async fn resume_writer_continues_chain(s: &Arc<Store>) {
        let sid = new_session_id();
        let w = s.new_writer(&sid, "");
        w.record_message(&user_text("first"), Usage::default());
        w.flush().await.expect("flush");
        let r = s.resume(&sid).await.expect("resume");
        let w2 = s.resume_writer(&sid, &r.last_uuid);
        w2.record_message(&user_text("second"), Usage::default());
        w2.flush().await.expect("flush");
        let recs = s.load(&sid, "").await.expect("load");
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[1].parent_uuid, recs[0].uuid);
        let r2 = s.resume(&sid).await.expect("resume");
        assert_eq!(texts(&r2.messages), ["first", "second"]);
        assert_eq!(r2.last_uuid, recs[1].uuid);
    }

    pub(super) async fn sidechain(s: &Arc<Store>) {
        let sid = new_session_id();
        let w = s.new_writer(&sid, "agent1");
        w.record_message(&user_text("sub"), Usage::default());
        w.flush().await.expect("flush");
        let side = s.load(&sid, "agent1").await.expect("load");
        assert_eq!(side.len(), 1);
        assert!(side[0].is_sidechain);
        assert_eq!(side[0].agent_id, "agent1");
        assert!(s.load(&sid, "").await.expect("load").is_empty());
        assert_eq!(s.agent_ids(&sid).await.expect("agent ids"), ["agent1"]);
    }

    pub(super) async fn list_sessions(s: &Arc<Store>) {
        let (a, b) = (new_session_id(), new_session_id());
        let wa = s.new_writer(&a, "");
        wa.record_message(&user_text("hello A"), Usage::default());
        wa.record_message(&assistant("reply"), usage(7, 2));
        wa.flush().await.expect("flush");
        tokio::time::sleep(Duration::from_millis(5)).await;
        let wb = s.new_writer(&b, "");
        wb.record_message(&user_text("hello B"), Usage::default());
        wb.flush().await.expect("flush");

        let all = s.list_sessions(0).await.expect("list");
        let pos = |id: &str| all.iter().position(|i| i.session_id == id).expect("listed");
        assert!(pos(&b) < pos(&a), "newest first: {all:?}");
        let info = &all[pos(&a)];
        assert_eq!(info.preview, "hello A");
        assert_eq!(info.records, 2);
        assert_eq!(info.usage, usage(7, 2));
        assert_eq!(info.parent_session, "");
        assert!(info.created_at_ms > 0 && info.created_at_ms <= info.updated_at_ms);
        assert_eq!(s.list_sessions(1).await.expect("list").len(), 1);
    }

    pub(super) async fn fork(s: &Arc<Store>) {
        let sid = new_session_id();
        let w = s.new_writer(&sid, "");
        w.record_message(&user_text("u1"), Usage::default());
        w.record_message(&assistant("a1"), Usage::default());
        w.record_message(&user_text("u2"), Usage::default());
        w.record_message(&assistant("a2"), Usage::default());
        w.flush().await.expect("flush");
        let src = s.load(&sid, "").await.expect("load");
        let at = src[1].uuid.clone();

        let new = new_session_id();
        assert_eq!(s.fork(&sid, Some(&at), &new).await.expect("fork"), 2);
        let r = s.resume(&new).await.expect("resume");
        assert_eq!(texts(&r.messages), ["u1", "a1"]);
        let recs = s.load(&new, "").await.expect("load");
        assert_eq!(recs.len(), 3);
        let marker = &recs[2];
        assert_eq!(marker.r#type, TYPE_FORK);
        assert_eq!(marker.parent_session, sid);
        assert_eq!(marker.parent_uuid, at);
        assert!(recs.iter().all(|r| r.session_id == new));
        let listed = s.list_sessions(0).await.expect("list");
        let info = listed
            .iter()
            .find(|i| i.session_id == new)
            .expect("fork listed");
        assert_eq!(info.parent_session, sid);

        let err = s
            .fork(&sid, Some("nope"), &new_session_id())
            .await
            .expect_err("unknown uuid");
        assert!(err.to_string().contains("not found"), "{err}");
        let err = s.fork(&sid, None, &new).await.expect_err("target exists");
        assert!(err.to_string().contains("already exists"), "{err}");
        assert_eq!(
            s.fork(&sid, None, &new_session_id()).await.expect("fork"),
            4
        );
    }

    pub(super) async fn import_session(s: &Arc<Store>) {
        let dir = temp_dir("import-src");
        let src = new_store(&dir);
        let sid = new_session_id();
        let w = src.new_writer(&sid, "");
        w.record_message(&user_text("main"), Usage::default());
        w.record_message(&assistant("reply"), usage(4, 2));
        src.new_writer(&sid, "agent1")
            .record_message(&user_text("side"), Usage::default());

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
}
