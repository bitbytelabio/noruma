//! Norma's `transcript_test.go`, through the public API (the recorded cases replay the same
//! scenarios through the shim).

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use noruma_llm::boundary::BoundaryMeta;
use noruma_llm::context::Ctx;
use noruma_llm::types::{Message, ROLE_ASSISTANT, ROLE_USER, Usage, text_block, user_text};
use noruma_transcript::{
    self, JsonlStore, Record, Store, last_uuid, messages, new_agent_id, new_session_id, new_store,
    session_id_from, with_session_id,
};

struct TempStore {
    store: Arc<Store>,
    dir: PathBuf,
}

impl Drop for TempStore {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn temp_store() -> TempStore {
    let dir = std::env::temp_dir().join(format!("ftr-test-{}", new_session_id()));
    TempStore {
        store: new_store(&dir),
        dir,
    }
}

#[tokio::test]
async fn record_and_load_round_trip() {
    let t = temp_store();
    let s = &t.store;
    let w = s.new_writer("sess", "");
    w.record_message(&user_text("hi"), Usage::default());
    let yo = Message::new(ROLE_ASSISTANT, vec![text_block("yo")]);
    let usage = Usage {
        input_tokens: 10,
        output_tokens: 5,
        ..Usage::default()
    };
    w.record_message(&yo, usage);
    assert!(w.err().is_none());
    let recs = s.load("sess", "").await.expect("load");
    assert_eq!(recs.len(), 2);
    let (msgs, total) = messages(&recs);
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0].text(), "hi");
    assert_eq!(msgs[1].text(), "yo");
    assert_eq!(total, usage);
}

#[tokio::test]
async fn boundary_record_skipped_in_reconstruction() {
    let t = temp_store();
    let s = &t.store;
    let w = s.new_writer("sess", "");
    w.record_message(&user_text("before"), Usage::default());
    w.record_compaction(
        &BoundaryMeta {
            trigger: "auto".into(),
            pre_tokens: 1234,
            messages_summarized: 3,
            ..BoundaryMeta::default()
        },
        &[user_text("after")],
    );
    let recs = s.load("sess", "").await.expect("load");
    assert_eq!(recs.len(), 3);
    let b: Vec<&Record> = recs
        .iter()
        .filter(|r| r.r#type == noruma_transcript::TYPE_BOUNDARY)
        .collect();
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].boundary.as_ref().map(|m| m.pre_tokens), Some(1234));
    let (msgs, _) = messages(&recs);
    let texts: Vec<String> = msgs.iter().map(Message::text).collect();
    assert_eq!(texts, ["before", "after"]);
}

#[tokio::test]
async fn parent_chain_and_last_uuid() {
    let t = temp_store();
    let s = &t.store;
    let w = s.new_writer("sess", "");
    w.record_message(&user_text("a"), Usage::default());
    w.record_message(&user_text("b"), Usage::default());
    let recs = s.load("sess", "").await.expect("load");
    assert_eq!(recs[0].parent_uuid, "");
    assert_eq!(recs[1].parent_uuid, recs[0].uuid);
    assert_eq!(last_uuid(&recs), recs[1].uuid);
    assert_eq!(last_uuid(&[]), "");
}

#[tokio::test]
async fn resume_writer_continues_chain() {
    let t = temp_store();
    let s = &t.store;
    s.new_writer("sess", "")
        .record_message(&user_text("first"), Usage::default());
    let recs = s.load("sess", "").await.expect("load");
    let last = last_uuid(&recs);
    s.resume_writer("sess", &last)
        .record_message(&user_text("second"), Usage::default());
    let recs2 = s.load("sess", "").await.expect("load");
    assert_eq!(recs2.len(), 2);
    assert_eq!(recs2[1].parent_uuid, last);
}

#[tokio::test]
async fn subagent_sidechain_path() {
    let t = temp_store();
    let s = &t.store;
    s.new_writer("sess", "agent1")
        .record_message(&user_text("sub"), Usage::default());
    let side = s.load("sess", "agent1").await.expect("load");
    assert_eq!(side.len(), 1);
    assert!(side[0].is_sidechain);
    assert_eq!(side[0].agent_id, "agent1");
    assert!(s.load("sess", "").await.expect("load").is_empty());
}

#[tokio::test]
async fn load_missing_file_is_fresh_session() {
    let t = temp_store();
    let recs = t.store.load("does-not-exist", "").await.expect("no error");
    assert!(recs.is_empty());
}

#[test]
fn messages_filters_nil_and_boundary() {
    let recs = [
        Record {
            r#type: noruma_transcript::TYPE_MESSAGE.into(),
            message: Some(Message::new(ROLE_USER, vec![text_block("x")])),
            usage: Some(Usage {
                input_tokens: 3,
                ..Usage::default()
            }),
            ..Record::default()
        },
        Record {
            r#type: noruma_transcript::TYPE_BOUNDARY.into(),
            boundary: Some(BoundaryMeta::default()),
            ..Record::default()
        },
        Record {
            r#type: noruma_transcript::TYPE_MESSAGE.into(),
            ..Record::default()
        },
    ];
    let (msgs, total) = messages(&recs);
    assert_eq!(msgs.len(), 1);
    assert_eq!(total.input_tokens, 3);
}

#[test]
fn session_id_context_round_trip() {
    let ctx = with_session_id(&Ctx::background(), "abc123");
    assert_eq!(session_id_from(&ctx), "abc123");
    let (child, cancel) = ctx.with_cancel();
    cancel.cancel();
    assert_eq!(
        session_id_from(&child),
        "abc123",
        "values survive derived contexts"
    );
    assert_eq!(session_id_from(&Ctx::background()), "");
}

#[test]
fn new_ids_are_distinct_and_hex() {
    let (a, b) = (new_session_id(), new_session_id());
    assert_ne!(a, b);
    for id in [a, b, new_agent_id()] {
        assert_eq!(id.len(), 32);
        assert!(
            id.bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
        );
    }
}

#[test]
fn load_corrupt_line_errors() {
    let t = temp_store();
    let s = JsonlStore::new(&t.dir);
    let path = s.main_path("sess");
    t.store
        .new_writer("sess", "")
        .record_message(&user_text("ok"), Usage::default());
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("open");
    std::io::Write::write_all(&mut f, b"{not valid json\n").expect("append");
    let err = s.load(&path).expect_err("corrupt line");
    assert!(err.records.is_empty());
    assert!(
        err.to_string().starts_with("transcript: corrupt line:"),
        "unexpected error: {err}"
    );
}

/// Concurrent appends through one store never interleave lines (`Store.mu`).
#[test]
fn concurrent_appends_keep_whole_lines() {
    let t = temp_store();
    let s = &JsonlStore::new(&t.dir);
    let path = s.main_path("sess");
    std::thread::scope(|sc| {
        for t in 0..8 {
            let path = &path;
            sc.spawn(move || {
                for i in 0..50 {
                    let r = Record {
                        uuid: format!("{t}-{i}"),
                        message: Some(user_text("y".repeat(6000))),
                        ..Record::default()
                    };
                    s.append(path, &[r.clone(), r]).expect("append");
                }
            });
        }
    });
    let recs = s.load(&path).expect("every line decodes");
    assert_eq!(recs.len(), 8 * 50 * 2);
    for pair in recs.chunks(2) {
        assert_eq!(
            pair[0].uuid, pair[1].uuid,
            "one Append call stays contiguous"
        );
    }
}

/// Writers sharing a file from several threads keep one linear parent chain in file order
/// (the writer lock is held across the append).
#[test]
fn concurrent_writer_keeps_a_linear_chain() {
    let t = temp_store();
    let s = &t.store;
    let w = s.new_writer("sess", "");
    std::thread::scope(|sc| {
        for _ in 0..8 {
            sc.spawn(|| {
                for _ in 0..40 {
                    w.record_message(&user_text("m"), Usage::default());
                }
            });
        }
    });
    let j = JsonlStore::new(&t.dir);
    let recs = j.load(&j.main_path("sess")).expect("load");
    assert_eq!(recs.len(), 320);
    assert_eq!(recs[0].parent_uuid, "");
    for pair in recs.windows(2) {
        assert_eq!(pair[1].parent_uuid, pair[0].uuid);
    }
    let ids: HashSet<&str> = recs.iter().map(|r| r.uuid.as_str()).collect();
    assert_eq!(ids.len(), recs.len());
}

#[tokio::test]
async fn ttsr_injection_records_survive_boundary_and_skip_messages() {
    let t = temp_store();
    let s = &t.store;
    let w = s.new_writer("sess", "");
    w.record_message(&user_text("before"), Usage::default());
    w.record_ttsr_injection(&["no-leak".into(), "typed-retries".into()]);
    w.record_compaction(
        &BoundaryMeta {
            trigger: "auto".into(),
            pre_tokens: 999,
            active_rules: vec!["no-leak".into()],
            ..BoundaryMeta::default()
        },
        &[],
    );
    w.record_ttsr_injection(&["typed-retries".into(), "no-unwrap".into()]);
    w.record_message(&user_text("after"), Usage::default());

    let recs = s.load("sess", "").await.expect("load");
    assert_eq!(recs.len(), 5);
    let (msgs, _) = messages(&recs);
    let texts: Vec<String> = msgs.iter().map(Message::text).collect();
    assert_eq!(texts, vec!["before", "after"]);

    let injected = noruma_transcript::injected_ttsr_rules(&recs);
    assert_eq!(injected, vec!["no-leak", "typed-retries", "no-unwrap"]);
}

fn append_raw(path: &std::path::Path, bytes: &[u8]) {
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .expect("open");
    std::io::Write::write_all(&mut f, bytes).expect("append");
}

fn assert_whole_chain(path: &std::path::Path, want: usize) {
    let text = std::fs::read_to_string(path).expect("read");
    assert!(text.ends_with('\n'), "file ends in a newline: {text:?}");
    let recs: Vec<Record> = text
        .lines()
        .map(|l| serde_json::from_str(l).expect("every line parses"))
        .collect();
    assert_eq!(recs.len(), want);
    assert_eq!(recs[0].parent_uuid, "");
    for pair in recs.windows(2) {
        assert_eq!(pair[1].parent_uuid, pair[0].uuid, "unbroken parent chain");
    }
}

#[tokio::test]
async fn torn_final_line_is_skipped_and_repaired() {
    let t = temp_store();
    let s = &t.store;
    let path = JsonlStore::new(&t.dir).main_path("sess");
    let w = s.new_writer("sess", "");
    w.record_message(&user_text("one"), Usage::default());
    w.record_message(&user_text("two"), Usage::default());
    drop(w);
    append_raw(&path, br#"{"uuid":"x","ty"#);

    let r = s.resume("sess").await.expect("resume");
    assert_eq!(r.messages.len(), 2);
    assert_eq!(s.load("sess", "").await.expect("load").len(), 2);

    let w = s.resume_writer("sess", &r.last_uuid);
    w.record_message(&user_text("three"), Usage::default());
    w.flush().await.expect("flush");
    let recs = s.load("sess", "").await.expect("load");
    assert_eq!(recs.len(), 3);
    assert_whole_chain(&path, 3);
}

#[tokio::test]
async fn complete_final_line_without_newline_is_kept() {
    let t = temp_store();
    let s = &t.store;
    let path = JsonlStore::new(&t.dir).main_path("sess");
    let w = s.new_writer("sess", "");
    w.record_message(&user_text("one"), Usage::default());
    w.record_message(&user_text("two"), Usage::default());
    drop(w);
    let len = std::fs::metadata(&path).expect("stat").len();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .and_then(|f| f.set_len(len - 1))
        .expect("strip newline");

    let recs = s.load("sess", "").await.expect("load");
    assert_eq!(recs.len(), 2);
    s.resume_writer("sess", &last_uuid(&recs))
        .record_message(&user_text("three"), Usage::default());
    assert_whole_chain(&path, 3);
}

#[tokio::test]
async fn writer_error_surfaces_on_flush() {
    let t = temp_store();
    std::fs::create_dir_all(&t.dir).expect("mkdir");
    let file = t.dir.join("not-a-dir");
    std::fs::write(&file, b"x").expect("write");
    let s = Arc::new(Store::new(&file));
    let w = s.new_writer("sess", "");
    w.record_message(&user_text("lost"), Usage::default());
    assert!(w.flush().await.is_err());
    assert!(w.err().is_some());
}
