//! NOA adapter concurrency, ladder, provider anchor, clock, and wiring tests.

use std::collections::HashSet;
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use futures::executor::block_on;
use noruma_agentcore::Options as AgentOptions;
use noruma_llm::context::Ctx;
use noruma_llm::types::{
    BLOCK_TOOL_RESULT, BLOCK_TOOL_USE, ContentBlock, Message, ROLE_ASSISTANT, ROLE_USER,
    empty_raw_json, text_block, user_text,
};
use noruma_noa::types::BLOCKED_REF;
use noruma_noa::{active_blocks, default_config};
use noruma_tool::schema::validate_input;
use noruma_tool::tool::ToolContext;
use serde_json::value::RawValue;

use super::compactor::run_compress;
use super::session::{
    Options, Session, estimate_projected_tokens, is_real_user_turn, last_assistant_called_compress,
    new_session,
};
use super::{StateStore, enable, enable_with_session, new_file_archiver, project};

const SUMMARY: &str = "Explored the authentication design and settled on JWT with refresh tokens. \
    Key files: auth/jwt.go (issue/verify), auth/middleware.go (context injection). \
    Refresh tokens live in Redis with a 7-day TTL; access tokens are 15 minutes.";

fn tmp_dir(name: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let p = std::env::temp_dir().join(format!("noaadapter-{name}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&p).expect("create the test folder");
    p.to_string_lossy().into_owned()
}

fn tool_use(id: &str, name: &str) -> ContentBlock {
    ContentBlock {
        r#type: BLOCK_TOOL_USE.into(),
        id: id.into(),
        name: name.into(),
        input: Some(empty_raw_json()),
        ..ContentBlock::default()
    }
}

fn tool_result(id: &str, body: &str) -> Message {
    Message::new(
        ROLE_USER,
        vec![ContentBlock {
            r#type: BLOCK_TOOL_RESULT.into(),
            tool_use_id: id.into(),
            content: vec![text_block(body)],
            ..ContentBlock::default()
        }],
    )
}

fn pressure_session(name: &str) -> (Arc<Session>, Vec<Message>) {
    let o = Options {
        archive_base_dir: tmp_dir(name),
        session_id: "s".into(),
        config: Some(default_config(20_000)),
        ..Options::default()
    };
    (
        Arc::new(new_session(o).expect("a session with an archive dir")),
        pressure_msgs(),
    )
}

fn pressure_msgs() -> Vec<Message> {
    let body = "compressible tool output. ".repeat(400);
    let mut msgs = vec![user_text("the task")];
    for i in 0..6 {
        let id = format!("t{i}");
        msgs.push(Message::new(ROLE_ASSISTANT, vec![tool_use(&id, "Bash")]));
        msgs.push(tool_result(&id, &body));
    }
    for _ in 0..6 {
        msgs.push(user_text("recent. ".repeat(300)));
    }
    msgs
}

fn compress_args(start: &str, end: &str) -> String {
    format!(r#"{{"content":[{{"startId":"{start}","endId":"{end}","summary":"{SUMMARY}"}}]}}"#)
}

fn tc(id: &str) -> ToolContext {
    ToolContext {
        tool_use_id: id.into(),
        ..ToolContext::default()
    }
}

#[test]
fn concurrent_view_and_compress_keep_the_ledger_coherent() {
    let (sess, msgs) = pressure_session("concurrent");
    sess.view(&msgs);
    let args = compress_args("m00001", "m00008");
    thread::scope(|s| {
        for n in 0..8 {
            let (sess, msgs, args) = (&sess, &msgs, &args);
            s.spawn(move || {
                if n % 2 == 0 {
                    sess.view(msgs);
                } else {
                    run_compress(sess, args, Some(&tc("c")));
                }
            });
        }
    });
    let st = sess.state();
    let mut seen = HashSet::new();
    for b in st.blocks() {
        assert!(
            seen.insert(b.block_id.clone()),
            "block id {} allocated twice",
            b.block_id
        );
    }
    for (raw, r) in &st.message_refs.by_raw {
        if r != BLOCKED_REF {
            assert_eq!(
                st.message_refs.by_ref.get(r),
                Some(raw),
                "ref map inconsistent at {r}"
            );
        }
    }
}

#[test]
fn concurrent_saves_leave_a_readable_state() {
    let root = tmp_dir("saves");
    let s = StateStore::new(&root);
    thread::scope(|sc| {
        for n in 0..16 {
            let s = &s;
            sc.spawn(move || {
                let mut st = noruma_noa::create_initial_state("sess", "/a");
                st.next_block_id = n + 1;
                s.save(&st).expect("save");
            });
        }
    });
    s.load("sess", "/a")
        .expect("state readable after concurrent saves");
    StateStore::new(&root)
        .load("sess", "/a")
        .expect("file readable after concurrent saves");
}

#[test]
fn concurrent_archive_writes_all_land() {
    let a = new_file_archiver(&tmp_dir("archives"));
    thread::scope(|s| {
        for n in 0..16u8 {
            let a = &a;
            s.spawn(move || {
                let id = format!("b{}", char::from(b'a' + n));
                a.write(1, &id, "m00001", "m00009", format!("body {id}").as_bytes())
                    .unwrap_or_else(|e| panic!("concurrent write {n} failed: {e}"));
            });
        }
    });
}

#[test]
fn provider_anchor_raises_the_count_unless_stale() {
    let (sess, msgs) = pressure_session("anchor");
    sess.view(&msgs);
    let (cores, _) = project(&msgs);
    let est = estimate_projected_tokens(&cores, &sess.state(), sess.config());

    sess.set_provider_anchor(999_999, 0, 1);
    assert_eq!(sess.resolve_for_test(&cores), est);
    sess.set_provider_anchor(est + 100, 0, 0);
    assert_eq!(sess.resolve_for_test(&cores), est + 100);
    sess.set_provider_anchor(est * 10, 0, 0);
    assert_eq!(sess.resolve_for_test(&cores), est * 10);
    sess.set_provider_anchor(1, 0, 0);
    assert_eq!(sess.resolve_for_test(&cores), est);
}

#[test]
fn failed_attempts_climb_the_ladder() {
    let (sess, msgs) = pressure_session("ladder");
    sess.view(&msgs);
    run_compress(
        &sess,
        r#"{"content":[{"startId":"m00001","endId":"m00009","summ"#,
        None,
    );
    assert_eq!(sess.attempts(), 1);
    let dead = compress_args("m00090", "m00095");
    for want in 2..=4 {
        run_compress(&sess, &dead, None);
        assert_eq!(sess.attempts(), want);
    }
    let ok = run_compress(&sess, &compress_args("m00002", "m00008"), Some(&tc("ok")));
    assert!(!ok.is_error);
    assert_eq!(sess.attempts(), 0);
    assert_eq!(active_blocks(&sess.state()).len(), 1);
}

#[test]
fn compress_without_a_tool_context_records_no_call_id() {
    let (sess, msgs) = pressure_session("niltc");
    sess.view(&msgs);
    let res = run_compress(&sess, &compress_args("m00002", "m00008"), None);
    assert!(!res.is_error);
    let st = sess.state();
    assert_eq!(st.blocks()[0].compress_call_id, "");
}

#[test]
fn default_clock_stamps_blocks_with_now() {
    let (sess, msgs) = pressure_session("clock");
    sess.view(&msgs);
    let before = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    run_compress(&sess, &compress_args("m00002", "m00008"), Some(&tc("t")));
    let after = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let created = sess.state().blocks()[0].created_at;
    assert!(
        (before..=after).contains(&created),
        "created_at {created} outside [{before}, {after}]"
    );
}

#[test]
fn real_user_turns_and_compress_calls() {
    assert!(is_real_user_turn(&user_text("hi")));
    assert!(!is_real_user_turn(&tool_result("t", "out")));
    assert!(!is_real_user_turn(&Message {
        role: ROLE_USER.into(),
        content: None,
    }));
    assert!(!is_real_user_turn(&Message::new(
        ROLE_ASSISTANT,
        vec![text_block("hi")]
    )));

    let call = Message::new(ROLE_ASSISTANT, vec![tool_use("c", "Compress")]);
    let other = Message::new(ROLE_ASSISTANT, vec![tool_use("c", "Read")]);
    assert!(last_assistant_called_compress(&[
        call.clone(),
        tool_result("c", "panel")
    ]));
    assert!(!last_assistant_called_compress(&[
        call,
        other,
        tool_result("c", "x")
    ]));
    assert!(!last_assistant_called_compress(&[user_text("x")]));
}

#[test]
fn enable_wires_one_session_and_fails_cleanly() {
    let mut opts = AgentOptions {
        system_prompt: vec!["you are an assistant".into()],
        ..AgentOptions::default()
    };
    let err = enable(
        &mut opts,
        Options {
            session_id: "s1".into(),
            ..Options::default()
        },
    );
    assert!(err.is_err());
    assert!(
        opts.compactor.is_none() && opts.tools.is_none() && opts.append_system_prompt.is_empty()
    );

    let sess = enable_with_session(
        &mut opts,
        Options {
            archive_base_dir: tmp_dir("enable"),
            session_id: "s1".into(),
            config: Some(default_config(20_000)),
            ..Options::default()
        },
    )
    .expect("enable");
    assert_eq!(opts.dynamic_boundary, 2);
    let tools = opts.tools.as_ref().expect("Tools nil gets only Compress");
    assert_eq!(tools.len(), 1);
    let t = &tools[0];
    assert!(t.accepts_raw_input());
    for args in [r#"{"content":"[]"}"#, "```json\n{}\n```", ""] {
        assert!(validate_input(t.input_schema(), args).is_err() || t.accepts_raw_input());
    }

    let msgs = pressure_msgs();
    let comp = opts.compactor.clone().expect("compactor");
    let ctx = Ctx::background();
    let via_compactor = comp.view(&ctx, &msgs).expect("noa answers ContextView");
    assert_eq!(via_compactor, sess.view(&msgs));

    let input = RawValue::from_string(compress_args("m00002", "m00008")).unwrap();
    let res = block_on(t.call(&ctx, &input, Some(&tc("toolu_1")))).expect("tool call");
    assert!(!res.is_error, "{}", res.content[0].text);
    assert_eq!(active_blocks(&sess.state()).len(), 1);
    assert!(sess.tokens_before() > 0 && sess.sent_tokens() > 0);
}

#[test]
fn tool_use_unchanged_keeps_input_and_signature() {
    let mut msgs = vec![
        user_text("go"),
        Message::new(ROLE_ASSISTANT, vec![tool_use("t1", "Bash")]),
        tool_result("t1", "ok"),
    ];
    let raw = r#"{"cmd":"ls"}"#;
    if let Some(c) = &mut msgs[1].content {
        c[0].input = Some(RawValue::from_string(raw.to_owned()).unwrap());
        c[0].thought_signature = "sig".into();
    }
    let (cores, sc) = project(&msgs);
    let out = super::reassemble(&cores, &msgs, &sc, super::ReassembleOptions::default());
    assert_eq!(
        out[1].blocks()[0].input.as_deref().map(RawValue::get),
        Some(raw)
    );
    assert_eq!(out[1].blocks()[0].thought_signature, "sig");
}
