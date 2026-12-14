//! NOA adapter concurrency, ladder, provider anchor, clock, and wiring tests.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use futures::executor::block_on;
use noruma_agentcore::Options as AgentOptions;
use noruma_llm::boundary::{BoundaryMeta, boundary_message};
use noruma_llm::context::Ctx;
use noruma_llm::types::{ContentBlock, Message, Role, empty_raw_json};
use noruma_noa::types::{BLOCKED_REF, NUDGE_MESSAGE_ID, SUMMARY_ID_PREFIX};
use noruma_noa::{
    CompressionState, CoreMessage, NO_RANGES_MESSAGE, NoaContentType, NoaRole, Tier, active_blocks,
    default_config, default_count_tokens, format_tokens,
};
use noruma_tool::schema::validate_input;
use noruma_tool::tool::ToolContext;
use serde_json::value::RawValue;

use crate::compactor::{Compactor, estimate_messages, run_compress};
use crate::session::{
    Options, Session, estimate_projected_tokens, is_real_user_turn, last_assistant_called_compress,
    new_session,
};
use crate::{
    Origin, ReassembleOptions, Sidecar, StateStore, enable, enable_with_session, new_file_archiver,
    project, reassemble,
};

const SUMMARY: &str = "Explored the authentication design and settled on JWT with refresh tokens. \
    Key files: auth/jwt.go (issue/verify), auth/middleware.go (context injection). \
    Refresh tokens live in Redis with a 7-day TTL; access tokens are 15 minutes.";

fn tmp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let p = std::env::temp_dir().join(format!("noaadapter-{name}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&p).expect("create the test folder");
    p
}

fn tool_use(id: &str, name: &str) -> ContentBlock {
    ContentBlock::ToolUse {
        id: id.into(),
        name: name.into(),
        input: Some(empty_raw_json()),
        thought_signature: String::new(),
    }
}

fn tool_result(id: &str, body: &str) -> Message {
    Message::new(
        Role::User,
        vec![ContentBlock::ToolResult {
            tool_use_id: id.into(),
            content: vec![ContentBlock::text(body)],
            is_error: false,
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
    let mut msgs = vec![Message::user_text("the task")];
    for i in 0..6 {
        let id = format!("t{i}");
        msgs.push(Message::new(Role::Assistant, vec![tool_use(&id, "Bash")]));
        msgs.push(tool_result(&id, &body));
    }
    for _ in 0..6 {
        msgs.push(Message::user_text("recent. ".repeat(300)));
    }
    msgs
}

/// Removes the per-test folder `pressure_session` created (the parent of the archive root).
fn cleanup(sess: &Session) {
    if let Some(dir) = std::path::Path::new(sess.archive_root()).parent() {
        let _ = std::fs::remove_dir_all(dir);
    }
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
    let _ = sess.view(&msgs);
    let args = compress_args("m00001", "m00008");
    thread::scope(|s| {
        for n in 0..8 {
            let (sess, msgs, args) = (&sess, &msgs, &args);
            s.spawn(move || {
                if n % 2 == 0 {
                    let _ = sess.view(msgs);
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
    cleanup(&sess);
}

#[test]
fn concurrent_saves_leave_a_readable_state() {
    let root = tmp_dir("saves");
    let s = StateStore::new(&root);
    thread::scope(|sc| {
        for n in 0..16u64 {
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
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn concurrent_archive_writes_all_land() {
    let root = tmp_dir("archives");
    let a = new_file_archiver(&root);
    thread::scope(|s| {
        for n in 0..16u8 {
            let a = &a;
            s.spawn(move || {
                let id = format!("b{}", char::from(b'a' + n));
                a.write(
                    Tier::T1,
                    &id,
                    "m00001",
                    "m00009",
                    format!("body {id}").as_bytes(),
                )
                .unwrap_or_else(|e| panic!("concurrent write {n} failed: {e}"));
            });
        }
    });
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn provider_anchor_raises_the_count_unless_stale() {
    let (sess, msgs) = pressure_session("anchor");
    let _ = sess.view(&msgs);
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
    cleanup(&sess);
}

#[test]
fn failed_attempts_climb_the_ladder() {
    let (sess, msgs) = pressure_session("ladder");
    let _ = sess.view(&msgs);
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
    cleanup(&sess);
}

#[test]
fn archive_keeps_original() {
    let mut cfg = default_config(10000);
    cfg.compress.min_compress_range = 0;

    let sess = new_session(Options {
        archive_base_dir: tmp_dir("original"),
        session_id: "s".into(),
        config: Some(cfg),
        ..Default::default()
    })
    .unwrap();
    let body = format!("{}UNIQUE_MIDDLE{}", "x".repeat(14994), "x".repeat(14993));
    let mut msgs = vec![
        Message::user_text("task"),
        Message::new(Role::Assistant, vec![tool_use("X", "Read")]),
        tool_result("X", &body),
    ];
    msgs.extend((0..6).map(|_| Message::user_text("recent. ".repeat(500))));
    let sent = sess.view(&msgs);
    assert!(!format!("{sent:?}").contains("UNIQUE_MIDDLE"));
    let r = run_compress(&sess, &compress_args("m00002", "m00003"), None);
    assert!(!r.is_error, "{r:?}");
    let archive = std::fs::read_to_string(&sess.state().blocks()[0].archive_path).unwrap();
    assert!(archive.contains(&body));
    cleanup(&sess);
}
#[test]
fn compress_without_a_tool_context_records_no_call_id() {
    let (sess, msgs) = pressure_session("niltc");
    let _ = sess.view(&msgs);
    let res = run_compress(&sess, &compress_args("m00002", "m00008"), None);
    assert!(!res.is_error);
    let st = sess.state();
    assert_eq!(st.blocks()[0].compress_call_id, "");
    cleanup(&sess);
}

#[test]
fn default_clock_stamps_blocks_with_now() {
    let (sess, msgs) = pressure_session("clock");
    let _ = sess.view(&msgs);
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
    cleanup(&sess);
}

#[test]
fn real_user_turns_and_compress_calls() {
    assert!(is_real_user_turn(&Message::user_text("hi")));
    assert!(!is_real_user_turn(&tool_result("t", "out")));
    assert!(!is_real_user_turn(&Message {
        role: Role::User,
        content: Vec::new(),
    }));
    assert!(!is_real_user_turn(&Message::new(
        Role::Assistant,
        vec![ContentBlock::text("hi")]
    )));

    let call = Message::new(Role::Assistant, vec![tool_use("c", "Compress")]);
    let other = Message::new(Role::Assistant, vec![tool_use("c", "Read")]);
    assert!(last_assistant_called_compress(&[
        call.clone(),
        tool_result("c", "panel")
    ]));
    assert!(!last_assistant_called_compress(&[
        call,
        other,
        tool_result("c", "x")
    ]));
    assert!(!last_assistant_called_compress(&[Message::user_text("x")]));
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
    assert_eq!(opts.dynamic_boundary, Some(2));
    assert!(
        opts.tools.is_none(),
        "enable preserves default toolset instead of wiping it"
    );
    assert_eq!(opts.extra_tools.len(), 1);
    let t = &opts.extra_tools[0];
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
    assert!(!res.is_error, "{}", res.flatten());
    assert_eq!(active_blocks(&sess.state()).len(), 1);
    assert!(sess.tokens_before() > 0 && sess.sent_tokens() > 0);
    cleanup(&sess);
}

#[test]
fn enable_keeps_host_boundary_and_puts_compress_in_extra_tools() {
    let mut opts = AgentOptions {
        system_prompt: vec!["static".into(), "dynamic".into()],
        tools: Some(vec![]),
        dynamic_boundary: Some(1),
        ..AgentOptions::default()
    };
    let sess = enable_with_session(
        &mut opts,
        Options {
            archive_base_dir: tmp_dir("enable-host"),
            session_id: "s2".into(),
            config: Some(default_config(20_000)),
            ..Options::default()
        },
    )
    .expect("enable");
    assert_eq!(opts.dynamic_boundary, Some(1), "the host boundary stays");
    assert!(opts.tools.as_ref().is_some_and(Vec::is_empty));
    assert!(opts.extra_tools.iter().any(|t| t.name() == "Compress"));
    cleanup(&sess);
}

#[test]
fn tool_use_unchanged_keeps_input_and_signature() {
    let raw = r#"{"cmd":"ls"}"#;
    let msgs = vec![
        Message::user_text("go"),
        Message::new(
            Role::Assistant,
            vec![ContentBlock::ToolUse {
                id: "t1".into(),
                name: "Bash".into(),
                input: Some(RawValue::from_string(raw.to_owned()).unwrap()),
                thought_signature: "sig".into(),
            }],
        ),
        tool_result("t1", "ok"),
    ];
    let (cores, sc) = project(&msgs);
    let out = reassemble(&cores, &msgs, &sc, ReassembleOptions::default());
    match &out[1].blocks()[0] {
        ContentBlock::ToolUse {
            input,
            thought_signature,
            ..
        } => {
            assert_eq!(input.as_deref().map(RawValue::get), Some(raw));
            assert_eq!(thought_signature, "sig");
        }
        other => panic!("expected tool_use, got {other:?}"),
    }
}

fn thinking(text: &str, sig: &str) -> ContentBlock {
    ContentBlock::Thinking {
        thinking: text.into(),
        signature: sig.into(),
    }
}

fn redacted(data: &str) -> ContentBlock {
    ContentBlock::RedactedThinking { data: data.into() }
}

fn tool_use_with(id: &str, name: &str, input: &str, thought_signature: &str) -> ContentBlock {
    ContentBlock::ToolUse {
        id: id.into(),
        name: name.into(),
        input: Some(RawValue::from_string(input.to_owned()).unwrap()),
        thought_signature: thought_signature.into(),
    }
}

fn user_text_core(id: &str, role: NoaRole, text: &str) -> CoreMessage {
    CoreMessage {
        id: id.into(),
        role,
        content_type: NoaContentType::Text,
        text: text.into(),
        ..CoreMessage::default()
    }
}

const TAG: &str = "\n<noa-ref id=\"m00001\" tokens=\"3\"/>";

#[test]
fn project_strips_tags_for_user_and_tool_result_only() {
    let msgs = vec![
        Message::user_text(format!("hello{TAG}")),
        Message::new(
            Role::Assistant,
            vec![
                ContentBlock::text(format!("said{TAG}")),
                tool_use("t1", "Bash"),
            ],
        ),
        tool_result("t1", &format!("out{TAG}")),
    ];
    let (cores, _) = project(&msgs);
    let texts: Vec<&str> = cores.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(texts, ["hello", format!("said{TAG}").as_str(), "{}", "out"]);
}

#[test]
fn project_block_kinds() {
    let res = Message::new(
        Role::User,
        vec![
            ContentBlock::ToolResult {
                tool_use_id: "t1".into(),
                content: vec![
                    ContentBlock::text("x"),
                    ContentBlock::text(""),
                    ContentBlock::text("y"),
                ],
                is_error: true,
            },
            ContentBlock::ToolResult {
                tool_use_id: "ghost".into(),
                content: vec![ContentBlock::text("z")],
                is_error: false,
            },
        ],
    );
    let msgs = vec![
        Message::new(
            Role::Assistant,
            vec![
                thinking("deep", "s"),
                redacted("D"),
                ContentBlock::text("a"),
                tool_use_with("t1", "Bash", r#"{"cmd":"ls"}"#, ""),
            ],
        ),
        res,
    ];
    let (cores, sc) = project(&msgs);
    assert_eq!(cores.len(), 6);
    assert_eq!(sc.origins.len(), 6);

    assert_eq!(
        (cores[0].role, cores[0].content_type, cores[0].text.as_str()),
        (NoaRole::Assistant, NoaContentType::Reasoning, "deep")
    );
    assert_eq!(
        sc.signatures.get(&cores[0].id).map(String::as_str),
        Some("s")
    );
    assert_eq!(
        (cores[1].content_type, cores[1].text.as_str()),
        (NoaContentType::Reasoning, "D")
    );
    assert_eq!(cores[2].text, "a");
    assert_eq!(
        (
            cores[3].content_type,
            cores[3].text.as_str(),
            cores[3].tool_name.as_str(),
            cores[3].tool_call_id.as_str()
        ),
        (NoaContentType::ToolCall, r#"{"cmd":"ls"}"#, "Bash", "t1")
    );
    assert_eq!(
        (
            cores[4].role,
            cores[4].content_type,
            cores[4].tool_name.as_str(),
            cores[4].text.as_str()
        ),
        (NoaRole::Tool, NoaContentType::ToolResult, "Bash", "x\ny")
    );
    assert_eq!(sc.tool_result_is_error.get(&cores[4].id), Some(&true));
    assert_eq!(cores[5].tool_name, "", "unknown call id has no tool name");
    assert!(!sc.tool_result_is_error.contains_key(&cores[5].id));
    assert_eq!(
        sc.origins[&cores[5].id],
        Origin {
            msg_idx: 1,
            blk_idx: 1
        }
    );
}

#[test]
fn project_after_boundary() {
    let msgs = vec![
        Message::user_text("old"),
        boundary_message(&BoundaryMeta::default()),
        Message::user_text("new"),
    ];
    let (cores, sc) = project(&msgs);
    assert_eq!(cores.len(), 1);
    assert_eq!(cores[0].text, "new");
    assert_eq!(
        sc.origins[&cores[0].id],
        Origin {
            msg_idx: 0,
            blk_idx: 0
        }
    );
}

#[test]
fn ids_follow_shared_prefix_not_repeated_content() {
    let (cores, _) = project(&[Message::user_text("same"), Message::user_text("same")]);
    assert_ne!(cores[0].id, cores[1].id);
    let (branch, _) = project(&[
        Message::user_text("same"),
        Message::assistant_text("branch"),
        Message::user_text("same"),
    ]);
    assert_eq!(cores[0].id, branch[0].id);
    assert_ne!(cores[1].id, branch[2].id);
}

fn conversation() -> Vec<Message> {
    vec![
        Message::user_text("go"),
        Message::new(
            Role::Assistant,
            vec![
                thinking("plan", "sig"),
                ContentBlock::text("doing"),
                tool_use_with("t1", "Bash", r#"{"cmd":"ls"}"#, ""),
            ],
        ),
        tool_result("t1", "ok"),
    ]
}

#[test]
fn reassemble_round_trip() {
    let msgs = conversation();
    let (cores, sc) = project(&msgs);
    assert_eq!(
        reassemble(&cores, &msgs, &sc, ReassembleOptions::default()),
        msgs
    );
}

#[test]
fn images_survive_project_and_reassemble_and_charge_tokens() {
    let img = ContentBlock::Image {
        source: serde_json::json!({"type":"base64","media_type":"image/png","data":"AA=="}),
    };
    let msgs = vec![
        Message::new(Role::User, vec![ContentBlock::text("look"), img.clone()]),
        Message::new(Role::Assistant, vec![tool_use("t1", "Read")]),
        Message::new(
            Role::User,
            vec![ContentBlock::ToolResult {
                tool_use_id: "t1".into(),
                content: vec![ContentBlock::text("[image p.png]"), img.clone()],
                is_error: false,
            }],
        ),
    ];
    let (cores, sc) = project(&msgs);
    let rebuilt = reassemble(&cores, &msgs, &sc, ReassembleOptions::default());
    assert_eq!(rebuilt[0].blocks().len(), 2);
    assert_eq!(rebuilt[0].blocks()[1], img);
    match &rebuilt[2].blocks()[0] {
        ContentBlock::ToolResult { content, .. } => {
            assert_eq!(content.len(), 2);
            assert_eq!(content[1], img);
        }
        other => panic!("expected tool_result, got {other:?}"),
    }
    assert!(estimate_messages(&rebuilt) >= 4000);
}

#[test]
fn reassemble_synthetic_and_unknown() {
    let cores = vec![
        user_text_core(&format!("{SUMMARY_ID_PREFIX}b1"), NoaRole::User, "S"),
        user_text_core(NUDGE_MESSAGE_ID, NoaRole::User, "N"),
        user_text_core("h_unknown_a", NoaRole::Assistant, "A"),
        user_text_core("h_unknown_t", NoaRole::Tool, "T"),
    ];
    let out = reassemble(
        &cores,
        &[],
        &Sidecar::default(),
        ReassembleOptions::default(),
    );
    let got: Vec<(Role, String)> = out.iter().map(|m| (m.role.clone(), m.text())).collect();
    assert_eq!(
        got,
        [
            (Role::User, "S".to_owned()),
            (Role::User, "N".to_owned()),
            (Role::Assistant, "A".to_owned()),
            (Role::User, "T".to_owned()),
        ]
    );
}

#[test]
fn reassemble_tagging() {
    let msgs = vec![
        Message::user_text("hello"),
        Message::new(Role::Assistant, vec![tool_use("t1", "Bash")]),
        tool_result("t1", "out"),
        Message::new(Role::Assistant, vec![ContentBlock::text("done")]),
        Message::user_text("blocked"),
        Message::user_text("unreffed"),
    ];
    let (mut cores, sc) = project(&msgs);
    let mut st = CompressionState::default();
    for (i, r) in [
        (0, "m00001"),
        (2, "m00002"),
        (3, "m00003"),
        (4, BLOCKED_REF),
    ] {
        st.message_refs.by_raw.insert(cores[i].id.clone(), r.into());
    }
    fn opts(st: &mut CompressionState) -> ReassembleOptions<'_> {
        ReassembleOptions {
            state: Some(st),
            tag: true,
        }
    }
    let out = reassemble(&cores, &msgs, &sc, opts(&mut st));
    let tok = |s: &str| format_tokens(default_count_tokens(s));
    assert_eq!(
        out[0].text(),
        format!(
            "hello\n<noa-ref id=\"m00001\" tokens=\"{}\"/>",
            tok("hello")
        )
    );
    match &out[2].blocks()[0] {
        ContentBlock::ToolResult { content, .. } => {
            assert_eq!(
                content[0].as_text(),
                Some(
                    format!(
                        "out\n<noa-ref id=\"m00002\" tokens=\"{}\" src=\"Bash\"/>",
                        tok("out")
                    )
                    .as_str()
                )
            );
        }
        other => panic!("expected tool_result, got {other:?}"),
    }
    assert_eq!(out[3].text(), "done", "assistant text is never tagged");
    assert_eq!(out[4].text(), "blocked");
    assert_eq!(out[5].text(), "unreffed");
    let frozen = st.token_snapshot["m00001"];
    assert_eq!(frozen, default_count_tokens("hello"));
    assert!(!st.token_snapshot.contains_key("m00003"));

    let longer = "hello there, a much longer edited body for the same ref";
    cores[0].text = longer.into();
    let out = reassemble(&cores, &msgs, &sc, opts(&mut st));
    assert_eq!(
        out[0].text(),
        format!(
            "{longer}\n<noa-ref id=\"m00001\" tokens=\"{}\"/>",
            format_tokens(frozen)
        )
    );
}

#[test]
fn reassemble_thinking_and_tool_use_edits() {
    let t2 = tool_use_with("t2", "Read", r#"{"b":1}"#, "ts2");
    let t1 = tool_use_with("t1", "Bash", r#"{"a":1}"#, "ts1");
    let msgs = vec![
        Message::user_text("go"),
        Message::new(
            Role::Assistant,
            vec![thinking("orig", "s"), thinking("orig2", ""), t1, t2],
        ),
        Message::new(
            Role::User,
            vec![
                tool_result("t1", "r1").blocks()[0].clone(),
                tool_result("t2", "r2").blocks()[0].clone(),
            ],
        ),
    ];
    let (mut cores, sc) = project(&msgs);
    cores[1].text = "changed".into();
    cores[2].text = "changed2".into();
    cores[3].text = r#"{"a":2}"#.into();
    cores[4].text = "not json".into();
    let out = reassemble(&cores, &msgs, &sc, ReassembleOptions::default());
    let b = out[1].blocks();
    assert!(matches!(
        &b[0],
        ContentBlock::Thinking { thinking, signature } if thinking == "orig" && signature == "s"
    ));
    assert!(matches!(
        &b[1],
        ContentBlock::Thinking { thinking, signature } if thinking == "changed2" && signature.is_empty()
    ));
    assert!(matches!(
        &b[2],
        ContentBlock::ToolUse { input, thought_signature, .. }
            if input.as_deref().map(RawValue::get) == Some(r#"{"a":2}"#) && thought_signature.is_empty()
    ));
    assert!(matches!(
        &b[3],
        ContentBlock::ToolUse { input, thought_signature, .. }
            if input.as_deref().map(RawValue::get) == Some(r#"{"b":1}"#) && thought_signature == "ts2"
    ));
}

#[test]
fn reassemble_prunes_orphans_and_empties() {
    let msgs = vec![
        Message::user_text("go"),
        Message::new(Role::Assistant, vec![tool_use("t1", "Bash")]),
        tool_result("t1", "out"),
    ];
    let (cores, sc) = project(&msgs);
    let kept: Vec<CoreMessage> = cores
        .into_iter()
        .filter(|c| c.content_type != NoaContentType::ToolCall)
        .collect();
    let out = reassemble(&kept, &msgs, &sc, ReassembleOptions::default());
    assert_eq!(out, [Message::user_text("go")]);

    let round = |tail: ContentBlock| {
        let msgs = vec![
            Message::user_text("go"),
            Message::new(Role::Assistant, vec![tail]),
        ];
        let (cores, sc) = project(&msgs);
        reassemble(&cores, &msgs, &sc, ReassembleOptions::default()).len()
    };
    assert_eq!(
        round(ContentBlock::text("")),
        1,
        "empty assistant text is dropped"
    );
    assert_eq!(
        round(thinking("t", "s")),
        2,
        "thinking-only assistant is kept"
    );
    assert_eq!(
        round(redacted("D")),
        1,
        "redacted-only assistant is dropped"
    );
}

#[test]
fn estimate_messages_floors_per_field() {
    assert_eq!(estimate_messages(&[]), 0);
    let tiny: Vec<Message> = (0..4).map(|_| Message::user_text("abc")).collect();
    assert_eq!(estimate_messages(&tiny), 0);
    let res = tool_result("t1", "abcdefg");
    let msgs = vec![
        Message::new(
            Role::Assistant,
            vec![
                thinking("abcdefgh", ""),
                tool_use_with("t1", "Bash", r#"{"a":12}"#, ""),
            ],
        ),
        res,
    ];
    assert_eq!(estimate_messages(&msgs), 2 + 2 + 1);
}

#[test]
fn compress_with_empty_content_is_not_a_failure() {
    let (sess, msgs) = pressure_session("noranges");
    let _ = sess.view(&msgs);
    let res = run_compress(&sess, r#"{"content":[]}"#, None);
    assert!(!res.is_error);
    assert_eq!(res.flatten(), NO_RANGES_MESSAGE);
    assert_eq!(sess.attempts(), 0);
    cleanup(&sess);
}

#[test]
fn salvaged_args_note_the_repair() {
    let (sess, msgs) = pressure_session("salvaged");
    let _ = sess.view(&msgs);
    let args = format!(
        r#"{{"content":[{{"startId":"m00002","endId":"m00008","summary":"{SUMMARY}"}},{{"startId":"m00009","endId":"m00010","summ"#
    );
    let res = run_compress(&sess, &args, Some(&tc("salv")));
    let body = res.flatten();
    assert!(!res.is_error, "{body}");
    assert!(
        body.ends_with(
            "note: the arguments were malformed and were repaired before parsing; check the call shape if this recurs."
        ),
        "{body}"
    );
    cleanup(&sess);
}

#[test]
fn failed_save_and_bad_summary_can_retry_without_publishing() {
    let (s, msgs) = pressure_session("save");
    let root = PathBuf::from(s.archive_root());
    let state = root.join("state.json");
    let args = compress_args("m00002", "m00008");
    let _ = s.view(&msgs);
    for _ in 0..2 {
        run_compress(&s, &args.replace(SUMMARY, "x"), None);
    }
    std::fs::create_dir_all(&state).unwrap();
    let error = run_compress(&s, &args, None);
    assert!(error.is_error && error.flatten().contains("state save failed"));
    assert!(s.state().blocks().is_empty());
    std::fs::remove_dir(&state).unwrap();
    let reopen = || {
        new_session(Options {
            archive_base_dir: root.parent().unwrap().to_owned(),
            session_id: "s".into(),
            ..Default::default()
        })
        .unwrap()
    };
    assert!(reopen().state().blocks().is_empty());
    assert!(!run_compress(&s, &args, None).is_error);
    assert_eq!(reopen().state().blocks().len(), 1);
    let comp = Compactor::new(s.clone());
    comp.pre_sync(msgs.clone(), 195_000);
    let _ = s.view(&msgs);
    assert!(s.tokens_before() < 195_000);
    cleanup(&s);
}

#[test]
fn adapter_session_id_is_resolved_before_registration() {
    let base = tmp_dir("bound");
    let mut opts = AgentOptions::default();
    let s = enable_with_session(
        &mut opts,
        Options {
            archive_base_dir: base.clone(),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!s.session_id().is_empty());
    assert_eq!(opts.session_id.as_deref(), Some(s.session_id()));
    opts.disable_background_tasks = true;
    opts.tools = Some(vec![]);
    let mut agent = noruma_agentcore::Session::new(opts);
    assert!(matches!(
        block_on(agent.resume("different")),
        Err(noruma_agentcore::AgentError::CompactorSessionMismatch)
    ));
    assert_eq!(agent.session_id(), s.session_id());
    let mut opts = AgentOptions {
        session_id: Some("A".into()),
        ..Default::default()
    };
    assert!(
        enable(
            &mut opts,
            Options {
                archive_base_dir: base.clone(),
                session_id: "B".into(),
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(opts.compactor.is_none() && opts.extra_tools.is_empty());
    std::fs::remove_dir_all(base).unwrap();
}

#[test]
fn independent_sessions_and_inherited_prefixes() {
    let base = tmp_dir("isolate");
    let open = |id: &str, parents: Vec<String>| {
        let mut opts = AgentOptions {
            session_id: Some(id.into()),
            ..Default::default()
        };
        enable_with_session(
            &mut opts,
            Options {
                archive_base_dir: base.clone(),
                parent_session_ids: parents,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let mut msgs = pressure_msgs();
    msgs.insert(5, Message::user_text("continue"));
    for id in ["a", "b"] {
        let s = open(id, vec![]);
        assert!(s.state().blocks().is_empty());
        let _ = s.view(&msgs);
        assert!(!run_compress(&s, &compress_args("m00002", "m00008"), None).is_error);
        let path = s.state().blocks()[0].archive_path.clone();
        assert!(std::path::Path::new(&path).starts_with(base.join(id)));
        assert!(
            std::fs::read_to_string(path)
                .unwrap()
                .contains("compressible tool output")
        );
    }
    let child = open("c", vec!["a".into()]);
    let has_summary = |v: Vec<Message>| v.iter().any(|m| m.text().contains(SUMMARY));
    assert!(has_summary(child.view(&msgs)));
    let branch = vec![
        msgs[0].clone(),
        Message::assistant_text("different"),
        Message::user_text("continue"),
    ];
    let sent = child.view(&branch);
    assert!(sent.iter().any(|m| m.text().starts_with("continue")));
    assert!(!has_summary(sent));
    child.reset();
    assert!(!has_summary(child.view(&msgs)));
    std::fs::remove_dir_all(base).unwrap();
}

#[test]
fn repeated_dead_range_is_refused() {
    let (sess, msgs) = pressure_session("deadrange");
    let _ = sess.view(&msgs);
    let dead = compress_args("m00090", "m00095");
    for want in 1..=2 {
        let r = run_compress(&sess, &dead, None);
        assert!(!r.flatten().contains("has already failed"));
        assert_eq!(sess.attempts(), want);
    }
    let r = run_compress(&sess, &dead, None);
    assert!(r.is_error);
    assert!(
        r.flatten().contains("has already failed 2 times"),
        "{}",
        r.flatten()
    );
    assert_eq!(sess.attempts(), 3);
    cleanup(&sess);
}

#[test]
fn pre_sync_forwards_only_a_positive_anchor() {
    let (sess, msgs) = pressure_session("presync");
    let _ = sess.view(&msgs);
    let (cores, _) = project(&msgs);
    let est = estimate_projected_tokens(&cores, &sess.state(), sess.config());
    let comp = Compactor::new(Arc::clone(&sess));
    assert_eq!(comp.pre_sync(msgs.clone(), 0), msgs);
    assert_eq!(sess.resolve_for_test(&cores), est);
    assert_eq!(comp.pre_sync(msgs.clone(), est * 10), msgs);
    assert_eq!(sess.resolve_for_test(&cores), est * 10);
    cleanup(&sess);
}

#[derive(Debug)]
struct Msg(&'static str);

impl std::fmt::Display for Msg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for Msg {}

#[test]
fn is_overflow_err_classifies() {
    let (sess, _) = pressure_session("overflow");
    cleanup(&sess);
    let comp = Compactor::new(sess);
    assert!(!comp.is_overflow_err(&Msg("boom")));
    assert!(comp.is_overflow_err(&Msg(
        "prompt is too long: maximum context length is 50000 tokens"
    )));
}

#[test]
fn mixed_range_reports_only_net_projected_reclamation() {
    let (s, mut msgs) = pressure_session("mixed");
    msgs[0] = Message::user_text("p".repeat(12000));
    let _ = s.view(&msgs);
    let ranges = noruma_noa::parse_compress_args(&compress_args("m00001", "m00008")).ranges;
    let (r, before, after) = s.apply_compression(&ranges, "call").unwrap();
    let (cores, _) = project(&msgs);
    assert!(
        !r.blocks_created[0]
            .direct_message_ids
            .contains(&cores[0].id)
    );
    assert_eq!(
        after,
        estimate_projected_tokens(&cores, &r.state, s.config())
    );
    assert!(before - after < r.tokens_compressed);
    cleanup(&s);
}

#[test]
fn many_long_results_need_only_two_reassemblies() {
    use crate::project::REBUILDS;
    for n in [10, 50, 100] {
        let mut cfg = default_config(20_000);
        cfg.truncate.threshold = 0.0;
        let s = new_session(Options {
            archive_base_dir: tmp_dir("rebuild"),
            session_id: "s".into(),
            config: Some(cfg),
            ..Default::default()
        })
        .unwrap();
        let mut msgs = vec![Message::user_text("p".repeat(56000))];
        for i in 0..n {
            let id = format!("r{i}");
            msgs.push(Message::new(Role::Assistant, vec![tool_use(&id, "Bash")]));
            msgs.push(tool_result(&id, &"x".repeat(4096)));
        }
        REBUILDS.set(0);
        let sent = s.view(&msgs);
        assert_eq!(REBUILDS.get(), 2);
        assert_eq!(
            sent[1..]
                .iter()
                .filter(|m| m.blocks().iter().any(ContentBlock::is_tool_result))
                .count(),
            n
        );
        assert!(sent[0].text().starts_with(&"p".repeat(56000)));
        assert_eq!(estimate_messages(&sent), s.sent_tokens());
        cleanup(&s);
    }
}

#[test]
fn overflow_preview_is_not_an_assistant_response() {
    for window in [15000, 1] {
        let (s, mut msgs) = pressure_session("preview");
        msgs.truncate(13);
        let comp = Compactor::new(s.clone());
        let sent = s.view(&msgs);
        let attempts = s.attempts();
        assert!(comp.is_overflow_err(&Msg(if window == 1 {
            "input exceeds the context window of 2 tokens"
        } else {
            "input exceeds the context window of 15000 tokens"
        })));
        let retry = comp.reactive_sync(&msgs);
        assert_eq!(s.attempts(), attempts);
        assert_eq!(s.sent_tokens(), estimate_messages(&sent));
        assert_eq!(retry, window > 1);
        if retry {
            let out = s.view(&msgs);
            assert!(estimate_messages(&out) < estimate_messages(&sent));
            assert_eq!(s.attempts(), attempts);
            assert_eq!(estimate_messages(&out), s.sent_tokens());
        }
        cleanup(&s);
    }
}

#[test]
fn reactive_sync_reports_shrink_or_gives_up() {
    let (sess, msgs) = pressure_session("reactive");
    let comp = Compactor::new(Arc::clone(&sess));
    let ok = comp.reactive_sync(&msgs);
    assert!(ok, "a first reactive pass has no baseline to beat");
    cleanup(&sess);

    let (sess, _) = pressure_session("reactive-noshrink");
    let small = vec![Message::user_text("hi")];
    let _ = sess.view(&small);
    let comp = Compactor::new(Arc::clone(&sess));
    let ok = comp.reactive_sync(&small);
    assert!(!ok, "an unchanged view did not shrink");
    cleanup(&sess);
}
