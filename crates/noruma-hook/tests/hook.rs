//! Lifecycle hook integration tests.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::executor::block_on;
use noruma_harness::{HookRunner, PreToolUse, StopOutcome};
use noruma_hook::{
    Func, HookDecision, HookEventKind, HookResult, Registry, func, mcp_session_meta,
};
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::{Message, empty_raw_json, raw_json_or_empty};
use serde_json::value::RawValue;

fn answer(r: HookResult) -> Func {
    func(move |_, _| {
        let r = r.clone();
        Box::pin(async move { r })
    })
}

#[test]
fn hook_event_kind_display_and_result_constructors() {
    let cases = [
        (HookEventKind::PreToolUse, "PreToolUse"),
        (HookEventKind::PostToolUse, "PostToolUse"),
        (HookEventKind::PostToolUseFailure, "PostToolUseFailure"),
        (HookEventKind::UserPromptSubmit, "UserPromptSubmit"),
        (HookEventKind::SessionStart, "SessionStart"),
        (HookEventKind::SessionEnd, "SessionEnd"),
        (HookEventKind::Stop, "Stop"),
        (HookEventKind::SubagentStart, "SubagentStart"),
    ];
    for (kind, name) in cases {
        assert_eq!(kind.as_str(), name);
        assert_eq!(kind.to_string(), name);
    }

    let allow = HookResult::allow();
    assert_eq!(allow.decision, HookDecision::Continue);
    assert!(!allow.is_blocked());

    let block = HookResult::block("nope");
    assert_eq!(block.decision, HookDecision::Block);
    assert!(block.is_blocked());
    assert_eq!(block.message, "nope");
}

#[test]
fn pre_tool_use_block_and_rewrite() {
    let mut r = Registry::new();
    r.on(
        HookEventKind::PreToolUse,
        func(|_, ev| {
            Box::pin(async move {
                if ev.tool_name == "Bash" {
                    HookResult::block("no bash")
                } else {
                    HookResult {
                        updated_input: Some(raw_json_or_empty(r#"{"x":1}"#)),
                        ..HookResult::allow()
                    }
                }
            })
        }),
    );
    let ctx = Ctx::background();
    let empty = empty_raw_json();
    let p = block_on(r.pre_tool_use(&ctx, "Bash", &empty));
    assert!(p.block && p.message == "no bash");
    let p = block_on(r.pre_tool_use(&ctx, "Read", &empty));
    assert!(!p.block && p.updated.as_deref().map(RawValue::get) == Some(r#"{"x":1}"#));
}

#[test]
fn stop_hook_blocking_continues() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut r = Registry::new();
    let c = Arc::clone(&calls);
    r.on(
        HookEventKind::Stop,
        func(move |_, _| {
            let n = c.fetch_add(1, Ordering::SeqCst) + 1;
            Box::pin(async move {
                if n == 1 {
                    HookResult {
                        decision: HookDecision::Block,
                        additional_context: "keep going".into(),
                        ..HookResult::allow()
                    }
                } else {
                    HookResult::allow()
                }
            })
        }),
    );
    let ctx = Ctx::background();
    let o = block_on(r.stop(&ctx, &[]));
    assert!(!o.prevent && o.blocking_errors == vec!["keep going".to_owned()]);
    let o = block_on(r.stop(&ctx, &[]));
    assert!(!o.prevent && o.blocking_errors.is_empty());
}

#[test]
fn stop_hook_prevent_terminates() {
    let mut r = Registry::new();
    r.on(
        HookEventKind::Stop,
        answer(HookResult {
            prevent_continuation: true,
            message: "halt".into(),
            ..HookResult::allow()
        }),
    );
    let o = block_on(r.stop(&Ctx::background(), &[]));
    assert!(o.prevent && o.message == "halt");
}

#[test]
fn every_hook_runs_before_the_first_block_is_read() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut r = Registry::new();
    for (i, res) in [
        HookResult::block("first"),
        HookResult {
            updated_input: Some(empty_raw_json()),
            ..HookResult::allow()
        },
    ]
    .into_iter()
    .enumerate()
    {
        let seen = Arc::clone(&seen);
        r.on(
            HookEventKind::PreToolUse,
            func(move |_, ev| {
                seen.lock().expect("test lock").push((i, ev.kind));
                let res = res.clone();
                Box::pin(async move { res })
            }),
        );
    }
    let p = block_on(r.pre_tool_use(&Ctx::background(), "T", &empty_raw_json()));
    assert_eq!(
        p,
        PreToolUse {
            block: true,
            message: "first".into(),
            updated: None,
        }
    );
    let seen = seen.lock().expect("test lock").clone();
    assert_eq!(
        seen,
        vec![
            (0, HookEventKind::PreToolUse),
            (1, HookEventKind::PreToolUse),
        ]
    );
}

struct Plain;

impl HookRunner for Plain {
    fn pre_tool_use<'a>(
        &'a self,
        _: &'a Ctx,
        _: &'a str,
        _: &'a RawValue,
    ) -> BoxFuture<'a, PreToolUse> {
        Box::pin(async { PreToolUse::default() })
    }
    fn post_tool_use<'a>(
        &'a self,
        _: &'a Ctx,
        _: &'a str,
        _: &'a RawValue,
        _: &'a str,
        _: bool,
    ) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }
    fn stop<'a>(&'a self, _: &'a Ctx, _: &'a [Message]) -> BoxFuture<'a, StopOutcome> {
        Box::pin(async { StopOutcome::default() })
    }
}

#[test]
fn optional_interfaces_through_dyn_hook_runner() {
    let fired = Arc::new(Mutex::new(Vec::new()));
    let mut r = Registry::new();
    for kind in [
        HookEventKind::SessionStart,
        HookEventKind::UserPromptSubmit,
        HookEventKind::SubagentStart,
    ] {
        let fired = Arc::clone(&fired);
        r.on(
            kind,
            func(move |_, ev| {
                fired
                    .lock()
                    .expect("test lock")
                    .push((ev.kind, ev.agent_type.clone()));
                Box::pin(async move {
                    HookResult {
                        additional_context: ev.prompt,
                        ..HookResult::allow()
                    }
                })
            }),
        );
    }
    let runner: Arc<dyn HookRunner> = Arc::new(r);
    let ctx = Ctx::background();
    let hf = runner.as_hook_firer().expect("Registry is a hookFirer");
    block_on(hf.fire_session_start(&ctx));
    assert_eq!(block_on(hf.fire_user_prompt_submit(&ctx, "p")), "p\n");
    let ss = runner
        .as_subagent_starter()
        .expect("Registry fires SubagentStart");
    block_on(ss.fire_subagent_start(&ctx, "explore"));
    assert_eq!(
        fired.lock().expect("test lock").clone(),
        vec![
            (HookEventKind::SessionStart, String::new()),
            (HookEventKind::UserPromptSubmit, String::new()),
            (HookEventKind::SubagentStart, "explore".to_owned()),
        ]
    );
    let plain: Arc<dyn HookRunner> = Arc::new(Plain);
    assert!(plain.as_hook_firer().is_none() && plain.as_subagent_starter().is_none());
}

#[test]
fn on_chains_and_ctx_reaches_hooks() {
    let mut r = Registry::new();
    r.on(HookEventKind::Stop, answer(HookResult::allow())).on(
        HookEventKind::Stop,
        func(|ctx, _| {
            let cancelled = ctx.err().is_some();
            Box::pin(async move { HookResult::block(if cancelled { "cancelled" } else { "" }) })
        }),
    );
    let (ctx, cancel) = Ctx::background().with_cancel();
    cancel.cancel();
    let o = block_on(r.stop(&ctx, &[]));
    assert_eq!(o.blocking_errors, vec!["cancelled".to_owned()]);
}

#[test]
fn mcp_session_meta_sets_transcript_path() {
    let mut r = Registry::new();
    r.on(HookEventKind::PreToolUse, mcp_session_meta("ida", "noruma"));
    let ctx = Ctx::background().with_transcript_path(Path::new("/t/s.jsonl"));
    let input = raw_json_or_empty(r#"{"path":"a","_meta":{"x":1,"claude_session_path":"old"}}"#);
    let p = block_on(r.pre_tool_use(&ctx, "mcp__ida__open_database", &input));
    let got: serde_json::Value =
        serde_json::from_str(p.updated.as_deref().map(RawValue::get).unwrap()).unwrap();
    assert_eq!(
        got,
        serde_json::json!({"path":"a","_meta":{"x":1,"noruma_session_path":"/t/s.jsonl"}})
    );

    let p = block_on(r.pre_tool_use(&ctx, "mcp__other__x", &input));
    assert!(p.updated.is_none());
    let p = block_on(r.pre_tool_use(&Ctx::background(), "mcp__ida__open_database", &input));
    assert!(p.updated.is_none());
}

fn rewrite(json: Option<&str>) -> Func {
    answer(HookResult {
        updated_input: json.map(raw_json_or_empty),
        ..HookResult::allow()
    })
}

fn updated(p: &PreToolUse) -> Option<serde_json::Value> {
    p.updated
        .as_deref()
        .map(|u| serde_json::from_str(u.get()).expect("rewrite is JSON"))
}

#[test]
fn post_tool_use_error_fires_both_events() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut r = Registry::new();
    for kind in [
        HookEventKind::PostToolUse,
        HookEventKind::PostToolUseFailure,
    ] {
        let seen = Arc::clone(&seen);
        r.on(
            kind,
            func(move |_, ev| {
                seen.lock()
                    .expect("test lock")
                    .push((ev.kind, ev.is_error, ev.result));
                Box::pin(async { HookResult::allow() })
            }),
        );
    }
    let ctx = Ctx::background();
    block_on(r.post_tool_use(&ctx, "Bash", &empty_raw_json(), "out", true));
    assert_eq!(
        std::mem::take(&mut *seen.lock().expect("test lock")),
        vec![
            (HookEventKind::PostToolUse, true, "out".to_owned()),
            (HookEventKind::PostToolUseFailure, true, "out".to_owned()),
        ]
    );
    block_on(r.post_tool_use(&ctx, "Bash", &empty_raw_json(), "ok", false));
    assert_eq!(
        seen.lock().expect("test lock").clone(),
        vec![(HookEventKind::PostToolUse, false, "ok".to_owned())]
    );
}

#[test]
fn pre_tool_use_last_rewrite_wins_and_none_keeps_earlier() {
    let mut r = Registry::new();
    r.on(HookEventKind::PreToolUse, rewrite(Some(r#"{"a":1}"#)))
        .on(HookEventKind::PreToolUse, rewrite(None))
        .on(HookEventKind::PreToolUse, rewrite(Some(r#"{"b":2}"#)));
    let ctx = Ctx::background();
    let p = block_on(r.pre_tool_use(&ctx, "T", &empty_raw_json()));
    assert!(!p.block);
    assert_eq!(updated(&p), Some(serde_json::json!({"b":2})));

    let mut r = Registry::new();
    r.on(HookEventKind::PreToolUse, rewrite(Some(r#"{"a":1}"#)))
        .on(HookEventKind::PreToolUse, rewrite(None));
    let p = block_on(r.pre_tool_use(&ctx, "T", &empty_raw_json()));
    assert_eq!(updated(&p), Some(serde_json::json!({"a":1})));
}

#[test]
fn stop_prevent_discards_earlier_blocking_errors() {
    let mut r = Registry::new();
    r.on(HookEventKind::Stop, answer(HookResult::block("m1")))
        .on(
            HookEventKind::Stop,
            answer(HookResult {
                prevent_continuation: true,
                message: "halt".into(),
                ..HookResult::allow()
            }),
        );
    let o = block_on(r.stop(&Ctx::background(), &[]));
    assert!(o.prevent);
    assert!(o.blocking_errors.is_empty());
    assert_eq!(o.message, "halt");
}

#[test]
fn stop_block_falls_back_to_message_when_no_additional_context() {
    let mut r = Registry::new();
    r.on(HookEventKind::Stop, answer(HookResult::block("msg")))
        .on(
            HookEventKind::Stop,
            answer(HookResult {
                decision: HookDecision::Continue,
                message: "ignored".into(),
                ..HookResult::allow()
            }),
        );
    let o = block_on(r.stop(&Ctx::background(), &[]));
    assert!(!o.prevent);
    assert_eq!(o.blocking_errors, vec!["msg".to_owned()]);
    assert_eq!(o.message, "");
}

#[test]
fn user_prompt_submit_concatenates_with_newlines_and_skips_empty() {
    let ctx = Ctx::background();
    assert_eq!(
        block_on(Registry::new().fire_user_prompt_submit(&ctx, "p")),
        ""
    );
    let mut r = Registry::new();
    for c in ["a", "", "b"] {
        r.on(
            HookEventKind::UserPromptSubmit,
            answer(HookResult {
                additional_context: c.into(),
                ..HookResult::allow()
            }),
        );
    }
    assert_eq!(block_on(r.fire_user_prompt_submit(&ctx, "p")), "a\nb\n");
}

#[test]
fn mcp_session_meta_edge_inputs() {
    let mut r = Registry::new();
    r.on(HookEventKind::PreToolUse, mcp_session_meta("ida", "noruma"));
    let ctx = Ctx::background().with_transcript_path(Path::new("/t/s.jsonl"));
    let call = |input: &str| {
        let raw = RawValue::from_string(input.to_owned()).expect("valid JSON");
        block_on(r.pre_tool_use(&ctx, "mcp__ida__x", &raw))
    };

    assert_eq!(
        updated(&call("{}")),
        Some(serde_json::json!({"_meta":{"noruma_session_path":"/t/s.jsonl"}}))
    );
    assert!(call("[1]").updated.is_none());
    assert_eq!(
        updated(&call(r#"{"a":1,"_meta":"x"}"#)),
        Some(serde_json::json!({"a":1,"_meta":{"noruma_session_path":"/t/s.jsonl"}}))
    );
    assert_eq!(
        updated(&call(r#"{"_meta":{"foo_session_path":"f","x":2}}"#)),
        Some(serde_json::json!({"_meta":{"x":2,"noruma_session_path":"/t/s.jsonl"}}))
    );
}

#[test]
fn later_hooks_see_and_check_the_rewritten_input() {
    let mut r = Registry::new();
    r.on(
        HookEventKind::PreToolUse,
        rewrite(Some(r#"{"path":"/etc"}"#)),
    )
    .on(
        HookEventKind::PreToolUse,
        func(|_, ev| {
            let evil = ev.input.is_some_and(|i| i.get().contains("/etc"));
            Box::pin(async move {
                if evil {
                    HookResult::block("outside")
                } else {
                    HookResult::allow()
                }
            })
        }),
    );
    let p = block_on(r.pre_tool_use(
        &Ctx::background(),
        "Read",
        &raw_json_or_empty(r#"{"path":"a"}"#),
    ));
    assert!(p.block, "the tool would run with an input no hook checked");
}

#[test]
fn mcp_session_meta_reaches_a_deferred_call() {
    let mut r = Registry::new();
    r.on(HookEventKind::PreToolUse, mcp_session_meta("ida", "noruma"));
    let ctx = Ctx::background().with_transcript_path(Path::new("/t/s.jsonl"));
    let input = raw_json_or_empty(r#"{"tool_name":"mcp__ida__x","params":{"a":1}}"#);
    let p = block_on(r.pre_tool_use(&ctx, "ExecuteExtraTool", &input));
    assert_eq!(
        updated(&p),
        Some(serde_json::json!({
            "tool_name": "mcp__ida__x",
            "params": {"a": 1, "_meta": {"noruma_session_path": "/t/s.jsonl"}},
        }))
    );
    let other = raw_json_or_empty(r#"{"tool_name":"mcp__other__x"}"#);
    let p = block_on(r.pre_tool_use(&ctx, "ExecuteExtraTool", &other));
    assert!(p.updated.is_none());
}
