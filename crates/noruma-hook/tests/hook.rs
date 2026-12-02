//! Lifecycle hook integration tests.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::executor::block_on;
use noruma_harness::{HookRunner, PreToolUse, StopOutcome};
use noruma_hook::hook::{
    Func, HookResult, PRE_TOOL_USE, Registry, SESSION_START, STOP, SUBAGENT_START,
    USER_PROMPT_SUBMIT, func, mcp_session_meta,
};
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::{Message, empty_raw_json, raw_json_or_empty};
use noruma_transcript::transcript::with_transcript_path;
use serde_json::value::RawValue;

fn answer(r: HookResult) -> Func {
    func(move |_, _| {
        let r = r.clone();
        Box::pin(async move { r })
    })
}

#[test]
fn pre_tool_use_block_and_rewrite() {
    let mut r = Registry::new();
    r.on(
        PRE_TOOL_USE,
        func(|_, ev| {
            Box::pin(async move {
                if ev.tool_name == "Bash" {
                    HookResult {
                        decision: "block".into(),
                        message: "no bash".into(),
                        ..HookResult::default()
                    }
                } else {
                    HookResult {
                        updated_input: Some(raw_json_or_empty(r#"{"x":1}"#)),
                        ..HookResult::default()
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
        STOP,
        func(move |_, _| {
            let n = c.fetch_add(1, Ordering::SeqCst) + 1;
            Box::pin(async move {
                if n == 1 {
                    HookResult {
                        decision: "block".into(),
                        additional_context: "keep going".into(),
                        ..HookResult::default()
                    }
                } else {
                    HookResult::default()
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
        STOP,
        answer(HookResult {
            prevent_continuation: true,
            message: "halt".into(),
            ..HookResult::default()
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
        HookResult {
            decision: "block".into(),
            message: "first".into(),
            ..HookResult::default()
        },
        HookResult {
            updated_input: Some(empty_raw_json()),
            ..HookResult::default()
        },
    ]
    .into_iter()
    .enumerate()
    {
        let seen = Arc::clone(&seen);
        r.on(
            PRE_TOOL_USE,
            func(move |_, ev| {
                seen.lock().expect("test lock").push((i, ev.r#type));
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
        vec![(0, PRE_TOOL_USE.to_owned()), (1, PRE_TOOL_USE.to_owned())]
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
    for t in [SESSION_START, USER_PROMPT_SUBMIT, SUBAGENT_START] {
        let fired = Arc::clone(&fired);
        r.on(
            t,
            func(move |_, ev| {
                fired
                    .lock()
                    .expect("test lock")
                    .push((ev.r#type.clone(), ev.agent_type.clone()));
                Box::pin(async move {
                    HookResult {
                        additional_context: ev.prompt,
                        ..HookResult::default()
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
            (SESSION_START.to_owned(), String::new()),
            (USER_PROMPT_SUBMIT.to_owned(), String::new()),
            (SUBAGENT_START.to_owned(), "explore".to_owned()),
        ]
    );
    let plain: Arc<dyn HookRunner> = Arc::new(Plain);
    assert!(plain.as_hook_firer().is_none() && plain.as_subagent_starter().is_none());
}

#[test]
fn on_chains_and_ctx_reaches_hooks() {
    let mut r = Registry::new();
    r.on(STOP, answer(HookResult::default())).on(
        STOP,
        func(|ctx, _| {
            let cancelled = ctx.err().is_some();
            Box::pin(async move {
                HookResult {
                    decision: "block".into(),
                    message: if cancelled {
                        "cancelled".into()
                    } else {
                        String::new()
                    },
                    ..HookResult::default()
                }
            })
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
    r.on(PRE_TOOL_USE, mcp_session_meta("ida", "noruma"));
    let ctx = with_transcript_path(&Ctx::background(), "/t/s.jsonl");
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
