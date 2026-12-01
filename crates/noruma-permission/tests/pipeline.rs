//! Permission pipeline unit tests.

use std::sync::Arc;

use noruma_permission::pipeline::{
    ALLOW, Context, DENY, Request, allowed, ask_user, evaluate, mode,
};
use serde_json::value::RawValue;

fn req(tool: &str, read_only: bool, mode: &str) -> Request {
    Request {
        tool_name: tool.to_owned(),
        is_read_only: read_only,
        ctx: Context {
            mode: mode.to_owned(),
            ..Context::default()
        },
        ..Request::default()
    }
}

#[test]
fn permission_rules_and_modes() {
    let mut r = req("Bash", false, mode::BYPASS);
    r.ctx.disallowed = vec!["Bash".to_owned()];
    assert_eq!(evaluate(&r).behavior, DENY, "deny beats bypass");
    assert_eq!(evaluate(&req("Read", true, mode::DEFAULT)).behavior, ALLOW);
    assert_eq!(evaluate(&req("Write", false, mode::PLAN)).behavior, DENY);
    assert_eq!(
        evaluate(&req("Edit", false, mode::ACCEPT_EDITS)).behavior,
        ALLOW
    );
    let mut r = req("Bash", false, mode::DEFAULT);
    r.ctx.allowed = vec!["Bash(git:*)".to_owned()];
    assert_eq!(evaluate(&r).behavior, ALLOW, "paren rule matches");
}

#[test]
fn ask_reaches_callback() {
    let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen = Arc::clone(&called);
    let mut r = req("Bash", false, mode::DEFAULT);
    r.tool_decision = ask_user("?");
    r.ask = Some(Arc::new(move |_: &str, _: &RawValue, _: &Context| {
        seen.store(true, std::sync::atomic::Ordering::Relaxed);
        allowed()
    }));
    assert_eq!(evaluate(&r).behavior, ALLOW);
    assert!(
        called.load(std::sync::atomic::Ordering::Relaxed),
        "callback was not called"
    );
}
