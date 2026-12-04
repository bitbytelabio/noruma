//! Permission pipeline unit tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use noruma_permission::pipeline::{Behavior, Context, Decision, PermissionMode, Request, evaluate};
use serde_json::value::RawValue;

fn req(tool: &str, read_only: bool, mode: PermissionMode) -> Request {
    Request {
        tool_name: tool.to_owned(),
        is_read_only: read_only,
        ctx: Context {
            mode,
            ..Context::default()
        },
        ..Request::default()
    }
}

#[test]
fn permission_rules_and_modes() {
    let mut r = req("Bash", false, PermissionMode::BypassPermissions);
    r.ctx.disallowed = vec!["Bash".to_owned()];
    assert_eq!(evaluate(&r).behavior, Behavior::Deny, "deny beats bypass");
    assert_eq!(
        evaluate(&req("Read", true, PermissionMode::Default)).behavior,
        Behavior::Allow
    );
    assert_eq!(
        evaluate(&req("Write", false, PermissionMode::Plan)).behavior,
        Behavior::Deny
    );
    assert_eq!(
        evaluate(&req("Edit", false, PermissionMode::AcceptEdits)).behavior,
        Behavior::Allow
    );
    let mut r = req("Bash", false, PermissionMode::Default);
    r.ctx.allowed = vec!["Bash(git:*)".to_owned()];
    assert_eq!(evaluate(&r).behavior, Behavior::Allow, "paren rule matches");
}

#[test]
fn ask_reaches_callback() {
    let called = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&called);
    let mut r = req("Bash", false, PermissionMode::Default);
    r.tool_decision = Some(Decision::ask("?"));
    r.ask = Some(Arc::new(move |_: &str, _: &RawValue, _: &Context| {
        seen.store(true, Ordering::Relaxed);
        Decision::allow()
    }));
    assert_eq!(evaluate(&r).behavior, Behavior::Allow);
    assert!(called.load(Ordering::Relaxed), "callback was not called");
}
