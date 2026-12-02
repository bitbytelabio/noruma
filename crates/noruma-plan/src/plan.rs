//! Plan-mode controller and approval tools (`EnterPlanMode`, `ExitPlanMode`).

use std::sync::{Arc, Mutex, MutexGuard};

use noruma_llm::context::{BoxFuture, Ctx, Error, errorf};
use noruma_permission::pipeline::{self as permission, Context as PermissionContext, mode};
use noruma_tool::schema::{Value, any_strings, map, s};
use noruma_tool::tool::{self as tool, BoolFn, PermissionsFn, Spec, Tool, ToolContext, ToolResult};
use serde::Deserialize;
use serde_json::value::RawValue;

pub type Mode = String;

/// Approval decision returned by an [`Approver`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Approval {
    pub approved: bool,
    pub feedback: String,
}

/// Host plan-approval callback.
pub type Approver = Arc<dyn for<'a> Fn(&'a Ctx, &'a str) -> BoxFuture<'a, Approval> + Send + Sync>;

/// Wraps a closure as an [`Approver`].
pub fn approver<F>(f: F) -> Approver
where
    F: for<'a> Fn(&'a Ctx, &'a str) -> BoxFuture<'a, Approval> + Send + Sync + 'static,
{
    Arc::new(f)
}

#[derive(Debug)]
struct State {
    mode: Mode,
    target: Mode,
}

/// Thread-safe live permission mode of a planning session.
#[derive(Debug)]
pub struct Controller {
    mu: Mutex<State>,
}

impl Controller {
    /// Starts in `start` (`default` when empty); on approval transitions to `target` (`acceptEdits` when empty).
    pub fn new(start: &str, target: &str) -> Controller {
        let target = if target.is_empty() {
            mode::ACCEPT_EDITS
        } else {
            target
        };
        let start = if start.is_empty() {
            mode::DEFAULT
        } else {
            start
        };
        Controller {
            mu: Mutex::new(State {
                mode: start.to_owned(),
                target: target.to_owned(),
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.mu
            .lock()
            .expect("plan controller lock: no code panics while holding it")
    }

    pub fn mode(&self) -> Mode {
        self.lock().mode.clone()
    }

    pub fn in_plan(&self) -> bool {
        self.lock().mode == mode::PLAN
    }

    pub fn enter(&self) {
        let mut st = self.lock();
        if st.mode != mode::PLAN {
            st.mode = mode::PLAN.to_owned();
        }
    }

    pub(crate) fn approve(&self) {
        let mut st = self.lock();
        st.mode = st.target.clone();
    }
}

/// Returns `EnterPlanMode` and `ExitPlanMode` tools bound to `c` and `approve`.
pub fn tools(c: &Arc<Controller>, approve: Option<Approver>) -> Vec<Tool> {
    vec![enter_tool(c), exit_tool(c, approve)]
}

fn constant(v: bool) -> Option<BoolFn> {
    Some(Arc::new(move |_: &RawValue| v))
}

fn allow() -> Option<PermissionsFn> {
    Some(Arc::new(|_: &Ctx, _: &RawValue, _: &PermissionContext| {
        permission::allowed()
    }))
}

pub fn enter_tool(c: &Arc<Controller>) -> Tool {
    let c = Arc::clone(c);
    tool::build(Spec {
        name: "EnterPlanMode".into(),
        description: "Switches into plan mode: explore and design before making any changes. While in plan mode you may only use read-only tools. Draft a plan, then call ExitPlanMode to request approval.".into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            ("properties", Value::Object(map([]))),
        ])),
        read_only: constant(true),
        concurrent: constant(false),
        permissions: allow(),
        run: tool::run_fn(move |_, _, _| {
            let c = Arc::clone(&c);
            Box::pin(async move {
                c.enter();
                Ok(tool::text("Entered plan mode. Explore the codebase read-only and design a plan. Do not modify anything until your plan is approved via ExitPlanMode."))
            })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ExitIn {
    plan: String,
}

pub fn exit_tool(c: &Arc<Controller>, approve: Option<Approver>) -> Tool {
    let c = Arc::clone(c);
    tool::build(Spec {
        name: "ExitPlanMode".into(),
        description: "Call when you have finished planning and are ready to implement. Presents your plan to the user for approval; on approval you may begin making changes.".into(),
        prompt: "Provide the complete plan as concise markdown steps in `plan`. Only call this after read-only exploration is done and the plan is ready.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([(
                    "plan",
                    Value::Object(map([
                        ("type", s("string")),
                        ("description", s("The implementation plan, as markdown.")),
                    ])),
                )])),
            ),
            ("required", any_strings(&["plan"])),
        ])),
        read_only: constant(true),
        concurrent: constant(false),
        permissions: allow(),
        run: tool::run_fn(move |ctx, input, tc| {
            Box::pin(run_exit(Arc::clone(&c), approve.clone(), ctx, input, tc))
        }),
        raw_input: false,
    })
}

async fn run_exit(
    c: Arc<Controller>,
    approve: Option<Approver>,
    ctx: &Ctx,
    input: &RawValue,
    _tc: Option<&ToolContext>,
) -> Result<ToolResult, Error> {
    let input: ExitIn = serde_json::from_str(input.get()).map_err(|e| errorf(e.to_string()))?;
    if !c.in_plan() {
        return Ok(tool::text(
            "Not currently in plan mode; proceeding with implementation.",
        ));
    }
    let answer = match &approve {
        Some(f) => f(ctx, &input.plan).await,
        None => Approval {
            approved: true,
            feedback: String::new(),
        },
    };
    if answer.approved {
        c.approve();
        return Ok(tool::text(format!(
            "The user approved the plan. Plan mode is now exited — implement the approved plan:\n\n{}",
            input.plan
        )));
    }
    let mut msg = String::from("The user did NOT approve the plan.");
    if !answer.feedback.is_empty() {
        msg.push_str(" Feedback: ");
        msg.push_str(&answer.feedback);
    }
    msg.push_str(
        "\nRemain in plan mode, revise the plan accordingly, and call ExitPlanMode again when ready.",
    );
    Ok(tool::errorf(msg))
}

#[cfg(test)]
mod tests {
    use std::thread;

    use futures::executor::block_on;
    use noruma_llm::types::empty_raw_json;

    use super::*;

    fn fixed(approved: bool, feedback: &'static str) -> Approver {
        approver(move |_, _| {
            Box::pin(async move {
                Approval {
                    approved,
                    feedback: feedback.to_owned(),
                }
            })
        })
    }

    fn call(t: &Tool, input: &str) -> ToolResult {
        let input = RawValue::from_string(input.to_owned()).expect("valid json");
        block_on(t.call(&Ctx::background(), &input, Some(&ToolContext::default())))
            .expect("plan tools only fail to decode")
    }

    #[test]
    fn controller_transitions() {
        let c = Controller::new(mode::DEFAULT, mode::ACCEPT_EDITS);
        assert!(!c.in_plan(), "should not start in plan");
        c.enter();
        assert_eq!(c.mode(), mode::PLAN);
        c.approve();
        assert_eq!(c.mode(), mode::ACCEPT_EDITS);
    }

    #[test]
    fn exit_tool_approve() {
        let c = Arc::new(Controller::new(mode::PLAN, mode::ACCEPT_EDITS));
        let exit = exit_tool(&c, Some(fixed(true, "")));
        let res = call(&exit, r#"{"plan":"step 1"}"#);
        assert!(
            !res.is_error && res.flatten().contains("approved"),
            "approve result: {res:?}"
        );
        assert_eq!(c.mode(), mode::ACCEPT_EDITS);
    }

    #[test]
    fn exit_tool_reject() {
        let c = Arc::new(Controller::new(mode::PLAN, mode::ACCEPT_EDITS));
        let exit = exit_tool(&c, Some(fixed(false, "needs tests")));
        let res = call(&exit, r#"{"plan":"x"}"#);
        assert!(
            res.is_error && res.flatten().contains("needs tests"),
            "reject result: {res:?}"
        );
        assert_eq!(c.mode(), mode::PLAN, "should stay in plan");
    }

    #[test]
    fn controller_is_shared_across_threads() {
        // Start in plan: an exit that runs before any enter is a no-op, so a
        // `default` start would be observable and the assertion racy.
        let c = Arc::new(Controller::new(mode::PLAN, ""));
        let (enter, exit) = (enter_tool(&c), exit_tool(&c, None));
        thread::scope(|s| {
            for i in 0..8 {
                let (c, enter, exit) = (&c, &enter, &exit);
                s.spawn(move || {
                    for _ in 0..200 {
                        if i % 2 == 0 {
                            call(enter, "{}");
                        } else {
                            call(exit, r#"{"plan":"p"}"#);
                        }
                        let m = c.mode();
                        assert!(
                            [mode::PLAN, mode::ACCEPT_EDITS].contains(&m.as_str()),
                            "a reader saw a mode no writer set: {m:?}"
                        );
                    }
                });
            }
        });
        call(&enter, "{}");
        assert!(c.in_plan());
        call(&exit, r#"{"plan":"p"}"#);
        assert_eq!(c.mode(), mode::ACCEPT_EDITS);
    }

    #[test]
    fn approver_runs_without_holding_the_mode_lock() {
        let c = Arc::new(Controller::new(mode::PLAN, ""));
        let probe = Arc::clone(&c);
        let exit = exit_tool(
            &c,
            Some(approver(move |_, _| {
                let seen = probe.mode();
                Box::pin(async move {
                    Approval {
                        approved: seen == mode::PLAN,
                        feedback: String::new(),
                    }
                })
            })),
        );
        let res = call(&exit, r#"{"plan":"p"}"#);
        assert!(!res.is_error, "approver saw the plan mode: {res:?}");
        assert_eq!(c.mode(), mode::ACCEPT_EDITS);
    }

    #[test]
    fn tools_have_expected_metadata() {
        let c = Arc::new(Controller::new("", ""));
        let ts = tools(&c, None);
        let names: Vec<&str> = ts.iter().map(|t| t.name()).collect();
        assert_eq!(names, ["EnterPlanMode", "ExitPlanMode"]);
        let pc = PermissionContext {
            mode: mode::PLAN.into(),
            ..PermissionContext::default()
        };
        let input = empty_raw_json();
        for t in &ts {
            assert!(
                t.is_read_only(&input) && !t.is_concurrency_safe(&input) && !t.accepts_raw_input()
            );
            assert_eq!(
                t.check_permissions(&Ctx::background(), &input, &pc),
                permission::allowed()
            );
        }
    }
}
