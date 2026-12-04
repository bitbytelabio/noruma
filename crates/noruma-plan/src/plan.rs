//! Plan-mode controller and approval tools (`EnterPlanMode`, `ExitPlanMode`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use noruma_llm::context::{BoxFuture, Ctx};
use noruma_permission::PermissionMode;
use noruma_tool::Result as ToolResultErr;
use noruma_tool::input::decode;
use noruma_tool::schema::{Value, any_strings, map, s};
use noruma_tool::tool::{
    self as tool, Spec, Tool, ToolContext, ToolResult, allow_read_only, constant,
};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::goal::{GoalController, GoalDefaults, GoalSpec};

/// Re-exported permission mode type for plan transitions.
pub type Mode = PermissionMode;

const MODE_DEFAULT: u8 = 0;
const MODE_ACCEPT_EDITS: u8 = 1;
const MODE_BYPASS: u8 = 2;
const MODE_PLAN: u8 = 3;
const MODE_DONT_ASK: u8 = 4;
const MODE_AUTO: u8 = 5;

const fn encode_mode(m: PermissionMode) -> u8 {
    match m {
        PermissionMode::Default => MODE_DEFAULT,
        PermissionMode::AcceptEdits => MODE_ACCEPT_EDITS,
        PermissionMode::BypassPermissions => MODE_BYPASS,
        PermissionMode::Plan => MODE_PLAN,
        PermissionMode::DontAsk => MODE_DONT_ASK,
        PermissionMode::Auto => MODE_AUTO,
        _ => MODE_DEFAULT,
    }
}

const fn decode_mode(raw: u8) -> PermissionMode {
    match raw {
        MODE_ACCEPT_EDITS => PermissionMode::AcceptEdits,
        MODE_BYPASS => PermissionMode::BypassPermissions,
        MODE_PLAN => PermissionMode::Plan,
        MODE_DONT_ASK => PermissionMode::DontAsk,
        MODE_AUTO => PermissionMode::Auto,
        _ => PermissionMode::Default,
    }
}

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

/// Lock-free live permission mode of a planning session.
#[derive(Debug)]
pub struct Controller {
    mode: AtomicU8,
    target: PermissionMode,
}

impl Default for Controller {
    fn default() -> Self {
        Self::new(PermissionMode::Default, PermissionMode::AcceptEdits)
    }
}

impl Controller {
    /// Starts in `start`; on plan approval transitions to `target`.
    #[must_use]
    pub const fn new(start: PermissionMode, target: PermissionMode) -> Self {
        Self {
            mode: AtomicU8::new(encode_mode(start)),
            target,
        }
    }

    /// Current live permission mode.
    #[must_use]
    pub fn mode(&self) -> PermissionMode {
        decode_mode(self.mode.load(Ordering::Acquire))
    }

    /// Returns `true` when currently in [`PermissionMode::Plan`].
    #[must_use]
    pub fn in_plan(&self) -> bool {
        self.mode() == PermissionMode::Plan
    }

    /// Transitions into [`PermissionMode::Plan`].
    pub fn enter(&self) {
        self.mode.store(MODE_PLAN, Ordering::Release);
    }

    pub(crate) fn approve(&self) {
        self.mode.store(encode_mode(self.target), Ordering::Release);
    }
}

/// Returns `EnterPlanMode` and `ExitPlanMode` tools bound to `c` and `approve`.
#[must_use]
pub fn tools(c: &Arc<Controller>, approve: Option<Approver>) -> Vec<Tool> {
    vec![enter_tool(c), exit_tool(c, approve)]
}

/// Returns `EnterPlanMode` and `ExitPlanMode` bound to `c`, `approve`, and an optional
/// [`GoalController`] that is automatically activated with the approved plan + criteria on exit.
#[must_use]
pub fn tools_with_goal(
    c: &Arc<Controller>,
    approve: Option<Approver>,
    goal: Option<Arc<GoalController>>,
    defaults: GoalDefaults,
) -> Vec<Tool> {
    vec![
        enter_tool(c),
        exit_tool_with_goal(c, approve, goal, defaults),
    ]
}

#[must_use]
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
        permissions: allow_read_only(),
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
    criteria: Vec<String>,
}

#[must_use]
pub fn exit_tool(c: &Arc<Controller>, approve: Option<Approver>) -> Tool {
    exit_tool_with_goal(c, approve, None, GoalDefaults::default())
}

/// [`exit_tool`] that optionally activates `goal` upon plan approval (Plan → Goal handoff).
#[must_use]
pub fn exit_tool_with_goal(
    c: &Arc<Controller>,
    approve: Option<Approver>,
    goal: Option<Arc<GoalController>>,
    defaults: GoalDefaults,
) -> Tool {
    let c = Arc::clone(c);
    let has_goal = goal.is_some();
    let prompt = if has_goal {
        "Provide the complete plan as concise markdown steps in `plan` and concrete, checkable verification criteria in `criteria`. Upon approval, autonomous Goal Mode activates until all criteria are verified and CompleteGoal is called."
    } else {
        "Provide the complete plan as concise markdown steps in `plan`. Only call this after read-only exploration is done and the plan is ready."
    };
    tool::build(Spec {
        name: "ExitPlanMode".into(),
        description: "Call when you have finished planning and are ready to implement. Presents your plan to the user for approval; on approval you may begin making changes.".into(),
        prompt: prompt.into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "plan",
                        Value::Object(map([
                            ("type", s("string")),
                            ("description", s("The implementation plan, as markdown.")),
                        ])),
                    ),
                    (
                        "criteria",
                        Value::Object(map([
                            ("type", s("array")),
                            ("items", Value::Object(map([("type", s("string"))]))),
                            (
                                "description",
                                s("Optional concrete verification criteria to enforce in Goal Mode after approval."),
                            ),
                        ])),
                    ),
                ])),
            ),
            ("required", any_strings(&["plan"])),
        ])),
        read_only: constant(true),
        concurrent: constant(false),
        permissions: allow_read_only(),
        run: tool::run_fn(move |ctx, input, tc| {
            Box::pin(run_exit(
                Arc::clone(&c),
                approve.clone(),
                goal.clone(),
                defaults,
                ctx,
                input,
                tc,
            ))
        }),
        raw_input: false,
    })
}

async fn run_exit(
    c: Arc<Controller>,
    approve: Option<Approver>,
    goal: Option<Arc<GoalController>>,
    defaults: GoalDefaults,
    ctx: &Ctx,
    input: &RawValue,
    _tc: Option<&ToolContext>,
) -> ToolResultErr<ToolResult> {
    let input: ExitIn = decode(input)?;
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
        if let Some(g) = &goal {
            g.activate(GoalSpec {
                objective: input.plan.clone(),
                criteria: input.criteria.clone(),
                defaults,
            });
            return Ok(tool::text(format!(
                "The user approved the plan. Plan mode is now exited and autonomous Goal Mode is ACTIVE — execute the approved plan continuously, verify all criteria with observed evidence, and call CompleteGoal when finished:\n\n{}",
                input.plan
            )));
        }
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
    Ok(tool::error_result(msg))
}

#[cfg(test)]
mod tests {
    use std::thread;

    use futures::executor::block_on;
    use noruma_llm::types::empty_raw_json;
    use noruma_permission::Decision;
    use noruma_permission::pipeline::Context as PermissionContext;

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
        let c = Controller::new(PermissionMode::Default, PermissionMode::AcceptEdits);
        assert!(!c.in_plan(), "should not start in plan");
        c.enter();
        assert_eq!(c.mode(), PermissionMode::Plan);
        c.approve();
        assert_eq!(c.mode(), PermissionMode::AcceptEdits);
    }

    #[test]
    fn exit_tool_approve() {
        let c = Arc::new(Controller::new(
            PermissionMode::Plan,
            PermissionMode::AcceptEdits,
        ));
        let exit = exit_tool(&c, Some(fixed(true, "")));
        let res = call(&exit, r#"{"plan":"step 1"}"#);
        assert!(
            !res.is_error && res.flatten().contains("approved"),
            "approve result: {res:?}"
        );
        assert_eq!(c.mode(), PermissionMode::AcceptEdits);
    }

    #[test]
    fn exit_tool_reject() {
        let c = Arc::new(Controller::new(
            PermissionMode::Plan,
            PermissionMode::AcceptEdits,
        ));
        let exit = exit_tool(&c, Some(fixed(false, "needs tests")));
        let res = call(&exit, r#"{"plan":"x"}"#);
        assert!(
            res.is_error && res.flatten().contains("needs tests"),
            "reject result: {res:?}"
        );
        assert_eq!(c.mode(), PermissionMode::Plan, "should stay in plan");
    }

    #[test]
    fn controller_is_shared_across_threads() {
        let c = Arc::new(Controller::new(
            PermissionMode::Plan,
            PermissionMode::AcceptEdits,
        ));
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
                            [PermissionMode::Plan, PermissionMode::AcceptEdits].contains(&m),
                            "a reader saw a mode no writer set: {m:?}"
                        );
                    }
                });
            }
        });
        call(&enter, "{}");
        assert!(c.in_plan());
        call(&exit, r#"{"plan":"p"}"#);
        assert_eq!(c.mode(), PermissionMode::AcceptEdits);
    }

    #[test]
    fn approver_runs_without_holding_a_lock() {
        let c = Arc::new(Controller::new(
            PermissionMode::Plan,
            PermissionMode::AcceptEdits,
        ));
        let probe = Arc::clone(&c);
        let exit = exit_tool(
            &c,
            Some(approver(move |_, _| {
                let seen = probe.mode();
                Box::pin(async move {
                    Approval {
                        approved: seen == PermissionMode::Plan,
                        feedback: String::new(),
                    }
                })
            })),
        );
        let res = call(&exit, r#"{"plan":"p"}"#);
        assert!(!res.is_error, "approver saw the plan mode: {res:?}");
        assert_eq!(c.mode(), PermissionMode::AcceptEdits);
    }

    #[test]
    fn tools_have_expected_metadata() {
        let c = Arc::new(Controller::default());
        let ts = tools(&c, None);
        let names: Vec<&str> = ts.iter().map(|t| t.name()).collect();
        assert_eq!(names, ["EnterPlanMode", "ExitPlanMode"]);
        let pc = PermissionContext {
            mode: PermissionMode::Plan,
            ..PermissionContext::default()
        };
        let input = empty_raw_json();
        for t in &ts {
            assert!(
                t.is_read_only(&input) && !t.is_concurrency_safe(&input) && !t.accepts_raw_input()
            );
            assert_eq!(
                t.check_permissions(&Ctx::background(), &input, &pc),
                Decision::allow()
            );
        }
    }
}
