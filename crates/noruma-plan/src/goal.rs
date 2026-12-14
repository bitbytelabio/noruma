//! Autonomous goal-mode controller, verifier hook, and `CompleteGoal` tool (`agy /goal` style).
//!
//! While a goal is [`GoalStatus::Active`], [`GoalController`] implements
//! [`noruma_harness::GoalGate`] to intercept premature stops (`tool_uses == 0`), inject a
//! structured continuation reminder containing the objective and verification criteria, and drive
//! the agent until it verifies completion through `CompleteGoal` (and any host [`GoalVerifier`]),
//! declares the goal blocked, or exhausts its continuation budget.

use std::fmt::Write as _;
use std::sync::{Arc, Mutex, MutexGuard};

use noruma_harness::{GoalGate, GoalStopDecision, TerminalReason};
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::Message;
use noruma_tool::Result as ToolResultErr;
use noruma_tool::input::decode;
use noruma_tool::schema::{Value, any_strings, map, prop, s};
use noruma_tool::tool::{
    self as tool, Spec, Tool, ToolContext, ToolResult, allow_read_only, constant,
};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

/// Default cap on consecutive stop attempts without tool calls.
pub const DEFAULT_MAX_NUDGES: usize = 5;
/// Default cap on total continuation nudges across one goal.
pub const DEFAULT_MAX_TOTAL_NUDGES: usize = 20;
/// Default cap on failed host verifier attempts before blocking.
pub const DEFAULT_MAX_VERIFICATIONS: usize = 10;

/// Reusable default bounds for goals activated dynamically (e.g. from `ExitPlanMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GoalDefaults {
    /// Maximum consecutive no-tool stop attempts before `TerminalReason::GoalBudgetExhausted`.
    pub max_nudges: usize,
    /// Maximum total nudges across the entire goal.
    pub max_total_nudges: usize,
    /// Maximum failed host verifier invocations before transitioning to [`GoalStatus::Blocked`].
    pub max_verifications: usize,
    /// Require the model to invoke `CompleteGoal` explicitly (default `true`, matching `agy`).
    /// When `false` and a [`GoalVerifier`] is set, the verifier also runs automatically on stop.
    pub require_explicit_complete: bool,
}

impl Default for GoalDefaults {
    fn default() -> Self {
        Self {
            max_nudges: DEFAULT_MAX_NUDGES,
            max_total_nudges: DEFAULT_MAX_TOTAL_NUDGES,
            max_verifications: DEFAULT_MAX_VERIFICATIONS,
            require_explicit_complete: true,
        }
    }
}

/// Specification of one autonomous goal run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalSpec {
    /// Target objective (plain text or approved plan markdown).
    pub objective: String,
    /// Concrete, checkable verification criteria proving the objective is met.
    #[serde(default)]
    pub criteria: Vec<String>,
    /// Continuation and verification limits.
    #[serde(flatten)]
    pub defaults: GoalDefaults,
}

impl GoalSpec {
    /// Creates a [`GoalSpec`] with default continuation bounds.
    #[must_use]
    pub fn new(objective: impl Into<String>, criteria: Vec<String>) -> Self {
        Self {
            objective: objective.into(),
            criteria,
            defaults: GoalDefaults::default(),
        }
    }
}

/// Lifecycle state of a goal.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum GoalStatus {
    /// No goal is currently active.
    #[default]
    Inactive,
    /// Goal is actively driving the harness loop.
    Active,
    /// Goal was completed and passed verification.
    Completed { summary: String, evidence: String },
    /// Goal was declared blocked / unachievable (by agent or verifier).
    Blocked { reason: String },
}

/// Immutable snapshot handed to [`GoalVerifier`] and callers inspecting goal progress.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GoalSnapshot {
    pub objective: String,
    pub criteria: Vec<String>,
    pub status: GoalStatus,
    pub consecutive_nudges: usize,
    pub total_nudges: usize,
    pub verifications: usize,
    /// Agent-provided summary from `CompleteGoal` (or last assistant text when auto-verifying).
    pub candidate_summary: String,
    /// Agent-provided evidence from `CompleteGoal`.
    pub candidate_evidence: String,
}

/// Verdict returned by a host [`GoalVerifier`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerificationOutcome {
    /// All criteria passed verification.
    Passed { notes: String },
    /// Criteria not yet satisfied; `feedback` is returned to the agent so it can fix and retry.
    Failed { feedback: String },
    /// Hard blocker making the goal unachievable; stops the goal loop cleanly.
    Blocked { reason: String },
}

/// Host callback verifying whether a goal's criteria are truly satisfied (e.g. running tests,
/// checking target artifacts, or invoking an evaluator).
pub type GoalVerifier = Arc<
    dyn for<'a> Fn(&'a Ctx, &'a GoalSnapshot) -> BoxFuture<'a, VerificationOutcome> + Send + Sync,
>;

/// Wraps an async closure as a [`GoalVerifier`].
#[must_use]
pub fn goal_verifier<F>(f: F) -> GoalVerifier
where
    F: for<'a> Fn(&'a Ctx, &'a GoalSnapshot) -> BoxFuture<'a, VerificationOutcome>
        + Send
        + Sync
        + 'static,
{
    Arc::new(f)
}

#[derive(Default)]
struct GoalInner {
    generation: u64,
    spec: Option<GoalSpec>,
    status: GoalStatus,
    consecutive_nudges: usize,
    total_nudges: usize,
    verifications: usize,
    /// Prevents a previously reported `Blocked` state from re-terminating later prompts.
    blocked_reported: bool,
    completion_reported: bool,
}

/// Thread-safe goal-mode controller shared between `CompleteGoal`, `ExitPlanMode`, `Session`, and
/// `noruma-harness`.
pub struct GoalController {
    inner: Mutex<GoalInner>,
    verifier: Option<GoalVerifier>,
}

impl std::fmt::Debug for GoalController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let g = self.lock();
        f.debug_struct("GoalController")
            .field("status", &g.status)
            .field("total_nudges", &g.total_nudges)
            .field("verifications", &g.verifications)
            .field("has_verifier", &self.verifier.is_some())
            .finish()
    }
}

impl Default for GoalController {
    fn default() -> Self {
        Self::new(None)
    }
}

impl GoalController {
    /// Creates an inactive [`GoalController`] with an optional host [`GoalVerifier`].
    #[must_use]
    pub fn new(verifier: Option<GoalVerifier>) -> Self {
        Self {
            inner: Mutex::new(GoalInner::default()),
            verifier,
        }
    }

    /// Creates a [`GoalController`] already active on `spec`.
    #[must_use]
    pub fn active(spec: GoalSpec, verifier: Option<GoalVerifier>) -> Self {
        let ctrl = Self::new(verifier);
        ctrl.activate(spec);
        ctrl
    }

    fn lock(&self) -> MutexGuard<'_, GoalInner> {
        self.inner
            .lock()
            .expect("no code panics while holding the goal lock")
    }

    /// Activates (or replaces) the current goal and resets nudge/verification counters.
    pub fn activate(&self, mut spec: GoalSpec) {
        if spec.defaults.max_nudges == 0 {
            spec.defaults.max_nudges = DEFAULT_MAX_NUDGES;
        }
        if spec.defaults.max_total_nudges == 0 {
            spec.defaults.max_total_nudges = DEFAULT_MAX_TOTAL_NUDGES;
        }
        if spec.defaults.max_verifications == 0 {
            spec.defaults.max_verifications = DEFAULT_MAX_VERIFICATIONS;
        }
        let mut g = self.lock();
        g.generation = g.generation.wrapping_add(1);
        g.spec = Some(spec);
        g.status = GoalStatus::Active;
        g.consecutive_nudges = 0;
        g.total_nudges = 0;
        g.verifications = 0;
        g.blocked_reported = false;
        g.completion_reported = false;
    }

    /// Returns `true` while a goal is actively driving execution.
    #[must_use]
    pub fn is_active(&self) -> bool {
        matches!(self.lock().status, GoalStatus::Active)
    }

    /// Returns the current [`GoalStatus`].
    #[must_use]
    pub fn status(&self) -> GoalStatus {
        self.lock().status.clone()
    }

    /// Returns an immutable [`GoalSnapshot`] of the current state.
    #[must_use]
    pub fn snapshot(&self) -> GoalSnapshot {
        let g = self.lock();
        snapshot_locked(&g, String::new(), String::new())
    }

    /// Cancels an active goal and returns the controller to [`GoalStatus::Inactive`].
    pub fn cancel(&self) {
        self.reset();
    }

    /// Resets the controller to [`GoalStatus::Inactive`] and clears all counters.
    pub fn reset(&self) {
        let mut g = self.lock();
        *g = GoalInner {
            generation: g.generation.wrapping_add(1),
            ..Default::default()
        };
    }

    /// Renders the dynamic `<active-goal>` system prompt block while active.
    #[must_use]
    pub fn render_system_prompt(&self) -> Option<String> {
        let g = self.lock();
        if !matches!(g.status, GoalStatus::Active) {
            return None;
        }
        let spec = g.spec.as_ref()?;
        let mut out = String::from("<active-goal>\n");
        let _ = writeln!(out, "Objective:\n{}", spec.objective.trim());
        if !spec.criteria.is_empty() {
            out.push_str(
                "\nVerification criteria (every item must be proven with observed evidence):\n",
            );
            for (i, c) in spec.criteria.iter().enumerate() {
                let _ = writeln!(out, "{}. {c}", i + 1);
            }
        }
        out.push_str(
            "\nAutonomous Goal Mode rules:\n\
             - Keep working continuously without pausing to ask for permission to continue.\n\
             - Verify every criterion with real command/tool evidence before claiming success.\n\
             - When all criteria are verified, call `CompleteGoal` with status=\"completed\", a concise summary, and concrete evidence.\n\
             - Only if the goal is genuinely unachievable after exhausting alternatives, call `CompleteGoal` with status=\"blocked\" explaining the blocker.\n\
             </active-goal>",
        );
        Some(out)
    }
}

fn snapshot_locked(
    g: &GoalInner,
    candidate_summary: String,
    candidate_evidence: String,
) -> GoalSnapshot {
    let (objective, criteria) = match &g.spec {
        Some(s) => (s.objective.clone(), s.criteria.clone()),
        None => (String::new(), Vec::new()),
    };
    GoalSnapshot {
        objective,
        criteria,
        status: g.status.clone(),
        consecutive_nudges: g.consecutive_nudges,
        total_nudges: g.total_nudges,
        verifications: g.verifications,
        candidate_summary,
        candidate_evidence,
    }
}

impl GoalGate for GoalController {
    fn begin_prompt(&self) {
        let mut g = self.lock();
        g.blocked_reported = true;
        g.completion_reported = true;
    }

    fn take_completion(&self) -> Option<(usize, String)> {
        let mut g = self.lock();
        if g.completion_reported {
            return None;
        }
        let GoalStatus::Completed { summary, .. } = &g.status else {
            return None;
        };
        let event = (g.total_nudges, summary.clone());
        g.completion_reported = true;
        Some(event)
    }

    fn is_active(&self) -> bool {
        GoalController::is_active(self)
    }

    fn system_prompt(&self) -> Option<String> {
        self.render_system_prompt()
    }

    fn on_tool_turn(&self) {
        let mut g = self.lock();
        if matches!(g.status, GoalStatus::Active) {
            g.consecutive_nudges = 0;
        }
    }

    fn on_stop_attempt<'a>(
        &'a self,
        ctx: &'a Ctx,
        assistant_text: &'a str,
        _messages: &'a [Message],
    ) -> BoxFuture<'a, GoalStopDecision> {
        Box::pin(async move {
            let (auto_verify_snap, nudge_info) = {
                let mut g = self.lock();
                match &g.status {
                    GoalStatus::Inactive | GoalStatus::Completed { .. } => {
                        return GoalStopDecision::AllowStop;
                    }
                    GoalStatus::Blocked { reason } => {
                        if g.blocked_reported {
                            return GoalStopDecision::AllowStop;
                        }
                        let msg = if assistant_text.trim().is_empty() {
                            Some(reason.clone())
                        } else {
                            None
                        };
                        g.blocked_reported = true;
                        return GoalStopDecision::Terminate {
                            reason: TerminalReason::GoalBlocked,
                            message: msg,
                            iteration: g.total_nudges,
                        };
                    }
                    GoalStatus::Active => {}
                }

                let Some(spec) = g.spec.clone() else {
                    return GoalStopDecision::AllowStop;
                };

                if !spec.defaults.require_explicit_complete && self.verifier.is_some() {
                    let snap = snapshot_locked(&g, assistant_text.to_owned(), String::new());
                    (Some((snap, spec, g.generation)), None)
                } else {
                    g.consecutive_nudges = g.consecutive_nudges.saturating_add(1);
                    g.total_nudges = g.total_nudges.saturating_add(1);
                    let exhausted = g.consecutive_nudges > spec.defaults.max_nudges
                        || g.total_nudges > spec.defaults.max_total_nudges;
                    if exhausted {
                        let iter = g.total_nudges;
                        g.status = GoalStatus::Blocked {
                            reason: "goal continuation budget exhausted".to_owned(),
                        };
                        g.blocked_reported = true;
                        return GoalStopDecision::Terminate {
                            reason: TerminalReason::GoalBudgetExhausted,
                            message: None,
                            iteration: iter,
                        };
                    }
                    let remaining = spec
                        .defaults
                        .max_nudges
                        .saturating_sub(g.consecutive_nudges)
                        .min(
                            spec.defaults
                                .max_total_nudges
                                .saturating_sub(g.total_nudges),
                        );
                    (None, Some((spec, g.total_nudges, remaining)))
                }
            };

            if let Some((snap, spec, generation)) = auto_verify_snap
                && let Some(verifier) = &self.verifier
            {
                let result = verifier(ctx, &snap).await;
                let mut g = self.lock();
                if ctx.err().is_some()
                    || g.generation != generation
                    || !matches!(g.status, GoalStatus::Active)
                {
                    return GoalStopDecision::AllowStop;
                }
                match result {
                    VerificationOutcome::Passed { notes } => {
                        g.completion_reported = false;
                        g.status = GoalStatus::Completed {
                            summary: assistant_text.to_owned(),
                            evidence: notes,
                        };
                        return GoalStopDecision::AllowStop;
                    }
                    VerificationOutcome::Blocked { reason } => {
                        g.status = GoalStatus::Blocked {
                            reason: reason.clone(),
                        };
                        g.blocked_reported = true;
                        return GoalStopDecision::Terminate {
                            reason: TerminalReason::GoalBlocked,
                            message: Some(reason),
                            iteration: g.total_nudges,
                        };
                    }
                    VerificationOutcome::Failed { feedback } => {
                        g.consecutive_nudges = g.consecutive_nudges.saturating_add(1);
                        g.total_nudges = g.total_nudges.saturating_add(1);
                        g.verifications = g.verifications.saturating_add(1);
                        if g.consecutive_nudges > spec.defaults.max_nudges
                            || g.total_nudges > spec.defaults.max_total_nudges
                            || g.verifications >= spec.defaults.max_verifications
                        {
                            let iter = g.total_nudges;
                            g.status = GoalStatus::Blocked {
                                reason: format!("verification budget exhausted: {feedback}"),
                            };
                            g.blocked_reported = true;
                            return GoalStopDecision::Terminate {
                                reason: TerminalReason::GoalBudgetExhausted,
                                message: None,
                                iteration: iter,
                            };
                        }
                        let nudge = format!(
                            "<goal-continuation>\nGoal verification failed:\n{feedback}\n\nFix the failures and verify again against the goal objective:\n{}\n</goal-continuation>",
                            spec.objective.trim()
                        );
                        return GoalStopDecision::Continue {
                            nudge,
                            iteration: g.total_nudges,
                        };
                    }
                }
            }

            let Some((spec, iteration, remaining)) = nudge_info else {
                return GoalStopDecision::AllowStop;
            };
            let nudge = render_continuation_nudge(&spec, iteration, remaining);
            GoalStopDecision::Continue { nudge, iteration }
        })
    }
}

fn render_continuation_nudge(spec: &GoalSpec, iteration: usize, remaining: usize) -> String {
    let mut out = String::from("<goal-continuation>\n");
    let _ = writeln!(
        out,
        "Goal mode is still active (check #{iteration}, {remaining} checks remaining before stopping). Do not stop early or ask whether to proceed."
    );
    let _ = writeln!(out, "\nObjective:\n{}", spec.objective.trim());
    if !spec.criteria.is_empty() {
        out.push_str("\nCriteria to verify:\n");
        for (i, c) in spec.criteria.iter().enumerate() {
            let _ = writeln!(out, "{}. {c}", i + 1);
        }
    }
    out.push_str(
        "\nContinue executing and verifying with tools. Once every criterion is proven, call `CompleteGoal` with status=\"completed\", summary, and evidence. If genuinely blocked, call `CompleteGoal` with status=\"blocked\".\n</goal-continuation>",
    );
    out
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct CompleteGoalIn {
    status: String,
    summary: String,
    evidence: String,
}

/// Builds the `CompleteGoal` tool bound to `ctrl`.
#[must_use]
pub fn complete_goal_tool(ctrl: &Arc<GoalController>) -> Tool {
    let c = Arc::clone(ctrl);
    tool::build(Spec {
        name: "CompleteGoal".into(),
        description: "Report completion or an unresolvable blocker for the active Goal Mode objective. Runs any configured host verification checks before allowing the loop to end.".into(),
        prompt: "Only call with status=\"completed\" after you have verified every criterion with observed tool output and included that evidence. Use status=\"blocked\" only when the goal is genuinely unachievable.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "status",
                        prop("string", "Either \"completed\" or \"blocked\"."),
                    ),
                    (
                        "summary",
                        prop("string", "Concise summary of what was accomplished or why the goal is blocked."),
                    ),
                    (
                        "evidence",
                        prop("string", "Observed command/test/tool evidence proving each criterion is satisfied."),
                    ),
                ])),
            ),
            ("required", any_strings(&["status", "summary"])),
        ])),
        read_only: constant(true),
        concurrent: constant(false),
        permissions: allow_read_only(),
        run: tool::run_fn(move |ctx, input, tc| {
            Box::pin(run_complete_goal(Arc::clone(&c), ctx, input, tc))
        }),
        raw_input: false,
    })
}

async fn run_complete_goal(
    ctrl: Arc<GoalController>,
    ctx: &Ctx,
    input: &RawValue,
    _tc: Option<&ToolContext>,
) -> ToolResultErr<ToolResult> {
    let args: CompleteGoalIn = decode(input)?;
    let status = args.status.trim().to_ascii_lowercase();
    if status != "completed" && status != "blocked" {
        return Ok(tool::error_result(
            "Error: status must be \"completed\" or \"blocked\"",
        ));
    }
    if args.summary.trim().is_empty() {
        return Ok(tool::error_result("Error: summary is required"));
    }

    let (generation, snap, max_verifications) = {
        let g = ctrl.lock();
        if !matches!(g.status, GoalStatus::Active) {
            return Ok(tool::text("No active goal; proceeding normally."));
        }
        let max_v = g
            .spec
            .as_ref()
            .map_or(DEFAULT_MAX_VERIFICATIONS, |s| s.defaults.max_verifications);
        let snap = snapshot_locked(&g, args.summary.clone(), args.evidence.clone());
        (g.generation, snap, max_v)
    };

    if status == "blocked" {
        let mut g = ctrl.lock();
        if ctx.err().is_some()
            || g.generation != generation
            || !matches!(g.status, GoalStatus::Active)
        {
            return Ok(tool::error_result("Goal changed; result ignored."));
        }
        g.status = GoalStatus::Blocked {
            reason: args.summary.clone(),
        };
        g.blocked_reported = false;
        return Ok(tool::text(format!(
            "Goal marked as blocked: {}. Provide your final explanation to the user.",
            args.summary
        )));
    }

    if let Some(verifier) = &ctrl.verifier {
        let result = verifier(ctx, &snap).await;
        let mut g = ctrl.lock();
        if ctx.err().is_some()
            || g.generation != generation
            || !matches!(g.status, GoalStatus::Active)
        {
            return Ok(tool::error_result("Goal changed; result ignored."));
        }
        match result {
            VerificationOutcome::Passed { notes } => {
                g.verifications = g.verifications.saturating_add(1);
                let evidence = if notes.is_empty() {
                    args.evidence
                } else if args.evidence.is_empty() {
                    notes.clone()
                } else {
                    format!("{}\n\nVerifier notes: {notes}", args.evidence)
                };
                g.completion_reported = false;
                g.status = GoalStatus::Completed {
                    summary: args.summary,
                    evidence,
                };
                let mut msg = String::from("Goal verified and marked complete.");
                if !notes.is_empty() {
                    let _ = write!(msg, " Verifier notes: {notes}");
                }
                msg.push_str(" You may now present your final response.");
                return Ok(tool::text(msg));
            }
            VerificationOutcome::Failed { feedback } => {
                g.verifications = g.verifications.saturating_add(1);
                if g.verifications >= max_verifications {
                    g.status = GoalStatus::Blocked {
                        reason: format!(
                            "verification failed {max_verifications} times: {feedback}"
                        ),
                    };
                    g.blocked_reported = false;
                    return Ok(tool::error_result(format!(
                        "Goal verification failed and reached max_verifications ({max_verifications}): {feedback}\nGoal marked blocked."
                    )));
                }
                let attempt = g.verifications;
                return Ok(tool::error_result(format!(
                    "Goal verification FAILED (attempt {attempt}/{max_verifications}):\n{feedback}\n\nGoal remains active — fix the issues, re-verify, and call CompleteGoal again."
                )));
            }
            VerificationOutcome::Blocked { reason } => {
                g.status = GoalStatus::Blocked {
                    reason: reason.clone(),
                };
                g.blocked_reported = false;
                return Ok(tool::error_result(format!(
                    "Goal verifier reported an unresolvable blocker: {reason}"
                )));
            }
        }
    }

    let mut g = ctrl.lock();
    if ctx.err().is_some() || g.generation != generation || !matches!(g.status, GoalStatus::Active)
    {
        return Ok(tool::error_result("Goal changed; result ignored."));
    }
    g.completion_reported = false;
    g.status = GoalStatus::Completed {
        summary: args.summary,
        evidence: args.evidence,
    };
    Ok(tool::text(
        "Goal marked complete. You may now present your final response.",
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use futures::executor::block_on;

    use super::*;

    fn call(t: &Tool, json: &str) -> ToolResult {
        let raw = RawValue::from_string(json.to_owned()).unwrap();
        block_on(t.call(&Ctx::background(), &raw, Some(&ToolContext::default()))).unwrap()
    }

    #[test]
    fn stale_verification() {
        for explicit in [false, true] {
            for cancel in [false, true] {
                let mut spec = GoalSpec::new("A", vec![]);
                spec.defaults.require_explicit_complete = explicit;
                let ctrl = Arc::new_cyclic(|weak: &std::sync::Weak<GoalController>| {
                    let w = weak.clone();
                    GoalController::active(
                        spec,
                        Some(goal_verifier(move |_, _| {
                            let c = w.upgrade().unwrap();
                            Box::pin(async move {
                                if cancel {
                                    c.cancel();
                                } else {
                                    c.activate(GoalSpec::new("B", vec![]));
                                }
                                VerificationOutcome::Passed { notes: "A".into() }
                            })
                        })),
                    )
                });
                if explicit {
                    let _ = call(
                        &complete_goal_tool(&ctrl),
                        r#"{"status":"completed","summary":"done"}"#,
                    );
                } else {
                    let _ = block_on(ctrl.on_stop_attempt(&Ctx::background(), "done", &[]));
                }
                assert_eq!(ctrl.is_active(), !cancel);
                assert!(!matches!(ctrl.status(), GoalStatus::Completed { .. }));
                assert_eq!(ctrl.lock().verifications, 0);
            }
        }
    }
    #[test]
    fn auto_verification_limit() {
        let mut spec = GoalSpec::new("A", vec![]);
        spec.defaults.max_verifications = 1;
        spec.defaults.require_explicit_complete = false;
        let ctrl = GoalController::active(
            spec,
            Some(goal_verifier(|_, _| {
                Box::pin(async {
                    VerificationOutcome::Failed {
                        feedback: "bad".into(),
                    }
                })
            })),
        );
        let _ = block_on(ctrl.on_stop_attempt(&Ctx::background(), "done", &[]));
        assert!(matches!(ctrl.status(), GoalStatus::Blocked { .. }));
    }
    #[test]
    fn active_goal_nudges_until_budget_then_exhausts() {
        let mut spec = GoalSpec::new("Fix all tests", vec!["cargo test passes".into()]);
        spec.defaults.max_nudges = 2;
        let ctrl = Arc::new(GoalController::active(spec, None));
        assert!(ctrl.is_active());
        assert!(ctrl.system_prompt().unwrap().contains("Fix all tests"));

        let d1 = block_on(ctrl.on_stop_attempt(&Ctx::background(), "partial", &[]));
        assert!(matches!(
            d1,
            GoalStopDecision::Continue { iteration: 1, .. }
        ));
        let d2 = block_on(ctrl.on_stop_attempt(&Ctx::background(), "still partial", &[]));
        assert!(matches!(
            d2,
            GoalStopDecision::Continue { iteration: 2, .. }
        ));
        // Tool turn resets consecutive streak.
        ctrl.on_tool_turn();
        let d3 = block_on(ctrl.on_stop_attempt(&Ctx::background(), "after tool", &[]));
        assert!(matches!(
            d3,
            GoalStopDecision::Continue { iteration: 3, .. }
        ));
        let d4 = block_on(ctrl.on_stop_attempt(&Ctx::background(), "again", &[]));
        assert!(matches!(
            d4,
            GoalStopDecision::Continue { iteration: 4, .. }
        ));
        let d5 = block_on(ctrl.on_stop_attempt(&Ctx::background(), "stuck", &[]));
        assert!(matches!(
            d5,
            GoalStopDecision::Terminate {
                reason: TerminalReason::GoalBudgetExhausted,
                ..
            }
        ));
        assert!(!ctrl.is_active());
    }

    #[test]
    fn complete_goal_runs_verifier_and_allows_stop_on_pass() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let a = Arc::clone(&attempts);
        let verifier = goal_verifier(move |_ctx, snap| {
            let n = a.fetch_add(1, Ordering::SeqCst);
            let ev = snap.candidate_evidence.clone();
            Box::pin(async move {
                if n == 0 {
                    VerificationOutcome::Failed {
                        feedback: "unit test foo failed".into(),
                    }
                } else {
                    VerificationOutcome::Passed {
                        notes: format!("ok with evidence: {ev}"),
                    }
                }
            })
        });
        let ctrl = Arc::new(GoalController::active(
            GoalSpec::new("Ship feature", vec!["tests pass".into()]),
            Some(verifier),
        ));
        let tool = complete_goal_tool(&ctrl);

        let r1 = call(
            &tool,
            r#"{"status":"completed","summary":"done","evidence":"ran build"}"#,
        );
        assert!(r1.is_error && r1.flatten().contains("unit test foo failed"));
        assert!(ctrl.is_active());

        let r2 = call(
            &tool,
            r#"{"status":"completed","summary":"fixed","evidence":"cargo test 0 failed"}"#,
        );
        assert!(!r2.is_error && r2.flatten().contains("verified and marked complete"));
        assert!(!ctrl.is_active());
        assert_eq!(
            block_on(ctrl.on_stop_attempt(&Ctx::background(), "all done", &[])),
            GoalStopDecision::AllowStop
        );
    }

    #[test]
    fn complete_goal_blocked_terminates_once_then_allows_subsequent_prompts() {
        let ctrl = Arc::new(GoalController::active(
            GoalSpec::new("Reach host", vec![]),
            None,
        ));
        let tool = complete_goal_tool(&ctrl);
        let res = call(
            &tool,
            r#"{"status":"blocked","summary":"host unreachable"}"#,
        );
        assert!(!res.is_error);
        assert!(matches!(
            block_on(ctrl.on_stop_attempt(&Ctx::background(), "", &[])),
            GoalStopDecision::Terminate {
                reason: TerminalReason::GoalBlocked,
                message: Some(ref m),
                ..
            } if m == "host unreachable"
        ));
        // Subsequent prompt does not re-terminate on the already-reported blocker.
        assert_eq!(
            block_on(ctrl.on_stop_attempt(&Ctx::background(), "new chat", &[])),
            GoalStopDecision::AllowStop
        );
    }
}
