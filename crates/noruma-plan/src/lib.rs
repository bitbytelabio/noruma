//! Plan-mode and autonomous goal-mode controllers and tools for noruma.

pub mod goal;
pub mod plan;

pub use goal::{
    DEFAULT_MAX_NUDGES, DEFAULT_MAX_TOTAL_NUDGES, DEFAULT_MAX_VERIFICATIONS, GoalController,
    GoalDefaults, GoalSnapshot, GoalSpec, GoalStatus, GoalVerifier, VerificationOutcome,
    complete_goal_tool, goal_verifier,
};
pub use plan::{
    Approval, Approver, Controller, Mode, approver, enter_tool, exit_tool, exit_tool_with_goal,
    tools, tools_with_goal,
};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
