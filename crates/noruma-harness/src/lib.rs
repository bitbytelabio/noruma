//! Core agent execution loop and event streaming harness for noruma.

mod content_policy;
pub mod error;
pub mod event;
pub mod inbox;
pub mod query;
mod streaming;
mod tools;
mod untrusted;

pub use error::{HarnessError, Result};
pub use event::{
    ContinueReason, Event, GoalEvent, GoalEventKind, Terminal, TerminalReason, TtsrAction,
    TtsrEvent, TtsrRuleInfo,
};
pub use inbox::Inbox;
pub use query::{
    Compactor, EventStream, GoalGate, GoalStopDecision, HookFirer, HookRunner, PreToolUse,
    QueryDeps, QueryInput, Recorder, Settlement, StopOutcome, SubagentStarter, TtsrCheckContext,
    TtsrMatchOutcome, TtsrRunner, TtsrSource,
};
pub use untrusted::{frame_untrusted, unframe_untrusted};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
