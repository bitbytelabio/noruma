//! Core agent execution loop and event streaming harness for noruma.

pub mod event;
pub mod query;
mod streaming;
mod tools;
mod untrusted;

pub use event::{Event, Terminal};
pub use query::{
    Compactor, HookFirer, HookRunner, PreToolUse, QueryDeps, QueryInput, Recorder, Settlement,
    StopOutcome, SubagentStarter,
};
