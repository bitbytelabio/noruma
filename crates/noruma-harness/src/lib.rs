//! Core agent execution loop and event streaming harness for noruma.

pub mod error;
pub mod event;
pub mod inbox;
pub mod query;
mod streaming;
mod tools;
mod untrusted;

pub use error::{HarnessError, Result};
pub use event::{
    ContinueReason, Event, Terminal, TerminalReason, TtsrAction, TtsrEvent, TtsrRuleInfo,
};
pub use inbox::Inbox;
pub use query::{
    Compactor, EventStream, HookFirer, HookRunner, PreToolUse, QueryDeps, QueryInput, Recorder,
    Settlement, StopOutcome, SubagentStarter, TtsrCheckContext, TtsrMatchOutcome, TtsrRunner,
    TtsrSource,
};
