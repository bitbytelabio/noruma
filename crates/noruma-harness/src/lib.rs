//! Core agent execution loop and event streaming harness for noruma.

pub mod event;
pub mod inbox;
pub mod query;
mod streaming;
mod tools;
mod untrusted;

pub use event::{Event, KIND_TTSR, Terminal, TtsrAction, TtsrEvent, TtsrRuleInfo};
pub use inbox::Inbox;
pub use query::{
    Compactor, HookFirer, HookRunner, PreToolUse, QueryDeps, QueryInput, Recorder, Settlement,
    StopOutcome, SubagentStarter, TtsrCheckContext, TtsrMatchOutcome, TtsrRunner, TtsrSource,
};
