//! Lifecycle hook registry and event runner for noruma.

pub mod command;
pub mod error;
pub mod hook;

pub use command::{CommandHookConfig, HookFailurePolicy, command_hook};
pub use error::{HookError, Result};
pub use hook::{
    Event, Func, HookDecision, HookEventKind, HookResult, Registry, func, mcp_session_meta,
};
