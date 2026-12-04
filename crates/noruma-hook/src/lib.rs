//! Lifecycle hook registry and event runner for noruma.

pub mod hook;

pub use hook::{
    Event, Func, HookDecision, HookEventKind, HookResult, Registry, func, mcp_session_meta,
};
