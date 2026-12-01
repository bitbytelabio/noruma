//! Lifecycle hook registry and event runner for noruma.

pub mod hook;

pub use hook::{Event, EventType, Func, HookResult, Registry, func};
