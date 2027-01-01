//! Coding-agent tool set and tool execution contracts for noruma.

pub mod ask;
pub mod ast;
pub mod bash;
#[cfg(any(feature = "eval-js", feature = "doc-readers"))]
mod big_stack;
pub mod deferred;
pub(crate) mod docs;
pub mod edit;
pub mod error;
pub mod eval;
pub mod files;
pub mod find;
pub mod helpers;
pub mod html;
pub mod http;
pub mod input;
#[cfg(test)]
mod path_list_tests;
pub mod process;
pub mod pty;
pub mod registry;
pub mod sandbox;
pub mod schema;
pub mod script;
pub mod search;
pub mod shell_session;
pub mod shell_tools;
pub mod sleep;
pub mod sys;
pub mod task;
pub mod task_tools;
pub mod todo;
pub mod tool;
pub mod vt10x;
pub(crate) mod walk;
pub mod webfetch;
pub mod websearch;

pub use error::{BadPatternError, Result, ToolError};
pub use sandbox::{LinuxBackend, NetworkPolicy, SandboxConfig, SandboxFallback, SandboxMode};
pub use tool::{CoreTool, Tool, ToolContext, ToolResult};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
