//! Subagents for noruma: agent definitions and discovery, the `Agent`, `SendMessage` and
//! `SubmitResult` tools, background agents, and git-worktree isolation. The session crate
//! supplies child sessions through [`ChildFactory`].

pub mod agent_tool;
pub mod definition;
pub mod discovery;
pub mod error;
mod isolation;
pub mod message_tool;
pub mod options;
mod prompts;
pub mod registry;
mod run;
pub mod runtime;
pub mod submit;

pub use agent_tool::agent_tool;
pub use definition::{AgentDefinition, Spawns, normalize_tool_name, parse_agent};
pub use discovery::{AgentDiscoveryOptions, AgentDiscoveryResult, AgentSources, discover_agents};
pub use error::{Result, SubagentError};
pub use message_tool::send_message_tool;
pub use options::{ChildCompactorFn, IsolationOptions, SubagentOptions};
pub use registry::{AgentInfo, AgentRegistry, AgentStatus, Resume};
pub use runtime::{
    AgentTree, ChildFactory, ChildOutcome, ChildSession, ChildSpec, Subagents, ToolObserver,
};
pub use submit::{SubmitSlot, Submitted};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
