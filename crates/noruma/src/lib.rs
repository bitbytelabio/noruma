//! Façade crate re-exporting the `noruma` Agent Harness SDK crates under short module names.

pub mod error;

pub use error::{Error, Result};
pub use noruma_agentcore as agentcore;
#[cfg(any(feature = "auth", feature = "auth-sqlite", feature = "auth-postgres"))]
pub use noruma_auth as auth;
pub use noruma_autolearn as autolearn;
#[cfg(feature = "browser")]
pub use noruma_browser as browser;
pub use noruma_compaction as compaction;
#[cfg(feature = "dap")]
pub use noruma_dap as dap;
pub use noruma_harness as harness;
pub use noruma_hook as hook;
pub use noruma_llm as llm;
pub use noruma_mcp as mcp;
pub use noruma_memory as memory;
#[cfg(any(feature = "nemo", feature = "nemo-sqlite", feature = "nemo-postgres"))]
pub use noruma_nemo as nemo;
pub use noruma_noa as noa;
#[cfg(feature = "noa-adapter")]
pub use noruma_noa_adapter as noa_adapter;
pub use noruma_permission as permission;
pub use noruma_plan as plan;
pub use noruma_skill as skill;
pub use noruma_subagent as subagent;
pub use noruma_syntax as syntax;
pub use noruma_tool as tool;
pub use noruma_toolcmd as toolcmd;
pub use noruma_transcript as transcript;
pub use noruma_ttsr as ttsr;

// The examples of the guides compile as tests.
#[cfg(doctest)]
mod guides {
    #[doc = include_str!("../README.md")]
    struct Crate;
    #[doc = include_str!("../../../README.md")]
    struct Workspace;
    #[cfg(feature = "auth-sqlite")]
    #[doc = include_str!("../../../docs/usage.md")]
    struct Usage;
    #[doc = include_str!("../../../docs/scripting.md")]
    struct Scripting;
}
