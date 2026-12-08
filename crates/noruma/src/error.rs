//! Unified error type for the `noruma` façade crate.

/// Top-level error enum aggregating the typed errors of all `noruma` crates.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("{0}")]
    Agent(#[from] noruma_agentcore::AgentError),

    #[cfg(any(feature = "auth", feature = "auth-sqlite", feature = "auth-postgres"))]
    #[error("{0}")]
    Auth(#[from] noruma_auth::AuthError),

    #[error("{0}")]
    AutoLearn(#[from] noruma_autolearn::AutoLearnError),

    #[error("{0}")]
    Compaction(#[from] noruma_compaction::CompactionError),

    #[cfg(feature = "dap")]
    #[error("{0}")]
    Dap(#[from] noruma_dap::DapError),

    #[error("{0}")]
    Harness(#[from] noruma_harness::HarnessError),

    #[error("{0}")]
    Llm(#[from] noruma_llm::LlmError),

    #[error("{0}")]
    Mcp(#[from] noruma_mcp::McpError),

    #[error("{0}")]
    Memory(#[from] noruma_memory::MemoryError),

    #[cfg(any(feature = "nemo", feature = "nemo-sqlite", feature = "nemo-postgres"))]
    #[error("{0}")]
    Nemo(#[from] noruma_nemo::NemoError),

    #[error("{0}")]
    Noa(#[from] noruma_noa::NoaError),

    #[cfg(feature = "noa-adapter")]
    #[error("{0}")]
    NoaAdapter(#[from] noruma_noa_adapter::NoaAdapterError),

    #[error("{0}")]
    Permission(#[from] noruma_permission::ParsePermissionModeError),

    #[error("{0}")]
    Skill(#[from] noruma_skill::SkillError),

    #[error("{0}")]
    Subagent(#[from] noruma_subagent::SubagentError),

    #[error("{0}")]
    Syntax(#[from] noruma_syntax::SyntaxError),

    #[error("{0}")]
    Tool(#[from] noruma_tool::ToolError),

    #[error("{0}")]
    Transcript(#[from] noruma_transcript::TranscriptError),

    #[error("{0}")]
    Ttsr(#[from] noruma_ttsr::TtsrError),

    #[error("{0}")]
    Io(#[from] std::io::Error),
}

/// Façade `Result` alias defaulting to [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;
