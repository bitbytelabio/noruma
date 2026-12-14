//! Error types for `noruma-agentcore`.

/// Errors returned by [`crate::Session`] operations and one-shot [`crate::run`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AgentError {
    #[error("agentcore: compactor is bound to another session")]
    CompactorSessionMismatch,
    /// Requested model key is not present in [`crate::Options::models`].
    #[error("agentcore: unknown model {0:?}")]
    UnknownModel(String),

    /// [`crate::Session::resume`] was called without [`crate::Options::transcript`].
    #[error("agentcore: resume requires Options.transcript")]
    TranscriptRequired,

    /// Checkpoint or rewind was called without [`crate::Options::checkpoints`] enabled.
    #[error("agentcore: checkpoints are not enabled (set Options.checkpoints)")]
    CheckpointsDisabled,

    /// Requested checkpoint id does not exist in this session.
    #[error("agentcore: unknown checkpoint {0:?}")]
    CheckpointNotFound(String),

    /// Agent execution loop error.
    #[error("{0}")]
    Harness(#[from] noruma_harness::HarnessError),

    /// LLM provider or transport error.
    #[error("{0}")]
    Llm(#[from] noruma_llm::LlmError),

    /// MCP server connection or tool discovery error.
    #[error("{0}")]
    Mcp(#[from] noruma_mcp::McpError),

    /// Transcript persistence or resume error.
    #[error("{0}")]
    Transcript(#[from] noruma_transcript::TranscriptError),

    #[error("transcript flush: {0}")]
    Flush(#[source] std::sync::Arc<noruma_transcript::TranscriptError>),

    /// Subagent orchestration error.
    #[error("{0}")]
    Subagent(#[from] noruma_subagent::SubagentError),

    /// Autolearn error.
    #[error("{0}")]
    AutoLearn(#[from] noruma_autolearn::AutoLearnError),

    /// Tool construction or execution error.
    #[error("{0}")]
    Tool(#[from] noruma_tool::ToolError),

    /// Generic I/O error.
    #[error("{0}")]
    Io(#[from] std::io::Error),

    /// Generic error message.
    #[error("{0}")]
    Message(String),
}

impl AgentError {
    /// Constructs a generic [`AgentError::Message`].
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }
}

/// Crate-wide `Result` alias defaulting to [`AgentError`].
pub type Result<T, E = AgentError> = std::result::Result<T, E>;
