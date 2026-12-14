//! Typed error hierarchy for `noruma-harness` powered by `thiserror`.

use noruma_llm::{CtxError, LlmError};
use noruma_tool::ToolError;

/// Convenient result alias using [`HarnessError`].
pub type Result<T, E = HarnessError> = std::result::Result<T, E>;

/// Errors produced by the `noruma-harness` agent loop.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HarnessError {
    #[error("built-in compaction requires a provider or a custom compactor")]
    MissingSummaryProvider,
    /// Upstream LLM provider error.
    #[error("{0}")]
    Llm(#[from] LlmError),

    /// Execution context cancellation or deadline exceeded.
    #[error("{0}")]
    Ctx(#[from] CtxError),

    /// Tool execution error.
    #[error("{0}")]
    Tool(#[from] ToolError),

    /// Generic harness error message.
    #[error("{0}")]
    Message(String),
}

impl HarnessError {
    /// Returns `true` when this error represents context cancellation.
    #[must_use]
    pub fn is_canceled(&self) -> bool {
        match self {
            Self::Ctx(CtxError::Canceled) => true,
            Self::Llm(e) => e.is_canceled(),
            Self::Tool(e) => e.is_canceled(),
            _ => false,
        }
    }

    /// Extracts the underlying [`CtxError`], if any.
    #[must_use]
    pub fn as_ctx_error(&self) -> Option<CtxError> {
        match self {
            Self::Ctx(e) => Some(*e),
            Self::Llm(e) => e.as_ctx_error(),
            _ => None,
        }
    }
}
