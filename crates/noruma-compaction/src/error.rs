//! Typed error hierarchy for `noruma-compaction` powered by `thiserror`.

use noruma_llm::{CtxError, LlmError};

/// Convenient result alias using [`CompactionError`].
pub type Result<T, E = CompactionError> = std::result::Result<T, E>;

/// Errors produced by `noruma-compaction` summarizers and compaction workflows.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CompactionError {
    /// Underlying LLM provider, transport, or streaming failure.
    #[error(transparent)]
    Llm(#[from] LlmError),

    /// Execution context was cancelled or exceeded its deadline.
    #[error(transparent)]
    Ctx(#[from] CtxError),

    /// Summarizer-specific failure.
    #[error("{0}")]
    Summarizer(String),

    /// Generic error message.
    #[error("{0}")]
    Message(String),
}

impl CompactionError {
    /// Extracts the first [`CtxError`] in this error or its underlying [`LlmError`].
    #[must_use]
    pub fn as_ctx_error(&self) -> Option<CtxError> {
        match self {
            Self::Ctx(e) => Some(*e),
            Self::Llm(e) => e.as_ctx_error(),
            _ => None,
        }
    }

    /// Returns `true` when this error represents context cancellation.
    #[must_use]
    pub fn is_canceled(&self) -> bool {
        self.as_ctx_error() == Some(CtxError::Canceled)
    }
}
