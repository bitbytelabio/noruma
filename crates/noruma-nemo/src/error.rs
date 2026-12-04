//! Typed error hierarchy for `noruma-nemo` powered by `thiserror`.

use std::error::Error as StdError;

/// Convenient result alias using [`NemoError`].
pub type Result<T, E = NemoError> = std::result::Result<T, E>;

/// Unified error type produced by `noruma-nemo` storage, embeddings, extraction, recall, and config.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum NemoError {
    /// SQLx database driver or query failure.
    #[error(transparent)]
    Sqlx(#[from] sqlx::Error),

    /// Filesystem or OS I/O failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization failure.
    #[error(transparent)]
    Json(#[from] serde_json::Error),

    /// HTTP transport or response decoding failure.
    #[error(transparent)]
    Http(#[from] reqwest::Error),

    /// Upstream LLM provider error.
    #[error(transparent)]
    Llm(#[from] noruma_llm::LlmError),

    /// Execution context cancellation or deadline exceeded.
    #[error(transparent)]
    Ctx(#[from] noruma_llm::CtxError),

    /// Memory subsystem error.
    #[error(transparent)]
    Memory(#[from] noruma_memory::MemoryError),

    /// Invalid configuration, DSN, schema identifier, or scoping policy.
    #[error("{0}")]
    InvalidConfig(String),

    /// Invalid caller input, malformed memory URI, or invalid edit request.
    #[error("{0}")]
    InvalidInput(String),

    /// Requested memory or resource was not found within allowed scope.
    #[error("{0}")]
    NotFound(String),

    /// Unsupported or disabled database backend.
    #[error("{0}")]
    UnsupportedBackend(String),

    /// Contextual wrapper preserving the underlying [`NemoError`] cause.
    #[error("{context}: {source}")]
    Context {
        context: String,
        #[source]
        source: Box<NemoError>,
    },

    /// Generic error message.
    #[error("{0}")]
    Message(String),

    /// Error returned by an external host seam (custom embedder or LLM callback).
    #[error(transparent)]
    External(#[from] Box<dyn StdError + Send + Sync + 'static>),
}

impl NemoError {
    /// Builds a [`NemoError::InvalidConfig`] error.
    #[must_use]
    pub fn invalid_config(msg: impl Into<String>) -> Self {
        Self::InvalidConfig(msg.into())
    }

    /// Builds a [`NemoError::InvalidInput`] error.
    #[must_use]
    pub fn invalid_input(msg: impl Into<String>) -> Self {
        Self::InvalidInput(msg.into())
    }

    /// Builds a [`NemoError::NotFound`] error.
    #[must_use]
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::NotFound(msg.into())
    }

    /// Builds a [`NemoError::UnsupportedBackend`] error.
    #[must_use]
    pub fn unsupported_backend(msg: impl Into<String>) -> Self {
        Self::UnsupportedBackend(msg.into())
    }

    /// Builds a generic [`NemoError::Message`] error.
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }

    /// Wraps any external `std::error::Error` returned by a host seam.
    #[must_use]
    pub fn external<E: StdError + Send + Sync + 'static>(err: E) -> Self {
        Self::External(Box::new(err))
    }

    /// Attaches an operational context string while preserving `self` as `source()`.
    #[must_use]
    pub fn with_context(self, context: impl Into<String>) -> Self {
        Self::Context {
            context: context.into(),
            source: Box::new(self),
        }
    }

    /// Returns `true` when this error originated from context cancellation.
    #[must_use]
    pub fn is_canceled(&self) -> bool {
        match self {
            Self::Ctx(noruma_llm::CtxError::Canceled) => true,
            Self::Llm(e) => e.is_canceled(),
            Self::Context { source, .. } => source.is_canceled(),
            _ => false,
        }
    }
}

impl From<NemoError> for noruma_memory::MemoryError {
    fn from(err: NemoError) -> Self {
        match err {
            NemoError::Memory(m) => m,
            NemoError::Llm(l) => Self::Llm(l),
            NemoError::Io(i) => Self::Io(i),
            NemoError::Json(j) => Self::Json(j),
            other => Self::external(other),
        }
    }
}

impl From<NemoError> for noruma_tool::ToolError {
    fn from(err: NemoError) -> Self {
        match err {
            NemoError::Llm(l) => Self::Llm(l),
            NemoError::Ctx(c) => Self::Ctx(c),
            NemoError::Io(i) => Self::Io(i),
            NemoError::Json(j) => Self::Json(j),
            other => Self::external(other),
        }
    }
}

/// Internal extension trait for attaching context to fallible operations.
pub(crate) trait ResultExt<T> {
    fn with_ctx(self, context: impl Into<String>) -> Result<T>;
}

impl<T, E> ResultExt<T> for std::result::Result<T, E>
where
    E: Into<NemoError>,
{
    #[inline]
    fn with_ctx(self, context: impl Into<String>) -> Result<T> {
        self.map_err(|e| e.into().with_context(context))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_preserves_source_and_cancellation() {
        let base = NemoError::Ctx(noruma_llm::CtxError::Canceled);
        let wrapped = base.with_context("http embeddings cancelled");
        assert_eq!(
            wrapped.to_string(),
            "http embeddings cancelled: context canceled"
        );
        assert!(wrapped.is_canceled());
        assert!(wrapped.source().is_some());
    }

    #[test]
    fn converts_into_memory_and_tool_errors() {
        let mem_err: noruma_memory::MemoryError = NemoError::not_found("missing row").into();
        assert_eq!(mem_err.to_string(), "missing row");

        let tool_err: noruma_tool::ToolError = NemoError::invalid_input("bad arg").into();
        assert_eq!(tool_err.to_string(), "bad arg");
    }
}
