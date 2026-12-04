//! Typed error hierarchy for `noruma-memory` powered by `thiserror`.

use std::error::Error as StdError;
use std::path::PathBuf;

/// Convenient result alias using [`MemoryError`].
pub type Result<T, E = MemoryError> = std::result::Result<T, E>;

/// Errors produced by `noruma-memory` stores, backends, and parsers.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MemoryError {
    /// Filesystem I/O failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// Filesystem I/O failure attributed to an operation and path.
    #[error("{op} {path}: {source}")]
    PathIo {
        op: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Unknown [`crate::MemoryKind`] string.
    #[error(
        "invalid memory kind {0:?} (expected \"user\", \"feedback\", \"project\", or \"reference\")"
    )]
    InvalidKind(String),

    /// Unknown [`crate::MemoryScope`] string.
    #[error("invalid memory scope {0:?} (expected \"project\" or \"global\")")]
    InvalidScope(String),

    /// Memory name was empty or whitespace-only.
    #[error("memory: name is required")]
    EmptyName,

    /// Learned lesson had no content remaining after secret redaction and control-char stripping.
    #[error("Lesson was empty after sanitization; nothing stored.")]
    EmptyLesson,

    /// Requested global memory scope is not supported by the active backend.
    #[error("Global memory scope is not available with the {backend} memory backend.")]
    UnsupportedScope { backend: &'static str },

    /// Upstream LLM provider error.
    #[error(transparent)]
    Llm(#[from] noruma_llm::LlmError),

    /// JSON serialization or deserialization error.
    #[error(transparent)]
    Json(#[from] serde_json::Error),

    /// Generic backend error message.
    #[error("{0}")]
    Message(String),

    /// Error returned by an external [`crate::MemoryBackend`] implementation (e.g. `noruma-nemo`).
    #[error(transparent)]
    External(#[from] Box<dyn StdError + Send + Sync + 'static>),
}

impl MemoryError {
    /// Builds a [`MemoryError::PathIo`] error.
    #[must_use]
    pub fn path_io(op: &'static str, path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::PathIo {
            op,
            path: path.into(),
            source,
        }
    }

    /// Builds a generic [`MemoryError::Message`].
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }

    /// Wraps an external error from another crate implementing [`crate::MemoryBackend`].
    #[must_use]
    pub fn external<E: StdError + Send + Sync + 'static>(err: E) -> Self {
        Self::External(Box::new(err))
    }
}
