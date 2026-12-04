//! Typed error hierarchy for `noruma-transcript` powered by `thiserror`.

use noruma_llm::LlmError;

use crate::transcript::Record;

/// Convenient result alias using [`TranscriptError`].
pub type Result<T, E = TranscriptError> = std::result::Result<T, E>;

/// Errors produced by `noruma-transcript` storage backends and writers.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TranscriptError {
    /// Failed while loading records from a chain; carries any records decoded before the error.
    #[error("{source}")]
    Load {
        /// Records decoded prior to the failure.
        records: Vec<Record>,
        /// Underlying load failure.
        #[source]
        source: Box<TranscriptError>,
    },

    /// Filesystem or stream I/O failure.
    #[error("{0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("{0}")]
    Json(#[from] serde_json::Error),

    /// SQLite or PostgreSQL database failure.
    #[cfg(any(feature = "sqlite", feature = "postgres"))]
    #[error("{0}")]
    Sqlx(#[from] sqlx::Error),

    /// Error originating from `noruma-llm`.
    #[error(transparent)]
    Llm(#[from] LlmError),

    /// Caller supplied invalid input (e.g., bad PostgreSQL schema/DSN, invalid fork target,
    /// or target session already exists).
    #[error("{0}")]
    InvalidInput(String),

    /// Requested session or record does not exist.
    #[error("{0}")]
    NotFound(String),

    /// Contextual wrapper preserving the underlying [`TranscriptError`] cause.
    #[error("{context}: {source}")]
    Context {
        context: String,
        #[source]
        source: Box<TranscriptError>,
    },

    /// Generic error message.
    #[error("{0}")]
    Message(String),
}

impl TranscriptError {
    /// Attaches a context prefix while preserving `self` as `source()`.
    #[must_use]
    pub fn with_context(self, context: impl Into<String>) -> Self {
        Self::Context {
            context: context.into(),
            source: Box::new(self),
        }
    }

    /// Wraps `self` in [`TranscriptError::Load`] alongside partially decoded `records`.
    #[must_use]
    pub fn into_load(self, records: Vec<Record>) -> Self {
        Self::Load {
            records,
            source: Box::new(self),
        }
    }

    /// Unwraps [`TranscriptError::Load`] into its underlying cause, leaving other variants as-is.
    #[must_use]
    pub fn into_inner(self) -> Self {
        match self {
            Self::Load { source, .. } => *source,
            other => other,
        }
    }

    /// Returns any records decoded prior to a [`TranscriptError::Load`] failure.
    #[must_use]
    pub fn loaded_records(&self) -> &[Record] {
        match self {
            Self::Load { records, .. } => records,
            _ => &[],
        }
    }
}
