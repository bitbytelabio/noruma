//! Typed error hierarchy for `noruma-noa` powered by `thiserror`.

use crate::boundaries::BoundaryNotFoundKind;

/// Convenient result alias using [`NoaError`].
pub type Result<T, E = NoaError> = std::result::Result<T, E>;

/// Errors produced by `noruma-noa` boundary resolution, validation, archiving, and parsing.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum NoaError {
    /// Boundary reference could not be resolved against the current session view.
    #[error("{message}")]
    BoundaryNotFound {
        /// Raw boundary reference supplied by the caller.
        boundary_ref: String,
        /// Structured reason the boundary could not be resolved.
        kind: BoundaryNotFoundKind,
        /// Human-readable diagnostic message.
        message: String,
    },

    /// Durable archive write or rollback removal failure.
    #[error("{0}")]
    Archive(String),

    /// Filesystem or stream I/O failure.
    #[error("{0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("{0}")]
    Json(#[from] serde_json::Error),

    /// Compress tool argument or identifier parsing error.
    #[error("{0}")]
    Parse(String),

    /// Invalid input or compression validation failure.
    #[error("{0}")]
    InvalidInput(String),

    /// Generic error message.
    #[error("{0}")]
    Message(String),
}

impl NoaError {
    /// Builds a [`NoaError::BoundaryNotFound`] error.
    #[must_use]
    pub fn boundary_not_found(
        boundary_ref: impl Into<String>,
        kind: BoundaryNotFoundKind,
        message: impl Into<String>,
    ) -> Self {
        Self::BoundaryNotFound {
            boundary_ref: boundary_ref.into(),
            kind,
            message: message.into(),
        }
    }

    /// Builds a [`NoaError::Archive`] error.
    #[must_use]
    pub fn archive(msg: impl Into<String>) -> Self {
        Self::Archive(msg.into())
    }

    /// Builds a [`NoaError::Parse`] error.
    #[must_use]
    pub fn parse(msg: impl Into<String>) -> Self {
        Self::Parse(msg.into())
    }

    /// Builds a [`NoaError::InvalidInput`] error.
    #[must_use]
    pub fn invalid_input(msg: impl Into<String>) -> Self {
        Self::InvalidInput(msg.into())
    }

    /// Builds a generic [`NoaError::Message`] error.
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }

    /// Returns the [`BoundaryNotFoundKind`] if this is a [`NoaError::BoundaryNotFound`].
    #[must_use]
    pub const fn boundary_not_found_kind(&self) -> Option<BoundaryNotFoundKind> {
        match self {
            Self::BoundaryNotFound { kind, .. } => Some(*kind),
            _ => None,
        }
    }
}
