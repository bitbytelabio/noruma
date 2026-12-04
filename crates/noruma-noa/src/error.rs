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

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn boundary_not_found_preserves_structured_fields() {
        let err = NoaError::boundary_not_found(
            "m00099",
            BoundaryNotFoundKind::Unknown,
            "m00099 does not exist in this session",
        );
        assert_eq!(err.to_string(), "m00099 does not exist in this session");
        assert_eq!(
            err.boundary_not_found_kind(),
            Some(BoundaryNotFoundKind::Unknown)
        );
        assert_matches!(
            err,
            NoaError::BoundaryNotFound {
                ref boundary_ref,
                kind: BoundaryNotFoundKind::Unknown,
                ref message,
            } if boundary_ref == "m00099" && message == "m00099 does not exist in this session"
        );
    }

    #[test]
    fn conversions_and_constructors() {
        let io_err: NoaError = std::io::Error::other("disk full").into();
        assert_matches!(io_err, NoaError::Io(_));
        assert_eq!(io_err.to_string(), "disk full");

        let json_err: NoaError = serde_json::from_str::<serde_json::Value>("{")
            .unwrap_err()
            .into();
        assert_matches!(json_err, NoaError::Json(_));

        assert_eq!(
            NoaError::archive("write failed").to_string(),
            "write failed"
        );
        assert_eq!(NoaError::parse("bad ref").to_string(), "bad ref");
        assert_eq!(
            NoaError::invalid_input("too short").to_string(),
            "too short"
        );
        assert_eq!(NoaError::message("misc").to_string(), "misc");
        assert_eq!(NoaError::archive("x").boundary_not_found_kind(), None);
    }
}
