//! Typed error hierarchy for `noruma-skill` powered by `thiserror`.

use std::path::PathBuf;

/// Convenient result alias using [`SkillError`].
pub type Result<T, E = SkillError> = std::result::Result<T, E>;

/// Errors produced by `noruma-skill` discovery, parsing, and loading.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SkillError {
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

    /// YAML frontmatter deserialization error.
    #[error("skill frontmatter yaml: {0}")]
    Yaml(#[from] serde_norway::Error),

    /// JSON decoding error.
    #[error(transparent)]
    Json(#[from] serde_json::Error),

    /// Referenced skill name was not found in the registry.
    #[error("unknown skill {0:?}")]
    NotFound(String),

    /// Skill name failed validation (e.g. contains path separators).
    #[error("invalid skill name {0:?}")]
    InvalidName(String),

    /// Generic skill error message.
    #[error("{0}")]
    Message(String),
}

impl SkillError {
    /// Builds a [`SkillError::PathIo`] error.
    #[must_use]
    pub fn path_io(op: &'static str, path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::PathIo {
            op,
            path: path.into(),
            source,
        }
    }

    /// Builds a generic [`SkillError::Message`].
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }
}
