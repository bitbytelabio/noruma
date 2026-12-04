//! Error types for `noruma-ttsr`.

use std::path::PathBuf;

/// Errors returned by TTSR rule loading and discovery helpers.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TtsrError {
    /// Failed to read a rule directory or file from disk.
    #[error("open {}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Generic error message.
    #[error("{0}")]
    Message(String),
}

/// Crate-wide `Result` alias defaulting to [`TtsrError`].
pub type Result<T, E = TtsrError> = std::result::Result<T, E>;
