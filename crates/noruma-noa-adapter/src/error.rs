//! Error types for `noruma-noa-adapter`.

/// Errors returned by NOA adapter session setup and state persistence.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum NoaAdapterError {
    /// [`crate::Options::archive_base_dir`] was empty.
    #[error(
        "noaadapter: ArchiveBaseDir is required — compression must not run without a durable place for the originals"
    )]
    NoArchiveDir,

    /// Underlying NOA engine error.
    #[error(transparent)]
    Noa(#[from] noruma_noa::NoaError),

    /// State store persistence or format error.
    #[error("{0}")]
    Store(String),

    /// Generic I/O error.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

/// Crate-wide `Result` alias defaulting to [`NoaAdapterError`].
pub type Result<T, E = NoaAdapterError> = std::result::Result<T, E>;
