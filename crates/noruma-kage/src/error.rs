//! Typed error hierarchy for `noruma-kage`.

/// Convenient result alias using [`KageError`].
pub type Result<T, E = KageError> = std::result::Result<T, E>;

/// Errors of the kage runtime and its tools; tools render them as `Error: {e}`.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum KageError {
    /// Invalid [`crate::KageConfig`] or scope policy.
    #[error("config: {0}")]
    Config(String),

    /// A malformed `kage://` URI.
    #[error("{0}")]
    Uri(String),

    /// Invalid tool input.
    #[error("{0}")]
    Input(String),

    /// A flow, message, job, hook, schema or nonce that does not exist.
    #[error("not found: {0}")]
    NotFound(String),

    /// The scope guard refused a connection.
    #[error("{code}: {message}")]
    Blocked {
        /// Machine-readable reason (`out_of_scope`, `reserved_address`, ...).
        code: String,
        /// Human-readable detail.
        message: String,
    },

    /// Traffic store or proxy error.
    #[error(transparent)]
    Store(#[from] kage_proxy::Error),

    /// Repeater replay error.
    #[error(transparent)]
    Replay(#[from] kage_proxy::ReplayError),

    /// Tamper hook compile or run error.
    #[error(transparent)]
    Hook(#[from] kage_proxy::HookError),

    /// Intruder script or run error.
    #[error(transparent)]
    Intruder(#[from] kage_intruder::Error),

    /// Interactsh client error.
    #[error(transparent)]
    Oast(#[from] kage_oast::Error),

    /// Underlying I/O error.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// gRPC / GraphQL / protobuf client error (kage-api reports plain strings).
    #[error("{0}")]
    Api(String),

    /// A background task panicked or was aborted.
    #[error("task: {0}")]
    Task(String),

    /// The tool call was cancelled or ran past its deadline.
    #[error("cancelled")]
    Cancelled,
}
