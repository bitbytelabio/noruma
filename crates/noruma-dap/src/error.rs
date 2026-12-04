//! Typed error hierarchy for `noruma-dap` powered by `thiserror`.

use std::path::PathBuf;

/// Convenient result alias using [`DapError`].
pub type Result<T, E = DapError> = std::result::Result<T, E>;

/// Errors produced by DAP wire framing, adapter selection, transport, IDA symbol resolution,
/// and debug session operations.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DapError {
    /// Execution context was cancelled or exceeded its deadline.
    #[error("cancelled")]
    Canceled,

    /// No active debug session exists for the requested operation.
    #[error("No active debug session. Use launch or attach first.")]
    NoSession,

    /// Symbol slide lookup attempted without a live debug session.
    #[error("no active debug session")]
    NoActiveSession,

    /// Invalid user or tool input.
    #[error("{0}")]
    InvalidInput(String),

    /// DAP `Content-Length` wire framing error (oversize header/body, malformed header, premature EOF).
    #[error("{0}")]
    Framing(String),

    /// Invalid DAP JSON payload.
    #[error("invalid DAP JSON: {0}")]
    Json(#[from] serde_json::Error),

    /// Underlying I/O error.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// Filesystem I/O error attributed to a path.
    #[error("{path}: {source}")]
    PathIo {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Failed to write a file such as the IDAPython export script.
    #[error("cannot write {path}: {source}")]
    WriteFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Debug adapter resolution, configuration, or spawn failure.
    #[error("{0}")]
    Adapter(String),

    /// Adapter transport closed, killed, or failed to write.
    #[error("{0}")]
    Transport(String),

    /// A DAP request timed out waiting for a response.
    #[error("DAP {command} timed out after {secs}s")]
    Timeout { command: String, secs: u64 },

    /// Raw failure message returned by the debug adapter in a DAP response.
    #[error("{0}")]
    AdapterResponse(String),

    /// A named DAP command failed with an underlying cause.
    #[error("DAP {command} failed: {source}")]
    Command {
        command: String,
        #[source]
        source: Box<DapError>,
    },

    /// Reverse request (`runInTerminal`, etc.) rejected or failed.
    #[error("{0}")]
    ReverseRequest(String),

    /// IDA symbol map parsing or address/name resolution error.
    #[error("{0}")]
    Symbol(String),

    /// Current debug adapter does not support a required DAP capability.
    #[error("{0}")]
    Unsupported(String),

    /// Base64 decoding error in a `readMemory` response.
    #[error("readMemory returned invalid base64: {0}")]
    Base64(#[from] base64::DecodeError),

    /// Generic error message.
    #[error("{0}")]
    Message(String),
}

impl DapError {
    /// Wraps an underlying error with the DAP command name that failed.
    #[must_use]
    pub fn command(command: impl Into<String>, source: Self) -> Self {
        Self::Command {
            command: command.into(),
            source: Box::new(source),
        }
    }
}
