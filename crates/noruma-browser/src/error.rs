//! Error types for `noruma-browser`.

use thiserror::Error;

/// Crate result alias.
pub type Result<T> = std::result::Result<T, BrowserError>;

/// Failures returned by CDP transport, ShardX lifecycle, profile management, and browser actions.
#[derive(Debug, Error)]
pub enum BrowserError {
    #[error("no browser session is running; call `launch` or `connect` first")]
    NotConnected,

    #[error("profile {0:?} is not running")]
    ProfileNotRunning(String),

    #[error("profile {0:?} not found")]
    ProfileNotFound(String),

    #[error("profile {0:?} is already running")]
    ProfileAlreadyRunning(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("origin blocked for {url}: {reason}")]
    OriginBlocked { url: String, reason: String },

    #[error("CDP error ({code}): {message}")]
    CdpProtocol {
        code: i64,
        message: String,
        data: Option<String>,
    },

    #[error("CDP transport error: {0}")]
    Transport(String),

    #[error("{op} timed out after {secs}s")]
    Timeout { op: String, secs: u64 },

    /// A `wait_for` that ended without its condition, and what the page is instead.
    #[error("wait_for timed out after {secs}s. {page}")]
    WaitTimeout { secs: u64, page: String },

    #[error("page blocked by an open JavaScript {dialog_type} dialog (message: {message:?}); call handle_dialog first: accept=true for OK / leave the page, accept=false for Cancel / stay{}", beforeunload_hint(.dialog_type))]
    DialogOpen {
        dialog_type: String,
        message: String,
    },

    #[error("operation cancelled")]
    Cancelled,

    #[error("ShardX error: {0}")]
    ShardX(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid URL: {0}")]
    Url(#[from] url::ParseError),
}

fn beforeunload_hint(dialog_type: &str) -> &'static str {
    if dialog_type == "beforeunload" {
        " (beforeunload means the page has unsaved changes: leaving discards them)"
    } else {
        ""
    }
}

impl BrowserError {
    /// Returns `true` when the CDP server rejected a `Motion.*` command as unsupported
    /// (for instance when attached to plain Chromium rather than ShardX).
    #[must_use]
    pub fn is_motion_unavailable(&self) -> bool {
        match self {
            Self::CdpProtocol { code, message, .. } => {
                *code == -32601
                    || message.contains("wasn't found")
                    || message.contains("not found")
                    || message.contains("Not implemented")
            }
            _ => false,
        }
    }
}
