//! Typed error hierarchy for `noruma-tool` powered by `thiserror`.

use std::error::Error as StdError;
use std::path::PathBuf;

/// Convenient result alias using [`ToolError`].
pub type Result<T, E = ToolError> = std::result::Result<T, E>;

/// Error returned when a shell glob pattern has invalid syntax.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("syntax error in pattern")]
pub struct BadPatternError;

/// Unified error type returned by [`crate::tool::CoreTool::call`] and `noruma-tool` helpers.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ToolError {
    /// Upstream LLM provider error (e.g. semantic `Find` judge or syntax auto-repair).
    #[error(transparent)]
    Llm(#[from] noruma_llm::LlmError),

    /// Execution context cancellation or deadline exceeded.
    #[error(transparent)]
    Ctx(#[from] noruma_llm::CtxError),

    /// Structural syntax search/rewrite error.
    #[error(transparent)]
    Syntax(#[from] noruma_syntax::SyntaxError),

    /// I/O error.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// Filesystem I/O error attributed to an operation and path.
    #[error("{op} {path}: {source}")]
    PathIo {
        op: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// JSON encoding or decoding error.
    #[error(transparent)]
    Json(#[from] serde_json::Error),

    /// Invalid shell glob pattern syntax.
    #[error(transparent)]
    BadPattern(#[from] BadPatternError),

    /// Hashline edit pipeline error.
    #[error(transparent)]
    Hashline(#[from] crate::edit::hashline::HashlineError),

    /// Unified/codex patch engine error.
    #[error(transparent)]
    Patch(#[from] crate::edit::patch::PatchError),

    /// Exact/fuzzy string replace error.
    #[error(transparent)]
    Replace(#[from] crate::edit::replace::ReplaceError),

    /// HTML5 parser error.
    #[error(transparent)]
    HtmlParse(#[from] crate::html::parse::ParseError),

    /// Web search backend error.
    #[error(transparent)]
    Search(#[from] crate::websearch::SearchError),

    /// Invalid tool arguments or schema mismatch.
    #[error("{0}")]
    InvalidInput(String),

    /// HTTP fetch / redirect / transport failure.
    #[error("{0}")]
    Http(String),

    /// Document extraction error (PDF, DOCX, archive, SQLite).
    #[error("{0}")]
    Document(String),

    /// Persistent Python eval kernel error.
    #[error("{0}")]
    Eval(String),

    /// Background task lifecycle error.
    #[error("{0}")]
    Task(String),

    /// Interactive shell session error.
    #[error("{0}")]
    Shell(String),

    /// Generic tool failure message.
    #[error("{0}")]
    Message(String),

    /// Error returned by an external tool implementation (MCP, DAP, Nemo, Memory, etc.).
    #[error(transparent)]
    External(#[from] Box<dyn StdError + Send + Sync + 'static>),
}

impl ToolError {
    /// Builds a generic [`ToolError::Message`].
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }

    /// Wraps an external error from another crate implementing [`crate::tool::CoreTool`].
    #[must_use]
    pub fn external<E: StdError + Send + Sync + 'static>(err: E) -> Self {
        Self::External(Box::new(err))
    }

    /// Returns `true` when this error originated from context cancellation.
    #[must_use]
    pub fn is_canceled(&self) -> bool {
        match self {
            Self::Ctx(noruma_llm::CtxError::Canceled) => true,
            Self::Llm(e) => e.is_canceled(),
            _ => false,
        }
    }

    /// Walks the `source()` chain looking for a concrete error of type `T`.
    #[must_use]
    pub fn downcast_source<T: StdError + 'static>(&self) -> Option<&T> {
        noruma_llm::error::find_in_source_chain(self)
    }
}
