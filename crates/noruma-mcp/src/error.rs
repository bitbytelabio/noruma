//! Typed error hierarchy for `noruma-mcp` powered by `thiserror`.

use std::error::Error as StdError;

use noruma_llm::context::Ctx;
use noruma_llm::error::{CtxError, HttpStatusError, LlmError, find_in_source_chain};

use crate::protocol::RpcError;

/// Convenient result alias using [`McpError`].
pub type Result<T, E = McpError> = std::result::Result<T, E>;

/// Errors produced by `noruma-mcp` transports, JSON-RPC framing, protocol negotiation,
/// subprocess management, and host hooks.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum McpError {
    /// Underlying LLM / HTTP client / SSE transport error.
    #[error(transparent)]
    Llm(#[from] LlmError),

    /// Execution context cancellation or deadline exceeded.
    #[error(transparent)]
    Ctx(#[from] CtxError),

    /// JSON-RPC 2.0 / MCP error object returned by the server.
    #[error(transparent)]
    Rpc(#[from] RpcError),

    /// I/O error from stdio pipes or streams.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// JSON encoding or decoding error.
    #[error(transparent)]
    Json(#[from] serde_json::Error),

    /// Streamable HTTP configuration, header, or stream framing error.
    #[error("{0}")]
    Http(String),

    /// MCP protocol negotiation, schema projection, MRTR, task, or subscription error.
    #[error("{0}")]
    Protocol(String),

    /// Wire transport error (e.g. closed connection).
    #[error("{0}")]
    Transport(String),

    /// Stdio server subprocess resolution, preparation, or spawn error.
    #[error("{0}")]
    Process(String),

    /// Contextual wrapper preserving the underlying [`McpError`] cause.
    #[error("{context}")]
    Context {
        context: String,
        #[source]
        source: Box<McpError>,
    },

    /// Generic MCP error message.
    #[error("{0}")]
    Message(String),

    /// Error returned by a host seam (`Handler`, `RichHandler`, `InputHandler`, `HeaderProvider`, `Closer`).
    #[error(transparent)]
    External(#[from] Box<dyn StdError + Send + Sync + 'static>),
}

impl McpError {
    /// Builds a generic [`McpError::Message`].
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }

    /// Wraps any custom `std::error::Error` returned by a host seam.
    #[must_use]
    pub fn external<E: StdError + Send + Sync + 'static>(err: E) -> Self {
        Self::External(Box::new(err))
    }

    /// Attaches a formatted context string while keeping `self` as `source()`.
    #[must_use]
    pub fn with_context(self, context: impl Into<String>) -> Self {
        Self::Context {
            context: context.into(),
            source: Box::new(self),
        }
    }

    /// Builds a [`McpError::Ctx`] from a finished [`Ctx`], defaulting to [`CtxError::Canceled`].
    #[must_use]
    pub fn from_ctx(ctx: &Ctx) -> Self {
        Self::Ctx(ctx.err().unwrap_or(CtxError::Canceled))
    }

    /// Extracts the first [`RpcError`] in this error or its `source()` chain.
    #[must_use]
    pub fn as_rpc_error(&self) -> Option<&RpcError> {
        match self {
            Self::Rpc(e) => Some(e),
            Self::Context { source, .. } => source.as_rpc_error(),
            Self::External(e) => find_in_source_chain::<RpcError>(e.as_ref()),
            _ => None,
        }
    }

    /// Extracts the first [`HttpStatusError`] in this error or its `source()` chain.
    #[must_use]
    pub fn as_http_status(&self) -> Option<&HttpStatusError> {
        match self {
            Self::Llm(e) => e.as_http_status(),
            Self::Context { source, .. } => source.as_http_status(),
            Self::External(e) => find_in_source_chain::<HttpStatusError>(e.as_ref()),
            _ => None,
        }
    }

    /// Extracts the first [`CtxError`] in this error or its `source()` chain.
    #[must_use]
    pub fn as_ctx_error(&self) -> Option<CtxError> {
        match self {
            Self::Ctx(e) => Some(*e),
            Self::Llm(e) => e.as_ctx_error(),
            Self::Context { source, .. } => source.as_ctx_error(),
            Self::External(e) => find_in_source_chain::<CtxError>(e.as_ref()).copied(),
            _ => None,
        }
    }

    /// Returns `true` when this error originated from context cancellation.
    #[must_use]
    pub fn is_canceled(&self) -> bool {
        self.as_ctx_error() == Some(CtxError::Canceled)
    }

    /// Walks the `source()` chain looking for a concrete error of type `T`.
    #[must_use]
    pub fn downcast_source<T: StdError + 'static>(&self) -> Option<&T> {
        find_in_source_chain(self)
    }
}
