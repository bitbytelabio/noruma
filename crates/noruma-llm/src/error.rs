//! Typed error hierarchy for `noruma-llm` powered by `thiserror`.

use std::error::Error as StdError;

use http::HeaderMap;

/// Convenient result alias using [`LlmError`].
pub type Result<T, E = LlmError> = std::result::Result<T, E>;

/// Reason a [`crate::Ctx`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum CtxError {
    /// Cancelled via [`crate::context::CancelFn::cancel`].
    #[error("context canceled")]
    Canceled,
    /// Passed its deadline.
    #[error("context deadline exceeded")]
    DeadlineExceeded,
}

/// An upstream HTTP error response carrying its status code, headers, and trimmed body.
#[derive(Clone, Debug, thiserror::Error)]
#[error("{message}")]
pub struct HttpStatusError {
    pub status: u16,
    pub body: String,
    pub headers: HeaderMap,
    pub message: String,
}

/// Transport error attributed to a method and redacted URL.
#[derive(Debug, thiserror::Error)]
#[error("{op} {url:?}: {source}")]
pub struct UrlError {
    /// Method operation (e.g. `Post`).
    pub op: String,
    /// URL with any password replaced by `***`.
    pub url: String,
    /// Underlying transport error.
    #[source]
    pub source: Box<LlmError>,
}

/// Errors produced by `noruma-llm` providers, HTTP transport, streaming, and context cancellation.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LlmError {
    /// Execution context was cancelled or exceeded its deadline.
    #[error("{0}")]
    Ctx(#[from] CtxError),

    /// Upstream server returned a non-2xx HTTP status.
    #[error("{0}")]
    HttpStatus(#[from] Box<HttpStatusError>),

    /// Transport failure attributed to a specific HTTP operation and redacted URL.
    #[error("{0}")]
    Url(#[from] Box<UrlError>),

    /// Invalid HTTP method string.
    #[error("http: invalid method {0:?}")]
    InvalidMethod(String),

    /// Invalid URL syntax.
    #[error("invalid url: {0}")]
    InvalidUrl(#[from] url::ParseError),

    /// Unknown wire protocol format.
    #[error(
        "llm: unknown format {0:?} (use anthropic, openai, openai-responses, openai-codex, or gemini)"
    )]
    UnknownFormat(String),

    /// Proxy URL could not be parsed or constructed.
    #[error("llm: invalid proxy {:?}: {source}", redact_userinfo(proxy))]
    InvalidProxy {
        proxy: String,
        #[source]
        source: Box<dyn StdError + Send + Sync + 'static>,
    },

    /// Proxy scheme other than `http`, `https`, or `socks5`.
    #[error("llm: unsupported proxy scheme {0:?} (use http, https or socks5)")]
    UnsupportedProxyScheme(String),

    /// No credentials available from the configured resolver.
    #[error("{provider}: no credentials available")]
    NoCredentials { provider: String },

    /// HTTP client / network transport failure.
    #[error("{0}")]
    Transport(#[from] reqwest::Error),

    /// Invalid HTTP method passed to `reqwest`.
    #[error("{0}")]
    HttpMethod(#[from] http::method::InvalidMethod),

    /// JSON serialization or deserialization error.
    #[error("{0}")]
    Json(#[from] serde_json::Error),

    /// I/O error.
    #[error("{0}")]
    Io(#[from] std::io::Error),

    /// Provider-reported API or stream error.
    #[error("{provider}: {message}")]
    Provider { provider: String, message: String },

    /// Contextual wrapper preserving the underlying [`LlmError`] cause.
    #[error("{context}")]
    Context {
        context: String,
        #[source]
        source: Box<LlmError>,
    },

    /// Generic error message.
    #[error("{0}")]
    Message(String),

    /// Error returned by an external host seam (`RoundTripper` / `CredentialResolver`).
    #[error("{0}")]
    External(#[from] Box<dyn StdError + Send + Sync + 'static>),
}

impl LlmError {
    /// Builds a generic [`LlmError::Message`].
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }

    /// Builds a [`LlmError::Provider`] error.
    #[must_use]
    pub fn provider(provider: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Provider {
            provider: provider.into(),
            message: message.into(),
        }
    }

    /// Wraps any custom `std::error::Error` returned by a host seam.
    #[must_use]
    pub fn external<E: StdError + Send + Sync + 'static>(err: E) -> Self {
        Self::External(Box::new(err))
    }

    /// The error of a stream that ended before the event that completes the answer: a server or
    /// proxy that closes the connection early ends the body without a transport error.
    pub(crate) fn unexpected_eof(provider: &str) -> Self {
        Self::provider(provider, "unexpected EOF before terminal response")
    }

    /// Attaches a formatted context string while keeping `self` as `source()`.
    #[must_use]
    pub fn with_context(self, context: impl Into<String>) -> Self {
        Self::Context {
            context: context.into(),
            source: Box::new(self),
        }
    }

    /// Extracts the first [`CtxError`] in this error or its `source()` chain.
    #[must_use]
    pub fn as_ctx_error(&self) -> Option<CtxError> {
        match self {
            Self::Ctx(e) => Some(*e),
            Self::Url(u) => u.source.as_ctx_error(),
            Self::Context { source, .. } => source.as_ctx_error(),
            Self::External(e) => find_in_source_chain::<CtxError>(e.as_ref()).copied(),
            _ => None,
        }
    }

    /// Extracts the first [`HttpStatusError`] in this error or its `source()` chain.
    #[must_use]
    pub fn as_http_status(&self) -> Option<&HttpStatusError> {
        match self {
            Self::HttpStatus(h) => Some(h.as_ref()),
            Self::Url(u) => u.source.as_http_status(),
            Self::Context { source, .. } => source.as_http_status(),
            Self::External(e) => find_in_source_chain::<HttpStatusError>(e.as_ref()),
            _ => None,
        }
    }

    /// Returns `true` when this error represents context cancellation.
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

/// `url` without the user and password it may carry.
pub(crate) fn redact_userinfo(url: &str) -> String {
    let start = url.find("://").map_or(0, |i| i + 3);
    match url[start..].rfind('@') {
        Some(at) => format!("{}***{}", &url[..start], &url[start + at..]),
        None => url.to_owned(),
    }
}

/// Walks the `source()` chain of `err`, returning the first error of type `T`.
#[must_use]
pub fn find_in_source_chain<'a, T: StdError + 'static>(
    err: &'a (dyn StdError + 'static),
) -> Option<&'a T> {
    let mut cur: Option<&(dyn StdError + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(t) = e.downcast_ref::<T>() {
            return Some(t);
        }
        if let Some(boxed) = e.downcast_ref::<Box<T>>() {
            return Some(boxed.as_ref());
        }
        cur = e.source();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct CustomHostErr(u16);

    impl std::fmt::Display for CustomHostErr {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "host {}", self.0)
        }
    }

    impl StdError for CustomHostErr {}

    #[test]
    fn source_chain_preserves_wrapped_error_types() {
        let ext = LlmError::external(CustomHostErr(529));
        assert_eq!(
            find_in_source_chain::<CustomHostErr>(&ext).map(|e| e.0),
            Some(529)
        );

        let ctx = LlmError::Ctx(CtxError::Canceled);
        assert_eq!(
            find_in_source_chain::<CtxError>(&ctx).copied(),
            Some(CtxError::Canceled)
        );

        let http = LlmError::HttpStatus(Box::new(HttpStatusError {
            status: 429,
            body: String::new(),
            headers: HeaderMap::new(),
            message: "rate limited".into(),
        }));
        assert_eq!(
            find_in_source_chain::<HttpStatusError>(&http).map(|e| e.status),
            Some(429)
        );

        let url = LlmError::Url(Box::new(UrlError {
            op: "Post".into(),
            url: "http://example.test".into(),
            source: Box::new(LlmError::Ctx(CtxError::DeadlineExceeded)),
        }));
        assert_eq!(
            find_in_source_chain::<UrlError>(&url).map(|e| e.op.as_str()),
            Some("Post")
        );
        assert_eq!(
            find_in_source_chain::<CtxError>(&url).copied(),
            Some(CtxError::DeadlineExceeded)
        );
    }
}
