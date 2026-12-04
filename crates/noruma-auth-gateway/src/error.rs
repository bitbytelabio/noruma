//! Typed gateway errors (`thiserror`) and upstream error classification (ported from omp
//! `error/gateway.ts`).

use std::sync::LazyLock;

use noruma_auth::AuthError;
use noruma_llm::{CtxError, LlmError};
use regex::Regex;

/// Convenient result alias using [`GatewayError`].
pub type Result<T, E = GatewayError> = std::result::Result<T, E>;

/// Typed errors produced by `noruma-auth-gateway` configuration, token handling, client loading,
/// wire request parsing, and CLI subcommands.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum GatewayError {
    /// Underlying `noruma-auth` pool, store, or OAuth error.
    #[error(transparent)]
    Auth(#[from] AuthError),

    /// Underlying `noruma-llm` provider or transport error.
    #[error(transparent)]
    Llm(#[from] LlmError),

    /// Filesystem or network I/O failure with operation context.
    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },

    /// Failed to parse TOML configuration.
    #[error("parse {target}: {source}")]
    ConfigParse {
        target: String,
        #[source]
        source: toml::de::Error,
    },

    /// Invalid or malformed `clients.json` configuration.
    #[error("invalid clients.json: {0}")]
    InvalidClients(String),

    /// Invalid inbound HTTP request payload for a gateway wire codec.
    #[error("{0}")]
    InvalidRequest(String),

    /// Cryptographic entropy generation error (gateway bearer token).
    #[error("generate gateway token entropy: {0}")]
    Entropy(#[from] getrandom::Error),

    /// Unsupported CLI invocation or missing resource.
    #[error("{0}")]
    Cli(String),
}

impl GatewayError {
    /// Wraps an [`std::io::Error`] with contextual information.
    #[must_use]
    pub fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }

    /// Wraps a TOML deserialization failure with its file/target label.
    #[must_use]
    pub fn config_parse(target: impl Into<String>, source: toml::de::Error) -> Self {
        Self::ConfigParse {
            target: target.into(),
            source,
        }
    }

    /// Builds a [`GatewayError::InvalidClients`] error.
    #[must_use]
    pub fn invalid_clients(msg: impl Into<String>) -> Self {
        Self::InvalidClients(msg.into())
    }

    /// Builds a [`GatewayError::InvalidRequest`] error.
    #[must_use]
    pub fn invalid_request(msg: impl Into<String>) -> Self {
        Self::InvalidRequest(msg.into())
    }

    /// Builds a [`GatewayError::Cli`] error.
    #[must_use]
    pub fn cli(msg: impl Into<String>) -> Self {
        Self::Cli(msg.into())
    }
}

/// Classified HTTP status, format-neutral error type, and human-readable message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassifiedError {
    pub status: u16,
    pub error_type: &'static str,
    pub message: String,
}

static EMBEDDED_STATUS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\bHTTP\b|\bAPI error\b|\bstatus(?:[- _]?code)?\b)\s*[:=]?\s*\(?\s*(\d{3})\b|\((\d{3})\)")
        .expect("static regex")
});

static ABORT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\baborted\b|\babort signal\b").expect("static regex"));

static RATE_LIMIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\brate[- _]?limit(?:s|ed|ing)?\b|\bquota(?:_exceeded| exceeded)?\b|\btoo[- _]many[- _]requests\b|\busage[- _]?limit\b|\blimit[- _]?reached\b",
    )
    .expect("static regex")
});

static AUTH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:unauthorized|forbidden)\b").expect("static regex"));

static BAD_REQUEST_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:unsupported|invalid_request|invalid request|bad request|malformed)\b")
        .expect("static regex")
});

/// Classifies an upstream [`LlmError`] into gateway HTTP status and error type.
///
/// Order:
/// 1. `LlmError::Ctx(_)` / `err.as_ctx_error()` → 499 `request_aborted` (or 502 deadline)
/// 2. Explicit `HttpStatusError` via `err.as_http_status()`
/// 3. Embedded contextual 3-digit status code in the message
/// 4. Word-bounded heuristics (rate limit before auth; invalid request; fallback 502)
#[must_use]
pub fn classify_error(err: &LlmError) -> ClassifiedError {
    if let Some(ctx_err) = err.as_ctx_error() {
        return match ctx_err {
            CtxError::Canceled => ClassifiedError {
                status: 499,
                error_type: "request_aborted",
                message: "client closed request".to_owned(),
            },
            CtxError::DeadlineExceeded => ClassifiedError {
                status: 502,
                error_type: "upstream_error",
                message: ctx_err.to_string(),
            },
        };
    }

    if let Some(http_err) = err.as_http_status() {
        let message = if http_err.message.is_empty() {
            err.to_string()
        } else {
            http_err.message.clone()
        };
        return bucket_status(http_err.status, message);
    }

    classify_message(&err.to_string())
}

/// Classifies an [`AuthError`] into gateway HTTP status and error type.
#[must_use]
pub fn classify_auth_error(err: &AuthError) -> ClassifiedError {
    match err {
        AuthError::Llm(llm_err) => classify_error(llm_err),
        other => classify_message(&other.to_string()),
    }
}

/// Classifies a plain error message string.
#[must_use]
pub fn classify_message(message: &str) -> ClassifiedError {
    if let Some(code) = extract_embedded_status(message) {
        return bucket_status(code, message.to_owned());
    }
    if ABORT_RE.is_match(message) {
        return ClassifiedError {
            status: 499,
            error_type: "request_aborted",
            message: message.to_owned(),
        };
    }
    if RATE_LIMIT_RE.is_match(message) {
        return ClassifiedError {
            status: 429,
            error_type: "rate_limit_error",
            message: message.to_owned(),
        };
    }
    if AUTH_RE.is_match(message) {
        return ClassifiedError {
            status: 401,
            error_type: "authentication_error",
            message: message.to_owned(),
        };
    }
    if BAD_REQUEST_RE.is_match(message) {
        return ClassifiedError {
            status: 400,
            error_type: "invalid_request_error",
            message: message.to_owned(),
        };
    }
    ClassifiedError {
        status: 502,
        error_type: "upstream_error",
        message: message.to_owned(),
    }
}

fn bucket_status(status: u16, message: String) -> ClassifiedError {
    match status {
        401 | 403 => ClassifiedError {
            status,
            error_type: "authentication_error",
            message,
        },
        429 => ClassifiedError {
            status: 429,
            error_type: "rate_limit_error",
            message,
        },
        400..=499 => ClassifiedError {
            status,
            error_type: "invalid_request_error",
            message,
        },
        529 => ClassifiedError {
            status: 529,
            error_type: "overloaded_error",
            message,
        },
        500..=599 => ClassifiedError {
            status,
            error_type: "upstream_error",
            message,
        },
        _ => ClassifiedError {
            status: 502,
            error_type: "upstream_error",
            message,
        },
    }
}

fn extract_embedded_status(message: &str) -> Option<u16> {
    let caps = EMBEDDED_STATUS_RE.captures(message)?;
    let raw = caps.get(1).or_else(|| caps.get(2))?.as_str();
    let code = raw.parse::<u16>().ok()?;
    (100..600).contains(&code).then_some(code)
}

#[cfg(test)]
mod tests {
    use http::HeaderMap;
    use noruma_llm::{HttpStatusError, UrlError};

    use super::*;

    fn http_err(status: u16, message: &str) -> LlmError {
        LlmError::HttpStatus(Box::new(HttpStatusError {
            status,
            body: String::new(),
            headers: HeaderMap::new(),
            message: message.to_owned(),
        }))
    }

    #[test]
    fn classifies_http_status_errors() {
        let c = classify_error(&http_err(429, "HTTP 429"));
        assert_eq!((c.status, c.error_type), (429, "rate_limit_error"));

        let c = classify_error(&http_err(403, "forbidden"));
        assert_eq!((c.status, c.error_type), (403, "authentication_error"));

        let c = classify_error(&http_err(503, "overloaded"));
        assert_eq!((c.status, c.error_type), (503, "upstream_error"));

        let c = classify_error(&http_err(529, "overloaded_error"));
        assert_eq!((c.status, c.error_type), (529, "overloaded_error"));

        // Nested inside UrlError / Context preserves typed classification.
        let wrapped = LlmError::Url(Box::new(UrlError {
            op: "Post".to_owned(),
            url: "https://api.anthropic.com/v1/messages".to_owned(),
            source: Box::new(http_err(429, "slow down")),
        }));
        let c = classify_error(&wrapped);
        assert_eq!(
            (c.status, c.error_type, c.message.as_str()),
            (429, "rate_limit_error", "slow down")
        );

        let auth_wrapped = AuthError::from(http_err(401, "expired"));
        let c = classify_auth_error(&auth_wrapped);
        assert_eq!((c.status, c.error_type), (401, "authentication_error"));
    }

    #[test]
    fn word_boundaries_avoid_false_rate_limit_matches() {
        let c = classify_message("GenerateContentRequest failed with bad request");
        assert_eq!((c.status, c.error_type), (400, "invalid_request_error"));

        let c = classify_message("You have hit your ChatGPT usage limit");
        assert_eq!((c.status, c.error_type), (429, "rate_limit_error"));

        let cancel = LlmError::Ctx(CtxError::Canceled);
        let c = classify_error(&cancel);
        assert_eq!((c.status, c.error_type), (499, "request_aborted"));

        let deadline = LlmError::Ctx(CtxError::DeadlineExceeded);
        let c = classify_error(&deadline);
        assert_eq!((c.status, c.error_type), (502, "upstream_error"));
    }
}
