//! Upstream and gateway error classification (ported from omp `error/gateway.ts`).

use std::sync::LazyLock;

use noruma_llm::context::{CtxError, Error, HttpStatusError, find_in_chain};
use regex::Regex;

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

/// Classifies an upstream or internal error into gateway HTTP status and error type.
///
/// Order:
/// 1. `CtxError::Canceled` → 499 `request_aborted`
/// 2. Explicit `HttpStatusError` in the error chain
/// 3. Embedded contextual 3-digit status code in the message
/// 4. Word-bounded heuristics (rate limit before auth; invalid request; fallback 502)
pub fn classify_error(err: &Error) -> ClassifiedError {
    if let Some(ctx_err) = find_in_chain::<CtxError>(err.as_ref()) {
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

    if let Some(http_err) = find_in_chain::<HttpStatusError>(err.as_ref()) {
        let message = if http_err.message.is_empty() {
            err.to_string()
        } else {
            http_err.message.clone()
        };
        return bucket_status(http_err.status, message);
    }

    classify_message(&err.to_string())
}

/// Classifies a plain error message string.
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

    use super::*;

    #[test]
    fn classifies_http_status_errors() {
        let e: Error = Box::new(HttpStatusError {
            status: 429,
            body: String::new(),
            headers: HeaderMap::new(),
            message: "HTTP 429".into(),
        });
        let c = classify_error(&e);
        assert_eq!((c.status, c.error_type), (429, "rate_limit_error"));

        let e: Error = Box::new(HttpStatusError {
            status: 403,
            body: String::new(),
            headers: HeaderMap::new(),
            message: "forbidden".into(),
        });
        let c = classify_error(&e);
        assert_eq!((c.status, c.error_type), (403, "authentication_error"));

        let e: Error = Box::new(HttpStatusError {
            status: 503,
            body: String::new(),
            headers: HeaderMap::new(),
            message: "overloaded".into(),
        });
        let c = classify_error(&e);
        assert_eq!((c.status, c.error_type), (503, "upstream_error"));

        let e: Error = Box::new(HttpStatusError {
            status: 529,
            body: String::new(),
            headers: HeaderMap::new(),
            message: "overloaded_error".into(),
        });
        let c = classify_error(&e);
        assert_eq!((c.status, c.error_type), (529, "overloaded_error"));
    }

    #[test]
    fn word_boundaries_avoid_false_rate_limit_matches() {
        let c = classify_message("GenerateContentRequest failed with bad request");
        assert_eq!((c.status, c.error_type), (400, "invalid_request_error"));

        let c = classify_message("You have hit your ChatGPT usage limit");
        assert_eq!((c.status, c.error_type), (429, "rate_limit_error"));

        let cancel: Error = Box::new(CtxError::Canceled);
        let c = classify_error(&cancel);
        assert_eq!((c.status, c.error_type), (499, "request_aborted"));
    }
}
