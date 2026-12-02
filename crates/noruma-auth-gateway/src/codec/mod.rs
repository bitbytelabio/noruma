//! Wire-protocol codecs translating Anthropic Messages, OpenAI Responses, and OpenAI Chat
//! Completions to/from `noruma-llm`'s canonical [`CompletionRequest`] and
//! [`StreamEvent`](noruma_llm::types::StreamEvent) types.

pub mod anthropic;
pub mod chat;
pub mod responses;

use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use http::header::{CONTENT_TYPE, HeaderName};
use http::{HeaderMap, HeaderValue};
use noruma_llm::CompletionRequest;
use noruma_llm::context::CancelFn;
use serde_json::{Value, json};

use crate::clients::ClientScope;

/// Parsed inbound chat request shared across all three gateway wire formats.
#[derive(Debug)]
pub struct ParsedRequest {
    pub model: String,
    pub req: CompletionRequest,
    pub stream: bool,
    pub session_key: String,
    pub include_stream_usage: bool,
}

/// Cancels an upstream [`noruma_llm::Ctx`] and releases a scoped client hold on drop.
pub struct StreamDropGuard {
    cancel: CancelFn,
    _client_hold: Option<Arc<ClientScope>>,
}

impl StreamDropGuard {
    pub fn new(cancel: CancelFn, client_hold: Option<Arc<ClientScope>>) -> Self {
        StreamDropGuard {
            cancel,
            _client_hold: client_hold,
        }
    }
}

impl Drop for StreamDropGuard {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// Decodes a `data:<media_type>;base64,<payload>` URI into `(media_type, base64_data)`.
pub fn decode_data_uri(uri: &str) -> Option<(String, String)> {
    let rest = uri.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let media_type = meta.strip_suffix(";base64")?.trim();
    if media_type.is_empty() || data.trim().is_empty() {
        return None;
    }
    Some((media_type.to_owned(), data.trim().to_owned()))
}

/// Converts an OpenAI image URL or data URI into an Anthropic `image.source` JSON value.
pub fn image_source_from_url(url: &str) -> Option<Value> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((media_type, data)) = decode_data_uri(trimmed) {
        return Some(json!({
            "type": "base64",
            "media_type": media_type,
            "data": data,
        }));
    }
    Some(json!({
        "type": "url",
        "url": trimmed,
    }))
}

/// Strips any composite `|item_id` suffix from a Responses tool call id.
pub fn wire_call_id(id: &str) -> &str {
    id.split_once('|').map_or(id, |(left, _)| left)
}

/// Builds an OpenAI-envelope JSON error response: `{"error":{"message","type"}}`.
pub fn openai_error_response(status: u16, err_type: &str, message: &str) -> Response {
    let code = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
    let body = serde_json::to_string(&json!({
        "error": {
            "message": message,
            "type": err_type,
        }
    }))
    .unwrap_or_else(|_| {
        r#"{"error":{"message":"internal error","type":"upstream_error"}}"#.to_owned()
    });
    (
        code,
        [(CONTENT_TYPE, HeaderValue::from_static("application/json"))],
        body,
    )
        .into_response()
}

/// Allow-listed inbound headers forwarded upstream for unscoped gateway-token requests.
const PASSTHROUGH_HEADERS: &[&str] = &[
    "anthropic-beta",
    "anthropic-version",
    "anthropic-user-profile-id",
    "openai-organization",
    "openai-project",
    "openai-beta",
];

/// Captures safe passthrough headers for unscoped requests (dropped for scoped clients).
pub fn capture_passthrough_headers(headers: &HeaderMap) -> HeaderMap {
    let mut out = HeaderMap::new();
    for (name, val) in headers {
        let lower = name.as_str().to_ascii_lowercase();
        let allowed =
            PASSTHROUGH_HEADERS.contains(&lower.as_str()) || lower.starts_with("x-stainless-");
        if allowed
            && !val.as_bytes().is_empty()
            && let Ok(hname) = HeaderName::from_bytes(lower.as_bytes())
        {
            out.append(hname, val.clone());
        }
    }
    out
}

/// Current Unix timestamp in seconds.
pub fn now_unix_secs() -> i64 {
    chrono::Utc::now().timestamp()
}
