//! Wire-protocol codecs translating Anthropic Messages, OpenAI Responses, and OpenAI Chat
//! Completions to/from `noruma-llm`'s canonical [`CompletionRequest`] and
//! [`StreamEvent`](noruma_llm::StreamEvent) types.

pub mod anthropic;
pub mod chat;
pub mod responses;

use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use http::header::CONTENT_TYPE;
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
    #[must_use]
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
#[must_use]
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
#[must_use]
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
#[must_use]
pub fn wire_call_id(id: &str) -> &str {
    id.split_once('|').map_or(id, |(left, _)| left)
}

/// Builds an OpenAI-envelope JSON error response: `{"error":{"message","type"}}`.
#[must_use]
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
#[must_use]
pub fn capture_passthrough_headers(headers: &HeaderMap) -> HeaderMap {
    let mut out = HeaderMap::new();
    for (name, val) in headers {
        let s = name.as_str();
        let allowed = PASSTHROUGH_HEADERS.contains(&s) || s.starts_with("x-stainless-");
        if allowed && !val.as_bytes().is_empty() {
            out.append(name.clone(), val.clone());
        }
    }
    out
}

/// Current Unix timestamp in seconds.
#[must_use]
pub fn now_unix_secs() -> i64 {
    chrono::Utc::now().timestamp()
}

/// Stream-building and SSE-parsing helpers shared by the codec unit tests.
#[cfg(test)]
pub(crate) mod test_support {
    use axum::body::Body;
    use futures::StreamExt as _;
    use noruma_llm::context::BoxStream;
    use noruma_llm::{LlmError, Result as LlmResult, StreamEvent, Usage};

    /// One parsed SSE frame: optional `event:` name and the raw `data:` payload.
    pub(crate) struct Frame {
        pub event: Option<String>,
        pub data: String,
    }

    impl Frame {
        pub fn json(&self) -> serde_json::Value {
            serde_json::from_str(&self.data).unwrap_or_else(|e| panic!("{e}: {}", self.data))
        }
    }

    pub(crate) fn start(input_tokens: u64, cache_read_tokens: u64) -> StreamEvent {
        StreamEvent::MessageStart {
            usage: Usage {
                input_tokens,
                cache_read_tokens,
                ..Usage::default()
            },
        }
    }

    pub(crate) fn delta(stop_reason: &str, output_tokens: u64) -> StreamEvent {
        StreamEvent::MessageDelta {
            stop_reason: (!stop_reason.is_empty()).then(|| stop_reason.to_owned()),
            usage: Usage {
                output_tokens,
                ..Usage::default()
            },
        }
    }

    pub(crate) fn tool_start(index: usize, id: &str, name: &str) -> StreamEvent {
        StreamEvent::ToolUseStart {
            index,
            id: id.to_owned(),
            name: name.to_owned(),
        }
    }

    pub(crate) fn tool_input(index: usize, json: &str) -> StreamEvent {
        StreamEvent::ToolInputJson {
            index,
            partial_json: json.to_owned(),
        }
    }

    pub(crate) fn fail(msg: &str) -> LlmResult<StreamEvent> {
        Err(LlmError::message(msg))
    }

    pub(crate) fn stream_of(items: Vec<LlmResult<StreamEvent>>) -> BoxStream<StreamEvent> {
        futures::stream::iter(items).boxed()
    }

    pub(crate) fn ok_stream(events: Vec<StreamEvent>) -> BoxStream<StreamEvent> {
        stream_of(events.into_iter().map(Ok).collect())
    }

    /// Collects a finished SSE body and splits it into frames (comments are skipped).
    pub(crate) async fn frames(body: Body) -> Vec<Frame> {
        let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.ends_with("\n\n"), "unterminated SSE body: {text:?}");
        text.split("\n\n")
            .filter(|chunk| !chunk.is_empty() && !chunk.starts_with(':'))
            .map(|chunk| {
                let mut event = None;
                let mut data = String::new();
                for line in chunk.lines() {
                    if let Some(e) = line.strip_prefix("event: ") {
                        event = Some(e.to_owned());
                    } else if let Some(d) = line.strip_prefix("data: ") {
                        d.clone_into(&mut data);
                    } else {
                        panic!("unexpected SSE line {line:?}");
                    }
                }
                Frame { event, data }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use http::header::HeaderName;
    use noruma_llm::{Ctx, CtxError};

    use super::*;

    async fn body_json(resp: Response) -> Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[test]
    fn decode_data_uri_valid() {
        assert_eq!(
            decode_data_uri("data:image/png;base64,AAAA"),
            Some(("image/png".to_owned(), "AAAA".to_owned()))
        );
        assert_eq!(
            decode_data_uri("data: image/png ;base64, AAAA "),
            Some(("image/png".to_owned(), "AAAA".to_owned()))
        );
    }

    #[test]
    fn decode_data_uri_rejects_malformed() {
        for uri in [
            "http://x",
            "data:image/png,AAAA",
            "data:;base64,AAAA",
            "data:image/png;base64,  ",
            "data:image/png;base64",
        ] {
            assert_eq!(decode_data_uri(uri), None, "{uri}");
        }
    }

    #[test]
    fn image_source_from_url_data_vs_url() {
        assert_eq!(
            image_source_from_url("data:image/png;base64,AAAA"),
            Some(json!({"type":"base64","media_type":"image/png","data":"AAAA"}))
        );
        assert_eq!(
            image_source_from_url(" https://x/a.png "),
            Some(json!({"type":"url","url":"https://x/a.png"}))
        );
        assert_eq!(image_source_from_url(""), None);
        assert_eq!(image_source_from_url("   "), None);
        assert_eq!(
            image_source_from_url("data:image/png,AAAA"),
            Some(json!({"type":"url","url":"data:image/png,AAAA"}))
        );
    }

    #[test]
    fn wire_call_id_strips_item_suffix() {
        assert_eq!(wire_call_id("call_1|fc_9"), "call_1");
        assert_eq!(wire_call_id("call_1"), "call_1");
        assert_eq!(wire_call_id("|x"), "");
        assert_eq!(wire_call_id("a|b|c"), "a");
    }

    #[test]
    fn passthrough_headers_allowlist() {
        let mut h = HeaderMap::new();
        h.append("anthropic-beta", HeaderValue::from_static("b1"));
        h.append(
            HeaderName::from_bytes(b"X-Stainless-Lang").unwrap(),
            HeaderValue::from_static("rs"),
        );
        h.append("openai-project", HeaderValue::from_static("p"));
        h.append("authorization", HeaderValue::from_static("x"));
        h.append("x-api-key", HeaderValue::from_static("k"));
        h.append("anthropic-version", HeaderValue::from_static(""));
        h.append("anthropic-beta", HeaderValue::from_static("b2"));

        let out = capture_passthrough_headers(&h);
        let betas: Vec<_> = out.get_all("anthropic-beta").iter().collect();
        assert_eq!(betas, ["b1", "b2"]);
        assert_eq!(out.get("x-stainless-lang").unwrap(), "rs");
        assert_eq!(out.get("openai-project").unwrap(), "p");
        assert!(out.get("authorization").is_none());
        assert!(out.get("x-api-key").is_none());
        assert!(out.get("anthropic-version").is_none());
        assert_eq!(out.len(), 4);
    }

    #[tokio::test]
    async fn openai_error_response_envelope() {
        let resp = openai_error_response(429, "rate_limit_error", "slow down");
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            resp.headers().get(CONTENT_TYPE).unwrap(),
            "application/json"
        );
        assert_eq!(
            body_json(resp).await,
            json!({"error":{"message":"slow down","type":"rate_limit_error"}})
        );

        let resp = openai_error_response(9999, "t", "m");
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn stream_drop_guard_cancels_on_drop() {
        let (ctx, cancel) = Ctx::background().with_cancel();
        assert_eq!(ctx.err(), None);
        drop(StreamDropGuard::new(cancel, None));
        assert_eq!(ctx.err(), Some(CtxError::Canceled));
    }
}
