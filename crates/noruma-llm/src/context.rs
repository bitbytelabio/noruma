//! Lock-free execution context, streaming types, and HTTP client primitives.
//!
//! Every `noruma-*` crate builds on these types:
//! - [`Ctx`]: lock-free cancellation (`CancellationToken` + `AtomicU8`), optional deadline,
//!   typed session/transcript metadata, and lazy host extensions.
//! - [`RoundTripper`], [`HttpClient`], [`Request`], [`Response`]: HTTP client abstraction.
//! - [`BoxStream`]: pull stream whose terminal error is yielded as the last item.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

use base64::Engine as _;
use bytes::Bytes;
use futures::StreamExt as _;
pub use futures::future::BoxFuture;
use http::HeaderMap;
use http::header::{AUTHORIZATION, HeaderValue};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use url::Url;

pub use crate::error::{CtxError, HttpStatusError, LlmError, Result, UrlError};

/// A pinned, boxed pull stream. A terminal error is yielded as the last item; nothing runs until
/// the consumer polls, and dropping the stream cancels it.
pub type BoxStream<T, E = LlmError> =
    futures::stream::BoxStream<'static, std::result::Result<T, E>>;

// ---------------------------------------------------------------- context

const REASON_ACTIVE: u8 = 0;
const REASON_CANCELED: u8 = 1;
const REASON_DEADLINE: u8 = 2;

#[inline]
const fn decode_reason(raw: u8) -> Option<CtxError> {
    match raw {
        REASON_CANCELED => Some(CtxError::Canceled),
        REASON_DEADLINE => Some(CtxError::DeadlineExceeded),
        _ => None,
    }
}

#[inline]
const fn encode_reason(r: CtxError) -> u8 {
    match r {
        CtxError::Canceled => REASON_CANCELED,
        CtxError::DeadlineExceeded => REASON_DEADLINE,
    }
}

type Extensions = HashMap<TypeId, Arc<dyn Any + Send + Sync>>;

struct CtxInner {
    token: CancellationToken,
    reason: AtomicU8,
    deadline: Option<Instant>,
    parent: Option<Arc<CtxInner>>,
    session_id: Option<Arc<str>>,
    transcript_path: Option<Arc<Path>>,
    working_dir: Option<Arc<Path>>,
    extensions: Option<Arc<Extensions>>,
}

impl CtxInner {
    #[inline]
    fn set_reason(&self, r: CtxError) {
        let _ = self.reason.compare_exchange(
            REASON_ACTIVE,
            encode_reason(r),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    fn err(&self) -> Option<CtxError> {
        // Ultra-fast path: uncancelled token and no deadline => guaranteed active.
        if !self.token.is_cancelled() && self.deadline.is_none() {
            return None;
        }
        if let Some(own) = decode_reason(self.reason.load(Ordering::Acquire)) {
            return Some(own);
        }
        let mut cur = self.parent.as_deref();
        while let Some(p) = cur {
            if let Some(e) = decode_reason(p.reason.load(Ordering::Acquire)) {
                return Some(e);
            }
            if let Some(d) = p.deadline
                && Instant::now() >= d
            {
                p.set_reason(CtxError::DeadlineExceeded);
                p.token.cancel();
                return Some(CtxError::DeadlineExceeded);
            }
            cur = p.parent.as_deref();
        }
        if let Some(d) = self.deadline
            && Instant::now() >= d
        {
            self.set_reason(CtxError::DeadlineExceeded);
            self.token.cancel();
            return Some(CtxError::DeadlineExceeded);
        }
        if self.token.is_cancelled() {
            return Some(CtxError::Canceled);
        }
        None
    }
}

/// Lock-free execution context carrying cancellation, optional deadline, and session metadata.
///
/// Cloning is an $O(1)$ [`Arc`] refcount increment; derived contexts observe parent cancellation,
/// never the reverse.
#[derive(Clone)]
pub struct Ctx {
    inner: Arc<CtxInner>,
}

impl Default for Ctx {
    fn default() -> Self {
        Self::background()
    }
}

impl fmt::Debug for Ctx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ctx")
            .field("deadline", &self.inner.deadline)
            .field("session_id", &self.inner.session_id)
            .field("err", &self.err())
            .finish_non_exhaustive()
    }
}

/// Cancels the [`Ctx`] returned alongside it.
#[derive(Clone)]
pub struct CancelFn {
    inner: Arc<CtxInner>,
}

impl fmt::Debug for CancelFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CancelFn")
            .field("cancelled", &self.inner.token.is_cancelled())
            .finish()
    }
}

impl CancelFn {
    /// Cancels with [`CtxError::Canceled`]; later calls are no-ops.
    pub fn cancel(&self) {
        self.inner.set_reason(CtxError::Canceled);
        self.inner.token.cancel();
    }
}

impl Ctx {
    /// Root context with no deadline or metadata.
    #[must_use]
    pub fn background() -> Self {
        Self {
            inner: Arc::new(CtxInner {
                token: CancellationToken::new(),
                reason: AtomicU8::new(REASON_ACTIVE),
                deadline: None,
                parent: None,
                session_id: None,
                transcript_path: None,
                working_dir: None,
                extensions: None,
            }),
        }
    }

    fn child(&self, deadline: Option<Instant>) -> Self {
        Self {
            inner: Arc::new(CtxInner {
                token: self.inner.token.child_token(),
                reason: AtomicU8::new(REASON_ACTIVE),
                deadline,
                parent: Some(Arc::clone(&self.inner)),
                session_id: self.inner.session_id.clone(),
                transcript_path: self.inner.transcript_path.clone(),
                working_dir: self.inner.working_dir.clone(),
                extensions: self.inner.extensions.clone(),
            }),
        }
    }

    /// Derives a child context cancelled by the returned [`CancelFn`].
    #[must_use]
    pub fn with_cancel(&self) -> (Self, CancelFn) {
        let c = self.child(self.inner.deadline);
        let f = CancelFn {
            inner: Arc::clone(&c.inner),
        };
        (c, f)
    }

    /// Like [`Ctx::with_cancel`], but the session id, transcript path, working directory and
    /// extensions come from `values` (e.g. a detached root cancelled by its own owner that must
    /// still carry a spawning request's metadata).
    #[must_use]
    pub fn with_cancel_values_of(&self, values: &Ctx) -> (Self, CancelFn) {
        let c = Self {
            inner: Arc::new(CtxInner {
                token: self.inner.token.child_token(),
                reason: AtomicU8::new(REASON_ACTIVE),
                deadline: self.inner.deadline,
                parent: Some(Arc::clone(&self.inner)),
                session_id: values.inner.session_id.clone(),
                transcript_path: values.inner.transcript_path.clone(),
                working_dir: values.inner.working_dir.clone(),
                extensions: values.inner.extensions.clone(),
            }),
        };
        let f = CancelFn {
            inner: Arc::clone(&c.inner),
        };
        (c, f)
    }

    /// Derives a child context expiring at the earlier of `deadline` and the parent's deadline.
    #[must_use]
    pub fn with_deadline(&self, deadline: Instant) -> (Self, CancelFn) {
        let d = match self.inner.deadline {
            Some(p) if p < deadline => p,
            _ => deadline,
        };
        let c = self.child(Some(d));
        let f = CancelFn {
            inner: Arc::clone(&c.inner),
        };
        (c, f)
    }

    /// Derives a child context expiring after `d`.
    #[must_use]
    pub fn with_timeout(&self, d: Duration) -> (Self, CancelFn) {
        self.with_deadline(Instant::now() + d)
    }

    /// Attaches a session identifier to a derived context.
    #[must_use]
    pub fn with_session_id(&self, session_id: impl Into<Arc<str>>) -> Self {
        Self {
            inner: Arc::new(CtxInner {
                token: self.inner.token.clone(),
                reason: AtomicU8::new(self.inner.reason.load(Ordering::Acquire)),
                deadline: self.inner.deadline,
                parent: Some(Arc::clone(&self.inner)),
                session_id: Some(session_id.into()),
                transcript_path: self.inner.transcript_path.clone(),
                working_dir: self.inner.working_dir.clone(),
                extensions: self.inner.extensions.clone(),
            }),
        }
    }

    /// Session identifier attached to this context, if any.
    #[must_use]
    pub fn session_id(&self) -> Option<&str> {
        self.inner.session_id.as_deref()
    }

    /// Attaches a transcript file path to a derived context.
    #[must_use]
    pub fn with_transcript_path(&self, path: impl Into<Arc<Path>>) -> Self {
        Self {
            inner: Arc::new(CtxInner {
                token: self.inner.token.clone(),
                reason: AtomicU8::new(self.inner.reason.load(Ordering::Acquire)),
                deadline: self.inner.deadline,
                parent: Some(Arc::clone(&self.inner)),
                session_id: self.inner.session_id.clone(),
                transcript_path: Some(path.into()),
                working_dir: self.inner.working_dir.clone(),
                extensions: self.inner.extensions.clone(),
            }),
        }
    }

    /// Transcript file path attached to this context, if any.
    #[must_use]
    pub fn transcript_path(&self) -> Option<&Path> {
        self.inner.transcript_path.as_deref()
    }

    /// Attaches a working directory path to a derived context.
    #[must_use]
    pub fn with_working_dir(&self, path: impl Into<Arc<Path>>) -> Self {
        Self {
            inner: Arc::new(CtxInner {
                token: self.inner.token.clone(),
                reason: AtomicU8::new(self.inner.reason.load(Ordering::Acquire)),
                deadline: self.inner.deadline,
                parent: Some(Arc::clone(&self.inner)),
                session_id: self.inner.session_id.clone(),
                transcript_path: self.inner.transcript_path.clone(),
                working_dir: Some(path.into()),
                extensions: self.inner.extensions.clone(),
            }),
        }
    }

    /// Working directory path attached to this context, if any.
    #[must_use]
    pub fn working_dir(&self) -> Option<&Path> {
        self.inner.working_dir.as_deref()
    }

    /// Attaches an immutable host-defined extension value keyed by its type.
    #[must_use]
    pub fn with_extension<T: Any + Send + Sync>(&self, v: T) -> Self {
        let mut map = self
            .inner
            .extensions
            .as_deref()
            .cloned()
            .unwrap_or_default();
        map.insert(TypeId::of::<T>(), Arc::new(v));
        Self {
            inner: Arc::new(CtxInner {
                token: self.inner.token.clone(),
                reason: AtomicU8::new(self.inner.reason.load(Ordering::Acquire)),
                deadline: self.inner.deadline,
                parent: Some(Arc::clone(&self.inner)),
                session_id: self.inner.session_id.clone(),
                transcript_path: self.inner.transcript_path.clone(),
                working_dir: self.inner.working_dir.clone(),
                extensions: Some(Arc::new(map)),
            }),
        }
    }

    /// Looks up a host extension stored under type `T`.
    #[must_use]
    pub fn extension<T: Any + Send + Sync>(&self) -> Option<&T> {
        self.inner
            .extensions
            .as_ref()?
            .get(&TypeId::of::<T>())
            .and_then(|v| v.downcast_ref::<T>())
    }

    /// Underlying cancellation token for integration with `tokio_util`.
    #[must_use]
    pub fn cancellation_token(&self) -> &CancellationToken {
        &self.inner.token
    }

    /// Deadline, if any.
    #[must_use]
    pub fn deadline(&self) -> Option<Instant> {
        self.inner.deadline
    }

    /// Why the context is done, or `None` while active.
    #[inline]
    #[must_use]
    pub fn err(&self) -> Option<CtxError> {
        self.inner.err()
    }

    /// Returns `Ok(())` while active or `Err(CtxError)` once done.
    #[inline]
    pub fn check(&self) -> std::result::Result<(), CtxError> {
        match self.err() {
            None => Ok(()),
            Some(e) => Err(e),
        }
    }

    /// Completes once the context is cancelled or past its deadline.
    pub async fn done(&self) {
        match self.inner.deadline {
            Some(d) => {
                tokio::select! {
                    () = self.inner.token.cancelled() => {}
                    () = tokio::time::sleep_until(d) => {
                        self.inner.set_reason(CtxError::DeadlineExceeded);
                        self.inner.token.cancel();
                    }
                }
            }
            None => self.inner.token.cancelled().await,
        }
    }

    /// Returns the cancellation reason as an [`LlmError`], defaulting to [`CtxError::Canceled`].
    #[must_use]
    pub fn into_error(&self) -> LlmError {
        LlmError::Ctx(self.err().unwrap_or(CtxError::Canceled))
    }
}

// ---------------------------------------------------------------- HTTP client side

/// A streaming response body. Dropping it closes the stream.
pub type Body = futures::stream::BoxStream<'static, Result<Bytes>>;

/// Outgoing HTTP request.
#[derive(Clone, Debug)]
pub struct Request {
    /// HTTP method.
    pub method: String,
    /// Target URL.
    pub url: Url,
    /// Request headers.
    pub header: HeaderMap,
    /// Request body bytes.
    pub body: Bytes,
}

impl Request {
    /// Builds a request after validating the HTTP method and parsing `raw_url`.
    pub fn new(method: &str, raw_url: &str, body: Bytes) -> Result<Self> {
        if !valid_method(method) {
            return Err(LlmError::InvalidMethod(method.to_owned()));
        }
        let url = Url::parse(raw_url)?;
        Ok(Self {
            method: method.to_owned(),
            url,
            header: HeaderMap::new(),
            body,
        })
    }
}

fn valid_method(m: &str) -> bool {
    !m.is_empty()
        && m.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&c))
}

/// Incoming HTTP response.
pub struct Response {
    /// HTTP status code.
    pub status: u16,
    /// Response headers.
    pub header: HeaderMap,
    /// Response body stream.
    pub body: Body,
}

impl fmt::Debug for Response {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Response")
            .field("status", &self.status)
            .field("header", &self.header)
            .finish_non_exhaustive()
    }
}

impl Response {
    /// Reads the entire response body into a byte vector.
    pub async fn read_all(&mut self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        while let Some(chunk) = self.body.next().await {
            out.extend_from_slice(&chunk?);
        }
        Ok(out)
    }

    /// Reads as much of the response body as possible, returning partial bytes alongside any error.
    pub async fn read_all_lossy(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        while let Some(Ok(chunk)) = self.body.next().await {
            out.extend_from_slice(&chunk);
        }
        out
    }
}

/// Single HTTP round-trip transport seam.
pub trait RoundTripper: Send + Sync {
    /// Executes one request.
    fn round_trip<'a>(&'a self, ctx: &'a Ctx, req: Request) -> BoxFuture<'a, Result<Response>>;
}

/// HTTP client wrapping a [`RoundTripper`].
#[derive(Clone)]
pub struct HttpClient {
    transport: Arc<dyn RoundTripper>,
}

impl fmt::Debug for HttpClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HttpClient")
    }
}

impl HttpClient {
    /// Wraps `transport`.
    #[must_use]
    pub fn new(transport: Arc<dyn RoundTripper>) -> Self {
        Self { transport }
    }

    /// Executes `req`, populating Basic auth from URL userinfo if `Authorization` is unset and
    /// wrapping transport errors in [`UrlError`].
    pub async fn do_request(&self, ctx: &Ctx, mut req: Request) -> Result<Response> {
        if (!req.url.username().is_empty() || req.url.password().is_some())
            && !req.header.contains_key(AUTHORIZATION)
        {
            let mut cred = req.url.username().as_bytes().to_vec();
            cred.push(b':');
            if let Some(p) = req.url.password() {
                cred.extend_from_slice(p.as_bytes());
            }
            let val = format!(
                "Basic {}",
                base64::engine::general_purpose::STANDARD.encode(cred)
            );
            if let Ok(hv) = HeaderValue::from_str(&val) {
                req.header.insert(AUTHORIZATION, hv);
            }
        }
        let op = url_error_op(&req.method);
        let url = strip_password(&req.url);
        self.transport.round_trip(ctx, req).await.map_err(|err| {
            LlmError::Url(Box::new(UrlError {
                op,
                url,
                source: Box::new(err),
            }))
        })
    }
}

fn url_error_op(method: &str) -> String {
    let mut out = String::with_capacity(method.len());
    let mut chars = method.chars();
    if let Some(c) = chars.next() {
        out.push(c);
    }
    out.push_str(&chars.as_str().to_lowercase());
    out
}

fn strip_password(u: &Url) -> String {
    if u.password().is_none() {
        return u.to_string();
    }
    let mut cloned = u.clone();
    let _ = cloned.set_password(Some("***"));
    cloned.to_string()
}

/// Sleeps for `d` (a zero duration returns immediately).
pub async fn sleep(d: Duration) {
    if !d.is_zero() {
        tokio::time::sleep(d).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctx_metadata_extensions_and_cancel() {
        #[derive(Debug, PartialEq)]
        struct Sid(&'static str);

        let bg = Ctx::background();
        let v = bg
            .with_session_id("sess-1")
            .with_transcript_path(Path::new("/tmp/t.jsonl"))
            .with_extension(Sid("s1"));
        assert_eq!(v.session_id(), Some("sess-1"));
        assert_eq!(v.transcript_path(), Some(Path::new("/tmp/t.jsonl")));
        assert_eq!(v.extension::<Sid>(), Some(&Sid("s1")));
        assert!(bg.extension::<Sid>().is_none());

        let (c, cancel) = v.with_cancel();
        assert_eq!(c.err(), None);
        assert!(c.check().is_ok());
        cancel.cancel();
        assert_eq!(c.err(), Some(CtxError::Canceled));
        assert_eq!(v.err(), None, "parent is not cancelled by its child");
        assert_eq!(c.session_id(), Some("sess-1"));
        assert_eq!(c.extension::<Sid>(), Some(&Sid("s1")));
        assert_eq!(c.into_error().to_string(), "context canceled");
    }

    #[test]
    fn cancel_values_of_takes_metadata_from_values_and_cancel_from_self() {
        #[derive(Debug, PartialEq)]
        struct Sid(&'static str);

        let (root, root_cancel) = Ctx::background().with_cancel();
        let values = Ctx::background()
            .with_session_id("sess-v")
            .with_extension(Sid("v"));
        let (c, _cancel) = root.with_cancel_values_of(&values);
        assert_eq!(c.extension::<Sid>(), Some(&Sid("v")));
        assert_eq!(c.session_id(), Some("sess-v"));
        assert!(root.extension::<Sid>().is_none());
        root_cancel.cancel();
        assert_eq!(
            c.err(),
            Some(CtxError::Canceled),
            "cancelling the root reaches the derived context"
        );
        assert_eq!(values.err(), None, "values' own cancellation is not linked");
    }

    #[test]
    fn ctx_deadline_and_parent() {
        let (p, pc) = Ctx::background().with_cancel();
        let (c, _cc) = p.with_timeout(Duration::from_secs(3600));
        assert!(c.deadline().is_some());
        pc.cancel();
        assert_eq!(c.err(), Some(CtxError::Canceled));
        let (d, _dc) = Ctx::background().with_deadline(Instant::now());
        assert_eq!(d.err(), Some(CtxError::DeadlineExceeded));
        assert_eq!(d.into_error().to_string(), "context deadline exceeded");
    }

    #[test]
    fn typed_error_chain() {
        let inner = LlmError::message("boom");
        let e = inner.with_context("anthropic: decode response: boom");
        assert_eq!(e.to_string(), "anthropic: decode response: boom");
        let u = LlmError::Url(Box::new(UrlError {
            op: url_error_op("POST"),
            url: "http://x/v1".into(),
            source: Box::new(LlmError::Ctx(CtxError::Canceled)),
        }));
        assert_eq!(u.to_string(), "Post \"http://x/v1\": context canceled");
        assert_eq!(u.as_ctx_error(), Some(CtxError::Canceled));
        assert!(u.is_canceled());
    }

    #[test]
    fn request_and_password() {
        let r = Request::new("POST", "http://u:p@h/v1/messages", Bytes::new())
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(r.url.to_string(), "http://u:p@h/v1/messages");
        assert_eq!(strip_password(&r.url), "http://u:***@h/v1/messages");
        assert!(matches!(
            Request::new("P OST", "http://h", Bytes::new()),
            Err(LlmError::InvalidMethod(_))
        ));
        assert!(matches!(
            Request::new("POST", "://bad", Bytes::new()),
            Err(LlmError::InvalidUrl(_))
        ));
    }
}
