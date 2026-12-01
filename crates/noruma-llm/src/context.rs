//! Shared execution context, error chain, streaming, and HTTP client primitives.
//!
//! Every `noruma-*` crate builds on these types:
//! - [`Ctx`]: cancellation, deadline, and immutable typed values.
//! - [`Error`]: boxed error with `source()` chain; [`errorf`], [`wrap`], [`find_in_chain`].
//! - [`RoundTripper`], [`HttpClient`], [`Request`], [`Response`]: HTTP client abstraction.
//! - [`BoxStream`]: pull stream whose terminal error is yielded as the last item.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::error::Error as StdError;
use std::fmt;
use std::sync::{Arc, Mutex};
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

/// A boxed error carrying a `source()` chain for [`find_in_chain`].
pub type Error = Box<dyn StdError + Send + Sync + 'static>;

/// A pinned, boxed pull stream. A terminal error is yielded as the last item; nothing runs until
/// the consumer polls, and dropping the stream cancels it.
pub type BoxStream<T> = futures::stream::BoxStream<'static, Result<T, Error>>;

/// A plain error message with no cause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MessageError(pub String);

impl fmt::Display for MessageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl StdError for MessageError {}

/// An upstream HTTP error response carrying its status code, headers, and trimmed body.
#[derive(Debug, Clone)]
pub struct HttpStatusError {
    pub status: u16,
    pub body: String,
    pub headers: HeaderMap,
    pub message: String,
}

impl fmt::Display for HttpStatusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl StdError for HttpStatusError {}

/// An error with a formatted message wrapping a source error.
#[derive(Debug)]
pub struct Wrapped {
    msg: String,
    source: Error,
}

impl fmt::Display for Wrapped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.msg)
    }
}

impl StdError for Wrapped {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        Some(self.source.as_ref())
    }
}

/// Builds a [`MessageError`] boxed as [`Error`].
pub fn errorf(msg: impl Into<String>) -> Error {
    Box::new(MessageError(msg.into()))
}

/// Wraps `source` with the pre-formatted message `msg`.
pub fn wrap(msg: impl Into<String>, source: Error) -> Error {
    Box::new(Wrapped {
        msg: msg.into(),
        source,
    })
}

/// Walks the `source()` chain of `err`, returning the first error of type `T`.
pub fn find_in_chain<'a, T: StdError + 'static>(
    err: &'a (dyn StdError + 'static),
) -> Option<&'a T> {
    let mut cur: Option<&(dyn StdError + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(t) = e.downcast_ref::<T>() {
            return Some(t);
        }
        cur = e.source();
    }
    None
}

// ---------------------------------------------------------------- context

/// Reason a [`Ctx`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtxError {
    /// Cancelled via [`CancelFn::cancel`].
    Canceled,
    /// Passed its deadline.
    DeadlineExceeded,
}

impl fmt::Display for CtxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            CtxError::Canceled => "context canceled",
            CtxError::DeadlineExceeded => "context deadline exceeded",
        })
    }
}

impl StdError for CtxError {}

type Values = HashMap<TypeId, Arc<dyn Any + Send + Sync>>;

/// Cancellation signal, optional deadline, and immutable values keyed by type.
/// Cloning is cheap; derived contexts see parent cancellation, never the reverse.
#[derive(Clone)]
pub struct Ctx {
    token: CancellationToken,
    reason: Arc<Mutex<Option<CtxError>>>,
    deadline: Option<Instant>,
    values: Arc<Values>,
    parent: Option<Box<Ctx>>,
}

impl Default for Ctx {
    fn default() -> Self {
        Ctx::background()
    }
}

impl fmt::Debug for Ctx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ctx")
            .field("deadline", &self.deadline)
            .field("err", &self.err())
            .finish_non_exhaustive()
    }
}

/// Cancels the [`Ctx`] returned alongside it.
#[derive(Clone, Debug)]
pub struct CancelFn {
    token: CancellationToken,
    reason: Arc<Mutex<Option<CtxError>>>,
}

impl CancelFn {
    /// Cancels with [`CtxError::Canceled`]; later calls do nothing.
    pub fn cancel(&self) {
        set_reason(&self.reason, CtxError::Canceled);
        self.token.cancel();
    }
}

fn set_reason(reason: &Mutex<Option<CtxError>>, r: CtxError) {
    let mut g = reason
        .lock()
        .expect("ctx reason lock: no code panics while holding it");
    if g.is_none() {
        *g = Some(r);
    }
}

impl Ctx {
    /// Root context with no deadline or values.
    pub fn background() -> Ctx {
        Ctx {
            token: CancellationToken::new(),
            reason: Arc::new(Mutex::new(None)),
            deadline: None,
            values: Arc::new(HashMap::new()),
            parent: None,
        }
    }

    fn child(&self, deadline: Option<Instant>) -> Ctx {
        Ctx {
            token: self.token.child_token(),
            reason: Arc::new(Mutex::new(None)),
            deadline,
            values: Arc::clone(&self.values),
            parent: Some(Box::new(self.clone())),
        }
    }

    /// Derives a child context cancelled by the returned [`CancelFn`].
    pub fn with_cancel(&self) -> (Ctx, CancelFn) {
        let c = self.child(self.deadline);
        let f = CancelFn {
            token: c.token.clone(),
            reason: Arc::clone(&c.reason),
        };
        (c, f)
    }

    /// Derives a child context expiring at the earlier of `deadline` and the parent's deadline.
    pub fn with_deadline(&self, deadline: Instant) -> (Ctx, CancelFn) {
        let d = match self.deadline {
            Some(p) if p < deadline => p,
            _ => deadline,
        };
        let c = self.child(Some(d));
        let f = CancelFn {
            token: c.token.clone(),
            reason: Arc::clone(&c.reason),
        };
        (c, f)
    }

    /// Derives a child context expiring after `d`.
    pub fn with_timeout(&self, d: Duration) -> (Ctx, CancelFn) {
        self.with_deadline(Instant::now() + d)
    }

    /// Attaches an immutable value keyed by its type.
    pub fn with_value<T: Any + Send + Sync>(&self, v: T) -> Ctx {
        let mut values = (*self.values).clone();
        values.insert(TypeId::of::<T>(), Arc::new(v));
        let mut c = self.clone();
        c.values = Arc::new(values);
        c
    }

    /// Looks up a value stored under type `T`.
    pub fn value<T: Any + Send + Sync>(&self) -> Option<&T> {
        self.values
            .get(&TypeId::of::<T>())
            .and_then(|v| v.downcast_ref::<T>())
    }

    /// Deadline, if any.
    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    /// Why the context is done, or `None` while active.
    pub fn err(&self) -> Option<CtxError> {
        let own = *self
            .reason
            .lock()
            .expect("ctx reason lock: no code panics while holding it");
        if own.is_some() {
            return own;
        }
        if let Some(p) = &self.parent
            && let Some(e) = p.err()
        {
            return Some(e);
        }
        if let Some(d) = self.deadline
            && Instant::now() >= d
        {
            set_reason(&self.reason, CtxError::DeadlineExceeded);
            self.token.cancel();
            return Some(CtxError::DeadlineExceeded);
        }
        None
    }

    /// Completes once the context is cancelled or past its deadline.
    pub async fn done(&self) {
        match self.deadline {
            Some(d) => {
                tokio::select! {
                    () = self.token.cancelled() => {}
                    () = tokio::time::sleep_until(d) => {}
                }
            }
            None => self.token.cancelled().await,
        }
    }

    /// `self.err()` boxed as [`Error`]; defaults to [`CtxError::Canceled`].
    pub fn err_boxed(&self) -> Error {
        Box::new(self.err().unwrap_or(CtxError::Canceled))
    }
}

// ---------------------------------------------------------------- HTTP client side

/// A streaming response body. Dropping it closes the stream.
pub type Body = futures::stream::BoxStream<'static, Result<Bytes, Error>>;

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
    pub fn new(method: &str, raw_url: &str, body: Bytes) -> Result<Request, Error> {
        if !valid_method(method) {
            return Err(errorf(format!("http: invalid method {method:?}")));
        }
        let u = Url::parse(raw_url).map_err(|e| Box::new(e) as Error)?;
        Ok(Request {
            method: method.to_owned(),
            url: u,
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
    /// Reads the whole response body; returns bytes read plus the first stream error, if any.
    pub async fn read_all(&mut self) -> (Vec<u8>, Option<Error>) {
        let mut out = Vec::new();
        while let Some(chunk) = self.body.next().await {
            match chunk {
                Ok(b) => out.extend_from_slice(&b),
                Err(e) => return (out, Some(e)),
            }
        }
        (out, None)
    }
}

/// Single HTTP round-trip transport seam.
pub trait RoundTripper: Send + Sync {
    /// Executes one request.
    fn round_trip<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: Request,
    ) -> BoxFuture<'a, Result<Response, Error>>;
}

/// Transport error attributed to a method and redacted URL.
#[derive(Debug)]
pub struct UrlError {
    /// Method operation (e.g. `Post`).
    pub op: String,
    /// URL with any password replaced by `***`.
    pub url: String,
    /// Underlying transport error.
    pub err: Error,
}

impl fmt::Display for UrlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {:?}: {}", self.op, self.url, self.err)
    }
}

impl StdError for UrlError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        Some(self.err.as_ref())
    }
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
    pub fn new(transport: Arc<dyn RoundTripper>) -> HttpClient {
        HttpClient { transport }
    }

    /// Executes `req`, populating Basic auth from URL userinfo if `Authorization` is unset and
    /// wrapping transport errors in [`UrlError`].
    pub async fn do_request(&self, ctx: &Ctx, mut req: Request) -> Result<Response, Error> {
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
        self.transport
            .round_trip(ctx, req)
            .await
            .map_err(|err| Box::new(UrlError { op, url, err }) as Error)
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
    fn ctx_values_and_cancel() {
        #[derive(Debug, PartialEq)]
        struct Sid(&'static str);
        let bg = Ctx::background();
        let v = bg.with_value(Sid("s1"));
        assert_eq!(v.value::<Sid>(), Some(&Sid("s1")));
        assert!(bg.value::<Sid>().is_none());
        let (c, cancel) = v.with_cancel();
        assert_eq!(c.err(), None);
        cancel.cancel();
        assert_eq!(c.err(), Some(CtxError::Canceled));
        assert_eq!(v.err(), None, "parent is not cancelled by its child");
        assert_eq!(c.value::<Sid>(), Some(&Sid("s1")));
        assert_eq!(c.err_boxed().to_string(), "context canceled");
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
        assert_eq!(d.err_boxed().to_string(), "context deadline exceeded");
    }

    #[test]
    fn errors_chain() {
        let inner = errorf("boom");
        let e = wrap("anthropic: decode response: boom", inner);
        assert_eq!(e.to_string(), "anthropic: decode response: boom");
        assert_eq!(
            find_in_chain::<MessageError>(e.as_ref()),
            Some(&MessageError("boom".into()))
        );
        let u = UrlError {
            op: url_error_op("POST"),
            url: "http://x/v1".into(),
            err: Box::new(CtxError::Canceled),
        };
        assert_eq!(u.to_string(), "Post \"http://x/v1\": context canceled");
        assert!(find_in_chain::<CtxError>(&u).is_some());
    }

    #[test]
    fn request_and_password() {
        let r = Request::new("POST", "http://u:p@h/v1/messages", Bytes::new())
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(r.url.to_string(), "http://u:p@h/v1/messages");
        assert_eq!(strip_password(&r.url), "http://u:***@h/v1/messages");
        assert!(Request::new("P OST", "http://h", Bytes::new()).is_err());
        assert!(Request::new("POST", "://bad", Bytes::new()).is_err());
    }
}
