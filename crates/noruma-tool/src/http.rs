//! Reqwest-backed HTTP layer for WebFetch and web_search, with an optional in-memory test
//! transport seam.

use std::fmt;
use std::sync::Arc;

use http::HeaderMap;
use noruma_llm::context::{BoxFuture, Ctx};
use url::Url;

use crate::error::{Result, ToolError};

/// Body read result: bytes read and optional stream error.
pub type BodyRead = (Vec<u8>, Option<ToolError>);

/// Redirect policy callback: `(next_url, previous_urls) -> Ok(()) | Err(ToolError)`.
pub type CheckRedirect = Arc<dyn Fn(&Url, &[Url]) -> Result<()> + Send + Sync>;

/// Optional custom transport seam for tests.
pub type Transport =
    Arc<dyn Fn(reqwest::Request) -> BoxFuture<'static, Result<FetchResponse>> + Send + Sync>;

/// HTTP response read by WebFetch / web_search.
pub struct FetchResponse {
    pub status_code: u16,
    pub header: HeaderMap,
    body: Body,
}

impl fmt::Debug for FetchResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FetchResponse")
            .field("status_code", &self.status_code)
            .field("header", &self.header)
            .finish_non_exhaustive()
    }
}

enum Body {
    Reqwest(reqwest::Response),
    Mem { data: Vec<u8>, err: Option<String> },
}

impl FetchResponse {
    /// Builds an in-memory response for tests.
    #[must_use]
    pub fn from_bytes(
        status_code: u16,
        header: HeaderMap,
        data: Vec<u8>,
        err: Option<String>,
    ) -> Self {
        Self {
            status_code,
            header,
            body: Body::Mem { data, err },
        }
    }

    /// Reads up to `limit` bytes from the response body.
    pub async fn read_limited(&mut self, limit: usize) -> BodyRead {
        self.read_limited_ctx(&Ctx::background(), limit).await
    }

    /// Reads up to `limit` bytes from the response body, aborting promptly when `ctx` ends.
    pub async fn read_limited_ctx(&mut self, ctx: &Ctx, limit: usize) -> BodyRead {
        if let Some(e) = ctx.err() {
            return (Vec::new(), Some(ToolError::Ctx(e)));
        }
        match &mut self.body {
            Body::Reqwest(resp) => {
                let mut out = Vec::new();
                loop {
                    let next = tokio::select! {
                        c = resp.chunk() => c,
                        () = ctx.done() => {
                            let err = ctx.err().unwrap_or(noruma_llm::CtxError::Canceled);
                            return (out, Some(ToolError::Ctx(err)));
                        }
                    };
                    match next {
                        Ok(Some(b)) => {
                            let rem = limit.saturating_sub(out.len());
                            if b.len() >= rem {
                                out.extend_from_slice(&b[..rem]);
                                return (out, None);
                            }
                            out.extend_from_slice(&b);
                        }
                        Ok(None) => return (out, None),
                        Err(e) => return (out, Some(ToolError::Http(format_reqwest_err(&e)))),
                    }
                }
            }
            Body::Mem { data, err } => {
                if data.len() > limit {
                    return (data[..limit].to_vec(), None);
                }
                (data.clone(), err.clone().map(ToolError::Http))
            }
        }
    }
}

/// HTTP client backed by either a `reqwest::Client` or a scripted [`Transport`].
#[derive(Clone)]
pub struct FetchClient {
    inner: FetchClientInner,
}

#[derive(Clone)]
enum FetchClientInner {
    Reqwest(reqwest::Client),
    Custom(Transport),
}

impl FetchClient {
    /// Wraps a `reqwest::Client`.
    #[must_use]
    pub fn new(client: reqwest::Client) -> Self {
        Self {
            inner: FetchClientInner::Reqwest(client),
        }
    }

    /// Wraps a custom [`Transport`].
    #[must_use]
    pub fn from_transport(t: Transport) -> Self {
        Self {
            inner: FetchClientInner::Custom(t),
        }
    }

    /// Executes `req`, cancelling when `ctx` ends.
    pub async fn execute(&self, ctx: &Ctx, req: reqwest::Request) -> Result<FetchResponse> {
        if let Some(e) = ctx.err() {
            return Err(ToolError::Ctx(e));
        }
        match &self.inner {
            FetchClientInner::Reqwest(client) => {
                let resp = tokio::select! {
                    r = client.execute(req) => r.map_err(|e| ToolError::Http(format_reqwest_err(&e)))?,
                    () = ctx.done() => {
                        return Err(ToolError::Ctx(ctx.err().unwrap_or(noruma_llm::CtxError::Canceled)));
                    }
                };
                let status_code = resp.status().as_u16();
                let mut header = HeaderMap::new();
                for (k, v) in resp.headers() {
                    if let (Ok(name), Ok(val)) = (
                        http::header::HeaderName::from_bytes(k.as_str().as_bytes()),
                        http::header::HeaderValue::from_bytes(v.as_bytes()),
                    ) {
                        header.append(name, val);
                    }
                }
                Ok(FetchResponse {
                    status_code,
                    header,
                    body: Body::Reqwest(resp),
                })
            }
            FetchClientInner::Custom(t) => tokio::select! {
                r = t(req) => r,
                () = ctx.done() => {
                    Err(ToolError::Ctx(ctx.err().unwrap_or(noruma_llm::CtxError::Canceled)))
                }
            },
        }
    }
}

fn format_reqwest_err(e: &reqwest::Error) -> String {
    use std::error::Error as _;
    let mut s = e.to_string();
    let mut cur = e.source();
    while let Some(src) = cur {
        s.push_str(": ");
        s.push_str(&src.to_string());
        cur = src.source();
    }
    s
}

/// Builds a `reqwest::redirect::Policy` from an optional [`CheckRedirect`].
pub(crate) fn redirect_policy(check: Option<CheckRedirect>) -> reqwest::redirect::Policy {
    match check {
        None => reqwest::redirect::Policy::limited(10),
        Some(f) => reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() >= 10 {
                return attempt.error("stopped after 10 redirects");
            }
            match f(attempt.url(), attempt.previous()) {
                Ok(()) => attempt.follow(),
                Err(err) => attempt.error(err.to_string()),
            }
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;

    fn req() -> reqwest::Request {
        reqwest::Request::new(reqwest::Method::GET, Url::parse("http://x/").unwrap())
    }

    fn mem(data: &[u8], err: Option<&str>) -> FetchResponse {
        FetchResponse::from_bytes(200, HeaderMap::new(), data.to_vec(), err.map(str::to_owned))
    }

    #[tokio::test]
    async fn mem_read_limited_boundaries() {
        let (b, e) = mem(b"abcde", Some("e")).read_limited(3).await;
        assert_eq!(b, b"abc");
        assert!(e.is_none());

        let (b, e) = mem(b"abcde", Some("e")).read_limited(5).await;
        assert_eq!(b, b"abcde");
        assert_eq!(e.map(|x| x.to_string()).as_deref(), Some("e"));

        let (b, e) = mem(b"abcde", Some("e")).read_limited(0).await;
        assert!(b.is_empty());
        assert!(e.is_none());

        let (b, e) = mem(b"", Some("e")).read_limited(0).await;
        assert!(b.is_empty());
        assert_eq!(e.map(|x| x.to_string()).as_deref(), Some("e"));
    }

    #[tokio::test]
    async fn execute_cancelled_ctx_skips_transport() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let client = FetchClient::from_transport(Arc::new(move |_req| {
            seen.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok(mem(b"", None)) })
        }));
        let (ctx, cancel) = Ctx::background().with_cancel();
        cancel.cancel();
        let err = client.execute(&ctx, req()).await.unwrap_err();
        assert!(err.is_canceled());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn execute_cancel_during_transport() {
        let client =
            FetchClient::from_transport(Arc::new(|_req| Box::pin(futures::future::pending())));
        let (ctx, cancel) = Ctx::background().with_cancel();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(5)).await;
            cancel.cancel();
        });
        let err = client.execute(&ctx, req()).await.unwrap_err();
        assert!(err.is_canceled());
    }

    #[tokio::test]
    async fn execute_passthrough() {
        let ok = FetchClient::from_transport(Arc::new(|_req| {
            Box::pin(async {
                Ok(FetchResponse::from_bytes(
                    204,
                    HeaderMap::new(),
                    vec![],
                    None,
                ))
            })
        }));
        let resp = ok.execute(&Ctx::background(), req()).await.unwrap();
        assert_eq!(resp.status_code, 204);

        let bad = FetchClient::from_transport(Arc::new(|_req| {
            Box::pin(async { Err(ToolError::Http("boom".into())) })
        }));
        assert_eq!(
            bad.execute(&Ctx::background(), req())
                .await
                .unwrap_err()
                .to_string(),
            "boom"
        );
    }

    #[tokio::test]
    async fn read_limited_ctx_respects_cancelled_context() {
        let (ctx, cancel) = Ctx::background().with_cancel();
        cancel.cancel();
        let (bytes, err) = mem(b"hello", None).read_limited_ctx(&ctx, 10).await;
        assert!(bytes.is_empty());
        assert!(err.is_some_and(|e| e.is_canceled()));
    }
}
