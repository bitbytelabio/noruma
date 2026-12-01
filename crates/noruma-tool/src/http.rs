//! Reqwest-backed HTTP layer for WebFetch and web_search, with an optional in-memory test
//! transport seam.

use std::sync::Arc;

use http::HeaderMap;
use noruma_llm::context::{BoxFuture, Ctx};
use url::Url;

/// Body read result: bytes read and optional stream error.
pub type BodyRead = (Vec<u8>, Option<String>);

/// Redirect policy callback: `(next_url, previous_urls) -> Ok(()) | Err(reason)`.
pub type CheckRedirect = Arc<dyn Fn(&Url, &[Url]) -> Result<(), String> + Send + Sync>;

/// Optional custom transport seam for tests.
pub type Transport = Arc<
    dyn Fn(reqwest::Request) -> BoxFuture<'static, Result<FetchResponse, String>> + Send + Sync,
>;

/// HTTP response read by WebFetch / web_search.
pub struct FetchResponse {
    pub status_code: u16,
    pub header: HeaderMap,
    body: Body,
}

enum Body {
    Reqwest(reqwest::Response),
    Mem { data: Vec<u8>, err: Option<String> },
}

impl FetchResponse {
    /// Builds an in-memory response for tests.
    pub fn from_bytes(
        status_code: u16,
        header: HeaderMap,
        data: Vec<u8>,
        err: Option<String>,
    ) -> FetchResponse {
        FetchResponse {
            status_code,
            header,
            body: Body::Mem { data, err },
        }
    }

    /// Reads up to `limit` bytes from the response body.
    pub async fn read_limited(&mut self, limit: usize) -> BodyRead {
        match &mut self.body {
            Body::Reqwest(resp) => {
                let mut out = Vec::new();
                loop {
                    match resp.chunk().await {
                        Ok(Some(b)) => {
                            let rem = limit.saturating_sub(out.len());
                            if b.len() >= rem {
                                out.extend_from_slice(&b[..rem]);
                                return (out, None);
                            }
                            out.extend_from_slice(&b);
                        }
                        Ok(None) => return (out, None),
                        Err(e) => return (out, Some(e.to_string())),
                    }
                }
            }
            Body::Mem { data, err } => {
                if data.len() > limit {
                    return (data[..limit].to_vec(), None);
                }
                (data.clone(), err.clone())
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
    pub fn new(client: reqwest::Client) -> FetchClient {
        FetchClient {
            inner: FetchClientInner::Reqwest(client),
        }
    }

    /// Wraps a custom [`Transport`].
    pub fn from_transport(t: Transport) -> FetchClient {
        FetchClient {
            inner: FetchClientInner::Custom(t),
        }
    }

    /// Executes `req`, cancelling when `ctx` ends.
    pub async fn execute(&self, ctx: &Ctx, req: reqwest::Request) -> Result<FetchResponse, String> {
        if let Some(e) = ctx.err() {
            return Err(e.to_string());
        }
        match &self.inner {
            FetchClientInner::Reqwest(client) => {
                let resp = tokio::select! {
                    r = client.execute(req) => r.map_err(|e| format_reqwest_err(&e))?,
                    () = ctx.done() => {
                        return Err(ctx.err().map_or_else(|| "context canceled".to_owned(), |e| e.to_string()));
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
                    Err(ctx.err().map_or_else(|| "context canceled".to_owned(), |e| e.to_string()))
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
                Err(msg) => attempt.error(msg),
            }
        }),
    }
}
