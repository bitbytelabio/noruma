//! Provider configuration, the [`Provider`] trait, [`new_provider`], and the reqwest transport.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt as _;
use futures::future::BoxFuture;
use http::HeaderMap;
use url::Url;

use super::anthropic::AnthropicProvider;
use super::context::{
    BoxStream, Ctx, Error, HttpClient, Request, Response, RoundTripper, errorf, wrap,
};
use super::credentials::CredentialResolver;
use super::openai::OpenAiProvider;
use super::openai_codex::{CODEX_BASE_URL, OpenAiCodexProvider};
use super::openai_responses::OpenAiResponsesProvider;
use super::ratelimit::{RateLimit, RateLimiter};
use super::retry::exp_backoff;
use super::types::{
    CompletionRequest, FORMAT_ANTHROPIC, FORMAT_OPENAI, FORMAT_OPENAI_CODEX,
    FORMAT_OPENAI_RESPONSES, Format, Message, StreamEvent, Usage,
};

/// Configures the built-in providers.
#[derive(Clone, Default)]
pub struct Config {
    /// Wire protocol (`anthropic`, `openai`, `openai-responses`, `openai-codex`).
    pub format: Format,
    /// Base URL; `""` falls back to env or public default.
    pub base_url: String,
    /// Static API key; ignored when `credentials` is set.
    pub api_key: String,
    /// Dynamic credential resolver / multi-account pool.
    pub credentials: Option<Arc<dyn CredentialResolver>>,
    /// Model id.
    pub model: String,
    /// Anthropic only; default `2023-06-01`.
    pub api_version: String,
    /// Custom HTTP client; `None` builds the default reqwest client from `proxy`.
    pub http_client: Option<HttpClient>,
    /// `http://`, `https://`, or `socks5://` proxy; `""` uses `*_PROXY` env vars.
    pub proxy: String,
    /// Establishment retries: `0` = 3, negative = none.
    pub max_retries: i64,
    /// Fixed wait between establishment retries; `None` or zero uses the exponential ladder.
    pub retry_interval: Option<Duration>,
    /// Re-requests of a completed but empty response (OpenAI only): `0` = 2, negative = none.
    pub empty_response_retries: i64,
    /// Fixed wait before an empty-response retry; `None` or zero uses the exponential ladder.
    pub empty_response_interval: Option<Duration>,
    /// Request-rate limit shared by every caller of the provider.
    pub rate_limit: Option<RateLimit>,
    /// `"thinking":{"type":...}`; `""` omits it.
    pub thinking_type: String,
    /// Reasoning strength; `""` omits it.
    pub reasoning_effort: String,
    /// OpenAI Chat Completions output-cap key: [`super::types::MAX_TOKENS_FIELD_COMPLETION`]
    /// or classic `max_tokens`.
    pub max_tokens_field: String,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("format", &self.format)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("has_credentials", &self.credentials.is_some())
            .finish_non_exhaustive()
    }
}

const EMPTY_RESPONSE_RETRIES: i64 = 2;

impl Config {
    pub(crate) fn retries(&self) -> i64 {
        match self.max_retries {
            0 => 3,
            n if n < 0 => 0,
            n => n,
        }
    }

    pub(crate) fn retry_delay(&self, attempt: i64) -> Duration {
        match self.retry_interval {
            Some(d) if !d.is_zero() => d,
            _ => exp_backoff(attempt),
        }
    }

    pub(crate) fn empty_retries(&self) -> i64 {
        match self.empty_response_retries {
            0 => EMPTY_RESPONSE_RETRIES,
            n if n < 0 => 0,
            n => n,
        }
    }

    pub(crate) fn empty_retry_delay(&self, attempt: i64) -> Duration {
        match self.empty_response_interval {
            Some(d) if !d.is_zero() => d,
            _ => exp_backoff(attempt),
        }
    }
}

/// A named model: its provider plus system prompt segments tuned for it.
#[derive(Clone)]
pub struct ModelEntry {
    /// The LLM backend for this model.
    pub provider: Arc<dyn Provider>,
    /// Appended to the system prompt while this model is active; empty = none.
    pub prompt: Vec<String>,
}

impl fmt::Debug for ModelEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelEntry")
            .field("provider", &"<dyn Provider>")
            .field("prompt", &self.prompt)
            .finish()
    }
}

/// A finished non-streaming completion.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Completion {
    /// Assembled assistant message.
    pub message: Message,
    /// Normalized stop reason.
    pub stop_reason: String,
    /// Cumulative usage.
    pub usage: Usage,
}

/// Streamed or one-shot model completion provider.
pub trait Provider: Send + Sync {
    /// Lazy stream of normalized events; a terminal error is yielded as the last item.
    fn stream(&self, ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent>;

    /// Non-streaming completion request.
    fn complete<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, Result<Completion, Error>>;
}

pub(crate) struct Core {
    pub(crate) cfg: Config,
    pub(crate) client: HttpClient,
    pub(crate) limiter: Option<RateLimiter>,
}

/// Builds a built-in provider for `cfg.format`, filling defaults from env and public endpoints.
pub fn new_provider(mut cfg: Config) -> Result<Arc<dyn Provider>, Error> {
    let client = match cfg.http_client.take() {
        Some(c) => c,
        None => default_http_client(&cfg.proxy)?,
    };
    let limiter = cfg.rate_limit.as_ref().and_then(RateLimiter::new);
    match cfg.format.as_str() {
        FORMAT_ANTHROPIC => {
            if cfg.credentials.is_none() && cfg.api_key.is_empty() {
                cfg.api_key = getenv("ANTHROPIC_API_KEY");
            }
            if cfg.base_url.is_empty() {
                cfg.base_url = env_or("ANTHROPIC_BASE_URL", "https://api.anthropic.com");
            }
            if cfg.api_version.is_empty() {
                cfg.api_version = "2023-06-01".into();
            }
            Ok(Arc::new(AnthropicProvider::new(Core {
                cfg,
                client,
                limiter,
            })))
        }
        FORMAT_OPENAI | FORMAT_OPENAI_RESPONSES => {
            if cfg.credentials.is_none() && cfg.api_key.is_empty() {
                cfg.api_key = getenv("OPENAI_API_KEY");
            }
            if cfg.base_url.is_empty() {
                cfg.base_url = env_or("OPENAI_BASE_URL", "https://api.openai.com/v1");
            }
            let core = Core {
                cfg,
                client,
                limiter,
            };
            if core.cfg.format == FORMAT_OPENAI {
                Ok(Arc::new(OpenAiProvider::new(core)))
            } else {
                Ok(Arc::new(OpenAiResponsesProvider::new(core)))
            }
        }
        FORMAT_OPENAI_CODEX => {
            if cfg.base_url.is_empty() {
                cfg.base_url = CODEX_BASE_URL.to_owned();
            }
            Ok(Arc::new(OpenAiCodexProvider::new(Core {
                cfg,
                client,
                limiter,
            })))
        }
        other => Err(errorf(format!(
            "llm: unknown format {other:?} (use anthropic, openai, openai-responses, or openai-codex)"
        ))),
    }
}

fn getenv(key: &str) -> String {
    std::env::var(key).unwrap_or_default()
}

fn env_or(key: &str, def: &str) -> String {
    let v = getenv(key);
    if v.is_empty() { def.to_owned() } else { v }
}

/// Builds a reqwest-backed [`HttpClient`] with standard timeouts and optional explicit proxy.
pub fn default_http_client(proxy: &str) -> Result<HttpClient, Error> {
    let builder = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .tcp_keepalive(Duration::from_secs(30))
        .pool_idle_timeout(Duration::from_secs(90));
    let builder = if proxy.is_empty() {
        builder
    } else {
        let u = Url::parse(proxy)
            .map_err(|e| wrap(format!("llm: invalid proxy {proxy:?}: {e}"), Box::new(e)))?;
        match u.scheme() {
            "http" | "https" | "socks5" => {}
            s => {
                return Err(errorf(format!(
                    "llm: unsupported proxy scheme {s:?} (use http, https or socks5)"
                )));
            }
        }
        let p = reqwest::Proxy::all(u.as_str())
            .map_err(|e| wrap(format!("llm: invalid proxy {proxy:?}: {e}"), Box::new(e)))?;
        builder.proxy(p)
    };
    let client = builder.build().map_err(|e| Box::new(e) as Error)?;
    Ok(HttpClient::new(Arc::new(ReqwestTransport { client })))
}

/// Built-in [`RoundTripper`] powered by `reqwest`, cancelled with [`Ctx`].
pub struct ReqwestTransport {
    client: reqwest::Client,
}

impl ReqwestTransport {
    pub fn new(client: reqwest::Client) -> ReqwestTransport {
        ReqwestTransport { client }
    }
}

impl RoundTripper for ReqwestTransport {
    fn round_trip<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: Request,
    ) -> BoxFuture<'a, Result<Response, Error>> {
        Box::pin(async move {
            let method = reqwest::Method::from_bytes(req.method.as_bytes())
                .map_err(|e| Box::new(e) as Error)?;
            let mut rb = self.client.request(method, req.url.as_str()).body(req.body);
            for (k, v) in &req.header {
                rb = rb.header(k.as_str(), v.as_bytes());
            }
            let resp = tokio::select! {
                r = rb.send() => r.map_err(|e| Box::new(e) as Error)?,
                () = ctx.done() => return Err(ctx.err_boxed()),
            };
            let status = resp.status().as_u16();
            let mut header = HeaderMap::new();
            for (k, v) in resp.headers() {
                if let (Ok(name), Ok(val)) = (
                    http::header::HeaderName::from_bytes(k.as_str().as_bytes()),
                    http::header::HeaderValue::from_bytes(v.as_bytes()),
                ) {
                    header.append(name, val);
                }
            }
            let ctx = ctx.clone();
            let mut chunks = resp.bytes_stream();
            let body = async_stream::stream! {
                loop {
                    tokio::select! {
                        c = chunks.next() => match c {
                            Some(Ok(b)) => yield Ok(b),
                            Some(Err(e)) => { yield Err(Box::new(e) as Error); return; }
                            None => return,
                        },
                        () = ctx.done() => { yield Err(ctx.err_boxed()); return; }
                    }
                }
            };
            Ok(Response {
                status,
                header,
                body: body.boxed(),
            })
        })
    }
}

/// Joins non-blank trimmed system prompt segments with blank lines.
pub(crate) fn join_system(segs: &[String]) -> String {
    let parts: Vec<&str> = segs
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    parts.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_knobs() {
        let c = Config::default();
        assert_eq!((c.retries(), c.empty_retries()), (3, 2));
        let c = Config {
            max_retries: -1,
            empty_response_retries: 5,
            retry_interval: Some(Duration::from_nanos(7)),
            ..Default::default()
        };
        assert_eq!(
            (c.retries(), c.empty_retries(), c.retry_delay(3)),
            (0, 5, Duration::from_nanos(7))
        );
        assert_eq!(c.empty_retry_delay(1), Duration::from_secs(1));
    }

    #[test]
    fn proxy_errors() {
        let e = |p: &str| default_http_client(p).err().map(|e| e.to_string());
        assert_eq!(
            e("ftp://p").as_deref(),
            Some("llm: unsupported proxy scheme \"ftp\" (use http, https or socks5)")
        );
        assert!(e("localhost").is_some());
    }

    #[test]
    fn join_system_trims_and_joins() {
        let segs: Vec<String> = ["  a ", "", "  ", "b"].map(String::from).into();
        assert_eq!(join_system(&segs), "a\n\nb");
        assert_eq!(join_system(&[]), "");
    }

    #[test]
    fn unknown_format_error() {
        let err = new_provider(Config {
            format: "bogus".into(),
            ..Default::default()
        })
        .err()
        .map(|e| e.to_string());
        assert_eq!(
            err.as_deref(),
            Some(
                "llm: unknown format \"bogus\" (use anthropic, openai, openai-responses, or openai-codex)"
            )
        );
    }

    #[test]
    fn zero_interval_falls_back_to_ladder() {
        let c = Config {
            retry_interval: Some(Duration::ZERO),
            empty_response_interval: Some(Duration::ZERO),
            ..Default::default()
        };
        assert_eq!(c.retry_delay(2), Duration::from_secs(2));
        assert_eq!(c.empty_retry_delay(2), Duration::from_secs(2));
    }

    #[test]
    fn retries_positive_passthrough() {
        let c = Config {
            max_retries: 7,
            ..Default::default()
        };
        assert_eq!(c.retries(), 7);
    }
}
