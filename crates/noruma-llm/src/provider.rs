//! Provider configuration, the [`Provider`] trait, [`ProviderConfig::build`], and reqwest transport.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt as _;
use futures::future::BoxFuture;
use http::HeaderMap;
use url::Url;

use crate::anthropic::AnthropicProvider;
use crate::context::{BoxStream, Ctx, HttpClient, Request, Response, RoundTripper};
use crate::credentials::CredentialResolver;
use crate::error::{LlmError, Result, redact_userinfo};
use crate::gemini::{GEMINI_BASE_URL, GeminiProvider};
use crate::openai::OpenAiProvider;
use crate::openai_codex::{CODEX_BASE_URL, OpenAiCodexProvider};
use crate::openai_responses::OpenAiResponsesProvider;
use crate::ratelimit::{RateLimit, RateLimiter};
use crate::rejected::RejectedSignatures;
use crate::retry::{DEFAULT_IDLE_TIMEOUT, exp_backoff};
use crate::thinking::{ThinkingBudgets, ThinkingLevel, ThinkingProfile};
use crate::types::{
    CacheRetention, CompletionRequest, MaxTokensField, Message, ProviderFormat, StreamEvent, Usage,
};

const DEFAULT_RETRIES: u32 = 3;
const DEFAULT_EMPTY_RESPONSE_RETRIES: u32 = 2;

/// Retry count policy replacing Go's signed zero-as-default / negative-as-disabled integers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RetryPolicy {
    /// Use the built-in default retry count (3 for establishment, 2 for empty responses).
    #[default]
    Default,
    /// Disable retries completely.
    Disabled,
    /// Retry at most `n` times.
    Count(u32),
}

impl RetryPolicy {
    #[must_use]
    pub(crate) const fn resolve(self, default: u32) -> u32 {
        match self {
            Self::Default => default,
            Self::Disabled => 0,
            Self::Count(n) => n,
        }
    }
}

/// Configures the built-in LLM providers.
#[derive(Clone, Default)]
pub struct ProviderConfig {
    /// Wire protocol (`Anthropic`, `OpenAi`, `OpenAiResponses`, `OpenAiCodex`, `Gemini`).
    pub format: ProviderFormat,
    /// Base URL; `None` falls back to env or public default.
    pub base_url: Option<String>,
    /// Static API key; ignored when `credentials` is set.
    pub api_key: Option<String>,
    /// Dynamic credential resolver / multi-account pool.
    pub credentials: Option<Arc<dyn CredentialResolver>>,
    /// Model identifier.
    pub model: String,
    /// Anthropic only; defaults to `2023-06-01`.
    pub api_version: Option<String>,
    /// Custom HTTP client; `None` builds the default reqwest client from `proxy`.
    pub http_client: Option<HttpClient>,
    /// `http://`, `https://`, or `socks5://` proxy; `None` uses `*_PROXY` env vars.
    pub proxy: Option<String>,
    /// Establishment retry policy.
    pub retries: RetryPolicy,
    /// Fixed wait between establishment retries; `None` or zero uses the exponential ladder.
    pub retry_interval: Option<Duration>,
    /// Re-requests of a completed but empty response (OpenAI only).
    pub empty_response_retries: RetryPolicy,
    /// Fixed wait before an empty-response retry; `None` or zero uses the exponential ladder.
    pub empty_response_interval: Option<Duration>,
    /// How long the endpoint may send nothing, before its response starts or in the middle of
    /// it; `None` or zero waits 10 minutes. A slow self-hosted model may need more.
    pub idle_timeout: Option<Duration>,
    /// Request-rate limit shared by every caller of the provider.
    pub rate_limit: Option<RateLimit>,
    /// `"thinking":{"type":...}`; `None` omits it.
    pub thinking_type: Option<String>,
    /// Reasoning strength; `None` omits it.
    pub reasoning_effort: Option<String>,
    /// Unified cross-provider default thinking level (`None` leaves thinking unset unless requested).
    pub thinking_level: Option<ThinkingLevel>,
    /// Optional per-level token budget overrides for budget-mode providers and headroom sizing.
    pub thinking_budgets: Option<ThinkingBudgets>,
    /// Optional explicit model thinking capability profile (`None` infers from `format` + `model`).
    pub thinking_profile: Option<ThinkingProfile>,
    /// OpenAI Chat Completions output-cap key.
    pub max_tokens_field: MaxTokensField,
    /// Anthropic prompt-cache retention (`None` defaults to [`CacheRetention::Short`]).
    pub cache_retention: Option<CacheRetention>,
}

impl fmt::Debug for ProviderConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderConfig")
            .field("format", &self.format)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field(
                "has_api_key",
                &self.api_key.as_deref().is_some_and(|k| !k.is_empty()),
            )
            .field("has_credentials", &self.credentials.is_some())
            .finish_non_exhaustive()
    }
}

pub(crate) struct RequestThinking<'a> {
    pub profile: ThinkingProfile,
    pub unified_level: Option<ThinkingLevel>,
    pub legacy_effort: Option<&'a str>,
}

impl ProviderConfig {
    /// Creates a minimal config for `format` and `model`.
    #[must_use]
    pub fn new(format: ProviderFormat, model: impl Into<String>) -> Self {
        Self {
            format,
            model: model.into(),
            ..Self::default()
        }
    }

    pub(crate) fn resolved_retries(&self) -> u32 {
        self.retries.resolve(DEFAULT_RETRIES)
    }

    pub(crate) fn retry_delay(&self, attempt: u32) -> Duration {
        match self.retry_interval {
            Some(d) if !d.is_zero() => d,
            _ => exp_backoff(attempt),
        }
    }

    pub(crate) fn resolved_empty_retries(&self) -> u32 {
        self.empty_response_retries
            .resolve(DEFAULT_EMPTY_RESPONSE_RETRIES)
    }

    pub(crate) fn empty_retry_delay(&self, attempt: u32) -> Duration {
        match self.empty_response_interval {
            Some(d) if !d.is_zero() => d,
            _ => exp_backoff(attempt),
        }
    }

    pub(crate) fn resolved_idle_timeout(&self) -> Duration {
        self.idle_timeout
            .filter(|d| !d.is_zero())
            .unwrap_or(DEFAULT_IDLE_TIMEOUT)
    }

    pub(crate) fn base_url_str(&self) -> &str {
        self.base_url.as_deref().unwrap_or("")
    }

    pub(crate) fn api_key_str(&self) -> &str {
        self.api_key.as_deref().unwrap_or("")
    }

    pub(crate) fn api_version_str(&self) -> &str {
        self.api_version.as_deref().unwrap_or("2023-06-01")
    }

    pub(crate) fn thinking_type_str(&self) -> &str {
        self.thinking_type.as_deref().unwrap_or("")
    }

    /// The model `req` asks: its own, else the configured one.
    pub(crate) fn model_for<'a>(&'a self, req: &'a CompletionRequest) -> &'a str {
        req.model
            .as_deref()
            .filter(|m| !m.is_empty())
            .unwrap_or(&self.model)
    }

    /// Check explicit modes before a provider can clamp them or pass raw strings upstream.
    pub(crate) fn request_thinking<'a>(
        &'a self,
        req: &'a CompletionRequest,
    ) -> Result<RequestThinking<'a>> {
        let model = self.model_for(req);
        let profile = self
            .thinking_profile
            .clone()
            .unwrap_or_else(|| ThinkingProfile::infer_for(self.format, model, self.base_url_str()));
        // A request that turns thinking off means it, whatever the provider's default level.
        let unified_level = req.thinking_level.or(match self.thinking_level {
            Some(_) if req.thinking.as_deref() == Some("disabled") => Some(ThinkingLevel::Off),
            level => level,
        });
        let legacy_effort = req
            .reasoning_effort
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| self.reasoning_effort.as_deref().filter(|s| !s.is_empty()));
        let persistent = match unified_level {
            Some(level) => level == ThinkingLevel::Persistent,
            None => {
                req.thinking.as_deref() != Some("disabled")
                    && legacy_effort.is_some_and(|s| s.trim().eq_ignore_ascii_case("persistent"))
            }
        };
        if persistent {
            if self.format != ProviderFormat::OpenAiCodex
                || profile.clamp_effort(ThinkingLevel::Persistent).is_none()
            {
                return Err(LlmError::message(format!(
                    "Unsupported thinking effort persistent for {}/{model}",
                    self.format
                )));
            }
            if profile.wire_effort(ThinkingLevel::Persistent) != "disabled" {
                return Err(LlmError::message(format!(
                    "Missing persistent reasoning mapping for {}/{model}",
                    self.format
                )));
            }
        }
        Ok(RequestThinking {
            profile,
            unified_level,
            legacy_effort,
        })
    }

    /// Returns the explicit [`ThinkingProfile`] if configured, otherwise infers one from
    /// `self.format`, `self.model`, and `self.base_url`.
    #[must_use]
    pub fn resolved_thinking_profile(&self) -> ThinkingProfile {
        self.thinking_profile.clone().unwrap_or_else(|| {
            ThinkingProfile::infer_for(self.format, &self.model, self.base_url_str())
        })
    }

    /// Builds a built-in [`Provider`] for `self.format`, filling defaults from env and public endpoints.
    pub fn build(mut self) -> Result<Arc<dyn Provider>> {
        let client = match self.http_client.take() {
            Some(c) => c,
            None => default_http_client(self.proxy.as_deref())?,
        };
        let limiter = self.rate_limit.as_ref().and_then(RateLimiter::new);
        match self.format {
            ProviderFormat::Anthropic => {
                if self.credentials.is_none() && self.api_key_str().is_empty() {
                    self.api_key = getenv("ANTHROPIC_API_KEY");
                }
                if self.base_url_str().is_empty() {
                    self.base_url = Some(env_or("ANTHROPIC_BASE_URL", "https://api.anthropic.com"));
                }
                if self.api_version.as_deref().is_none_or(str::is_empty) {
                    self.api_version = Some("2023-06-01".to_owned());
                }
                Ok(Arc::new(AnthropicProvider::new(Core {
                    cfg: self,
                    client,
                    limiter,
                    rejected: RejectedSignatures::default(),
                })))
            }
            ProviderFormat::OpenAi | ProviderFormat::OpenAiResponses => {
                if self.credentials.is_none() && self.api_key_str().is_empty() {
                    self.api_key = getenv("OPENAI_API_KEY");
                }
                if self.base_url_str().is_empty() {
                    self.base_url = Some(env_or("OPENAI_BASE_URL", "https://api.openai.com/v1"));
                }
                let fmt = self.format;
                let core = Core {
                    cfg: self,
                    client,
                    limiter,
                    rejected: RejectedSignatures::default(),
                };
                if fmt == ProviderFormat::OpenAi {
                    Ok(Arc::new(OpenAiProvider::new(core)))
                } else {
                    Ok(Arc::new(OpenAiResponsesProvider::new(core)))
                }
            }
            ProviderFormat::OpenAiCodex => {
                if self.base_url_str().is_empty() {
                    self.base_url = Some(CODEX_BASE_URL.to_owned());
                }
                Ok(Arc::new(OpenAiCodexProvider::new(Core {
                    cfg: self,
                    client,
                    limiter,
                    rejected: RejectedSignatures::default(),
                })))
            }
            ProviderFormat::Gemini => {
                if self.credentials.is_none() && self.api_key_str().is_empty() {
                    self.api_key = getenv("GEMINI_API_KEY").or_else(|| getenv("GOOGLE_API_KEY"));
                }
                if self.base_url_str().is_empty() {
                    self.base_url = Some(env_or("GEMINI_BASE_URL", GEMINI_BASE_URL));
                }
                Ok(Arc::new(GeminiProvider::new(Core {
                    cfg: self,
                    client,
                    limiter,
                    rejected: RejectedSignatures::default(),
                })))
            }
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
    /// Model-specific input window for automatic compaction, if known.
    fn context_window(&self, _extended: bool) -> Option<u64> {
        None
    }

    /// Lazy stream of normalized events; a terminal error is yielded as the last item.
    fn stream(&self, ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent>;

    /// Non-streaming completion request.
    fn complete<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, Result<Completion>>;
}

pub(crate) struct Core {
    pub(crate) cfg: ProviderConfig,
    pub(crate) client: HttpClient,
    pub(crate) limiter: Option<RateLimiter>,
    /// Signed thinking this endpoint does not read.
    pub(crate) rejected: RejectedSignatures,
}

fn getenv(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

fn env_or(key: &str, def: &str) -> String {
    getenv(key).unwrap_or_else(|| def.to_owned())
}

/// Builds a reqwest-backed [`HttpClient`] with standard timeouts and optional explicit proxy.
pub fn default_http_client(proxy: Option<&str>) -> Result<HttpClient> {
    let builder = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .tcp_keepalive(Duration::from_secs(30))
        .pool_idle_timeout(Duration::from_secs(90));
    let builder = match proxy.filter(|p| !p.is_empty()) {
        None => builder,
        Some(proxy_str) => {
            let u = Url::parse(proxy_str).map_err(|e| LlmError::InvalidProxy {
                proxy: redact_userinfo(proxy_str),
                source: Box::new(e),
            })?;
            match u.scheme() {
                "http" | "https" | "socks5" => {}
                s => return Err(LlmError::UnsupportedProxyScheme(s.to_owned())),
            }
            let p = reqwest::Proxy::all(u.as_str()).map_err(|e| LlmError::InvalidProxy {
                proxy: redact_userinfo(proxy_str),
                source: Box::new(e),
            })?;
            builder.proxy(p)
        }
    };
    let client = builder.build()?;
    Ok(HttpClient::new(Arc::new(ReqwestTransport { client })))
}

/// Built-in [`RoundTripper`] powered by `reqwest`, cancelled with [`Ctx`].
pub struct ReqwestTransport {
    client: reqwest::Client,
}

impl ReqwestTransport {
    #[must_use]
    pub fn new(client: reqwest::Client) -> Self {
        Self { client }
    }
}

impl RoundTripper for ReqwestTransport {
    fn round_trip<'a>(&'a self, ctx: &'a Ctx, req: Request) -> BoxFuture<'a, Result<Response>> {
        Box::pin(async move {
            let method = reqwest::Method::from_bytes(req.method.as_bytes())?;
            let mut rb = self.client.request(method, req.url.as_str()).body(req.body);
            for (k, v) in &req.header {
                rb = rb.header(k.as_str(), v.as_bytes());
            }
            let resp = tokio::select! {
                r = rb.send() => r?,
                () = ctx.done() => return Err(ctx.into_error()),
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
                            Some(Err(e)) => { yield Err(LlmError::Transport(e)); return; }
                            None => return,
                        },
                        () = ctx.done() => { yield Err(ctx.into_error()); return; }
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
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    parts.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_knobs() {
        let c = ProviderConfig::default();
        assert_eq!((c.resolved_retries(), c.resolved_empty_retries()), (3, 2));
        let c = ProviderConfig {
            retries: RetryPolicy::Disabled,
            empty_response_retries: RetryPolicy::Count(5),
            retry_interval: Some(Duration::from_nanos(7)),
            ..Default::default()
        };
        assert_eq!(
            (
                c.resolved_retries(),
                c.resolved_empty_retries(),
                c.retry_delay(3)
            ),
            (0, 5, Duration::from_nanos(7))
        );
        assert_eq!(c.empty_retry_delay(1), Duration::from_secs(1));
    }

    #[test]
    fn proxy_errors() {
        let err = default_http_client(Some("ftp://p")).unwrap_err();
        assert!(matches!(err, LlmError::UnsupportedProxyScheme(_)));
        assert_eq!(
            err.to_string(),
            "llm: unsupported proxy scheme \"ftp\" (use http, https or socks5)"
        );
        assert!(matches!(
            default_http_client(Some("localhost")),
            Err(LlmError::InvalidProxy { .. })
        ));
    }

    #[test]
    fn join_system_trims_and_joins() {
        let segs: Vec<String> = ["  a ", "", "  ", "b"].map(String::from).into();
        assert_eq!(join_system(&segs), "a\n\nb");
        assert_eq!(join_system(&[]), "");
    }

    #[test]
    fn zero_interval_falls_back_to_ladder() {
        let c = ProviderConfig {
            retry_interval: Some(Duration::ZERO),
            empty_response_interval: Some(Duration::ZERO),
            ..Default::default()
        };
        assert_eq!(c.retry_delay(2), Duration::from_secs(2));
        assert_eq!(c.empty_retry_delay(2), Duration::from_secs(2));
    }

    #[test]
    fn retries_positive_passthrough() {
        let c = ProviderConfig {
            retries: RetryPolicy::Count(7),
            ..Default::default()
        };
        assert_eq!(c.resolved_retries(), 7);
    }
}
