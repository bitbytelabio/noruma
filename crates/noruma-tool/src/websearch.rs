//! Web search tool supporting DuckDuckGo HTML scrape, Brave, Tavily, Keenable, DeepSeek Search, Exa,
//! and search services of the operator's own, asked one after the other.

use std::sync::Arc;
use std::time::Duration;

use noruma_llm::context::Ctx;
use noruma_permission::Decision;
use reqwest::Method;
use reqwest::header::{
    ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderName, HeaderValue, REFERER, USER_AGENT,
};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use serde_json::{Value, json};
use url::Url;

use crate::error::{Result, ToolError};
use crate::helpers::truncate;
use crate::html::{self, Document, NodeId, NodeType};
use crate::http::{FetchClient, FetchResponse, Transport};
use crate::input::{decode, decode_lenient};
use crate::schema::{any_strings, map, prop, s};
use crate::tool::{Spec, Tool, ToolResult, build, constant, error_result, run_fn, text};
use crate::webfetch::{MAX_FETCH_BYTES, WebFetchConfig, attr, fetch_client, text_only};

mod custom;

pub use custom::{
    CustomApi, CustomSource, JsonApi, JsonMethod, SafeSearch, SearxngOptions, TimeRange,
    source_origin,
};

/// One normalized search hit across backends.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub description: String,
    pub position: i64,
}

/// One place to search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SearchSource {
    /// A built-in backend, named as in [`WebSearchConfig::backend`].
    Builtin(String),
    Custom(Box<CustomSource>),
}

/// Configuration for the `web_search` tool.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WebSearchConfig {
    /// The built-in backend to ask while `sources` is empty.
    pub backend: String,
    /// The sources in the order they are asked: the next one when one fails or finds nothing.
    pub sources: Vec<SearchSource>,
    pub brave_api_key: String,
    pub tavily_api_key: String,
    pub keenable_api_key: String,
    pub keenable_title: String,
    pub deepseek_api_key: String,
    pub exa_api_key: String,
    pub proxy: String,
    pub ca_cert: String,
    pub insecure_tls: bool,
}

const DDGS_ENDPOINT: &str = "https://html.duckduckgo.com/html/";
const BRAVE_ENDPOINT: &str = "https://api.search.brave.com/res/v1/web/search";
const TAVILY_ENDPOINT: &str = "https://api.tavily.com/search";
const KEENABLE_PUBLIC_ENDPOINT: &str = "https://api.keenable.ai/v1/search/public";
const KEENABLE_KEYED_ENDPOINT: &str = "https://api.keenable.ai/v1/search";
const KEENABLE_DEFAULT_TITLE: &str = "Norma";
const DEEPSEEK_ENDPOINT: &str = "https://api.deepseek.com/v1/tools/search";
const EXA_ENDPOINT: &str = "https://api.exa.ai/search";

/// Time for one search over all sources.
const SEARCH_WALL: Duration = Duration::from_secs(30);
/// Time for a source while others wait behind it.
const SOURCE_WALL: Duration = Duration::from_secs(12);
const MAX_OUTPUT_BYTES: usize = 50_000;

/// Search failure error text.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct SearchError(pub String);

impl From<String> for SearchError {
    fn from(s: String) -> SearchError {
        SearchError(s)
    }
}

impl From<ToolError> for SearchError {
    fn from(e: ToolError) -> SearchError {
        SearchError(e.to_string())
    }
}

#[derive(Clone)]
struct Provider {
    kind: Backend,
    client: FetchClient,
    endpoint: String,
}

#[derive(Clone)]
enum Backend {
    Ddgs,
    Brave { api_key: String },
    Tavily { api_key: String },
    Keenable { api_key: String, title: String },
    DeepSeek { api_key: String },
    Exa { api_key: String },
    Custom(Box<CustomSource>),
}

fn set_hdr(req: &mut reqwest::Request, name: HeaderName, val: &str) {
    if let Ok(v) = HeaderValue::from_str(val) {
        req.headers_mut().insert(name, v);
    }
}

impl Provider {
    fn name(&self) -> &str {
        match &self.kind {
            Backend::Ddgs => "ddgs",
            Backend::Brave { .. } => "brave-free",
            Backend::Tavily { .. } => "tavily",
            Backend::Keenable { .. } => "keenable",
            Backend::DeepSeek { .. } => "deepseek",
            Backend::Exa { .. } => "exa",
            Backend::Custom(source) => source.name(),
        }
    }

    async fn search(
        &self,
        ctx: &Ctx,
        query: &str,
        limit: i64,
    ) -> Result<Vec<SearchResult>, SearchError> {
        match &self.kind {
            Backend::Ddgs => self.ddgs(ctx, query, limit).await,
            Backend::Brave { api_key } => self.brave(ctx, api_key, query, limit).await,
            Backend::Tavily { api_key } => self.tavily(ctx, api_key, query, limit).await,
            Backend::Keenable { api_key, title } => {
                self.keenable(ctx, api_key, title, query, limit).await
            }
            Backend::DeepSeek { api_key } => self.deepseek(ctx, api_key, query, limit).await,
            Backend::Exa { api_key } => self.exa(ctx, api_key, query, limit).await,
            Backend::Custom(source) => source.search(&self.client, ctx, query, limit).await,
        }
    }

    async fn send(&self, ctx: &Ctx, req: reqwest::Request) -> Result<FetchResponse, SearchError> {
        self.client
            .execute(ctx, req)
            .await
            .map_err(SearchError::from)
    }

    async fn ddgs(
        &self,
        ctx: &Ctx,
        query: &str,
        limit: i64,
    ) -> Result<Vec<SearchResult>, SearchError> {
        let form = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("q", query)
            .append_pair("kl", "wt-wt")
            .finish();
        let u = Url::parse(&self.endpoint).map_err(|e| SearchError(e.to_string()))?;
        let mut req = reqwest::Request::new(Method::POST, u);
        *req.body_mut() = Some(reqwest::Body::from(form));
        set_hdr(&mut req, CONTENT_TYPE, "application/x-www-form-urlencoded");
        set_hdr(
            &mut req,
            USER_AGENT,
            "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0",
        );
        set_hdr(&mut req, REFERER, "https://html.duckduckgo.com/");
        let mut resp = self.send(ctx, req).await?;
        if resp.status_code == 202 || resp.status_code == 429 {
            return Err(format!(
                "DuckDuckGo is rate-limiting (HTTP {}); try again later or switch backend",
                resp.status_code
            )
            .into());
        }
        if resp.status_code != 200 {
            return Err(format!("DuckDuckGo returned HTTP {}", resp.status_code).into());
        }
        let (body, read_err) = resp.read_limited_ctx(ctx, MAX_FETCH_BYTES).await;
        if ctx.err().is_some() {
            return Err(read_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "context canceled".to_owned())
                .into());
        }
        let doc = html::parse(&body)
            .map_err(|e| SearchError(format!("could not parse DuckDuckGo response: {e}")))?;
        Ok(parse_ddgs(&doc, limit))
    }

    async fn brave(
        &self,
        ctx: &Ctx,
        api_key: &str,
        query: &str,
        limit: i64,
    ) -> Result<Vec<SearchResult>, SearchError> {
        let count = limit.min(20).to_string();
        let mut u = Url::parse(&self.endpoint).map_err(|e| SearchError(e.to_string()))?;
        u.query_pairs_mut()
            .append_pair("q", query)
            .append_pair("count", &count);
        let mut req = reqwest::Request::new(Method::GET, u);
        set_hdr(&mut req, ACCEPT, "application/json");
        set_hdr(
            &mut req,
            HeaderName::from_static("x-subscription-token"),
            api_key,
        );
        let mut resp = self.send(ctx, req).await?;
        if resp.status_code != 200 {
            return Err(format!("Brave Search returned HTTP {}", resp.status_code).into());
        }
        let (body, read_err) = resp.read_limited_ctx(ctx, MAX_FETCH_BYTES).await;
        if ctx.err().is_some() {
            return Err(read_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "context canceled".to_owned())
                .into());
        }
        let payload: BravePayload = serde_json::from_slice(&body)
            .map_err(|e| SearchError(format!("could not parse Brave Search response: {e}")))?;
        Ok(collect(
            payload
                .web
                .results
                .into_iter()
                .map(|r| (r.title, r.url, r.description)),
            limit,
            false,
        ))
    }

    async fn tavily(
        &self,
        ctx: &Ctx,
        api_key: &str,
        query: &str,
        limit: i64,
    ) -> Result<Vec<SearchResult>, SearchError> {
        let body = serde_json::to_vec(&json!({
            "api_key": api_key,
            "query": query,
            "max_results": limit.min(20),
            "search_depth": "basic",
        }))
        .map_err(|e| SearchError(e.to_string()))?;
        let u = Url::parse(&self.endpoint).map_err(|e| SearchError(e.to_string()))?;
        let mut req = reqwest::Request::new(Method::POST, u);
        *req.body_mut() = Some(reqwest::Body::from(body));
        set_hdr(&mut req, CONTENT_TYPE, "application/json");
        set_hdr(&mut req, ACCEPT, "application/json");
        let mut resp = self.send(ctx, req).await?;
        if resp.status_code != 200 {
            return Err(format!("Tavily Search returned HTTP {}", resp.status_code).into());
        }
        let (raw, read_err) = resp.read_limited_ctx(ctx, MAX_FETCH_BYTES).await;
        if ctx.err().is_some() {
            return Err(read_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "context canceled".to_owned())
                .into());
        }
        let payload: TavilyPayload = serde_json::from_slice(&raw)
            .map_err(|e| SearchError(format!("could not parse Tavily Search response: {e}")))?;
        Ok(collect(
            payload
                .results
                .into_iter()
                .map(|r| (r.title, r.url, r.content)),
            limit,
            false,
        ))
    }

    async fn keenable(
        &self,
        ctx: &Ctx,
        api_key: &str,
        title: &str,
        query: &str,
        limit: i64,
    ) -> Result<Vec<SearchResult>, SearchError> {
        let max_results = if limit < 1 { 5 } else { limit.min(20) };
        let body = serde_json::to_vec(&json!({
            "query": query,
            "mode": "pro",
            "max_results": max_results,
            "snippet_max_length": 2000,
        }))
        .map_err(|e| SearchError(e.to_string()))?;
        let u = Url::parse(&self.endpoint).map_err(|e| SearchError(e.to_string()))?;
        let mut req = reqwest::Request::new(Method::POST, u);
        *req.body_mut() = Some(reqwest::Body::from(body));
        set_hdr(&mut req, CONTENT_TYPE, "application/json");
        set_hdr(&mut req, ACCEPT, "application/json");
        if !api_key.is_empty() {
            set_hdr(&mut req, HeaderName::from_static("x-api-key"), api_key);
        }
        if !title.is_empty() {
            set_hdr(&mut req, HeaderName::from_static("x-keenable-title"), title);
        }
        let mut resp = self.send(ctx, req).await?;
        if resp.status_code == 429 {
            let ra = resp
                .header
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .trim();
            if !ra.is_empty() {
                return Err(
                    format!("Keenable Search rate limited (HTTP 429), Retry-After: {ra}").into(),
                );
            }
            return Err("Keenable Search rate limited (HTTP 429)".to_owned().into());
        }
        if resp.status_code != 200 {
            return Err(format!("Keenable Search returned HTTP {}", resp.status_code).into());
        }
        let (raw, read_err) = resp.read_limited_ctx(ctx, MAX_FETCH_BYTES).await;
        if ctx.err().is_some() {
            return Err(read_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "context canceled".to_owned())
                .into());
        }
        let payload: KeenablePayload = serde_json::from_slice(&raw)
            .map_err(|e| SearchError(format!("could not parse Keenable Search response: {e}")))?;
        Ok(collect(
            payload
                .results
                .into_iter()
                .map(|r| (r.title, r.url, r.snippet)),
            limit,
            true,
        ))
    }

    async fn deepseek(
        &self,
        ctx: &Ctx,
        api_key: &str,
        query: &str,
        limit: i64,
    ) -> Result<Vec<SearchResult>, SearchError> {
        let body = serde_json::to_vec(&json!({"query": query, "count": limit}))
            .map_err(|e| SearchError(e.to_string()))?;
        let u = Url::parse(&self.endpoint).map_err(|e| SearchError(e.to_string()))?;
        let mut req = reqwest::Request::new(Method::POST, u);
        *req.body_mut() = Some(reqwest::Body::from(body));
        set_hdr(&mut req, CONTENT_TYPE, "application/json");
        set_hdr(&mut req, ACCEPT, "application/json");
        set_hdr(&mut req, AUTHORIZATION, &format!("Bearer {api_key}"));
        let mut resp = self.send(ctx, req).await?;
        if resp.status_code == 429 {
            return Err("DeepSeek Search rate limited (HTTP 429)".to_owned().into());
        }
        if resp.status_code != 200 {
            let (raw, _) = resp.read_limited_ctx(ctx, 4096).await;
            let msg = serde_json::from_slice::<DeepSeekErrorBody>(&raw)
                .map(|b| b.error.message)
                .unwrap_or_default();
            let msg = redact(&msg, [api_key]);
            return Err(http_error("DeepSeek Search", resp.status_code, &msg));
        }
        let (raw, read_err) = resp.read_limited_ctx(ctx, MAX_FETCH_BYTES).await;
        if ctx.err().is_some() {
            return Err(read_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "context canceled".to_owned())
                .into());
        }
        let payload: DeepSeekPayload = serde_json::from_slice(&raw)
            .map_err(|e| SearchError(format!("could not parse DeepSeek Search response: {e}")))?;
        Ok(collect(
            payload.results.into_iter().map(|r| {
                let desc = if r.summary.trim().is_empty() {
                    r.snippet
                } else {
                    r.summary
                };
                (r.title, r.url, desc)
            }),
            limit,
            true,
        ))
    }

    async fn exa(
        &self,
        ctx: &Ctx,
        api_key: &str,
        query: &str,
        limit: i64,
    ) -> Result<Vec<SearchResult>, SearchError> {
        let body = serde_json::to_vec(&json!({
            "query": query,
            "type": "auto",
            "numResults": limit,
            "contents": {"highlights": true},
        }))
        .map_err(|e| SearchError(e.to_string()))?;
        let u = Url::parse(&self.endpoint).map_err(|e| SearchError(e.to_string()))?;
        let mut req = reqwest::Request::new(Method::POST, u);
        *req.body_mut() = Some(reqwest::Body::from(body));
        set_hdr(&mut req, CONTENT_TYPE, "application/json");
        set_hdr(&mut req, ACCEPT, "application/json");
        set_hdr(&mut req, HeaderName::from_static("x-api-key"), api_key);
        let mut resp = self.send(ctx, req).await?;
        if resp.status_code == 429 {
            return Err("Exa Search rate limited (HTTP 429)".to_owned().into());
        }
        if resp.status_code != 200 {
            let (raw, _) = resp.read_limited_ctx(ctx, 4096).await;
            let msg = serde_json::from_slice::<ExaErrorBody>(&raw)
                .map(|b| b.error)
                .unwrap_or_default();
            let msg = redact(&msg, [api_key]);
            return Err(http_error("Exa Search", resp.status_code, &msg));
        }
        let (raw, read_err) = resp.read_limited_ctx(ctx, MAX_FETCH_BYTES).await;
        if ctx.err().is_some() {
            return Err(read_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "context canceled".to_owned())
                .into());
        }
        let payload: ExaPayload = serde_json::from_slice(&raw)
            .map_err(|e| SearchError(format!("could not parse Exa Search response: {e}")))?;
        Ok(collect(
            payload.results.into_iter().map(|r| {
                let desc = r
                    .highlights
                    .iter()
                    .map(|h| h.trim())
                    .filter(|h| !h.is_empty())
                    .collect::<Vec<_>>()
                    .join(" … ");
                (r.title.unwrap_or_default(), r.url, desc)
            }),
            limit,
            true,
        ))
    }
}

/// Formats a non-200 API response, appending the API's own message when it sent one.
fn http_error(service: &str, code: u16, msg: &str) -> SearchError {
    let msg = msg.trim();
    if msg.is_empty() {
        SearchError(format!("{service} returned HTTP {code}"))
    } else {
        SearchError(format!("{service} returned HTTP {code}: {msg}"))
    }
}

/// `text` without the secrets in `values`: each whole value, and each long word of it, such as the
/// token behind `Bearer`. A value of three bytes hides nothing and stands in too many words.
fn redact<'a>(text: &str, values: impl IntoIterator<Item = &'a str>) -> String {
    const MIN_VALUE: usize = 4;
    const MIN_WORD: usize = 8;
    let is_word = |c: char| c.is_ascii_alphanumeric() || "-._~+/=".contains(c);
    let mut secrets: Vec<&str> = values
        .into_iter()
        .flat_map(|value| {
            let words = value.split(move |c| !is_word(c));
            std::iter::once(value.trim()).chain(words.filter(|w| w.len() >= MIN_WORD))
        })
        .filter(|secret| secret.len() >= MIN_VALUE)
        .collect();
    // The longest first: a shorter one may be a part of it.
    secrets.sort_unstable_by_key(|secret| std::cmp::Reverse(secret.len()));
    secrets.iter().fold(text.to_owned(), |text, secret| {
        if text.contains(secret) {
            text.replace(secret, "***")
        } else {
            text
        }
    })
}

fn collect(
    rows: impl Iterator<Item = (String, String, String)>,
    limit: i64,
    skip_no_url: bool,
) -> Vec<SearchResult> {
    let mut out: Vec<SearchResult> = Vec::new();
    for (title, url, description) in rows {
        if skip_no_url && url.is_empty() {
            continue;
        }
        if i64::try_from(out.len()).unwrap_or(i64::MAX) >= limit {
            break;
        }
        out.push(SearchResult {
            title,
            url,
            description,
            position: i64::try_from(out.len()).unwrap_or(0) + 1,
        });
    }
    out
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct BravePayload {
    web: BraveWeb,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct BraveWeb {
    results: Vec<BraveResult>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct BraveResult {
    title: String,
    url: String,
    description: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct TavilyPayload {
    results: Vec<TavilyResult>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct TavilyResult {
    title: String,
    url: String,
    content: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct KeenablePayload {
    results: Vec<KeenableResult>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct KeenableResult {
    title: String,
    url: String,
    snippet: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct DeepSeekPayload {
    results: Vec<DeepSeekResult>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct DeepSeekResult {
    title: String,
    url: String,
    snippet: String,
    summary: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct DeepSeekErrorBody {
    error: DeepSeekErrorDetail,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct DeepSeekErrorDetail {
    message: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ExaPayload {
    results: Vec<ExaResult>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ExaResult {
    // Exa sends `"title": null` for pages without one.
    title: Option<String>,
    url: String,
    highlights: Vec<String>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ExaErrorBody {
    error: String,
}

/// Builds the `web_search` tool.
pub fn web_search_tool(cfg: &WebSearchConfig) -> Result<Tool> {
    web_search_tool_with(cfg, None)
}

/// Builds the `web_search` tool with an optional custom [`Transport`] test seam.
pub fn web_search_tool_with(cfg: &WebSearchConfig, transport: Option<&Transport>) -> Result<Tool> {
    let sources = Sources::new(cfg, transport).map_err(ToolError::Search)?;
    Ok(build(Spec {
        name: "web_search".into(),
        description: "Search the web and return a ranked list of results (title, URL, description) — metadata only, up to 5 by default. Use WebFetch to read the full content of a specific URL. This makes an external network request.".into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("query", prop("string", "The search query.")),
                    (
                        "limit",
                        Value::Object(map([
                            ("type", s("integer")),
                            ("description", s("Maximum number of results to return (1-20). Default 5.")),
                            ("minimum", Value::from(1)),
                            ("maximum", Value::from(20)),
                        ])),
                    ),
                ])),
            ),
            ("required", any_strings(&["query"])),
        ])),
        read_only: constant(true),
        concurrent: constant(true),
        permissions: Some(Arc::new(|_, input: &RawValue, _| {
            let r#in: QueryIn = decode_lenient(input);
            Decision::ask(format!("web search: {}", r#in.query))
        })),
        run: run_fn(move |ctx, input, _| {
            let sources = sources.clone();
            Box::pin(async move { web_search(&sources, ctx, input).await })
        }),
        raw_input: false,
    }))
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct QueryIn {
    query: String,
}

/// The usable sources of a configuration, in the order they are asked; never empty.
#[derive(Clone)]
struct Sources(Arc<[Provider]>);

/// The results of the first source that found something, or none from the last one that answered.
struct Found<'a> {
    source: &'a str,
    results: Vec<SearchResult>,
}

impl Sources {
    /// Leaves out a source that cannot be asked, such as one without its key. An error when none is
    /// left.
    fn new(cfg: &WebSearchConfig, transport: Option<&Transport>) -> Result<Self, SearchError> {
        if cfg.sources.is_empty() {
            return Ok(Self([new_provider(cfg, &cfg.backend, transport)?].into()));
        }
        let mut usable = Vec::with_capacity(cfg.sources.len());
        let mut unusable = None;
        for source in &cfg.sources {
            match source {
                SearchSource::Builtin(backend) => match new_provider(cfg, backend, transport) {
                    Ok(provider) => usable.push(provider),
                    Err(e) => unusable = Some(e),
                },
                SearchSource::Custom(source) => match source.check_proxy(&cfg.proxy) {
                    Ok(()) => usable.push(Provider {
                        kind: Backend::Custom(source.clone()),
                        client: client_for(cfg, transport, reqwest::redirect::Policy::none()),
                        endpoint: String::new(),
                    }),
                    Err(e) => unusable = Some(e),
                },
            }
        }
        match unusable {
            Some(e) if usable.is_empty() => Err(e),
            _ => Ok(Self(usable.into())),
        }
    }

    async fn search(
        &self,
        ctx: &Ctx,
        query: &str,
        limit: i64,
    ) -> Result<Found<'_>, Vec<(&str, SearchError)>> {
        let mut answered = None;
        let mut failed = Vec::new();
        for (i, provider) in self.0.iter().enumerate() {
            let source = provider.name();
            let is_last = i + 1 == self.0.len();
            let (own, _cancel) = ctx.with_timeout(if is_last { SEARCH_WALL } else { SOURCE_WALL });
            match provider.search(&own, query, limit).await {
                Ok(results) if results.is_empty() => answered = Some(source),
                Ok(results) => return Ok(Found { source, results }),
                Err(e) => {
                    if !is_last {
                        tracing::warn!(
                            "[web_search] source {source:?} failed, asking the next one: {e}"
                        );
                    }
                    failed.push((source, e));
                }
            }
            if ctx.err().is_some() {
                break;
            }
        }
        match answered {
            Some(source) => Ok(Found {
                source,
                results: Vec::new(),
            }),
            None => Err(failed),
        }
    }
}

fn client_for(
    cfg: &WebSearchConfig,
    transport: Option<&Transport>,
    redirects: reqwest::redirect::Policy,
) -> FetchClient {
    fetch_client(
        &WebFetchConfig {
            proxy: cfg.proxy.clone(),
            ca_cert: cfg.ca_cert.clone(),
            insecure_tls: cfg.insecure_tls,
            ..WebFetchConfig::default()
        },
        transport,
        false,
        redirects,
    )
}

fn new_provider(
    cfg: &WebSearchConfig,
    backend: &str,
    transport: Option<&Transport>,
) -> std::result::Result<Provider, SearchError> {
    let mut backend = backend.trim().to_lowercase();
    if backend.is_empty() {
        backend = "ddgs".to_owned();
    }
    let client = client_for(cfg, transport, reqwest::redirect::Policy::limited(10));
    let (kind, endpoint) = match backend.as_str() {
        "ddgs" => (Backend::Ddgs, DDGS_ENDPOINT.to_owned()),
        "brave-free" => {
            let key = cfg.brave_api_key.trim().to_owned();
            if key.is_empty() {
                return Err(SearchError(format!(
                    "web_search: backend {backend:?} requires a Brave Search API key"
                )));
            }
            (Backend::Brave { api_key: key }, BRAVE_ENDPOINT.to_owned())
        }
        "tavily" => {
            let key = cfg.tavily_api_key.trim().to_owned();
            if key.is_empty() {
                return Err(SearchError(format!(
                    "web_search: backend {backend:?} requires a Tavily API key"
                )));
            }
            (Backend::Tavily { api_key: key }, TAVILY_ENDPOINT.to_owned())
        }
        "keenable" => {
            let mut title = cfg.keenable_title.trim().to_owned();
            if title.is_empty() {
                title = KEENABLE_DEFAULT_TITLE.to_owned();
            }
            if title.chars().any(|r| (r as u32) < 0x20 || r == '\u{7f}') {
                return Err(SearchError(
                    "web_search: Keenable title must not contain control characters or newlines"
                        .to_owned(),
                ));
            }
            let key = cfg.keenable_api_key.trim().to_owned();
            let endpoint = if key.is_empty() {
                KEENABLE_PUBLIC_ENDPOINT
            } else {
                KEENABLE_KEYED_ENDPOINT
            };
            (
                Backend::Keenable {
                    api_key: key,
                    title,
                },
                endpoint.to_owned(),
            )
        }
        "deepseek" => {
            let key = cfg.deepseek_api_key.trim().to_owned();
            if key.is_empty() {
                return Err(SearchError(format!(
                    "web_search: backend {backend:?} requires a DeepSeek API key"
                )));
            }
            (
                Backend::DeepSeek { api_key: key },
                DEEPSEEK_ENDPOINT.to_owned(),
            )
        }
        "exa" => {
            let key = cfg.exa_api_key.trim().to_owned();
            if key.is_empty() {
                return Err(SearchError(format!(
                    "web_search: backend {backend:?} requires an Exa API key"
                )));
            }
            (Backend::Exa { api_key: key }, EXA_ENDPOINT.to_owned())
        }
        _ => {
            return Err(SearchError(format!(
                "web_search: unknown backend {backend:?} (want \"ddgs\", \"brave-free\", \"tavily\", \"keenable\", \"deepseek\", or \"exa\")"
            )));
        }
    };
    Ok(Provider {
        kind,
        client,
        endpoint,
    })
}

/// Runs a single search bypassing the tool wrapper (connectivity probe).
pub async fn web_search_probe(
    ctx: &Ctx,
    cfg: &WebSearchConfig,
    query: &str,
    limit: i64,
) -> std::result::Result<Vec<SearchResult>, SearchError> {
    web_search_probe_with(ctx, cfg, query, limit, None).await
}

/// [`web_search_probe`] with an optional custom [`Transport`].
pub async fn web_search_probe_with(
    ctx: &Ctx,
    cfg: &WebSearchConfig,
    query: &str,
    limit: i64,
    transport: Option<Transport>,
) -> std::result::Result<Vec<SearchResult>, SearchError> {
    let sources = Sources::new(cfg, transport.as_ref())?;
    let limit = if limit <= 0 { 3 } else { limit };
    match sources.search(ctx, query, limit).await {
        Ok(found) => Ok(found.results),
        Err(mut failed) if failed.len() == 1 => Err(failed.remove(0).1),
        Err(failed) => Err(SearchError(failures(&failed))),
    }
}

fn failures(failed: &[(&str, SearchError)]) -> String {
    failed
        .iter()
        .map(|(source, e)| format!("{source}: {e}"))
        .collect::<Vec<_>>()
        .join("; ")
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct SearchIn {
    query: String,
    limit: i64,
}

#[derive(Serialize)]
struct SearchOut<'a> {
    backend: &'a str,
    query: &'a str,
    results: Option<&'a [SearchResult]>,
}

async fn web_search(sources: &Sources, ctx: &Ctx, input: &RawValue) -> Result<ToolResult> {
    let r#in: SearchIn = decode(input)?;
    let query = r#in.query.trim();
    if query.is_empty() {
        return Ok(error_result("Error: query must not be empty"));
    }
    let limit = if r#in.limit <= 0 {
        5
    } else {
        r#in.limit.min(20)
    };
    let (cctx, _cancel) = ctx.with_timeout(SEARCH_WALL);
    let Found {
        source,
        mut results,
    } = match sources.search(&cctx, query, limit).await {
        Ok(found) => found,
        Err(failed) => {
            return Ok(error_result(format!(
                "Error searching web via {}",
                failures(&failed)
            )));
        }
    };
    let render = |results: &[SearchResult]| {
        let out = SearchOut {
            backend: source,
            query,
            results: (!results.is_empty()).then_some(results),
        };
        serde_json::to_string_pretty(&out).unwrap_or_default()
    };
    let mut out = render(&results);
    // The last results go before the JSON is cut.
    while out.len() > MAX_OUTPUT_BYTES && results.len() > 1 {
        results.pop();
        out = render(&results);
    }
    Ok(text(truncate(&out, MAX_OUTPUT_BYTES)))
}

/// Reads each `.result` container's own anchor and snippet, so a hit without a snippet
/// never borrows the next hit's.
fn parse_ddgs(doc: &Document, limit: i64) -> Vec<SearchResult> {
    fn walk(doc: &Document, id: NodeId, rows: &mut Vec<(String, String, String)>) {
        let n = doc.node(id);
        if n.node_type == NodeType::Element && has_class(doc, id, "result") {
            // Sponsored hits link through `duckduckgo.com/y.js` click trackers.
            if has_class(doc, id, "result--ad") {
                return;
            }
            let anchor = find_first(doc, id, &|c| {
                let cn = doc.node(c);
                cn.node_type == NodeType::Element
                    && cn.data == b"a"
                    && has_class(doc, c, "result__a")
            });
            if let Some(a) = anchor {
                let snippet = find_first(doc, id, &|c| {
                    doc.node(c).node_type == NodeType::Element
                        && has_class(doc, c, "result__snippet")
                })
                .map(|s| node_text(doc, s))
                .unwrap_or_default();
                rows.push((
                    node_text(doc, a).trim().to_owned(),
                    unwrap_ddg_href(attr(doc, a, b"href")),
                    snippet.trim().to_owned(),
                ));
                return;
            }
        }
        let mut c = n.first_child;
        while let Some(cid) = c {
            walk(doc, cid, rows);
            c = doc.node(cid).next_sibling;
        }
    }
    let mut rows = Vec::new();
    walk(doc, doc.root(), &mut rows);
    collect(rows.into_iter(), limit, true)
}

/// Depth-first search of `id`'s subtree (including `id`) for the first node matching `pred`.
fn find_first(doc: &Document, id: NodeId, pred: &dyn Fn(NodeId) -> bool) -> Option<NodeId> {
    if pred(id) {
        return Some(id);
    }
    let mut c = doc.node(id).first_child;
    while let Some(cid) = c {
        if let Some(hit) = find_first(doc, cid, pred) {
            return Some(hit);
        }
        c = doc.node(cid).next_sibling;
    }
    None
}

fn unwrap_ddg_href(href: &[u8]) -> String {
    if href.is_empty() {
        return String::new();
    }
    let mut href = String::from_utf8_lossy(href).into_owned();
    if href.starts_with("//") {
        href = format!("https:{href}");
    }
    let Ok(u) = Url::parse(&href) else {
        return href;
    };
    if let Some((_, target)) = u.query_pairs().find(|(k, _)| k == "uddg")
        && !target.is_empty()
    {
        return target.into_owned();
    }
    if href.starts_with("http://") || href.starts_with("https://") {
        return href;
    }
    String::new()
}

fn has_class(doc: &Document, id: NodeId, class: &str) -> bool {
    String::from_utf8_lossy(attr(doc, id, b"class"))
        .split_whitespace()
        .any(|c| c == class)
}

fn node_text(doc: &Document, id: NodeId) -> String {
    let mut b = Vec::new();
    text_only(&mut b, doc, id);
    String::from_utf8_lossy(&b)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ddgs_parse() {
        let page = br#"<html><body>
	<div class="result">
	  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa&rut=x">First Result</a>
	  <a class="result__snippet">First snippet text.</a>
	</div>
	<div class="result">
	  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fb">Second Result</a>
	  <a class="result__snippet">Second snippet.</a>
	</div>
	</body></html>"#;
        let doc = html::parse(page).expect("parses");
        let res = parse_ddgs(&doc, 5);
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].url, "https://example.com/a");
        assert_eq!(res[0].title, "First Result");
        assert_eq!(res[0].description, "First snippet text.");
        assert_eq!((res[0].position, res[1].position), (1, 2));
        assert_eq!(parse_ddgs(&doc, 1).len(), 1);
    }

    #[test]
    fn ddgs_snippet_alignment() {
        let page = br#"<html><body>
	<div class="result results_links result--ad">
	  <a class="result__a" href="https://duckduckgo.com/y.js?ad_domain=x.com">Ad</a>
	  <a class="result__snippet">Buy now.</a>
	</div>
	<div class="result results_links">
	  <a class="result__a" href="https://example.com/a">No Snippet</a>
	</div>
	<div class="result results_links">
	  <h2><a class="result__a" href="https://example.org/b">Second</a></h2>
	  <a class="result__snippet">Second snippet.</a>
	</div>
	</body></html>"#;
        let doc = html::parse(page).expect("parses");
        let res = parse_ddgs(&doc, 5);
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].description, "");
        assert_eq!(res[1].title, "Second");
        assert_eq!(res[1].description, "Second snippet.");
    }

    /// Request captured by [`canned`]: method, URL, headers, body.
    type Seen = Arc<std::sync::Mutex<Vec<(Method, String, http::HeaderMap, Vec<u8>)>>>;

    /// Transport answering every request with `status`/`body` and recording the request.
    fn canned(status: u16, body: &'static str) -> (Transport, Seen) {
        let seen: Seen = Arc::default();
        let log = Arc::clone(&seen);
        let t: Transport = Arc::new(move |req: reqwest::Request| {
            let bytes = req
                .body()
                .and_then(|b| b.as_bytes())
                .map(<[u8]>::to_vec)
                .unwrap_or_default();
            log.lock().unwrap().push((
                req.method().clone(),
                req.url().to_string(),
                req.headers().clone(),
                bytes,
            ));
            Box::pin(async move {
                Ok(FetchResponse::from_bytes(
                    status,
                    http::HeaderMap::new(),
                    body.as_bytes().to_vec(),
                    None,
                ))
            })
        });
        (t, seen)
    }

    async fn run(cfg: &WebSearchConfig, t: Transport) -> ToolResult {
        let tool = web_search_tool_with(cfg, Some(&t)).expect("valid config");
        let input = RawValue::from_string(r#"{"query":"rust","limit":2}"#.into()).unwrap();
        tool.call(&Ctx::background(), &input, None).await.unwrap()
    }

    fn descriptions(out: &Value) -> Vec<&str> {
        out["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["description"].as_str().unwrap())
            .collect()
    }

    #[tokio::test]
    async fn deepseek_search_api() {
        let (t, seen) = canned(
            200,
            r#"{"results":[
                {"title":"T1","url":"https://a/1","snippet":"s1","summary":"S1"},
                {"title":"T2","url":"https://a/2","snippet":"s2","summary":""},
                {"title":"T3","url":"https://a/3","snippet":"s3","summary":"S3"}
            ]}"#,
        );
        let cfg = WebSearchConfig {
            backend: "deepseek".into(),
            deepseek_api_key: "k".into(),
            ..WebSearchConfig::default()
        };
        let res = run(&cfg, t).await;
        assert!(!res.is_error, "{}", res.flatten());
        let seen = seen.lock().unwrap();
        let (method, url, hdr, body) = &seen[0];
        assert_eq!(*method, Method::POST);
        assert_eq!(url, "https://api.deepseek.com/v1/tools/search");
        assert_eq!(hdr["authorization"], "Bearer k");
        let body: Value = serde_json::from_slice(body).unwrap();
        assert_eq!(body, json!({"query": "rust", "count": 2}));
        let out: Value = serde_json::from_str(&res.flatten()).unwrap();
        assert_eq!(out["backend"], "deepseek");
        assert_eq!(descriptions(&out), ["S1", "s2"]);
    }

    #[tokio::test]
    async fn deepseek_http_error() {
        let (t, _) = canned(
            401,
            r#"{"error":{"message":"bad key","type":"x","param":null,"code":"x"}}"#,
        );
        let cfg = WebSearchConfig {
            backend: "deepseek".into(),
            deepseek_api_key: "k".into(),
            ..WebSearchConfig::default()
        };
        let res = run(&cfg, t).await;
        assert!(res.is_error);
        assert_eq!(
            res.flatten(),
            "Error searching web via deepseek: DeepSeek Search returned HTTP 401: bad key"
        );
    }

    #[tokio::test]
    async fn a_key_in_an_error_is_hidden() {
        let (t, _) = canned(401, r#"{"error":"Invalid key sk-0123456789."}"#);
        let cfg = WebSearchConfig {
            backend: "exa".into(),
            exa_api_key: "sk-0123456789".into(),
            ..WebSearchConfig::default()
        };
        assert_eq!(
            run(&cfg, t).await.flatten(),
            "Error searching web via exa: Exa Search returned HTTP 401: Invalid key ***."
        );
    }

    #[tokio::test]
    async fn exa_search_api() {
        let (t, seen) = canned(
            200,
            r#"{"results":[
                {"title":null,"url":"https://e/1","highlights":["a"," b ",""]},
                {"title":"No URL","url":"","highlights":["x"]},
                {"title":"T3","url":"https://e/3","highlights":[]}
            ]}"#,
        );
        let cfg = WebSearchConfig {
            backend: "exa".into(),
            exa_api_key: "k".into(),
            ..WebSearchConfig::default()
        };
        let res = run(&cfg, t).await;
        assert!(!res.is_error, "{}", res.flatten());
        let seen = seen.lock().unwrap();
        let (method, url, hdr, body) = &seen[0];
        assert_eq!(*method, Method::POST);
        assert_eq!(url, "https://api.exa.ai/search");
        assert_eq!(hdr["x-api-key"], "k");
        let body: Value = serde_json::from_slice(body).unwrap();
        assert_eq!(body["type"], "auto");
        assert_eq!(body["numResults"], 2);
        assert_eq!(body["contents"]["highlights"], true);
        let out: Value = serde_json::from_str(&res.flatten()).unwrap();
        assert_eq!(out["backend"], "exa");
        assert_eq!(out["results"][0]["title"], "");
        assert_eq!(out["results"][1]["url"], "https://e/3");
        assert_eq!(descriptions(&out), ["a … b", ""]);
    }

    #[test]
    fn exa_requires_key() {
        let err = web_search_tool(&WebSearchConfig {
            backend: "exa".into(),
            ..WebSearchConfig::default()
        })
        .err()
        .expect("missing key rejected");
        assert!(err.to_string().contains("requires an Exa API key"), "{err}");
    }
}
