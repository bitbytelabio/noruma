//! Web search tool supporting DuckDuckGo HTML scrape, Brave, Tavily, Keenable, and DeepSeek.

use std::sync::Arc;
use std::time::Duration;

use noruma_llm::context::{Ctx, Error};
use noruma_permission::pipeline as permission;
use reqwest::Method;
use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderName, HeaderValue, REFERER, USER_AGENT};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use serde_json::{Value, json};
use url::Url;

use super::helpers::truncate;
use super::html::{self, Document, NodeId, NodeType};
use super::http::{FetchClient, FetchResponse, Transport};
use super::input::{decode, decode_lenient};
use super::schema::{any_strings, map, prop, s};
use super::tool::{Spec, Tool, ToolResult, build, constant, errorf, run_fn, text};
use super::webfetch::{MAX_FETCH_BYTES, WebFetchConfig, attr, new_fetch_client, text_only};

/// One normalized search hit across backends.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub description: String,
    pub position: i64,
}

/// Configuration for the `web_search` tool.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WebSearchConfig {
    pub backend: String,
    pub brave_api_key: String,
    pub tavily_api_key: String,
    pub keenable_api_key: String,
    pub keenable_title: String,
    pub deepseek_base_url: String,
    pub deepseek_api_key: String,
    pub deepseek_model: String,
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

/// Search failure error text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchError(pub String);

impl std::fmt::Display for SearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SearchError {}

impl From<String> for SearchError {
    fn from(s: String) -> SearchError {
        SearchError(s)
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
    DeepSeek { api_key: String, model: String },
}

fn set_hdr(req: &mut reqwest::Request, name: HeaderName, val: &str) {
    if let Ok(v) = HeaderValue::from_str(val) {
        req.headers_mut().insert(name, v);
    }
}

impl Provider {
    fn name(&self) -> &'static str {
        match self.kind {
            Backend::Ddgs => "ddgs",
            Backend::Brave { .. } => "brave-free",
            Backend::Tavily { .. } => "tavily",
            Backend::Keenable { .. } => "keenable",
            Backend::DeepSeek { .. } => "deepseek",
        }
    }

    fn timeout(&self) -> Option<Duration> {
        matches!(self.kind, Backend::DeepSeek { .. }).then_some(Duration::from_secs(120))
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
            Backend::DeepSeek { api_key, model } => {
                self.deepseek(ctx, api_key, model, query, limit).await
            }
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
        let (body, _) = resp.read_limited(MAX_FETCH_BYTES).await;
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
        let (body, _) = resp.read_limited(MAX_FETCH_BYTES).await;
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
        let (raw, _) = resp.read_limited(MAX_FETCH_BYTES).await;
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
        let (raw, _) = resp.read_limited(MAX_FETCH_BYTES).await;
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
        model: &str,
        query: &str,
        limit: i64,
    ) -> Result<Vec<SearchResult>, SearchError> {
        let max_uses = (limit.saturating_add(9) / 10).clamp(1, 3);
        let body = serde_json::to_vec(&json!({
            "model": model,
            "max_tokens": 1024,
            "stream": true,
            "messages": [{
                "role": "user",
                "content": format!(
                    "Search the web for: {query}\n\nUse the web_search tool. Do not answer from memory; reply with at most one short sentence once the search is done."
                ),
            }],
            "tools": [{
                "type": "web_search_20250305",
                "name": "web_search",
                "max_uses": max_uses,
            }],
        }))
        .map_err(|e| SearchError(e.to_string()))?;
        let u = Url::parse(&self.endpoint).map_err(|e| SearchError(e.to_string()))?;
        let mut req = reqwest::Request::new(Method::POST, u);
        *req.body_mut() = Some(reqwest::Body::from(body));
        set_hdr(&mut req, CONTENT_TYPE, "application/json");
        set_hdr(&mut req, ACCEPT, "text/event-stream");
        set_hdr(&mut req, HeaderName::from_static("x-api-key"), api_key);
        set_hdr(
            &mut req,
            HeaderName::from_static("anthropic-version"),
            "2023-06-01",
        );
        let mut resp = self.send(ctx, req).await?;
        if resp.status_code != 200 {
            let (raw, _) = resp.read_limited(4096).await;
            let body_s = String::from_utf8_lossy(&raw);
            return Err(SearchError(format!(
                "DeepSeek search returned HTTP {}: {}",
                resp.status_code,
                truncate(body_s.trim(), 300)
            )));
        }
        let data = resp.read_limited(MAX_FETCH_BYTES).await;
        parse_deepseek_stream(data, limit)
    }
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

/// Builds the `web_search` tool.
pub fn new_web_search(cfg: &WebSearchConfig) -> Result<Tool, String> {
    new_web_search_with(cfg, None)
}

/// Builds the `web_search` tool with an optional custom [`Transport`] test seam.
pub fn new_web_search_with(
    cfg: &WebSearchConfig,
    transport: Option<Transport>,
) -> Result<Tool, String> {
    let prov = new_search_provider(cfg, transport.as_ref())?;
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
            permission::ask_user(&format!("web search: {}", r#in.query))
        })),
        run: run_fn(move |ctx, input, _| {
            let prov = prov.clone();
            Box::pin(async move { web_search(&prov, ctx, input).await })
        }),
        raw_input: false,
    }))
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct QueryIn {
    query: String,
}

fn new_search_provider(
    cfg: &WebSearchConfig,
    transport: Option<&Transport>,
) -> Result<Provider, String> {
    let mut backend = cfg.backend.trim().to_lowercase();
    if backend.is_empty() {
        backend = "ddgs".to_owned();
    }
    let client = new_fetch_client(
        &WebFetchConfig {
            proxy: cfg.proxy.clone(),
            ca_cert: cfg.ca_cert.clone(),
            insecure_tls: cfg.insecure_tls,
            ..WebFetchConfig::default()
        },
        transport,
        false,
    );
    let (kind, endpoint) = match backend.as_str() {
        "ddgs" => (Backend::Ddgs, DDGS_ENDPOINT.to_owned()),
        "brave-free" => {
            let key = cfg.brave_api_key.trim().to_owned();
            if key.is_empty() {
                return Err(format!(
                    "web_search: backend {backend:?} requires a Brave Search API key"
                ));
            }
            (Backend::Brave { api_key: key }, BRAVE_ENDPOINT.to_owned())
        }
        "tavily" => {
            let key = cfg.tavily_api_key.trim().to_owned();
            if key.is_empty() {
                return Err(format!(
                    "web_search: backend {backend:?} requires a Tavily API key"
                ));
            }
            (Backend::Tavily { api_key: key }, TAVILY_ENDPOINT.to_owned())
        }
        "keenable" => {
            let mut title = cfg.keenable_title.trim().to_owned();
            if title.is_empty() {
                title = KEENABLE_DEFAULT_TITLE.to_owned();
            }
            if title.chars().any(|r| (r as u32) < 0x20 || r == '\u{7f}') {
                return Err(
                    "web_search: Keenable title must not contain control characters or newlines"
                        .to_owned(),
                );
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
                return Err(format!(
                    "web_search: backend {backend:?} requires a DeepSeek API key"
                ));
            }
            let base = cfg.deepseek_base_url.trim().to_owned();
            if base.is_empty() {
                return Err(format!(
                    "web_search: backend {backend:?} requires the Anthropic-format base URL of the DeepSeek profile"
                ));
            }
            let model = cfg.deepseek_model.trim().to_owned();
            if model.is_empty() {
                return Err(format!(
                    "web_search: backend {backend:?} requires a model name"
                ));
            }
            (
                Backend::DeepSeek {
                    api_key: key,
                    model,
                },
                deepseek_messages_url(&base),
            )
        }
        _ => {
            return Err(format!(
                "web_search: unknown backend {backend:?} (want \"ddgs\", \"brave-free\", \"tavily\", \"keenable\", or \"deepseek\")"
            ));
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
) -> Result<Vec<SearchResult>, SearchError> {
    web_search_probe_with(ctx, cfg, query, limit, None).await
}

/// [`web_search_probe`] with an optional custom [`Transport`].
pub async fn web_search_probe_with(
    ctx: &Ctx,
    cfg: &WebSearchConfig,
    query: &str,
    limit: i64,
    transport: Option<Transport>,
) -> Result<Vec<SearchResult>, SearchError> {
    let prov = new_search_provider(cfg, transport.as_ref())?;
    let limit = if limit <= 0 { 3 } else { limit };
    prov.search(ctx, query, limit).await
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

async fn web_search(prov: &Provider, ctx: &Ctx, input: &RawValue) -> Result<ToolResult, Error> {
    let r#in: SearchIn = decode(input)?;
    let query = r#in.query.trim();
    if query.is_empty() {
        return Ok(errorf("Error: query must not be empty"));
    }
    let limit = if r#in.limit <= 0 {
        5
    } else {
        r#in.limit.min(20)
    };
    let wall = prov.timeout().unwrap_or(Duration::from_secs(30));
    let (cctx, _cancel) = ctx.with_timeout(wall);
    let results = match prov.search(&cctx, query, limit).await {
        Ok(r) => r,
        Err(e) => {
            return Ok(errorf(format!(
                "Error searching web via {}: {}",
                prov.name(),
                e.0
            )));
        }
    };
    let out = SearchOut {
        backend: prov.name(),
        query,
        results: (!results.is_empty()).then_some(&results[..]),
    };
    let out = serde_json::to_string_pretty(&out).unwrap_or_default();
    Ok(text(truncate(&out, 50000)))
}

fn parse_ddgs(doc: &Document, limit: i64) -> Vec<SearchResult> {
    let mut hits: Vec<(String, String)> = Vec::new();
    let mut snippets: Vec<String> = Vec::new();
    fn walk(
        doc: &Document,
        id: NodeId,
        hits: &mut Vec<(String, String)>,
        snippets: &mut Vec<String>,
    ) {
        let n = doc.node(id);
        if n.node_type == NodeType::Element && n.data == b"a" && has_class(doc, id, "result__a") {
            hits.push((node_text(doc, id), unwrap_ddg_href(attr(doc, id, b"href"))));
        }
        if n.node_type == NodeType::Element && has_class(doc, id, "result__snippet") {
            snippets.push(node_text(doc, id));
        }
        let mut c = n.first_child;
        while let Some(cid) = c {
            walk(doc, cid, hits, snippets);
            c = doc.node(cid).next_sibling;
        }
    }
    walk(doc, doc.root(), &mut hits, &mut snippets);
    let mut out: Vec<SearchResult> = Vec::new();
    for (i, (title, href)) in hits.into_iter().enumerate() {
        if i64::try_from(out.len()).unwrap_or(i64::MAX) >= limit {
            break;
        }
        if href.is_empty() {
            continue;
        }
        let desc = snippets.get(i).cloned().unwrap_or_default();
        out.push(SearchResult {
            title: title.trim().to_owned(),
            url: href,
            description: desc.trim().to_owned(),
            position: i64::try_from(out.len()).unwrap_or(0) + 1,
        });
    }
    out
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

/// Normalizes a DeepSeek Anthropic-format base URL to its `/v1/messages` endpoint.
pub fn deepseek_messages_url(base: &str) -> String {
    let b = base.trim().trim_end_matches('/');
    if b.ends_with("/v1/messages") {
        b.to_owned()
    } else if b.ends_with("/v1") {
        format!("{b}/messages")
    } else {
        format!("{b}/v1/messages")
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Frame {
    r#type: String,
    content_block: FrameBlock,
    error: FrameError,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FrameBlock {
    r#type: String,
    content: Vec<FrameHit>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FrameHit {
    title: String,
    url: String,
    error_code: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FrameError {
    message: String,
}

fn parse_deepseek_stream(
    (data, read_err): (Vec<u8>, Option<String>),
    limit: i64,
) -> Result<Vec<SearchResult>, SearchError> {
    let mut out: Vec<SearchResult> = Vec::new();
    let mut tool_err = String::new();
    let mut seen = std::collections::HashSet::new();
    let too_long = data.len() >= MAX_FETCH_BYTES && !data.contains(&b'\n');
    let text = String::from_utf8_lossy(&data);
    let mut lines: Vec<&str> = text.split('\n').collect();
    if lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    if too_long {
        lines.clear();
    }
    for raw in lines {
        let line = raw.strip_suffix('\r').unwrap_or(raw).trim();
        let Some(payload) = line.strip_prefix("data:") else {
            continue;
        };
        let payload = payload.trim();
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        let Ok(frame) = serde_json::from_str::<Frame>(payload) else {
            continue;
        };
        if frame.r#type == "error" && !frame.error.message.is_empty() {
            return Err(format!("DeepSeek search stream error: {}", frame.error.message).into());
        }
        if frame.r#type != "content_block_start"
            || frame.content_block.r#type != "web_search_tool_result"
        {
            continue;
        }
        for hit in frame.content_block.content {
            if !hit.error_code.is_empty() {
                if tool_err.is_empty() {
                    tool_err = hit.error_code;
                }
                continue;
            }
            if hit.url.is_empty() || !seen.insert(hit.url.clone()) {
                continue;
            }
            let title = if hit.title.trim().is_empty() {
                host_of(&hit.url)
            } else {
                hit.title
            };
            out.push(SearchResult {
                title,
                url: hit.url,
                description: String::new(),
                position: i64::try_from(out.len()).unwrap_or(0) + 1,
            });
            if i64::try_from(out.len()).unwrap_or(i64::MAX) >= limit {
                return Ok(out);
            }
        }
    }
    if too_long {
        return Err("could not read DeepSeek search stream: line too long"
            .to_owned()
            .into());
    }
    if let Some(e) = read_err {
        return Err(format!("could not read DeepSeek search stream: {e}").into());
    }
    if out.is_empty() && !tool_err.is_empty() {
        return Err(format!("DeepSeek web search failed: {tool_err}").into());
    }
    Ok(out)
}

fn host_of(raw: &str) -> String {
    match Url::parse(raw) {
        Ok(u) if u.host_str().is_some() => u.host_str().unwrap_or(raw).to_owned(),
        _ => raw.to_owned(),
    }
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
    fn deepseek_urls_and_stream() {
        assert_eq!(
            deepseek_messages_url("https://x/anthropic/"),
            "https://x/anthropic/v1/messages"
        );
        assert_eq!(
            deepseek_messages_url("https://x/v1"),
            "https://x/v1/messages"
        );
        assert_eq!(
            deepseek_messages_url(" https://x/v1/messages "),
            "https://x/v1/messages"
        );
        let stream = b"data: {\"type\":\"content_block_start\",\"content_block\":{\"type\":\"web_search_tool_result\",\"content\":[{\"url\":\"https://a.example/x\",\"title\":\"\"},{\"type\":\"web_search_tool_result_error\",\"error_code\":\"max_uses_exceeded\"}]}}\n";
        let res = parse_deepseek_stream((stream.to_vec(), None), 5).expect("parses");
        assert_eq!(res[0].title, "a.example");
        let err = parse_deepseek_stream(
            (
                b"data: {\"type\":\"error\",\"error\":{\"message\":\"boom\"}}".to_vec(),
                None,
            ),
            5,
        );
        assert_eq!(err.unwrap_err().0, "DeepSeek search stream error: boom");
    }
}
