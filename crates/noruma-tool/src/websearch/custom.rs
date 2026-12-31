//! Search services of the operator's own: SearXNG, and any API that answers JSON.
//!
//! Error texts reach the model, so none of them names the address or a header value.

use std::time::Duration;

use noruma_llm::context::Ctx;
use reqwest::header::{
    ACCEPT, CONTENT_LENGTH, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, LOCATION,
    TRANSFER_ENCODING, USER_AGENT, WWW_AUTHENTICATE,
};
use reqwest::{Method, Request};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::{Origin, Url};

use super::{SearchError, SearchResult, collect, redact};
use crate::error::ToolError;
use crate::helpers::{cut_head, truncate};
use crate::http::{FetchClient, FetchResponse};
use crate::webfetch::MAX_FETCH_BYTES;

/// Time for one search, the retry included.
const WALL: Duration = Duration::from_secs(15);
const RETRY_DELAY: Duration = Duration::from_millis(300);
const MAX_REDIRECTS: usize = 3;
const MAX_TITLE_BYTES: usize = 300;
/// A longer address is left out with its result: cut it would lead elsewhere.
const MAX_URL_BYTES: usize = 2048;
const MAX_SNIPPET_BYTES: usize = 2000;
/// Of what the source itself says in an error.
const MAX_SAID_BYTES: usize = 300;
const MAX_SILENT_ENGINES: usize = 20;

const ACCESS_REFUSED: &str = "Cloudflare Access refused the service token: the policy of the application needs the action Service Auth and must include this token";
const ACCESS_WITHOUT_TOKEN: &str = "Cloudflare Access protects this address: add the headers CF-Access-Client-Id and CF-Access-Client-Secret";
const BROWSER_CHECK: &str = "Cloudflare asks for a browser check: turn the challenge off for this address in the security rules of the zone";
const JSON_OFF: &str = "JSON output is off: add json to search.formats in settings.yml";
const ELSEWHERE: &str = "the source redirects to another address, and the headers are not sent there: enter the final address";
const NOT_JSON: &str = "the answer is a web page, not JSON";
const READABLE_BY_PROXY: &str =
    "the proxy could read the headers: use an https:// address, or search without the proxy";

/// How a [`CustomSource`] is asked and how its answer is read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum CustomApi {
    /// `GET <address>/search?q=…&format=json`.
    Searxng(SearxngOptions),
    /// Any API that answers a JSON list.
    Json(JsonApi),
}

/// Parameters of each SearXNG search; an empty one is left to the instance.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SearxngOptions {
    /// Comma-separated, as are `engines`.
    pub categories: String,
    pub engines: String,
    pub language: String,
    pub safesearch: Option<SafeSearch>,
    pub time_range: Option<TimeRange>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SafeSearch {
    Off,
    Moderate,
    Strict,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TimeRange {
    Day,
    Week,
    Month,
    Year,
}

impl SafeSearch {
    fn param(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::Moderate => "1",
            Self::Strict => "2",
        }
    }
}

impl TimeRange {
    fn param(self) -> &'static str {
        match self {
            Self::Day => "day",
            Self::Week => "week",
            Self::Month => "month",
            Self::Year => "year",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum JsonMethod {
    #[default]
    Get,
    Post,
}

/// A generic search API. `{query}` and `{count}` in the address and the body are filled in for each
/// search. A path is written `data.items[0].name` or as a JSON pointer.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct JsonApi {
    pub method: JsonMethod,
    /// The JSON body of a POST.
    pub body: String,
    /// The list of results; empty = the answer itself is the list.
    pub results_path: String,
    /// These three are read inside one result.
    pub title_path: String,
    pub url_path: String,
    pub snippet_path: String,
}

/// A checked search service. Its headers go to its own origin only, and `Debug` hides their values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomSource {
    name: String,
    address: String,
    origin: Origin,
    headers: HeaderMap,
    api: CustomApi,
    paths: Paths,
}

/// JSON pointers into an answer.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Paths {
    results: String,
    title: String,
    url: String,
    snippet: String,
}

/// Why one request failed, and whether it may succeed a moment later.
struct Failure {
    text: String,
    passing: bool,
}

impl From<String> for Failure {
    fn from(text: String) -> Self {
        Self {
            text,
            passing: false,
        }
    }
}

impl From<&str> for Failure {
    fn from(text: &str) -> Self {
        text.to_owned().into()
    }
}

/// The scheme, host and port the headers of a source at `address` are sent to.
pub fn source_origin(address: &str) -> Result<Origin, SearchError> {
    Ok(parse_address(address)?.origin())
}

fn parse_address(address: &str) -> Result<Url, SearchError> {
    let invalid = |text: &str| SearchError(text.to_owned());
    let url = Url::parse(address.trim())
        .ok()
        .filter(|u| matches!(u.scheme(), "http" | "https"))
        .ok_or_else(|| invalid("the address must be a URL with http:// or https://"))?;
    if url.host_str().is_none_or(|h| h.contains(['{', '}'])) {
        return Err(invalid("the host of the address must be fixed"));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(invalid(
            "the address must not contain a user name or password: use a header",
        ));
    }
    if url.fragment().is_some() {
        return Err(invalid("the address must not contain a #fragment"));
    }
    Ok(url)
}

/// `data.items[0].name`, also with a leading `$`, as the JSON pointer `/data/items/0/name`.
fn pointer(path: &str) -> String {
    let path = path.trim();
    if path.starts_with('/') {
        return path.to_owned();
    }
    path.strip_prefix('$')
        .unwrap_or(path)
        .split(['.', '[', ']'])
        .map(|part| part.trim_matches(['\'', '"']))
        .filter(|part| !part.is_empty())
        .map(|part| format!("/{}", part.replace('~', "~0").replace('/', "~1")))
        .collect()
}

/// `{count}` first: a query that contains it is not touched.
fn fill(template: &str, query: &str, count: i64) -> String {
    template
        .replace("{count}", &count.to_string())
        .replace("{query}", query)
}

fn percent_encoded(query: &str) -> String {
    url::form_urlencoded::byte_serialize(query.as_bytes())
        .collect::<String>()
        .replace('+', "%20")
}

/// The body of `api` for one search, the query escaped for the JSON string it stands in.
fn body_of(api: &JsonApi, query: &str, count: i64) -> String {
    let quoted = Value::from(query).to_string();
    fill(&api.body, &quoted[1..quoted.len() - 1], count)
}

fn check_json_api(address: &str, api: &JsonApi) -> Result<(), &'static str> {
    let has_query = |text: &str| text.contains("{query}");
    match api.method {
        JsonMethod::Get if !has_query(address) => {
            return Err("the address must contain {query}");
        }
        JsonMethod::Post if !has_query(address) && !has_query(&api.body) => {
            return Err("the address or the body must contain {query}");
        }
        JsonMethod::Post
            if !api.body.trim().is_empty()
                && serde_json::from_str::<Value>(&body_of(api, "a \"b\"", 5)).is_err() =>
        {
            return Err("the body must be JSON once {query} and {count} are filled in");
        }
        JsonMethod::Get | JsonMethod::Post => {}
    }
    if pointer(&api.url_path).is_empty() {
        return Err("the path of the URL is missing");
    }
    Ok(())
}

fn header_map<'a>(
    headers: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Result<HeaderMap, SearchError> {
    let mut map = HeaderMap::new();
    for (name, value) in headers {
        let key = HeaderName::from_bytes(name.as_bytes())
            .ok()
            .filter(|k| k != CONTENT_LENGTH && k != TRANSFER_ENCODING)
            .ok_or_else(|| SearchError(format!("{name:?} cannot be used as a header name")))?;
        let mut value = HeaderValue::from_str(value).map_err(|_| {
            SearchError(format!(
                "the value of the header {name} has characters a header cannot carry"
            ))
        })?;
        value.set_sensitive(true);
        if map.insert(key, value).is_some() {
            return Err(SearchError(format!("the header {name} is there twice")));
        }
    }
    Ok(map)
}

impl CustomSource {
    /// Checks the parts of a source. `name` is what the model sees of it.
    pub fn new<'a>(
        name: &str,
        address: &str,
        headers: impl IntoIterator<Item = (&'a str, &'a str)>,
        api: CustomApi,
    ) -> Result<Self, SearchError> {
        let url = parse_address(address)?;
        let (address, paths) = match &api {
            CustomApi::Searxng(_) => {
                if url.query().is_some() {
                    return Err(SearchError(
                        "the address of SearXNG must not contain a query".to_owned(),
                    ));
                }
                let base = url.as_str().trim_end_matches('/');
                let base = base.strip_suffix("/search").unwrap_or(base);
                (
                    format!("{base}/search"),
                    Paths {
                        results: "/results".to_owned(),
                        title: "/title".to_owned(),
                        url: "/url".to_owned(),
                        snippet: "/content".to_owned(),
                    },
                )
            }
            CustomApi::Json(api) => {
                check_json_api(address, api).map_err(|e| SearchError(e.to_owned()))?;
                (
                    address.trim().to_owned(),
                    Paths {
                        results: pointer(&api.results_path),
                        title: pointer(&api.title_path),
                        url: pointer(&api.url_path),
                        snippet: pointer(&api.snippet_path),
                    },
                )
            }
        };
        Ok(Self {
            name: name.to_owned(),
            address,
            origin: url.origin(),
            headers: header_map(headers)?,
            api,
            paths,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Refuses headers for an `http://` address behind a proxy, which reads what it passes on. To an
    /// `https://` address it only opens a tunnel.
    pub fn check_proxy(&self, proxy: &str) -> Result<(), SearchError> {
        let is_clear = matches!(&self.origin, Origin::Tuple(scheme, ..) if scheme == "http");
        if is_clear && !self.headers.is_empty() && !proxy.trim().is_empty() {
            return Err(SearchError(READABLE_BY_PROXY.to_owned()));
        }
        Ok(())
    }

    pub(super) async fn search(
        &self,
        client: &FetchClient,
        ctx: &Ctx,
        query: &str,
        limit: i64,
    ) -> Result<Vec<SearchResult>, SearchError> {
        let (ctx, _cancel) = ctx.with_timeout(WALL);
        let mut answer = self.ask(client, &ctx, query, limit).await;
        if matches!(&answer, Err(failure) if failure.passing) {
            tokio::select! {
                () = tokio::time::sleep(RETRY_DELAY) => {
                    answer = self.ask(client, &ctx, query, limit).await;
                }
                () = ctx.done() => {}
            }
        }
        answer.map_err(|failure| SearchError(failure.text))
    }

    /// One request, along the redirects that stay on the origin.
    async fn ask(
        &self,
        client: &FetchClient,
        ctx: &Ctx,
        query: &str,
        limit: i64,
    ) -> Result<Vec<SearchResult>, Failure> {
        let mut request = self.request(query, limit)?;
        for _ in 0..=MAX_REDIRECTS {
            let mut next = request.try_clone().ok_or("the request cannot be sent")?;
            let mut response = client
                .execute(ctx, request)
                .await
                .map_err(|e| self.unreachable(ctx, &e))?;
            let Some(target) = self.redirect(&response, &next)? else {
                return self.read(ctx, &mut response, limit).await;
            };
            *next.url_mut() = target;
            request = next;
        }
        Err("the source redirects in a circle".into())
    }

    fn request(&self, query: &str, limit: i64) -> Result<Request, Failure> {
        let parse = |text: &str| Url::parse(text).map_err(|e| format!("invalid address: {e}"));
        let mut request = match &self.api {
            CustomApi::Searxng(options) => {
                let mut url = parse(&self.address)?;
                let given = [
                    ("categories", options.categories.trim()),
                    ("engines", options.engines.trim()),
                    ("language", options.language.trim()),
                    (
                        "safesearch",
                        options.safesearch.map_or("", SafeSearch::param),
                    ),
                    (
                        "time_range",
                        options.time_range.map_or("", TimeRange::param),
                    ),
                ];
                url.query_pairs_mut()
                    .append_pair("q", query)
                    .append_pair("format", "json")
                    .extend_pairs(given.iter().filter(|(_, value)| !value.is_empty()));
                Request::new(Method::GET, url)
            }
            CustomApi::Json(api) => {
                let url = parse(&fill(&self.address, &percent_encoded(query), limit))?;
                match api.method {
                    JsonMethod::Get => Request::new(Method::GET, url),
                    JsonMethod::Post => {
                        let mut request = Request::new(Method::POST, url);
                        *request.body_mut() = Some(body_of(api, query, limit).into());
                        request
                            .headers_mut()
                            .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
                        request
                    }
                }
            }
        };
        let headers = request.headers_mut();
        headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
        headers.insert(
            USER_AGENT,
            HeaderValue::from_static(concat!("noruma/", env!("CARGO_PKG_VERSION"))),
        );
        headers.extend(self.headers.clone());
        Ok(request)
    }

    /// Where `response` to `sent` redirects to, if it does. Another origin gets neither the headers
    /// nor a request.
    fn redirect(&self, response: &FetchResponse, sent: &Request) -> Result<Option<Url>, Failure> {
        let status = response.status_code;
        if !matches!(status, 301 | 302 | 303 | 307 | 308) {
            return Ok(None);
        }
        let target = response
            .header
            .get(LOCATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| sent.url().join(v).ok())
            .ok_or_else(|| format!("HTTP {status} without a place to go"))?;
        if is_access_login(&target) {
            return Err(self.access_error().into());
        }
        let keeps_body = matches!(status, 307 | 308) || sent.method() == Method::GET;
        if target.origin() != self.origin || !keeps_body {
            return Err(ELSEWHERE.into());
        }
        Ok(Some(target))
    }

    async fn read(
        &self,
        ctx: &Ctx,
        response: &mut FetchResponse,
        limit: i64,
    ) -> Result<Vec<SearchResult>, Failure> {
        let (body, error) = response.read_limited_ctx(ctx, MAX_FETCH_BYTES).await;
        if let Some(text) = self.refusal(response, &body) {
            return Err(Failure {
                text,
                passing: matches!(response.status_code, 502..=504),
            });
        }
        if let Some(e) = error {
            return Err(self.unreachable(ctx, &e));
        }
        if body.len() >= MAX_FETCH_BYTES {
            return Err(format!("the answer is larger than {} MiB", MAX_FETCH_BYTES >> 20).into());
        }
        let answer: Value = serde_json::from_slice(&body)
            .map_err(|e| format!("the answer cannot be read as JSON: {e}"))?;
        let Some(rows) = answer
            .pointer(&self.paths.results)
            .and_then(Value::as_array)
        else {
            return Err(format!("the answer has no list at {:?}", self.paths.results).into());
        };
        let field = |row: &Value, path: &str, max: usize| match path {
            "" => String::new(),
            path => row
                .pointer(path)
                .map(|value| text_of(value, max))
                .unwrap_or_default(),
        };
        let found = collect(
            rows.iter().map(|row| {
                let url = field(row, &self.paths.url, MAX_URL_BYTES + 1);
                (
                    field(row, &self.paths.title, MAX_TITLE_BYTES),
                    if url.len() > MAX_URL_BYTES {
                        String::new()
                    } else {
                        url
                    },
                    field(row, &self.paths.snippet, MAX_SNIPPET_BYTES),
                )
            }),
            limit,
            true,
        );
        if found.is_empty()
            && let Some(silent) = silent_engines(&answer)
        {
            let silent = self.said(&silent);
            return Err(format!("no results; engines that did not answer: {silent}").into());
        }
        Ok(found)
    }

    /// Why an answer holds no results to read, by its status, its headers and the look of its body.
    fn refusal(&self, response: &FetchResponse, body: &[u8]) -> Option<String> {
        let (status, header) = (response.status_code, &response.header);
        let is_page = is_web_page(header, body);
        if (200..300).contains(&status) && !is_page {
            return None;
        }
        if header.get("cf-mitigated").is_some_and(|v| v == "challenge") {
            return Some(BROWSER_CHECK.to_owned());
        }
        if matches!(status, 401 | 403) && is_from_access(header, body) {
            return Some(self.access_error().to_owned());
        }
        let is_searxng = matches!(self.api, CustomApi::Searxng(_));
        Some(match status {
            // Access need not say who it is; SearXNG and other Flask services do.
            401 | 403 if self.sends_access_token() && !is_from_flask(body) => {
                ACCESS_REFUSED.to_owned()
            }
            200..=299 | 403 if is_searxng => JSON_OFF.to_owned(),
            200..=299 => NOT_JSON.to_owned(),
            401 | 403 => {
                format!("the source refused the request (HTTP {status}): check its headers")
            }
            429 if is_searxng => {
                "too many requests (HTTP 429): the limiter of SearXNG has to let this address pass"
                    .to_owned()
            }
            _ => match error_of(body) {
                Some(said) => format!("HTTP {status}: {}", self.said(&said)),
                None => format!("HTTP {status}"),
            },
        })
    }

    /// Whether a service token goes along: in its two headers, or as JSON in the one header an
    /// application can be told to read.
    fn sends_access_token(&self) -> bool {
        self.headers.iter().any(|(name, value)| {
            name.as_str().starts_with("cf-access-client-")
                || contains(value.as_bytes(), "cf-access-client-id")
        })
    }

    /// What it means that Access answered.
    fn access_error(&self) -> &'static str {
        if self.sends_access_token() {
            ACCESS_REFUSED
        } else {
            ACCESS_WITHOUT_TOKEN
        }
    }

    /// Words of the other side for an error text, short and without what the headers hold: a server
    /// may repeat the credential it refused.
    fn said(&self, text: &str) -> String {
        let values = self.headers.values().filter_map(|v| v.to_str().ok());
        // Cut last, else a part of a value could be left at the cut.
        truncate(&redact(text, values), MAX_SAID_BYTES)
    }

    /// A transport error without the address, which the client puts in front and TLS errors repeat.
    fn unreachable(&self, ctx: &Ctx, error: &ToolError) -> Failure {
        if ctx.err().is_some() {
            return "no answer in time".into();
        }
        let text = error.to_string();
        let cause = match text.split_once("for url (") {
            Some((_, rest)) => rest.split_once("): ").map_or("", |(_, cause)| cause),
            None => &text,
        };
        let cause = match &self.origin {
            Origin::Tuple(_, host, _) => cause.replace(&host.to_string(), "the host"),
            Origin::Opaque(_) => cause.to_owned(),
        };
        Failure {
            text: format!("the source cannot be reached: {}", self.said(&cause)),
            passing: true,
        }
    }
}

/// The login page Access sends a request without a valid token to.
fn is_access_login(url: &Url) -> bool {
    url.host_str()
        .is_some_and(|h| h == "cloudflareaccess.com" || h.ends_with(".cloudflareaccess.com"))
        || url.path().starts_with("/cdn-cgi/access/")
}

fn contains(body: &[u8], text: &str) -> bool {
    body.windows(text.len())
        .any(|w| w.eq_ignore_ascii_case(text.as_bytes()))
}

fn is_from_access(header: &HeaderMap, body: &[u8]) -> bool {
    header.contains_key("cf-access-aud")
        || header.contains_key("cf-access-domain")
        || header
            .get_all(WWW_AUTHENTICATE)
            .iter()
            .any(|v| contains(v.as_bytes(), "cloudflare-access"))
        || contains(body, "cloudflare access")
        || contains(body, "cloudflareaccess.com")
}

/// The text Flask, and so SearXNG, sends with `abort(403)`.
fn is_from_flask(body: &[u8]) -> bool {
    contains(body, "the permission to access the requested resource")
}

fn is_web_page(header: &HeaderMap, body: &[u8]) -> bool {
    header
        .get(CONTENT_TYPE)
        .is_some_and(|v| v.as_bytes().starts_with(b"text/html"))
        || body.trim_ascii_start().starts_with(b"<")
}

/// The `error` or `message` of a JSON error answer.
fn error_of(body: &[u8]) -> Option<String> {
    let answer: Value = serde_json::from_slice(body).ok()?;
    ["/error/message", "/error", "/message", "/detail"]
        .iter()
        .find_map(|path| answer.pointer(path)?.as_str())
        .map(str::to_owned)
}

/// The engines a SearXNG answer lists as `["google", "Suspended: CAPTCHA"]`.
fn silent_engines(answer: &Value) -> Option<String> {
    let engines = answer.get("unresponsive_engines")?.as_array()?;
    let names: Vec<String> = engines
        .iter()
        .filter_map(|e| Some(format!("{} ({})", e.get(0)?.as_str()?, e.get(1)?.as_str()?)))
        .take(MAX_SILENT_ENGINES)
        .collect();
    (!names.is_empty()).then(|| names.join(", "))
}

/// A value as text of at most `max` bytes; the texts of a list are joined.
fn text_of(value: &Value, max: usize) -> String {
    fn add(out: &mut String, value: &Value, max: usize) {
        let number;
        let text = match value {
            Value::String(text) => text.trim(),
            Value::Number(n) => {
                number = n.to_string();
                &number
            }
            Value::Array(parts) => {
                for part in parts {
                    if out.len() >= max {
                        break;
                    }
                    add(out, part, max);
                }
                return;
            }
            Value::Null | Value::Bool(_) | Value::Object(_) => return,
        };
        if text.is_empty() {
            return;
        }
        if !out.is_empty() {
            out.push_str(" … ");
        }
        out.push_str(cut_head(text, max.saturating_sub(out.len())));
    }
    let mut out = String::new();
    add(&mut out, value, max);
    out
}

#[cfg(test)]
mod tests;
