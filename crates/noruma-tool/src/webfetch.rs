//! WebFetch tool: fetches an HTTP(S) URL via reqwest, parses HTML into compact Markdown, and
//! optionally appends a RECON section when `extract=true`.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use encoding_rs::Encoding;
use http::StatusCode;
use noruma_llm::context::Ctx;
use noruma_permission::Decision;
use noruma_permission::rules;
use regex::Regex;
use reqwest::Method;
use serde::Deserialize;
use serde_json::value::RawValue;
use url::Url;

use crate::error::{Result, ToolError};
use crate::helpers::truncate;
use crate::html::{self, Document, NodeId, NodeType};
use crate::http::{CheckRedirect, FetchClient, Transport, redirect_policy};
use crate::input::{decode, decode_lenient};
use crate::schema::{Value, any_strings, map, prop, s};
use crate::sys;
use crate::tool::{Spec, Tool, ToolResult, build, error_result, run_fn, text};

/// Network configuration for the WebFetch tool.
#[derive(Clone, Default)]
pub struct WebFetchConfig {
    /// Explicit HTTP(S) proxy URL; empty uses system/env proxy.
    pub proxy: String,
    /// PEM CA certificate file trusted in addition to system roots; ignored with `insecure_tls`.
    pub ca_cert: String,
    /// Skip TLS certificate verification.
    pub insecure_tls: bool,
    /// Redirect policy callback, applied to both primary and direct retry clients.
    pub check_redirect: Option<CheckRedirect>,
    /// Custom DNS resolver, applied to both primary and direct retry clients.
    pub resolver: Option<Arc<dyn reqwest::dns::Resolve>>,
    /// Disable direct (no-proxy) retry after a proxy-caused failure.
    pub disable_direct_retry: bool,
}

pub(crate) const MAX_FETCH_BYTES: usize = 2 << 20;

/// Browser profile headers presented to fetched pages.
const BROWSER_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36";
const BROWSER_ACCEPT: &str = "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7";
const BROWSER_ACCEPT_LANGUAGE: &str = "en-US,en;q=0.9";
const BROWSER_SEC_CH_UA: &str =
    "\"Google Chrome\";v=\"159\", \"Not/A)Brand\";v=\"8\", \"Chromium\";v=\"159\"";

/// Builds the WebFetch tool.
#[must_use]
pub fn web_fetch_tool(cfg: &WebFetchConfig) -> Tool {
    web_fetch_tool_with(cfg, None)
}

/// Builds the WebFetch tool with an optional custom [`Transport`] test seam.
#[must_use]
pub fn web_fetch_tool_with(cfg: &WebFetchConfig, transport: Option<&Transport>) -> Tool {
    let client = new_fetch_client(cfg, transport, false);
    let direct = new_direct_client(cfg, transport);
    let reject_ip_literals = cfg.resolver.is_some();
    build(Spec {
        name: "WebFetch".into(),
        description: "Fetches an HTTP(S) HTML page, documentation page, or API response and returns it as Markdown. Do not use this tool for static assets, including JavaScript, CSS, source maps, images, fonts, audio, or video—even if their URLs are found in a fetched page or explicitly requested. Fetch the owning page instead. Set `extract=true` to list comments, scripts, stylesheets, endpoints, forms, links, and meta tags. Listed asset URLs are for inspection only and must not be fetched. Large responses may be truncated. This makes an external network request.".into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "url",
                        prop("string", "The absolute http(s) URL to fetch. JS/CSS/static-asset suffix URLs are not allowed."),
                    ),
                    (
                        "extract",
                        prop(
                            "boolean",
                            "When true, append a RECON section preserving HTML comments, <script src>, inline-script endpoints, forms/inputs (including hidden), links and meta tags. Default false.",
                        ),
                    ),
                ])),
            ),
            ("required", any_strings(&["url"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: Some(Arc::new(|_, input: &RawValue, _| {
            let r#in: UrlIn = decode_lenient(input);
            Decision::ask(format!("fetch external URL: {}", r#in.url))
        })),
        run: run_fn(move |ctx, input, _| {
            let (client, direct) = (client.clone(), direct.clone());
            Box::pin(async move {
                web_fetch(&client, direct.as_ref(), reject_ip_literals, ctx, input).await
            })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct UrlIn {
    url: String,
}

/// A redirect policy holding every hop to the session's WebFetch permission rules, which are
/// otherwise judged for the first URL only (see [`rules::covers_redirect`]), and then to `then`.
#[must_use]
pub fn redirect_within_rules(
    allowed: Vec<String>,
    disallowed: Vec<String>,
    then: Option<CheckRedirect>,
) -> CheckRedirect {
    Arc::new(move |next: &Url, previous: &[Url]| {
        let first = previous.first().unwrap_or(next);
        if !rules::covers_redirect(&allowed, &disallowed, first.as_str(), next.as_str()) {
            return Err(ToolError::Http(format!(
                "the permission rules do not cover the redirect to {next}"
            )));
        }
        match &then {
            Some(check) => check(next, previous),
            None => Ok(()),
        }
    })
}

fn failing_client(reason: String) -> FetchClient {
    let reason = Arc::new(reason);
    FetchClient::from_transport(Arc::new(move |_| {
        let msg = (*reason).clone();
        Box::pin(async move { Err(ToolError::Http(msg)) })
    }))
}

fn is_ip_literal(u: &Url) -> bool {
    matches!(u.host(), Some(url::Host::Ipv4(_) | url::Host::Ipv6(_)))
}

pub(crate) fn new_fetch_client(
    cfg: &WebFetchConfig,
    transport: Option<&Transport>,
    force_no_proxy: bool,
) -> FetchClient {
    // When a custom DNS resolver enforces egress/SSRF policy, reqwest bypasses it for IP
    // literals; reject IP-literal redirect targets here (and initial URLs in `web_fetch`).
    let check_redirect: Option<CheckRedirect> = if cfg.resolver.is_some() {
        let inner = cfg.check_redirect.clone();
        Some(Arc::new(move |next: &Url, prev: &[Url]| {
            if is_ip_literal(next) {
                return Err(ToolError::Http(
                    "IP literal URLs are not allowed with a custom DNS resolver".to_owned(),
                ));
            }
            if let Some(f) = &inner {
                f(next, prev)?;
            }
            Ok(())
        }))
    } else {
        cfg.check_redirect.clone()
    };
    fetch_client(
        cfg,
        transport,
        force_no_proxy,
        redirect_policy(check_redirect),
    )
}

/// [`new_fetch_client`] with a redirect policy of its own instead of the one of `cfg`.
pub(crate) fn fetch_client(
    cfg: &WebFetchConfig,
    transport: Option<&Transport>,
    force_no_proxy: bool,
    redirects: reqwest::redirect::Policy,
) -> FetchClient {
    if let Some(t) = transport {
        return FetchClient::from_transport(Arc::clone(t));
    }
    let mut builder = reqwest::Client::builder()
        .redirect(redirects)
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(30))
        .pool_max_idle_per_host(0);

    if force_no_proxy {
        builder = builder.no_proxy();
    } else if !cfg.proxy.is_empty() {
        builder = builder.no_proxy();
        match reqwest::Proxy::all(&cfg.proxy) {
            Ok(p) => builder = builder.proxy(p),
            // Without the URL: it may hold credentials, and the model reads this.
            Err(e) => return failing_client(format!("invalid proxy URL: {e}")),
        }
    }

    if cfg.insecure_tls {
        builder = builder.danger_accept_invalid_certs(true);
    } else if !cfg.ca_cert.is_empty() {
        let pem = match sys::read_file(Path::new(&cfg.ca_cert)) {
            Ok(b) => b,
            Err(e) => {
                return failing_client(format!("cannot read CA cert {:?}: {e}", cfg.ca_cert));
            }
        };
        let cert = match reqwest::Certificate::from_pem(&pem) {
            Ok(c) => c,
            Err(e) => {
                return failing_client(format!("invalid CA cert {:?}: {e}", cfg.ca_cert));
            }
        };
        builder = builder.add_root_certificate(cert);
    }

    if let Some(resolver) = &cfg.resolver {
        builder = builder.dns_resolver(Arc::clone(resolver));
    }

    match builder.build() {
        Ok(client) => FetchClient::new(client),
        Err(e) => failing_client(format!("cannot build HTTP client: {e}")),
    }
}

fn new_direct_client(cfg: &WebFetchConfig, transport: Option<&Transport>) -> Option<FetchClient> {
    if cfg.proxy.is_empty() || cfg.disable_direct_retry {
        return None;
    }
    let direct = WebFetchConfig {
        insecure_tls: cfg.insecure_tls,
        check_redirect: cfg.check_redirect.clone(),
        resolver: cfg.resolver.clone(),
        ..WebFetchConfig::default()
    };
    Some(new_fetch_client(&direct, transport, true))
}

/// Returns true if `err` looks like a proxy-caused failure worth retrying directly.
pub fn proxy_likely_err(err: &str) -> bool {
    let s = err.to_lowercase();
    if [
        "no such host",
        "context canceled",
        "context deadline",
        "timeout",
    ]
    .iter()
    .any(|n| s.contains(n))
    {
        return false;
    }
    [
        "eof",
        "connection reset",
        "connection refused",
        "proxyconnect",
        "broken pipe",
        "forcibly closed",
        "malformed",
        "http2",
        "http/2",
        "tls:",
        "protocol error",
    ]
    .iter()
    .any(|p| s.contains(p))
}

const STATIC_ASSET_EXTS: [&str; 25] = [
    ".js", ".mjs", ".cjs", ".css", ".map", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp",
    ".avif", ".ico", ".bmp", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".wasm", ".mp4", ".webm",
    ".mp3", ".wav", ".ogg",
];

/// Returns the static-asset extension (with dot) if the URL's last path segment is one.
pub fn static_asset_ext(raw_url: &str) -> String {
    let path = match Url::parse(raw_url) {
        Ok(u) => u.path().to_owned(),
        Err(_) => raw_url.to_owned(),
    };
    let seg = path.rsplit('/').next().unwrap_or(&path);
    let Some(dot) = seg.rfind('.') else {
        return String::new();
    };
    let ext = seg[dot..].to_lowercase();
    if STATIC_ASSET_EXTS.contains(&ext.as_str()) {
        return ext;
    }
    String::new()
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FetchIn {
    url: String,
    extract: bool,
}

async fn web_fetch(
    client: &FetchClient,
    direct: Option<&FetchClient>,
    reject_ip_literals: bool,
    ctx: &Ctx,
    input: &RawValue,
) -> Result<ToolResult> {
    let r#in: FetchIn = decode(input)?;
    if !r#in.url.starts_with("http://") && !r#in.url.starts_with("https://") {
        return Ok(error_result(
            "Error: url must start with http:// or https://",
        ));
    }
    let ext = static_asset_ext(&r#in.url);
    if !ext.is_empty() {
        return Ok(error_result(format!(
            "Error: WebFetch does not fetch static assets ({ext} file). It reads HTML pages, documentation, and API responses — not linked resources like scripts, styles, images, or fonts. Fetch the page that references this asset instead."
        )));
    }
    let (cctx, _cancel) = ctx.with_timeout(Duration::from_secs(30));
    let new_req = || -> std::result::Result<reqwest::Request, String> {
        let u = Url::parse(&r#in.url).map_err(|e| e.to_string())?;
        if reject_ip_literals && is_ip_literal(&u) {
            return Err("IP literal URLs are not allowed with a custom DNS resolver".to_owned());
        }
        let is_https = u.scheme() == "https";
        let mut req = reqwest::Request::new(Method::GET, u);
        let headers = req.headers_mut();
        headers.insert(
            reqwest::header::USER_AGENT,
            reqwest::header::HeaderValue::from_static(BROWSER_USER_AGENT),
        );
        for (name, value) in [
            (reqwest::header::ACCEPT, BROWSER_ACCEPT),
            (reqwest::header::ACCEPT_LANGUAGE, BROWSER_ACCEPT_LANGUAGE),
        ] {
            if !headers.contains_key(&name) {
                headers.insert(name, reqwest::header::HeaderValue::from_static(value));
            }
        }
        if is_https {
            for (name, value) in [
                (
                    reqwest::header::HeaderName::from_static("sec-ch-ua"),
                    BROWSER_SEC_CH_UA,
                ),
                (
                    reqwest::header::HeaderName::from_static("sec-ch-ua-mobile"),
                    "?0",
                ),
                (
                    reqwest::header::HeaderName::from_static("sec-ch-ua-platform"),
                    "\"Windows\"",
                ),
            ] {
                if !headers.contains_key(&name) {
                    headers.insert(name, reqwest::header::HeaderValue::from_static(value));
                }
            }
        }
        Ok(req)
    };
    let req = match new_req() {
        Ok(r) => r,
        Err(e) => return Ok(error_result(format!("Error: {e}"))),
    };
    let mut resp = client.execute(&cctx, req).await;
    if let (Err(e), Some(direct)) = (&resp, direct)
        && proxy_likely_err(&e.to_string())
        && let Ok(r2) = new_req()
    {
        resp = direct.execute(&cctx, r2).await;
    }
    let mut resp = match resp {
        Ok(r) => r,
        Err(e) => return Ok(error_result(format!("Error fetching URL: {e}"))),
    };
    let (body, read_err) = resp.read_limited_ctx(&cctx, MAX_FETCH_BYTES).await;
    if cctx.err().is_some() {
        let msg = read_err
            .map(|e| e.to_string())
            .or_else(|| cctx.err().map(|e| e.to_string()))
            .unwrap_or_else(|| "context canceled".to_owned());
        return Ok(error_result(format!("Error fetching URL: {msg}")));
    }
    if body.is_empty()
        && let Some(e) = &read_err
    {
        return Ok(error_result(format!("Error fetching URL: {e}")));
    }
    let code = resp.status_code;
    let reason = StatusCode::from_u16(code)
        .ok()
        .and_then(|s| s.canonical_reason())
        .unwrap_or("");
    let mut header = format!("[{code} {reason}] {}\n", r#in.url);
    if let Some(sv) = resp.header.get("server").and_then(|v| v.to_str().ok())
        && !sv.is_empty()
    {
        let _ = writeln!(header, "Server: {sv}");
    }
    if let Some(xp) = resp
        .header
        .get("x-powered-by")
        .and_then(|v| v.to_str().ok())
        && !xp.is_empty()
    {
        let _ = writeln!(header, "X-Powered-By: {xp}");
    }
    let ct = resp
        .header
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let cut = read_err.is_some() || body.len() >= MAX_FETCH_BYTES;
    if let Some(e) = &read_err {
        let _ = writeln!(
            header,
            "Incomplete body: only {} bytes arrived ({e})",
            body.len()
        );
    } else if cut {
        let _ = writeln!(
            header,
            "Incomplete body: only its first {} MiB were read",
            MAX_FETCH_BYTES >> 20
        );
    }
    let page = decode_body(&body, ct, cut);
    let out = if is_binary_dump(&page, ct) {
        format!(
            "[binary content not shown: {ct}, {} bytes; download it with a shell command to inspect it]",
            body.len()
        )
    } else if is_html(ct) {
        match html::parse(page.as_bytes()) {
            Err(_) => page,
            Ok(doc) => {
                let mut out = html_to_markdown(&doc);
                if r#in.extract {
                    let recon = extract_recon(&doc);
                    if !recon.is_empty() {
                        out.push_str("\n\n");
                        out.push_str(&recon);
                    }
                }
                out
            }
        }
    } else {
        page
    };
    header.push_str(out.trim());
    Ok(text(truncate(&header, 50000)))
}

fn is_html(content_type: &str) -> bool {
    content_type.to_ascii_lowercase().contains("html")
}

/// The encoding a response declares: a byte order mark, then the `Content-Type` header, then a
/// `<meta>` in the first 1,024 bytes of an HTML page. A label nobody knows declares nothing.
fn declared_encoding(body: &[u8], content_type: &str) -> Option<&'static Encoding> {
    static CHARSET: LazyLock<regex::bytes::Regex> = LazyLock::new(|| {
        regex::bytes::Regex::new(r#"(?i-u)charset\s*=\s*["']?\s*([a-z0-9_:.+-]+)"#)
            .expect("fixed pattern compiles")
    });
    static META: LazyLock<regex::bytes::Regex> = LazyLock::new(|| {
        regex::bytes::Regex::new(r#"(?i-u)<meta\s[^>]*?charset\s*=\s*["']?\s*([a-z0-9_:.+-]+)"#)
            .expect("fixed pattern compiles")
    });
    let labeled = |re: &regex::bytes::Regex, text: &[u8]| {
        re.captures_iter(text)
            .find_map(|c| Encoding::for_label(&c[1]))
            // Decodes any input to a single U+FFFD.
            .filter(|&e| e != encoding_rs::REPLACEMENT)
    };
    if let Some((enc, _)) = Encoding::for_bom(body) {
        return Some(enc);
    }
    if let Some(enc) = labeled(&CHARSET, content_type.as_bytes()) {
        return Some(enc);
    }
    if !is_html(content_type) {
        return None;
    }
    // A `<meta>` readable as ASCII disproves UTF-16.
    labeled(&META, &body[..body.len().min(1024)])
        .filter(|&e| e != encoding_rs::UTF_16LE && e != encoding_rs::UTF_16BE)
}

/// Decodes `body` to UTF-8, which it is taken for when it declares nothing else. The last
/// character of a `cut` body may be incomplete; it is dropped.
fn decode_body(body: &[u8], content_type: &str, cut: bool) -> String {
    let encoding = declared_encoding(body, content_type).unwrap_or(encoding_rs::UTF_8);
    let mut decoder = encoding.new_decoder_with_bom_removal();
    let capacity = decoder.max_utf8_buffer_length(body.len()).unwrap_or(0);
    let mut out = String::with_capacity(capacity);
    let _ = decoder.decode_to_string(body, &mut out, !cut);
    out
}

/// Whether `text`, decoded from a body of a type that is no text by itself, is only noise: tens of
/// kilobytes of U+FFFD. Text served under such a type (a backup, an environment dump with its
/// NULs) is not.
fn is_binary_dump(text: &str, content_type: &str) -> bool {
    let ct = content_type.to_ascii_lowercase();
    let essence = ct.split(';').next().unwrap_or("").trim();
    let media = ["image/", "audio/", "video/", "font/"]
        .iter()
        .any(|t| essence.starts_with(t));
    let archive = matches!(
        essence,
        "application/pdf" | "application/octet-stream" | "application/zip" | "application/gzip"
    );
    if !media && !archive {
        return false;
    }
    let is_noise = |c: &char| {
        *c == '\u{fffd}' || (c.is_control() && !c.is_whitespace() && !matches!(c, '\0' | '\x1b'))
    };
    let sample = || text.chars().take(8000);
    sample().filter(is_noise).count() * 5 > sample().count()
}

static RE_WS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[ \t]+").expect("fixed pattern compiles"));
static RE_LINE_TRIM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r" *\n *").expect("fixed pattern compiles"));
static RE_BLANK_LINES: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\n{2,}").expect("fixed pattern compiles"));
static RE_ENDPOINT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"["'`](https?://[^"'`\s]+|/[A-Za-z0-9._~$&'()*+,;=:@%/?#\[\]-]{2,})["'`]"#)
        .expect("fixed pattern compiles")
});

fn skip_markdown(tag: &[u8]) -> bool {
    matches!(
        tag,
        b"script" | b"style" | b"noscript" | b"svg" | b"template"
    )
}

pub(crate) fn html_to_markdown(doc: &Document) -> String {
    let mut b = String::new();
    render_node(&mut b, doc, doc.root());
    let s = RE_WS.replace_all(&b, " ");
    let s = RE_LINE_TRIM.replace_all(&s, "\n");
    let s = RE_BLANK_LINES.replace_all(&s, "\n");
    s.trim().to_owned()
}

fn render_node(b: &mut String, doc: &Document, id: NodeId) {
    let n = doc.node(id);
    match n.node_type {
        NodeType::Text => {
            for ch in String::from_utf8_lossy(&n.data).chars() {
                b.push(if ch == '\n' { ' ' } else { ch });
            }
            return;
        }
        NodeType::Element => {
            if skip_markdown(&n.data) {
                return;
            }
        }
        NodeType::Document => {}
        _ => return,
    }
    let tag: &[u8] = if n.node_type == NodeType::Element {
        &n.data
    } else {
        b""
    };
    match tag {
        b"h1" | b"h2" | b"h3" | b"h4" | b"h5" | b"h6" => {
            b.push_str("\n\n");
            for _ in 0..usize::from(tag[1] - b'0') {
                b.push('#');
            }
            b.push(' ');
            render_children(b, doc, id);
            b.push_str("\n\n");
        }
        b"title" => {
            b.push_str("\n\n# ");
            render_children(b, doc, id);
            b.push_str("\n\n");
        }
        b"p" | b"div" | b"section" | b"article" | b"header" | b"footer" | b"main" | b"ul"
        | b"ol" | b"table" | b"tr" | b"blockquote" => {
            b.push_str("\n\n");
            render_children(b, doc, id);
            b.push_str("\n\n");
        }
        b"br" => b.push('\n'),
        b"hr" => b.push_str("\n\n---\n\n"),
        b"li" => {
            b.push_str("\n- ");
            render_children(b, doc, id);
        }
        b"a" => {
            let mut inner = String::new();
            render_children(&mut inner, doc, id);
            let text = inner.trim();
            let href = String::from_utf8_lossy(attr(doc, id, b"href"));
            if !href.is_empty() && !text.is_empty() {
                b.push('[');
                b.push_str(text);
                b.push_str("](");
                b.push_str(&href);
                b.push(')');
            } else {
                b.push_str(text);
            }
        }
        b"img" => {
            let src = String::from_utf8_lossy(attr(doc, id, b"src"));
            if !src.is_empty() {
                b.push_str("![");
                b.push_str(&String::from_utf8_lossy(attr(doc, id, b"alt")));
                b.push_str("](");
                b.push_str(&src);
                b.push(')');
            }
        }
        b"strong" | b"b" => {
            b.push_str("**");
            render_children(b, doc, id);
            b.push_str("**");
        }
        b"em" | b"i" => {
            b.push('*');
            render_children(b, doc, id);
            b.push('*');
        }
        b"code" => {
            b.push('`');
            render_children(b, doc, id);
            b.push('`');
        }
        b"pre" => {
            let mut inner = Vec::new();
            text_only(&mut inner, doc, id);
            b.push_str("\n\n```\n");
            b.push_str(String::from_utf8_lossy(&inner).trim());
            b.push_str("\n```\n\n");
        }
        _ => render_children(b, doc, id),
    }
}

fn children(doc: &Document, id: NodeId) -> impl Iterator<Item = NodeId> + '_ {
    std::iter::successors(doc.node(id).first_child, move |&c| doc.node(c).next_sibling)
}

fn render_children(b: &mut String, doc: &Document, id: NodeId) {
    for c in children(doc, id) {
        render_node(b, doc, c);
    }
}

pub(crate) fn extract_recon(doc: &Document) -> String {
    let mut r = Recon::default();
    r.walk(doc, doc.root());
    let mut b = String::from("=== RECON ===");
    recon_section(&mut b, "COMMENTS", &r.comments);
    recon_section(&mut b, "SCRIPTS (src)", &dedup(r.script_srcs));
    recon_section(&mut b, "INLINE ENDPOINTS", &dedup(r.inline_endpoints));
    recon_section(&mut b, "FORMS", &r.forms);
    recon_section(&mut b, "META", &r.metas);
    recon_section(&mut b, "LINKS", &cap_slice(r.links, 100));
    if b.len() == "=== RECON ===".len() {
        return String::new();
    }
    b
}

#[derive(Default)]
struct Recon {
    comments: Vec<String>,
    script_srcs: Vec<String>,
    inline_endpoints: Vec<String>,
    forms: Vec<String>,
    metas: Vec<String>,
    links: Vec<String>,
    seen_link: HashSet<String>,
}

impl Recon {
    fn walk(&mut self, doc: &Document, id: NodeId) {
        let n = doc.node(id);
        match n.node_type {
            NodeType::Comment => {
                let c = one_line(&String::from_utf8_lossy(&n.data), 300);
                if !c.is_empty() {
                    self.comments.push(c);
                }
            }
            NodeType::Element => match n.data.as_slice() {
                b"script" => {
                    let src = attr(doc, id, b"src");
                    if src.is_empty() {
                        let mut body = Vec::new();
                        text_only(&mut body, doc, id);
                        let body_s = String::from_utf8_lossy(&body);
                        for cap in RE_ENDPOINT.captures_iter(&body_s).take(40) {
                            if let Some(m) = cap.get(1) {
                                self.inline_endpoints.push(m.as_str().to_owned());
                            }
                        }
                    } else {
                        self.script_srcs
                            .push(String::from_utf8_lossy(src).into_owned());
                    }
                }
                b"form" => self.forms.push(describe_form(doc, id)),
                b"meta" => {
                    let mut name = attr(doc, id, b"name");
                    if name.is_empty() {
                        name = attr(doc, id, b"property");
                    }
                    let content = attr(doc, id, b"content");
                    if !name.is_empty() && !content.is_empty() {
                        let m = format!(
                            "{}={}",
                            String::from_utf8_lossy(name),
                            one_line(&String::from_utf8_lossy(content), 120)
                        );
                        self.metas.push(m);
                    }
                }
                b"a" | b"link" => {
                    let h = String::from_utf8_lossy(attr(doc, id, b"href")).into_owned();
                    if !h.is_empty() && self.seen_link.insert(h.clone()) {
                        self.links.push(h);
                    }
                }
                _ => {}
            },
            _ => {}
        }
        for c in children(doc, id) {
            self.walk(doc, c);
        }
    }
}

fn describe_form(doc: &Document, form: NodeId) -> String {
    let mut method = String::from_utf8_lossy(attr(doc, form, b"method")).to_uppercase();
    if method.is_empty() {
        method = "GET".to_owned();
    }
    let mut inputs: Vec<String> = Vec::new();
    fn walk(doc: &Document, id: NodeId, inputs: &mut Vec<String>) {
        let n = doc.node(id);
        if n.node_type == NodeType::Element
            && matches!(n.data.as_slice(), b"input" | b"textarea" | b"select")
        {
            let mut typ = attr(doc, id, b"type");
            if typ.is_empty() {
                typ = &n.data;
            }
            let mut desc = format!(
                "{}({}",
                String::from_utf8_lossy(attr(doc, id, b"name")),
                String::from_utf8_lossy(typ)
            );
            if typ == b"hidden" {
                let v = attr(doc, id, b"value");
                if !v.is_empty() {
                    desc.push('=');
                    desc.push_str(&one_line(&String::from_utf8_lossy(v), 60));
                }
            }
            desc.push(')');
            inputs.push(desc);
        }
        for c in children(doc, id) {
            walk(doc, c, inputs);
        }
    }
    walk(doc, form, &mut inputs);
    format!(
        "{method} {} → {}",
        String::from_utf8_lossy(attr(doc, form, b"action")),
        inputs.join(" ")
    )
}

pub(crate) fn attr<'d>(doc: &'d Document, id: NodeId, key: &[u8]) -> &'d [u8] {
    doc.node(id)
        .attr
        .iter()
        .find(|a| a.key == key)
        .map_or(&[][..], |a| &a.val)
}

pub(crate) fn text_only(b: &mut Vec<u8>, doc: &Document, id: NodeId) {
    let n = doc.node(id);
    if n.node_type == NodeType::Text {
        b.extend_from_slice(&n.data);
        return;
    }
    for c in children(doc, id) {
        text_only(b, doc, c);
    }
}

fn one_line(s: &str, max: usize) -> String {
    let collapsed: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.len() > max {
        let cut = collapsed.floor_char_boundary(max);
        let mut out = collapsed[..cut].to_owned();
        out.push('…');
        return out;
    }
    collapsed
}

fn recon_section(b: &mut String, title: &str, items: &[String]) {
    if items.is_empty() {
        return;
    }
    let _ = writeln!(b, "\n\n## {title}");
    for it in items {
        b.push_str("- ");
        b.push_str(it);
        b.push('\n');
    }
}

fn dedup(items: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    items
        .into_iter()
        .filter(|s| !s.is_empty() && seen.insert(s.clone()))
        .collect()
}

fn cap_slice(mut items: Vec<String>, n: usize) -> Vec<String> {
    if items.len() <= n {
        return items;
    }
    let more = items.len() - n;
    items.truncate(n);
    items.push(format!("… ({more} more)"));
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proxy_errors() {
        for s in [
            r#"Get "https://x/": EOF"#,
            "proxyconnect tcp: dial tcp 127.0.0.1:8788: connect: connection refused",
            "read tcp: connection reset by peer",
            "http2: server sent GOAWAY",
            "remote error: tls: handshake failure",
            "malformed HTTP response",
        ] {
            assert!(proxy_likely_err(s), "{s}");
        }
        for s in [
            "dial tcp: lookup nope.invalid: no such host",
            "context deadline exceeded",
            "context canceled",
            "net/http: request canceled (Client.Timeout exceeded while awaiting headers)",
        ] {
            assert!(!proxy_likely_err(s), "{s}");
        }
    }

    async fn capture_request_headers(url: &str) -> reqwest::header::HeaderMap {
        let seen = Arc::new(std::sync::Mutex::new(reqwest::header::HeaderMap::new()));
        let capture = Arc::clone(&seen);
        let transport: Transport = Arc::new(move |req| {
            *capture.lock().unwrap() = req.headers().clone();
            let mut header = http::HeaderMap::new();
            header.insert("content-type", http::HeaderValue::from_static("text/plain"));
            let resp = crate::http::FetchResponse::from_bytes(200, header, b"ok".to_vec(), None);
            Box::pin(async move { Ok(resp) })
        });
        let tool = web_fetch_tool_with(&WebFetchConfig::default(), Some(&transport));
        let input = RawValue::from_string(format!(r#"{{"url":"{url}"}}"#)).expect("JSON");
        let _ = tool
            .call(&Ctx::background(), &input, None)
            .await
            .expect("WebFetch returns a result");
        seen.lock().unwrap().clone()
    }

    #[tokio::test]
    async fn fetch_sends_browser_headers() {
        let headers = capture_request_headers("https://x/").await;
        assert_eq!(
            headers.get("user-agent").and_then(|v| v.to_str().ok()),
            Some(BROWSER_USER_AGENT)
        );
        assert!(headers.get("accept").is_some(), "missing Accept");
        assert!(
            headers.get("accept-language").is_some(),
            "missing Accept-Language"
        );
        assert_eq!(
            headers.get("sec-ch-ua").and_then(|v| v.to_str().ok()),
            Some(r#""Google Chrome";v="159", "Not/A)Brand";v="8", "Chromium";v="159""#)
        );
        assert!(
            headers.get("sec-ch-ua-mobile").is_some(),
            "missing Sec-CH-UA-Mobile"
        );
        assert!(
            headers.get("sec-ch-ua-platform").is_some(),
            "missing Sec-CH-UA-Platform"
        );
    }

    #[tokio::test]
    async fn fetch_omits_client_hints_on_http() {
        let headers = capture_request_headers("http://x/").await;
        assert_eq!(
            headers.get("user-agent").and_then(|v| v.to_str().ok()),
            Some(BROWSER_USER_AGENT)
        );
        assert!(headers.get("accept").is_some(), "missing Accept");
        assert!(
            headers.get("accept-language").is_some(),
            "missing Accept-Language"
        );
        assert!(
            headers.get("sec-ch-ua").is_none(),
            "unexpected Sec-CH-UA on http"
        );
        assert!(
            headers.get("sec-ch-ua-mobile").is_none(),
            "unexpected Sec-CH-UA-Mobile on http"
        );
        assert!(
            headers.get("sec-ch-ua-platform").is_none(),
            "unexpected Sec-CH-UA-Platform on http"
        );
    }

    #[test]
    fn static_assets() {
        assert_eq!(static_asset_ext("http://x/app.js"), ".js");
        assert_eq!(static_asset_ext("http://x/bundle.min.JS?v=3"), ".js");
        assert_eq!(static_asset_ext("http://x/docs/guide"), "");
        assert_eq!(static_asset_ext("http://x/a.ogg#f"), ".ogg");
    }

    #[test]
    fn markdown_and_recon() {
        let doc = html::parse(b"<html><head><meta name=\"generator\" content=\"WP 6.0\"></head><body><!-- TODO /admin.php --><h1>Login</h1><p>Hello &amp; bye</p><form method=\"post\" action=\"/login\"><input type=\"hidden\" name=\"csrf\" value=\"abc\"></form><script>fetch(\"/api/v1/users\")</script><a href=\"/admin\">admin</a></body></html>").expect("parses");
        let md = html_to_markdown(&doc);
        assert_eq!(md, "# Login\nHello & bye\n[admin](/admin)");
        let recon = extract_recon(&doc);
        for want in [
            "TODO /admin.php",
            "/api/v1/users",
            "csrf(hidden=abc)",
            "generator=WP 6.0",
            "POST /login",
        ] {
            assert!(recon.contains(want), "{want} in {recon}");
        }
    }

    /// Fetches a page the transport answers with `ct`, `body` and an optional read error.
    async fn fetch_body(ct: &'static str, body: &[u8], err: Option<&str>) -> ToolResult {
        let (body, err) = (body.to_vec(), err.map(str::to_owned));
        let transport: Transport = Arc::new(move |_| {
            let mut header = http::HeaderMap::new();
            header.insert("content-type", http::HeaderValue::from_static(ct));
            let resp =
                crate::http::FetchResponse::from_bytes(200, header, body.clone(), err.clone());
            Box::pin(async move { Ok(resp) })
        });
        let tool = web_fetch_tool_with(&WebFetchConfig::default(), Some(&transport));
        let input = RawValue::from_string(r#"{"url":"http://x/"}"#.to_owned()).expect("JSON");
        tool.call(&Ctx::background(), &input, None)
            .await
            .expect("WebFetch returns a result")
    }

    #[tokio::test]
    async fn pages_are_decoded_from_their_charset() {
        let page = |enc: &'static Encoding, meta: &str, text: &str| {
            let html = format!("<html><head>{meta}</head><body><p>{text}</p></body></html>");
            enc.encode(&html).0.into_owned()
        };
        let sjis = encoding_rs::SHIFT_JIS;
        let gbk = encoding_rs::GBK;
        let latin = encoding_rs::WINDOWS_1252;
        let utf8 = encoding_rs::UTF_8;
        let utf16: Vec<u8> = "\u{feff}<p>żółw</p>"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        for (ct, body, want) in [
            (
                "text/html; charset=Shift_JIS",
                page(sjis, "", "日本語"),
                "日本語",
            ),
            (
                "text/html",
                page(gbk, "<meta charset=\"gbk\">", "中文"),
                "中文",
            ),
            (
                "text/html",
                page(
                    latin,
                    "<meta http-equiv=Content-Type content='text/html; charset=iso-8859-1'>",
                    "café",
                ),
                "café",
            ),
            // The header outranks the page, a byte order mark outranks both.
            (
                "text/html; charset=\"utf-8\"",
                page(utf8, "<meta charset=gbk>", "naïve"),
                "naïve",
            ),
            ("text/html; charset=iso-8859-1", utf16, "żółw"),
            // An unknown label counts as none.
            ("text/html; charset=nope", page(utf8, "", "naïve"), "naïve"),
            (
                "text/plain; charset=windows-1252",
                latin.encode("café").0.into_owned(),
                "café",
            ),
        ] {
            let out = fetch_body(ct, &body, None).await.flatten();
            assert!(
                out.contains(want) && !out.contains('\u{fffd}'),
                "{ct}: {out}"
            );
        }
    }

    #[tokio::test]
    async fn an_incomplete_body_is_reported() {
        let r = fetch_body("text/plain", "part é".as_bytes(), Some("connection reset")).await;
        let out = r.flatten();
        assert!(!r.is_error && out.contains("part é"), "{out}");
        assert!(
            out.contains("only 7 bytes arrived (connection reset)"),
            "{out}"
        );
        let r = fetch_body("text/plain", b"", Some("connection reset")).await;
        assert!(r.is_error, "{}", r.flatten());

        // The limit falls inside a character.
        let big = "é".repeat(MAX_FETCH_BYTES);
        let out = fetch_body("text/plain", &[b"x", big.as_bytes()].concat(), None)
            .await
            .flatten();
        assert!(out.contains("only its first 2 MiB were read"), "{out}");
        assert!(!out.contains('\u{fffd}'), "the split character is dropped");
    }

    #[tokio::test]
    async fn binary_content_is_named_not_dumped() {
        let pdf = [b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n".as_slice(), &[0xff; 4000]].concat();
        for ct in ["application/pdf", "application/octet-stream"] {
            let out = fetch_body(ct, &pdf, None).await.flatten();
            assert!(out.contains("binary content not shown"), "{ct}: {out}");
            assert!(out.len() < 300, "{ct}: {} bytes", out.len());
        }
        // Text a server mislabels stays readable.
        let env = b"PATH=/bin\0SECRET=k\0LANG=C\0";
        let out = fetch_body("application/octet-stream", env, None).await;
        assert!(out.flatten().contains("SECRET=k"), "{}", out.flatten());
        let latin1 = b"-- d\xe9p\xf4t\nINSERT INTO users VALUES (1, 'admin')\n";
        let out = fetch_body("application/octet-stream", latin1, None).await;
        assert!(out.flatten().contains("'admin'"), "{}", out.flatten());
        let out = fetch_body("application/octet-stream", b"plain text", None)
            .await
            .flatten();
        assert!(out.contains("plain text"), "{out}");
    }

    #[tokio::test]
    async fn invalid_proxy_fails_closed() {
        let cfg = WebFetchConfig {
            proxy: "://bad proxy url".into(),
            disable_direct_retry: true,
            ..WebFetchConfig::default()
        };
        let tool = web_fetch_tool(&cfg);
        let input = RawValue::from_string(r#"{"url":"https://example.com/"}"#.to_owned()).unwrap();
        let res = tool.call(&Ctx::background(), &input, None).await.unwrap();
        assert!(res.is_error);
        assert!(
            res.flatten().contains("invalid proxy URL"),
            "{}",
            res.flatten()
        );
    }

    #[tokio::test]
    async fn ip_literal_rejected_with_custom_resolver() {
        struct DenyAll;
        impl reqwest::dns::Resolve for DenyAll {
            fn resolve(&self, _: reqwest::dns::Name) -> reqwest::dns::Resolving {
                Box::pin(async {
                    Err(Box::new(std::io::Error::other("blocked"))
                        as Box<dyn std::error::Error + Send + Sync>)
                })
            }
        }
        let cfg = WebFetchConfig {
            resolver: Some(Arc::new(DenyAll)),
            ..WebFetchConfig::default()
        };
        let tool = web_fetch_tool(&cfg);
        let input = RawValue::from_string(r#"{"url":"http://127.0.0.1/"}"#.to_owned()).unwrap();
        let res = tool.call(&Ctx::background(), &input, None).await.unwrap();
        assert!(res.is_error);
        assert!(
            res.flatten().contains("IP literal URLs are not allowed"),
            "{}",
            res.flatten()
        );
    }
}
