//! Stateless Streamable HTTP transport for MCP 2.0 (`2026-07-28`), with dual-stack fallback
//! for legacy MCP 1.x Streamable HTTP servers (`Mcp-Session-Id`).

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use bytes::Bytes;
use futures::StreamExt as _;
use futures::stream;
use http::HeaderMap;
use http::header::{ACCEPT, CONTENT_TYPE, HeaderName, HeaderValue};
use noruma_llm::context::{Body, BoxFuture, Ctx, HttpClient, Request, Response};
use noruma_llm::error::{HttpStatusError, LlmError};
use noruma_llm::provider::default_http_client;
use noruma_llm::sse::SseScanner;
use noruma_llm::types::RawJson;
use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::cache::ResponseCache;
use crate::error::{McpError, Result};
use crate::guard::{self, DialGuard};
use crate::mcp::{Client, ClientConfig};
use crate::protocol::{
    NegotiatedProtocol, PROTOCOL_VERSION_2_0, ProtocolMode, RequestId, RpcError, SubscriptionEvent,
    SubscriptionFilter, encode_header_value, header, legacy_uses_protocol_header,
};
use crate::transport::{
    CallMeta, IncomingFrame, NotificationRouter, RpcRequest, RpcResponse, SubscriptionHandle,
    Transport, attach_progress_token, extract_subscription_id, lock, parse_frame,
    server_request_reply, to_subscription_event,
};

/// Dynamic async header provider invoked before every HTTP request (e.g. rotating bearer/OAuth
/// tokens or tenant headers).
pub type HeaderProvider =
    Arc<dyn for<'a> Fn(&'a Ctx) -> BoxFuture<'a, Result<HeaderMap>> + Send + Sync>;

/// Configuration for connecting to a remote MCP server over Streamable HTTP.
#[derive(Clone, Default)]
pub struct HttpConfig {
    /// Logical server name used in `mcp__<server>__<tool>` names.
    pub server: String,
    /// Full MCP HTTP endpoint URL (e.g. `https://api.example.com/mcp`).
    pub endpoint: String,
    /// Static headers attached to every HTTP request (e.g. `Authorization`).
    pub headers: HeaderMap,
    /// Optional dynamic header provider called before each HTTP request.
    pub header_provider: Option<HeaderProvider>,
    /// Optional custom [`HttpClient`]; `None` creates the default `reqwest`-backed client.
    pub http_client: Option<HttpClient>,
    /// Optional proxy URL (`http://`, `https://`, `socks5://`) when `http_client` is `None`.
    pub proxy: Option<String>,
    /// Refuses loopback (unless allowed), link-local, unspecified, multicast and cloud metadata
    /// addresses, on the endpoint, as hostnames resolve, and on every redirect; redirects must
    /// also stay on the endpoint's origin. Incompatible with `proxy`. Ignored when
    /// `http_client` is set.
    pub dial_guard: Option<DialGuard>,
    /// Skips TLS certificate verification. Ignored when `http_client` is set.
    pub insecure: bool,
    /// Limit on each whole HTTP exchange, body included. Ignored when `http_client` is set.
    pub timeout: Option<Duration>,
    /// High-level MCP client configuration (protocol mode, capabilities, caching, elicitation, tasks).
    pub client: ClientConfig,
}

impl HttpConfig {
    /// Creates an [`HttpConfig`] targeting `endpoint` under logical server name `server`.
    #[must_use]
    pub fn new(server: impl Into<String>, endpoint: impl Into<String>) -> Self {
        Self {
            server: server.into(),
            endpoint: endpoint.into(),
            ..Self::default()
        }
    }
}

/// Connects to a remote MCP server over Streamable HTTP and completes protocol negotiation.
pub async fn connect_http(ctx: &Ctx, cfg: HttpConfig) -> Result<Client> {
    if cfg.endpoint.trim().is_empty() {
        return Err(McpError::Http("mcp http: endpoint URL is required".into()));
    }
    // Validate endpoint URL eagerly.
    let _ = Request::new("POST", &cfg.endpoint, Bytes::new())?;
    let endpoint_url = || {
        Url::parse(&cfg.endpoint)
            .map_err(|e| McpError::Http(format!("mcp http: invalid endpoint URL: {e}")))
    };
    if let Some(g) = cfg.dial_guard {
        guard::check_url_host(&endpoint_url()?, g)
            .map_err(|e| McpError::Http(format!("mcp http: {e}")))?;
    }
    let http_client = match &cfg.http_client {
        Some(c) => c.clone(),
        None if cfg.dial_guard.is_some() || cfg.insecure || cfg.timeout.is_some() => {
            guard::build_http_client(&endpoint_url()?, &cfg)?
        }
        None => default_http_client(cfg.proxy.as_deref())?,
    };
    let initial_proto = match &cfg.client.protocol_mode {
        ProtocolMode::Legacy(v) => NegotiatedProtocol::Legacy1x(v.clone()),
        ProtocolMode::Auto | ProtocolMode::Stateless2026 => {
            NegotiatedProtocol::Stateless2026(PROTOCOL_VERSION_2_0.to_owned())
        }
    };
    let cache = Arc::new(ResponseCache::new(cfg.client.cache_enabled));
    let router = NotificationRouter::new(Arc::clone(&cache));
    let transport = Arc::new_cyclic(|me| HttpTransport {
        endpoint: cfg.endpoint,
        http_client,
        static_headers: cfg.headers,
        header_provider: cfg.header_provider,
        router,
        next_id: AtomicI64::new(1),
        state: Mutex::new(HttpState {
            proto: initial_proto,
            legacy_session_id: None,
            initialize: None,
            closed: false,
        }),
        closed_token: CancellationToken::new(),
        renewing: tokio::sync::Mutex::new(()),
        me: Weak::clone(me),
    });
    let client = Client::from_parts(cfg.server, transport, cache, cfg.client);
    if let Err(e) = client.handshake(ctx).await {
        let _ = client.close();
        return Err(e);
    }
    Ok(client)
}

struct HttpState {
    proto: NegotiatedProtocol,
    legacy_session_id: Option<String>,
    /// The parameters of the legacy `initialize`, to open a new session with.
    initialize: Option<Value>,
    closed: bool,
}

pub(crate) struct HttpTransport {
    endpoint: String,
    http_client: HttpClient,
    static_headers: HeaderMap,
    header_provider: Option<HeaderProvider>,
    router: Arc<NotificationRouter>,
    next_id: AtomicI64,
    state: Mutex<HttpState>,
    closed_token: CancellationToken,
    /// Held while a legacy session is renewed: one renewal serves every waiting call.
    renewing: tokio::sync::Mutex<()>,
    /// This transport, for messages sent in the background.
    me: Weak<HttpTransport>,
}

impl HttpTransport {
    fn alloc_id(&self) -> RequestId {
        RequestId::Int(self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    /// A request to the endpoint with the configured headers and, on a legacy connection, the
    /// protocol version and `session`.
    async fn base_request(
        &self,
        ctx: &Ctx,
        verb: &str,
        body: Bytes,
        session: Option<&str>,
    ) -> Result<Request> {
        let mut req = Request::new(verb, &self.endpoint, body)?;
        for (k, v) in &self.static_headers {
            req.header.append(k.clone(), v.clone());
        }
        if let Some(provider) = &self.header_provider {
            let dynamic = provider(ctx).await?;
            for (k, v) in dynamic {
                if let Some(name) = k {
                    req.header.insert(name, v);
                }
            }
        }
        let proto = lock(&self.state).proto.clone();
        if let NegotiatedProtocol::Legacy1x(ver) = &proto {
            if legacy_uses_protocol_header(ver) {
                insert_header(&mut req.header, header::PROTOCOL_VERSION, ver)?;
            }
            if let Some(sid) = session {
                insert_header(&mut req.header, header::LEGACY_SESSION_ID, sid)?;
            }
        }
        Ok(req)
    }

    /// A POST of the JSON-RPC message `body`, and the legacy session it belongs to.
    async fn build_post(
        &self,
        ctx: &Ctx,
        method: &str,
        body: Bytes,
        meta: &CallMeta,
    ) -> Result<(Request, Option<String>)> {
        let (proto, session) = {
            let g = lock(&self.state);
            if g.closed {
                return Err(closed_error());
            }
            (g.proto.clone(), g.legacy_session_id.clone())
        };
        // `initialize` opens a session.
        let session = session.filter(|_| method != "initialize");
        let mut req = self
            .base_request(ctx, "POST", body, session.as_deref())
            .await?;
        req.header
            .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        req.header.insert(
            ACCEPT,
            HeaderValue::from_static("application/json, text/event-stream"),
        );
        if let NegotiatedProtocol::Stateless2026(ver) = &proto {
            insert_header(&mut req.header, header::PROTOCOL_VERSION, ver)?;
            insert_header(&mut req.header, header::METHOD, method)?;
            if let Some(name) = &meta.mcp_name {
                insert_header(&mut req.header, header::NAME, &encode_header_value(name))?;
            }
            for (token, val) in &meta.header_params {
                let hdr_name = format!("{}{token}", header::PARAM_PREFIX);
                insert_header(&mut req.header, &hdr_name, val)?;
            }
        }
        Ok((req, session))
    }

    fn maybe_capture_legacy_session(&self, method: &str, resp: &Response) {
        if method != "initialize" || !(200..300).contains(&resp.status) {
            return;
        }
        lock(&self.state).legacy_session_id = resp
            .header
            .get(header::LEGACY_SESSION_ID)
            .and_then(|v| v.to_str().ok())
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }

    /// Opens a new legacy session after the server answered 404 to one of session `expired`.
    async fn renew_session(&self, ctx: &Ctx, expired: &str) -> Result<()> {
        let _one = self.renewing.lock().await;
        let initialize = {
            let g = lock(&self.state);
            if g.legacy_session_id.as_deref() != Some(expired) {
                return Ok(());
            }
            g.initialize.clone().unwrap_or_default()
        };
        self.call(ctx, "initialize", initialize, CallMeta::default())
            .await?;
        self.router.clear_cache();
        self.notify(ctx, "notifications/initialized", json!({}))
            .await
    }

    /// Posts a message to a legacy server without waiting for the answer.
    fn post_detached(&self, method: &'static str, message: &impl Serialize) {
        let (Some(me), Ok(handle), Ok(body)) = (
            self.me.upgrade(),
            tokio::runtime::Handle::try_current(),
            serde_json::to_vec(message),
        ) else {
            return;
        };
        handle.spawn(async move {
            let (ctx, _cancel) = Ctx::background().with_timeout(Duration::from_secs(5));
            let meta = CallMeta::default();
            if let Ok((req, _)) = me.build_post(&ctx, method, body.into(), &meta).await {
                let _ = me.http_client.do_request(&ctx, req).await;
            }
        });
    }

    /// One request and its response.
    async fn exchange(
        &self,
        ctx: &Ctx,
        method: &'static str,
        mut params: Value,
        meta: CallMeta,
    ) -> Result<Option<RawJson>> {
        if method == "initialize" {
            lock(&self.state).initialize = Some(params.clone());
        }
        let _progress_guard = meta.on_progress.clone().map(|cb| {
            let (token, guard) = self.router.alloc_progress(cb);
            attach_progress_token(&mut params, &token);
            guard
        });
        let id = self.alloc_id();
        let body = Bytes::from(serde_json::to_vec(&RpcRequest::request(
            &id, method, &params,
        ))?);
        let (req, session) = self.build_post(ctx, method, body.clone(), &meta).await?;
        let mut unanswered = Unanswered {
            transport: self,
            id: &id,
            armed: method != "initialize",
        };
        let mut sent = self.http_client.do_request(ctx, req).await;
        if let Some(expired) = session
            && sent.as_ref().is_ok_and(|resp| resp.status == 404)
        {
            // The server forgot the session (it restarted, or the session expired) and did
            // nothing with the request.
            self.renew_session(ctx, &expired).await?;
            let (req, _) = self.build_post(ctx, method, body, &meta).await?;
            sent = self.http_client.do_request(ctx, req).await;
        }
        if sent.is_err() && ctx.err().is_none() {
            unanswered.armed = false;
        }
        let mut resp = sent?;

        self.maybe_capture_legacy_session(method, &resp);

        if resp.status == 202 {
            unanswered.armed = false;
            return Ok(None);
        }
        if !(200..300).contains(&resp.status) {
            unanswered.armed = false;
            let bytes = read_error_body(&mut resp).await;
            return Err(decode_http_error(resp.status, resp.header, &bytes));
        }

        if is_event_stream(&resp.header) {
            let answer = self.read_event_stream(ctx, resp.body, &id).await?;
            unanswered.armed = false;
            return match answer.error {
                Some(e) => Err(McpError::Rpc(e)),
                None => Ok(answer.result),
            };
        }

        let bytes = read_capped(&mut resp).await?;
        unanswered.armed = false;
        if bytes.is_empty() {
            return Ok(None);
        }
        match parse_frame(&bytes)
            .map_err(|e| McpError::Http(format!("mcp http: bad JSON-RPC body: {e}")))?
        {
            IncomingFrame::Response(rpc) => match rpc.error {
                Some(e) => Err(McpError::Rpc(e)),
                None => Ok(rpc.result),
            },
            _ => Err(McpError::Http(
                "mcp http: expected JSON-RPC response object".into(),
            )),
        }
    }

    /// Reads the response to `id` from an event stream. A legacy server that numbers its events
    /// may end the stream first, or the connection may break: the stream is then resumed.
    async fn read_event_stream(
        &self,
        ctx: &Ctx,
        mut body: Body,
        id: &RequestId,
    ) -> Result<RpcResponse> {
        let cursor = Arc::new(Mutex::new(SseCursor::default()));
        let mut resumed_from = None;
        let mut attempts = 0;
        loop {
            let broken = match self.read_events(ctx, body, id, &cursor).await {
                Ok(Some(answer)) => return Ok(answer),
                Ok(None) => McpError::Http(
                    "mcp http: SSE response stream closed before JSON-RPC response".into(),
                ),
                Err(LlmError::Transport(e)) if !e.is_timeout() && ctx.err().is_none() => {
                    McpError::Llm(LlmError::Transport(e))
                }
                Err(e) => return Err(e.into()),
            };
            body = loop {
                let (last_event_id, retry) = {
                    let g = lock(&cursor);
                    (g.last_event_id.clone(), g.retry)
                };
                let (Some(last), false) = (last_event_id, self.is_stateless_v2()) else {
                    return Err(broken);
                };
                if resumed_from.as_ref() != Some(&last) {
                    resumed_from = Some(last.clone());
                    attempts = 0;
                }
                attempts += 1;
                if attempts > MAX_RESUMES {
                    return Err(broken);
                }
                tokio::select! {
                    () = tokio::time::sleep(retry.unwrap_or(DEFAULT_SSE_RETRY).min(MAX_SSE_RETRY)) => {}
                    () = ctx.done() => return Err(McpError::from_ctx(ctx)),
                }
                match self.resume(ctx, &last).await {
                    Ok(Some(body)) => break body,
                    Ok(None) => return Err(broken),
                    Err(_) if ctx.err().is_some() => return Err(McpError::from_ctx(ctx)),
                    Err(_) => {}
                }
            };
        }
    }

    /// Reopens an event stream after the event `last`; `None` when the server refuses.
    async fn resume(&self, ctx: &Ctx, last: &str) -> Result<Option<Body>> {
        let session = lock(&self.state).legacy_session_id.clone();
        let mut req = self
            .base_request(ctx, "GET", Bytes::new(), session.as_deref())
            .await?;
        req.header
            .insert(ACCEPT, HeaderValue::from_static("text/event-stream"));
        insert_header(&mut req.header, "Last-Event-ID", last)?;
        let resp = self.http_client.do_request(ctx, req).await?;
        let resumed = resp.status == 200 && is_event_stream(&resp.header);
        Ok(resumed.then_some(resp.body))
    }

    /// Dispatches the events of one stream up to the response to `id`; `None` when it ended.
    async fn read_events(
        &self,
        ctx: &Ctx,
        body: Body,
        id: &RequestId,
        cursor: &Arc<Mutex<SseCursor>>,
    ) -> noruma_llm::Result<Option<RpcResponse>> {
        let mut scanner = SseScanner::new(track_cursor(cap_stream(body), Arc::clone(cursor)));
        while let Some(frame) = tokio::select! {
            biased;
            next = scanner.next() => next?,
            () = ctx.done() => return Err(ctx.into_error()),
        } {
            let trimmed = frame.data.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(parsed) = parse_frame(trimmed.as_bytes()) else {
                continue;
            };
            match parsed {
                IncomingFrame::Notification { method, params } => {
                    self.router.dispatch_notification(&method, params);
                }
                IncomingFrame::Response(rpc) if rpc.id == *id => return Ok(Some(rpc)),
                // A legacy server may hold its response until the request is answered.
                IncomingFrame::ServerRequest { id, method } if !self.is_stateless_v2() => {
                    self.post_detached("", &server_request_reply(&id, &method));
                }
                _ => {}
            }
        }
        Ok(None)
    }

    fn is_stateless_v2(&self) -> bool {
        lock(&self.state).proto.is_stateless_v2()
    }
}

/// A sent request without its response. Dropped while armed, it tells a legacy server to stop:
/// there a closed connection does not cancel the request, as it does since MCP 2.0.
struct Unanswered<'a> {
    transport: &'a HttpTransport,
    id: &'a RequestId,
    armed: bool,
}

impl Drop for Unanswered<'_> {
    fn drop(&mut self) {
        if self.armed && !self.transport.is_stateless_v2() {
            let method = "notifications/cancelled";
            let params = json!({ "requestId": self.id, "reason": "request dropped" });
            self.transport
                .post_detached(method, &RpcRequest::notification(method, &params));
        }
    }
}

fn closed_error() -> McpError {
    McpError::Transport("mcp http: client closed".into())
}

/// How often one event stream is resumed without a new event in between.
const MAX_RESUMES: u32 = 10;
/// Wait before resuming when the server names none, and the longest wait it may name.
const DEFAULT_SSE_RETRY: Duration = Duration::from_secs(1);
const MAX_SSE_RETRY: Duration = Duration::from_secs(30);

/// Where an event stream can be resumed.
#[derive(Default)]
struct SseCursor {
    last_event_id: Option<String>,
    retry: Option<Duration>,
}

/// `body`, recording the `id:` of each finished event and `retry:` in `cursor`.
fn track_cursor(body: Body, cursor: Arc<Mutex<SseCursor>>) -> Body {
    /// Longest line looked at; ids are short, `data:` lines are not.
    const MAX_FIELD: usize = 1024;
    let (mut line, mut long, mut event_id) = (Vec::new(), false, None);
    body.inspect(move |chunk| {
        let Ok(chunk) = chunk else { return };
        for part in chunk.split_inclusive(|&b| b == b'\n') {
            let (text, ended) = match part.strip_suffix(b"\n") {
                Some(text) => (text, true),
                None => (part, false),
            };
            if long || line.len() + text.len() > MAX_FIELD {
                long = true;
            } else {
                line.extend_from_slice(text);
            }
            if !ended {
                continue;
            }
            let field = std::str::from_utf8(&line).unwrap_or_default().trim_end();
            if long {
                // Not a field looked for.
            } else if let Some(v) = field.strip_prefix("id:") {
                event_id = Some(v.trim_start().to_owned());
            } else if let Some(v) = field.strip_prefix("retry:") {
                if let Ok(ms) = v.trim().parse() {
                    lock(&cursor).retry = Some(Duration::from_millis(ms));
                }
            } else if field.is_empty()
                && let Some(id) = event_id.take()
            {
                lock(&cursor).last_event_id = Some(id).filter(|id| !id.is_empty());
            }
            line.clear();
            long = false;
        }
    })
    .boxed()
}

fn insert_header(map: &mut HeaderMap, name: &str, value: &str) -> Result<()> {
    let hn = HeaderName::from_bytes(name.as_bytes())
        .map_err(|e| McpError::Http(format!("mcp http: invalid header name {name:?}: {e}")))?;
    let hv = HeaderValue::from_str(value)
        .map_err(|e| McpError::Http(format!("mcp http: invalid header value for {name:?}: {e}")))?;
    map.insert(hn, hv);
    Ok(())
}

fn is_event_stream(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("text/event-stream"))
}

/// Largest JSON-RPC response body (or SSE response stream) one call reads.
const MAX_RPC_BYTES: usize = 8 << 20;
/// Bytes of a non-2xx body kept for the error.
const MAX_ERROR_BYTES: usize = 2048;

/// Reads the whole body, refusing one larger than [`MAX_RPC_BYTES`].
async fn read_capped(resp: &mut Response) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    while let Some(chunk) = resp.body.next().await {
        let chunk = chunk?;
        if out.len() + chunk.len() > MAX_RPC_BYTES {
            return Err(McpError::Http(format!(
                "mcp http: response body exceeds {MAX_RPC_BYTES} bytes"
            )));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

/// The first [`MAX_ERROR_BYTES`] of the body, read until then or the first error.
async fn read_error_body(resp: &mut Response) -> Vec<u8> {
    let mut out = Vec::new();
    while out.len() < MAX_ERROR_BYTES
        && let Some(Ok(chunk)) = resp.body.next().await
    {
        out.extend_from_slice(&chunk);
    }
    out.truncate(MAX_ERROR_BYTES);
    out
}

/// `body`, ending with an error once more than [`MAX_RPC_BYTES`] have passed.
fn cap_stream(body: Body) -> Body {
    stream::unfold(Some((body, 0usize)), |state| async move {
        let (mut body, seen) = state?;
        match body.next().await? {
            Ok(chunk) => {
                let seen = seen + chunk.len();
                if seen > MAX_RPC_BYTES {
                    let err = LlmError::Message(format!(
                        "mcp http: response stream exceeds {MAX_RPC_BYTES} bytes"
                    ));
                    return Some((Err(err), None));
                }
                Some((Ok(chunk), Some((body, seen))))
            }
            Err(e) => Some((Err(e), Some((body, seen)))),
        }
    })
    .boxed()
}

fn decode_http_error(status: u16, headers: HeaderMap, body_bytes: &[u8]) -> McpError {
    // MCP 2.0 returns JSON-RPC error payloads on 400 (-32020, -32022) and 404 (-32601).
    if let Ok(IncomingFrame::Response(rpc)) = parse_frame(body_bytes)
        && let Some(err) = rpc.error
    {
        let context = format!("mcp http {status}: {err}");
        return McpError::Rpc(err).with_context(context);
    }
    if let Ok(v) = serde_json::from_slice::<Value>(body_bytes)
        && let Some(err_val) = v.get("error")
        && let Ok(err) = serde_json::from_value::<RpcError>(err_val.clone())
        && (err.code != 0 || !err.message.is_empty())
    {
        let context = format!("mcp http {status}: {err}");
        return McpError::Rpc(err).with_context(context);
    }
    let body = String::from_utf8_lossy(body_bytes).trim().to_owned();
    let message = if body.is_empty() {
        format!("mcp http {status}")
    } else {
        format!("mcp http {status}: {body}")
    };
    McpError::Llm(LlmError::HttpStatus(Box::new(HttpStatusError {
        status,
        body,
        headers,
        message,
    })))
}

impl Transport for HttpTransport {
    fn call<'a>(
        &'a self,
        ctx: &'a Ctx,
        method: &'static str,
        params: Value,
        meta: CallMeta,
    ) -> BoxFuture<'a, Result<Option<RawJson>>> {
        Box::pin(async move {
            tokio::select! {
                biased;
                res = self.exchange(ctx, method, params, meta) => res,
                () = self.closed_token.cancelled() => Err(closed_error()),
            }
        })
    }

    fn notify<'a>(
        &'a self,
        ctx: &'a Ctx,
        method: &'static str,
        params: Value,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let body = serde_json::to_vec(&RpcRequest::notification(method, &params))?;
            let (req, _) = self
                .build_post(ctx, method, body.into(), &CallMeta::default())
                .await?;
            let mut resp = self.http_client.do_request(ctx, req).await?;
            if (200..300).contains(&resp.status) {
                return Ok(());
            }
            let bytes = read_error_body(&mut resp).await;
            Err(decode_http_error(resp.status, resp.header, &bytes))
        })
    }

    fn subscribe<'a>(
        &'a self,
        ctx: &'a Ctx,
        params: Value,
    ) -> BoxFuture<'a, Result<SubscriptionHandle>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let body =
                serde_json::to_vec(&RpcRequest::request(&id, "subscriptions/listen", &params))?;
            let (req, _) = self
                .build_post(
                    ctx,
                    "subscriptions/listen",
                    body.into(),
                    &CallMeta::default(),
                )
                .await?;
            // Subscription stream lifetime is owned by the Subscription handle (via child_cancel),
            // NOT the setup `ctx`. Bind only the handshake wait to `ctx`.
            let stream_cancel = self.closed_token.child_token();
            let (stream_ctx, stream_cancel_fn) = Ctx::background().with_cancel();
            let mut resp = tokio::select! {
                biased;
                r = self.http_client.do_request(&stream_ctx, req) => r?,
                () = ctx.done() => {
                    stream_cancel_fn.cancel();
                    return Err(McpError::from_ctx(ctx));
                }
            };

            if !(200..300).contains(&resp.status) {
                let bytes = read_error_body(&mut resp).await;
                stream_cancel_fn.cancel();
                return Err(decode_http_error(resp.status, resp.header, &bytes));
            }
            if !is_event_stream(&resp.header) {
                let bytes = read_capped(&mut resp).await.unwrap_or_default();
                stream_cancel_fn.cancel();
                if let Ok(IncomingFrame::Response(rpc)) = parse_frame(&bytes)
                    && let Some(err) = rpc.error
                {
                    return Err(McpError::Rpc(err));
                }
                return Err(McpError::Http(
                    "mcp http: subscriptions/listen requires text/event-stream response".into(),
                ));
            }

            let mut scanner = SseScanner::new(resp.body);
            // First frame MUST be `notifications/subscriptions/acknowledged` with matching subscriptionId.
            let acknowledged = loop {
                let next = tokio::select! {
                    biased;
                    f = scanner.next() => f.map_err(McpError::Llm),
                    () = ctx.done() => {
                        stream_cancel_fn.cancel();
                        return Err(McpError::from_ctx(ctx));
                    }
                    () = stream_cancel.cancelled() => {
                        stream_cancel_fn.cancel();
                        return Err(McpError::Transport("mcp http: client closed".into()));
                    }
                }?;
                let Some(frame) = next else {
                    stream_cancel_fn.cancel();
                    return Err(McpError::Protocol(
                        "mcp http: subscription stream closed before acknowledgement".into(),
                    ));
                };
                let trimmed = frame.data.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(parsed) = parse_frame(trimmed.as_bytes()) else {
                    continue;
                };
                match parsed {
                    IncomingFrame::Notification { method, params }
                        if method == "notifications/subscriptions/acknowledged" =>
                    {
                        if extract_subscription_id(&params).as_ref() != Some(&id) {
                            stream_cancel_fn.cancel();
                            return Err(McpError::Protocol(
                                "mcp http: subscription acknowledgement subscriptionId mismatch"
                                    .into(),
                            ));
                        }
                        let filter = params
                            .get("notifications")
                            .and_then(|v| {
                                serde_json::from_value::<SubscriptionFilter>(v.clone()).ok()
                            })
                            .unwrap_or_default();
                        break filter;
                    }
                    IncomingFrame::Response(rpc) if rpc.id == id => {
                        stream_cancel_fn.cancel();
                        return match rpc.error {
                            Some(err) => Err(McpError::Rpc(err)),
                            None => Err(McpError::Protocol(
                                "mcp http: subscription ended without acknowledgement".into(),
                            )),
                        };
                    }
                    _ => {}
                }
            };

            let (ev_tx, ev_rx) = mpsc::channel::<Result<SubscriptionEvent>>(64);
            let router = Arc::clone(&self.router);
            let task_id = id.clone();
            let task_cancel = stream_cancel.clone();
            let task_cancel_fn = stream_cancel_fn.clone();
            tokio::spawn(async move {
                loop {
                    let next = tokio::select! {
                        biased;
                        () = task_cancel.cancelled() => break,
                        f = scanner.next() => f,
                    };
                    match next {
                        Ok(Some(frame)) => {
                            let trimmed = frame.data.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            let Ok(parsed) = parse_frame(trimmed.as_bytes()) else {
                                continue;
                            };
                            match parsed {
                                IncomingFrame::Notification { method, params } => {
                                    // Apply cache invalidations & task watchers without double delivery.
                                    router.dispatch_notification(&method, params.clone());
                                    if extract_subscription_id(&params).as_ref() == Some(&task_id)
                                        && ev_tx
                                            .send(Ok(to_subscription_event(&method, params)))
                                            .await
                                            .is_err()
                                    {
                                        break;
                                    }
                                }
                                IncomingFrame::Response(rpc) if rpc.id == task_id => {
                                    if let Some(err) = rpc.error {
                                        let _ = ev_tx.send(Err(McpError::Rpc(err))).await;
                                    }
                                    break;
                                }
                                _ => {}
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            let _ = ev_tx.send(Err(McpError::Llm(e))).await;
                            break;
                        }
                    }
                }
                task_cancel_fn.cancel();
            });

            // Per MCP 2026-07-28, closing the HTTP stream cancels the subscription without sending
            // `notifications/cancelled`.
            let cancel: Box<dyn FnOnce() + Send> = Box::new(move || {
                stream_cancel.cancel();
                stream_cancel_fn.cancel();
            });

            Ok(SubscriptionHandle {
                id,
                acknowledged,
                rx: ev_rx,
                cancel: Some(cancel),
            })
        })
    }

    fn set_negotiated(&self, proto: NegotiatedProtocol, legacy_session_id: Option<String>) {
        let mut g = lock(&self.state);
        g.proto = proto;
        if let Some(sid) = legacy_session_id {
            g.legacy_session_id = Some(sid);
        }
    }

    fn watch_task(
        &self,
        task_id: &str,
    ) -> Option<tokio::sync::mpsc::Receiver<crate::protocol::GetTaskResult>> {
        Some(self.router.register_task_watcher(task_id))
    }

    fn unwatch_task(&self, task_id: &str) {
        self.router.unregister_task_watcher(task_id);
    }

    fn is_closed(&self) -> bool {
        self.closed_token.is_cancelled()
    }

    fn close(&self) -> Result<()> {
        let legacy_sid = {
            let mut g = lock(&self.state);
            g.closed = true;
            if !g.proto.is_stateless_v2() {
                g.legacy_session_id.take()
            } else {
                None
            }
        };
        self.closed_token.cancel();
        self.router.close_all("mcp http: client closed");

        // For legacy 1.x Streamable HTTP sessions, send best-effort DELETE with Mcp-Session-Id.
        if let Some(sid) = legacy_sid
            && let Some(me) = self.me.upgrade()
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            handle.spawn(async move {
                let (ctx, _cancel) = Ctx::background().with_timeout(Duration::from_secs(2));
                if let Ok(req) = me
                    .base_request(&ctx, "DELETE", Bytes::new(), Some(&sid))
                    .await
                {
                    let _ = me.http_client.do_request(&ctx, req).await;
                }
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use noruma_llm::context::RoundTripper;
    use noruma_tool::tool::{ProgressInfo, ToolContext};
    use tokio::sync::Notify;

    use super::*;
    use crate::mcp::elicit_handler;
    use crate::protocol::{
        ElicitRequest, ElicitResult, ElicitationCapabilities, PROTOCOL_VERSION_2025_11_25,
        SubscriptionEvent, SubscriptionFilter, error_code, meta_key,
    };

    struct MockRoundTripper {
        handler: Arc<dyn Fn(Request) -> Response + Send + Sync>,
    }

    impl RoundTripper for MockRoundTripper {
        fn round_trip<'a>(
            &'a self,
            _ctx: &'a Ctx,
            req: Request,
        ) -> BoxFuture<'a, noruma_llm::Result<Response>> {
            let resp = (self.handler)(req);
            Box::pin(async move { Ok(resp) })
        }
    }

    fn json_resp(status: u16, body: &Value) -> Response {
        let mut header = HeaderMap::new();
        header.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let bytes = Bytes::from(serde_json::to_vec(body).unwrap());
        Response {
            status,
            header,
            body: stream::once(async move { Ok(bytes) }).boxed(),
        }
    }

    fn sse_resp(events: Vec<String>) -> Response {
        let mut header = HeaderMap::new();
        header.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        let chunks: Vec<noruma_llm::Result<Bytes>> = events
            .into_iter()
            .map(|e| Ok(Bytes::from(format!("data: {e}\n\n"))))
            .collect();
        Response {
            status: 200,
            header,
            body: stream::iter(chunks).boxed(),
        }
    }

    #[tokio::test]
    async fn stateless_http_mirror_headers_sse_progress_mrtr_tasks_and_errors() {
        let seen_auth = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_auth_s = Arc::clone(&seen_auth);
        let task_polls = Arc::new(AtomicUsize::new(0));
        let task_polls_s = Arc::clone(&task_polls);

        let rt = Arc::new(MockRoundTripper {
            handler: Arc::new(move |req: Request| {
                assert_eq!(req.method, "POST");
                assert_eq!(
                    req.header.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()),
                    Some("application/json")
                );
                assert_eq!(
                    req.header.get(ACCEPT).and_then(|v| v.to_str().ok()),
                    Some("application/json, text/event-stream")
                );
                if let Some(auth) = req
                    .header
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                {
                    lock(&seen_auth_s).push(auth.to_owned());
                }

                let body: Value = serde_json::from_slice(&req.body).unwrap();
                let id = body.get("id").cloned().unwrap_or(json!(1));
                let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                let params = body.get("params").cloned().unwrap_or(json!({}));

                // Strict MCP 2.0 header mirroring check (mimics compliant server returning -32020 on mismatch).
                let hdr_ver = req
                    .header
                    .get(header::PROTOCOL_VERSION)
                    .and_then(|v| v.to_str().ok());
                let body_ver = params
                    .pointer(&format!(
                        "/_meta/{}",
                        meta_key::PROTOCOL_VERSION.replace('/', "~1")
                    ))
                    .and_then(Value::as_str);
                let hdr_method = req.header.get(header::METHOD).and_then(|v| v.to_str().ok());
                if hdr_ver != body_ver || hdr_method != Some(method) {
                    return json_resp(
                        400,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": error_code::HEADER_MISMATCH, "message": "header mismatch" }
                        }),
                    );
                }

                match method {
                    "server/discover" => json_resp(
                        200,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "resultType": "complete",
                                "supportedVersions": [PROTOCOL_VERSION_2_0],
                                "capabilities": {
                                    "tools": { "listChanged": true },
                                    "resources": {},
                                    "prompts": {},
                                    "extensions": { "io.modelcontextprotocol/tasks": {} }
                                },
                                "ttlMs": 60000,
                                "cacheScope": "public",
                                "_meta": {
                                    "io.modelcontextprotocol/serverInfo": {
                                        "name": "cloud-mcp",
                                        "version": "2.0.0"
                                    }
                                }
                            }
                        }),
                    ),
                    "tools/list" => json_resp(
                        200,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "resultType": "complete",
                                "tools": [{
                                    "name": "query",
                                    "description": "region-routed query",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {
                                            "region": { "type": "string", "x-mcp-header": "Region" },
                                            "limit": { "type": "integer", "x-mcp-header": "Limit" }
                                        }
                                    }
                                }],
                                "ttlMs": 60000,
                                "cacheScope": "public"
                            }
                        }),
                    ),
                    "tools/call" => {
                        let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                        assert_eq!(
                            req.header.get(header::NAME).and_then(|v| v.to_str().ok()),
                            Some(name)
                        );
                        if name == "query" {
                            // Verify x-mcp-header projection into Mcp-Param-* headers.
                            assert_eq!(
                                req.header
                                    .get("mcp-param-region")
                                    .and_then(|v| v.to_str().ok()),
                                Some("us-east1")
                            );
                            assert_eq!(
                                req.header
                                    .get("mcp-param-limit")
                                    .and_then(|v| v.to_str().ok()),
                                Some("10")
                            );
                            let ptok = params
                                .pointer("/_meta/progressToken")
                                .cloned()
                                .unwrap_or(json!("none"));
                            sse_resp(vec![
                                json!({
                                    "jsonrpc": "2.0",
                                    "method": "notifications/progress",
                                    "params": { "progressToken": ptok, "progress": 1.0, "total": 2.0, "message": "scanning" }
                                })
                                .to_string(),
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "resultType": "complete",
                                        "content": [{ "type": "text", "text": "rows=10" }]
                                    }
                                })
                                .to_string(),
                            ])
                        } else if name == "mrtr_tool" {
                            if params.get("inputResponses").is_none() {
                                json_resp(
                                    200,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "resultType": "input_required",
                                            "requestState": "state-xyz",
                                            "inputRequests": {
                                                "q": {
                                                    "method": "elicitation/create",
                                                    "params": {
                                                        "mode": "form",
                                                        "message": "Enter env",
                                                        "requestedSchema": { "type": "object", "properties": { "env": { "type": "string" } } }
                                                    }
                                                }
                                            }
                                        }
                                    }),
                                )
                            } else {
                                assert_eq!(
                                    params.get("requestState").and_then(Value::as_str),
                                    Some("state-xyz")
                                );
                                json_resp(
                                    200,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "resultType": "complete",
                                            "content": [{ "type": "text", "text": "env=prod" }]
                                        }
                                    }),
                                )
                            }
                        } else if name == "task_tool" {
                            json_resp(
                                200,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "resultType": "task",
                                        "taskId": "http-task-1",
                                        "status": "working",
                                        "pollIntervalMs": 10
                                    }
                                }),
                            )
                        } else if name == "bad_cap" {
                            json_resp(
                                400,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "error": {
                                        "code": error_code::MISSING_REQUIRED_CLIENT_CAPABILITY,
                                        "message": "missing cap",
                                        "data": { "requiredCapabilities": { "elicitation": { "url": {} } } }
                                    }
                                }),
                            )
                        } else {
                            json_resp(
                                404,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "error": { "code": error_code::METHOD_NOT_FOUND, "message": "not found" }
                                }),
                            )
                        }
                    }
                    "tasks/get" => {
                        let n = task_polls_s.fetch_add(1, Ordering::SeqCst);
                        if n == 0 {
                            json_resp(
                                200,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "resultType": "complete",
                                        "taskId": "http-task-1",
                                        "status": "working",
                                        "pollIntervalMs": 10
                                    }
                                }),
                            )
                        } else {
                            json_resp(
                                200,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "resultType": "complete",
                                        "taskId": "http-task-1",
                                        "status": "completed",
                                        "pollIntervalMs": 10,
                                        "result": {
                                            "resultType": "complete",
                                            "content": [{ "type": "text", "text": "task-ok" }]
                                        }
                                    }
                                }),
                            )
                        }
                    }
                    "resources/read" => {
                        assert_eq!(
                            req.header.get(header::NAME).and_then(|v| v.to_str().ok()),
                            Some("file:///cfg.toml")
                        );
                        json_resp(
                            200,
                            &json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "resultType": "complete",
                                    "contents": [{ "uri": "file:///cfg.toml", "text": "k=v" }],
                                    "ttlMs": 1000,
                                    "cacheScope": "private"
                                }
                            }),
                        )
                    }
                    "prompts/get" => {
                        assert_eq!(
                            req.header.get(header::NAME).and_then(|v| v.to_str().ok()),
                            Some("summarize")
                        );
                        json_resp(
                            200,
                            &json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "resultType": "complete",
                                    "messages": [{ "role": "user", "content": { "type": "text", "text": "hi" } }]
                                }
                            }),
                        )
                    }
                    "subscriptions/listen" => sse_resp(vec![
                        json!({
                            "jsonrpc": "2.0",
                            "method": "notifications/subscriptions/acknowledged",
                            "params": {
                                "notifications": { "resourcesListChanged": true },
                                "_meta": { "io.modelcontextprotocol/subscriptionId": id }
                            }
                        })
                        .to_string(),
                        json!({
                            "jsonrpc": "2.0",
                            "method": "notifications/resources/list_changed",
                            "params": {
                                "_meta": { "io.modelcontextprotocol/subscriptionId": id }
                            }
                        })
                        .to_string(),
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "resultType": "complete",
                                "_meta": { "io.modelcontextprotocol/subscriptionId": id }
                            }
                        })
                        .to_string(),
                    ]),
                    _ => json_resp(
                        404,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": error_code::METHOD_NOT_FOUND, "message": "unknown" }
                        }),
                    ),
                }
            }),
        });

        let token_counter = Arc::new(AtomicUsize::new(1));
        let tc_clone = Arc::clone(&token_counter);
        let cfg = HttpConfig {
            server: "cloud".into(),
            endpoint: "https://mcp.example.test/v2".into(),
            http_client: Some(HttpClient::new(rt)),
            header_provider: Some(Arc::new(move |_| {
                let n = tc_clone.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    let mut h = HeaderMap::new();
                    h.insert(
                        http::header::AUTHORIZATION,
                        HeaderValue::from_str(&format!("Bearer tok-{n}")).unwrap(),
                    );
                    Ok(h)
                })
            })),
            client: ClientConfig {
                input_handler: Some(elicit_handler(
                    ElicitationCapabilities::form_only(),
                    |_, req| {
                        Box::pin(async move {
                            match req {
                                ElicitRequest::Form { .. } => Ok(ElicitResult::accept_form(
                                    BTreeMap::from([("env".into(), json!("prod"))]),
                                )),
                                ElicitRequest::Url { .. } => Ok(ElicitResult::decline()),
                            }
                        })
                    },
                )),
                ..Default::default()
            },
            ..Default::default()
        };

        let client = Client::connect_http(&Ctx::background(), cfg.clone())
            .await
            .expect("http connect");
        assert_eq!(client.server_info().unwrap().name, "cloud-mcp");

        // List tools & invoke with x-mcp-header projection + SSE progress forwarding.
        let tools = client.tools(&Ctx::background()).await.expect("tools");
        let progress = Arc::new(Mutex::new(Vec::<String>::new()));
        let p_clone = Arc::clone(&progress);
        let tc = ToolContext {
            emit: Some(Arc::new(move |info: ProgressInfo| {
                lock(&p_clone).push(info.message);
            })),
            ..Default::default()
        };
        let input =
            serde_json::value::RawValue::from_string(r#"{"region":"us-east1","limit":10}"#.into())
                .unwrap();
        let res = tools[0]
            .call(&Ctx::background(), &input, Some(&tc))
            .await
            .expect("tool call");
        assert_eq!(res.flatten(), "rows=10");
        assert_eq!(lock(&progress).as_slice(), ["scanning"]);

        // A client that never listed the tools sends the same headers.
        let defs = client
            .list_tools(&Ctx::background())
            .await
            .expect("definitions");
        let source: crate::ClientSource = Arc::new(move || {
            let cfg = cfg.clone();
            Box::pin(async move { Client::connect_http(&Ctx::background(), cfg).await })
        });
        let res = crate::mcp::wrap_tools("cloud", defs, &source)[0]
            .call(&Ctx::background(), &input, None)
            .await
            .expect("tool call");
        assert_eq!(res.flatten(), "rows=10");

        // MRTR over stateless HTTP.
        let mrtr = client
            .call_tool(&Ctx::background(), "mrtr_tool", json!({}))
            .await
            .expect("mrtr");
        assert_eq!(mrtr.into_tool_result(None).flatten(), "env=prod");

        // Tasks polling over stateless HTTP.
        let task = client
            .call_tool(&Ctx::background(), "task_tool", json!({}))
            .await
            .expect("task");
        assert_eq!(task.into_tool_result(None).flatten(), "task-ok");

        // HTTP 400 + -32021 error surfaces RpcError in error chain.
        let err = client
            .call_tool(&Ctx::background(), "bad_cap", json!({}))
            .await
            .expect_err("missing cap");
        let rpc = err.as_rpc_error().expect("RpcError in chain");
        assert!(rpc.is_missing_capability());

        // Mcp-Name mirroring for resources/read and prompts/get.
        assert_eq!(
            client
                .read_resource(&Ctx::background(), "file:///cfg.toml")
                .await
                .unwrap()
                .contents
                .len(),
            1
        );
        assert_eq!(
            client
                .get_prompt(&Ctx::background(), "summarize", BTreeMap::new())
                .await
                .unwrap()
                .messages
                .len(),
            1
        );

        // subscriptions/listen over HTTP SSE.
        let mut sub = client
            .subscribe(
                &Ctx::background(),
                SubscriptionFilter {
                    resources_list_changed: Some(true),
                    ..Default::default()
                },
            )
            .await
            .expect("subscribe");
        assert_eq!(sub.acknowledged().resources_list_changed, Some(true));
        let ev = sub.recv(&Ctx::background()).await.expect("ev").expect("ok");
        assert!(matches!(ev, SubscriptionEvent::ResourcesListChanged));
        assert!(
            sub.recv(&Ctx::background()).await.is_none(),
            "graceful SubscriptionsListenResult closes stream"
        );

        // Dynamic auth header provider ran on every request.
        assert!(lock(&seen_auth).len() >= 6);
        assert_eq!(lock(&seen_auth)[0], "Bearer tok-1");
        assert_eq!(lock(&seen_auth)[1], "Bearer tok-2");
    }

    #[tokio::test]
    async fn http_dual_stack_legacy_fallback_tracks_session_id_and_deletes_on_close() {
        let saw_delete = Arc::new(Notify::new());
        let saw_delete_s = Arc::clone(&saw_delete);

        let rt = Arc::new(MockRoundTripper {
            handler: Arc::new(move |req: Request| {
                if req.method == "DELETE" {
                    assert_eq!(
                        req.header
                            .get(header::LEGACY_SESSION_ID)
                            .and_then(|v| v.to_str().ok()),
                        Some("sess-legacy-99")
                    );
                    saw_delete_s.notify_one();
                    return Response {
                        status: 200,
                        header: HeaderMap::new(),
                        body: stream::empty().boxed(),
                    };
                }
                let body: Value = serde_json::from_slice(&req.body).unwrap();
                let id = body.get("id").cloned();
                let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                match method {
                    "server/discover" => json_resp(
                        400,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": {
                                "code": error_code::UNSUPPORTED_PROTOCOL_VERSION,
                                "message": "unsupported",
                                "data": { "supported": [PROTOCOL_VERSION_2025_11_25], "requested": PROTOCOL_VERSION_2_0 }
                            }
                        }),
                    ),
                    "initialize" => {
                        let mut resp = json_resp(
                            200,
                            &json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "protocolVersion": PROTOCOL_VERSION_2025_11_25,
                                    "capabilities": { "tools": {} },
                                    "serverInfo": { "name": "legacy-http", "version": "1.2" }
                                }
                            }),
                        );
                        resp.header.insert(
                            HeaderName::from_static("mcp-session-id"),
                            HeaderValue::from_static("sess-legacy-99"),
                        );
                        resp
                    }
                    "notifications/initialized" => {
                        assert_eq!(
                            req.header
                                .get(header::LEGACY_SESSION_ID)
                                .and_then(|v| v.to_str().ok()),
                            Some("sess-legacy-99")
                        );
                        Response {
                            status: 202,
                            header: HeaderMap::new(),
                            body: stream::empty().boxed(),
                        }
                    }
                    "tools/list" => {
                        assert_eq!(
                            req.header
                                .get(header::LEGACY_SESSION_ID)
                                .and_then(|v| v.to_str().ok()),
                            Some("sess-legacy-99")
                        );
                        assert_eq!(
                            req.header
                                .get(header::PROTOCOL_VERSION)
                                .and_then(|v| v.to_str().ok()),
                            Some(PROTOCOL_VERSION_2025_11_25)
                        );
                        assert!(req.header.get(header::METHOD).is_none());
                        json_resp(
                            200,
                            &json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": { "tools": [{ "name": "ping_tool" }] }
                            }),
                        )
                    }
                    _ => json_resp(404, &json!({})),
                }
            }),
        });

        let client = Client::connect_http(
            &Ctx::background(),
            HttpConfig {
                server: "legacy".into(),
                endpoint: "https://old.example.test/mcp".into(),
                http_client: Some(HttpClient::new(rt)),
                ..Default::default()
            },
        )
        .await
        .expect("legacy http connect");

        assert_eq!(
            client.protocol(),
            NegotiatedProtocol::Legacy1x(PROTOCOL_VERSION_2025_11_25.into())
        );
        let tools = client.tools(&Ctx::background()).await.expect("tools");
        assert_eq!(tools[0].name(), "mcp__legacy__ping_tool");
        client.close().expect("close");
        tokio::time::timeout(Duration::from_secs(5), saw_delete.notified())
            .await
            .expect("closing the client deletes its legacy session");
    }

    /// Serves `app` on `127.0.0.1:0`; returns the port.
    async fn serve(app: impl FnOnce(u16) -> axum::Router) -> u16 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let app = app(port);
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        port
    }

    /// A minimal MCP 2.0 server: `server/discover` succeeds, everything else is -32601.
    async fn discover_only(axum::Json(body): axum::Json<Value>) -> axum::response::Response {
        use axum::response::IntoResponse as _;
        let id = body.get("id").cloned().unwrap_or(json!(1));
        if body.get("method").and_then(Value::as_str) == Some("server/discover") {
            return axum::Json(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "resultType": "complete",
                    "supportedVersions": [PROTOCOL_VERSION_2_0],
                    "capabilities": { "tools": {} },
                    "_meta": {
                        "io.modelcontextprotocol/serverInfo": { "name": "guarded", "version": "1" }
                    }
                }
            }))
            .into_response();
        }
        (
            axum::http::StatusCode::NOT_FOUND,
            axum::Json(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": error_code::METHOD_NOT_FOUND, "message": "not found" }
            })),
        )
            .into_response()
    }

    fn guarded(port: u16, allow_loopback: bool) -> HttpConfig {
        HttpConfig {
            server: "g".into(),
            endpoint: format!("http://127.0.0.1:{port}/mcp"),
            dial_guard: Some(DialGuard { allow_loopback }),
            ..Default::default()
        }
    }

    /// `e` and every source below it, joined with `": "`.
    fn error_chain(e: &dyn std::error::Error) -> String {
        let mut out = e.to_string();
        let mut src = e.source();
        while let Some(s) = src {
            out.push_str(": ");
            out.push_str(&s.to_string());
            src = s.source();
        }
        out
    }

    async fn connect_err(cfg: HttpConfig) -> String {
        match connect_http(&Ctx::background(), cfg).await {
            Ok(_) => panic!("connect should fail"),
            Err(e) => error_chain(&e),
        }
    }

    #[tokio::test]
    async fn dial_guard_refuses_loopback_literal() {
        let port =
            serve(|_| axum::Router::new().route("/mcp", axum::routing::post(discover_only))).await;
        let err = connect_err(guarded(port, false)).await;
        assert!(err.contains("refusing to dial"), "{err}");
        let client = connect_http(&Ctx::background(), guarded(port, true))
            .await
            .expect("loopback allowed");
        assert_eq!(client.server_info().expect("server info").name, "guarded");
    }

    #[tokio::test]
    async fn dial_guard_refuses_off_origin_redirect() {
        let port = serve(|port| {
            axum::Router::new().route(
                "/mcp",
                axum::routing::post(move || async move {
                    (
                        axum::http::StatusCode::TEMPORARY_REDIRECT,
                        [(
                            axum::http::header::LOCATION,
                            format!("http://127.0.0.2:{port}/mcp"),
                        )],
                    )
                }),
            )
        })
        .await;
        let err = connect_err(guarded(port, true)).await;
        assert!(
            err.contains("refusing a redirect to another origin"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn oversized_json_body_is_refused() {
        let port = serve(|_| {
            axum::Router::new().route(
                "/mcp",
                axum::routing::post(|| async {
                    (
                        [(axum::http::header::CONTENT_TYPE, "application/json")],
                        vec![b' '; 9 << 20],
                    )
                }),
            )
        })
        .await;
        let err = connect_err(guarded(port, true)).await;
        assert!(err.contains("exceeds 8388608 bytes"), "{err}");
    }
}
