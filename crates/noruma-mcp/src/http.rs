//! Stateless Streamable HTTP transport for MCP 2.0 (`2026-07-28`), with dual-stack fallback
//! for legacy MCP 1.x Streamable HTTP servers (`Mcp-Session-Id`).

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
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
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::cache::ResponseCache;
use crate::error::{McpError, Result};
use crate::guard::{self, DialGuard};
use crate::mcp::{Client, ClientConfig};
use crate::protocol::{
    NegotiatedProtocol, PROTOCOL_VERSION_2_0, ProtocolMode, RequestId, RpcError, SubscriptionEvent,
    SubscriptionFilter, header, legacy_uses_protocol_header,
};
use crate::transport::{
    CallMeta, IncomingFrame, NotificationRouter, RpcRequest, SubscriptionHandle, Transport,
    attach_progress_token, extract_subscription_id, lock, parse_frame, to_subscription_event,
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
    let transport = Arc::new(HttpTransport {
        endpoint: cfg.endpoint,
        http_client,
        static_headers: cfg.headers,
        header_provider: cfg.header_provider,
        router,
        next_id: AtomicI64::new(1),
        state: Mutex::new(HttpState {
            proto: initial_proto,
            legacy_session_id: None,
            closed: false,
        }),
        closed_token: CancellationToken::new(),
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
}

impl HttpTransport {
    fn alloc_id(&self) -> RequestId {
        RequestId::Int(self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    async fn build_post(
        &self,
        ctx: &Ctx,
        method: &str,
        body: Vec<u8>,
        meta: &CallMeta,
    ) -> Result<Request> {
        let (proto, legacy_sid, closed) = {
            let g = lock(&self.state);
            (g.proto.clone(), g.legacy_session_id.clone(), g.closed)
        };
        if closed {
            return Err(McpError::Transport("mcp http: client closed".into()));
        }

        let mut req = Request::new("POST", &self.endpoint, Bytes::from(body))?;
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

        req.header
            .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        req.header.insert(
            ACCEPT,
            HeaderValue::from_static("application/json, text/event-stream"),
        );

        match &proto {
            NegotiatedProtocol::Stateless2026(ver) => {
                insert_header(&mut req.header, header::PROTOCOL_VERSION, ver)?;
                insert_header(&mut req.header, header::METHOD, method)?;
                if let Some(name) = &meta.mcp_name {
                    insert_header(&mut req.header, header::NAME, name)?;
                }
                for (token, val) in &meta.header_params {
                    let hdr_name = format!("{}{token}", header::PARAM_PREFIX);
                    insert_header(&mut req.header, &hdr_name, val)?;
                }
            }
            NegotiatedProtocol::Legacy1x(ver) => {
                if legacy_uses_protocol_header(ver) {
                    insert_header(&mut req.header, header::PROTOCOL_VERSION, ver)?;
                }
                if let Some(sid) = &legacy_sid {
                    insert_header(&mut req.header, header::LEGACY_SESSION_ID, sid)?;
                }
            }
        }
        Ok(req)
    }

    fn maybe_capture_legacy_session(&self, method: &str, headers: &HeaderMap) {
        if method != "initialize" {
            return;
        }
        if let Some(val) = headers
            .get(header::LEGACY_SESSION_ID)
            .and_then(|v| v.to_str().ok())
            .filter(|s| !s.is_empty())
        {
            lock(&self.state).legacy_session_id = Some(val.to_owned());
        }
    }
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
        mut params: Value,
        meta: CallMeta,
    ) -> BoxFuture<'a, Result<Option<RawJson>>> {
        Box::pin(async move {
            let _progress_guard = meta.on_progress.clone().map(|cb| {
                let (token, guard) = self.router.alloc_progress(cb);
                attach_progress_token(&mut params, &token);
                guard
            });
            let id = self.alloc_id();
            let body = serde_json::to_vec(&RpcRequest::request(&id, method, &params))?;
            let req = self.build_post(ctx, method, body, &meta).await?;
            let mut resp = self.http_client.do_request(ctx, req).await?;

            self.maybe_capture_legacy_session(method, &resp.header);

            if resp.status == 202 {
                return Ok(None);
            }
            if !(200..300).contains(&resp.status) {
                let bytes = read_error_body(&mut resp).await;
                return Err(decode_http_error(resp.status, resp.header, &bytes));
            }

            if is_event_stream(&resp.header) {
                let mut scanner = SseScanner::new(cap_stream(resp.body));
                while let Some(frame) = tokio::select! {
                    biased;
                    next = scanner.next() => next?,
                    () = ctx.done() => return Err(McpError::from_ctx(ctx)),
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
                        IncomingFrame::Response(rpc) if rpc.id == id => {
                            return match rpc.error {
                                Some(e) => Err(McpError::Rpc(e)),
                                None => Ok(rpc.result),
                            };
                        }
                        _ => {}
                    }
                }
                return Err(McpError::Http(
                    "mcp http: SSE response stream closed before JSON-RPC response".into(),
                ));
            }

            let bytes = read_capped(&mut resp).await?;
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
            let req = self
                .build_post(ctx, method, body, &CallMeta::default())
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
            let req = self
                .build_post(ctx, "subscriptions/listen", body, &CallMeta::default())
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
                let bytes = resp.read_all_lossy().await;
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
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            let endpoint = self.endpoint.clone();
            let client = self.http_client.clone();
            let static_headers = self.static_headers.clone();
            let provider = self.header_provider.clone();
            handle.spawn(async move {
                let (ctx, _cancel) = Ctx::background().with_timeout(Duration::from_secs(2));
                if let Ok(mut req) = Request::new("DELETE", &endpoint, Bytes::new()) {
                    for (k, v) in &static_headers {
                        req.header.append(k.clone(), v.clone());
                    }
                    if let Some(p) = &provider
                        && let Ok(dynamic) = p(&ctx).await
                    {
                        for (k, v) in dynamic {
                            if let Some(name) = k {
                                req.header.insert(name, v);
                            }
                        }
                    }
                    let _ = insert_header(&mut req.header, header::LEGACY_SESSION_ID, &sid);
                    let _ = client.do_request(&ctx, req).await;
                }
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use noruma_llm::context::RoundTripper;
    use noruma_tool::tool::{ProgressInfo, ToolContext};
    use serde_json::json;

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

        let client = Client::connect_http(&Ctx::background(), cfg)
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
        let saw_delete = Arc::new(AtomicBool::new(false));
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
                    saw_delete_s.store(true, Ordering::SeqCst);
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
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(saw_delete.load(Ordering::SeqCst));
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
