//! MCP 2.0 (`2026-07-28`) client, dual-stack 1.x fallback, MRTR/elicitation, tasks extension,
//! subscriptions, tool naming (`mcp__<server>__<tool>`), and in-process tool servers.

use std::collections::{BTreeMap, HashSet};
use std::future::ready;
use std::mem::DropGuard;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use noruma_llm::context::{BoxFuture, Ctx};
use noruma_permission::Decision;
use noruma_tool::helpers::capture;
use noruma_tool::schema::{self, Schema};
use noruma_tool::sys::Sys;
use noruma_tool::tool::{self, BoolFn, Spec, Tool, ToolContext, ToolResult};
use serde::de::DeserializeOwned;
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::cache::ResponseCache;
use crate::error::{McpError, Result};
use crate::http::{HttpConfig, connect_http};
use crate::protocol::{
    CacheScope, CallOutcome, CallToolResult, ClientCapabilities, CompleteResult,
    CompletionArgument, CompletionContext, CompletionRef, CreateTaskResult, DiscoverResult,
    ElicitRequest, ElicitResult, ElicitationCapabilities, GetPromptOutcome, GetPromptResult,
    GetTaskResult, Icon, Implementation, InputRequest, InputResponse, LEGACY_PROTOCOL_VERSIONS,
    LegacyInitializeResult, ListPromptsResult, ListResourceTemplatesResult, ListResourcesResult,
    ListToolsResult, NegotiatedProtocol, PROTOCOL_VERSION_2_0, PROTOCOL_VERSION_2025_11_25, Prompt,
    ProtocolMode, ReadResourceOutcome, ReadResourceResult, RequestId, Resource, ResourceTemplate,
    SUPPORTED_PROTOCOL_VERSIONS, ServerCapabilities, SubscriptionEvent, SubscriptionFilter,
    TaskStatus, ToolAnnotations, ToolCallOutcome, ToolDef, decode_discover, decode_or_default,
    decode_outcome, error_code, extension, is_stateless_v2_version, meta_key,
    project_header_params, select_protocol_version,
};
use crate::stdio::{StdioConfig, connect_stdio, connect_stdio_with};
use crate::transport::{CallMeta, SubscriptionHandle, Transport, lock};

pub use crate::protocol::RpcError;

/// Longest tool name built: providers take 128 characters, one of which their adapters use.
const MAX_TOOL_NAME: usize = 127;

/// Builds the three-segment MCP tool name `mcp__<server>__<name>`.
///
/// Model providers refuse a whole request over one tool name outside `[a-zA-Z0-9_-]`, which MCP
/// allows (`admin.tools.list`): other characters become `_`, and an overlong name is cut and
/// ends in a hash of the whole.
pub fn tool_name(server: &str, name: &str) -> String {
    let raw = format!("mcp__{server}__{name}");
    let mut out: String = raw
        .chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '_' | '-' => c,
            _ => '_',
        })
        .collect();
    if out.len() > MAX_TOOL_NAME {
        // FNV-1a: the name must not change between builds.
        let hash = raw.bytes().fold(0x811c_9dc5_u32, |h, b| {
            (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
        });
        out.truncate(MAX_TOOL_NAME - 9);
        out.push_str(&format!("_{hash:08x}"));
    }
    out
}

/// `schema` as providers accept a tool's input schema: `type` is `object`, and no combinator at
/// the top level (the server still validates its own arguments).
fn provider_schema(schema: Option<Schema>) -> Schema {
    let mut schema = schema.unwrap_or_default();
    if schema.get("type").and_then(Value::as_str) != Some("object") {
        schema.insert("type".into(), schema::s("object"));
    }
    for combinator in ["oneOf", "anyOf", "allOf"] {
        schema.remove(combinator);
    }
    schema
}

// ---------------------------------------------------------------- In-process tool servers

/// Async handler for a simple text in-process MCP tool.
pub type Handler =
    Arc<dyn for<'a> Fn(&'a Ctx, &'a RawValue) -> BoxFuture<'a, Result<String>> + Send + Sync>;

/// Wraps a closure as a [`Handler`].
pub fn handler<F>(f: F) -> Handler
where
    F: for<'a> Fn(&'a Ctx, &'a RawValue) -> BoxFuture<'a, Result<String>> + Send + Sync + 'static,
{
    Arc::new(f)
}

/// Async handler for an MCP 2.0 in-process tool returning a rich [`CallToolResult`].
pub type RichHandler = Arc<
    dyn for<'a> Fn(&'a Ctx, &'a RawValue) -> BoxFuture<'a, Result<CallToolResult>> + Send + Sync,
>;

/// Wraps a closure as a [`RichHandler`].
pub fn rich_handler<F>(f: F) -> RichHandler
where
    F: for<'a> Fn(&'a Ctx, &'a RawValue) -> BoxFuture<'a, Result<CallToolResult>>
        + Send
        + Sync
        + 'static,
{
    Arc::new(f)
}

/// Native tool exposed under the MCP naming convention (backward-compatible simple form).
#[derive(Clone)]
pub struct InProcessTool {
    pub name: String,
    pub description: String,
    pub schema: Option<Schema>,
    pub handler: Handler,
}

/// Exposes `tools` as `mcp__<server>__<name>` tools requiring user approval.
pub fn in_process_server(server: &str, tools: &[InProcessTool]) -> Vec<Tool> {
    tools
        .iter()
        .map(|it| {
            let full = tool_name(server, &it.name);
            let ask = format!("call MCP tool {full}?");
            let h = Arc::clone(&it.handler);
            tool::build(Spec {
                name: full,
                description: it.description.clone(),
                prompt: String::new(),
                schema: it.schema.clone(),
                read_only: None,
                concurrent: None,
                permissions: Some(Arc::new(move |_, _, _| Decision::ask(ask.as_str()))),
                run: tool::run_fn(move |ctx, input, tc| {
                    let h = Arc::clone(&h);
                    Box::pin(async move {
                        Ok(match h(ctx, input).await {
                            Err(e) => ToolResult::error(format!("Error: {e}")),
                            Ok(text) => ToolResult::text(capture(tc, &text)),
                        })
                    })
                }),
                raw_input: false,
            })
        })
        .collect()
}

/// Rich MCP 2.0 in-process tool declaration supporting annotations, `outputSchema`, `icons`,
/// and multi-block / `structuredContent` results.
#[derive(Clone)]
pub struct InProcessToolSpec {
    pub name: String,
    pub title: Option<String>,
    pub description: String,
    pub input_schema: Option<Schema>,
    pub output_schema: Option<Value>,
    pub annotations: Option<ToolAnnotations>,
    pub icons: Option<Vec<Icon>>,
    /// Fail-closed by default (`false`). When `true`, `annotations.read_only_hint` and
    /// `annotations.idempotent_hint` are forwarded to `noruma-tool`.
    pub trust_annotations: bool,
    pub handler: RichHandler,
}

impl InProcessToolSpec {
    /// Converts this spec's metadata into a wire [`ToolDef`].
    pub fn to_tool_def(&self) -> ToolDef {
        ToolDef {
            name: self.name.clone(),
            title: self.title.clone(),
            description: self.description.clone(),
            input_schema: self.input_schema.clone(),
            output_schema: self.output_schema.clone(),
            annotations: self.annotations.clone(),
            execution: None,
            icons: self.icons.clone(),
            meta: None,
        }
    }
}

/// Builder for an MCP 2.0 in-process tool server.
pub struct InProcessServer {
    server: String,
    tools: Vec<InProcessToolSpec>,
}

impl InProcessServer {
    /// Creates an empty in-process MCP server named `server`.
    pub fn new(server: impl Into<String>) -> Self {
        Self {
            server: server.into(),
            tools: Vec::new(),
        }
    }

    /// Registers a rich MCP 2.0 tool.
    pub fn tool(mut self, spec: InProcessToolSpec) -> Self {
        self.tools.push(spec);
        self
    }

    /// Registers a simple text [`InProcessTool`].
    pub fn simple_tool(self, it: InProcessTool) -> Self {
        let h = Arc::clone(&it.handler);
        self.tool(InProcessToolSpec {
            name: it.name,
            title: None,
            description: it.description,
            input_schema: it.schema,
            output_schema: None,
            annotations: None,
            icons: None,
            trust_annotations: false,
            handler: rich_handler(move |ctx, input| {
                let h = Arc::clone(&h);
                Box::pin(async move {
                    let text = h(ctx, input).await?;
                    Ok(CallToolResult {
                        content: vec![crate::protocol::ContentBlock::text(text)],
                        ..Default::default()
                    })
                })
            }),
        })
    }

    /// Returns MCP 2.0 [`ToolDef`] descriptors for all registered tools.
    pub fn tool_defs(&self) -> Vec<ToolDef> {
        self.tools
            .iter()
            .map(InProcessToolSpec::to_tool_def)
            .collect()
    }

    /// Builds `noruma_tool::tool::Tool` adapters named `mcp__<server>__<tool>`.
    pub fn build(self) -> Vec<Tool> {
        self.tools
            .into_iter()
            .map(|spec| {
                let full = tool_name(&self.server, &spec.name);
                let ask = format!("call MCP tool {full}?");
                let (read_only, concurrent) =
                    annotation_predicates(spec.trust_annotations, spec.annotations.as_ref());
                let h = Arc::clone(&spec.handler);
                tool::build(Spec {
                    name: full,
                    description: spec.description,
                    prompt: String::new(),
                    schema: spec.input_schema,
                    read_only,
                    concurrent,
                    permissions: Some(Arc::new(move |_, _, _| Decision::ask(ask.as_str()))),
                    run: tool::run_fn(move |ctx, input, tc| {
                        let h = Arc::clone(&h);
                        Box::pin(async move {
                            Ok(match h(ctx, input).await {
                                Err(e) => ToolResult::error(format!("Error: {e}")),
                                Ok(res) => res.into_tool_result(tc),
                            })
                        })
                    }),
                    raw_input: false,
                })
            })
            .collect()
    }
}

fn annotation_predicates(
    trust: bool,
    annotations: Option<&ToolAnnotations>,
) -> (Option<BoolFn>, Option<BoolFn>) {
    if !trust {
        return (None, None);
    }
    let Some(ann) = annotations else {
        return (None, None);
    };
    let ro = ann.read_only_hint.unwrap_or(false);
    let conc = ro && ann.idempotent_hint.unwrap_or(false);
    let read_only = if ro { tool::always() } else { None };
    let concurrent = if conc { tool::always() } else { None };
    (read_only, concurrent)
}

// ---------------------------------------------------------------- Host hooks & client config

/// Transport close hook behind [`Client`].
pub trait Closer: Send + Sync {
    fn close(&self) -> Result<()>;
}

/// Host handler fulfilling server-initiated Multi Round-Trip Requests (MRTR) and task
/// `input_required` prompts (primarily form and URL elicitation).
pub trait InputHandler: Send + Sync {
    /// Elicitation modes advertised in `_meta["io.modelcontextprotocol/clientCapabilities"]`.
    fn capabilities(&self) -> ElicitationCapabilities {
        ElicitationCapabilities::both()
    }

    /// Handles an `elicitation/create` request (form or URL mode).
    fn elicit<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: ElicitRequest,
    ) -> BoxFuture<'a, Result<ElicitResult>>;

    /// Dispatches any [`InputRequest`]; defaults to routing `elicitation/create` to
    /// [`Self::elicit`] and rejecting unsupported methods.
    fn handle_input<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: InputRequest,
    ) -> BoxFuture<'a, Result<InputResponse>> {
        Box::pin(async move {
            match req {
                InputRequest::Elicit(e) => self.elicit(ctx, e).await.map(InputResponse::Elicit),
                InputRequest::Raw { method, .. } => Err(McpError::Protocol(format!(
                    "mcp: unsupported server input request method {method:?}"
                ))),
            }
        })
    }
}

struct ClosureElicitHandler<F> {
    caps: ElicitationCapabilities,
    f: F,
}

impl<F> InputHandler for ClosureElicitHandler<F>
where
    F: for<'a> Fn(&'a Ctx, ElicitRequest) -> BoxFuture<'a, Result<ElicitResult>>
        + Send
        + Sync
        + 'static,
{
    fn capabilities(&self) -> ElicitationCapabilities {
        self.caps.clone()
    }

    fn elicit<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: ElicitRequest,
    ) -> BoxFuture<'a, Result<ElicitResult>> {
        (self.f)(ctx, req)
    }
}

/// Wraps a closure as an [`InputHandler`] advertising `capabilities`.
pub fn elicit_handler<F>(capabilities: ElicitationCapabilities, f: F) -> Arc<dyn InputHandler>
where
    F: for<'a> Fn(&'a Ctx, ElicitRequest) -> BoxFuture<'a, Result<ElicitResult>>
        + Send
        + Sync
        + 'static,
{
    Arc::new(ClosureElicitHandler {
        caps: capabilities,
        f,
    })
}

/// Configuration for an MCP 2.0 [`Client`].
#[derive(Clone)]
pub struct ClientConfig {
    /// Client identity sent in `_meta["io.modelcontextprotocol/clientInfo"]` (v2) or
    /// `initialize.params.clientInfo` (v1).
    pub client_info: Implementation,
    /// Protocol negotiation mode (defaults to [`ProtocolMode::Auto`]).
    pub protocol_mode: ProtocolMode,
    /// Additional client capabilities / extensions advertised to servers.
    pub capabilities: ClientCapabilities,
    /// Optional host callback for MRTR & task `input_required` elicitation prompts.
    pub input_handler: Option<Arc<dyn InputHandler>>,
    /// Advertise and transparently poll `io.modelcontextprotocol/tasks` background tasks.
    pub enable_tasks: bool,
    /// Security toggle: when `false` (default, fail-closed), remote `ToolAnnotations` do NOT
    /// mark tools read-only or concurrency-safe. Set `true` only for trusted servers.
    pub trust_annotations: bool,
    /// Enable client-side `ttlMs` caching for `CacheableResult` endpoints (default `true`).
    pub cache_enabled: bool,
    /// Safety cap on MRTR `input_required` retries per call (default `16`).
    pub max_round_trips: usize,
    /// Safety cap on cursor pagination pages per `list_*` call (default `1_000`).
    pub max_pages: usize,
    /// Fallback task polling interval when a server returns `pollIntervalMs == 0` (default `500ms`).
    pub default_poll_interval: Duration,
    /// Upper clamp on server-suggested `pollIntervalMs` (default `30s`).
    pub max_poll_interval: Duration,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            client_info: Implementation {
                name: "noruma".into(),
                version: env!("CARGO_PKG_VERSION").into(),
                ..Default::default()
            },
            protocol_mode: ProtocolMode::Auto,
            capabilities: ClientCapabilities::default(),
            input_handler: None,
            enable_tasks: true,
            trust_annotations: false,
            cache_enabled: true,
            max_round_trips: 16,
            max_pages: 1_000,
            default_poll_interval: Duration::from_millis(500),
            max_poll_interval: Duration::from_secs(30),
        }
    }
}

impl ClientConfig {
    fn effective_capabilities(&self) -> ClientCapabilities {
        let mut caps = self.capabilities.clone();
        if let Some(h) = &self.input_handler {
            let ec = h.capabilities();
            if !ec.is_empty() && caps.elicitation.is_none() {
                caps.elicitation = Some(ec);
            }
        }
        if self.enable_tasks {
            caps.extensions
                .get_or_insert_with(BTreeMap::new)
                .entry(extension::TASKS.to_owned())
                .or_insert_with(|| json!({}));
        }
        caps
    }

    fn effective_legacy_capabilities(&self) -> ClientCapabilities {
        // Legacy 1.x servers send server-initiated JSON-RPC requests for elicitation; our
        // InputHandler serves MCP 2.0 MRTR (`input_required`), so do not advertise `elicitation`
        // during legacy `initialize` to avoid server-initiated request deadlocks.
        let mut caps = self.effective_capabilities();
        caps.elicitation = None;
        caps
    }
}

// ---------------------------------------------------------------- Subscriptions handle

/// Active `subscriptions/listen` notification stream returned by [`Client::subscribe`].
///
/// Dropping or closing a `Subscription` automatically cancels it on the server (via closing the
/// HTTP SSE stream on Streamable HTTP, or sending `notifications/cancelled` over `stdio`).
pub struct Subscription {
    id: RequestId,
    acknowledged: SubscriptionFilter,
    rx: tokio::sync::mpsc::Receiver<Result<SubscriptionEvent>>,
    cancel: Option<Box<dyn FnOnce() + Send>>,
}

impl Subscription {
    fn from_handle(h: SubscriptionHandle) -> Self {
        Self {
            id: h.id,
            acknowledged: h.acknowledged,
            rx: h.rx,
            cancel: h.cancel,
        }
    }

    /// The `io.modelcontextprotocol/subscriptionId` assigned to this stream.
    pub fn id(&self) -> &RequestId {
        &self.id
    }

    /// Subset of requested notification filters confirmed by the server in
    /// `notifications/subscriptions/acknowledged`.
    pub fn acknowledged(&self) -> &SubscriptionFilter {
        &self.acknowledged
    }

    /// Receives the next notification event, or `None` when the server closes the stream
    /// gracefully. Returns `Some(Err(McpError::Ctx(_)))` if `ctx` cancels while waiting.
    pub async fn recv(&mut self, ctx: &Ctx) -> Option<Result<SubscriptionEvent>> {
        tokio::select! {
            biased;
            item = self.rx.recv() => item,
            () = ctx.done() => Some(Err(McpError::from_ctx(ctx))),
        }
    }

    /// Explicitly closes and cancels this subscription stream.
    pub fn close(mut self) {
        if let Some(cancel) = self.cancel.take() {
            cancel();
        }
    }
}

impl Drop for Subscription {
    fn drop(&mut self) {
        if let Some(cancel) = self.cancel.take() {
            cancel();
        }
    }
}

// ---------------------------------------------------------------- Connected MCP client

struct ClientState {
    protocol: NegotiatedProtocol,
    server_info: Option<Implementation>,
    server_capabilities: Option<ServerCapabilities>,
    server_instructions: Option<String>,
}

struct ClientInner {
    server: String,
    transport: Arc<dyn Transport>,
    cache: Arc<ResponseCache>,
    cfg: ClientConfig,
    state: Mutex<ClientState>,
}

/// Connected MCP client speaking MCP 2.0 (`2026-07-28`) with optional dual-stack legacy 1.x
/// fallback over `stdio` or stateless Streamable HTTP.
#[derive(Clone)]
pub struct Client {
    inner: Arc<ClientInner>,
}

impl Client {
    /// Connects to a remote MCP server over stateless Streamable HTTP and completes protocol
    /// negotiation.
    pub async fn connect_http(ctx: &Ctx, cfg: HttpConfig) -> Result<Self> {
        connect_http(ctx, cfg).await
    }

    /// Spawns a local MCP stdio server subprocess using [`StdioConfig`] and completes protocol
    /// negotiation.
    pub async fn connect_stdio(ctx: &Ctx, cfg: StdioConfig) -> Result<Self> {
        connect_stdio(ctx, cfg).await
    }

    /// [`Client::connect_stdio`] reading environment and `PATH` from `sys`.
    pub async fn connect_stdio_with(sys: &dyn Sys, ctx: &Ctx, cfg: StdioConfig) -> Result<Self> {
        connect_stdio_with(sys, ctx, cfg).await
    }

    pub(crate) fn from_parts(
        server: String,
        transport: Arc<dyn Transport>,
        cache: Arc<ResponseCache>,
        cfg: ClientConfig,
    ) -> Self {
        let initial_proto = match &cfg.protocol_mode {
            ProtocolMode::Legacy(v) => NegotiatedProtocol::Legacy1x(v.clone()),
            ProtocolMode::Auto | ProtocolMode::Stateless2026 => {
                NegotiatedProtocol::Stateless2026(PROTOCOL_VERSION_2_0.to_owned())
            }
        };
        Self {
            inner: Arc::new(ClientInner {
                server,
                transport,
                cache,
                cfg,
                state: Mutex::new(ClientState {
                    protocol: initial_proto,
                    server_info: None,
                    server_capabilities: None,
                    server_instructions: None,
                }),
            }),
        }
    }

    pub(crate) async fn handshake(&self, ctx: &Ctx) -> Result<()> {
        self.inner.handshake(ctx).await
    }

    /// Active protocol version and mode negotiated with the server.
    pub fn protocol(&self) -> NegotiatedProtocol {
        lock(&self.inner.state).protocol.clone()
    }

    /// Server identity returned by `server/discover` or legacy `initialize`.
    pub fn server_info(&self) -> Option<Implementation> {
        lock(&self.inner.state).server_info.clone()
    }

    /// Server capabilities returned by `server/discover` or legacy `initialize`.
    pub fn server_capabilities(&self) -> Option<ServerCapabilities> {
        lock(&self.inner.state).server_capabilities.clone()
    }

    /// Natural-language server instructions returned by `server/discover` or legacy `initialize`.
    pub fn server_instructions(&self) -> Option<String> {
        lock(&self.inner.state).server_instructions.clone()
    }

    /// Queries server capabilities and identity via `server/discover` (serving from the `ttlMs`
    /// cache when fresh).
    pub async fn discover(&self, ctx: &Ctx) -> Result<DiscoverResult> {
        if let Some(cached) = self.inner.cache.get_discover() {
            return Ok(cached);
        }
        self.discover_fresh(ctx).await
    }

    /// Calls `server/discover` bypassing any cached entry and refreshing cached server metadata.
    pub async fn discover_fresh(&self, ctx: &Ctx) -> Result<DiscoverResult> {
        let params = self.inner.with_meta(json!({}));
        let raw = self
            .inner
            .transport
            .call(ctx, "server/discover", params, CallMeta::default())
            .await?;
        let res = decode_discover(raw.as_deref())?;
        self.inner.update_server_metadata(&res);
        self.inner
            .cache
            .put_discover(res.clone(), res.ttl_ms, res.cache_scope);
        Ok(res)
    }

    /// Fetches a single page of `tools/list`.
    pub async fn list_tools_page(
        &self,
        ctx: &Ctx,
        cursor: Option<&str>,
    ) -> Result<ListToolsResult> {
        let mut params = Map::new();
        if let Some(c) = cursor {
            params.insert("cursor".into(), Value::String(c.to_owned()));
        }
        let params = self.inner.with_meta(Value::Object(params));
        let raw = self
            .inner
            .transport
            .call(ctx, "tools/list", params, CallMeta::default())
            .await?;
        let res: ListToolsResult = decode_or_default(raw.as_deref())?;
        self.inner.cache.record_tool_header_params(&res.tools);
        Ok(res)
    }

    /// Lists all remote tools across all pages (serving from the `ttlMs` cache when fresh).
    pub async fn list_tools(&self, ctx: &Ctx) -> Result<Vec<ToolDef>> {
        if let Some(cached) = self.inner.cache.get_tools() {
            return Ok(cached);
        }
        let epoch = self.inner.cache.epoch();
        let mut all = Vec::new();
        let mut cursor: Option<String> = None;
        let mut min_ttl: Option<u64> = None;
        let mut scope = CacheScope::Public;
        for _ in 0..self.inner.cfg.max_pages {
            let page = self.list_tools_page(ctx, cursor.as_deref()).await?;
            min_ttl = Some(min_ttl.map_or(page.ttl_ms, |m| m.min(page.ttl_ms)));
            if page.cache_scope == CacheScope::Private {
                scope = CacheScope::Private;
            }
            all.extend(page.tools);
            cursor = page.next_cursor.filter(|v| !v.is_empty());
            if cursor.is_none() {
                break;
            }
        }
        if cursor.is_some() || self.inner.cfg.max_pages == 0 {
            return Err(McpError::Protocol(
                "mcp: max_pages reached before end of list".into(),
            ));
        }
        if self.inner.cache.epoch() == epoch {
            self.inner
                .cache
                .put_tools(all.clone(), min_ttl.unwrap_or(0), scope);
        }
        Ok(all)
    }

    /// Discovers remote tools (auto-paginated & cached per `ttlMs`) and wraps each as a [`Tool`].
    pub async fn tools(&self, ctx: &Ctx) -> Result<Vec<Tool>> {
        Ok(self.wrap_tools(self.list_tools(ctx).await?))
    }

    /// Wraps definitions listed by [`Client::list_tools`] as [`Tool`]s. Of two whose
    /// [`tool_name`] is the same, which providers refuse, the first is kept.
    pub fn wrap_tools(&self, defs: Vec<ToolDef>) -> Vec<Tool> {
        let client = self.clone();
        let source: ClientSource = Arc::new(move || Box::pin(ready(Ok(client.clone()))));
        let trusted = self.inner.cfg.trust_annotations;
        wrap_all(&self.inner.server, defs, trusted, &source)
    }

    /// Sends one raw `tools/call` round-trip without automatically resolving MRTR or tasks.
    pub async fn call_tool_raw(
        &self,
        ctx: &Ctx,
        name: &str,
        arguments: Value,
    ) -> Result<ToolCallOutcome> {
        let meta = self.inner.tool_call_meta(name, &arguments, None)?;
        let params = self.inner.with_meta(json!({
            "name": name,
            "arguments": arguments,
        }));
        let raw = self
            .inner
            .transport
            .call(ctx, "tools/call", params, meta)
            .await?;
        decode_outcome(raw.as_deref())
    }

    /// Invokes a remote tool, transparently resolving MRTR (`input_required`) and background
    /// tasks (`io.modelcontextprotocol/tasks`).
    pub async fn call_tool(
        &self,
        ctx: &Ctx,
        name: &str,
        arguments: Value,
    ) -> Result<CallToolResult> {
        self.inner
            .call_tool_with_context(ctx, name, arguments, None)
            .await
    }

    /// Fetches a single page of `resources/list`.
    pub async fn list_resources_page(
        &self,
        ctx: &Ctx,
        cursor: Option<&str>,
    ) -> Result<ListResourcesResult> {
        let mut params = Map::new();
        if let Some(c) = cursor {
            params.insert("cursor".into(), Value::String(c.to_owned()));
        }
        let params = self.inner.with_meta(Value::Object(params));
        let raw = self
            .inner
            .transport
            .call(ctx, "resources/list", params, CallMeta::default())
            .await?;
        decode_or_default(raw.as_deref())
    }

    /// Lists all server resources across all pages (cached per `ttlMs`).
    pub async fn list_resources(&self, ctx: &Ctx) -> Result<Vec<Resource>> {
        if let Some(cached) = self.inner.cache.get_resources() {
            return Ok(cached);
        }
        let epoch = self.inner.cache.epoch();
        let mut all = Vec::new();
        let mut cursor: Option<String> = None;
        let mut min_ttl: Option<u64> = None;
        let mut scope = CacheScope::Public;
        for _ in 0..self.inner.cfg.max_pages {
            let page = self.list_resources_page(ctx, cursor.as_deref()).await?;
            min_ttl = Some(min_ttl.map_or(page.ttl_ms, |m| m.min(page.ttl_ms)));
            if page.cache_scope == CacheScope::Private {
                scope = CacheScope::Private;
            }
            all.extend(page.resources);
            cursor = page.next_cursor.filter(|v| !v.is_empty());
            if cursor.is_none() {
                break;
            }
        }
        if cursor.is_some() || self.inner.cfg.max_pages == 0 {
            return Err(McpError::Protocol(
                "mcp: max_pages reached before end of list".into(),
            ));
        }
        if self.inner.cache.epoch() == epoch {
            self.inner
                .cache
                .put_resources(all.clone(), min_ttl.unwrap_or(0), scope);
        }
        Ok(all)
    }

    /// Fetches a single page of `resources/templates/list`.
    pub async fn list_resource_templates_page(
        &self,
        ctx: &Ctx,
        cursor: Option<&str>,
    ) -> Result<ListResourceTemplatesResult> {
        let mut params = Map::new();
        if let Some(c) = cursor {
            params.insert("cursor".into(), Value::String(c.to_owned()));
        }
        let params = self.inner.with_meta(Value::Object(params));
        let raw = self
            .inner
            .transport
            .call(ctx, "resources/templates/list", params, CallMeta::default())
            .await?;
        decode_or_default(raw.as_deref())
    }

    /// Lists all resource URI templates across all pages (cached per `ttlMs`).
    pub async fn list_resource_templates(&self, ctx: &Ctx) -> Result<Vec<ResourceTemplate>> {
        if let Some(cached) = self.inner.cache.get_resource_templates() {
            return Ok(cached);
        }
        let epoch = self.inner.cache.epoch();
        let mut all = Vec::new();
        let mut cursor: Option<String> = None;
        let mut min_ttl: Option<u64> = None;
        let mut scope = CacheScope::Public;
        for _ in 0..self.inner.cfg.max_pages {
            let page = self
                .list_resource_templates_page(ctx, cursor.as_deref())
                .await?;
            min_ttl = Some(min_ttl.map_or(page.ttl_ms, |m| m.min(page.ttl_ms)));
            if page.cache_scope == CacheScope::Private {
                scope = CacheScope::Private;
            }
            all.extend(page.resource_templates);
            cursor = page.next_cursor.filter(|v| !v.is_empty());
            if cursor.is_none() {
                break;
            }
        }
        if cursor.is_some() || self.inner.cfg.max_pages == 0 {
            return Err(McpError::Protocol(
                "mcp: max_pages reached before end of list".into(),
            ));
        }
        if self.inner.cache.epoch() == epoch {
            self.inner
                .cache
                .put_resource_templates(all.clone(), min_ttl.unwrap_or(0), scope);
        }
        Ok(all)
    }

    /// Sends one raw `resources/read` round-trip without automatically resolving MRTR or tasks.
    pub async fn read_resource_raw(&self, ctx: &Ctx, uri: &str) -> Result<ReadResourceOutcome> {
        let params = self.inner.with_meta(json!({ "uri": uri }));
        let meta = CallMeta {
            mcp_name: Some(uri.to_owned()),
            ..Default::default()
        };
        let raw = self
            .inner
            .transport
            .call(ctx, "resources/read", params, meta)
            .await?;
        decode_outcome(raw.as_deref())
    }

    /// Reads a resource by `uri` (cached per `ttlMs`, transparently resolving MRTR and tasks).
    pub async fn read_resource(&self, ctx: &Ctx, uri: &str) -> Result<ReadResourceResult> {
        if let Some(cached) = self.inner.cache.get_resource_read(uri) {
            return Ok(cached);
        }
        let epoch = self.inner.cache.epoch();
        let meta = CallMeta {
            mcp_name: Some(uri.to_owned()),
            ..Default::default()
        };
        let res: ReadResourceResult = self
            .inner
            .execute_with_mrtr_and_tasks(ctx, "resources/read", json!({ "uri": uri }), meta, None)
            .await?;
        if self.inner.cache.epoch() == epoch {
            self.inner
                .cache
                .put_resource_read(uri, res.clone(), res.ttl_ms, res.cache_scope);
        }
        Ok(res)
    }

    /// Fetches a single page of `prompts/list`.
    pub async fn list_prompts_page(
        &self,
        ctx: &Ctx,
        cursor: Option<&str>,
    ) -> Result<ListPromptsResult> {
        let mut params = Map::new();
        if let Some(c) = cursor {
            params.insert("cursor".into(), Value::String(c.to_owned()));
        }
        let params = self.inner.with_meta(Value::Object(params));
        let raw = self
            .inner
            .transport
            .call(ctx, "prompts/list", params, CallMeta::default())
            .await?;
        decode_or_default(raw.as_deref())
    }

    /// Lists all server prompts across all pages (cached per `ttlMs`).
    pub async fn list_prompts(&self, ctx: &Ctx) -> Result<Vec<Prompt>> {
        if let Some(cached) = self.inner.cache.get_prompts() {
            return Ok(cached);
        }
        let epoch = self.inner.cache.epoch();
        let mut all = Vec::new();
        let mut cursor: Option<String> = None;
        let mut min_ttl: Option<u64> = None;
        let mut scope = CacheScope::Public;
        for _ in 0..self.inner.cfg.max_pages {
            let page = self.list_prompts_page(ctx, cursor.as_deref()).await?;
            min_ttl = Some(min_ttl.map_or(page.ttl_ms, |m| m.min(page.ttl_ms)));
            if page.cache_scope == CacheScope::Private {
                scope = CacheScope::Private;
            }
            all.extend(page.prompts);
            cursor = page.next_cursor.filter(|v| !v.is_empty());
            if cursor.is_none() {
                break;
            }
        }
        if cursor.is_some() || self.inner.cfg.max_pages == 0 {
            return Err(McpError::Protocol(
                "mcp: max_pages reached before end of list".into(),
            ));
        }
        if self.inner.cache.epoch() == epoch {
            self.inner
                .cache
                .put_prompts(all.clone(), min_ttl.unwrap_or(0), scope);
        }
        Ok(all)
    }

    /// Sends one raw `prompts/get` round-trip without automatically resolving MRTR or tasks.
    pub async fn get_prompt_raw(
        &self,
        ctx: &Ctx,
        name: &str,
        arguments: BTreeMap<String, String>,
    ) -> Result<GetPromptOutcome> {
        let mut base = Map::new();
        base.insert("name".into(), Value::String(name.to_owned()));
        if !arguments.is_empty() {
            base.insert("arguments".into(), serde_json::to_value(arguments)?);
        }
        let params = self.inner.with_meta(Value::Object(base));
        let meta = CallMeta {
            mcp_name: Some(name.to_owned()),
            ..Default::default()
        };
        let raw = self
            .inner
            .transport
            .call(ctx, "prompts/get", params, meta)
            .await?;
        decode_outcome(raw.as_deref())
    }

    /// Renders a server prompt template by `name` (transparently resolving MRTR and tasks).
    pub async fn get_prompt(
        &self,
        ctx: &Ctx,
        name: &str,
        arguments: BTreeMap<String, String>,
    ) -> Result<GetPromptResult> {
        let mut base = Map::new();
        base.insert("name".into(), Value::String(name.to_owned()));
        if !arguments.is_empty() {
            base.insert("arguments".into(), serde_json::to_value(arguments)?);
        }
        let meta = CallMeta {
            mcp_name: Some(name.to_owned()),
            ..Default::default()
        };
        self.inner
            .execute_with_mrtr_and_tasks(ctx, "prompts/get", Value::Object(base), meta, None)
            .await
    }

    /// Requests autocompletion candidates for a prompt argument or resource template variable
    /// (`completion/complete`).
    pub async fn complete(
        &self,
        ctx: &Ctx,
        reference: CompletionRef,
        argument: CompletionArgument,
        context: Option<CompletionContext>,
    ) -> Result<CompleteResult> {
        let mut base = Map::new();
        base.insert("ref".into(), serde_json::to_value(reference)?);
        base.insert("argument".into(), serde_json::to_value(argument)?);
        if let Some(c) = context {
            base.insert("context".into(), serde_json::to_value(c)?);
        }
        let params = self.inner.with_meta(Value::Object(base));
        let raw = self
            .inner
            .transport
            .call(ctx, "completion/complete", params, CallMeta::default())
            .await?;
        decode_or_default(raw.as_deref())
    }

    /// Polls status (and terminal result/error) of an asynchronous task (`tasks/get`).
    pub async fn get_task(&self, ctx: &Ctx, task_id: &str) -> Result<GetTaskResult> {
        self.inner.get_task(ctx, task_id).await
    }

    /// Supplies `inputResponses` to a task currently in `input_required` status (`tasks/update`).
    pub async fn update_task(
        &self,
        ctx: &Ctx,
        task_id: &str,
        input_responses: BTreeMap<String, InputResponse>,
    ) -> Result<()> {
        self.inner.update_task(ctx, task_id, input_responses).await
    }

    /// Requests cooperative cancellation of a background task (`tasks/cancel`).
    pub async fn cancel_task(&self, ctx: &Ctx, task_id: &str, reason: Option<&str>) -> Result<()> {
        self.inner.cancel_task(ctx, task_id, reason).await
    }

    /// Opens a unified MCP 2.0 `subscriptions/listen` notification stream and waits for
    /// `notifications/subscriptions/acknowledged`.
    pub async fn subscribe(&self, ctx: &Ctx, filter: SubscriptionFilter) -> Result<Subscription> {
        if !self.protocol().is_stateless_v2() {
            return Err(McpError::Protocol(
                "mcp: subscriptions/listen requires MCP 2.0 (2026-07-28)".into(),
            ));
        }
        let params = self.inner.with_meta(json!({
            "notifications": filter,
        }));
        let handle = self.inner.transport.subscribe(ctx, params).await?;
        Ok(Subscription::from_handle(handle))
    }

    /// Clears all cached `CacheableResult` entries (`discover`, `tools`, `resources`, `prompts`).
    pub fn clear_cache(&self) {
        self.inner.cache.clear_all();
    }

    /// Whether every later call fails, because the server exited or the client was closed: only a
    /// new client reaches the server again.
    pub fn is_closed(&self) -> bool {
        self.inner.transport.is_closed()
    }

    /// Shuts down the client's transport.
    pub fn close(&self) -> Result<()> {
        self.inner.transport.close()
    }
}

/// Returns the client one tool call goes through, for a host that connects on first use or again
/// after the server exited ([`Client::is_closed`]).
pub type ClientSource = Arc<dyn Fn() -> BoxFuture<'static, Result<Client>> + Send + Sync>;

/// [`Client::wrap_tools`] for tools of server `server` that ask `source` for their client at every
/// call. The definitions may come from an earlier client, and their annotations are not trusted.
pub fn wrap_tools(server: &str, defs: Vec<ToolDef>, source: &ClientSource) -> Vec<Tool> {
    wrap_all(server, defs, false, source)
}

fn wrap_all(server: &str, defs: Vec<ToolDef>, trusted: bool, source: &ClientSource) -> Vec<Tool> {
    let mut seen = HashSet::new();
    defs.into_iter()
        .filter(|def| seen.insert(tool_name(server, &def.name)))
        .map(|def| wrap(server, def, trusted, Arc::clone(source)))
        .collect()
}

fn wrap(server: &str, def: ToolDef, trusted: bool, source: ClientSource) -> Tool {
    let full = tool_name(server, &def.name);
    let ask = format!("call MCP tool {full}?");
    let (read_only, concurrent) = annotation_predicates(trusted, def.annotations.as_ref());
    // Invalid mappings are left out, as those of a listing are.
    let header_params = def.header_param_mappings().unwrap_or_default();
    let remote = Arc::new((def.name, header_params));
    tool::build(Spec {
        name: full,
        description: def.description,
        prompt: String::new(),
        schema: Some(provider_schema(def.input_schema)),
        read_only,
        concurrent,
        permissions: Some(Arc::new(move |_, _, _| Decision::ask(ask.as_str()))),
        run: tool::run_fn(move |ctx, input, tc| {
            let (source, remote) = (Arc::clone(&source), Arc::clone(&remote));
            Box::pin(async move {
                let (name, header_params) = &*remote;
                let client = tokio::select! {
                    biased;
                    client = source() => client,
                    () = ctx.done() => Err(McpError::from_ctx(ctx)),
                };
                let client = match client {
                    Ok(client) => client,
                    Err(e) => return Ok(ToolResult::error(format!("Error: {e}"))),
                };
                let inner = &client.inner;
                inner.cache.default_tool_header_params(name, header_params);
                let args = serde_json::from_str::<Value>(input.get()).unwrap_or(Value::Null);
                Ok(
                    match inner.call_tool_with_context(ctx, name, args, tc).await {
                        Ok(res) => res.into_tool_result(tc),
                        Err(e) if client.is_closed() => ToolResult::error(format!(
                            "Error: {e}; what was open in the server is lost"
                        )),
                        Err(e) => ToolResult::error(format!("Error: {e}")),
                    },
                )
            })
        }),
        raw_input: false,
    })
}

/// How long the `server/discover` probe waits before the client also tries `initialize`.
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// How many polls of a background task in a row may fail before the call gives up on it.
const MAX_POLL_FAILURES: u32 = 5;

impl ClientInner {
    async fn handshake(&self, ctx: &Ctx) -> Result<()> {
        match &self.cfg.protocol_mode {
            ProtocolMode::Legacy(ver) => {
                let version = if ver.is_empty() {
                    PROTOCOL_VERSION_2025_11_25
                } else {
                    ver.as_str()
                };
                self.initialize_legacy(ctx, version).await
            }
            ProtocolMode::Stateless2026 => {
                let params = self.with_v2_meta(json!({}), PROTOCOL_VERSION_2_0);
                let raw = self
                    .transport
                    .call(ctx, "server/discover", params, CallMeta::default())
                    .await?;
                let res = decode_discover(raw.as_deref())?;
                let chosen = select_protocol_version(
                    &[PROTOCOL_VERSION_2_0],
                    &res.supported_versions,
                )
                .ok_or_else(|| {
                    McpError::Protocol(format!(
                        "mcp: server does not support MCP 2.0 ({PROTOCOL_VERSION_2_0}); supported: {:?}",
                        res.supported_versions
                    ))
                })?;
                self.set_v2_state(chosen, &res);
                Ok(())
            }
            ProtocolMode::Auto => self.handshake_auto(ctx).await,
        }
    }

    async fn handshake_auto(&self, ctx: &Ctx) -> Result<()> {
        let params = self.with_v2_meta(json!({}), PROTOCOL_VERSION_2_0);
        let mut probe = self
            .transport
            .call(ctx, "server/discover", params, CallMeta::default());
        let answer = tokio::select! {
            biased;
            answer = &mut probe => answer,
            () = tokio::time::sleep(PROBE_TIMEOUT), if self.transport.may_ignore_unknown_requests() => {
                // A legacy server that ignores the probe, or any server still starting: the one
                // that knows `server/discover` answers it before it answers `initialize`.
                let modern_answer = async {
                    match probe.await {
                        Ok(raw) if decode_discover(raw.as_deref())
                            .is_ok_and(|res| !res.supported_versions.is_empty()) => raw,
                        _ => std::future::pending().await,
                    }
                };
                tokio::select! {
                    biased;
                    raw = modern_answer => Ok(raw),
                    res = self.initialize_legacy(ctx, PROTOCOL_VERSION_2025_11_25) => return res,
                }
            }
        };
        match answer {
            Ok(raw) => {
                let res = decode_discover(raw.as_deref())?;
                if let Some(chosen) =
                    select_protocol_version(SUPPORTED_PROTOCOL_VERSIONS, &res.supported_versions)
                {
                    if is_stateless_v2_version(chosen) {
                        self.set_v2_state(chosen, &res);
                        return Ok(());
                    }
                    return self.initialize_legacy(ctx, chosen).await;
                }
                if res.supported_versions.is_empty() {
                    // Defensive fallback for legacy/minimal servers that return `{}` or `null`
                    // instead of `-32601` for unknown methods.
                    return self
                        .initialize_legacy(ctx, PROTOCOL_VERSION_2025_11_25)
                        .await;
                }
                Err(McpError::Protocol(format!(
                    "mcp: no compatible protocol version in server supportedVersions {:?}",
                    res.supported_versions
                )))
            }
            Err(err) => {
                if let Some(rpc) = err.as_rpc_error() {
                    if rpc.is_unsupported_protocol_version() {
                        if let Some(info) = rpc.unsupported_version_info()
                            && let Some(legacy_ver) =
                                select_protocol_version(LEGACY_PROTOCOL_VERSIONS, &info.supported)
                        {
                            return self.initialize_legacy(ctx, legacy_ver).await;
                        }
                        return Err(err);
                    }
                    if rpc.is_header_mismatch() || rpc.is_missing_capability() {
                        return Err(err);
                    }
                } else if !err.as_http_status().is_some_and(|e| {
                    (400..500).contains(&e.status) && !matches!(e.status, 401 | 403 | 429)
                }) {
                    return Err(err);
                }
                // Any error but the modern ones: legacy servers answer an unknown request before
                // `initialize` with a code of their choice (commonly -32601, -32602 or -32000).
                self.initialize_legacy(ctx, PROTOCOL_VERSION_2025_11_25)
                    .await
                    .map_err(|e| {
                        let context = format!("{e} (server/discover: {err})");
                        e.with_context(context)
                    })
            }
        }
    }

    fn set_v2_state(&self, chosen: &str, res: &DiscoverResult) {
        let proto = NegotiatedProtocol::Stateless2026(chosen.to_owned());
        self.transport.set_negotiated(proto.clone(), None);
        {
            let mut st = lock(&self.state);
            st.protocol = proto;
            st.server_info = res.server_info.clone();
            st.server_capabilities = Some(res.capabilities.clone());
            st.server_instructions = res.instructions.clone();
        }
        self.cache
            .put_discover(res.clone(), res.ttl_ms, res.cache_scope);
    }

    fn update_server_metadata(&self, res: &DiscoverResult) {
        let mut st = lock(&self.state);
        if res.server_info.is_some() {
            st.server_info = res.server_info.clone();
        }
        st.server_capabilities = Some(res.capabilities.clone());
        st.server_instructions = res.instructions.clone();
    }

    async fn initialize_legacy(&self, ctx: &Ctx, version: &str) -> Result<()> {
        let initial = NegotiatedProtocol::Legacy1x(version.to_owned());
        self.transport.set_negotiated(initial.clone(), None);
        lock(&self.state).protocol = initial;

        let params = json!({
            "protocolVersion": version,
            "capabilities": self.cfg.effective_legacy_capabilities(),
            "clientInfo": self.cfg.client_info,
        });
        let raw = self
            .transport
            .call(ctx, "initialize", params, CallMeta::default())
            .await?;
        let res: LegacyInitializeResult = decode_or_default(raw.as_deref())?;
        let final_ver = if res.protocol_version.is_empty() {
            version.to_owned()
        } else {
            res.protocol_version
        };
        let final_proto = NegotiatedProtocol::Legacy1x(final_ver);
        self.transport.set_negotiated(final_proto.clone(), None);
        {
            let mut st = lock(&self.state);
            st.protocol = final_proto;
            st.server_info = res.server_info;
            st.server_capabilities = Some(res.capabilities);
            st.server_instructions = res.instructions;
        }
        self.transport
            .notify(ctx, "notifications/initialized", json!({}))
            .await
    }

    fn with_meta(&self, params: Value) -> Value {
        let proto = lock(&self.state).protocol.clone();
        match proto {
            NegotiatedProtocol::Stateless2026(ver) => self.with_v2_meta(params, &ver),
            NegotiatedProtocol::Legacy1x(_) => params,
        }
    }

    fn with_v2_meta(&self, mut params: Value, version: &str) -> Value {
        if !params.is_object() {
            params = Value::Object(Map::new());
        }
        let obj = params.as_object_mut().expect("ensured object");
        let meta = obj
            .entry("_meta")
            .or_insert_with(|| Value::Object(Map::new()));
        if !meta.is_object() {
            *meta = Value::Object(Map::new());
        }
        if let Some(m) = meta.as_object_mut() {
            m.insert(
                meta_key::PROTOCOL_VERSION.to_owned(),
                Value::String(version.to_owned()),
            );
            if let Ok(info) = serde_json::to_value(&self.cfg.client_info) {
                m.insert(meta_key::CLIENT_INFO.to_owned(), info);
            }
            if let Ok(caps) = serde_json::to_value(self.cfg.effective_capabilities()) {
                m.insert(meta_key::CLIENT_CAPABILITIES.to_owned(), caps);
            }
        }
        params
    }

    fn tool_call_meta(
        &self,
        name: &str,
        arguments: &Value,
        tc: Option<&ToolContext>,
    ) -> Result<CallMeta> {
        let header_params = match self.cache.tool_header_params(name) {
            Some(mappings) => project_header_params(&mappings, arguments)?,
            None => Vec::new(),
        };
        let on_progress = tc.and_then(|tc| tc.emit.clone()).map(|emit| {
            Arc::new(move |p: crate::protocol::ProgressNotification| {
                let msg = match (p.message, p.total) {
                    (Some(m), _) if !m.is_empty() => m,
                    (_, Some(total)) if total > 0.0 => format!("{:.0}/{:.0}", p.progress, total),
                    _ => format!("progress: {}", p.progress),
                };
                emit(tool::ProgressInfo { message: msg });
            }) as crate::transport::ProgressCallback
        });
        Ok(CallMeta {
            mcp_name: Some(name.to_owned()),
            header_params,
            on_progress,
        })
    }

    async fn call_tool_with_context(
        &self,
        ctx: &Ctx,
        name: &str,
        arguments: Value,
        tc: Option<&ToolContext>,
    ) -> Result<CallToolResult> {
        let meta = self.tool_call_meta(name, &arguments, tc)?;
        self.execute_with_mrtr_and_tasks(
            ctx,
            "tools/call",
            json!({
                "name": name,
                "arguments": arguments,
            }),
            meta,
            tc,
        )
        .await
    }

    async fn execute_with_mrtr_and_tasks<T: DeserializeOwned + Default>(
        &self,
        ctx: &Ctx,
        method: &'static str,
        base_params: Value,
        meta: CallMeta,
        tc: Option<&ToolContext>,
    ) -> Result<T> {
        let mut pending_responses: Option<BTreeMap<String, InputResponse>> = None;
        let mut pending_state: Option<String> = None;

        for round in 0..=self.cfg.max_round_trips {
            let mut req_params = base_params.clone();
            if let Some(obj) = req_params.as_object_mut() {
                if let Some(resps) = pending_responses.take() {
                    obj.insert("inputResponses".into(), serde_json::to_value(resps)?);
                }
                if let Some(state) = pending_state.take() {
                    // Echo requestState verbatim without inspecting or modifying it.
                    obj.insert("requestState".into(), Value::String(state));
                }
            }
            let wire_params = self.with_meta(req_params);
            let raw = self
                .transport
                .call(ctx, method, wire_params, meta.clone())
                .await?;
            match decode_outcome::<T>(raw.as_deref())? {
                CallOutcome::Complete(res) => return Ok(res),
                CallOutcome::InputRequired(ir) => {
                    if round >= self.cfg.max_round_trips {
                        return Err(McpError::Protocol(format!(
                            "mcp: exceeded max MRTR round trips ({})",
                            self.cfg.max_round_trips
                        )));
                    }
                    let responses = self.fulfill_inputs(ctx, ir.input_requests).await?;
                    pending_responses = Some(responses);
                    pending_state = ir.request_state;
                }
                CallOutcome::Task(task) => {
                    let task_id = task.task_id.clone();
                    let mut settled = false;
                    let res = self.poll_task(ctx, task, tc, &mut settled).await;
                    if !settled {
                        // Nobody waits for the task any more.
                        let reason = match ctx.err() {
                            Some(e) => e.to_string(),
                            None => "the client gave up on the task".to_owned(),
                        };
                        let (cancel_ctx, _c) =
                            Ctx::background().with_timeout(Duration::from_secs(2));
                        let _ = self.cancel_task(&cancel_ctx, &task_id, Some(&reason)).await;
                    }
                    return res;
                }
            }
        }
        Err(McpError::Protocol("mcp: MRTR loop exhausted".into()))
    }

    async fn fulfill_inputs(
        &self,
        ctx: &Ctx,
        requests: BTreeMap<String, InputRequest>,
    ) -> Result<BTreeMap<String, InputResponse>> {
        let Some(handler) = &self.cfg.input_handler else {
            return Err(McpError::Protocol(
                "mcp: server requested input (input_required) but no InputHandler is configured"
                    .into(),
            ));
        };
        let mut out = BTreeMap::new();
        for (key, req) in requests {
            let resp = handler.handle_input(ctx, req).await?;
            out.insert(key, resp);
        }
        Ok(out)
    }

    async fn get_task(&self, ctx: &Ctx, task_id: &str) -> Result<GetTaskResult> {
        let params = self.with_meta(json!({ "taskId": task_id }));
        let raw = self
            .transport
            .call(ctx, "tasks/get", params, CallMeta::default())
            .await?;
        decode_or_default(raw.as_deref())
    }

    async fn update_task(
        &self,
        ctx: &Ctx,
        task_id: &str,
        input_responses: BTreeMap<String, InputResponse>,
    ) -> Result<()> {
        let params = self.with_meta(json!({
            "taskId": task_id,
            "inputResponses": input_responses,
        }));
        self.transport
            .call(ctx, "tasks/update", params, CallMeta::default())
            .await?;
        Ok(())
    }

    async fn cancel_task(&self, ctx: &Ctx, task_id: &str, reason: Option<&str>) -> Result<()> {
        let mut obj = Map::new();
        obj.insert("taskId".into(), Value::String(task_id.to_owned()));
        if let Some(r) = reason {
            obj.insert("reason".into(), Value::String(r.to_owned()));
        }
        let params = self.with_meta(Value::Object(obj));
        self.transport
            .call(ctx, "tasks/cancel", params, CallMeta::default())
            .await?;
        Ok(())
    }

    /// Follows a background task to its end, setting `settled` once the server ended it.
    async fn poll_task<T: DeserializeOwned + Default>(
        &self,
        ctx: &Ctx,
        initial: CreateTaskResult,
        tc: Option<&ToolContext>,
        settled: &mut bool,
    ) -> Result<T> {
        let task_id = initial.task_id;
        let mut last_msg = initial.status_message.clone();
        if let Some(msg) = &last_msg
            && !msg.is_empty()
        {
            tool::progress(tc, msg);
        }

        let mut watch_rx = self.transport.watch_task(&task_id);
        let _guard = DropGuard::new(task_id.clone(), |id| {
            self.transport.unwatch_task(&id);
        });

        let mut poll_interval = self.clamp_poll_interval(initial.poll_interval_ms);
        let mut immediate_poll = false;
        let mut failures = 0;

        loop {
            let polled = if immediate_poll {
                immediate_poll = false;
                self.get_task(ctx, &task_id).await
            } else {
                enum Wake {
                    Poll,
                    Push(Box<GetTaskResult>),
                    Canceled,
                }
                let wake = match &mut watch_rx {
                    Some(rx) => tokio::select! {
                        biased;
                        () = ctx.done() => Wake::Canceled,
                        Some(pushed) = rx.recv() => Wake::Push(Box::new(pushed)),
                        () = tokio::time::sleep(poll_interval) => Wake::Poll,
                    },
                    None => tokio::select! {
                        biased;
                        () = ctx.done() => Wake::Canceled,
                        () = tokio::time::sleep(poll_interval) => Wake::Poll,
                    },
                };
                match wake {
                    Wake::Canceled => return Err(McpError::from_ctx(ctx)),
                    Wake::Push(pushed) => Ok(*pushed),
                    Wake::Poll => self.get_task(ctx, &task_id).await,
                }
            };
            let state = match polled {
                Ok(state) => state,
                // The task runs on in the server: one lost poll does not lose its result.
                Err(McpError::Llm(e)) if ctx.err().is_none() && failures < MAX_POLL_FAILURES => {
                    if e.as_http_status().is_some_and(|e| {
                        (400..500).contains(&e.status) && !matches!(e.status, 408 | 429)
                    }) {
                        return Err(McpError::Llm(e));
                    }
                    failures += 1;
                    continue;
                }
                Err(e) => return Err(e),
            };
            failures = 0;
            *settled = state.status.is_terminal();

            if state.poll_interval_ms > 0 {
                poll_interval = self.clamp_poll_interval(state.poll_interval_ms);
            }
            if let Some(msg) = &state.status_message
                && !msg.is_empty()
                && last_msg.as_deref() != Some(msg.as_str())
            {
                tool::progress(tc, msg);
                last_msg = Some(msg.clone());
            }

            match state.status {
                TaskStatus::Working => continue,
                TaskStatus::InputRequired => {
                    let reqs = state.input_requests.unwrap_or_default();
                    let responses = self.fulfill_inputs(ctx, reqs).await?;
                    self.update_task(ctx, &task_id, responses).await?;
                    immediate_poll = true;
                }
                TaskStatus::Completed => {
                    return decode_or_default::<T>(state.result.as_deref());
                }
                TaskStatus::Failed => {
                    return Err(McpError::Rpc(state.error.unwrap_or_else(|| RpcError {
                        code: error_code::INTERNAL_ERROR,
                        message: format!("task {task_id} failed"),
                        data: None,
                    })));
                }
                TaskStatus::Cancelled => {
                    return Err(McpError::Protocol(format!(
                        "mcp: task {task_id} was cancelled"
                    )));
                }
            }
        }
    }

    fn clamp_poll_interval(&self, ms: u64) -> Duration {
        let raw = if ms == 0 {
            self.cfg.default_poll_interval
        } else {
            Duration::from_millis(ms)
        };
        let min = Duration::from_millis(10);
        let max = self.cfg.max_poll_interval.max(min);
        raw.clamp(min, max)
    }
}

#[cfg(test)]
mod tests {
    use noruma_llm::ContentBlock as LlmContentBlock;
    use noruma_permission::Context as PermissionContext;

    use super::*;
    use crate::protocol::ContentBlock;

    #[tokio::test]
    async fn in_process_server_naming_and_call() {
        let add = InProcessTool {
            name: "add".into(),
            description: "add".into(),
            schema: Some(schema::map([("type", schema::s("object"))])),
            handler: handler(|_, _| Box::pin(async { Ok("sum".to_owned()) })),
        };
        let fail = InProcessTool {
            name: "fail".into(),
            description: String::new(),
            schema: None,
            handler: handler(|_, _| Box::pin(async { Err(McpError::message("boom")) })),
        };
        let tools = in_process_server("calc", &[add, fail]);
        assert_eq!(tools[0].name(), "mcp__calc__add");
        let ctx = Ctx::background();
        let input = RawValue::from_string(r#"{"a":1,"b":2}"#.to_owned()).unwrap();
        let res = tools[0].call(&ctx, &input, None).await.expect("call");
        assert_eq!(res.flatten(), "sum");
        let res = tools[1].call(&ctx, &input, None).await.expect("call");
        assert!(res.is_error);
        assert_eq!(res.flatten(), "Error: boom");
        let pc = PermissionContext::default();
        assert_eq!(
            tools[1].check_permissions(&ctx, &input, &pc).message,
            "call MCP tool mcp__calc__fail?"
        );
    }

    #[tokio::test]
    async fn rich_in_process_server_supports_annotations_and_structured_content() {
        let server = InProcessServer::new("local").tool(InProcessToolSpec {
            name: "inspect".into(),
            title: Some("Inspect".into()),
            description: "inspects state".into(),
            input_schema: Some(schema::map([("type", schema::s("object"))])),
            output_schema: Some(json!({ "type": "object" })),
            annotations: Some(ToolAnnotations {
                read_only_hint: Some(true),
                idempotent_hint: Some(true),
                ..Default::default()
            }),
            icons: None,
            trust_annotations: true,
            handler: rich_handler(|_, _| {
                Box::pin(async {
                    Ok(CallToolResult {
                        content: vec![ContentBlock::image(
                            "image/png",
                            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB",
                        )],
                        structured_content: Some(json!({ "ok": true })),
                        ..Default::default()
                    })
                })
            }),
        });
        assert_eq!(server.tool_defs()[0].title.as_deref(), Some("Inspect"));
        let tools = server.build();
        let empty = RawValue::from_string("{}".into()).unwrap();
        assert!(tools[0].is_read_only(&empty));
        assert!(tools[0].is_concurrency_safe(&empty));
        let res = tools[0]
            .call(&Ctx::background(), &empty, None)
            .await
            .expect("call");
        assert_eq!(res.content.len(), 1);
        assert!(matches!(&res.content[0], LlmContentBlock::Image { .. }));
    }

    #[test]
    fn clamp_poll_interval_does_not_panic_when_max_below_10ms() {
        let cache = Arc::new(ResponseCache::new(false));
        let (r, _w) = std::io::pipe().expect("pipe");
        let (_r2, w) = std::io::pipe().expect("pipe");
        let router = crate::transport::NotificationRouter::new(Arc::clone(&cache));
        let transport = crate::stdio::StdioTransport::new(Box::new(r), Box::new(w), None, router)
            .expect("threads");
        let client = Client::from_parts(
            "t".into(),
            transport,
            cache,
            ClientConfig {
                max_poll_interval: Duration::from_millis(5),
                ..Default::default()
            },
        );
        assert_eq!(
            client.inner.clamp_poll_interval(0),
            Duration::from_millis(10)
        );
        assert_eq!(
            client.inner.clamp_poll_interval(1),
            Duration::from_millis(10)
        );
        assert_eq!(
            client.inner.clamp_poll_interval(1_000),
            Duration::from_millis(10)
        );
    }
}
