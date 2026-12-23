//! Shared transport trait, JSON-RPC 2.0 frame decoding, and notification/subscription routing.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::RawJson;
use serde::de::{Error as _, IgnoredAny};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::{mpsc, oneshot};

use crate::cache::ResponseCache;
use crate::error::{McpError, Result};
use crate::protocol::{
    CancelledNotification, GetTaskResult, JSONRPC_VERSION, NegotiatedProtocol,
    ProgressNotification, ProgressToken, RequestId, RpcError, SubscriptionEvent,
    SubscriptionFilter, error_code, meta_key,
};

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().expect("mcp lock: no code panics while holding it")
}

/// Callback receiving `notifications/progress` updates for an in-flight call.
pub(crate) type ProgressCallback = Arc<dyn Fn(ProgressNotification) + Send + Sync>;

/// Transport-layer metadata carried alongside a JSON-RPC request.
#[derive(Clone, Default)]
pub(crate) struct CallMeta {
    /// Target name or URI mirrored to HTTP `Mcp-Name` (`tools/call`, `prompts/get`, `resources/read`).
    pub(crate) mcp_name: Option<String>,
    /// Projected `x-mcp-header` parameters mirrored to HTTP `Mcp-Param-{HeaderName}`.
    pub(crate) header_params: Vec<(String, String)>,
    /// Optional progress listener; when present, a unique `progressToken` is attached to `_meta`.
    pub(crate) on_progress: Option<ProgressCallback>,
}

/// Active subscription stream returned by [`Transport::subscribe`].
pub(crate) struct SubscriptionHandle {
    pub(crate) id: RequestId,
    pub(crate) acknowledged: SubscriptionFilter,
    pub(crate) rx: mpsc::Receiver<Result<SubscriptionEvent>>,
    pub(crate) cancel: Option<Box<dyn FnOnce() + Send>>,
}

/// Wire transport backing [`crate::mcp::Client`] (stdio subprocess or stateless Streamable HTTP).
pub(crate) trait Transport: Send + Sync {
    fn call<'a>(
        &'a self,
        ctx: &'a Ctx,
        method: &'static str,
        params: Value,
        meta: CallMeta,
    ) -> BoxFuture<'a, Result<Option<RawJson>>>;

    fn notify<'a>(
        &'a self,
        ctx: &'a Ctx,
        method: &'static str,
        params: Value,
    ) -> BoxFuture<'a, Result<()>>;

    fn subscribe<'a>(
        &'a self,
        ctx: &'a Ctx,
        params: Value,
    ) -> BoxFuture<'a, Result<SubscriptionHandle>>;

    fn set_negotiated(&self, proto: NegotiatedProtocol, legacy_session_id: Option<String>);

    /// Whether a legacy server may leave the `server/discover` probe unanswered. Such a transport
    /// delivers responses in the order the server sends them.
    fn may_ignore_unknown_requests(&self) -> bool {
        false
    }

    fn watch_task(&self, _task_id: &str) -> Option<mpsc::Receiver<GetTaskResult>> {
        None
    }

    fn unwatch_task(&self, _task_id: &str) {}

    /// Whether every later call fails: the server exited, or [`Transport::close`] was called.
    fn is_closed(&self) -> bool;

    fn close(&self) -> Result<()>;
}

// ---------------------------------------------------------------- JSON-RPC wire frames

#[derive(Serialize)]
pub(crate) struct RpcRequest<'a> {
    pub(crate) jsonrpc: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) id: Option<&'a RequestId>,
    pub(crate) method: &'a str,
    pub(crate) params: &'a Value,
}

impl<'a> RpcRequest<'a> {
    pub(crate) fn request(id: &'a RequestId, method: &'a str, params: &'a Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION,
            id: Some(id),
            method,
            params,
        }
    }

    pub(crate) fn notification(method: &'a str, params: &'a Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION,
            id: None,
            method,
            params,
        }
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct RpcResponse {
    pub(crate) id: RequestId,
    pub(crate) result: Option<RawJson>,
    pub(crate) error: Option<RpcError>,
}

/// Decoded JSON-RPC 2.0 frame received from stdio or an HTTP SSE stream.
#[derive(Debug)]
pub(crate) enum IncomingFrame {
    Response(RpcResponse),
    Notification {
        method: String,
        params: Value,
    },
    /// Server-initiated JSON-RPC request (not expected in 2026-07-28 stateless core,
    /// but sent by legacy 1.x servers such as `ping` or `elicitation/create`).
    ServerRequest {
        id: RequestId,
        method: String,
    },
}

#[derive(Deserialize)]
struct RawFrame {
    #[serde(default)]
    id: Option<RequestId>,
    #[serde(default)]
    method: Option<String>,
    #[serde(default)]
    params: Option<Value>,
    /// `Some` for a `null` result too, which is a response, unlike a frame without the member.
    #[serde(default, deserialize_with = "present")]
    result: Option<RawJson>,
    #[serde(default)]
    error: Option<RpcError>,
}

fn present<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Option<RawJson>, D::Error> {
    RawJson::deserialize(d).map(Some)
}

/// What tells which request a frame answers, read from frames too large or malformed to decode.
#[derive(Deserialize)]
pub(crate) struct FrameId {
    #[serde(default)]
    id: Option<RequestId>,
    #[serde(default)]
    method: Option<IgnoredAny>,
    #[serde(default)]
    result: Option<IgnoredAny>,
    #[serde(default)]
    error: Option<IgnoredAny>,
}

impl FrameId {
    /// The id, when the frame is a response.
    pub(crate) fn response(self) -> Option<RequestId> {
        let is_response = self.method.is_none() && (self.result.is_some() || self.error.is_some());
        self.id.filter(|_| is_response)
    }
}

/// The id of the response in `bytes`, a frame [`parse_frame`] refused.
pub(crate) fn response_id(bytes: &[u8]) -> Option<RequestId> {
    serde_json::from_slice::<FrameId>(bytes).ok()?.response()
}

/// Parses one JSON-RPC 2.0 frame from UTF-8 bytes.
pub(crate) fn parse_frame(bytes: &[u8]) -> std::result::Result<IncomingFrame, serde_json::Error> {
    let raw: RawFrame = serde_json::from_slice(bytes)?;
    if let Some(method) = raw.method {
        if let Some(id) = raw.id {
            return Ok(IncomingFrame::ServerRequest { id, method });
        }
        return Ok(IncomingFrame::Notification {
            method,
            params: raw.params.unwrap_or_else(|| Value::Object(Map::new())),
        });
    }
    if raw.result.is_none() && raw.error.is_none() {
        return Err(serde_json::Error::custom(
            "neither a request, a notification nor a response",
        ));
    }
    let id = raw.id.unwrap_or(RequestId::Int(0));
    Ok(IncomingFrame::Response(RpcResponse {
        id,
        result: raw.result,
        error: raw.error,
    }))
}

/// The reply to a server-initiated request: `ping` is answered, the rest is not supported.
pub(crate) fn server_request_reply(id: &RequestId, method: &str) -> Value {
    if method == "ping" {
        return json!({ "jsonrpc": JSONRPC_VERSION, "id": id, "result": {} });
    }
    json!({
        "jsonrpc": JSONRPC_VERSION,
        "id": id,
        "error": {
            "code": error_code::METHOD_NOT_FOUND,
            "message": format!("Method not found: {method}"),
        }
    })
}

/// Injects `progressToken` into `params._meta`, returning the allocated token.
pub(crate) fn attach_progress_token(params: &mut Value, token: &ProgressToken) {
    if !params.is_object() {
        *params = Value::Object(Map::new());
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
            meta_key::PROGRESS_TOKEN.to_owned(),
            serde_json::to_value(token).expect("ProgressToken serializes cleanly"),
        );
    }
}

// ---------------------------------------------------------------- Notification router

#[derive(Default)]
struct RouterState {
    progress: HashMap<ProgressToken, ProgressCallback>,
    pending_sub_acks: HashMap<RequestId, oneshot::Sender<Result<SubscriptionFilter>>>,
    subscriptions: HashMap<RequestId, mpsc::Sender<Result<SubscriptionEvent>>>,
    task_watchers: HashMap<String, mpsc::Sender<GetTaskResult>>,
}

/// Routes incoming notifications (`progress`, `subscriptions`, `tasks`, cache invalidations) for
/// both stdio and Streamable HTTP transports.
pub(crate) struct NotificationRouter {
    cache: Arc<ResponseCache>,
    next_progress_token: AtomicI64,
    state: Mutex<RouterState>,
}

/// RAII guard unregistering a progress callback on drop.
pub(crate) struct ProgressGuard {
    router: Arc<NotificationRouter>,
    token: ProgressToken,
}

impl Drop for ProgressGuard {
    fn drop(&mut self) {
        self.router.unregister_progress(&self.token);
    }
}

pub(crate) type SubAckRx = oneshot::Receiver<Result<SubscriptionFilter>>;
pub(crate) type SubEventRx = mpsc::Receiver<Result<SubscriptionEvent>>;

impl NotificationRouter {
    pub(crate) fn new(cache: Arc<ResponseCache>) -> Arc<Self> {
        Arc::new(Self {
            cache,
            next_progress_token: AtomicI64::new(1),
            state: Mutex::new(RouterState::default()),
        })
    }

    pub(crate) fn alloc_progress(
        self: &Arc<Self>,
        cb: ProgressCallback,
    ) -> (ProgressToken, ProgressGuard) {
        let id = self.next_progress_token.fetch_add(1, Ordering::Relaxed);
        let token = ProgressToken::Str(format!("noruma-p-{id}"));
        lock(&self.state).progress.insert(token.clone(), cb);
        let guard = ProgressGuard {
            router: Arc::clone(self),
            token: token.clone(),
        };
        (token, guard)
    }

    /// Forgets every cached response: the server starts over.
    pub(crate) fn clear_cache(&self) {
        self.cache.clear_all();
    }

    pub(crate) fn unregister_progress(&self, token: &ProgressToken) {
        lock(&self.state).progress.remove(token);
    }

    pub(crate) fn register_subscription(&self, id: RequestId) -> (SubAckRx, SubEventRx) {
        let (ack_tx, ack_rx) = oneshot::channel();
        let (ev_tx, ev_rx) = mpsc::channel(64);
        let mut g = lock(&self.state);
        g.pending_sub_acks.insert(id.clone(), ack_tx);
        g.subscriptions.insert(id, ev_tx);
        (ack_rx, ev_rx)
    }

    pub(crate) fn unregister_subscription(&self, id: &RequestId) {
        let mut g = lock(&self.state);
        g.pending_sub_acks.remove(id);
        g.subscriptions.remove(id);
    }

    pub(crate) fn fail_subscription(&self, id: &RequestId, err: McpError) {
        let (ack, ev) = {
            let mut g = lock(&self.state);
            (g.pending_sub_acks.remove(id), g.subscriptions.remove(id))
        };
        if let Some(tx) = ack {
            let _ = tx.send(Err(err));
        } else if let Some(tx) = ev {
            let _ = tx.try_send(Err(err));
        }
    }

    pub(crate) fn finish_subscription(&self, id: &RequestId) {
        let ack = {
            let mut g = lock(&self.state);
            g.subscriptions.remove(id);
            g.pending_sub_acks.remove(id)
        };
        if let Some(tx) = ack {
            let _ = tx.send(Err(McpError::Protocol(
                "mcp: subscription closed before acknowledgement".into(),
            )));
        }
    }

    pub(crate) fn register_task_watcher(&self, task_id: &str) -> mpsc::Receiver<GetTaskResult> {
        let (tx, rx) = mpsc::channel(16);
        lock(&self.state)
            .task_watchers
            .insert(task_id.to_owned(), tx);
        rx
    }

    pub(crate) fn unregister_task_watcher(&self, task_id: &str) {
        lock(&self.state).task_watchers.remove(task_id);
    }

    /// Processes cache invalidations, progress updates, task updates, and subscription routing
    /// for one incoming server notification.
    pub(crate) fn dispatch_notification(&self, method: &str, params: Value) {
        // 1. Always apply cache invalidations (applies to both v2 subscriptions and legacy 1.x).
        match method {
            "notifications/tools/list_changed" => self.cache.invalidate_tools(),
            "notifications/prompts/list_changed" => self.cache.invalidate_prompts(),
            "notifications/resources/list_changed" => self.cache.invalidate_resources(),
            "notifications/resources/updated" => {
                if let Some(uri) = params.get("uri").and_then(Value::as_str) {
                    self.cache.invalidate_resource_uri(uri);
                }
            }
            _ => {}
        }

        // 2. Progress updates.
        if method == "notifications/progress" {
            if let Ok(p) = serde_json::from_value::<ProgressNotification>(params) {
                let cb = lock(&self.state).progress.get(&p.progress_token).cloned();
                if let Some(cb) = cb {
                    cb(p);
                }
            }
            return;
        }

        // 3. Subscription acknowledgement.
        if method == "notifications/subscriptions/acknowledged" {
            if let Some(sub_id) = extract_subscription_id(&params) {
                let filter = params
                    .get("notifications")
                    .and_then(|v| serde_json::from_value::<SubscriptionFilter>(v.clone()).ok())
                    .unwrap_or_default();
                let ack = lock(&self.state).pending_sub_acks.remove(&sub_id);
                if let Some(tx) = ack {
                    let _ = tx.send(Ok(filter));
                }
            }
            return;
        }

        // 4. Server cancellation (can close a stdio subscription).
        if method == "notifications/cancelled" {
            if let Ok(c) = serde_json::from_value::<CancelledNotification>(params) {
                self.finish_subscription(&c.request_id);
            }
            return;
        }

        // 5. Task push updates (`notifications/tasks`).
        if method == "notifications/tasks"
            && let Ok(task) = serde_json::from_value::<GetTaskResult>(params.clone())
        {
            let watcher = lock(&self.state).task_watchers.get(&task.task_id).cloned();
            if let Some(tx) = watcher {
                let _ = tx.try_send(task.clone());
            }
            if let Some(sub_id) = extract_subscription_id(&params) {
                let tx = lock(&self.state).subscriptions.get(&sub_id).cloned();
                if let Some(tx) = tx {
                    let _ = tx.try_send(Ok(SubscriptionEvent::TaskUpdated(Box::new(task))));
                }
            }
            return;
        }

        // 6. Tagged subscription notifications (`_meta["io.modelcontextprotocol/subscriptionId"]`).
        if let Some(sub_id) = extract_subscription_id(&params) {
            let tx = lock(&self.state).subscriptions.get(&sub_id).cloned();
            if let Some(tx) = tx {
                let event = to_subscription_event(method, params);
                let _ = tx.try_send(Ok(event));
            }
        }
    }

    pub(crate) fn close_all(&self, msg: &str) {
        let mut g = lock(&self.state);
        for (_, ack) in g.pending_sub_acks.drain() {
            let _ = ack.send(Err(McpError::Transport(msg.to_owned())));
        }
        g.subscriptions.clear();
        g.progress.clear();
        g.task_watchers.clear();
    }
}

pub(crate) fn extract_subscription_id(params: &Value) -> Option<RequestId> {
    let v = params.get("_meta")?.get(meta_key::SUBSCRIPTION_ID)?;
    serde_json::from_value::<RequestId>(v.clone()).ok()
}

pub(crate) fn to_subscription_event(method: &str, params: Value) -> SubscriptionEvent {
    match method {
        "notifications/tools/list_changed" => SubscriptionEvent::ToolsListChanged,
        "notifications/prompts/list_changed" => SubscriptionEvent::PromptsListChanged,
        "notifications/resources/list_changed" => SubscriptionEvent::ResourcesListChanged,
        "notifications/resources/updated" => {
            let uri = params
                .get("uri")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            SubscriptionEvent::ResourceUpdated { uri }
        }
        "notifications/tasks" => match serde_json::from_value::<GetTaskResult>(params.clone()) {
            Ok(t) => SubscriptionEvent::TaskUpdated(Box::new(t)),
            Err(_) => SubscriptionEvent::Other {
                method: method.to_owned(),
                params,
            },
        },
        "notifications/message" => SubscriptionEvent::LoggingMessage(params),
        _ => SubscriptionEvent::Other {
            method: method.to_owned(),
            params,
        },
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use tokio::sync::{mpsc::error::TryRecvError, oneshot::error::TryRecvError as OneshotEmpty};

    use super::*;
    use crate::protocol::{CacheScope, ReadResourceResult, ToolDef};

    fn router() -> (Arc<ResponseCache>, Arc<NotificationRouter>) {
        let cache = Arc::new(ResponseCache::new(true));
        (Arc::clone(&cache), NotificationRouter::new(cache))
    }

    fn sub_meta(id: &Value) -> Value {
        json!({ meta_key::SUBSCRIPTION_ID: id })
    }

    #[test]
    fn parse_frame_classifies() {
        match parse_frame(br#"{"id":1,"result":{"a":1}}"#).unwrap() {
            IncomingFrame::Response(r) => {
                assert_eq!(r.id, RequestId::Int(1));
                assert_eq!(r.result.unwrap().get(), r#"{"a":1}"#);
                assert!(r.error.is_none());
            }
            other => panic!("{other:?}"),
        }
        match parse_frame(br#"{"id":"x","error":{"code":-32601,"message":"nope"}}"#).unwrap() {
            IncomingFrame::Response(r) => {
                assert_eq!(r.id, RequestId::Str("x".into()));
                let e = r.error.unwrap();
                assert_eq!((e.code, e.message.as_str()), (-32601, "nope"));
                assert!(r.result.is_none());
            }
            other => panic!("{other:?}"),
        }
        for frame in [
            &br#"{"method":"n"}"#[..],
            br#"{"method":"n","params":null}"#,
        ] {
            match parse_frame(frame).unwrap() {
                IncomingFrame::Notification { method, params } => {
                    assert_eq!(method, "n");
                    assert_eq!(params, json!({}));
                }
                other => panic!("{other:?}"),
            }
        }
        match parse_frame(br#"{"method":"ping","id":7}"#).unwrap() {
            IncomingFrame::ServerRequest { id, method } => {
                assert_eq!(id, RequestId::Int(7));
                assert_eq!(method, "ping");
            }
            other => panic!("{other:?}"),
        }
        match parse_frame(br#"{"result":{}}"#).unwrap() {
            IncomingFrame::Response(r) => assert_eq!(r.id, RequestId::Int(0)),
            other => panic!("{other:?}"),
        }
        match parse_frame(br#"{"id":"7","result":1}"#).unwrap() {
            IncomingFrame::Response(r) => assert_eq!(r.id, RequestId::Str("7".into())),
            other => panic!("{other:?}"),
        }
        // A log line is not an answer to request 7; a null result is one.
        assert!(parse_frame(br#"{"level":30,"id":7,"msg":"started"}"#).is_err());
        assert_eq!(response_id(br#"{"level":30,"id":7,"msg":"started"}"#), None);
        assert!(matches!(
            parse_frame(br#"{"id":7,"result":null}"#).unwrap(),
            IncomingFrame::Response(r) if r.id == RequestId::Int(7) && r.error.is_none()
        ));
        let bad_error = br#"{"id":7,"error":{"code":"E_FAIL","message":"no"}}"#;
        assert!(parse_frame(bad_error).is_err());
        assert_eq!(response_id(bad_error), Some(RequestId::Int(7)));
        assert!(parse_frame(b"{").is_err());
        assert!(parse_frame(b"\"x\"").is_err());
    }

    #[test]
    fn attach_progress_token_shapes() {
        let tok = ProgressToken::Str("t".into());
        let mut p = Value::Null;
        attach_progress_token(&mut p, &tok);
        assert_eq!(p, json!({"_meta":{"progressToken":"t"}}));

        let mut p = json!({"a":1,"_meta":{"k":2}});
        attach_progress_token(&mut p, &tok);
        assert_eq!(p, json!({"a":1,"_meta":{"k":2,"progressToken":"t"}}));

        let mut p = json!({"_meta":"bad"});
        attach_progress_token(&mut p, &tok);
        assert_eq!(p, json!({"_meta":{"progressToken":"t"}}));

        let mut p = json!([1, 2]);
        attach_progress_token(&mut p, &ProgressToken::Int(3));
        assert_eq!(p, json!({"_meta":{"progressToken":3}}));
    }

    #[test]
    fn progress_routing_and_guard_drop() {
        let (_cache, r) = router();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&calls);
        let (tok1, guard1) = r.alloc_progress(Arc::new(move |p| sink.lock().unwrap().push(p)));
        let (tok2, _guard2) = r.alloc_progress(Arc::new(|_| {}));
        assert_eq!(tok1, ProgressToken::Str("noruma-p-1".into()));
        assert_eq!(tok2, ProgressToken::Str("noruma-p-2".into()));

        r.dispatch_notification(
            "notifications/progress",
            json!({"progressToken":"noruma-p-1","progress":0.5,"total":1.0,"message":"m"}),
        );
        {
            let got = calls.lock().unwrap();
            assert_eq!(got.len(), 1);
            assert!((got[0].progress - 0.5).abs() < 1e-9);
            assert_eq!(got[0].message.as_deref(), Some("m"));
        }

        // Int token does not match the string token; missing `progress` is ignored.
        r.dispatch_notification(
            "notifications/progress",
            json!({"progressToken":1,"progress":0.7}),
        );
        r.dispatch_notification(
            "notifications/progress",
            json!({"progressToken":"noruma-p-1"}),
        );
        assert_eq!(calls.lock().unwrap().len(), 1);

        drop(guard1);
        r.dispatch_notification(
            "notifications/progress",
            json!({"progressToken":"noruma-p-1","progress":1.0}),
        );
        assert_eq!(calls.lock().unwrap().len(), 1);
    }

    #[test]
    fn list_changed_invalidates_cache() {
        let (cache, r) = router();
        cache.put_tools(
            vec![ToolDef {
                name: "t".into(),
                ..Default::default()
            }],
            60_000,
            CacheScope::Public,
        );
        r.dispatch_notification("notifications/tools/list_changed", json!({}));
        assert!(cache.get_tools().is_none());

        for uri in ["file:///a", "file:///b"] {
            cache.put_resource_read(
                uri,
                ReadResourceResult::default(),
                60_000,
                CacheScope::Public,
            );
        }
        r.dispatch_notification(
            "notifications/resources/updated",
            json!({"uri":"file:///a"}),
        );
        assert!(cache.get_resource_read("file:///a").is_none());
        assert!(cache.get_resource_read("file:///b").is_some());
    }

    #[test]
    fn ack_filter_and_missing_id() {
        let (_cache, r) = router();
        let (mut ack, _ev) = r.register_subscription(RequestId::Int(5));
        r.dispatch_notification(
            "notifications/subscriptions/acknowledged",
            json!({"_meta": sub_meta(&json!(5)), "notifications":{"toolsListChanged":true}}),
        );
        let f = ack.try_recv().unwrap().unwrap();
        assert_eq!(f.tools_list_changed, Some(true));

        let (mut ack, _ev) = r.register_subscription(RequestId::Int(6));
        r.dispatch_notification(
            "notifications/subscriptions/acknowledged",
            json!({"_meta": sub_meta(&json!(6))}),
        );
        assert_eq!(
            ack.try_recv().unwrap().unwrap(),
            SubscriptionFilter::default()
        );

        let (mut ack, _ev) = r.register_subscription(RequestId::Int(7));
        r.dispatch_notification(
            "notifications/subscriptions/acknowledged",
            json!({"notifications":{"toolsListChanged":true}}),
        );
        assert!(matches!(ack.try_recv(), Err(OneshotEmpty::Empty)));
    }

    #[test]
    fn tagged_events_to_variants() {
        let (_cache, r) = router();
        let (_ack, mut ev) = r.register_subscription(RequestId::Str("s".into()));
        let meta = sub_meta(&json!("s"));
        r.dispatch_notification(
            "notifications/resources/updated",
            json!({"uri":"file:///x","_meta": meta}),
        );
        r.dispatch_notification(
            "notifications/message",
            json!({"level":"info","_meta": meta}),
        );
        r.dispatch_notification("notifications/custom", json!({"_meta": meta}));
        r.dispatch_notification("notifications/custom", json!({}));

        assert!(matches!(
            ev.try_recv().unwrap().unwrap(),
            SubscriptionEvent::ResourceUpdated { uri } if uri == "file:///x"
        ));
        assert!(matches!(
            ev.try_recv().unwrap().unwrap(),
            SubscriptionEvent::LoggingMessage(p) if p["level"] == "info"
        ));
        assert!(matches!(
            ev.try_recv().unwrap().unwrap(),
            SubscriptionEvent::Other { method, .. } if method == "notifications/custom"
        ));
        assert!(matches!(ev.try_recv(), Err(TryRecvError::Empty)));

        assert!(matches!(
            to_subscription_event("notifications/resources/updated", json!({})),
            SubscriptionEvent::ResourceUpdated { uri } if uri.is_empty()
        ));
        assert!(matches!(
            to_subscription_event("notifications/tasks", json!({"taskId":5})),
            SubscriptionEvent::Other { method, .. } if method == "notifications/tasks"
        ));
        assert!(matches!(
            to_subscription_event("notifications/tools/list_changed", json!({})),
            SubscriptionEvent::ToolsListChanged
        ));
    }

    #[test]
    fn tasks_fan_out() {
        let (_cache, r) = router();
        let mut watcher = r.register_task_watcher("t1");
        let (_ack, mut ev) = r.register_subscription(RequestId::Int(5));
        r.dispatch_notification(
            "notifications/tasks",
            json!({"taskId":"t1","_meta": sub_meta(&json!(5))}),
        );
        assert_eq!(watcher.try_recv().unwrap().task_id, "t1");
        assert!(matches!(
            ev.try_recv().unwrap().unwrap(),
            SubscriptionEvent::TaskUpdated(t) if t.task_id == "t1"
        ));
    }

    #[test]
    fn cancel_and_close_all() {
        let (_cache, r) = router();
        let (mut ack, mut ev) = r.register_subscription(RequestId::Int(5));
        r.dispatch_notification("notifications/cancelled", json!({"requestId":5}));
        assert_eq!(
            ack.try_recv().unwrap().unwrap_err().to_string(),
            "mcp: subscription closed before acknowledgement"
        );
        assert!(matches!(ev.try_recv(), Err(TryRecvError::Disconnected)));

        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let (_tok, _guard) = r.alloc_progress(Arc::new(move |_| {
            seen.fetch_add(1, Ordering::SeqCst);
        }));
        let (mut ack, mut ev) = r.register_subscription(RequestId::Int(6));
        r.close_all("bye");
        assert_eq!(ack.try_recv().unwrap().unwrap_err().to_string(), "bye");
        assert!(matches!(ev.try_recv(), Err(TryRecvError::Disconnected)));
        r.dispatch_notification(
            "notifications/progress",
            json!({"progressToken":"noruma-p-1","progress":1.0}),
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        // Before acknowledgement the ack channel errors.
        let (mut ack, _ev) = r.register_subscription(RequestId::Int(7));
        r.fail_subscription(&RequestId::Int(7), McpError::message("early"));
        assert_eq!(ack.try_recv().unwrap().unwrap_err().to_string(), "early");

        // After acknowledgement the error lands on the event stream.
        let (mut ack, mut ev) = r.register_subscription(RequestId::Int(8));
        r.dispatch_notification(
            "notifications/subscriptions/acknowledged",
            json!({"_meta": sub_meta(&json!(8))}),
        );
        assert!(ack.try_recv().unwrap().is_ok());
        r.fail_subscription(&RequestId::Int(8), McpError::message("late"));
        assert_eq!(ev.try_recv().unwrap().unwrap_err().to_string(), "late");
    }

    #[test]
    fn extract_subscription_id_forms() {
        assert_eq!(
            extract_subscription_id(&json!({"_meta": sub_meta(&json!(3))})),
            Some(RequestId::Int(3))
        );
        assert_eq!(
            extract_subscription_id(&json!({"_meta": sub_meta(&json!("s"))})),
            Some(RequestId::Str("s".into()))
        );
        assert_eq!(extract_subscription_id(&json!({})), None);
        assert_eq!(
            extract_subscription_id(&json!({"_meta": sub_meta(&json!(true))})),
            None
        );
    }
}
