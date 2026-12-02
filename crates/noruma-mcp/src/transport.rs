//! Shared transport trait, JSON-RPC 2.0 frame decoding, and notification/subscription routing.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use noruma_llm::context::{BoxFuture, Ctx, Error, errorf};
use noruma_llm::types::RawJson;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::sync::{mpsc, oneshot};

use crate::cache::ResponseCache;
use crate::protocol::{
    CancelledNotification, GetTaskResult, JSONRPC_VERSION, NegotiatedProtocol,
    ProgressNotification, ProgressToken, RequestId, RpcError, SubscriptionEvent,
    SubscriptionFilter, meta_key,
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
    pub(crate) rx: mpsc::Receiver<Result<SubscriptionEvent, Error>>,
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
    ) -> BoxFuture<'a, Result<Option<RawJson>, Error>>;

    fn notify<'a>(
        &'a self,
        ctx: &'a Ctx,
        method: &'static str,
        params: Value,
    ) -> BoxFuture<'a, Result<(), Error>>;

    fn subscribe<'a>(
        &'a self,
        ctx: &'a Ctx,
        params: Value,
    ) -> BoxFuture<'a, Result<SubscriptionHandle, Error>>;

    fn set_negotiated(&self, proto: NegotiatedProtocol, legacy_session_id: Option<String>);

    fn watch_task(&self, _task_id: &str) -> Option<mpsc::Receiver<GetTaskResult>> {
        None
    }

    fn unwatch_task(&self, _task_id: &str) {}

    fn close(&self) -> Result<(), Error>;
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
    /// Server-initiated JSON-RPC request (not expected in 2026-07-28 stateless core).
    ServerRequest {
        #[allow(dead_code)]
        id: RequestId,
        #[allow(dead_code)]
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
    #[serde(default)]
    result: Option<RawJson>,
    #[serde(default)]
    error: Option<RpcError>,
}

/// Parses one JSON-RPC 2.0 frame from UTF-8 bytes.
pub(crate) fn parse_frame(bytes: &[u8]) -> Result<IncomingFrame, serde_json::Error> {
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
    let id = raw.id.unwrap_or(RequestId::Int(0));
    Ok(IncomingFrame::Response(RpcResponse {
        id,
        result: raw.result,
        error: raw.error,
    }))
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
    pending_sub_acks: HashMap<RequestId, oneshot::Sender<Result<SubscriptionFilter, Error>>>,
    subscriptions: HashMap<RequestId, mpsc::Sender<Result<SubscriptionEvent, Error>>>,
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

pub(crate) type SubAckRx = oneshot::Receiver<Result<SubscriptionFilter, Error>>;
pub(crate) type SubEventRx = mpsc::Receiver<Result<SubscriptionEvent, Error>>;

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

    pub(crate) fn fail_subscription(&self, id: &RequestId, err: Error) {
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
            let _ = tx.send(Err(errorf(
                "mcp: subscription closed before acknowledgement",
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
            let _ = ack.send(Err(errorf(msg)));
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
