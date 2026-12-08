//! Full-duplex async Chrome DevTools Protocol (CDP) WebSocket client.
//!
//! Multiplexes JSON-RPC calls by monotonic `id`, routes flattened target sessions via
//! `sessionId`, invokes a synchronous [`EventHook`] for loss-free event recording
//! (console, network, dialogs), and broadcasts parsed [`CdpEvent`]s to subscribers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::{SinkExt as _, StreamExt as _};
use noruma_llm::context::Ctx;
use serde::Deserialize;
use serde_json::{Map, Value};
use tokio::sync::{broadcast, mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_tungstenite::connect_async_tls_with_config;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use url::Url;

use crate::error::{BrowserError, Result};
use crate::tls::{ResolvedTrustedCa, ensure_rustls_crypto_provider};

const MAX_MESSAGE_BYTES: usize = 64 << 20;
const MAX_FRAME_BYTES: usize = 32 << 20;
const EVENT_BROADCAST_CAPACITY: usize = 512;

/// A CDP notification event received from the browser.
#[derive(Clone, Debug, PartialEq)]
pub struct CdpEvent {
    pub method: String,
    pub params: Value,
    pub session_id: Option<String>,
}

/// Synchronous callback invoked on every incoming [`CdpEvent`] inside the reader loop.
pub type EventHook = Arc<dyn Fn(&CdpEvent) + Send + Sync>;

type PendingMap = HashMap<u64, oneshot::Sender<Result<Value>>>;

/// Full-duplex CDP WebSocket client.
pub struct CdpClient {
    ws_url: String,
    next_id: AtomicU64,
    closed: Arc<AtomicBool>,
    pending: Arc<Mutex<PendingMap>>,
    tx: mpsc::UnboundedSender<String>,
    events: broadcast::Sender<CdpEvent>,
    reader_task: Mutex<Option<JoinHandle<()>>>,
    writer_task: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for CdpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CdpClient")
            .field("ws_url", &self.ws_url)
            .field("closed", &self.is_closed())
            .finish()
    }
}

#[derive(Deserialize)]
struct IncomingFrame {
    #[serde(default)]
    id: Option<u64>,
    #[serde(default)]
    result: Option<Value>,
    #[serde(default)]
    error: Option<IncomingError>,
    #[serde(default)]
    method: Option<String>,
    #[serde(default)]
    params: Option<Value>,
    #[serde(default, rename = "sessionId")]
    session_id: Option<String>,
}

#[derive(Deserialize)]
struct IncomingError {
    code: i64,
    message: String,
    #[serde(default)]
    data: Option<Value>,
}

#[derive(Deserialize)]
struct JsonVersion {
    #[serde(rename = "webSocketDebuggerUrl")]
    web_socket_debugger_url: Option<String>,
}

fn lock_pending(m: &Mutex<PendingMap>) -> std::sync::MutexGuard<'_, PendingMap> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Resolves an `http://`, `https://`, `ws://`, or `wss://` endpoint into a WebSocket debugger URL.
pub async fn resolve_ws_url(endpoint: &str, timeout: Duration) -> Result<String> {
    resolve_ws_url_with_tls(endpoint, timeout, None).await
}

/// Resolves an `http://`, `https://`, `ws://`, or `wss://` endpoint into a WebSocket debugger URL,
/// optionally applying custom trusted CA roots for `https://` discovery requests.
pub async fn resolve_ws_url_with_tls(
    endpoint: &str,
    timeout: Duration,
    tls: Option<&ResolvedTrustedCa>,
) -> Result<String> {
    let trimmed = endpoint.trim();
    if trimmed.is_empty() {
        return Err(BrowserError::InvalidInput("empty CDP endpoint URL".into()));
    }
    let parsed = Url::parse(trimmed)?;
    match parsed.scheme() {
        "ws" | "wss" => Ok(trimmed.to_owned()),
        "http" | "https" => {
            let mut version_url = parsed.clone();
            if version_url.path() == "/" || version_url.path().is_empty() {
                version_url.set_path("/json/version");
            } else if !version_url.path().ends_with("/json/version") {
                let p = version_url.path().trim_end_matches('/').to_owned();
                version_url.set_path(&format!("{p}/json/version"));
            }
            let is_loopback = matches!(
                version_url.host_str(),
                Some("127.0.0.1" | "localhost" | "::1" | "[::1]")
            );
            let mut builder = reqwest::Client::builder().timeout(timeout);
            if is_loopback {
                builder = builder.no_proxy();
            }
            if let Some(ca) = tls {
                builder = ca.apply_to_reqwest(builder)?;
            }
            let client = builder
                .build()
                .map_err(|e| BrowserError::Transport(format!("HTTP client init failed: {e}")))?;
            let resp =
                client.get(version_url.as_str()).send().await.map_err(|e| {
                    BrowserError::Transport(format!("GET {version_url} failed: {e}"))
                })?;
            if !resp.status().is_success() {
                return Err(BrowserError::Transport(format!(
                    "GET {version_url} returned HTTP {}",
                    resp.status()
                )));
            }
            let info: JsonVersion = resp
                .json()
                .await
                .map_err(|e| BrowserError::Transport(format!("invalid /json/version JSON: {e}")))?;
            info.web_socket_debugger_url.ok_or_else(|| {
                BrowserError::Transport(format!(
                    "{version_url} did not contain webSocketDebuggerUrl"
                ))
            })
        }
        other => Err(BrowserError::InvalidInput(format!(
            "unsupported CDP URL scheme {other:?}; expected ws://, wss://, http://, or https://"
        ))),
    }
}

impl CdpClient {
    /// Connects to a CDP WebSocket endpoint (or discovers one via `http(s)://<host>:<port>/json/version`).
    pub async fn connect(
        endpoint: &str,
        timeout: Duration,
        hook: Option<EventHook>,
    ) -> Result<Self> {
        Self::connect_with_tls(endpoint, timeout, hook, None).await
    }

    /// Connects to a CDP WebSocket endpoint with optional custom trusted CA roots (for `https://`
    /// `/json/version` discovery and `wss://` WebSocket TLS handshakes).
    pub async fn connect_with_tls(
        endpoint: &str,
        timeout: Duration,
        hook: Option<EventHook>,
        tls: Option<&ResolvedTrustedCa>,
    ) -> Result<Self> {
        let ws_url = resolve_ws_url_with_tls(endpoint, timeout, tls).await?;
        let ws_config = WebSocketConfig::default()
            .max_message_size(Some(MAX_MESSAGE_BYTES))
            .max_frame_size(Some(MAX_FRAME_BYTES));
        let connector = if ws_url.starts_with("wss://") {
            ensure_rustls_crypto_provider();
            match tls {
                Some(ca) => ca.tungstenite_connector()?,
                None => None,
            }
        } else {
            None
        };

        let (ws_stream, _resp) = tokio::time::timeout(
            timeout,
            connect_async_tls_with_config(&ws_url, Some(ws_config), true, connector),
        )
        .await
        .map_err(|_| BrowserError::Timeout {
            op: format!("CDP connect to {ws_url}"),
            secs: timeout.as_secs().max(1),
        })?
        .map_err(|e| BrowserError::Transport(format!("WebSocket connect to {ws_url}: {e}")))?;

        let (mut sink, mut stream) = ws_stream.split();
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let (events_tx, _) = broadcast::channel::<CdpEvent>(EVENT_BROADCAST_CAPACITY);
        let pending: Arc<Mutex<PendingMap>> = Arc::new(Mutex::new(HashMap::new()));
        let closed = Arc::new(AtomicBool::new(false));

        let writer_closed = Arc::clone(&closed);
        let writer_pending = Arc::clone(&pending);
        let writer_task = tokio::spawn(async move {
            while let Some(payload) = rx.recv().await {
                if let Err(err) = sink.send(Message::Text(payload.into())).await {
                    fail_all_pending(
                        &writer_closed,
                        &writer_pending,
                        &format!("WebSocket write failed: {err}"),
                    );
                    break;
                }
            }
            let _ = sink.close().await;
        });

        let reader_closed = Arc::clone(&closed);
        let reader_pending = Arc::clone(&pending);
        let reader_events = events_tx.clone();
        let reader_task = tokio::spawn(async move {
            let reason = loop {
                match stream.next().await {
                    Some(Ok(Message::Text(text))) => {
                        handle_incoming_text(
                            text.as_str(),
                            &reader_pending,
                            &reader_events,
                            hook.as_ref(),
                        );
                    }
                    Some(Ok(Message::Binary(bytes))) => {
                        if let Ok(text) = std::str::from_utf8(&bytes) {
                            handle_incoming_text(
                                text,
                                &reader_pending,
                                &reader_events,
                                hook.as_ref(),
                            );
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => {
                        break "CDP WebSocket closed".to_owned();
                    }
                    Some(Ok(_)) => {}
                    Some(Err(err)) => {
                        break format!("CDP WebSocket read error: {err}");
                    }
                }
            };
            fail_all_pending(&reader_closed, &reader_pending, &reason);
        });

        Ok(Self {
            ws_url,
            next_id: AtomicU64::new(1),
            closed,
            pending,
            tx,
            events: events_tx,
            reader_task: Mutex::new(Some(reader_task)),
            writer_task: Mutex::new(Some(writer_task)),
        })
    }

    /// Speaks CDP over a `--remote-debugging-pipe` pair: NUL-terminated JSON messages, written to
    /// `to_browser` and read from `from_browser`. Must run inside a Tokio runtime.
    #[cfg(unix)]
    pub fn from_pipe(
        to_browser: std::os::fd::OwnedFd,
        from_browser: std::os::fd::OwnedFd,
        hook: Option<EventHook>,
    ) -> Result<Self> {
        use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _};
        use tokio::net::unix::pipe;

        let pipe_err = |e: std::io::Error| BrowserError::Transport(format!("CDP pipe: {e}"));
        let mut sink = pipe::Sender::from_owned_fd(to_browser).map_err(pipe_err)?;
        let mut source = tokio::io::BufReader::new(
            pipe::Receiver::from_owned_fd(from_browser).map_err(pipe_err)?,
        );

        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let (events_tx, _) = broadcast::channel::<CdpEvent>(EVENT_BROADCAST_CAPACITY);
        let pending: Arc<Mutex<PendingMap>> = Arc::new(Mutex::new(HashMap::new()));
        let closed = Arc::new(AtomicBool::new(false));

        let writer_closed = Arc::clone(&closed);
        let writer_pending = Arc::clone(&pending);
        let writer_task = tokio::spawn(async move {
            while let Some(payload) = rx.recv().await {
                let sent = match sink.write_all(payload.as_bytes()).await {
                    Ok(()) => sink.write_all(&[0]).await,
                    Err(err) => Err(err),
                };
                if let Err(err) = sent {
                    fail_all_pending(
                        &writer_closed,
                        &writer_pending,
                        &format!("CDP pipe write failed: {err}"),
                    );
                    break;
                }
            }
        });

        let reader_closed = Arc::clone(&closed);
        let reader_pending = Arc::clone(&pending);
        let reader_events = events_tx.clone();
        let reader_task = tokio::spawn(async move {
            let limit = MAX_MESSAGE_BYTES as u64 + 1;
            let mut buf = Vec::new();
            let reason = loop {
                buf.clear();
                match (&mut source).take(limit).read_until(0, &mut buf).await {
                    Ok(_) if buf.last() == Some(&0) => {
                        buf.pop();
                        if let Ok(text) = std::str::from_utf8(&buf) {
                            handle_incoming_text(
                                text,
                                &reader_pending,
                                &reader_events,
                                hook.as_ref(),
                            );
                        }
                    }
                    Ok(_) if buf.len() > MAX_MESSAGE_BYTES => {
                        break "CDP pipe message exceeds 64 MiB".to_owned();
                    }
                    // EOF, with or without a message cut short.
                    Ok(_) => break "CDP pipe closed".to_owned(),
                    Err(err) => break format!("CDP pipe read error: {err}"),
                }
            };
            fail_all_pending(&reader_closed, &reader_pending, &reason);
        });

        Ok(Self {
            ws_url: String::new(),
            next_id: AtomicU64::new(1),
            closed,
            pending,
            tx,
            events: events_tx,
            reader_task: Mutex::new(Some(reader_task)),
            writer_task: Mutex::new(Some(writer_task)),
        })
    }

    /// Connected WebSocket debugger URL; empty for a pipe connection.
    #[must_use]
    pub fn ws_url(&self) -> &str {
        &self.ws_url
    }

    /// Returns `true` once the underlying WebSocket transport has closed.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Subscribes to the broadcast stream of CDP notification events.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<CdpEvent> {
        self.events.subscribe()
    }

    /// Sends a CDP JSON-RPC request and awaits its response (honoring `ctx` and `timeout`).
    pub async fn call(
        &self,
        ctx: &Ctx,
        session_id: Option<&str>,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value> {
        if ctx.err().is_some() {
            return Err(BrowserError::Cancelled);
        }
        if self.is_closed() {
            return Err(BrowserError::Transport("CDP connection is closed".into()));
        }

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut msg = Map::with_capacity(4);
        msg.insert("id".into(), Value::from(id));
        msg.insert("method".into(), Value::from(method));
        if !params.is_null() {
            msg.insert("params".into(), params);
        }
        if let Some(sid) = session_id {
            msg.insert("sessionId".into(), Value::from(sid));
        }
        let wire = serde_json::to_string(&Value::Object(msg))?;

        let (tx, rx) = oneshot::channel();
        {
            let mut map = lock_pending(&self.pending);
            if self.is_closed() {
                return Err(BrowserError::Transport("CDP connection is closed".into()));
            }
            map.insert(id, tx);
        }

        if self.tx.send(wire).is_err() {
            lock_pending(&self.pending).remove(&id);
            return Err(BrowserError::Transport("CDP writer channel closed".into()));
        }

        let sleep = tokio::time::sleep(timeout);
        tokio::pin!(sleep);

        tokio::select! {
            res = rx => {
                res.unwrap_or_else(|_| Err(BrowserError::Transport("CDP response channel dropped".into())))
            }
            () = ctx.done() => {
                lock_pending(&self.pending).remove(&id);
                Err(BrowserError::Cancelled)
            }
            () = &mut sleep => {
                lock_pending(&self.pending).remove(&id);
                Err(BrowserError::Timeout {
                    op: format!("CDP {method}"),
                    secs: timeout.as_secs().max(1),
                })
            }
        }
    }

    /// Queues a best-effort `Browser.close` command without waiting for a response.
    pub fn try_send_browser_close(&self) {
        if self.is_closed() {
            return;
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let wire = format!(r#"{{"id":{id},"method":"Browser.close"}}"#);
        let _ = self.tx.send(wire);
    }

    /// Synchronously closes the client and aborts background transport tasks.
    pub fn close(&self) {
        fail_all_pending(&self.closed, &self.pending, "CDP client closed");
        if let Some(h) = self
            .reader_task
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            h.abort();
        }
        if let Some(h) = self
            .writer_task
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            h.abort();
        }
    }
}

impl Drop for CdpClient {
    fn drop(&mut self) {
        self.close();
    }
}

fn handle_incoming_text(
    text: &str,
    pending: &Mutex<PendingMap>,
    events: &broadcast::Sender<CdpEvent>,
    hook: Option<&EventHook>,
) {
    let Ok(frame) = serde_json::from_str::<IncomingFrame>(text) else {
        return;
    };
    if let Some(id) = frame.id {
        let tx = lock_pending(pending).remove(&id);
        if let Some(tx) = tx {
            let outcome = if let Some(err) = frame.error {
                Err(BrowserError::CdpProtocol {
                    code: err.code,
                    message: err.message,
                    data: err.data.map(|v| match v {
                        Value::String(s) => s,
                        other => other.to_string(),
                    }),
                })
            } else {
                Ok(frame.result.unwrap_or_else(|| Value::Object(Map::new())))
            };
            let _ = tx.send(outcome);
        }
    } else if let Some(method) = frame.method {
        let ev = CdpEvent {
            method,
            params: frame.params.unwrap_or_else(|| Value::Object(Map::new())),
            session_id: frame.session_id,
        };
        if let Some(h) = hook {
            h(&ev);
        }
        let _ = events.send(ev);
    }
}

fn fail_all_pending(closed: &AtomicBool, pending: &Mutex<PendingMap>, reason: &str) {
    closed.store(true, Ordering::Release);
    let waiters: Vec<_> = lock_pending(pending).drain().collect();
    for (_, tx) in waiters {
        let _ = tx.send(Err(BrowserError::Transport(reason.to_owned())));
    }
}

#[cfg(all(test, unix))]
mod pipe_tests {
    use std::io::{BufRead as _, BufReader, Write as _};
    use std::time::Duration;

    use noruma_llm::context::Ctx;
    use serde_json::{Value, json};

    use super::CdpClient;
    use crate::error::BrowserError;

    /// A client wired to a fake browser: the browser's end reads requests and writes replies.
    fn wired() -> (
        CdpClient,
        BufReader<std::io::PipeReader>,
        std::io::PipeWriter,
    ) {
        let (to_r, to_w) = std::io::pipe().unwrap();
        let (from_r, from_w) = std::io::pipe().unwrap();
        let client = CdpClient::from_pipe(to_w.into(), from_r.into(), None).unwrap();
        (client, BufReader::new(to_r), from_w)
    }

    fn read_request(r: &mut BufReader<std::io::PipeReader>) -> Value {
        let mut buf = Vec::new();
        r.read_until(0, &mut buf).unwrap();
        assert_eq!(buf.pop(), Some(0));
        serde_json::from_slice(&buf).unwrap()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_call_gets_its_reply() {
        let (client, mut requests, mut replies) = wired();
        let browser = std::thread::spawn(move || {
            let req = read_request(&mut requests);
            assert_eq!(req["method"], "Browser.getVersion");
            let reply = json!({ "id": req["id"], "result": { "product": "x" } });
            replies.write_all(format!("{reply}\0").as_bytes()).unwrap();
            (requests, replies)
        });
        let got = client
            .call(
                &Ctx::background(),
                None,
                "Browser.getVersion",
                json!({}),
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert_eq!(got, json!({ "product": "x" }));
        let _ = browser.join().unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn events_reach_subscribers() {
        let (client, _requests, mut replies) = wired();
        let mut events = client.subscribe();
        replies
            .write_all(b"{\"method\":\"Target.targetCreated\",\"params\":{}}\0")
            .unwrap();
        let ev = tokio::time::timeout(Duration::from_secs(5), events.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ev.method, "Target.targetCreated");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_closed_pipe_fails_the_waiting_call() {
        let (client, mut requests, replies) = wired();
        let browser = std::thread::spawn(move || {
            read_request(&mut requests);
            drop(replies);
            requests
        });
        let err = client
            .call(
                &Ctx::background(),
                None,
                "Browser.getVersion",
                json!({}),
                Duration::from_secs(5),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, BrowserError::Transport(_)), "{err:?}");
        assert!(client.is_closed());
        let _ = browser.join().unwrap();
    }
}
