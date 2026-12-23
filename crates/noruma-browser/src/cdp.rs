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

/// A call waiting for its reply.
struct PendingCall {
    session_id: Option<String>,
    reply: oneshot::Sender<Result<Value>>,
}

type PendingMap = HashMap<u64, PendingCall>;

/// The event channel; `None` once the connection is gone, which ends every subscription.
type Events = Arc<Mutex<Option<broadcast::Sender<CdpEvent>>>>;

/// Full-duplex CDP WebSocket client.
pub struct CdpClient {
    ws_url: String,
    next_id: AtomicU64,
    closed: Arc<AtomicBool>,
    pending: Arc<Mutex<PendingMap>>,
    tx: mpsc::UnboundedSender<String>,
    events: Events,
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

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn new_events() -> Events {
    Arc::new(Mutex::new(Some(
        broadcast::channel(EVENT_BROADCAST_CAPACITY).0,
    )))
}

/// Forgets a call whose caller is gone.
struct ForgetCall<'a> {
    pending: &'a Mutex<PendingMap>,
    id: u64,
}

impl Drop for ForgetCall<'_> {
    fn drop(&mut self) {
        lock(self.pending).remove(&self.id);
    }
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
        let events = new_events();
        let pending: Arc<Mutex<PendingMap>> = Arc::new(Mutex::new(HashMap::new()));
        let closed = Arc::new(AtomicBool::new(false));

        let writer_closed = Arc::clone(&closed);
        let writer_pending = Arc::clone(&pending);
        let writer_events = Arc::clone(&events);
        let writer_task = tokio::spawn(async move {
            while let Some(payload) = rx.recv().await {
                if let Err(err) = sink.send(Message::Text(payload.into())).await {
                    fail_all_pending(
                        &writer_closed,
                        &writer_pending,
                        &writer_events,
                        &format!("WebSocket write failed: {err}"),
                    );
                    break;
                }
            }
            let _ = sink.close().await;
        });

        let reader_closed = Arc::clone(&closed);
        let reader_pending = Arc::clone(&pending);
        let reader_events = Arc::clone(&events);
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
            fail_all_pending(&reader_closed, &reader_pending, &reader_events, &reason);
        });

        Ok(Self {
            ws_url,
            next_id: AtomicU64::new(1),
            closed,
            pending,
            tx,
            events,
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
        let events = new_events();
        let pending: Arc<Mutex<PendingMap>> = Arc::new(Mutex::new(HashMap::new()));
        let closed = Arc::new(AtomicBool::new(false));

        let writer_closed = Arc::clone(&closed);
        let writer_pending = Arc::clone(&pending);
        let writer_events = Arc::clone(&events);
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
                        &writer_events,
                        &format!("CDP pipe write failed: {err}"),
                    );
                    break;
                }
            }
        });

        let reader_closed = Arc::clone(&closed);
        let reader_pending = Arc::clone(&pending);
        let reader_events = Arc::clone(&events);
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
                        // A page decides how large a reply gets: only the call that asked for it
                        // fails.
                        if let Some(id) = reply_id(&buf)
                            && let Some(call) = lock(&reader_pending).remove(&id)
                        {
                            let _ = call.reply.send(Err(BrowserError::Transport(
                                "CDP reply exceeds 64 MiB".into(),
                            )));
                        }
                        while buf.last().is_some_and(|&b| b != 0) {
                            buf.clear();
                            // An error or the end shows again in the next read of the loop.
                            let _ = (&mut source).take(1 << 20).read_until(0, &mut buf).await;
                        }
                    }
                    // EOF, with or without a message cut short.
                    Ok(_) => break "CDP pipe closed".to_owned(),
                    Err(err) => break format!("CDP pipe read error: {err}"),
                }
            };
            fail_all_pending(&reader_closed, &reader_pending, &reader_events, &reason);
        });

        Ok(Self {
            ws_url: String::new(),
            next_id: AtomicU64::new(1),
            closed,
            pending,
            tx,
            events,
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

    /// Subscribes to the broadcast stream of CDP notification events, which closes when the
    /// connection does.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<CdpEvent> {
        match &*lock(&self.events) {
            Some(events) => events.subscribe(),
            None => broadcast::channel(1).1,
        }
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

        let (reply, rx) = oneshot::channel();
        {
            let mut map = lock(&self.pending);
            if self.is_closed() {
                return Err(BrowserError::Transport("CDP connection is closed".into()));
            }
            let session_id = session_id.map(str::to_owned);
            map.insert(id, PendingCall { session_id, reply });
        }
        let _forget = ForgetCall {
            pending: &self.pending,
            id,
        };

        if self.tx.send(wire).is_err() {
            return Err(BrowserError::Transport("CDP writer channel closed".into()));
        }

        let sleep = tokio::time::sleep(timeout);
        tokio::pin!(sleep);

        tokio::select! {
            res = rx => {
                res.unwrap_or_else(|_| Err(BrowserError::Transport("CDP response channel dropped".into())))
            }
            () = ctx.done() => Err(BrowserError::Cancelled),
            () = &mut sleep => Err(BrowserError::Timeout {
                op: format!("CDP {method}"),
                secs: timeout.as_secs().max(1),
            }),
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
        fail_all_pending(
            &self.closed,
            &self.pending,
            &self.events,
            "CDP client closed",
        );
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

/// The id of the reply whose first bytes are `head`; Chromium writes the id first.
fn reply_id(head: &[u8]) -> Option<u64> {
    let digits = head.strip_prefix(b"{\"id\":")?;
    let end = digits.iter().position(|b| !b.is_ascii_digit())?;
    std::str::from_utf8(&digits[..end]).ok()?.parse().ok()
}

/// `text` with every `\uXXXX` escape of an unpaired surrogate made U+FFFD. Chromium sends page
/// strings as they are, and a string cut inside an emoji is no valid JSON for `serde_json`.
fn repair_surrogates(text: &str) -> String {
    /// The code unit of the `\uXXXX` escape at the start of `s`.
    fn unit(s: &str) -> Option<u32> {
        let hex = s.strip_prefix("\\u")?.get(..4)?;
        u32::from_str_radix(hex, 16).ok()
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('\\') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let len = match unit(rest) {
            Some(0xd800..=0xdbff) if matches!(unit(&rest[6..]), Some(0xdc00..=0xdfff)) => 12,
            Some(0xd800..=0xdfff) => {
                out.push('\u{fffd}');
                rest = &rest[6..];
                continue;
            }
            Some(_) => 6,
            // The backslash and what it escapes.
            None => 1 + rest[1..].chars().next().map_or(0, char::len_utf8),
        };
        out.push_str(&rest[..len]);
        rest = &rest[len..];
    }
    out.push_str(rest);
    out
}

fn handle_incoming_text(
    text: &str,
    pending: &Mutex<PendingMap>,
    events: &Mutex<Option<broadcast::Sender<CdpEvent>>>,
    hook: Option<&EventHook>,
) {
    let parsed = serde_json::from_str::<IncomingFrame>(text)
        .or_else(|_| serde_json::from_str(&repair_surrogates(text)));
    let Ok(frame) = parsed else {
        return;
    };
    if let Some(id) = frame.id {
        let call = lock(pending).remove(&id);
        if let Some(PendingCall { reply: tx, .. }) = call {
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
        // Chromium never answers what a page was asked before it went away.
        match ev.method.as_str() {
            "Inspector.targetCrashed" => {
                fail_session(pending, ev.session_id.as_deref(), "the page crashed");
            }
            "Target.detachedFromTarget" => {
                let gone = ev.params.get("sessionId").and_then(Value::as_str);
                if gone.is_some() {
                    fail_session(pending, gone, "the page was closed");
                }
            }
            _ => {}
        }
        if let Some(events) = &*lock(events) {
            let _ = events.send(ev);
        }
    }
}

/// Fails every call waiting on `session_id`.
fn fail_session(pending: &Mutex<PendingMap>, session_id: Option<&str>, reason: &str) {
    let waiting: Vec<PendingCall> = lock(pending)
        .extract_if(|_, call| call.session_id.as_deref() == session_id)
        .map(|(_, call)| call)
        .collect();
    for call in waiting {
        let _ = call
            .reply
            .send(Err(BrowserError::Transport(reason.to_owned())));
    }
}

fn fail_all_pending(
    closed: &AtomicBool,
    pending: &Mutex<PendingMap>,
    events: &Mutex<Option<broadcast::Sender<CdpEvent>>>,
    reason: &str,
) {
    closed.store(true, Ordering::Release);
    lock(events).take();
    let waiting: Vec<_> = lock(pending).drain().collect();
    for (_, call) in waiting {
        let _ = call
            .reply
            .send(Err(BrowserError::Transport(reason.to_owned())));
    }
}

#[cfg(all(test, unix))]
mod pipe_tests {
    use std::io::{BufRead as _, BufReader, Write as _};
    use std::time::Duration;

    use noruma_llm::context::Ctx;
    use serde_json::{Value, json};

    use super::{CdpClient, repair_surrogates};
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

    const CALL: Duration = Duration::from_secs(5);

    #[tokio::test(flavor = "multi_thread")]
    async fn a_string_cut_inside_an_emoji_still_arrives() {
        let (client, mut requests, mut replies) = wired();
        std::thread::spawn(move || {
            let id = read_request(&mut requests)["id"].clone();
            // As Chromium answers `"a\ud83d"`, with whole pairs and an escaped backslash.
            let value = r"a\ud83d \ud83d\ude00 \\ud83d \ude00\n\u00e9";
            let reply = format!(r#"{{"id":{id},"result":{{"value":"{value}"}}}}"#);
            replies.write_all(format!("{reply}\0").as_bytes()).unwrap();
            (requests, replies)
        });
        let got = client
            .call(
                &Ctx::background(),
                None,
                "Runtime.evaluate",
                json!({}),
                CALL,
            )
            .await
            .unwrap();
        assert_eq!(got["value"], "a\u{fffd} \u{1f600} \\ud83d \u{fffd}\n\u{e9}");
        // Text cut anywhere is no reason to panic.
        for cut in [r"\", r"\u", r"\ud8", r"\ud83d", r"\ud83d\ud", "\\\u{1f600}"] {
            repair_surrogates(cut);
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_page_that_is_gone_fails_its_calls_and_no_others() {
        for (event, reason) in [
            (
                json!({ "method": "Inspector.targetCrashed", "params": {}, "sessionId": "S1" }),
                "the page crashed",
            ),
            (
                json!({ "method": "Target.detachedFromTarget", "params": { "sessionId": "S1" } }),
                "the page was closed",
            ),
        ] {
            let (client, mut requests, mut replies) = wired();
            std::thread::spawn(move || {
                let ids = [(); 2].map(|()| read_request(&mut requests));
                let other = ids.iter().find(|r| r["sessionId"] == "S2").unwrap();
                let reply = json!({ "id": other["id"], "result": { "ok": true } });
                replies
                    .write_all(format!("{event}\0{reply}\0").as_bytes())
                    .unwrap();
                (requests, replies)
            });
            let ctx = Ctx::background();
            let call = |sid| client.call(&ctx, Some(sid), "Runtime.evaluate", json!({}), CALL);
            let (gone, other) = tokio::join!(call("S1"), call("S2"));
            assert!(
                matches!(&gone, Err(BrowserError::Transport(why)) if why == reason),
                "{gone:?}"
            );
            assert_eq!(other.unwrap(), json!({ "ok": true }));
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_oversized_reply_fails_its_call_and_not_the_connection() {
        let (client, mut requests, mut replies) = wired();
        std::thread::spawn(move || {
            let id = read_request(&mut requests)["id"].clone();
            write!(replies, r#"{{"id":{id},"result":{{"value":""#).unwrap();
            let part = vec![b'a'; 1 << 20];
            for _ in 0..66 {
                replies.write_all(&part).unwrap();
            }
            replies.write_all(b"\"}}\0").unwrap();
            let id = read_request(&mut requests)["id"].clone();
            write!(
                replies,
                "{}\0",
                json!({ "id": id, "result": { "ok": true } })
            )
            .unwrap();
            (requests, replies)
        });
        let ctx = Ctx::background();
        let long = Duration::from_secs(60);
        let big = client.call(&ctx, None, "Runtime.evaluate", json!({}), long);
        let err = big.await.unwrap_err().to_string();
        assert!(err.contains("exceeds 64 MiB"), "{err}");
        let next = client.call(&ctx, None, "Runtime.evaluate", json!({}), long);
        assert_eq!(next.await.unwrap(), json!({ "ok": true }));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_dead_browser_ends_the_event_stream() {
        let (client, requests, replies) = wired();
        let mut events = client.subscribe();
        drop((requests, replies));
        let end = tokio::time::timeout(CALL, events.recv()).await;
        assert!(end.expect("the stream ends").is_err());
        assert!(client.subscribe().recv().await.is_err());
    }
}
