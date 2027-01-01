//! Stdio MCP server subprocess transport and client entrypoints.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{self, BufReader, ErrorKind, PipeReader, PipeWriter, Read, Write};
use std::os::fd::AsFd;
use std::os::unix::process::CommandExt as _;
use std::path::Path;
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::RawJson;
use noruma_tool::sys::{self, OsSys, Sys};
use rustix::event::{PollFd, PollFlags, poll};
use rustix::io::Errno;
use rustix::process::{Pid, Signal, WaitId, WaitIdOptions, kill_process_group, waitid};
use serde_json::{Value, json};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::cache::ResponseCache;
use crate::error::{McpError, Result};
use crate::mcp::{Client, ClientConfig, Closer};
use crate::process;
use crate::protocol::{NegotiatedProtocol, RequestId};
use crate::transport::{
    CallMeta, FrameId, IncomingFrame, NotificationRouter, RpcRequest, RpcResponse,
    SubscriptionHandle, Transport, attach_progress_token, lock, parse_frame, response_id,
    server_request_reply,
};

/// Configuration for connecting to a local MCP server subprocess over `stdio`.
#[derive(Clone, Default)]
pub struct StdioConfig {
    /// Logical server name used in `mcp__<server>__<tool>` names.
    pub server: String,
    /// Executable name or path.
    pub command: String,
    /// Command-line arguments passed to the server subprocess.
    pub args: Vec<String>,
    /// Extra environment variables merged over the host environment.
    pub env: BTreeMap<String, String>,
    /// High-level MCP client configuration (protocol mode, capabilities, caching, elicitation, tasks).
    pub client: ClientConfig,
}

impl StdioConfig {
    /// Creates a [`StdioConfig`] targeting `command` under logical server name `server`.
    #[must_use]
    pub fn new(server: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            server: server.into(),
            command: command.into(),
            ..Self::default()
        }
    }
}

/// Spawns a local MCP stdio server subprocess using [`StdioConfig`] and completes protocol
/// negotiation.
pub async fn connect_stdio(ctx: &Ctx, cfg: StdioConfig) -> Result<Client> {
    connect_stdio_with(&OsSys, ctx, cfg).await
}

/// [`connect_stdio`] reading environment and `PATH` from `sys`.
pub async fn connect_stdio_with(sys: &dyn Sys, ctx: &Ctx, cfg: StdioConfig) -> Result<Client> {
    let mut cmd = process::command(sys, &cfg.command, &cfg.args);
    if !cfg.env.is_empty() {
        let mut e = sys.environ();
        e.extend(cfg.env.iter().map(|(k, v)| (k.clone(), v.clone())));
        cmd.env = Some(e);
    }
    let mut c = cmd.prepare(sys)?;
    let p = pipes().map_err(|e| McpError::Process(format!("{PIPE_SYSCALL}: {e}")))?;
    c.stdin(Stdio::from(p.child_stdin))
        .stdout(Stdio::from(p.child_stdout))
        .stderr(Stdio::null())
        // Its own group, so that closing reaches the server behind an `npx` or shell wrapper.
        .process_group(0);
    let (stdin, stdout) = (Arc::new(p.stdin), Arc::new(p.stdout));
    let cache = Arc::new(ResponseCache::new(cfg.client.cache_enabled));
    let router = NotificationRouter::new(Arc::clone(&cache));
    let server = Arc::new(Mutex::new(None));
    let closer: Box<dyn Closer> = Box::new(StdioCloser {
        child: Arc::clone(&server),
        stdin: Arc::clone(&stdin),
        stdout: Arc::clone(&stdout),
    });
    let transport = StdioTransport::new(
        Box::new(SharedReader(Arc::clone(&stdout))),
        Box::new(SharedWriter(Arc::clone(&stdin))),
        Some(closer),
        router,
    )
    .map_err(|e| McpError::Process(format!("cannot start a thread: {e}")))?;
    // Only once its threads run: a server without them could not be talked to.
    *lock(&server) = Some(c.spawn().map_err(|e| cmd.spawn_error(&e))?);
    drop(c);
    let client = Client::from_parts(cfg.server, transport, cache, cfg.client);
    if let Err(e) = client.handshake(ctx).await {
        let _ = client.close();
        return Err(e);
    }
    Ok(client)
}

#[cfg(test)]
pub(crate) async fn new_client_with_conn(
    ctx: &Ctx,
    server: &str,
    r: Box<dyn Read + Send>,
    w: Box<dyn Write + Send>,
    closer: Option<Box<dyn Closer>>,
    cfg: ClientConfig,
) -> Result<(Client, Arc<StdioTransport>)> {
    let cache = Arc::new(ResponseCache::new(cfg.cache_enabled));
    let router = NotificationRouter::new(Arc::clone(&cache));
    let transport = StdioTransport::new(r, w, closer, router)?;
    let dyn_transport: Arc<dyn Transport> = Arc::clone(&transport) as Arc<dyn Transport>;
    let client = Client::from_parts(server.to_owned(), dyn_transport, cache, cfg);
    if let Err(e) = client.handshake(ctx).await {
        let _ = client.close();
        return Err(e);
    }
    Ok((client, transport))
}

// ---------------------------------------------------------------- Newline JSON-RPC stdio transport

const START_BUF: usize = 64 * 1024;
const MAX_LINE: usize = 8 * 1024 * 1024;

#[derive(Default)]
pub(crate) struct ConnState {
    pub(crate) pending: HashMap<RequestId, oneshot::Sender<Result<RpcResponse>>>,
    pub(crate) subscription_ids: HashSet<RequestId>,
}

struct WriteJob {
    data: Vec<u8>,
    wrote: Option<oneshot::Sender<Result<()>>>,
}

pub(crate) struct StdioTransport {
    pub(crate) st: Arc<Mutex<ConnState>>,
    next_id: AtomicI64,
    jobs: mpsc::Sender<WriteJob>,
    closed: CancellationToken,
    router: Arc<NotificationRouter>,
    closer: Option<Box<dyn Closer>>,
}

impl StdioTransport {
    pub(crate) fn new(
        mut r: Box<dyn Read + Send>,
        w: Box<dyn Write + Send>,
        closer: Option<Box<dyn Closer>>,
        router: Arc<NotificationRouter>,
    ) -> io::Result<Arc<Self>> {
        let st = Arc::new(Mutex::new(ConnState::default()));
        let closed = CancellationToken::new();
        let (jobs, queue) = mpsc::channel();
        // `thread::spawn` panics when the system has no thread left to give.
        thread::Builder::new().spawn(move || write_loop(w, queue))?;
        let (rst, rclosed, rrouter, rjobs) = (
            Arc::clone(&st),
            closed.clone(),
            Arc::clone(&router),
            jobs.clone(),
        );
        thread::Builder::new()
            .spawn(move || read_loop(&rst, &rclosed, &rrouter, &rjobs, &mut *r))?;
        Ok(Arc::new(Self {
            st,
            next_id: AtomicI64::new(1),
            jobs,
            closed,
            router,
            closer,
        }))
    }

    fn alloc_id(&self) -> RequestId {
        RequestId::Int(self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    fn encode_line(req: &RpcRequest<'_>) -> Result<Vec<u8>> {
        let mut data = serde_json::to_vec(req)?;
        data.push(b'\n');
        Ok(data)
    }

    async fn send_bytes(&self, data: Vec<u8>) -> Result<()> {
        let (wrote, written) = oneshot::channel();
        self.jobs
            .send(WriteJob {
                data,
                wrote: Some(wrote),
            })
            .map_err(|_| McpError::Transport("mcp: connection closed".into()))?;
        written
            .await
            .map_err(|_| McpError::Transport("mcp: connection closed".into()))?
    }

    /// Queues `notifications/cancelled` for the request `id`.
    fn send_cancelled_best_effort(&self, id: &RequestId, reason: &str) {
        let params = json!({
            "requestId": id,
            "reason": reason,
        });
        let req = RpcRequest::notification("notifications/cancelled", &params);
        if let Ok(data) = Self::encode_line(&req) {
            let _ = self.jobs.send(WriteJob { data, wrote: None });
        }
    }
}

/// A call waiting for its response. Dropped before the response came (the context ended, the
/// future was dropped, the write failed), it forgets the request and tells the server to stop.
struct PendingCall<'a> {
    transport: &'a StdioTransport,
    ctx: &'a Ctx,
    id: &'a RequestId,
    /// `initialize` must not be cancelled.
    cancellable: bool,
}

impl Drop for PendingCall<'_> {
    fn drop(&mut self) {
        let unanswered = lock(&self.transport.st).pending.remove(self.id).is_some();
        if unanswered && self.cancellable && !self.transport.closed.is_cancelled() {
            let reason = self
                .ctx
                .err()
                .map_or_else(|| "request dropped".to_owned(), |e| e.to_string());
            self.transport.send_cancelled_best_effort(self.id, &reason);
        }
    }
}

impl Transport for StdioTransport {
    fn call<'a>(
        &'a self,
        ctx: &'a Ctx,
        method: &'static str,
        mut params: Value,
        meta: CallMeta,
    ) -> BoxFuture<'a, Result<Option<RawJson>>> {
        Box::pin(async move {
            let _progress_guard = meta.on_progress.map(|cb| {
                let (token, guard) = self.router.alloc_progress(cb);
                attach_progress_token(&mut params, &token);
                guard
            });
            let id = self.alloc_id();
            let data = Self::encode_line(&RpcRequest::request(&id, method, &params))?;
            let (tx, rx) = oneshot::channel();
            lock(&self.st).pending.insert(id.clone(), tx);
            let _pending = PendingCall {
                transport: self,
                ctx,
                id: &id,
                cancellable: method != "initialize",
            };

            tokio::select! {
                biased;
                res = self.send_bytes(data) => res?,
                () = ctx.done() => return Err(McpError::from_ctx(ctx)),
            }

            tokio::select! {
                biased;
                Ok(resp) = rx => {
                    let resp = resp?;
                    match resp.error {
                        Some(e) => Err(McpError::Rpc(e)),
                        None => Ok(resp.result),
                    }
                }
                () = ctx.done() => Err(McpError::from_ctx(ctx)),
                () = self.closed.cancelled() => {
                    Err(McpError::Transport("mcp: connection closed".into()))
                }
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
            let data = Self::encode_line(&RpcRequest::notification(method, &params))?;
            let write_fut = self.send_bytes(data);
            tokio::pin!(write_fut);
            tokio::select! {
                biased;
                res = &mut write_fut => res,
                () = ctx.done() => Err(McpError::from_ctx(ctx)),
            }
        })
    }

    fn subscribe<'a>(
        &'a self,
        ctx: &'a Ctx,
        params: Value,
    ) -> BoxFuture<'a, Result<SubscriptionHandle>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let data =
                Self::encode_line(&RpcRequest::request(&id, "subscriptions/listen", &params))?;
            let (ack_rx, ev_rx) = self.router.register_subscription(id.clone());
            lock(&self.st).subscription_ids.insert(id.clone());

            let write_fut = self.send_bytes(data);
            tokio::pin!(write_fut);
            let write_res = tokio::select! {
                biased;
                res = &mut write_fut => res,
                () = ctx.done() => {
                    lock(&self.st).subscription_ids.remove(&id);
                    self.router.unregister_subscription(&id);
                    return Err(McpError::from_ctx(ctx));
                }
            };
            if let Err(e) = write_res {
                lock(&self.st).subscription_ids.remove(&id);
                self.router.unregister_subscription(&id);
                return Err(e);
            }

            let acknowledged = tokio::select! {
                biased;
                res = ack_rx => match res {
                    Ok(Ok(filter)) => filter,
                    Ok(Err(e)) => {
                        lock(&self.st).subscription_ids.remove(&id);
                        return Err(e);
                    }
                    Err(_) => {
                        lock(&self.st).subscription_ids.remove(&id);
                        return Err(McpError::Transport("mcp: connection closed".into()));
                    }
                },
                () = ctx.done() => {
                    lock(&self.st).subscription_ids.remove(&id);
                    self.router.unregister_subscription(&id);
                    self.send_cancelled_best_effort(&id, "subscription setup canceled");
                    return Err(McpError::from_ctx(ctx));
                }
                () = self.closed.cancelled() => {
                    lock(&self.st).subscription_ids.remove(&id);
                    self.router.unregister_subscription(&id);
                    return Err(McpError::Transport("mcp: connection closed".into()));
                }
            };

            let st = Arc::clone(&self.st);
            let router = Arc::clone(&self.router);
            let jobs = self.jobs.clone();
            let cancel_id = id.clone();
            let cancel: Box<dyn FnOnce() + Send> = Box::new(move || {
                lock(&st).subscription_ids.remove(&cancel_id);
                router.unregister_subscription(&cancel_id);
                let params = json!({
                    "requestId": cancel_id,
                    "reason": "subscription closed",
                });
                let req = RpcRequest::notification("notifications/cancelled", &params);
                if let Ok(data) = StdioTransport::encode_line(&req) {
                    let _ = jobs.send(WriteJob { data, wrote: None });
                }
            });

            Ok(SubscriptionHandle {
                id,
                acknowledged,
                rx: ev_rx,
                cancel: Some(cancel),
            })
        })
    }

    fn set_negotiated(&self, _proto: NegotiatedProtocol, _legacy_session_id: Option<String>) {}

    fn may_ignore_unknown_requests(&self) -> bool {
        true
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
        self.closed.is_cancelled()
    }

    fn close(&self) -> Result<()> {
        self.closed.cancel();
        self.router.close_all("mcp: connection closed");
        match &self.closer {
            Some(c) => c.close(),
            None => Ok(()),
        }
    }
}

impl Drop for StdioTransport {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// Ends the call or subscription `id` with `err`, if it is waiting.
fn fail_request(st: &Mutex<ConnState>, router: &NotificationRouter, id: &RequestId, err: McpError) {
    let (call, is_sub) = {
        let mut g = lock(st);
        (g.pending.remove(id), g.subscription_ids.remove(id))
    };
    if let Some(call) = call {
        let _ = call.send(Err(err));
    } else if is_sub {
        router.fail_subscription(id, err);
    }
}

fn read_loop(
    st: &Mutex<ConnState>,
    closed: &CancellationToken,
    router: &NotificationRouter,
    jobs: &mpsc::Sender<WriteJob>,
    r: &mut dyn Read,
) {
    let mut sc = Scanner::new();
    while let Some(line) = sc.scan(r) {
        let line = match line {
            Line::Whole(line) => line,
            Line::TooLong(id) => {
                if let Some(id) = id {
                    let err = format!("mcp: response exceeds {MAX_LINE} bytes");
                    fail_request(st, router, &id, McpError::Transport(err));
                }
                continue;
            }
        };
        if line.is_empty() {
            continue;
        }
        let frame = match parse_frame(line) {
            Ok(frame) => frame,
            Err(e) => {
                // Not a message (a log line), or a response this client cannot read.
                if let Some(id) = response_id(line) {
                    let err = format!("mcp: malformed response: {e}");
                    fail_request(st, router, &id, McpError::Protocol(err));
                }
                continue;
            }
        };
        match frame {
            IncomingFrame::Response(resp) => {
                if resp.id == RequestId::Int(0) {
                    continue;
                }
                let (ch, is_sub) = {
                    let mut g = lock(st);
                    let ch = g.pending.remove(&resp.id);
                    let is_sub = ch.is_none() && g.subscription_ids.remove(&resp.id);
                    (ch, is_sub)
                };
                if let Some(ch) = ch {
                    let _ = ch.send(Ok(resp));
                } else if is_sub {
                    match resp.error {
                        Some(err) => router.fail_subscription(&resp.id, McpError::Rpc(err)),
                        None => router.finish_subscription(&resp.id),
                    }
                }
            }
            IncomingFrame::Notification { method, params } => {
                router.dispatch_notification(&method, params);
            }
            IncomingFrame::ServerRequest { id, method } => {
                let reply = server_request_reply(&id, &method);
                if let Ok(mut data) = serde_json::to_vec(&reply) {
                    data.push(b'\n');
                    let _ = jobs.send(WriteJob { data, wrote: None });
                }
            }
        }
    }
    closed.cancel();
    router.close_all("mcp: connection closed");
}

fn write_loop(mut w: Box<dyn Write + Send>, jobs: mpsc::Receiver<WriteJob>) {
    for job in jobs {
        // Whoever queued it gave up while an earlier write was blocked.
        if job.wrote.as_ref().is_some_and(oneshot::Sender::is_closed) {
            continue;
        }
        let res = w.write_all(&job.data).map_err(McpError::Io);
        if let Some(wrote) = job.wrote {
            let _ = wrote.send(res);
        }
    }
}

/// One line of the server's stdout.
pub(crate) enum Line<'a> {
    Whole(&'a [u8]),
    /// A line over [`MAX_LINE`], read past without keeping it: the id of the response it held.
    TooLong(Option<RequestId>),
}

pub(crate) struct Scanner {
    buf: Vec<u8>,
    limit: usize,
    start: usize,
    end: usize,
    /// How many of the bytes from `start` are known to hold no newline.
    searched: usize,
    done: bool,
}

impl Scanner {
    pub(crate) fn new() -> Scanner {
        Self::with_limit(MAX_LINE)
    }

    fn with_limit(limit: usize) -> Scanner {
        Scanner {
            buf: vec![0; START_BUF.min(limit)],
            limit,
            start: 0,
            end: 0,
            searched: 0,
            done: false,
        }
    }

    pub(crate) fn scan(&mut self, r: &mut dyn Read) -> Option<Line<'_>> {
        loop {
            let from = self.start + self.searched;
            if let Some(i) = self.buf[from..self.end].iter().position(|&b| b == b'\n') {
                let s = self.start;
                self.start = from + i + 1;
                self.searched = 0;
                return Some(Line::Whole(drop_cr(&self.buf[s..from + i])));
            }
            self.searched = self.end - self.start;
            if self.done {
                if self.start == self.end {
                    return None;
                }
                let s = self.start;
                self.start = self.end;
                self.searched = 0;
                return Some(Line::Whole(drop_cr(&self.buf[s..self.end])));
            }
            let len = self.buf.len();
            if self.start > 0 && (self.end == len || self.start > len / 2) {
                self.buf.copy_within(self.start..self.end, 0);
                self.end -= self.start;
                self.start = 0;
            }
            if self.end == len {
                if len >= self.limit {
                    return Some(Line::TooLong(self.skip_line(r)));
                }
                self.buf.resize((len * 2).min(self.limit), 0);
            }
            self.fill(r);
        }
    }

    /// Reads once into the free end of the buffer.
    fn fill(&mut self, r: &mut dyn Read) {
        loop {
            match r.read(&mut self.buf[self.end..]) {
                Ok(0) => self.done = true,
                Ok(n) => self.end += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => self.done = true,
            }
            return;
        }
    }

    /// Reads past the current line, returning the id of the response in it.
    fn skip_line(&mut self, r: &mut dyn Read) -> Option<RequestId> {
        let mut rest = BufReader::new(RestOfLine {
            scanner: self,
            r,
            ended: false,
        });
        let id = serde_json::from_reader::<_, FrameId>(&mut rest);
        let _ = io::copy(&mut rest, &mut io::sink());
        id.ok().and_then(FrameId::response)
    }
}

/// The unread part of the scanner's current line.
struct RestOfLine<'a> {
    scanner: &'a mut Scanner,
    r: &'a mut dyn Read,
    ended: bool,
}

impl Read for RestOfLine<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let sc = &mut *self.scanner;
        if self.ended {
            return Ok(0);
        }
        if sc.start == sc.end {
            (sc.start, sc.end, sc.searched) = (0, 0, 0);
            if !sc.done {
                sc.fill(self.r);
            }
        }
        let n = out.len().min(sc.end - sc.start);
        let data = &sc.buf[sc.start..sc.start + n];
        let (n, newline) = match data.iter().position(|&b| b == b'\n') {
            Some(i) => (i, 1),
            None => (n, 0),
        };
        out[..n].copy_from_slice(&data[..n]);
        sc.start += n + newline;
        sc.searched = 0;
        self.ended = newline == 1;
        Ok(n)
    }
}

fn drop_cr(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r").unwrap_or(line)
}

// ---------------------------------------------------------------- Non-blocking poll pipes

const PIPE_SYSCALL: &str = if cfg!(target_os = "linux") {
    "pipe2"
} else {
    "pipe"
};

struct Pipes {
    stdin: PollPipe<PipeWriter>,
    child_stdin: PipeReader,
    stdout: PollPipe<PipeReader>,
    child_stdout: PipeWriter,
}

fn pipes() -> io::Result<Pipes> {
    let (child_stdin, stdin) = io::pipe()?;
    let (stdout, child_stdout) = io::pipe()?;
    Ok(Pipes {
        stdin: PollPipe::new("|1", stdin)?,
        child_stdin,
        stdout: PollPipe::new("|0", stdout)?,
        child_stdout,
    })
}

struct PollPipe<F> {
    name: &'static str,
    f: Mutex<Option<F>>,
    closing: AtomicBool,
    wake_r: PipeReader,
    wake_w: PipeWriter,
}

impl<F: AsFd> PollPipe<F> {
    fn new(name: &'static str, f: F) -> io::Result<PollPipe<F>> {
        rustix::io::ioctl_fionbio(&f, true)?;
        let (wake_r, wake_w) = io::pipe()?;
        Ok(PollPipe {
            name,
            f: Mutex::new(Some(f)),
            closing: AtomicBool::new(false),
            wake_r,
            wake_w,
        })
    }

    fn io<T>(
        &self,
        g: Option<&F>,
        op: &str,
        events: PollFlags,
        mut call: impl FnMut(&F) -> io::Result<T>,
    ) -> io::Result<T> {
        loop {
            let Some(f) = g.filter(|_| !self.closing.load(Ordering::Acquire)) else {
                return Err(io::Error::other(sys::path_error_text(
                    op,
                    Path::new(self.name),
                    "file already closed",
                )));
            };
            match call(f) {
                Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(io::Error::other(sys::path_error(
                        op,
                        Path::new(self.name),
                        &e,
                    )));
                }
                Ok(v) => return Ok(v),
            }
            let mut fds = [
                PollFd::new(f, events),
                PollFd::new(&self.wake_r, PollFlags::IN),
            ];
            match poll(&mut fds, None) {
                Ok(_) | Err(Errno::INTR) => {}
                Err(e) => {
                    return Err(io::Error::other(sys::path_error(
                        op,
                        Path::new(self.name),
                        &e.into(),
                    )));
                }
            }
        }
    }

    fn close(&self) {
        if !self.closing.swap(true, Ordering::AcqRel) {
            let _ = (&self.wake_w).write_all(&[0]);
        }
        lock(&self.f).take();
    }
}

impl PollPipe<PipeWriter> {
    fn write_all(&self, data: &[u8]) -> io::Result<()> {
        let g = lock(&self.f);
        let mut off = 0;
        while off < data.len() {
            off += self.io(g.as_ref(), "write", PollFlags::OUT, |mut f| {
                f.write(&data[off..])
            })?;
        }
        Ok(())
    }
}

struct SharedReader(Arc<PollPipe<PipeReader>>);

impl Read for SharedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let g = lock(&self.0.f);
        self.0
            .io(g.as_ref(), "read", PollFlags::IN, |mut f| f.read(buf))
    }
}

struct SharedWriter(Arc<PollPipe<PipeWriter>>);

impl Write for SharedWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.0.write_all(data)?;
        Ok(data.len())
    }
    fn write_all(&mut self, data: &[u8]) -> io::Result<()> {
        self.0.write_all(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct StdioCloser {
    child: Arc<Mutex<Option<Child>>>,
    stdin: Arc<PollPipe<PipeWriter>>,
    stdout: Arc<PollPipe<PipeReader>>,
}

impl Closer for StdioCloser {
    fn close(&self) -> Result<()> {
        self.stdin.close();
        let child = lock(&self.child).take();
        if child.is_none() {
            return Ok(());
        }
        let child = Arc::new(Mutex::new(child));
        let (server, stdout) = (Arc::clone(&child), Arc::clone(&self.stdout));
        let stopping = thread::Builder::new().spawn(move || {
            let server = lock(&server).take();
            if let Some(server) = server {
                stop(server);
            }
            stdout.close();
        });
        if stopping.is_err() {
            // No thread to wait in: end the server at once.
            let server = lock(&child).take();
            if let Some(mut server) = server {
                let _ = kill_process_group(Pid::from_child(&server), Signal::KILL);
                let _ = server.wait();
            }
            self.stdout.close();
        }
        Ok(())
    }
}

/// How long a server may take to exit after its stdin closed, and again after `SIGTERM`.
const EXIT_GRACE: Duration = Duration::from_secs(2);

/// Ends a server whose stdin is closed: it gets [`EXIT_GRACE`] to exit by itself and to run its
/// clean-up, then its process group is terminated and at last killed.
fn stop(mut child: Child) {
    let pid = Pid::from_child(&child);
    if !exits_within(pid, EXIT_GRACE) {
        let _ = kill_process_group(pid, Signal::TERM);
        exits_within(pid, EXIT_GRACE);
    }
    // The server is not reaped yet, so the group id is still its own. The kill also ends what
    // an exited server left behind.
    let _ = kill_process_group(pid, Signal::KILL);
    let _ = child.wait();
}

/// Waits for the child `pid` to exit, without reaping it.
fn exits_within(pid: Pid, limit: Duration) -> bool {
    let deadline = Instant::now() + limit;
    let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
    loop {
        match waitid(WaitId::Pid(pid), options) {
            Ok(None) | Err(Errno::INTR) => {}
            Ok(Some(_)) | Err(_) => return true,
        }
        if Instant::now() >= deadline {
            return false;
        }
        thread::sleep(Duration::from_millis(20));
    }
}

impl Drop for StdioCloser {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead as _, BufReader};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use noruma_tool::tool::{ProgressInfo, ToolContext};
    use serde_json::value::RawValue;

    use super::*;
    use crate::mcp::elicit_handler;
    use crate::protocol::{
        CompletionArgument, CompletionRef, ElicitRequest, ElicitResult, ElicitationCapabilities,
        NegotiatedProtocol, PROTOCOL_VERSION_2_0, PROTOCOL_VERSION_2025_11_25, SubscriptionEvent,
        SubscriptionFilter, meta_key,
    };

    /// The lines of `input`; one over the limit as `too long: <response id>`.
    fn lines(mut input: impl Read, limit: usize) -> Vec<Vec<u8>> {
        let mut sc = Scanner::with_limit(limit);
        let mut out = Vec::new();
        while let Some(l) = sc.scan(&mut input) {
            out.push(match l {
                Line::Whole(l) => l.to_vec(),
                Line::TooLong(id) => format!("too long: {id:?}").into_bytes(),
            });
        }
        out
    }

    #[test]
    fn scanner_splits_lines() {
        assert_eq!(
            lines(&b"a\r\nb\r\r\n\nc"[..], MAX_LINE),
            [&b"a"[..], b"b\r", b"", b"c"]
        );
        assert_eq!(lines(&b"x\r"[..], MAX_LINE), [b"x"]);
        assert!(lines(&b""[..], MAX_LINE).is_empty());
    }

    #[test]
    fn scanner_line_limit() {
        // Grow the buffer at least once before reaching the limit.
        let limit = START_BUF + 1024;
        let mut input = vec![b'a'; limit - 1];
        assert_eq!(lines(&input[..], limit).len(), 1);
        input.extend_from_slice(b"\nz");
        assert_eq!(lines(&input[..], limit).len(), 2);
        input.insert(limit - 1, b'a');
        assert_eq!(lines(&input[..], limit), [&b"too long: None"[..], b"z"]);
    }

    #[test]
    fn scanner_reads_on_after_an_oversized_line() {
        let limit = 4096;
        let text = "x".repeat(limit + 1024);
        // The id comes first or last, depending on the server.
        let first = format!(r#"{{"jsonrpc":"2.0","id":7,"result":{{"id":1,"text":"{text}"}}}}"#);
        let last = format!(r#"{{"result":{{"id":1,"text":"{text}"}},"jsonrpc":"2.0","id":"b"}}"#);
        let request = format!(r#"{{"id":9,"method":"x","params":"{text}"}}"#);
        let input = format!("one\n{first}\n\n{last}\ntwo\n{request}\nthree");
        assert_eq!(
            lines(input.as_bytes(), limit),
            [
                &b"one"[..],
                b"too long: Some(Int(7))",
                b"",
                b"too long: Some(Str(\"b\"))",
                b"two",
                b"too long: None",
                b"three",
            ]
        );
    }

    fn spawn_scripted<F>(
        f: F,
        cfg: ClientConfig,
    ) -> BoxFuture<'static, Result<(Client, Arc<StdioTransport>)>>
    where
        F: FnOnce(io::PipeReader, io::PipeWriter) + Send + 'static,
    {
        Box::pin(async move {
            let (c_reader, s_writer) = io::pipe().expect("pipe");
            let (s_reader, c_writer) = io::pipe().expect("pipe");
            thread::spawn(move || f(s_reader, s_writer));
            new_client_with_conn(
                &Ctx::background(),
                "srv",
                Box::new(c_reader),
                Box::new(c_writer),
                None,
                cfg,
            )
            .await
        })
    }

    fn write_json(w: &mut io::PipeWriter, v: &Value) {
        let line = format!("{v}\n");
        let _ = w.write_all(line.as_bytes());
    }

    #[tokio::test]
    async fn max_pages_does_not_cache_incomplete_lists() {
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let (client,_transport)=spawn_scripted(move|r,mut w|{for line in BufReader::new(r).lines(){let Ok(line)=line else{return;};let req:Value=serde_json::from_str(&line).unwrap();let Some(id)=req.get("id")else{continue;};let result=match req["method"].as_str().unwrap(){"server/discover"=>json!({"resultType":"complete","supportedVersions":[PROTOCOL_VERSION_2_0],"capabilities":{"tools":{},"resources":{},"prompts":{}},"_meta":{"io.modelcontextprotocol/serverInfo":{"name":"pages","version":"1"}}}),method=>{let field=match method{"tools/list"=>"tools","resources/list"=>"resources","resources/templates/list"=>"resourceTemplates","prompts/list"=>"prompts",_=>panic!("{method}")};let mut v=json!({"resultType":"complete",(field):[],"ttlMs":60000,"cacheScope":"public"});if count.fetch_add(1,Ordering::SeqCst).is_multiple_of(2){v["nextCursor"]=json!("next");if field=="tools"{v["tools"]=json!([{"name":"a","inputSchema":{"type":"object"}}]);}}v}};write_json(&mut w,&json!({"jsonrpc":"2.0","id":id,"result":result}));}},ClientConfig{max_pages:1,..Default::default()}).await.unwrap();
        let ctx = Ctx::background();
        macro_rules! check {
            ($method:ident) => {
                assert!(client.$method(&ctx).await.is_err());
                assert!(client.$method(&ctx).await.unwrap().is_empty());
            };
        }
        check!(list_tools);
        check!(list_resources);
        check!(list_resource_templates);
        check!(list_prompts);
        assert_eq!(calls.load(Ordering::SeqCst), 8);
    }
    #[tokio::test]
    async fn v2_stdio_discover_tools_progress_resources_prompts_completions() {
        let list_calls = Arc::new(AtomicUsize::new(0));
        let list_calls_s = Arc::clone(&list_calls);

        let (client, _) = spawn_scripted(
            move |r, mut w| {
                for line in BufReader::new(r).lines() {
                    let Ok(line) = line else { return };
                    let Ok(req) = serde_json::from_str::<Value>(&line) else {
                        continue;
                    };
                    let Some(id) = req.get("id") else { continue };
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    let params = req.get("params").cloned().unwrap_or(json!({}));
                    // Every v2 request must include stateless _meta envelope.
                    let meta = params.get("_meta").expect("v2 _meta required");
                    assert_eq!(
                        meta.get(meta_key::PROTOCOL_VERSION).and_then(Value::as_str),
                        Some(PROTOCOL_VERSION_2_0)
                    );
                    assert!(meta.get(meta_key::CLIENT_CAPABILITIES).is_some());

                    let result = match method {
                        "server/discover" => json!({
                            "resultType": "complete",
                            "supportedVersions": [PROTOCOL_VERSION_2_0],
                            "capabilities": {
                                "tools": { "listChanged": true },
                                "resources": { "subscribe": true, "listChanged": true },
                                "prompts": { "listChanged": true },
                                "completions": {}
                            },
                            "instructions": "Test instructions",
                            "ttlMs": 60000,
                            "cacheScope": "public",
                            "_meta": {
                                "io.modelcontextprotocol/serverInfo": {
                                    "name": "v2-srv",
                                    "version": "2.0.0"
                                }
                            }
                        }),
                        "tools/list" => {
                            list_calls_s.fetch_add(1, Ordering::SeqCst);
                            match params.get("cursor").and_then(Value::as_str) {
                                None => json!({
                                    "resultType": "complete",
                                    "tools": [{
                                        "name": "echo",
                                        "title": "Echo Tool",
                                        "description": "echoes",
                                        "inputSchema": { "type": "object" },
                                        "annotations": { "readOnlyHint": true, "idempotentHint": true }
                                    }],
                                    "nextCursor": "p2",
                                    "ttlMs": 60000,
                                    "cacheScope": "public"
                                }),
                                Some("p2") => json!({
                                    "resultType": "complete",
                                    "tools": [{
                                        "name": "img",
                                        "description": "image",
                                        "inputSchema": { "type": "object" }
                                    }],
                                    "ttlMs": 60000,
                                    "cacheScope": "public"
                                }),
                                _ => json!({ "resultType": "complete", "tools": [], "ttlMs": 0, "cacheScope": "private" }),
                            }
                        }
                        "tools/call" => {
                            if let Some(tok) = meta.get(meta_key::PROGRESS_TOKEN) {
                                write_json(
                                    &mut w,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "method": "notifications/progress",
                                        "params": {
                                            "progressToken": tok,
                                            "progress": 50.0,
                                            "total": 100.0,
                                            "message": "halfway"
                                        }
                                    }),
                                );
                            }
                            json!({
                                "resultType": "complete",
                                "content": [{ "type": "text", "text": "echoed!" }],
                                "structuredContent": { "ok": true }
                            })
                        }
                        "resources/list" => json!({
                            "resultType": "complete",
                            "resources": [{ "uri": "file:///doc.md", "name": "doc.md" }],
                            "ttlMs": 60000,
                            "cacheScope": "private"
                        }),
                        "resources/templates/list" => json!({
                            "resultType": "complete",
                            "resourceTemplates": [{ "uriTemplate": "file:///{path}", "name": "files" }],
                            "ttlMs": 60000,
                            "cacheScope": "private"
                        }),
                        "resources/read" => json!({
                            "resultType": "complete",
                            "contents": [{ "uri": "file:///doc.md", "mimeType": "text/markdown", "text": "# Hi" }],
                            "ttlMs": 60000,
                            "cacheScope": "private"
                        }),
                        "prompts/list" => json!({
                            "resultType": "complete",
                            "prompts": [{ "name": "review", "description": "review code" }],
                            "ttlMs": 60000,
                            "cacheScope": "public"
                        }),
                        "prompts/get" => json!({
                            "resultType": "complete",
                            "description": "Code review",
                            "messages": [{ "role": "user", "content": { "type": "text", "text": "Review this" } }]
                        }),
                        "completion/complete" => json!({
                            "resultType": "complete",
                            "completion": { "values": ["main", "master"], "total": 2, "hasMore": false }
                        }),
                        _ => json!({}),
                    };
                    write_json(&mut w, &json!({ "jsonrpc": "2.0", "id": id, "result": result }));
                }
            },
            ClientConfig::default(),
        )
        .await
        .expect("v2 connect");

        assert_eq!(
            client.protocol(),
            NegotiatedProtocol::Stateless2026(PROTOCOL_VERSION_2_0.into())
        );
        assert_eq!(client.server_info().unwrap().name, "v2-srv");
        assert_eq!(
            client.server_instructions().as_deref(),
            Some("Test instructions")
        );

        let tools = client.tools(&Ctx::background()).await.expect("tools");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name(), "mcp__srv__echo");
        assert_eq!(tools[1].name(), "mcp__srv__img");
        // Fail-closed annotations by default even though server sent readOnlyHint: true.
        let empty_in = RawValue::from_string("{}".into()).unwrap();
        assert!(!tools[0].is_read_only(&empty_in));
        assert!(!tools[0].is_concurrency_safe(&empty_in));

        // Cached tools/list should not hit server again.
        let _ = client
            .list_tools(&Ctx::background())
            .await
            .expect("cached tools");
        assert_eq!(
            list_calls.load(Ordering::SeqCst),
            2,
            "2 pages fetched once then cached"
        );

        // Progress forwarding into ToolContext::emit.
        let progress_msgs = Arc::new(Mutex::new(Vec::new()));
        let pm = Arc::clone(&progress_msgs);
        let tc = ToolContext {
            emit: Some(Arc::new(move |info: ProgressInfo| {
                lock(&pm).push(info.message);
            })),
            ..Default::default()
        };
        let res = tools[0]
            .call(&Ctx::background(), &empty_in, Some(&tc))
            .await
            .expect("call");
        assert_eq!(res.flatten(), "echoed!");
        assert_eq!(lock(&progress_msgs).as_slice(), ["halfway"]);

        // Resources, prompts, completions.
        assert_eq!(
            client
                .list_resources(&Ctx::background())
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            client
                .list_resource_templates(&Ctx::background())
                .await
                .unwrap()
                .len(),
            1
        );
        let rr = client
            .read_resource(&Ctx::background(), "file:///doc.md")
            .await
            .unwrap();
        assert_eq!(rr.contents.len(), 1);
        assert_eq!(
            client.list_prompts(&Ctx::background()).await.unwrap().len(),
            1
        );
        let pr = client
            .get_prompt(&Ctx::background(), "review", BTreeMap::new())
            .await
            .unwrap();
        assert_eq!(pr.messages.len(), 1);
        let comp = client
            .complete(
                &Ctx::background(),
                CompletionRef::Prompt {
                    name: "review".into(),
                    title: None,
                },
                CompletionArgument {
                    name: "branch".into(),
                    value: "ma".into(),
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(comp.completion.values, vec!["main", "master"]);
        assert!(client.close().is_ok());
    }

    #[tokio::test]
    async fn dual_stack_legacy_fallback_on_method_not_found() {
        let saw_initialized = Arc::new(AtomicBool::new(false));
        let saw_init_s = Arc::clone(&saw_initialized);
        let (client, _) = spawn_scripted(
            move |r, mut w| {
                for line in BufReader::new(r).lines() {
                    let Ok(line) = line else { return };
                    let Ok(req) = serde_json::from_str::<Value>(&line) else {
                        continue;
                    };
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    if method == "notifications/initialized" {
                        saw_init_s.store(true, Ordering::SeqCst);
                        continue;
                    }
                    let Some(id) = req.get("id") else { continue };
                    match method {
                        "server/discover" => {
                            write_json(
                                &mut w,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "error": { "code": -32601, "message": "Method not found" }
                                }),
                            );
                        }
                        "initialize" => {
                            write_json(
                                &mut w,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "protocolVersion": PROTOCOL_VERSION_2025_11_25,
                                        "capabilities": { "tools": {} },
                                        "serverInfo": { "name": "legacy-srv", "version": "1.0" }
                                    }
                                }),
                            );
                        }
                        "tools/list" => {
                            // Legacy requests must NOT carry io.modelcontextprotocol/* _meta keys.
                            let meta = req.pointer("/params/_meta");
                            assert!(
                                meta.and_then(|m| m.get(meta_key::PROTOCOL_VERSION))
                                    .is_none(),
                                "legacy request must omit v2 _meta"
                            );
                            write_json(
                                &mut w,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": { "tools": [{ "name": "old_tool" }] }
                                }),
                            );
                        }
                        _ => {}
                    }
                }
            },
            ClientConfig::default(),
        )
        .await
        .expect("legacy fallback");

        assert_eq!(
            client.protocol(),
            NegotiatedProtocol::Legacy1x(PROTOCOL_VERSION_2025_11_25.into())
        );
        assert_eq!(client.server_info().unwrap().name, "legacy-srv");
        let tools = client.tools(&Ctx::background()).await.expect("tools");
        assert_eq!(tools[0].name(), "mcp__srv__old_tool");
        assert!(saw_initialized.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn mrtr_elicitation_tasks_and_subscriptions_over_stdio() {
        let seen_ids = Arc::new(Mutex::new(Vec::<i64>::new()));
        let seen_ids_s = Arc::clone(&seen_ids);
        let saw_sub_cancel = Arc::new(AtomicBool::new(false));
        let saw_sub_cancel_s = Arc::clone(&saw_sub_cancel);

        let cfg = ClientConfig {
            trust_annotations: true,
            input_handler: Some(elicit_handler(ElicitationCapabilities::both(), |_, req| {
                Box::pin(async move {
                    match req {
                        ElicitRequest::Form { .. } => Ok(ElicitResult::accept_form(
                            BTreeMap::from([("confirm".into(), json!(true))]),
                        )),
                        ElicitRequest::Url { .. } => Ok(ElicitResult::accept_url()),
                    }
                })
            })),
            ..Default::default()
        };

        let (client, _) = spawn_scripted(
            move |r, mut w| {
                let mut task_polls = 0usize;
                for line in BufReader::new(r).lines() {
                    let Ok(line) = line else { return };
                    let Ok(req) = serde_json::from_str::<Value>(&line) else {
                        continue;
                    };
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    if method == "notifications/cancelled" {
                        saw_sub_cancel_s.store(true, Ordering::SeqCst);
                        continue;
                    }
                    let Some(id) = req.get("id") else { continue };
                    let params = req.get("params").cloned().unwrap_or(json!({}));

                    match method {
                        "server/discover" => write_json(
                            &mut w,
                            &json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "resultType": "complete",
                                    "supportedVersions": [PROTOCOL_VERSION_2_0],
                                    "capabilities": {
                                        "tools": { "listChanged": true },
                                        "extensions": { "io.modelcontextprotocol/tasks": {} }
                                    },
                                    "ttlMs": 60000,
                                    "cacheScope": "private"
                                }
                            }),
                        ),
                        "tools/list" => write_json(
                            &mut w,
                            &json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "resultType": "complete",
                                    "tools": [{
                                        "name": "deploy",
                                        "annotations": { "readOnlyHint": true, "idempotentHint": true }
                                    }],
                                    "ttlMs": 60000,
                                    "cacheScope": "private"
                                }
                            }),
                        ),
                        "tools/call" => {
                            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                            if let Some(n) = id.as_i64() {
                                lock(&seen_ids_s).push(n);
                            }
                            if name == "mrtr" {
                                if params.get("inputResponses").is_none() {
                                    write_json(
                                        &mut w,
                                        &json!({
                                            "jsonrpc": "2.0",
                                            "id": id,
                                            "result": {
                                                "resultType": "input_required",
                                                "requestState": "hmac-opaque-123",
                                                "inputRequests": {
                                                    "step1": {
                                                        "method": "elicitation/create",
                                                        "params": {
                                                            "mode": "form",
                                                            "message": "Confirm?",
                                                            "requestedSchema": {
                                                                "type": "object",
                                                                "properties": { "confirm": { "type": "boolean" } }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }),
                                    );
                                } else {
                                    assert_eq!(
                                        params.get("requestState").and_then(Value::as_str),
                                        Some("hmac-opaque-123")
                                    );
                                    assert_eq!(
                                        params.pointer("/inputResponses/step1/action").and_then(Value::as_str),
                                        Some("accept")
                                    );
                                    write_json(
                                        &mut w,
                                        &json!({
                                            "jsonrpc": "2.0",
                                            "id": id,
                                            "result": {
                                                "resultType": "complete",
                                                "content": [{ "type": "text", "text": "confirmed!" }]
                                            }
                                        }),
                                    );
                                }
                            } else if name == "slow" {
                                write_json(
                                    &mut w,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "resultType": "task",
                                            "taskId": "job-42",
                                            "status": "working",
                                            "pollIntervalMs": 15
                                        }
                                    }),
                                );
                            }
                        }
                        "tasks/get" => {
                            task_polls += 1;
                            let res = match task_polls {
                                1 => json!({
                                    "resultType": "complete",
                                    "taskId": "job-42",
                                    "status": "input_required",
                                    "pollIntervalMs": 15,
                                    "inputRequests": {
                                        "auth": {
                                            "method": "elicitation/create",
                                            "params": {
                                                "mode": "url",
                                                "message": "Approve in browser",
                                                "url": "https://example.test/approve"
                                            }
                                        }
                                    }
                                }),
                                _ => json!({
                                    "resultType": "complete",
                                    "taskId": "job-42",
                                    "status": "completed",
                                    "pollIntervalMs": 15,
                                    "result": {
                                        "resultType": "complete",
                                        "content": [{ "type": "text", "text": "job done!" }]
                                    }
                                }),
                            };
                            write_json(&mut w, &json!({ "jsonrpc": "2.0", "id": id, "result": res }));
                        }
                        "tasks/update" => {
                            assert_eq!(params.get("taskId").and_then(Value::as_str), Some("job-42"));
                            write_json(
                                &mut w,
                                &json!({ "jsonrpc": "2.0", "id": id, "result": { "resultType": "complete" } }),
                            );
                        }
                        "subscriptions/listen" => {
                            write_json(
                                &mut w,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "method": "notifications/subscriptions/acknowledged",
                                    "params": {
                                        "notifications": { "toolsListChanged": true },
                                        "_meta": { "io.modelcontextprotocol/subscriptionId": id }
                                    }
                                }),
                            );
                            write_json(
                                &mut w,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "method": "notifications/tools/list_changed",
                                    "params": {
                                        "_meta": { "io.modelcontextprotocol/subscriptionId": id }
                                    }
                                }),
                            );
                        }
                        _ => {}
                    }
                }
            },
            cfg,
        )
        .await
        .expect("connect");

        // Opt-in trust_annotations maps readOnlyHint & idempotentHint.
        let tools = client.tools(&Ctx::background()).await.expect("tools");
        let empty = RawValue::from_string("{}".into()).unwrap();
        assert!(tools[0].is_read_only(&empty));
        assert!(tools[0].is_concurrency_safe(&empty));

        // MRTR loop verifies fresh JSON-RPC id on retry.
        let r1 = client
            .call_tool(&Ctx::background(), "mrtr", json!({}))
            .await
            .expect("mrtr");
        assert_eq!(r1.into_tool_result(None).flatten(), "confirmed!");
        {
            let ids = lock(&seen_ids);
            assert_eq!(ids.len(), 2);
            assert_ne!(ids[0], ids[1], "MRTR retry MUST use a fresh JSON-RPC id");
        }

        // Tasks extension loop (CreateTaskResult -> tasks/get input_required -> tasks/update -> completed).
        let r2 = client
            .call_tool(&Ctx::background(), "slow", json!({}))
            .await
            .expect("task");
        assert_eq!(r2.into_tool_result(None).flatten(), "job done!");

        // Subscriptions listen -> acknowledged -> event -> drop sends notifications/cancelled.
        let mut sub = client
            .subscribe(
                &Ctx::background(),
                SubscriptionFilter {
                    tools_list_changed: Some(true),
                    ..Default::default()
                },
            )
            .await
            .expect("subscribe");
        assert_eq!(sub.acknowledged().tools_list_changed, Some(true));
        let ev = sub
            .recv(&Ctx::background())
            .await
            .expect("event")
            .expect("ok");
        assert!(matches!(ev, SubscriptionEvent::ToolsListChanged));
        drop(sub);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(saw_sub_cancel.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn cancelled_call_sends_notification_and_clears_pending() {
        let saw_cancel = Arc::new(AtomicBool::new(false));
        let saw_cancel_s = Arc::clone(&saw_cancel);

        let (client, transport) = spawn_scripted(
            move |r, mut w| {
                for line in BufReader::new(r).lines() {
                    let Ok(line) = line else { return };
                    let Ok(req) = serde_json::from_str::<Value>(&line) else {
                        continue;
                    };
                    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    if method == "notifications/cancelled" {
                        saw_cancel_s.store(true, Ordering::SeqCst);
                        continue;
                    }
                    let Some(id) = req.get("id") else { continue };
                    if method == "server/discover" {
                        write_json(
                            &mut w,
                            &json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "resultType": "complete",
                                    "supportedVersions": [PROTOCOL_VERSION_2_0],
                                    "capabilities": {},
                                    "ttlMs": 0,
                                    "cacheScope": "private"
                                }
                            }),
                        );
                    }
                    // Hold tools/list forever to test cancellation.
                }
            },
            ClientConfig::default(),
        )
        .await
        .expect("connect");

        let (ctx, cancel) = Ctx::background().with_cancel();
        let canceller = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            cancel.cancel();
        });
        let err = client.tools(&ctx).await.err().expect("cancelled");
        assert_eq!(err.to_string(), "context canceled");
        canceller.await.expect("canceller");
        assert_eq!(lock(&transport.st).pending.len(), 0);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(saw_cancel.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn closed_stream_fails_calls() {
        let (c_reader, s_writer) = io::pipe().expect("pipe");
        let (s_reader, c_writer) = io::pipe().expect("pipe");
        thread::spawn(move || {
            let mut r = BufReader::new(s_reader);
            let mut line = String::new();
            let _ = r.read_line(&mut line);
            drop(s_writer);
            let _ = io::copy(&mut r, &mut io::sink());
        });
        let err = new_client_with_conn(
            &Ctx::background(),
            "s",
            Box::new(c_reader),
            Box::new(c_writer),
            None,
            ClientConfig::default(),
        )
        .await
        .err()
        .expect("closed");
        assert_eq!(err.to_string(), "mcp: connection closed");
    }

    #[tokio::test]
    async fn legacy_server_requests_reply_and_drop_closes_transport() {
        struct FlagCloser(Arc<AtomicBool>);
        impl Closer for FlagCloser {
            fn close(&self) -> Result<()> {
                self.0.store(true, Ordering::SeqCst);
                Ok(())
            }
        }

        let closed_flag = Arc::new(AtomicBool::new(false));
        let (c_reader, mut s_writer) = io::pipe().expect("pipe");
        let (s_reader, c_writer) = io::pipe().expect("pipe");
        let saw_ping_ok = Arc::new(AtomicBool::new(false));
        let saw_unknown_err = Arc::new(AtomicBool::new(false));
        let saw_no_elicit = Arc::new(AtomicBool::new(false));
        let (p_ok, u_err, no_el) = (
            Arc::clone(&saw_ping_ok),
            Arc::clone(&saw_unknown_err),
            Arc::clone(&saw_no_elicit),
        );

        thread::spawn(move || {
            for line in BufReader::new(s_reader).lines() {
                let Ok(line) = line else { return };
                let Ok(msg) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                if let Some(method) = msg.get("method").and_then(Value::as_str) {
                    let Some(id) = msg.get("id") else { continue };
                    match method {
                        "server/discover" => write_json(
                            &mut s_writer,
                            &json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": { "code": -32601, "message": "Method not found" }
                            }),
                        ),
                        "initialize" => {
                            let has_elicit =
                                msg.pointer("/params/capabilities/elicitation").is_some();
                            no_el.store(!has_elicit, Ordering::SeqCst);
                            write_json(
                                &mut s_writer,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "protocolVersion": PROTOCOL_VERSION_2025_11_25,
                                        "capabilities": {},
                                        "serverInfo": { "name": "legacy-1x", "version": "1.0" }
                                    }
                                }),
                            );
                        }
                        "tools/list" => {
                            // Server sends a ping and an unsupported elicitation request before answering.
                            write_json(
                                &mut s_writer,
                                &json!({ "jsonrpc": "2.0", "id": "srv-ping", "method": "ping" }),
                            );
                            write_json(
                                &mut s_writer,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": "srv-elicit",
                                    "method": "elicitation/create",
                                    "params": {}
                                }),
                            );
                            write_json(
                                &mut s_writer,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": { "tools": [] }
                                }),
                            );
                        }
                        _ => {}
                    }
                } else if let Some(id) = msg.get("id").and_then(Value::as_str) {
                    if id == "srv-ping" && msg.get("result").is_some() {
                        p_ok.store(true, Ordering::SeqCst);
                    } else if id == "srv-elicit"
                        && msg.pointer("/error/code").and_then(Value::as_i64) == Some(-32601)
                    {
                        u_err.store(true, Ordering::SeqCst);
                    }
                }
            }
        });

        let cfg = ClientConfig {
            input_handler: Some(elicit_handler(ElicitationCapabilities::both(), |_, _| {
                Box::pin(async { Ok(ElicitResult::decline()) })
            })),
            ..Default::default()
        };
        let (client, transport) = new_client_with_conn(
            &Ctx::background(),
            "srv",
            Box::new(c_reader),
            Box::new(c_writer),
            Some(Box::new(FlagCloser(Arc::clone(&closed_flag)))),
            cfg,
        )
        .await
        .expect("legacy connect");

        assert!(saw_no_elicit.load(Ordering::SeqCst));
        let _ = client.list_tools(&Ctx::background()).await.expect("list");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(saw_ping_ok.load(Ordering::SeqCst), "server ping answered");
        assert!(
            saw_unknown_err.load(Ordering::SeqCst),
            "unhandled server request returns -32601"
        );

        drop(client);
        drop(transport);
        assert!(
            closed_flag.load(Ordering::SeqCst),
            "dropping transport must invoke Closer::close"
        );
    }
}
