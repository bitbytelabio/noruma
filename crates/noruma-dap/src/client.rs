//! DAP transport: request/response correlation, events, reverse requests, and adapter spawning.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::Duration;

use noruma_llm::context::Ctx;
use rustix::process::{Pid, Signal, kill_process_group};
use serde_json::{Value, json};
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt as _, AsyncRead, AsyncReadExt as _, AsyncWrite, BufReader,
};
use tokio::net::{TcpListener, TcpStream};
use tokio::process::{Child, Command};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio::time::{Instant, sleep, timeout};

use crate::adapters::ResolvedAdapter;
use crate::error::{DapError, Result};
use crate::framing::{read_message, write_message};

pub(crate) type Reader = Box<dyn AsyncBufRead + Send + Unpin>;
pub(crate) type Writer = Box<dyn AsyncWrite + Send + Unpin>;
/// Event callback: `(event name, body)`; `_closed` is sent once when the stream ends.
pub(crate) type EventFn = Arc<dyn Fn(&str, &Value) + Send + Sync>;

type Pending = HashMap<i64, oneshot::Sender<Result<Value>>>;

const STDERR_TAIL: usize = 8192;
const OUTPUT_CAP: usize = 128 * 1024;
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const EXIT_WAIT: Duration = Duration::from_millis(200);

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().expect("no code panics while holding a debug lock")
}

/// Forgets a request that ended without its response.
struct ForgetRequest<'a> {
    pending: &'a Mutex<Pending>,
    seq: i64,
}

impl Drop for ForgetRequest<'_> {
    fn drop(&mut self) {
        lock(self.pending).remove(&self.seq);
    }
}

/// Connection to one debug adapter. Dropping it kills the adapter's process group.
pub struct Client {
    writer: Arc<tokio::sync::Mutex<Writer>>,
    seq: AtomicI64,
    pending: Mutex<Pending>,
    closed: Mutex<Option<String>>,
    /// Taken on the first kill, or cleared once the reader reaps the adapter.
    child_pid: Mutex<Option<u32>>,
    /// Live `runInTerminal` process groups; each waiter removes its own after reaping.
    extra_pids: Arc<Mutex<Vec<u32>>>,
    /// `runInTerminal` is honoured only while a `launch`/`attach` request is in flight.
    allow_terminal: AtomicBool,
    stderr_tail: Arc<Mutex<String>>,
    stderr_task: Mutex<Option<JoinHandle<()>>>,
    output: Arc<OutputBuffer>,
    reader_task: Mutex<Option<JoinHandle<()>>>,
    spawn_env: Vec<(String, String)>,
    cwd: PathBuf,
    /// Command prefix for `runInTerminal` processes (see `DebugOptions::launcher`).
    launcher: Vec<String>,
}

/// How the adapter was started; `runInTerminal` processes start the same way.
pub(crate) struct SpawnCfg {
    pub env: Vec<(String, String)>,
    pub cwd: PathBuf,
    /// Command prefix (see `DebugOptions::launcher`).
    pub launcher: Vec<String>,
}

impl Client {
    pub(crate) fn from_streams(
        reader: Reader,
        writer: Writer,
        mut child: Option<Child>,
        on_event: EventFn,
        output: Arc<OutputBuffer>,
        spawn: SpawnCfg,
    ) -> Arc<Client> {
        let SpawnCfg {
            env: spawn_env,
            cwd,
            launcher,
        } = spawn;
        let stderr_tail = Arc::new(Mutex::new(String::new()));
        let stderr_task = child.as_mut().and_then(|c| c.stderr.take()).map(|stderr| {
            let tail = Arc::clone(&stderr_tail);
            tokio::spawn(async move {
                let mut stderr = stderr;
                let mut buf = [0u8; 4096];
                while let Ok(n) = stderr.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let mut t = lock(&tail);
                    t.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if t.len() > STDERR_TAIL {
                        let mut cut = t.len() - STDERR_TAIL;
                        while !t.is_char_boundary(cut) {
                            cut += 1;
                        }
                        t.drain(..cut);
                    }
                }
            })
        });
        let client = Arc::new(Client {
            writer: Arc::new(tokio::sync::Mutex::new(writer)),
            seq: AtomicI64::new(1),
            pending: Mutex::new(HashMap::new()),
            closed: Mutex::new(None),
            child_pid: Mutex::new(child.as_ref().and_then(Child::id)),
            extra_pids: Arc::default(),
            allow_terminal: AtomicBool::new(false),
            stderr_tail,
            stderr_task: Mutex::new(stderr_task),
            output,
            reader_task: Mutex::new(None),
            spawn_env,
            cwd,
            launcher,
        });
        let task = tokio::spawn(reader_loop(
            Arc::downgrade(&client),
            reader,
            child,
            on_event,
        ));
        *lock(&client.reader_task) = Some(task);
        client
    }

    /// Sends `command` and waits for its response body.
    pub async fn request(
        &self,
        ctx: &Ctx,
        command: &str,
        arguments: Value,
        limit: Duration,
    ) -> Result<Value> {
        if let Some(r) = self.is_closed() {
            return Err(DapError::Transport(r));
        }
        let seq = self.seq.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        lock(&self.pending).insert(seq, tx);
        // The reader sets `closed` before draining `pending`; re-checking here closes the race.
        if let Some(r) = self.is_closed() {
            lock(&self.pending).remove(&seq);
            return Err(DapError::Transport(r));
        }
        let msg =
            json!({"seq": seq, "type": "request", "command": command, "arguments": arguments});
        let _forget = ForgetRequest {
            pending: &self.pending,
            seq,
        };
        tokio::select! {
            sent = self.write(msg) => {
                if let Err(reason) = sent {
                    return Err(DapError::Transport(self.close_with(reason)));
                }
            }
            () = ctx.done() => return Err(DapError::Canceled),
        }
        tokio::select! {
            r = rx => r.unwrap_or_else(|_| {
                Err(DapError::Transport(
                    self.is_closed().unwrap_or_else(|| "DAP adapter closed".into()),
                ))
            }),
            () = sleep(limit) => Err(DapError::Timeout {
                command: command.to_owned(),
                secs: limit.as_secs(),
            }),
            () = ctx.done() => Err(DapError::Canceled),
        }
    }

    /// Writes one message, or says why the stream is unusable. The write goes on when the caller
    /// is dropped: a message cut short would make the adapter read the next one as its rest.
    async fn write(&self, msg: Value) -> std::result::Result<(), String> {
        let writer = Arc::clone(&self.writer);
        let write = tokio::spawn(async move {
            let write = async {
                let mut w = writer.lock().await;
                write_message(&mut *w, &msg).await
            };
            timeout(WRITE_TIMEOUT, write).await
        });
        match write.await {
            Ok(Ok(Ok(()))) => Ok(()),
            Ok(Ok(Err(e))) => Err(format!("DAP write failed: {e}")),
            Ok(Err(_)) => Err("DAP write timed out".into()),
            Err(e) => Err(format!("DAP write failed: {e}")),
        }
    }

    /// [`Client::request`] on a spawned task, for requests whose response may only arrive after
    /// later requests (`launch`/`attach` before `configurationDone`).
    pub fn send_no_wait(
        self: &Arc<Self>,
        ctx: Ctx,
        command: &str,
        arguments: Value,
        limit: Duration,
    ) -> JoinHandle<Result<Value>> {
        let client = Arc::clone(self);
        let command = command.to_owned();
        tokio::spawn(async move { client.request(&ctx, &command, arguments, limit).await })
    }

    /// Why the connection is closed, or `None` while it is open.
    pub fn is_closed(&self) -> Option<String> {
        lock(&self.closed).clone()
    }

    /// Allows or refuses `runInTerminal` reverse requests.
    pub(crate) fn allow_run_in_terminal(&self, on: bool) {
        self.allow_terminal.store(on, Ordering::SeqCst);
    }

    /// Closes the connection for good after a partial or failed write desynchronized the
    /// stream; returns the close reason.
    fn close_with(&self, reason: String) -> String {
        {
            let mut closed = lock(&self.closed);
            if closed.is_none() {
                *closed = Some(reason);
            }
        }
        self.kill();
        self.is_closed().unwrap_or_default()
    }

    /// Kills the adapter and every `runInTerminal` process group it started. Idempotent.
    pub fn kill(&self) {
        if let Some(pid) = lock(&self.child_pid).take() {
            tree_kill(pid);
        }
        for pid in lock(&self.extra_pids).drain(..) {
            tree_kill(pid);
        }
        if let Some(t) = lock(&self.reader_task).take() {
            t.abort();
        }
        let mut closed = lock(&self.closed);
        if closed.is_none() {
            *closed = Some("DAP adapter killed".into());
        }
        drop(closed);
        let pending: Vec<_> = lock(&self.pending).drain().collect();
        for (_, tx) in pending {
            let _ = tx.send(Err(DapError::Transport("DAP adapter killed".into())));
        }
    }

    pub(crate) fn output(&self) -> &OutputBuffer {
        &self.output
    }

    async fn respond(&self, req: &Value, result: Result<Value>) {
        let mut msg = json!({
            "seq": self.seq.fetch_add(1, Ordering::SeqCst),
            "type": "response",
            "request_seq": req.get("seq").cloned().unwrap_or(Value::Null),
            "command": req.get("command").cloned().unwrap_or(Value::Null),
        });
        match result {
            Ok(body) => {
                msg["success"] = Value::Bool(true);
                msg["body"] = body;
            }
            Err(m) => {
                msg["success"] = Value::Bool(false);
                msg["message"] = Value::String(m.to_string());
            }
        }
        if let Err(reason) = self.write(msg).await {
            self.close_with(reason);
        }
    }

    fn run_in_terminal(&self, arguments: &Value) -> Result<Value> {
        if !self.allow_terminal.load(Ordering::SeqCst) {
            return Err(DapError::ReverseRequest(
                "runInTerminal is only accepted while launch or attach is pending".into(),
            ));
        }
        let args: Vec<String> = arguments
            .get("args")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let Some((prog, rest)) = args.split_first() else {
            return Err(DapError::ReverseRequest(
                "runInTerminal requires args".into(),
            ));
        };
        let cwd = self
            .cwd
            .join(arguments.get("cwd").and_then(Value::as_str).unwrap_or("."));
        let mut cmd = command_with(&self.launcher, Path::new(prog), rest);
        cmd.current_dir(cwd)
            .env_clear()
            .envs(self.spawn_env.iter().cloned())
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if let Some(env) = arguments.get("env").and_then(Value::as_object) {
            for (k, v) in env {
                if let Some(v) = v.as_str() {
                    cmd.env(k, v);
                }
            }
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| DapError::ReverseRequest(format!("runInTerminal: {e}")))?;
        let pid = child
            .id()
            .ok_or_else(|| DapError::ReverseRequest("runInTerminal: process exited".into()))?;
        lock(&self.extra_pids).push(pid);
        if let Some(out) = child.stdout.take() {
            drain_into(out, Arc::clone(&self.output));
        }
        let pids = Arc::clone(&self.extra_pids);
        tokio::spawn(async move {
            let _ = child.wait().await;
            lock(&pids).retain(|p| *p != pid);
        });
        Ok(json!({"processId": pid}))
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.kill();
    }
}

async fn reader_loop(
    client: Weak<Client>,
    mut reader: Reader,
    mut child: Option<Child>,
    on_event: EventFn,
) {
    let err = loop {
        let msg = match read_message(&mut reader).await {
            Ok(Some(m)) => m,
            Ok(None) => break None,
            Err(e) => break Some(e),
        };
        let Some(c) = client.upgrade() else {
            return;
        };
        match msg.get("type").and_then(Value::as_str) {
            Some("response") => {
                let seq = msg.get("request_seq").and_then(Value::as_i64).unwrap_or(-1);
                let Some(tx) = lock(&c.pending).remove(&seq) else {
                    continue;
                };
                let r = if msg.get("success").and_then(Value::as_bool) == Some(true) {
                    Ok(msg.get("body").cloned().unwrap_or(Value::Null))
                } else {
                    Err(DapError::AdapterResponse(
                        msg.pointer("/body/error/format")
                            .and_then(Value::as_str)
                            .or_else(|| msg.get("message").and_then(Value::as_str))
                            .unwrap_or("request failed")
                            .to_owned(),
                    ))
                };
                let _ = tx.send(r);
            }
            Some("event") => {
                let name = msg.get("event").and_then(Value::as_str).unwrap_or("");
                let body = msg.get("body").cloned().unwrap_or(Value::Null);
                if name == "output"
                    && let Some(text) = body.get("output").and_then(Value::as_str)
                {
                    c.output.push(text);
                }
                on_event(name, &body);
            }
            Some("request") => {
                let command = msg.get("command").and_then(Value::as_str).unwrap_or("");
                let r = if command == "runInTerminal" {
                    c.run_in_terminal(msg.get("arguments").unwrap_or(&Value::Null))
                } else {
                    Err(DapError::ReverseRequest(format!(
                        "Unsupported DAP request: {command}"
                    )))
                };
                c.respond(&msg, r).await;
            }
            _ => {}
        }
    };
    let Some(c) = client.upgrade() else {
        return;
    };
    let status = match child.as_mut() {
        Some(ch) => match timeout(EXIT_WAIT, ch.wait()).await {
            Ok(Ok(s)) => {
                // Reaped: the pid may be reused from now on, so clear it without signalling.
                let _ = lock(&c.child_pid).take();
                Some(
                    s.code()
                        .map_or_else(|| "signal".to_owned(), |c| format!("code {c}")),
                )
            }
            Ok(Err(_)) => {
                let _ = lock(&c.child_pid).take();
                None
            }
            Err(_) => {
                // Still un-reaped (pid is pinned): kill its process group and reap best-effort.
                if let Some(pid) = lock(&c.child_pid).take() {
                    tree_kill(pid);
                }
                let _ = timeout(EXIT_WAIT, ch.wait()).await;
                None
            }
        },
        None => None,
    };
    let stderr_task = lock(&c.stderr_task).take();
    if let Some(t) = stderr_task {
        let _ = timeout(EXIT_WAIT, t).await;
    }
    let mut reason = format!(
        "DAP adapter exited ({})",
        status.as_deref().unwrap_or("stream closed")
    );
    let tail = lock(&c.stderr_tail).trim().to_owned();
    if !tail.is_empty() {
        reason.push_str(": ");
        reason.push_str(&tail);
    }
    if let Some(e) = err {
        reason.push_str(&format!(" [{e}]"));
    }
    {
        let mut closed = lock(&c.closed);
        if closed.is_none() {
            *closed = Some(reason.clone());
        }
    }
    let pending: Vec<_> = lock(&c.pending).drain().collect();
    for (_, tx) in pending {
        let _ = tx.send(Err(DapError::Transport(reason.clone())));
    }
    on_event("_closed", &Value::Null);
}

/// Kills the process group led by `pid`. Every child here is spawned with `process_group(0)`,
/// so there is no single-process fallback that could hit a reused pid.
fn tree_kill(pid: u32) {
    if let Some(p) = i32::try_from(pid).ok().and_then(Pid::from_raw) {
        let _ = kill_process_group(p, Signal::KILL);
    }
}

fn drain_into<R: AsyncRead + Send + Unpin + 'static>(r: R, output: Arc<OutputBuffer>) {
    tokio::spawn(async move {
        let mut r = r;
        let mut buf = [0u8; 4096];
        while let Ok(n) = r.read(&mut buf).await {
            if n == 0 {
                break;
            }
            output.push(&String::from_utf8_lossy(&buf[..n]));
        }
    });
}

/// Debuggee output, capped at 128 KiB (oldest dropped first).
#[derive(Default)]
pub(crate) struct OutputBuffer {
    inner: Mutex<(VecDeque<String>, usize, bool)>,
}

impl OutputBuffer {
    pub(crate) fn push(&self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        let mut g = lock(&self.inner);
        let (chunks, total, truncated) = &mut *g;
        chunks.push_back(chunk.to_owned());
        *total += chunk.len();
        while *total > OUTPUT_CAP {
            let Some(front) = chunks.front_mut() else {
                break;
            };
            if *total - front.len() >= OUTPUT_CAP {
                *total -= front.len();
                chunks.pop_front();
            } else {
                let mut cut = *total - OUTPUT_CAP;
                while !front.is_char_boundary(cut) {
                    cut += 1;
                }
                front.drain(..cut);
                *total -= cut;
            }
            *truncated = true;
        }
    }

    pub(crate) fn snapshot(&self) -> String {
        let g = lock(&self.inner);
        let text: String = g.0.iter().map(String::as_str).collect();
        if text.is_empty() {
            return "(no output captured)".into();
        }
        if g.2 {
            format!("[earlier output truncated]\n{text}")
        } else {
            text
        }
    }
}

/// `program args…`, or `launcher[0] launcher[1..]… program args…` when `launcher` is set.
fn command_with(launcher: &[String], program: &Path, args: &[String]) -> Command {
    let mut cmd = match launcher.split_first() {
        None => Command::new(program),
        Some((first, rest)) => {
            let mut c = Command::new(first);
            c.args(rest).arg(program);
            c
        }
    };
    cmd.args(args);
    cmd
}

/// Spawns the adapter and connects to it per its `connect_mode`.
pub(crate) async fn spawn(
    a: &ResolvedAdapter,
    cwd: &Path,
    env: Vec<(String, String)>,
    launcher: &[String],
    on_event: EventFn,
    output: Arc<OutputBuffer>,
) -> Result<Arc<Client>> {
    let mode = a.spec.connect_mode.as_str();
    let mut args = a.spec.args.clone();
    let mut port = 0u16;
    let mut listener = None;
    match mode {
        "tcp" => {
            let l = TcpListener::bind("127.0.0.1:0").await.map_err(|e| {
                DapError::Adapter(format!("cannot reserve a port for '{}': {e}", a.id))
            })?;
            port = l.local_addr()?.port();
            drop(l);
            for arg in &mut args {
                *arg = arg.replace("${port}", &port.to_string());
            }
        }
        "socket" => {
            let l = TcpListener::bind("127.0.0.1:0")
                .await
                .map_err(|e| DapError::Adapter(format!("cannot listen for '{}': {e}", a.id)))?;
            port = l.local_addr()?.port();
            args.push(format!("--client-addr=127.0.0.1:{port}"));
            listener = Some(l);
        }
        _ => {}
    }
    let mut child = command_with(launcher, &a.path, &args)
        .current_dir(cwd)
        .env_clear()
        .envs(env.iter().cloned())
        .process_group(0)
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            DapError::Adapter(format!(
                "failed to start adapter '{}' ({}): {e}",
                a.id,
                a.path.display()
            ))
        })?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| DapError::Transport("adapter stdout unavailable".into()))?;
    let (reader, writer): (Reader, Writer) = match mode {
        "tcp" => {
            let mut lines = BufReader::new(stdout);
            let needle = port.to_string();
            let seen = timeout(CONNECT_TIMEOUT, async {
                let mut line = String::new();
                loop {
                    line.clear();
                    match lines.read_line(&mut line).await {
                        Ok(0) | Err(_) => return false,
                        Ok(_) => {
                            output.push(&line);
                            if line.contains(&needle) {
                                return true;
                            }
                        }
                    }
                }
            })
            .await;
            if seen != Ok(true) {
                return Err(DapError::Adapter(format!(
                    "{} did not report port {port} within 10s",
                    a.id
                )));
            }
            drain_into(lines, Arc::clone(&output));
            let deadline = Instant::now() + CONNECT_TIMEOUT;
            let stream = loop {
                match TcpStream::connect(("127.0.0.1", port)).await {
                    Ok(s) => break s,
                    Err(e) if Instant::now() >= deadline => {
                        return Err(DapError::Adapter(format!(
                            "cannot connect to {} on port {port}: {e}",
                            a.id
                        )));
                    }
                    Err(_) => sleep(Duration::from_millis(50)).await,
                }
            };
            let (r, w) = stream.into_split();
            (Box::new(BufReader::new(r)), Box::new(w))
        }
        "socket" => {
            let l =
                listener.ok_or_else(|| DapError::Transport("socket listener missing".into()))?;
            let (stream, _) = timeout(CONNECT_TIMEOUT, l.accept())
                .await
                .map_err(|_| DapError::Adapter(format!("{} did not connect within 10000ms", a.id)))?
                .map_err(|e| DapError::Adapter(format!("{}: accept failed: {e}", a.id)))?;
            drain_into(stdout, Arc::clone(&output));
            let (r, w) = stream.into_split();
            (Box::new(BufReader::new(r)), Box::new(w))
        }
        _ => {
            let stdin = child
                .stdin
                .take()
                .ok_or_else(|| DapError::Transport("adapter stdin unavailable".into()))?;
            (Box::new(BufReader::new(stdout)), Box::new(stdin))
        }
    };
    Ok(Client::from_streams(
        reader,
        writer,
        Some(child),
        on_event,
        output,
        SpawnCfg {
            env,
            cwd: cwd.to_path_buf(),
            launcher: launcher.to_vec(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_with_prefixes_launcher() {
        let args = ["-x".to_owned(), "y".to_owned()];
        let direct = command_with(&[], Path::new("/usr/bin/lldb-dap"), &args);
        assert_eq!(direct.as_std().get_program(), "/usr/bin/lldb-dap");
        assert_eq!(direct.as_std().get_args().collect::<Vec<_>>(), ["-x", "y"]);
        let launcher = ["/usr/bin/setpriv".to_owned(), "--reuid=1000".to_owned()];
        let wrapped = command_with(&launcher, Path::new("/usr/bin/lldb-dap"), &args);
        assert_eq!(wrapped.as_std().get_program(), "/usr/bin/setpriv");
        assert_eq!(
            wrapped.as_std().get_args().collect::<Vec<_>>(),
            ["--reuid=1000", "/usr/bin/lldb-dap", "-x", "y"]
        );
    }

    #[tokio::test]
    async fn a_request_given_up_while_written_is_still_whole() {
        let (ours, theirs) = tokio::io::duplex(64);
        let (r, w) = tokio::io::split(ours);
        let client = Client::from_streams(
            Box::new(BufReader::new(r)),
            Box::new(w),
            None,
            Arc::new(|_, _| {}),
            Arc::default(),
            SpawnCfg {
                env: Vec::new(),
                cwd: PathBuf::new(),
                launcher: Vec::new(),
            },
        );
        let (ctx, limit) = (Ctx::background(), Duration::from_secs(5));
        let big = json!({ "expression": "x".repeat(4096) });
        let first = client.request(&ctx, "evaluate", big, limit);
        // The adapter reads nothing yet, so the write is under way when the caller leaves.
        assert!(timeout(Duration::from_millis(50), first).await.is_err());
        assert!(lock(&client.pending).is_empty());
        let _second = client.send_no_wait(ctx, "threads", json!({}), limit);
        let mut adapter = BufReader::new(theirs);
        for command in ["evaluate", "threads"] {
            let msg = timeout(limit, read_message(&mut adapter)).await;
            let msg = msg.expect("a message").expect("whole").expect("no end");
            assert_eq!(msg["command"], command);
        }
    }

    #[test]
    fn output_buffer_caps_at_char_boundary() {
        let b = OutputBuffer::default();
        assert_eq!(b.snapshot(), "(no output captured)");
        b.push("hello ");
        b.push("world");
        assert_eq!(b.snapshot(), "hello world");
        let big = "é".repeat(OUTPUT_CAP / 2 + 10);
        b.push(&big);
        let s = b.snapshot();
        let body = s
            .strip_prefix("[earlier output truncated]\n")
            .expect("truncation marker");
        assert!(body.len() <= OUTPUT_CAP);
        assert!(body.chars().all(|c| c == 'é'));
    }
}
