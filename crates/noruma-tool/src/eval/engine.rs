//! Plumbing shared by the in-process JS and Rhai kernels: the job/event channels between the
//! host and an engine thread, per-cell state the natives write into, and the natives' shell and
//! file helpers.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use noruma_llm::context::Ctx;
use serde_json::value::RawValue;
use tokio::io::{AsyncRead, AsyncReadExt as _, AsyncWriteExt as _};
use tokio::sync::{Mutex, Notify, mpsc, oneshot};

use super::cell::{
    CellEnd, CellImage, CellOutcome, CellPort, CellReply, PortEvent, ToolReply, canceled, finish,
    render, run_cell,
};
use super::{eval_command, working_dir};
use crate::tool::{ToolContext, ToolResult, error_result};
use crate::{process, sys};

const PROGRESS_EVERY: Duration = Duration::from_millis(200);
const PROGRESS_TAIL: usize = 2000;
pub(crate) const NO_LOAD: &str = "%load is not available when Eval runs under a sandbox launcher; run eval(readFile(path)) instead";

pub(crate) enum EngineEvent {
    ToolCall {
        name: String,
        args: Box<RawValue>,
        reply: oneshot::Sender<ToolReply>,
    },
    Progress(String),
    Finished(CellReply),
}

/// One cell for an engine thread.
pub(crate) struct Job {
    pub(crate) code: String,
    pub(crate) cwd: PathBuf,
    pub(crate) env: Vec<String>,
    /// The tools the cell may call, for an engine that has to know them.
    #[cfg_attr(not(feature = "eval-rhai"), allow(dead_code))]
    pub(crate) tools: Vec<String>,
    /// Notified when the host interrupts the cell (Rhai polls the interrupt flag instead).
    #[cfg_attr(not(feature = "eval-js"), allow(dead_code))]
    pub(crate) cancel: Arc<Notify>,
    pub(crate) events: mpsc::UnboundedSender<EngineEvent>,
}

/// Host side of one engine thread. Dropping it closes the job channel; the thread exits after
/// its current job.
pub(crate) struct EngineHandle {
    jobs: mpsc::UnboundedSender<Job>,
    pub(crate) interrupt: Arc<AtomicBool>,
}

impl EngineHandle {
    /// Starts an engine thread running `body` over the job channel.
    pub(crate) fn spawn<F>(name: &str, body: F) -> Self
    where
        F: FnOnce(mpsc::UnboundedReceiver<Job>, Arc<AtomicBool>) + Send + 'static,
    {
        let (jobs, rx) = mpsc::unbounded_channel();
        let interrupt = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&interrupt);
        // A failed spawn drops `rx`, so the first `run` reports the engine as dead.
        let _ = std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || body(rx, flag));
        Self { jobs, interrupt }
    }

    /// Queues `code`; `None` means the engine thread is gone.
    pub(crate) fn run(&self, code: String, tc: Option<&ToolContext>) -> Option<EmbeddedPort> {
        self.interrupt.store(false, Ordering::Release);
        let (events, rx) = mpsc::unbounded_channel();
        let cancel = Arc::new(Notify::new());
        self.jobs
            .send(Job {
                code,
                cwd: working_dir(tc),
                env: tc.map(|t| t.env.clone()).unwrap_or_default(),
                tools: tc
                    .and_then(|t| t.scripts.as_ref())
                    .map(|scope| scope.names())
                    .unwrap_or_default(),
                cancel: Arc::clone(&cancel),
                events,
            })
            .ok()?;
        Some(EmbeddedPort {
            events: rx,
            replies: HashMap::new(),
            next_call: 0,
            interrupt: Arc::clone(&self.interrupt),
            cancel,
        })
    }

    /// Makes the engine abandon whatever it runs; used before dropping the handle.
    pub(crate) fn kill(&self) {
        self.interrupt.store(true, Ordering::Release);
    }
}

pub(crate) struct EmbeddedPort {
    events: mpsc::UnboundedReceiver<EngineEvent>,
    replies: HashMap<u64, oneshot::Sender<ToolReply>>,
    next_call: u64,
    interrupt: Arc<AtomicBool>,
    cancel: Arc<Notify>,
}

impl CellPort for EmbeddedPort {
    async fn next(&mut self) -> Option<PortEvent> {
        Some(match self.events.recv().await? {
            EngineEvent::ToolCall { name, args, reply } => {
                self.next_call += 1;
                self.replies.insert(self.next_call, reply);
                PortEvent::ToolCall {
                    call: self.next_call,
                    name,
                    args,
                }
            }
            EngineEvent::Progress(t) => PortEvent::Progress(t),
            EngineEvent::Finished(r) => PortEvent::Finished(r),
        })
    }

    async fn reply(&mut self, call: u64, r: ToolReply) -> Result<(), ()> {
        if let Some(tx) = self.replies.remove(&call) {
            let _ = tx.send(r);
        }
        Ok(())
    }

    fn interrupt(&mut self) {
        self.interrupt.store(true, Ordering::Release);
        self.cancel.notify_one();
    }
}

/// Bytes kept of each of a cell's stdout, stderr, value and error, and of each stream of a shell
/// command it runs. The embedded engines collect them in this process, so a cell that prints in a
/// loop must not grow it without bound. `driver.py` applies the same limit.
const MAX_CELL_TEXT: usize = 8 << 20;
/// Images one cell may show. `driver.py` applies the same limit.
const MAX_CELL_IMAGES: usize = 20;

/// Drops what exceeds [`MAX_CELL_TEXT`] from the end of `s`, saying so.
fn cap_text(s: &mut String) {
    if s.len() > MAX_CELL_TEXT {
        let dropped = s.len() - MAX_CELL_TEXT;
        s.truncate(s.floor_char_boundary(MAX_CELL_TEXT));
        let _ = write!(
            s,
            "\n[{dropped} more bytes dropped; write big output to a file]\n"
        );
    }
}

/// Output kept up to [`MAX_CELL_TEXT`] bytes; the rest is only counted.
#[derive(Default)]
struct CappedText {
    text: String,
    dropped: usize,
}

impl CappedText {
    fn push(&mut self, s: &str) {
        let keep = if self.dropped == 0 {
            s.floor_char_boundary(MAX_CELL_TEXT - self.text.len())
        } else {
            0
        };
        self.text.push_str(&s[..keep]);
        self.dropped += s.len() - keep;
    }

    fn into_text(mut self) -> String {
        if self.dropped > 0 {
            let _ = write!(
                self.text,
                "\n[{} more bytes dropped; write big output to a file]\n",
                self.dropped
            );
        }
        self.text
    }
}

/// State of the running cell that natives write into.
pub(crate) struct CellCtx {
    stdout: CappedText,
    stderr: CappedText,
    images: Vec<CellImage>,
    unsent: String,
    last: Option<Instant>,
    events: mpsc::UnboundedSender<EngineEvent>,
    pub(crate) cwd: PathBuf,
    pub(crate) env: Vec<String>,
}

impl CellCtx {
    pub(crate) fn new(job: &Job) -> Self {
        Self {
            stdout: CappedText::default(),
            stderr: CappedText::default(),
            images: Vec::new(),
            unsent: String::new(),
            last: None,
            events: job.events.clone(),
            cwd: job.cwd.clone(),
            env: job.env.clone(),
        }
    }

    fn out(&mut self, s: &str) {
        self.stdout.push(s);
        self.unsent.push_str(s);
        if self.last.is_none_or(|l| l.elapsed() >= PROGRESS_EVERY) {
            let text = tail(&self.unsent, PROGRESS_TAIL).to_owned();
            let _ = self.events.send(EngineEvent::Progress(text));
            self.unsent.clear();
            self.last = Some(Instant::now());
        }
    }

    /// Sends the cell's report to the host.
    pub(crate) fn finish(self, mut value: Option<String>, mut error: Option<String>) {
        for text in [&mut value, &mut error].into_iter().flatten() {
            cap_text(text);
        }
        let _ = self.events.send(EngineEvent::Finished(CellReply {
            id: 0,
            stdout: self.stdout.into_text(),
            stderr: self.stderr.into_text(),
            value,
            error,
            images: self.images,
        }));
    }
}

/// Last `n` chars of `s`.
fn tail(s: &str, n: usize) -> &str {
    s.char_indices()
        .rev()
        .nth(n.saturating_sub(1))
        .map_or(s, |(i, _)| &s[i..])
}

// Rhai's `sync` feature (enabled by other crates in the graph) requires `Send + Sync` natives.
#[cfg(feature = "eval-rhai")]
const _: fn() = || {
    fn sync<T: Send + Sync>() {}
    sync::<KernelCtx>();
};

/// Engine-thread state shared by every native.
pub(crate) struct KernelCtx {
    cell: std::sync::Mutex<Option<CellCtx>>,
    pub(crate) interrupt: Arc<AtomicBool>,
    pub(crate) launcher: Arc<[String]>,
}

impl KernelCtx {
    pub(crate) fn new(interrupt: Arc<AtomicBool>, launcher: Arc<[String]>) -> Self {
        Self {
            cell: std::sync::Mutex::new(None),
            interrupt,
            launcher,
        }
    }

    /// The running cell's state; a poisoned lock still yields it, since natives never leave it
    /// half-written.
    pub(crate) fn cell(&self) -> std::sync::MutexGuard<'_, Option<CellCtx>> {
        self.cell
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn interrupted(&self) -> bool {
        self.interrupt.load(Ordering::Acquire)
    }

    /// Appends to the cell's stdout and streams it as progress. Output with no cell is dropped.
    pub(crate) fn out(&self, s: &str) {
        if let Some(c) = self.cell().as_mut() {
            c.out(s);
        }
    }

    pub(crate) fn err(&self, s: &str) {
        if let Some(c) = self.cell().as_mut() {
            c.stderr.push(s);
        }
    }

    #[cfg_attr(not(feature = "eval-js"), allow(dead_code))]
    pub(crate) fn image(&self, data: String, media_type: String) {
        if let Some(c) = self.cell().as_mut() {
            if c.images.len() < MAX_CELL_IMAGES {
                c.images.push(CellImage { data, media_type });
            } else {
                c.stderr.push(&format!(
                    "displayImage: more than {MAX_CELL_IMAGES} images in one cell; show the rest in the next one\n"
                ));
            }
        }
    }

    /// Working directory and env of the running cell.
    pub(crate) fn cell_env(&self) -> Result<(PathBuf, Vec<String>), String> {
        self.cell()
            .as_ref()
            .map(|c| (c.cwd.clone(), c.env.clone()))
            .ok_or_else(|| "no Eval cell is running".to_owned())
    }

    /// Sends a tool call to the host; the receiver yields its reply.
    pub(crate) fn tool_call(
        &self,
        name: &str,
        args_json: &str,
    ) -> Result<oneshot::Receiver<ToolReply>, String> {
        let args: serde_json::Value = serde_json::from_str(args_json)
            .map_err(|_| "tool arguments must be JSON-serializable".to_owned())?;
        let args = if args.is_null() {
            serde_json::Value::Object(serde_json::Map::new())
        } else {
            args
        };
        let args = serde_json::value::to_raw_value(&args)
            .map_err(|_| "tool arguments must be JSON-serializable".to_owned())?;
        let cell = self.cell();
        let cell = cell
            .as_ref()
            .ok_or_else(|| "tool calls are only available while a cell runs".to_owned())?;
        let (reply, rx) = oneshot::channel();
        cell.events
            .send(EngineEvent::ToolCall {
                name: name.to_owned(),
                args,
                reply,
            })
            .map_err(|_| super::cell::INTERRUPTED.to_owned())?;
        Ok(rx)
    }
}

/// Output of `sh(cmd)`.
pub(crate) struct ShOutput {
    pub(crate) stdout: String,
    pub(crate) stderr: String,
    pub(crate) exit_code: i32,
}

/// Reads `pipe` to its end, keeping its first [`MAX_CELL_TEXT`] bytes.
async fn read_capped(pipe: Option<impl AsyncRead + Unpin>) -> String {
    let Some(mut pipe) = pipe else {
        return String::new();
    };
    let mut kept = Vec::new();
    let mut dropped = 0;
    let mut buf = vec![0u8; 64 * 1024];
    while let Ok(n @ 1..) = pipe.read(&mut buf).await {
        let keep = n.min(MAX_CELL_TEXT - kept.len());
        kept.extend_from_slice(&buf[..keep]);
        dropped += n - keep;
    }
    let mut text = String::from_utf8_lossy(&kept).into_owned();
    if dropped > 0 {
        let _ = write!(
            text,
            "\n[{dropped} more bytes dropped; write big output to a file]\n"
        );
    }
    text
}

/// Runs `cmd` with `sh -c` in `cwd`, `input` on its stdin, killing its process tree once
/// `interrupt` trips.
pub(crate) async fn run_sh(
    cmd: &str,
    input: Option<&str>,
    cwd: &Path,
    env: &[String],
    launcher: &[String],
    interrupt: &AtomicBool,
) -> ShOutput {
    let mut c = eval_command(launcher, "sh");
    c.args(["-c", cmd])
        .current_dir(cwd)
        .stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    c.process_group(0);
    for kv in env {
        if let Some((k, v)) = kv.split_once('=') {
            c.env(k, v);
        }
    }
    let mut child = match c.spawn() {
        Ok(child) => child,
        Err(e) => {
            return ShOutput {
                stdout: String::new(),
                stderr: format!("cannot run sh: {e}"),
                exit_code: -1,
            };
        }
    };
    let pid = child.id();
    let (stdin, stdout, stderr) = (child.stdin.take(), child.stdout.take(), child.stderr.take());
    let write = async {
        if let (Some(mut stdin), Some(input)) = (stdin, input) {
            // A command that ends without reading it all says so by its status.
            let _ = stdin.write_all(input.as_bytes()).await;
        }
    };
    let out = async {
        let ((), stdout, stderr, status) = tokio::join!(
            write,
            read_capped(stdout),
            read_capped(stderr),
            child.wait()
        );
        status.map(|s| (stdout, stderr, s))
    };
    tokio::pin!(out);
    loop {
        tokio::select! {
            r = &mut out => {
                return match r {
                    Ok((stdout, stderr, status)) => ShOutput {
                        stdout,
                        stderr,
                        exit_code: status.code().unwrap_or(-1),
                    },
                    Err(e) => ShOutput {
                        stdout: String::new(),
                        stderr: format!("sh failed: {e}"),
                        exit_code: -1,
                    },
                };
            }
            () = tokio::time::sleep(Duration::from_millis(50)) => {
                if interrupt.load(Ordering::Acquire) {
                    if let Some(pid) = pid {
                        process::tree_kill(pid);
                    }
                    return ShOutput {
                        stdout: String::new(),
                        stderr: "interrupted".to_owned(),
                        exit_code: -1,
                    };
                }
            }
        }
    }
}

fn resolve(cwd: &Path, path: &str) -> PathBuf {
    let p = Path::new(path);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        cwd.join(p)
    }
}

/// Reads the text file `path`. Under a sandbox launcher a command behind it reads the file, with
/// the sandbox's rights: this process has others.
pub(crate) fn read_text(kc: &KernelCtx, path: &str) -> Result<String, String> {
    let (cwd, env) = kc.cell_env()?;
    let p = resolve(&cwd, path);
    if kc.launcher.is_empty() {
        return std::fs::read_to_string(&p).map_err(|e| sys::path_error("read", &p, &e));
    }
    let text = run_and_wait(kc, &format!("cat -- {}", quote(&p)), None, &cwd, &env)?;
    if text.len() > MAX_CELL_TEXT {
        return Err(format!(
            "{} has more than {} MiB; read it in parts with sh",
            p.display(),
            MAX_CELL_TEXT >> 20
        ));
    }
    Ok(text)
}

/// Writes the text file `path`, the way [`read_text`] reads one.
pub(crate) fn write_text(kc: &KernelCtx, path: &str, text: &str) -> Result<(), String> {
    let (cwd, env) = kc.cell_env()?;
    let p = resolve(&cwd, path);
    if kc.launcher.is_empty() {
        return std::fs::write(&p, text).map_err(|e| sys::path_error("write", &p, &e));
    }
    run_and_wait(kc, &format!("cat > {}", quote(&p)), Some(text), &cwd, &env).map(drop)
}

/// `path` as one word of a shell command.
fn quote(path: &Path) -> String {
    format!("'{}'", path.display().to_string().replace('\'', r"'\''"))
}

/// Runs `cmd` like [`run_sh`] and waits for it, for natives that are no `async` functions. Its
/// stdout, or what it says on stderr when it fails.
fn run_and_wait(
    kc: &KernelCtx,
    cmd: &str,
    input: Option<&str>,
    cwd: &Path,
    env: &[String],
) -> Result<String, String> {
    let run = || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| e.to_string())?;
        Ok(rt.block_on(run_sh(cmd, input, cwd, env, &kc.launcher, &kc.interrupt)))
    };
    // The engine thread may be running a runtime already, which cannot block on another one.
    let out = std::thread::scope(|scope| scope.spawn(run).join())
        .unwrap_or_else(|_| Err("the command could not be run".to_owned()))?;
    if out.exit_code == 0 {
        Ok(out.stdout)
    } else {
        Err(out.stderr.trim().to_owned())
    }
}

/// Runs `code` on the engine in `slot` (spawning it with `spawn` when absent) and turns the
/// outcome into the Eval result. `label` names the language in messages.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_embedded(
    slot: &Mutex<Option<EngineHandle>>,
    label: &str,
    spawn: impl FnOnce() -> EngineHandle,
    code: String,
    timeout: Duration,
    reset: bool,
    ctx: &Ctx,
    tc: Option<&ToolContext>,
) -> ToolResult {
    let mut guard = tokio::select! {
        g = slot.lock() => g,
        () = ctx.done() => return error_result(canceled(ctx)),
    };
    if reset && let Some(old) = guard.take() {
        old.kill();
    }
    let handle = guard.get_or_insert_with(spawn);
    let Some(mut port) = handle.run(code, tc) else {
        *guard = None;
        return error_result(format!(
            "Eval ({label}): engine stopped unexpectedly; restarting on the next call"
        ));
    };
    let run = run_cell(&mut port, timeout, ctx, tc).await;
    let secs = timeout.as_secs();
    let mut lost = |text: String| {
        if let Some(old) = guard.take() {
            old.kill();
        }
        error_result(text)
    };
    match run.outcome {
        CellOutcome::Reply(_, CellEnd::Canceled) => error_result(canceled(ctx)),
        CellOutcome::Reply(mut r, end) => {
            if end == CellEnd::TimedOut {
                r.error = Some(format!("Eval ({label}) timed out after {secs}s"));
            }
            let text = render(
                String::new(),
                &r.stdout,
                &r.stderr,
                r.value.as_deref(),
                r.error.as_deref(),
                tc,
            );
            finish(text, r.error.is_some(), r.images, run.nested)
        }
        CellOutcome::Died => lost(format!(
            "Eval ({label}): engine stopped unexpectedly; restarting on the next call"
        )),
        CellOutcome::Unresponsive(CellEnd::Canceled) => {
            lost(format!("{}; engine restarted, state lost", canceled(ctx)))
        }
        CellOutcome::Unresponsive(_) => lost(format!(
            "Eval ({label}) timed out after {secs}s; engine restarted, state lost"
        )),
    }
}
