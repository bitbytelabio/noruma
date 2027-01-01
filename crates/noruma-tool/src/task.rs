//! Background task execution manager.
//!
//! A [`Manager`] owns the background processes of one session. Each task runs in its own process
//! group, its stdout and stderr are copied from a pipe into a file, and a [`Notification`] is
//! queued when a backgrounded task exits.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, SystemTime};

use noruma_llm::context::{CancelFn, Ctx};
use tokio::sync::{Notify, watch};

use crate::error::{Result, ToolError};
use crate::helpers::{DEFAULT_MAX_OUTPUT, capture_file, cut_head};
use crate::process::{self, Leader, ProcessCommand, split_kv};
use crate::sandbox::{self, SandboxConfig};
use crate::script::link::{Offer, Pipes};
use crate::shell_session::Sessions;
use crate::sys::{self, OsSys, Sys};
use crate::tool::ToolContext;

pub const TASK_RUNNING: &str = "running";
pub const TASK_COMPLETED: &str = "completed";
pub const TASK_FAILED: &str = "failed";
pub const TASK_KILLED: &str = "killed";

/// Returns true when `s` is a terminal task status.
pub fn task_status_terminal(s: &str) -> bool {
    s == TASK_COMPLETED || s == TASK_FAILED || s == TASK_KILLED
}

pub const KIND_BASH: &str = "bash";
pub const KIND_MONITOR: &str = "monitor";
pub const KIND_AGENT: &str = "agent";

/// Output of a command that is saved; one that goes on writing after it is killed.
pub(crate) const MAX_TASK_OUTPUT_BYTES: usize = 50 << 20;
/// How long it may go on.
const OVERSIZE_GRACE: Duration = Duration::from_secs(2);
/// What the model is told when it was killed for that …
pub(crate) const OVERSIZE_NOTE: &str =
    "[command killed: its output exceeded 50 MB; redirect it to a file to keep all of it]";
/// … and at the end of an output that is not complete.
pub(crate) const OVERFLOW_NOTE: &str =
    "\n[output beyond 50 MB was not saved; redirect it to a file to keep all of it]\n";
const STALE_SESSION_TTL: Duration = Duration::from_secs(24 * 60 * 60);
/// How many finished commands whose session may still hold processes may wait before one
/// process-table scan resolves them all.
const LEFT_CHECK_BATCH: usize = 64;

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().expect("no code panics while holding a tool lock")
}

pub(crate) fn format_duration(d: Duration) -> String {
    let ms = d.as_millis();
    if ms.is_multiple_of(1000) {
        format!("{}s", d.as_secs())
    } else {
        format!("{ms}ms")
    }
}

/// Snapshot of a background task.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TaskInfo {
    pub id: String,
    pub kind: String,
    pub command: String,
    pub description: String,
    pub status: String,
    pub exit_code: i64,
    pub start_time: Option<SystemTime>,
    pub end_time: Option<SystemTime>,
    pub output_path: String,
    pub backgrounded: bool,
}

/// Completion notification surfaced to the model when a backgrounded task exits.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Notification {
    pub task_id: String,
    pub kind: String,
    pub status: String,
    pub output_path: String,
    pub summary: String,
}

impl Notification {
    /// Renders the `<task-notification>` XML block.
    pub fn render(&self) -> String {
        format!(
            "<task-notification>\n  <task-id>{}</task-id>\n  <task-type>{}</task-type>\n  <status>{}</status>\n  <output-file>{}</output-file>\n  <summary>{}</summary>\n</task-notification>",
            self.task_id, self.kind, self.status, self.output_path, self.summary
        )
    }
}

impl fmt::Display for Notification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render())
    }
}

/// Specification for spawning a background process.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpawnSpec {
    pub command: String,
    pub description: String,
    pub kind: String,
    pub working_dir: Option<PathBuf>,
    pub env: Vec<String>,
    pub sandbox: Option<SandboxConfig>,
}

/// Handle to a spawned task.
#[derive(Clone, Debug)]
pub struct Task {
    pub id: String,
    pub output_path: String,
    done: watch::Receiver<bool>,
}

impl Task {
    /// Completes once the process has exited and its status is recorded.
    pub async fn done(&self) {
        let mut rx = self.done.clone();
        let _ = rx.wait_for(|d| *d).await;
    }
}

/// Outcome of [`Manager::wait_for_activity`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitOutcome {
    /// A completion notification is pending.
    Notified,
    /// No relevant task is running.
    Idle,
    /// The timeout elapsed first.
    TimedOut,
    /// The context was cancelled first.
    Cancelled,
}

/// Specification for [`Manager::register_external`].
#[derive(Clone, Default)]
pub struct ExternalSpec {
    pub id: String,
    /// Empty defaults to [`KIND_AGENT`].
    pub kind: String,
    pub command: String,
    pub description: String,
    pub output_path: String,
    /// Called when the task is killed.
    pub cancel: Option<CancelFn>,
    /// Hold the query loop's stop transition while the task runs.
    pub hold_stop: bool,
}

impl fmt::Debug for ExternalSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalSpec")
            .field("id", &self.id)
            .field("kind", &self.kind)
            .field("command", &self.command)
            .field("output_path", &self.output_path)
            .field("hold_stop", &self.hold_stop)
            .finish_non_exhaustive()
    }
}

/// Handle to a task registered with [`Manager::register_external`].
pub struct ExternalTask {
    id: String,
    inner: Arc<Inner>,
    data: TaskRef,
    done: watch::Sender<bool>,
}

impl fmt::Debug for ExternalTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalTask")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl Drop for ExternalTask {
    /// A handle dropped while still running (its work panicked or was abandoned) fails the task,
    /// so nothing waits on it forever.
    fn drop(&mut self) {
        let running = {
            let _st = lock(&self.inner.mu);
            lock(&self.data).status == TASK_RUNNING
        };
        if running {
            self.finish(
                false,
                &format!("Task {} ended without reporting a result.", self.id),
            );
        }
    }
}

impl ExternalTask {
    /// The task id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Records the outcome (unless already killed) and queues a completion notification.
    pub fn finish(&self, ok: bool, summary: &str) {
        {
            let mut st = lock(&self.inner.mu);
            let mut d = lock(&self.data);
            if d.status == TASK_RUNNING {
                if ok {
                    d.status = TASK_COMPLETED.to_owned();
                    d.exit_code = 0;
                } else {
                    d.status = TASK_FAILED.to_owned();
                    d.exit_code = 1;
                }
            }
            d.end_time = Some(SystemTime::now());
            self.done.send_replace(true);
            if d.backgrounded
                && !d.notified
                && (d.status == TASK_COMPLETED || d.status == TASK_FAILED)
            {
                d.notified = true;
                st.pending.push(Notification {
                    task_id: d.id.clone(),
                    kind: d.kind.clone(),
                    status: d.status.clone(),
                    output_path: d.output_path.clone(),
                    summary: summary.to_owned(),
                });
            }
        }
        self.inner.changed.notify_waiters();
    }
}

struct TaskData {
    id: String,
    kind: String,
    command: String,
    description: String,
    status: String,
    exit_code: i64,
    start_time: Option<SystemTime>,
    end_time: Option<SystemTime>,
    output_path: String,
    backgrounded: bool,
    notified: bool,
    oversize: bool,
    /// The process of the task; `None` for an external one.
    leader: Option<Arc<Leader>>,
    /// Set once nobody wants the output any more: the record was forgotten or the output file
    /// could not be written.
    discard: Arc<AtomicBool>,
    /// Cancels an external task.
    cancel: Option<CancelFn>,
    /// While running, the query loop holds its stop transition for this task.
    hold_stop: bool,
}

impl TaskData {
    fn info(&self) -> TaskInfo {
        TaskInfo {
            id: self.id.clone(),
            kind: self.kind.clone(),
            command: self.command.clone(),
            description: self.description.clone(),
            status: self.status.clone(),
            exit_code: self.exit_code,
            start_time: self.start_time,
            end_time: self.end_time,
            output_path: self.output_path.clone(),
            backgrounded: self.backgrounded,
        }
    }
}

type TaskRef = Arc<Mutex<TaskData>>;

#[derive(Default)]
pub(crate) struct State {
    tasks: HashMap<String, (TaskRef, watch::Receiver<bool>)>,
    order: Vec<String>,
    pub(crate) pending: Vec<Notification>,
    seq: i64,
    /// Monotonic sequence assigned to each `left_behind` entry so a concurrent flush cannot
    /// evict leaders recorded after its process-table snapshot was taken.
    left_seq: u64,
    /// Exited commands that left processes running (`server &`).
    left_behind: Vec<(u64, Arc<Leader>)>,
    /// Finished commands whose session may still hold processes: their check needs a scan of
    /// `/proc`, which waits for the rest of the batch.
    left_pending: Vec<Arc<Leader>>,
    /// The model was told that commands run without the sandbox.
    warned_unsandboxed: bool,
}

pub(crate) struct Inner {
    pub(crate) sys: Arc<dyn Sys>,
    pub(crate) mu: Mutex<State>,
    output_limit: usize,
    dir: PathBuf,
    /// The session directory, share-locked for as long as the manager lives: how
    /// [`clean_stale_sessions`] tells an idle session from a dead one.
    _dir_lock: Option<fs::File>,
    pub(crate) root: Ctx,
    root_cancel: CancelFn,
    pub(crate) sessions: Sessions,
    /// Signalled whenever a task changes state or a notification is queued.
    pub(crate) changed: Notify,
}

/// Background task and interactive PTY session manager for one session.
#[derive(Clone)]
pub struct Manager {
    pub(crate) inner: Arc<Inner>,
}

impl fmt::Debug for Manager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Manager")
            .field("dir", &self.inner.dir)
            .finish_non_exhaustive()
    }
}

pub(crate) fn temp_dir(sys: &dyn Sys) -> PathBuf {
    match sys.getenv("TMPDIR") {
        Some(d) if !d.is_empty() => PathBuf::from(d),
        _ => PathBuf::from("/tmp"),
    }
}

fn base_task_dir(sys: &dyn Sys) -> PathBuf {
    sys::join(&[&temp_dir(sys), Path::new("norma")])
}

impl Manager {
    /// Creates `$TMPDIR/norma/<session>/tasks` and cleans up stale session directories.
    pub fn new(session_id: &str) -> Result<Manager> {
        Manager::new_with(Arc::new(OsSys), session_id)
    }

    /// [`Manager::new`] using `sys` for environment reads.
    pub fn new_with(sys: Arc<dyn Sys>, session_id: &str) -> Result<Manager> {
        Self::with_output_limit(sys, session_id, MAX_TASK_OUTPUT_BYTES)
    }

    pub(crate) fn with_output_limit(
        sys: Arc<dyn Sys>,
        session_id: &str,
        output_limit: usize,
    ) -> Result<Manager> {
        let session_id = if session_id.is_empty() {
            "default"
        } else {
            session_id
        };
        let base = base_task_dir(sys.as_ref());
        let dir = sys::join(&[&base, Path::new(session_id), Path::new("tasks")]);
        sys::mkdir_all(&dir, 0o755)
            .map_err(|e| ToolError::Task(sys::path_error("mkdir", &dir, &e)))?;
        let dir_lock = dir.parent().and_then(|session| {
            let f = fs::File::open(session).ok()?;
            if f.try_lock().is_ok() {
                // No other manager uses it: what is in there is left from a crash.
                for e in sys::read_dir(&dir).unwrap_or_default() {
                    sys::remove(&dir.join(&e.name));
                }
            }
            f.try_lock_shared().ok().map(|()| f)
        });
        clean_stale_sessions(&base, session_id);
        let (root, root_cancel) = Ctx::background().with_cancel();
        Ok(Manager {
            inner: Arc::new(Inner {
                sys,
                mu: Mutex::new(State::default()),
                output_limit,
                dir,
                _dir_lock: dir_lock,
                root,
                root_cancel,
                sessions: Sessions::default(),
                changed: Notify::new(),
            }),
        })
    }

    /// Reserves a task id with its empty output file. Another manager of the same session (a turn
    /// cancelled while the next one starts) may have taken an id already: its file stays its own.
    fn new_output(&self) -> Result<(String, PathBuf, fs::File)> {
        loop {
            let id = {
                let mut st = lock(&self.inner.mu);
                st.seq = st.seq.wrapping_add(1);
                format!("task_{}", st.seq)
            };
            // External tasks pick their own ids; never reuse one of them.
            if lock(&self.inner.mu).tasks.contains_key(&id) {
                continue;
            }
            let path = self.inner.dir.join(format!("{id}.output"));
            let open = || {
                fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&path)
            };
            let opened = open().or_else(|e| {
                if e.kind() != std::io::ErrorKind::NotFound {
                    return Err(e);
                }
                // Someone cleaned up the temp directory.
                sys::mkdir_all(&self.inner.dir, 0o755)?;
                open()
            });
            match opened {
                Ok(f) => return Ok((id, path, f)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(ToolError::Task(sys::path_error("open", &path, &e))),
            }
        }
    }

    /// The warning of a command that runs without its sandbox, for the first one only.
    pub(crate) fn unsandboxed_warning<'a>(
        &self,
        prepared: &'a sandbox::PreparedSandbox,
    ) -> Option<&'a str> {
        let warning = prepared.warning.as_deref()?;
        let mut st = lock(&self.inner.mu);
        (!std::mem::replace(&mut st.warned_unsandboxed, true)).then_some(warning)
    }

    /// Spawns a detached background process whose stdout and stderr go to a file.
    pub fn spawn(&self, spec: &SpawnSpec) -> Result<Task> {
        self.spawn_offering(spec, None).map(|(task, _)| task)
    }

    /// [`Manager::spawn`] of a command that can call the tools of `offer` through the pipes.
    pub(crate) fn spawn_offering(
        &self,
        spec: &SpawnSpec,
        offer: Option<&Offer>,
    ) -> Result<(Task, Option<Pipes>)> {
        let (id, out_path, file) = self.new_output()?;
        let kind = if spec.kind.is_empty() {
            KIND_BASH.to_owned()
        } else {
            spec.kind.clone()
        };
        let sys = self.inner.sys.as_ref();
        let shell = |line: &str| {
            let dir = spec.working_dir.as_deref();
            shell_command(sys, line, dir, &spec.env, true)
        };
        let cmd = match offer {
            Some(offer) => offer.supervised(&spec.command, shell),
            None => shell(&spec.command),
        };
        let discard = Arc::new(AtomicBool::new(false));
        let (done_tx, done_rx) = watch::channel(false);
        // The reader of the output comes first: once the command runs nothing may fail any more.
        // It waits here for the task it is to read for.
        let (task_tx, task_rx) = mpsc::channel::<(TaskRef, Arc<Leader>)>();
        let started = (|| -> Result<(Arc<Leader>, Option<Pipes>)> {
            if let Some(e) = self.inner.root.err() {
                return Err(ToolError::Ctx(e));
            }
            let prepared = sandbox::wrap_command(
                sys,
                cmd,
                spec.sandbox.as_ref(),
                spec.working_dir.as_deref(),
                false,
            )
            .map_err(ToolError::Task)?;
            let mut c = prepared.prepare(sys).map_err(ToolError::Task)?;
            let failed = |e: std::io::Error| ToolError::Task(prepared.cmd.spawn_error(&e));
            // A pipe, not the file itself: a program that opens /dev/stdout or /dev/stderr would
            // truncate the file, and what a command leaves behind would go on filling it.
            let (pipe, w) = process::output_pipe().map_err(failed)?;
            if let Some(warning) = self.unsandboxed_warning(&prepared) {
                (&file).write_all(warning.as_bytes()).map_err(failed)?;
            }
            let (exited_rx, exited_tx) = std::io::pipe().map_err(failed)?;
            let pipes = if offer.is_some() {
                Some(Pipes::connect(&mut c, w).map_err(failed)?)
            } else {
                c.stdin(Stdio::null())
                    .stdout(w.try_clone().map_err(failed)?)
                    .stderr(w);
                None
            };
            let (inner, discard) = (Arc::clone(&self.inner), Arc::clone(&discard));
            thread::Builder::new()
                .spawn(move || {
                    let Ok((t, leader)) = task_rx.recv() else {
                        return;
                    };
                    let save = |p: &[u8]| save_output(&inner, &t, &discard, &file, p);
                    process::pump_output(pipe, &exited_rx, save, || {
                        finish_task(&inner, &t, &leader, &done_tx);
                    });
                })
                .map_err(failed)?;
            let leader = Leader::start(c, prepared.cmd.setsid, move || drop(exited_tx));
            Ok((leader.map_err(failed)?, pipes))
        })();
        let (leader, pipes) = match started {
            Ok(started) => started,
            Err(e) => {
                sys::remove(&out_path);
                return Err(e);
            }
        };
        let output_path = out_path.to_string_lossy().into_owned();
        let data = Arc::new(Mutex::new(TaskData {
            id: id.clone(),
            kind,
            command: spec.command.clone(),
            description: spec.description.clone(),
            status: TASK_RUNNING.to_owned(),
            exit_code: 0,
            start_time: Some(SystemTime::now()),
            end_time: None,
            output_path: output_path.clone(),
            backgrounded: false,
            notified: false,
            oversize: false,
            leader: Some(Arc::clone(&leader)),
            discard,
            cancel: None,
            hold_stop: false,
        }));
        {
            let mut st = lock(&self.inner.mu);
            st.tasks
                .insert(id.clone(), (Arc::clone(&data), done_rx.clone()));
            st.order.push(id.clone());
        }
        let _ = task_tx.send((data, Arc::clone(&leader)));
        // `cleanup` cancels the root before it kills what is in the table: a task that came too
        // late for that dies here.
        if let Some(e) = self.inner.root.err() {
            leader.kill();
            self.forget(&id);
            return Err(ToolError::Ctx(e));
        }
        let task = Task {
            id,
            output_path,
            done: done_rx,
        };
        Ok((task, pipes))
    }

    /// Marks a task as backgrounded; queues notification immediately if already finished.
    pub fn background(&self, id: &str) {
        let mut st = lock(&self.inner.mu);
        let Some((t, _)) = st.tasks.get(id) else {
            return;
        };
        let t = Arc::clone(t);
        let mut d = lock(&t);
        d.backgrounded = true;
        if task_status_terminal(&d.status)
            && !d.notified
            && (d.status == TASK_COMPLETED || d.status == TASK_FAILED)
        {
            d.notified = true;
            st.pending.push(notif_for(&d));
            drop(d);
            drop(st);
            self.inner.changed.notify_waiters();
        }
    }

    /// Registers a task whose work runs outside this manager (e.g. a subagent). The task starts
    /// running and backgrounded; [`ExternalTask::finish`] records its outcome. Re-registering a
    /// terminal id replaces its record in place.
    pub fn register_external(&self, spec: ExternalSpec) -> Result<ExternalTask> {
        if self.inner.root.err().is_some() {
            return Err(ToolError::Task("task manager is closed".into()));
        }
        let kind = if spec.kind.is_empty() {
            KIND_AGENT.to_owned()
        } else {
            spec.kind
        };
        let (done_tx, done_rx) = watch::channel(false);
        let data = Arc::new(Mutex::new(TaskData {
            id: spec.id.clone(),
            kind,
            command: spec.command,
            description: spec.description,
            status: TASK_RUNNING.to_owned(),
            exit_code: 0,
            start_time: Some(SystemTime::now()),
            end_time: None,
            output_path: spec.output_path,
            backgrounded: true,
            notified: false,
            oversize: false,
            leader: None,
            discard: Arc::default(),
            cancel: spec.cancel,
            hold_stop: spec.hold_stop,
        }));
        {
            let mut st = lock(&self.inner.mu);
            match st.tasks.get(&spec.id) {
                Some((t, _)) if lock(t).status == TASK_RUNNING => {
                    return Err(ToolError::Task(format!(
                        "task {:?} is still running",
                        spec.id
                    )));
                }
                Some(_) => {}
                None => st.order.push(spec.id.clone()),
            }
            st.tasks
                .insert(spec.id.clone(), (Arc::clone(&data), done_rx));
        }
        self.inner.changed.notify_waiters();
        Ok(ExternalTask {
            id: spec.id,
            inner: Arc::clone(&self.inner),
            data,
            done: done_tx,
        })
    }

    /// The manager's root context; cancelled by [`Manager::cleanup`].
    pub fn root_ctx(&self) -> Ctx {
        self.inner.root.clone()
    }

    /// Whether any running task holds the query loop's stop transition.
    pub fn has_running_holders(&self) -> bool {
        let st = lock(&self.inner.mu);
        st.tasks.values().any(|(t, _)| {
            let d = lock(t);
            d.hold_stop && d.status == TASK_RUNNING
        })
    }

    /// Waits until a notification is pending, nothing relevant is running, `timeout` elapses, or
    /// `ctx` is done. With `holders_only`, only running stop-holding tasks count as activity;
    /// otherwise any running backgrounded task does.
    pub async fn wait_for_activity(
        &self,
        ctx: &Ctx,
        timeout: Option<Duration>,
        holders_only: bool,
    ) -> WaitOutcome {
        let deadline = timeout.map(|t| tokio::time::Instant::now() + t);
        loop {
            let notified = self.inner.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let st = lock(&self.inner.mu);
                if !st.pending.is_empty() {
                    return WaitOutcome::Notified;
                }
                let active = st.tasks.values().any(|(t, _)| {
                    let d = lock(t);
                    d.status == TASK_RUNNING
                        && if holders_only {
                            d.hold_stop
                        } else {
                            d.backgrounded
                        }
                });
                if !active {
                    return WaitOutcome::Idle;
                }
            }
            let sleep = async {
                match deadline {
                    Some(d) => tokio::time::sleep_until(d).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                () = notified => {}
                () = sleep => return WaitOutcome::TimedOut,
                () = ctx.done() => return WaitOutcome::Cancelled,
            }
        }
    }

    /// Removes a task record and deletes its output file.
    pub fn forget(&self, id: &str) {
        let removed = {
            let mut st = lock(&self.inner.mu);
            let r = st.tasks.remove(id);
            if r.is_some()
                && let Some(i) = st.order.iter().position(|n| n == id)
            {
                st.order.remove(i);
            }
            r
        };
        if let Some((t, _)) = removed {
            let path = {
                let _st = lock(&self.inner.mu);
                let d = lock(&t);
                d.discard.store(true, Ordering::Relaxed);
                d.output_path.clone()
            };
            sys::remove(Path::new(&path));
        }
    }

    /// Kills a running task's process group.
    pub fn kill(&self, id: &str) -> bool {
        let t = lock(&self.inner.mu)
            .tasks
            .get(id)
            .map(|(t, _)| Arc::clone(t));
        match t {
            Some(t) => {
                terminate(&self.inner, &t);
                true
            }
            None => false,
        }
    }

    /// Kills all running tasks; returns the count stopped.
    pub fn kill_all(&self) -> usize {
        let ts: Vec<TaskRef> = lock(&self.inner.mu)
            .tasks
            .values()
            .map(|(t, _)| Arc::clone(t))
            .collect();
        ts.iter()
            .filter(|t| kill_running(&self.inner, t, TASK_KILLED, false))
            .count()
    }

    /// Snapshot of one task.
    pub fn get(&self, id: &str) -> Option<TaskInfo> {
        let st = lock(&self.inner.mu);
        st.tasks.get(id).map(|(t, _)| lock(t).info())
    }

    /// Snapshots of all tasks in creation order.
    pub fn list(&self) -> Vec<TaskInfo> {
        let st = lock(&self.inner.mu);
        st.order
            .iter()
            .filter_map(|id| st.tasks.get(id).map(|(t, _)| lock(t).info()))
            .collect()
    }

    /// Waits until `id` exits, `timeout` elapses, or `ctx` is done.
    pub async fn wait(&self, ctx: &Ctx, id: &str, timeout: Duration) -> (Option<TaskInfo>, bool) {
        let rx = lock(&self.inner.mu).tasks.get(id).map(|(_, rx)| rx.clone());
        let Some(mut rx) = rx else {
            return (None, false);
        };
        let ok = tokio::select! {
            _ = rx.wait_for(|d| *d) => true,
            () = tokio::time::sleep(timeout) => false,
            () = ctx.done() => false,
        };
        (self.get(id), ok)
    }

    /// Reads the tail of a task's output file up to `max_bytes` (`None` or 0 uses 30,000).
    pub fn output(&self, id: &str, max_bytes: Option<usize>) -> Result<String> {
        let path = {
            let st = lock(&self.inner.mu);
            match st.tasks.get(id) {
                Some((t, _)) => lock(t).output_path.clone(),
                None => return Err(ToolError::Task(format!("unknown task {id:?}"))),
            }
        };
        tail_file(Path::new(&path), max_bytes)
    }

    /// The whole output of a task, bounded for the model like any tool output; what does not fit
    /// inline is saved to `tc.output_dir`.
    pub(crate) fn captured_output(&self, tc: &ToolContext, id: &str) -> Result<String> {
        let path = self
            .get(id)
            .ok_or_else(|| ToolError::Task(format!("unknown task {id:?}")))?
            .output_path;
        capture_file(self.inner.sys.as_ref(), Some(tc), Path::new(&path))
            .map_err(|e| ToolError::Task(sys::path_error("read", Path::new(&path), &e)))
    }

    /// Whether a task was killed because it wrote too much.
    pub(crate) fn oversize(&self, id: &str) -> bool {
        let st = lock(&self.inner.mu);
        st.tasks.get(id).is_some_and(|(t, _)| lock(t).oversize)
    }

    /// Returns and clears pending notifications.
    pub fn drain_notifications(&self) -> Vec<Notification> {
        std::mem::take(&mut lock(&self.inner.mu).pending)
    }

    /// Kills what finished commands and closed shells left running (`server &`, a tunnel) and
    /// returns how many of them did. Nothing else ends these processes: [`Manager::cleanup`]
    /// leaves them alone, a later session may use them.
    pub fn kill_left_behind(&self) -> usize {
        flush_left_pending(&self.inner);
        let left = std::mem::take(&mut lock(&self.inner.mu).left_behind);
        let procs = process::ProcSnapshot::take();
        let mut n = 0;
        for (_, l) in left.iter().filter(|(_, l)| l.left_behind_with(&procs)) {
            l.kill();
            n += 1;
        }
        n
    }

    /// Cancels the root ctx, kills all tasks, closes PTY sessions, and deletes the session's
    /// output files.
    pub fn cleanup(&self) {
        self.inner.root_cancel.cancel();
        self.kill_all();
        self.close_all_sessions();
        let outputs: Vec<PathBuf> = lock(&self.inner.mu)
            .tasks
            .values()
            .map(|(t, _)| PathBuf::from(&lock(t).output_path))
            .filter(|p| p.parent() == Some(self.inner.dir.as_path()))
            .collect();
        for p in outputs {
            sys::remove(&p);
        }
        // Only what is empty: another manager of the same session may still be at work in there.
        if fs::remove_dir(&self.inner.dir).is_ok()
            && let Some(session) = self.inner.dir.parent()
        {
            let _ = fs::remove_dir(session);
        }
    }

    /// Task directory (`<base>/<session>/tasks`).
    pub fn dir(&self) -> &Path {
        &self.inner.dir
    }
}

/// Appends a chunk of a task's output to its file. Once that is full nothing more is saved, and
/// a task that does not end soon is killed.
fn save_output(
    inner: &Arc<Inner>,
    t: &TaskRef,
    discard: &AtomicBool,
    mut file: &fs::File,
    p: &[u8],
) {
    if discard.load(Ordering::Relaxed) {
        return;
    }
    let room = file.stream_position().map_or(0, |at| {
        inner
            .output_limit
            .saturating_sub(usize::try_from(at).unwrap_or(usize::MAX))
    });
    let written = file.write_all(&p[..p.len().min(room)]);
    if p.len() > room || written.is_err() {
        discard.store(true, Ordering::Relaxed);
    }
    if p.len() > room {
        let _ = file.write_all(OVERFLOW_NOTE.as_bytes());
        let (inner, t) = (Arc::clone(inner), Arc::clone(t));
        let _ = thread::Builder::new().spawn(move || {
            thread::sleep(OVERSIZE_GRACE);
            kill_running(&inner, &t, TASK_FAILED, true);
        });
    } else if let Err(e) = written {
        let _ = writeln!(file, "\n[output lost from here on: {e}]");
    }
}

/// Records the exit of a task whose whole output has been read.
fn finish_task(inner: &Inner, t: &TaskRef, leader: &Arc<Leader>, done: &watch::Sender<bool>) {
    let status = leader.reap();
    note_left_behind(inner, leader);
    let code = |s: std::process::ExitStatus| s.code().map_or(-1, i64::from);
    let mut st = lock(&inner.mu);
    let mut d = lock(t);
    d.exit_code = status.as_ref().map_or(-1, |s| code(*s));
    if d.status == TASK_RUNNING {
        d.status = if status.is_ok_and(|s| s.success()) {
            TASK_COMPLETED.to_owned()
        } else {
            TASK_FAILED.to_owned()
        };
    }
    d.end_time = Some(SystemTime::now());
    done.send_replace(true);
    if d.backgrounded && !d.notified && (d.status == TASK_COMPLETED || d.status == TASK_FAILED) {
        d.notified = true;
        st.pending.push(notif_for(&d));
    }
    drop(d);
    drop(st);
    inner.changed.notify_waiters();
}

/// Remembers an exited command that left processes running. A command whose session may still
/// hold processes is checked together with the next batch, so `/proc` is not scanned per command.
pub(crate) fn note_left_behind(inner: &Inner, leader: &Arc<Leader>) {
    match leader.left_behind_fast() {
        Some(true) => {
            let mut st = lock(&inner.mu);
            st.left_behind
                .retain(|(_, l)| !Arc::ptr_eq(l, leader) && l.left_behind_fast() != Some(false));
            st.left_seq = st.left_seq.wrapping_add(1);
            let seq = st.left_seq;
            st.left_behind.push((seq, Arc::clone(leader)));
        }
        Some(false) => {}
        None => {
            let full = {
                let mut st = lock(&inner.mu);
                if !st.left_pending.iter().any(|l| Arc::ptr_eq(l, leader)) {
                    st.left_pending.push(Arc::clone(leader));
                }
                st.left_pending.len() >= LEFT_CHECK_BATCH
            };
            if full {
                flush_left_pending(inner);
            }
        }
    }
}

/// Checks the finished commands waiting for a process-table scan in one snapshot.
fn flush_left_pending(inner: &Inner) {
    flush_left_pending_with(inner, process::ProcSnapshot::take);
}

fn flush_left_pending_with(inner: &Inner, take_procs: impl FnOnce() -> process::ProcSnapshot) {
    let (pending, cutoff) = {
        let mut st = lock(&inner.mu);
        let pending = std::mem::take(&mut st.left_pending);
        (pending, st.left_seq)
    };
    if pending.is_empty() {
        return;
    }
    let procs = take_procs();
    let mut st = lock(&inner.mu);
    st.left_behind
        .retain(|(entry_seq, l)| *entry_seq > cutoff || l.left_behind_with(&procs));
    for l in pending {
        if l.left_behind_with(&procs) && !st.left_behind.iter().any(|(_, x)| Arc::ptr_eq(x, &l)) {
            st.left_seq = st.left_seq.wrapping_add(1);
            let seq = st.left_seq;
            st.left_behind.push((seq, l));
        }
    }
}

/// Ends a task that still runs; false when it does not.
fn kill_running(inner: &Inner, t: &TaskRef, status: &str, oversize: bool) -> bool {
    let (leader, cancel) = {
        let _st = lock(&inner.mu);
        let mut d = lock(t);
        if d.status != TASK_RUNNING {
            return false;
        }
        d.status = status.to_owned();
        d.oversize = oversize;
        (d.leader.clone(), d.cancel.clone())
    };
    inner.changed.notify_waiters();
    if let Some(l) = leader {
        l.kill();
    } else if let Some(c) = cancel {
        c.cancel();
    }
    true
}

/// Ends a task, or what a finished one left running.
fn terminate(inner: &Inner, t: &TaskRef) {
    if !kill_running(inner, t, TASK_KILLED, false) {
        let leader = lock(t).leader.clone();
        if let Some(l) = leader.filter(|l| l.left_behind()) {
            l.kill();
        }
    }
}

fn notif_for(t: &TaskData) -> Notification {
    let cmd = format!("{:?}", short(&t.command));
    let summary = if t.oversize {
        format!(
            "Task {cmd} was terminated because its output exceeded the limit ({}).",
            t.kind
        )
    } else if t.status == TASK_COMPLETED {
        format!(
            "Task {cmd} completed (exit {}). Use TaskOutput or Read to read the output file.",
            t.exit_code
        )
    } else if t.status == TASK_FAILED {
        format!(
            "Task {cmd} failed (exit {}). Use TaskOutput or Read to read the output file.",
            t.exit_code
        )
    } else {
        format!("Task {cmd} {}.", t.status)
    };
    Notification {
        task_id: t.id.clone(),
        kind: t.kind.clone(),
        status: t.status.clone(),
        output_path: t.output_path.clone(),
        summary,
    }
}

fn clean_stale_sessions(base: &Path, current: &str) {
    let Ok(entries) = sys::read_dir(base) else {
        return;
    };
    let cutoff = SystemTime::now()
        .checked_sub(STALE_SESSION_TTL)
        .unwrap_or(SystemTime::UNIX_EPOCH);
    for e in entries {
        if !e.is_dir || e.name == current {
            continue;
        }
        let dir = base.join(&e.name);
        // A manager that is still alive holds a share lock on its directory.
        let dead = || fs::File::open(&dir).is_ok_and(|f| f.try_lock().is_ok());
        if newest_mtime(&dir).is_none_or(|t| t < cutoff) && dead() {
            sys::remove_all(&dir);
        }
    }
}

fn newest_mtime(dir: &Path) -> Option<SystemTime> {
    let mut newest: Option<SystemTime> = None;
    let mut bump = |t: SystemTime| {
        if newest.is_none_or(|n| t > n) {
            newest = Some(t);
        }
    };
    if let Ok(fi) = sys::stat(dir) {
        bump(fi.mod_time);
    }
    let Ok(subs) = sys::read_dir(dir) else {
        return newest;
    };
    for s in subs {
        if let Ok(info) = s.info() {
            bump(info.mod_time);
        }
        if !s.is_dir {
            continue;
        }
        let Ok(files) = sys::read_dir(&dir.join(&s.name)) else {
            continue;
        };
        for f in files {
            if let Ok(info) = f.info() {
                bump(info.mod_time);
            }
        }
    }
    newest
}

const NON_INTERACTIVE_ENV: [(&str, &str); 4] = [
    ("PAGER", "cat"),
    ("GIT_PAGER", "cat"),
    ("SYSTEMD_PAGER", "cat"),
    ("DEBIAN_FRONTEND", "noninteractive"),
];

/// Layers process env < non-interactive defaults < `extra` (`KEY=VALUE`).
pub fn with_env(sys: &dyn Sys, extra: &[String]) -> Vec<(String, String)> {
    let extra_pairs: Vec<(String, String)> = extra.iter().filter_map(|s| split_kv(s)).collect();
    let extra_keys: HashSet<&str> = extra_pairs.iter().map(|(k, _)| k.as_str()).collect();
    let mut drop_keys: HashSet<&str> = extra_keys.clone();
    for (k, _) in NON_INTERACTIVE_ENV {
        if !extra_keys.contains(k) {
            drop_keys.insert(k);
        }
    }
    let base = sys.environ();
    let mut out = Vec::with_capacity(base.len() + NON_INTERACTIVE_ENV.len() + extra_pairs.len());
    for (k, v) in base {
        if !k.is_empty() && drop_keys.contains(k.as_str()) {
            continue;
        }
        out.push((k, v));
    }
    for (k, v) in NON_INTERACTIVE_ENV {
        if extra_keys.contains(k) {
            continue;
        }
        out.push((k.to_owned(), v.to_owned()));
    }
    out.extend(extra_pairs);
    out
}

pub(crate) fn tail_file(path: &Path, max_bytes: Option<usize>) -> Result<String> {
    let max_bytes = max_bytes.filter(|&n| n > 0).unwrap_or(DEFAULT_MAX_OUTPUT) as u64;
    let mut f =
        fs::File::open(path).map_err(|e| ToolError::Task(sys::path_error("open", path, &e)))?;
    let size = f
        .metadata()
        .map_err(|e| ToolError::Task(sys::path_error("stat", path, &e)))?
        .len();
    let mut b = Vec::new();
    // Never up to the end: a command that writes faster than this reads keeps moving it.
    if size <= max_bytes {
        f.take(max_bytes)
            .read_to_end(&mut b)
            .map_err(|e| ToolError::Task(sys::path_error("read", path, &e)))?;
        return Ok(String::from_utf8_lossy(&b).into_owned());
    }
    let off = size - max_bytes;
    f.seek(SeekFrom::Start(off))
        .map_err(|e| ToolError::Task(sys::path_error("seek", path, &e)))?;
    f.take(max_bytes)
        .read_to_end(&mut b)
        .map_err(|e| ToolError::Task(sys::path_error("read", path, &e)))?;
    // Skip any leading UTF-8 continuation bytes.
    let start = b
        .iter()
        .take_while(|&&c| (c & 0b1100_0000) == 0b1000_0000)
        .count();
    let tail = String::from_utf8_lossy(&b[start..]);
    Ok(format!(
        "[{} KB of earlier output omitted — read the output file directly for full output]\n{tail}",
        off / 1024
    ))
}

pub(crate) fn shell_command(
    sys: &dyn Sys,
    command: &str,
    dir: Option<&Path>,
    env: &[String],
    detached: bool,
) -> ProcessCommand {
    let mut cmd = process::command(sys, "bash", &["-c", command]);
    if let Some(d) = dir.filter(|d| !d.as_os_str().is_empty()) {
        cmd.dir = Some(d.to_path_buf());
    }
    cmd.env = Some(with_env(sys, env));
    cmd.setpgid = detached;
    cmd.sys_attr = detached;
    cmd
}

pub(crate) fn short(s: &str) -> String {
    let s = s.trim().replace('\n', " ");
    if s.len() > 60 {
        let head = cut_head(&s, 57);
        return format!("{head}...");
    }
    s
}

/// Returns true if `AGENT_CORE_DISABLE_BACKGROUND_TASKS` is enabled.
pub fn background_tasks_disabled() -> bool {
    background_tasks_disabled_with(&OsSys)
}

/// [`background_tasks_disabled`] reading from `sys`.
pub fn background_tasks_disabled_with(sys: &dyn Sys) -> bool {
    switch_on(sys.getenv("AGENT_CORE_DISABLE_BACKGROUND_TASKS").as_deref())
}

pub(crate) fn switch_on(v: Option<&str>) -> bool {
    let Some(v) = v else {
        return false;
    };
    matches!(
        v.trim().to_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_cuts_on_char_boundary() {
        let out = short(&("x".to_owned() + "日".repeat(40).as_str()));
        assert!(out.ends_with("...") && out.len() <= 60 && !out.contains('\u{fffd}'));
        assert_eq!(short("  a\nb  "), "a b");
    }

    #[test]
    fn notification_text() {
        let t = TaskData {
            id: "task_1".into(),
            kind: KIND_BASH.into(),
            command: "make".into(),
            description: String::new(),
            status: TASK_FAILED.into(),
            exit_code: 2,
            start_time: None,
            end_time: None,
            output_path: "/o".into(),
            backgrounded: true,
            notified: false,
            oversize: false,
            leader: None,
            discard: Arc::default(),
            cancel: None,
            hold_stop: false,
        };
        assert_eq!(
            notif_for(&t).summary,
            "Task \"make\" failed (exit 2). Use TaskOutput or Read to read the output file."
        );
    }

    struct TmpSys(PathBuf);

    impl Sys for TmpSys {
        fn getenv(&self, key: &str) -> Option<String> {
            if key == "TMPDIR" {
                Some(self.0.to_string_lossy().into_owned())
            } else {
                OsSys.getenv(key)
            }
        }
        fn getwd(&self) -> std::io::Result<PathBuf> {
            std::env::current_dir()
        }
        fn environ(&self) -> Vec<(String, String)> {
            OsSys.environ()
        }
    }

    fn manager(tag: &str) -> Manager {
        let dir = std::env::temp_dir().join(format!(
            "noruma-task-{tag}-{}-{:?}",
            std::process::id(),
            SystemTime::now()
        ));
        Manager::new_with(Arc::new(TmpSys(dir)), "s").unwrap()
    }

    fn ext(id: &str, cancel: Option<CancelFn>, hold: bool) -> ExternalSpec {
        ExternalSpec {
            id: id.into(),
            command: "agent x".into(),
            output_path: "/o.md".into(),
            cancel,
            hold_stop: hold,
            ..ExternalSpec::default()
        }
    }

    #[test]
    fn external_finish_queues_one_notification() {
        let m = manager("finish");
        let t = m.register_external(ext("a-1", None, true)).unwrap();
        assert!(m.has_running_holders());
        t.finish(true, "S");
        t.finish(true, "again");
        let n = m.drain_notifications();
        assert_eq!(
            n,
            vec![Notification {
                task_id: "a-1".into(),
                kind: KIND_AGENT.into(),
                status: TASK_COMPLETED.into(),
                output_path: "/o.md".into(),
                summary: "S".into(),
            }]
        );
        assert!(!m.has_running_holders());
        m.cleanup();
    }

    #[test]
    fn external_kill_cancels_without_notification() {
        let m = manager("kill");
        let (ctx, cancel) = Ctx::background().with_cancel();
        let t = m
            .register_external(ext("a-1", Some(cancel), false))
            .unwrap();
        assert!(m.kill("a-1"));
        assert!(ctx.err().is_some());
        assert_eq!(m.get("a-1").unwrap().status, TASK_KILLED);
        t.finish(false, "late");
        assert!(m.drain_notifications().is_empty());
        m.cleanup();
    }

    #[test]
    fn dropped_external_task_fails() {
        let m = manager("drop");
        drop(m.register_external(ext("a-1", None, true)).unwrap());
        assert!(!m.has_running_holders());
        let n = m.drain_notifications();
        assert_eq!(
            (n.len(), n[0].status.as_str()),
            (1, TASK_FAILED),
            "a dropped running handle must fail the task once"
        );
        let id = m
            .spawn(&SpawnSpec {
                command: "true".into(),
                ..SpawnSpec::default()
            })
            .unwrap()
            .id;
        let _named = m.register_external(ext("task_2", None, false)).unwrap();
        let next = m
            .spawn(&SpawnSpec {
                command: "true".into(),
                ..SpawnSpec::default()
            })
            .unwrap()
            .id;
        assert_eq!((id.as_str(), next.as_str()), ("task_1", "task_3"));
        m.cleanup();
    }

    #[test]
    fn external_reregister() {
        let m = manager("rereg");
        let t = m.register_external(ext("a-1", None, false)).unwrap();
        assert!(
            m.register_external(ext("a-1", None, false))
                .unwrap_err()
                .to_string()
                .contains("still running")
        );
        t.finish(true, "S");
        let _t2 = m.register_external(ext("a-1", None, false)).unwrap();
        assert_eq!(m.list().len(), 1);
        assert_eq!(m.get("a-1").unwrap().status, TASK_RUNNING);
        m.cleanup();
        assert_eq!(
            m.register_external(ext("a-2", None, false))
                .unwrap_err()
                .to_string(),
            "task manager is closed"
        );
    }

    #[tokio::test]
    async fn wait_for_activity_outcomes() {
        let m = manager("wait");
        let ctx = Ctx::background();
        assert_eq!(
            m.wait_for_activity(&ctx, None, true).await,
            WaitOutcome::Idle
        );
        let t = m.register_external(ext("a-1", None, true)).unwrap();
        assert_eq!(
            m.wait_for_activity(&ctx, Some(Duration::from_millis(50)), true)
                .await,
            WaitOutcome::TimedOut
        );
        let h = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            t.finish(true, "S");
        });
        assert_eq!(
            m.wait_for_activity(&ctx, Some(Duration::from_secs(5)), false)
                .await,
            WaitOutcome::Notified
        );
        h.await.unwrap();
        m.cleanup();
    }

    fn sh(command: &str) -> SpawnSpec {
        SpawnSpec {
            command: command.into(),
            ..SpawnSpec::default()
        }
    }

    async fn until(what: &str, f: impl Fn() -> bool) {
        for _ in 0..100 {
            if f() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("timed out: {what}");
    }

    #[cfg(target_os = "linux")]
    fn pids(m: &Manager, id: &str) -> Vec<u32> {
        m.output(id, None)
            .unwrap_or_default()
            .split_whitespace()
            .filter_map(|p| p.parse().ok())
            .collect()
    }

    #[tokio::test]
    async fn children_left_by_finished_commands_end_on_request() {
        let m = manager("left");
        let t = m.spawn(&sh("sleep 120 >/dev/null 2>&1 & echo $!")).unwrap();
        t.done().await;
        let out = m.output(&t.id, None).unwrap();
        m.forget(&t.id);
        let pid: u32 = out.trim().parse().unwrap();
        m.cleanup();
        assert!(
            process::alive(pid),
            "a server started with & outlives its session"
        );
        assert_eq!(m.kill_left_behind(), 1);
        until("child killed", || !process::alive(pid)).await;
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn kill_reaches_children_outside_the_process_group() {
        let m = manager("setsid");
        let t = m.spawn(&sh("setsid sleep 120 & echo $!; wait")).unwrap();
        until("pid printed", || pids(&m, &t.id).len() == 1).await;
        let pid = pids(&m, &t.id)[0];
        until("setsid done", || {
            fs::read_to_string(format!("/proc/{pid}/cmdline")).is_ok_and(|c| c.starts_with("sleep"))
        })
        .await;
        assert!(m.kill(&t.id));
        until("child killed", || !process::alive(pid)).await;
        assert_eq!(m.get(&t.id).unwrap().status, TASK_KILLED);
        m.cleanup();
    }

    /// The output is a pipe whose reader never leaves: a child left behind neither fills the
    /// disk nor blocks once its command's record is gone.
    #[tokio::test]
    async fn child_left_behind_cannot_fill_the_disk() {
        let m = manager("disk");
        let pid_file = m.dir().parent().unwrap().join("pid");
        let spec = SpawnSpec {
            env: vec![format!("PID_FILE={}", pid_file.display())],
            ..sh("(head -c 90000000 /dev/zero; sleep 60) & echo $! > \"$PID_FILE\"")
        };
        let t = m.spawn(&spec).unwrap();
        t.done().await;
        let pid: u32 = fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        fs::remove_file(&pid_file).unwrap();
        let used = || {
            use std::os::unix::fs::MetadataExt as _;
            fs::metadata(format!("/proc/{pid}/fd/1")).map_or(0, |m| m.blocks() * 512)
                + fs::metadata(&t.output_path).map_or(0, |m| m.blocks() * 512)
        };
        m.forget(&t.id);
        let mut max = 0;
        for _ in 0..40 {
            max = max.max(used());
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(max <= 60_000_000, "{max} bytes of an unlinked file");
        m.kill_left_behind();
        m.cleanup();
        until("child killed", || !process::alive(pid)).await;
    }

    #[tokio::test]
    async fn output_read_while_a_task_writes_is_bounded() {
        let m = manager("fast");
        let t = m.spawn(&sh("yes")).unwrap();
        until("some output", || {
            fs::metadata(&t.output_path).is_ok_and(|m| m.len() > 200_000)
        })
        .await;
        for _ in 0..20 {
            let n = m.output(&t.id, None).unwrap().len();
            assert!(n < DEFAULT_MAX_OUTPUT + 200, "{n}");
        }
        m.cleanup();
    }

    /// A session that stayed idle for a day keeps working after another one started.
    #[tokio::test]
    async fn idle_session_survives_the_stale_session_sweep() {
        let m = manager("stale");
        let t = m.spawn(&sh("echo kept")).unwrap();
        t.done().await;
        let session = m.dir().parent().unwrap().to_path_buf();
        let old = SystemTime::now() - Duration::from_secs(30 * 60 * 60);
        for p in [Path::new(&t.output_path), m.dir(), &session] {
            fs::File::open(p).unwrap().set_modified(old).unwrap();
        }
        let base_tmp = session.parent().unwrap().parent().unwrap().to_path_buf();
        let other = Manager::new_with(Arc::new(TmpSys(base_tmp)), "other").unwrap();
        assert_eq!(m.output(&t.id, None).unwrap(), "kept\n");
        fs::remove_dir_all(&session).unwrap();
        let t = m
            .spawn(&sh("echo again"))
            .expect("the directory is made again");
        t.done().await;
        assert_eq!(m.output(&t.id, None).unwrap(), "again\n");
        m.cleanup();
        other.cleanup();
    }

    #[tokio::test]
    async fn stale_sweep_still_removes_dead_sessions() {
        let m = manager("sweep");
        let base = m.dir().parent().unwrap().parent().unwrap().to_path_buf();
        let dead = base.join("dead");
        fs::create_dir_all(dead.join("tasks")).unwrap();
        let old = SystemTime::now() - Duration::from_secs(30 * 60 * 60);
        for p in [dead.join("tasks"), dead.clone()] {
            fs::File::open(p).unwrap().set_modified(old).unwrap();
        }
        let other = Manager::new_with(
            Arc::new(TmpSys(base.parent().unwrap().to_path_buf())),
            "other",
        )
        .unwrap();
        assert!(!dead.exists());
        other.cleanup();
        m.cleanup();
        assert!(
            !m.dir().parent().unwrap().exists(),
            "cleanup removes the session directory"
        );
    }

    /// Two managers of one session id (a turn cancelled while the next one starts).
    #[tokio::test]
    async fn managers_of_one_session_do_not_share_files() {
        let m1 = manager("twins");
        let tmp = m1.dir().ancestors().nth(3).unwrap().to_path_buf();
        let m2 = Manager::new_with(Arc::new(TmpSys(tmp)), "s").unwrap();
        let a = m1.spawn(&sh("echo one")).unwrap();
        a.done().await;
        let b = m2.spawn(&sh("echo two")).unwrap();
        b.done().await;
        assert_eq!(m1.output(&a.id, None).unwrap(), "one\n");
        assert_eq!(m2.output(&b.id, None).unwrap(), "two\n");
        m1.cleanup();
        assert_eq!(m2.output(&b.id, None).unwrap(), "two\n");
        m2.cleanup();
    }

    #[test]
    fn flush_left_pending_keeps_leaders_recorded_during_snapshot() {
        use std::os::unix::process::CommandExt as _;

        fn reaped_session_leader() -> Arc<Leader> {
            let mut cmd = std::process::Command::new("sh");
            cmd.args(["-c", "true"])
                .process_group(0)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            let leader = Leader::start(cmd, true, || {}).expect("spawn leader");
            let _ = leader.reap();
            leader
        }

        let m = manager("flush-seq");
        let stale = reaped_session_leader();
        let pending = reaped_session_leader();
        let added_mid_flush = reaped_session_leader();
        let pending_mid_flush = reaped_session_leader();
        {
            let mut st = lock(&m.inner.mu);
            st.left_seq = 1;
            st.left_behind.push((1, Arc::clone(&stale)));
            st.left_pending.push(Arc::clone(&pending));
        }

        flush_left_pending_with(&m.inner, || {
            let mut st = lock(&m.inner.mu);
            st.left_seq = st.left_seq.wrapping_add(1);
            let seq = st.left_seq;
            st.left_behind.push((seq, Arc::clone(&added_mid_flush)));
            st.left_pending.push(Arc::clone(&pending_mid_flush));
            process::ProcSnapshot::take()
        });

        let st = lock(&m.inner.mu);
        assert_eq!(st.left_behind.len(), 1);
        assert!(Arc::ptr_eq(&st.left_behind[0].1, &added_mid_flush));
        assert_eq!(st.left_pending.len(), 1);
        assert!(Arc::ptr_eq(&st.left_pending[0], &pending_mid_flush));
        drop(st);
        m.cleanup();
    }

    #[test]
    fn nothing_started_during_cleanup_survives_it() {
        // Of this process alone: what is found in the end is killed.
        let first = 1_000_000 + std::process::id() * 100;
        let sleeps = first..first + 30;
        for secs in sleeps.clone() {
            let m = manager(&format!("race{secs}"));
            let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let spawner = {
                let (m, stop) = (m.clone(), Arc::clone(&stop));
                thread::spawn(move || {
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        let _ = m.spawn(&sh(&format!("exec sleep {secs}")));
                    }
                })
            };
            thread::sleep(Duration::from_millis(15));
            m.cleanup();
            thread::sleep(Duration::from_millis(5));
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            spawner.join().expect("spawner stopped");
        }
        thread::sleep(Duration::from_millis(50));
        let ps = std::process::Command::new("ps")
            .args(["-Ao", "pid=,args="])
            .output()
            .expect("ps runs");
        assert!(ps.status.success());
        let left: Vec<(u32, u32)> = String::from_utf8_lossy(&ps.stdout)
            .lines()
            .filter_map(|l| l.trim().split_once(' '))
            .filter_map(|(pid, args)| {
                let secs = args.trim().strip_prefix("sleep ")?.parse().ok()?;
                sleeps.contains(&secs).then_some((pid.parse().ok()?, secs))
            })
            .collect();
        for (pid, _) in &left {
            process::tree_kill(*pid);
        }
        assert!(
            left.is_empty(),
            "sleep processes outlived cleanup: {left:?}"
        );
    }
}
