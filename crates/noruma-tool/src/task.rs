//! Background task execution manager.
//!
//! A [`Manager`] owns the background processes of one session. Each task runs in its own process
//! group, streams stdout and stderr into a file, and queues a [`Notification`] when a backgrounded
//! task exits.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, SystemTime};

use noruma_llm::context::{CancelFn, Ctx};
use tokio::sync::watch;

use super::helpers::{DEFAULT_MAX_OUTPUT, cut_head};
use super::process::{self, ProcessCommand, split_kv};
use super::shell_session::Sessions;
use super::sys::{self, OsSys, Sys};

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

const MAX_TASK_OUTPUT_BYTES: u64 = 50 << 20;
const STALE_SESSION_TTL: Duration = Duration::from_secs(24 * 60 * 60);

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
    pub working_dir: String,
    pub env: Vec<String>,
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
    pid: u32,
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
}

pub(crate) struct Inner {
    pub(crate) sys: Arc<dyn Sys>,
    pub(crate) mu: Mutex<State>,
    dir: PathBuf,
    pub(crate) root: Ctx,
    root_cancel: CancelFn,
    pub(crate) sessions: Sessions,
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
    pub fn new(session_id: &str) -> Result<Manager, String> {
        Manager::new_with(Arc::new(OsSys), session_id)
    }

    /// [`Manager::new`] using `sys` for environment reads.
    pub fn new_with(sys: Arc<dyn Sys>, session_id: &str) -> Result<Manager, String> {
        let session_id = if session_id.is_empty() {
            "default"
        } else {
            session_id
        };
        let base = base_task_dir(sys.as_ref());
        let dir = sys::join(&[&base, Path::new(session_id), Path::new("tasks")]);
        sys::mkdir_all(&dir, 0o755).map_err(|e| sys::path_error("mkdir", &dir, &e))?;
        clean_stale_sessions(&base, session_id);
        let (root, root_cancel) = Ctx::background().with_cancel();
        Ok(Manager {
            inner: Arc::new(Inner {
                sys,
                mu: Mutex::new(State::default()),
                dir,
                root,
                root_cancel,
                sessions: Sessions::default(),
            }),
        })
    }

    /// Spawns a detached background process streaming stdout+stderr to a file.
    pub fn spawn(&self, spec: &SpawnSpec) -> Result<Task, String> {
        let id = {
            let mut st = lock(&self.inner.mu);
            st.seq = st.seq.wrapping_add(1);
            format!("task_{}", st.seq)
        };
        let out_path = self.inner.dir.join(format!("{id}.output"));
        let f = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&out_path)
            .map_err(|e| sys::path_error("open", &out_path, &e))?;
        let kind = if spec.kind.is_empty() {
            KIND_BASH.to_owned()
        } else {
            spec.kind.clone()
        };
        let sys = self.inner.sys.as_ref();
        let cmd = shell_command(sys, &spec.command, &spec.working_dir, &spec.env, true);
        let started = (|| {
            if let Some(e) = self.inner.root.err() {
                return Err(e.to_string());
            }
            let mut c = cmd.prepare(sys)?;
            let out = f.try_clone().map_err(|e| cmd.spawn_error(&e))?;
            c.stdin(Stdio::null()).stdout(out).stderr(Stdio::from(f));
            c.spawn().map_err(|e| cmd.spawn_error(&e))
        })();
        let child = match started {
            Ok(c) => c,
            Err(e) => {
                sys::remove(&out_path);
                return Err(e);
            }
        };
        let output_path = out_path.to_string_lossy().into_owned();
        let (done_tx, done_rx) = watch::channel(false);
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
            pid: child.id(),
        }));
        {
            let mut st = lock(&self.inner.mu);
            st.tasks
                .insert(id.clone(), (Arc::clone(&data), done_rx.clone()));
            st.order.push(id.clone());
        }
        let inner = Arc::clone(&self.inner);
        thread::spawn(move || watch_task(&inner, &data, child, &done_tx));
        Ok(Task {
            id,
            output_path,
            done: done_rx,
        })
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
                lock(&t).output_path.clone()
            };
            sys::remove(Path::new(&path));
        }
    }

    /// Starts a task and waits up to `timeout` (zero defaults to 120s).
    pub async fn run_foreground(
        &self,
        ctx: &Ctx,
        spec: &SpawnSpec,
        timeout: Duration,
    ) -> (Option<Task>, bool, String, Option<String>) {
        let t = match self.spawn(spec) {
            Ok(t) => t,
            Err(e) => return (None, false, String::new(), Some(e)),
        };
        let timeout = if timeout.is_zero() {
            Duration::from_secs(120)
        } else {
            timeout
        };
        tokio::select! {
            () = t.done() => {
                let out = self.output(&t.id, 0).unwrap_or_default();
                (Some(t), true, out, None)
            }
            () = tokio::time::sleep(timeout) => (Some(t), false, String::new(), None),
            () = ctx.done() => {
                self.kill(&t.id);
                t.done().await;
                let err = ctx.err().map(|e| e.to_string());
                (Some(t), false, String::new(), err)
            }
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
                terminate(&self.inner, &t, TASK_KILLED, false);
                true
            }
            None => false,
        }
    }

    /// Kills all running tasks; returns the count stopped.
    pub fn kill_all(&self) -> i64 {
        let ts: Vec<TaskRef> = lock(&self.inner.mu)
            .tasks
            .values()
            .map(|(t, _)| Arc::clone(t))
            .collect();
        let mut n = 0;
        for t in ts {
            let running = {
                let _st = lock(&self.inner.mu);
                lock(&t).status == TASK_RUNNING
            };
            if running {
                terminate(&self.inner, &t, TASK_KILLED, false);
                n += 1;
            }
        }
        n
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

    /// Reads the tail of a task's output file up to `max_bytes` (0 or less: 30,000).
    pub fn output(&self, id: &str, max_bytes: i64) -> Result<String, String> {
        let path = {
            let st = lock(&self.inner.mu);
            match st.tasks.get(id) {
                Some((t, _)) => lock(t).output_path.clone(),
                None => return Err(format!("unknown task {id:?}")),
            }
        };
        tail_file(Path::new(&path), max_bytes)
    }

    /// Returns and clears pending notifications.
    pub fn drain_notifications(&self) -> Vec<Notification> {
        std::mem::take(&mut lock(&self.inner.mu).pending)
    }

    /// Kills all tasks, closes PTY sessions, deletes the session directory, and cancels root ctx.
    pub fn cleanup(&self) {
        self.kill_all();
        self.close_all_sessions();
        if let Some(parent) = self.inner.dir.parent() {
            sys::remove_all(parent);
        }
        self.inner.root_cancel.cancel();
    }

    /// Task directory (`<base>/<session>/tasks`).
    pub fn dir(&self) -> &Path {
        &self.inner.dir
    }
}

fn watch_task(inner: &Arc<Inner>, t: &TaskRef, mut child: Child, done: &watch::Sender<bool>) {
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    {
        let inner = Arc::clone(inner);
        let t = Arc::clone(t);
        thread::spawn(move || watch_size(&inner, &t, &stop_rx));
    }
    let status = child.wait();
    drop(stop_tx);
    let mut st = lock(&inner.mu);
    let mut d = lock(t);
    if d.status == TASK_RUNNING {
        match status {
            Ok(s) if s.success() => {
                d.status = TASK_COMPLETED.to_owned();
                d.exit_code = 0;
            }
            Ok(s) => {
                d.status = TASK_FAILED.to_owned();
                d.exit_code = s.code().map_or(-1, i64::from);
            }
            Err(_) => {
                d.status = TASK_FAILED.to_owned();
                d.exit_code = -1;
            }
        }
    }
    d.end_time = Some(SystemTime::now());
    done.send_replace(true);
    if d.backgrounded && !d.notified && (d.status == TASK_COMPLETED || d.status == TASK_FAILED) {
        d.notified = true;
        st.pending.push(notif_for(&d));
    }
}

fn watch_size(inner: &Arc<Inner>, t: &TaskRef, stop: &mpsc::Receiver<()>) {
    let path = {
        let _st = lock(&inner.mu);
        lock(t).output_path.clone()
    };
    loop {
        match stop.recv_timeout(Duration::from_secs(2)) {
            Err(RecvTimeoutError::Timeout) => {
                if let Ok(m) = fs::metadata(&path)
                    && m.len() > MAX_TASK_OUTPUT_BYTES
                {
                    terminate(inner, t, TASK_FAILED, true);
                    return;
                }
            }
            _ => return,
        }
    }
}

fn terminate(inner: &Inner, t: &TaskRef, status: &str, oversize: bool) {
    let pid = {
        let _st = lock(&inner.mu);
        let mut d = lock(t);
        if d.status != TASK_RUNNING {
            return;
        }
        d.status = status.to_owned();
        d.oversize = oversize;
        d.pid
    };
    process::tree_kill(pid);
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
    let (entries, err) = sys::read_dir(base);
    if err.is_some() {
        return;
    }
    let cutoff = SystemTime::now()
        .checked_sub(STALE_SESSION_TTL)
        .unwrap_or(SystemTime::UNIX_EPOCH);
    for e in entries {
        if !e.is_dir || e.name == current {
            continue;
        }
        let dir = base.join(&e.name);
        if newest_mtime(&dir).is_none_or(|t| t < cutoff) {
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
    let (subs, err) = sys::read_dir(dir);
    if err.is_some() {
        return newest;
    }
    for s in subs {
        if let Ok(info) = s.info() {
            bump(info.mod_time);
        }
        if !s.is_dir {
            continue;
        }
        let (files, err) = sys::read_dir(&dir.join(&s.name));
        if err.is_some() {
            continue;
        }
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

pub(crate) fn tail_file(path: &Path, max_bytes: i64) -> Result<String, String> {
    let max_bytes = if max_bytes <= 0 {
        DEFAULT_MAX_OUTPUT
    } else {
        max_bytes
    };
    let mut f = fs::File::open(path).map_err(|e| sys::path_error("open", path, &e))?;
    let size = f
        .metadata()
        .map_err(|e| sys::path_error("stat", path, &e))?
        .len();
    let size = i64::try_from(size).unwrap_or(i64::MAX);
    let mut b = Vec::new();
    if size <= max_bytes {
        f.read_to_end(&mut b)
            .map_err(|e| sys::path_error("read", path, &e))?;
        return Ok(String::from_utf8_lossy(&b).into_owned());
    }
    let off = size - max_bytes;
    f.seek(SeekFrom::Start(u64::try_from(off).unwrap_or(0)))
        .map_err(|e| sys::path_error("seek", path, &e))?;
    f.read_to_end(&mut b)
        .map_err(|e| sys::path_error("read", path, &e))?;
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
    dir: &str,
    env: &[String],
    detached: bool,
) -> ProcessCommand {
    let mut cmd = process::command(sys, "bash", &["-c", command]);
    if !dir.is_empty() {
        cmd.dir = Some(PathBuf::from(dir));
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
        let out = short(&("x".to_owned() + &"日".repeat(40)));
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
            pid: 0,
        };
        assert_eq!(
            notif_for(&t).summary,
            "Task \"make\" failed (exit 2). Use TaskOutput or Read to read the output file."
        );
    }
}
