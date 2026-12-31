//! Subprocess construction (`std::process::Command`), PATH resolution via [`Sys`], process
//! groups, and signal delivery via `rustix`.

use std::collections::HashSet;
use std::io::{self, PipeReader, PipeWriter, Read as _};
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;

use rustix::event::{PollFd, PollFlags, poll};
use rustix::fs::Mode;
use rustix::io::Errno;
use rustix::process::{
    Pid, Signal, WaitId, WaitIdOptions, kill_process, kill_process_group, test_kill_process,
    test_kill_process_group, waitid,
};

use super::sys::{self, Sys};

/// Subprocess specification built before spawn.
#[derive(Clone, Debug)]
pub(crate) struct ProcessCommand {
    path: Result<PathBuf, String>,
    arg0: String,
    args: Vec<String>,
    pub dir: Option<PathBuf>,
    pub env: Option<Vec<(String, String)>>,
    pub setpgid: bool,
    /// It leads a session of its own, which has no terminal.
    pub setsid: bool,
    pub sys_attr: bool,
}

/// Resolves `name` via `$PATH` (if no `/`) and creates a [`ProcessCommand`].
pub(crate) fn command(sys: &dyn Sys, name: &str, args: &[&str]) -> ProcessCommand {
    let path = if name.contains('/') {
        Ok(PathBuf::from(name))
    } else {
        sys::look_path(sys, name).map_err(|e| e.to_string())
    };
    ProcessCommand {
        path,
        arg0: name.to_owned(),
        args: args.iter().map(|a| (*a).to_owned()).collect(),
        dir: None,
        env: None,
        setpgid: false,
        setsid: false,
        sys_attr: false,
    }
}

impl ProcessCommand {
    /// Resolved executable path (falls back to `arg0`).
    pub(crate) fn path(&self) -> &Path {
        match &self.path {
            Ok(p) => p.as_path(),
            Err(_) => Path::new(&self.arg0),
        }
    }

    /// Resolved executable path or lookup error message.
    pub(crate) fn resolved_path(&self) -> Result<&Path, &str> {
        match &self.path {
            Ok(p) => Ok(p.as_path()),
            Err(e) => Err(e.as_str()),
        }
    }

    /// Configured `argv[0]`.
    #[cfg(test)]
    pub(crate) fn arg0(&self) -> &str {
        &self.arg0
    }

    /// Configured command arguments (`argv[1..]`).
    pub(crate) fn args(&self) -> &[String] {
        &self.args
    }

    /// Replaces the executable + args with a wrapper binary (e.g. `sandbox-exec` or `bwrap`)
    /// while preserving `dir`, `env`, `setpgid`, `setsid`, and `sys_attr`.
    pub(crate) fn into_wrapped(
        mut self,
        wrapper_path: PathBuf,
        wrapper_arg0: &str,
        wrapper_args: Vec<String>,
    ) -> Self {
        self.path = Ok(wrapper_path);
        self.arg0 = wrapper_arg0.to_owned();
        self.args = wrapper_args;
        self
    }

    /// The same command started by `launcher` (a program and its arguments; empty for the command
    /// itself), which finds `variable` set to `value`. It gets a session: the launcher puts the
    /// command into a process group of its own, and by the session it is still found.
    pub(crate) fn supervised_by(
        mut self,
        launcher: &[String],
        variable: &str,
        value: &str,
    ) -> Self {
        self.env
            .get_or_insert_default()
            .push((variable.to_owned(), value.to_owned()));
        self.setsid = true;
        let Some((program, args)) = launcher.split_first() else {
            return self;
        };
        let shell = std::mem::replace(&mut self.arg0, program.clone());
        let rest = std::mem::take(&mut self.args);
        self.args = args.iter().cloned().chain([shell]).chain(rest).collect();
        self.path = Ok(PathBuf::from(program));
        self
    }

    /// Validates paths/env and builds a `std::process::Command` ready to spawn.
    pub(crate) fn prepare(&self, sys: &dyn Sys) -> Result<Command, String> {
        let path = self.path.clone()?;
        let env = self.environ(sys)?;
        if let Some(dir) = &self.dir
            && !self.sys_attr
            && let Err(e) = sys::stat(dir)
        {
            return Err(sys::path_error("chdir", dir, &e));
        }
        if self.args.iter().any(|a| a.contains('\0'))
            || self.arg0.contains('\0')
            || path.to_string_lossy().contains('\0')
        {
            return Err(sys::path_error_text("fork/exec", &path, "invalid argument"));
        }
        let mut cmd = Command::new(&path);
        cmd.arg0(&self.arg0);
        cmd.args(&self.args);
        if let Some(dir) = &self.dir {
            cmd.current_dir(dir);
        }
        cmd.env_clear();
        for (k, v) in &env {
            cmd.env(k, v);
        }
        if self.setsid {
            #[expect(
                unsafe_code,
                reason = "std has no stable way to start a session in the child"
            )]
            // SAFETY: only the async-signal-safe setsid runs between fork and exec.
            unsafe {
                cmd.pre_exec(|| {
                    rustix::process::setsid()?;
                    Ok(())
                });
            }
        } else if self.setpgid {
            cmd.process_group(0);
        }
        Ok(cmd)
    }

    /// Formats a spawn failure.
    pub(crate) fn spawn_error(&self, e: &std::io::Error) -> String {
        // The kernel reports a missing working directory like a missing program.
        if let Some(dir) = &self.dir
            && let Err(e) = sys::stat(dir)
        {
            return sys::path_error("chdir", dir, &e);
        }
        sys::path_error("fork/exec", self.path(), e)
    }

    fn environ(&self, sys: &dyn Sys) -> Result<Vec<(String, String)>, String> {
        let mut err = None;
        let env = match &self.env {
            Some(e) => e.clone(),
            None => {
                let mut env = sys.environ();
                if let Some(dir) = &self.dir {
                    match sys::abs(sys, dir) {
                        Ok(pwd) => env.push(("PWD".to_owned(), pwd.to_string_lossy().into_owned())),
                        Err(e) => err = Some(sys::path_error("abs", dir, &e)),
                    }
                }
                env
            }
        };
        let (env, dedup_err) = dedup_env(env);
        match err.or(dedup_err) {
            Some(e) => Err(e),
            None => Ok(env),
        }
    }
}

/// Deduplicates env vars keeping the last occurrence of each key; rejects NUL bytes.
pub(crate) fn dedup_env(env: Vec<(String, String)>) -> (Vec<(String, String)>, Option<String>) {
    let mut err = None;
    let mut out = Vec::with_capacity(env.len());
    let mut saw = HashSet::new();
    for (k, v) in env.into_iter().rev() {
        if k.contains('\0') || v.contains('\0') {
            err = Some("exec: environment variable contains NUL".to_owned());
            continue;
        }
        if !saw.insert(k.clone()) {
            continue;
        }
        out.push((k, v));
    }
    out.reverse();
    (out, err)
}

/// Splits a `KEY=VALUE` string into `(key, value)`.
pub(crate) fn split_kv(kv: &str) -> Option<(String, String)> {
    let (k, v) = kv.split_once('=')?;
    Some((k.to_owned(), v.to_owned()))
}

fn to_pid(pid: u32) -> Option<Pid> {
    i32::try_from(pid).ok().and_then(Pid::from_raw)
}

/// SIGKILLs everything the command led by `pid` started: its process group, its session (the
/// jobs of a PTY shell run in groups of their own) and its other descendants (`setsid`). Falls back
/// to the single process where there is no group.
pub(crate) fn tree_kill(pid: u32) {
    let Some(p) = to_pid(pid) else {
        return;
    };
    // Stopped first, so that none of them forks a process this never sees; each round looks for
    // what was forked during the one before. The bound keeps a fork bomb from holding us here.
    let _ = kill_process_group(p, Signal::STOP);
    let mut stray: Vec<Pid> = Vec::new();
    for _ in 0..8 {
        let found: Vec<Pid> = strays(p)
            .into_iter()
            .filter(|q| !stray.contains(q))
            .collect();
        if found.is_empty() {
            break;
        }
        for q in &found {
            let _ = kill_process(*q, Signal::STOP);
        }
        stray.extend(found);
    }
    if kill_process_group(p, Signal::KILL).is_err() {
        let _ = kill_process(p, Signal::KILL);
    }
    for q in stray {
        let _ = kill_process(q, Signal::KILL);
    }
}

/// Snapshot of the live processes: pid → (parent, group, session). One snapshot can answer the
/// session/descendant check for many leaders, so a scan of `/proc` is shared rather than paid
/// for every finished command.
pub(crate) struct ProcSnapshot {
    #[cfg(target_os = "linux")]
    all: std::collections::HashMap<i32, (i32, i32, i32)>,
}

impl ProcSnapshot {
    /// Reads the live processes from `/proc`.
    pub(crate) fn take() -> Self {
        #[cfg(target_os = "linux")]
        {
            let Ok(dir) = std::fs::read_dir("/proc") else {
                return Self {
                    all: std::collections::HashMap::new(),
                };
            };
            let mut all = std::collections::HashMap::new();
            for e in dir.flatten() {
                let Some(pid) = e.file_name().to_str().and_then(|n| n.parse::<i32>().ok()) else {
                    continue;
                };
                let Ok(stat) = std::fs::read(e.path().join("stat")) else {
                    continue;
                };
                // The command name between the parentheses may hold anything, `)` included.
                let Some(end) = stat.iter().rposition(|&b| b == b')') else {
                    continue;
                };
                let rest = String::from_utf8_lossy(&stat[end + 1..]);
                let mut f = rest.split_ascii_whitespace();
                if matches!(f.next(), None | Some("Z" | "X")) {
                    continue;
                }
                let mut num = || f.next().and_then(|v| v.parse::<i32>().ok()).unwrap_or(0);
                all.insert(pid, (num(), num(), num()));
            }
            Self { all }
        }
        #[cfg(not(target_os = "linux"))]
        Self {}
    }

    /// Live processes in the session of `leader` or descending from it that a signal to its
    /// process group does not reach.
    fn strays(&self, leader: Pid) -> Vec<Pid> {
        #[cfg(target_os = "linux")]
        {
            let leader = leader.as_raw_nonzero().get();
            let descends = |mut pid: i32| {
                // Bounded: the snapshot is not atomic, so parents read at different times may form a loop.
                for _ in 0..self.all.len() {
                    match self.all.get(&pid) {
                        Some(&(parent, ..)) if parent == leader => return true,
                        Some(&(parent, ..)) => pid = parent,
                        None => return false,
                    }
                }
                false
            };
            self.all
                .iter()
                .filter(|&(&pid, &(_, group, session))| {
                    pid != leader && group != leader && (session == leader || descends(pid))
                })
                .filter_map(|(&pid, _)| Pid::from_raw(pid))
                .collect()
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = leader;
            Vec::new()
        }
    }
}

/// Live processes in the session of `leader` or descending from it that a signal to its process
/// group does not reach.
fn strays(leader: Pid) -> Vec<Pid> {
    ProcSnapshot::take().strays(leader)
}

/// The first process of a command, leader of its process group. It is reaped under the lock
/// [`Leader::kill`] takes, so a kill can never hit a stranger that got its pid.
#[derive(Debug)]
pub(crate) struct Leader {
    pid: u32,
    /// It leads a session too: a PTY shell, whose jobs have process groups of their own, or a
    /// sandboxed command.
    has_session: bool,
    child: Mutex<Option<Child>>,
}

impl Leader {
    /// Spawns `c` on a thread that waits for the process and then runs `on_exit`. The process
    /// must not come from the caller's thread: a sandbox wrapper asks the kernel to be killed
    /// when the *thread* that started it ends, and a runtime ends its threads when it likes.
    pub(crate) fn start(
        mut c: Command,
        has_session: bool,
        on_exit: impl FnOnce() + Send + 'static,
    ) -> io::Result<Arc<Leader>> {
        let (tx, rx) = mpsc::channel();
        thread::Builder::new().spawn(move || {
            let spawned = c.spawn();
            // Our copies of the pipe ends the process got.
            drop(c);
            let leader = spawned.map(|child| {
                Arc::new(Leader {
                    pid: child.id(),
                    has_session,
                    child: Mutex::new(Some(child)),
                })
            });
            let started = leader.as_ref().ok().cloned();
            let _ = tx.send(leader);
            if let Some(l) = started {
                l.wait_exited();
                on_exit();
            }
        })?;
        rx.recv()
            .unwrap_or_else(|_| Err(io::Error::other("the spawning thread died")))
    }

    fn child(&self) -> std::sync::MutexGuard<'_, Option<Child>> {
        self.child
            .lock()
            .expect("no code panics while holding the child lock")
    }

    /// Blocks until the process has exited, without reaping it.
    fn wait_exited(&self) {
        let Some(p) = to_pid(self.pid) else {
            return;
        };
        let opts = WaitIdOptions::EXITED | WaitIdOptions::NOWAIT;
        while matches!(waitid(WaitId::Pid(p), opts), Err(Errno::INTR)) {}
    }

    /// Reaps the process, waiting for it if it still runs.
    pub(crate) fn reap(&self) -> io::Result<ExitStatus> {
        self.wait_exited();
        match self.child().take() {
            Some(mut c) => c.wait(),
            None => Err(io::Error::other("already reaped")),
        }
    }

    /// Kills the command and everything it started; after its exit, what it left behind.
    pub(crate) fn kill(&self) {
        let child = self.child();
        if child.is_some() || self.pid_is_free() {
            tree_kill(self.pid);
        }
    }

    /// Kills the command's process group only: jobs a shell started with `&` stay.
    pub(crate) fn kill_group(&self) {
        let child = self.child();
        if (child.is_some() || self.pid_is_free())
            && let Some(p) = to_pid(self.pid)
            && kill_process_group(p, Signal::KILL).is_err()
        {
            let _ = kill_process(p, Signal::KILL);
        }
    }

    /// After the reap: no process has the pid, so its group and session are still the command's.
    fn pid_is_free(&self) -> bool {
        to_pid(self.pid).is_some_and(|p| test_kill_process(p) == Err(Errno::SRCH))
    }

    /// Whether the command left processes running, when this takes no process-table scan:
    /// `Some(false)` when it cannot have, `Some(true)` when its process group still has one,
    /// `None` when only a scan of its session and descendants can tell.
    pub(crate) fn left_behind_fast(&self) -> Option<bool> {
        let reaped = self.child().is_none();
        let Some(p) = to_pid(self.pid).filter(|_| !reaped || self.pid_is_free()) else {
            return Some(false);
        };
        if test_kill_process_group(p) != Err(Errno::SRCH) {
            return Some(true);
        }
        (!self.has_session).then_some(false)
    }

    /// Whether the command, once ended or killed, left processes running (`server &`).
    pub(crate) fn left_behind(&self) -> bool {
        if let Some(left) = self.left_behind_fast() {
            return left;
        }
        self.left_behind_with(&ProcSnapshot::take())
    }

    /// [`Leader::left_behind`] reusing a process snapshot.
    pub(crate) fn left_behind_with(&self, procs: &ProcSnapshot) -> bool {
        match self.left_behind_fast() {
            Some(left) => left,
            None => to_pid(self.pid).is_some_and(|p| !procs.strays(p).is_empty()),
        }
    }
}

/// Size of a command's output pipe. Some programs (Node) write to a pipe without waiting and lose
/// what does not fit when they exit; at the default size that is all beyond 64 KiB.
#[cfg(target_os = "linux")]
const OUTPUT_PIPE_BYTES: usize = 1 << 20;

/// The two ends of a command's output pipe. A program that opens `/dev/stdout` or `/dev/stderr`
/// opens the pipe itself again, which also has to work after the command gave up its user id:
/// hence the mode. Only processes of the command can name the pipe.
pub(crate) fn output_pipe() -> io::Result<(PipeReader, PipeWriter)> {
    let (r, w) = io::pipe()?;
    let _ = rustix::fs::fchmod(&w, Mode::from_raw_mode(0o622));
    // The system limits what the pipes of one user may hold together.
    #[cfg(target_os = "linux")]
    let _ = rustix::pipe::fcntl_setpipe_size(&w, OUTPUT_PIPE_BYTES);
    Ok((r, w))
}

/// Hands what a command writes to `pipe` to `sink` until every writer is gone. `exited` hangs up
/// when the command itself has exited: what the pipe holds by then still counts as its output,
/// after that `drained` runs. Children it left behind may keep the pipe open for as long as they
/// live, so nothing may wait for its end.
pub(crate) fn pump_output(
    mut pipe: PipeReader,
    exited: &PipeReader,
    mut sink: impl FnMut(&[u8]),
    drained: impl FnOnce(),
) {
    let mut drained = Some(drained);
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let mut fds = [
            PollFd::new(&pipe, PollFlags::IN),
            PollFd::new(exited, PollFlags::IN),
        ];
        let watched = if drained.is_some() { 2 } else { 1 };
        match poll(&mut fds[..watched], None) {
            Err(Errno::INTR) => continue,
            Err(_) => break,
            Ok(_) => {}
        }
        let has_exited = watched == 2 && !fds[1].revents().is_empty();
        let mut left = if has_exited {
            rustix::io::ioctl_fionread(&pipe).map_or(0, |n| usize::try_from(n).unwrap_or(0))
        } else {
            buf.len()
        };
        let mut eof = false;
        while left > 0 {
            let want = left.min(buf.len());
            match pipe.read(&mut buf[..want]) {
                Ok(0) => eof = true,
                Ok(n) => {
                    sink(&buf[..n]);
                    left -= n;
                    if has_exited {
                        continue;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => eof = true,
            }
            break;
        }
        if has_exited && let Some(f) = drained.take() {
            f();
        }
        if eof {
            break;
        }
    }
    if let Some(f) = drained.take() {
        f();
    }
}

/// Whether `pid` is a live process (a zombie is not).
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn alive(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|s| {
            s.rsplit_once(')')
                .map(|(_, r)| !r.trim_start().starts_with(['Z', 'X']))
        })
        .unwrap_or(false)
}

/// Whether `pid` is a live process (a zombie is not).
#[cfg(all(test, not(target_os = "linux")))]
pub(crate) fn alive(pid: u32) -> bool {
    let out = Command::new("ps")
        .args(["-o", "stat=", "-p", &pid.to_string()])
        .output()
        .expect("ps runs");
    let stat = String::from_utf8_lossy(&out.stdout);
    !stat.trim().is_empty() && !stat.trim().starts_with('Z')
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Node writes to a pipe without waiting; `process.exit()` drops what does not fit.
    #[cfg(target_os = "linux")]
    #[test]
    fn output_pipe_holds_more_than_the_default() {
        use std::io::Write as _;

        let (_r, w) = output_pipe().expect("a pipe");
        // Best effort: a user whose pipes hold too much already gets no more.
        if rustix::pipe::fcntl_setpipe_size(&w, OUTPUT_PIPE_BYTES).is_err() {
            return;
        }
        let (_r, mut w) = output_pipe().expect("a pipe");
        rustix::io::ioctl_fionbio(&w, true).expect("a pipe can be non-blocking");
        assert_eq!(w.write(&vec![b'x'; 800_000]).ok(), Some(800_000));
    }

    #[test]
    fn left_behind_fast_probes_group_before_reap() {
        use std::process::Stdio;

        let mut cmd = Command::new("sleep");
        cmd.arg("60")
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let leader = Leader::start(cmd, false, || {}).expect("spawn sleep");
        assert_eq!(leader.left_behind_fast(), Some(true));
        leader.kill();
        let _ = leader.reap();
        assert_eq!(leader.left_behind_fast(), Some(false));
    }

    #[test]
    fn dedup_keeps_last_and_order() {
        let env = vec![
            ("A".into(), "1".into()),
            ("B".into(), "2".into()),
            ("A".into(), "3".into()),
        ];
        let (env, err) = dedup_env(env);
        assert_eq!(
            env,
            vec![("B".into(), "2".into()), ("A".into(), "3".into())]
        );
        assert!(err.is_none());
        let (_, err) = dedup_env(vec![("A".into(), "\0".into())]);
        assert_eq!(
            err.as_deref(),
            Some("exec: environment variable contains NUL")
        );
    }
}
