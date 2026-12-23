//! Interactive PTY shell sessions: persistent pseudo-terminals driven with text, named keys,
//! or raw bytes and read incrementally or as a vt10x screen snapshot.

use std::collections::HashMap;
use std::fs::File;
use std::io::{ErrorKind, PipeReader, PipeWriter, Read as _, Write as _};
use std::path::Path;
use std::process::ExitStatus;
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use noruma_llm::context::Ctx;
use regex::bytes::Regex;
use rustix::event::{PollFd, PollFlags, poll};
use rustix::io::Errno;
use tokio::sync::{Notify, watch};

use crate::error::{Result, ToolError};
use crate::helpers::{incomplete_suffix, utf8_cont_len};
use crate::process::Leader;
use crate::pty::{pty_supported, start_pty};
use crate::sandbox::{self, SandboxConfig};
use crate::sys::{OsSys, Sys};
use crate::task::{
    KIND_BASH, KIND_MONITOR, Manager, Notification, TASK_COMPLETED, TASK_RUNNING, lock,
    note_left_behind, shell_command, short, switch_on,
};
use crate::vt10x::Terminal;

const SESS_RING_CAP: usize = 256 << 10;
pub(crate) const SESS_DEF_QUIET_MS: i64 = 8000;
pub(crate) const SESS_DEF_GRACE_MS: i64 = 15000;
const SESS_DEF_IDLE_MS: u128 = 30 * 60 * 1000;
const SESS_REREAD_MS: u128 = 5 * 60 * 1000;
const SESS_DEF_ROWS: i64 = 24;
const SESS_DEF_COLS: i64 = 80;
const SESS_MAX_DIM: i64 = 500;
pub(crate) const SESS_DEF_READ_LINE: i64 = 200;
pub(crate) const SESS_DEF_READ_BYTE: i64 = 8192;
pub(crate) const SESS_WAIT_CAP_MS: i64 = 120_000;
const SESS_WAIT_CAP: Duration = Duration::from_millis(SESS_WAIT_CAP_MS as u64);
/// How often input the terminal had no room for is offered again.
const SESS_WRITE_RETRY: Duration = Duration::from_millis(10);
/// Output scanned again with what is new, so that a match across two reads is found.
const SESS_WATCH_OVERLAP: i64 = 8192;
const MODE_MONITOR: &str = "monitor";

/// Returns true if `AGENT_CORE_DISABLE_INTERACTIVE_SHELL` is enabled.
pub fn interactive_shell_disabled() -> bool {
    interactive_shell_disabled_with(&OsSys)
}

/// [`interactive_shell_disabled`] reading from `sys`.
pub fn interactive_shell_disabled_with(sys: &dyn Sys) -> bool {
    switch_on(
        sys.getenv("AGENT_CORE_DISABLE_INTERACTIVE_SHELL")
            .as_deref(),
    )
}

#[derive(Default)]
pub(crate) struct Sessions {
    mu: Mutex<SessionTable>,
}

#[derive(Default)]
struct SessionTable {
    sessions: HashMap<String, Arc<PtySession>>,
    seq: i64,
}

pub(crate) struct PtySession {
    pub(crate) id: String,
    pub(crate) command: String,
    rows: i64,
    cols: i64,
    pub(crate) mode: String,
    pub(crate) prompt: Option<Regex>,
    leader: Arc<Leader>,
    /// Non-blocking: neither a program that does not read its input nor one that prints
    /// nothing may hold a thread.
    ptmx: File,
    wake_tx: Mutex<Option<PipeWriter>>,
    mu: Mutex<SessState>,
    notify: Notify,
    done: watch::Receiver<bool>,
}

struct SessState {
    buf: Vec<u8>,
    total: i64,
    emu: Option<Terminal>,
    /// The start of a character whose rest has not been read yet; the emulator would lose it.
    emu_part: Vec<u8>,
    state: String,
    exit_code: Option<i64>,
    last_out: Instant,
    /// Last time a tool call named the session.
    last_used: Instant,
    exited_at: Option<Instant>,
    read_cur: i64,
}

pub(crate) struct Screen {
    pub grid: Vec<u8>,
    pub rows: i64,
    pub cols: i64,
    pub cur_x: i64,
    pub cur_y: i64,
}

/// Bytes of `b` to return for a limit of `max`: whole characters, and at least one so that the
/// reader always gets on.
fn utf8_safe_len(b: &[u8], max: i64) -> usize {
    let m = usize::try_from(max).unwrap_or(0);
    if b.len() <= m {
        return b.len();
    }
    match m - incomplete_suffix(&b[..m]) {
        0 => b.len().min(1 + utf8_cont_len(&b[1..])),
        k => k,
    }
}

fn bytes_contains(hay: &[u8], needle: &[u8]) -> bool {
    needle.is_empty() || hay.windows(needle.len()).any(|w| w == needle)
}

impl PtySession {
    pub(crate) fn read_cursor(&self) -> i64 {
        lock(&self.mu).read_cur
    }

    pub(crate) fn set_read_cursor(&self, c: i64) {
        lock(&self.mu).read_cur = c;
    }

    pub(crate) fn total(&self) -> i64 {
        lock(&self.mu).total
    }

    fn append(&self, p: &[u8]) {
        {
            let mut st = lock(&self.mu);
            st.buf.extend_from_slice(p);
            st.total = st
                .total
                .wrapping_add(i64::try_from(p.len()).unwrap_or(i64::MAX));
            if st.buf.len() > SESS_RING_CAP {
                let cut = st.buf.len() - SESS_RING_CAP;
                st.buf.drain(..cut);
            }
            if st.emu.is_some() {
                st.feed(p);
            }
            st.last_out = Instant::now();
        }
        self.notify.notify_waiters();
    }

    fn tail_since(&self, since: i64, max: usize) -> Vec<u8> {
        let st = lock(&self.mu);
        if since >= st.total {
            return Vec::new();
        }
        let start = st.total - i64::try_from(st.buf.len()).unwrap_or(0);
        let from = since.max(start);
        let off = usize::try_from(from - start).unwrap_or(0);
        let seg = &st.buf[off.min(st.buf.len())..];
        if max > 0 && seg.len() > max {
            seg[seg.len() - max..].to_vec()
        } else {
            seg.to_vec()
        }
    }

    pub(crate) fn read_since(
        &self,
        c: i64,
        max_lines: i64,
        max_bytes: i64,
        drain: bool,
    ) -> (Vec<u8>, i64, bool) {
        let st = lock(&self.mu);
        let start = st.total - i64::try_from(st.buf.len()).unwrap_or(0);
        if c >= st.total {
            return (Vec::new(), st.total, false);
        }
        let mut from = c;
        let mut omitted = false;
        if from < start {
            (from, omitted) = (start, true);
        }
        let mut seg = &st.buf[usize::try_from(from - start).unwrap_or(0)..];
        if omitted {
            let n = utf8_cont_len(seg);
            if n > 0 {
                from += i64::try_from(n).unwrap_or(0);
                seg = &seg[n..];
            }
        }
        if st.is_running() {
            // The rest of the character is still on its way.
            seg = &seg[..seg.len() - incomplete_suffix(seg)];
        }
        if !drain {
            if max_bytes > 0 {
                seg = &seg[..utf8_safe_len(seg, max_bytes)];
            }
            if max_lines > 0
                && let Some(idx) = nth_byte(seg, b'\n', max_lines)
            {
                seg = &seg[..=idx];
            }
        }
        (
            seg.to_vec(),
            from + i64::try_from(seg.len()).unwrap_or(0),
            omitted,
        )
    }

    pub(crate) fn screen(&self) -> Screen {
        let mut st = lock(&self.mu);
        if st.emu.is_none() {
            st.emu = Some(Terminal::new(self.cols, self.rows));
            let all = std::mem::take(&mut st.buf);
            st.feed(&all);
            st.buf = all;
        }
        let Some(emu) = st.emu.as_ref() else {
            return Screen {
                grid: Vec::new(),
                rows: 0,
                cols: 0,
                cur_x: 0,
                cur_y: 0,
            };
        };
        let (cols, rows) = emu.size();
        let mut b = Vec::new();
        for y in 0..rows {
            let mut line = Vec::new();
            for x in 0..cols {
                let mut ch = emu.cell(x, y).ch;
                if ch == 0 {
                    ch = i32::from(b' ');
                }
                let c = u32::try_from(ch)
                    .ok()
                    .and_then(char::from_u32)
                    .unwrap_or('\u{FFFD}');
                let mut enc = [0u8; 4];
                line.extend_from_slice(c.encode_utf8(&mut enc).as_bytes());
            }
            while line.last() == Some(&b' ') {
                line.pop();
            }
            b.extend_from_slice(&line);
            b.push(b'\n');
        }
        let cur = emu.cursor();
        Screen {
            grid: b,
            rows,
            cols,
            cur_x: cur.x,
            cur_y: cur.y,
        }
    }

    pub(crate) fn running(&self) -> bool {
        lock(&self.mu).is_running()
    }

    pub(crate) fn exit(&self) -> Option<i64> {
        lock(&self.mu).exit_code
    }

    pub(crate) fn state(&self) -> String {
        lock(&self.mu).state.clone()
    }

    pub(crate) fn idle_ms(&self) -> i64 {
        i64::try_from(lock(&self.mu).last_out.elapsed().as_millis()).unwrap_or(i64::MAX)
    }

    /// Types `payload`, waiting up to `timeout` for the program to make room by reading.
    pub(crate) async fn write_input(
        &self,
        ctx: &Ctx,
        payload: &[u8],
        timeout: Duration,
    ) -> Result<()> {
        let deadline = tokio::time::Instant::now() + timeout;
        let mut rest = payload;
        while !rest.is_empty() {
            match (&self.ptmx).write(rest) {
                Ok(n) => {
                    rest = &rest[n..];
                    continue;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                Err(e) => return Err(ToolError::Shell(format!("write /dev/ptmx: {e}"))),
            }
            let full = |why: &str| {
                ToolError::Shell(format!(
                    "{why}: the program is not reading its input ({} of {} bytes sent)",
                    payload.len() - rest.len(),
                    payload.len()
                ))
            };
            tokio::select! {
                () = tokio::time::sleep(SESS_WRITE_RETRY) => {}
                () = ctx.done() => return Err(full("canceled")),
                () = self.exited() => return Err(full("session ended")),
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(full("timed out"));
            }
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "session completion wait options")]
    pub(crate) async fn wait_complete(
        &self,
        ctx: &Ctx,
        since: i64,
        quiet: Duration,
        grace: Duration,
        timeout: Duration,
        prompt: Option<&Regex>,
        sentinel: &[u8],
    ) -> &'static str {
        let quiet = quiet.min(SESS_WAIT_CAP);
        let grace = grace.min(SESS_WAIT_CAP);
        let timeout = timeout.min(SESS_WAIT_CAP);
        let dl = tokio::time::sleep(timeout);
        tokio::pin!(dl);
        let first = if grace > quiet { grace } else { quiet };
        let qt = tokio::time::sleep(first);
        tokio::pin!(qt);
        let mut done = self.done.clone();
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let tail = self.tail_since(since, 4096);
            if !tail.is_empty() {
                if prompt.is_some_and(|p| p.is_match(&tail)) {
                    return "prompt";
                }
                if !sentinel.is_empty() && bytes_contains(&tail, sentinel) {
                    return "sentinel";
                }
            }
            tokio::select! {
                _ = done.wait_for(|d| *d) => return "exited",
                () = ctx.done() => return "timeout",
                () = &mut dl => return "timeout",
                () = &mut notified => {
                    let tail = self.tail_since(since, 4096);
                    if !tail.is_empty() {
                        if prompt.is_some_and(|p| p.is_match(&tail)) {
                            return "prompt";
                        }
                        if !sentinel.is_empty() && bytes_contains(&tail, sentinel) {
                            return "sentinel";
                        }
                    }
                    qt.as_mut().reset(tokio::time::Instant::now() + quiet);
                }
                () = &mut qt => return "quiet",
            }
        }
    }

    pub(crate) fn kill(&self) {
        lock(&self.mu).state = "closed".to_owned();
        self.leader.kill_group();
        // Closing the wake pipe interrupts `read_loop`'s poll immediately even if a grandchild
        // kept the PTY slave open, allowing `read_loop` to close ptmx and reap the child.
        drop(lock(&self.wake_tx).take());
    }

    /// Records the exit of the session's program.
    fn finish(&self, status: &std::io::Result<ExitStatus>) {
        let mut st = lock(&self.mu);
        if st.state != "closed" {
            st.state = "exited".to_owned();
        }
        if let Ok(status) = status {
            st.exit_code = Some(status.code().map_or(-1, i64::from));
        }
        st.exited_at = Some(Instant::now());
    }

    pub(crate) async fn exited(&self) {
        let mut done = self.done.clone();
        let _ = done.wait_for(|d| *d).await;
    }

    /// Makes the session look unused for `by`.
    #[cfg(test)]
    pub(crate) fn backdate(&self, by: Duration) {
        let mut st = lock(&self.mu);
        let then = Instant::now().checked_sub(by).expect("uptime");
        (st.last_out, st.last_used) = (then, then);
    }
}

impl SessState {
    fn is_running(&self) -> bool {
        self.state == "starting" || self.state == "running"
    }

    fn feed(&mut self, p: &[u8]) {
        let Some(emu) = self.emu.as_mut() else {
            return;
        };
        self.emu_part.extend_from_slice(p);
        let whole = self.emu_part.len() - incomplete_suffix(&self.emu_part);
        emu.write(&self.emu_part[..whole]);
        self.emu_part.drain(..whole);
    }
}

fn nth_byte(b: &[u8], ch: u8, n: i64) -> Option<usize> {
    let mut c = 0;
    for (i, &x) in b.iter().enumerate() {
        if x == ch {
            c += 1;
            if c == n {
                return Some(i);
            }
        }
    }
    None
}

pub(crate) fn fmt_exit(ec: Option<i64>) -> String {
    ec.map_or_else(|| "?".to_owned(), |c| c.to_string())
}

fn by_creation(ids: &mut [(i64, Arc<PtySession>)]) {
    ids.sort_by_key(|(n, _)| *n);
}

fn seq_of(id: &str) -> i64 {
    id.strip_prefix("sh_")
        .and_then(|n| n.parse().ok())
        .unwrap_or(i64::MAX)
}

impl Manager {
    pub(crate) fn reap_sessions(&self) {
        let now = Instant::now();
        let kill: Vec<Arc<PtySession>> = {
            let mut t = lock(&self.inner.sessions.mu);
            let mut kill = Vec::new();
            t.sessions.retain(|_, s| {
                let st = lock(&s.mu);
                let idle = now
                    .saturating_duration_since(st.last_out.max(st.last_used))
                    .as_millis();
                let exited = st.state == "exited";
                let gone = exited
                    && st.exited_at.is_some_and(|e| {
                        now.saturating_duration_since(e).as_millis() > SESS_REREAD_MS
                    });
                // A monitored session is there to wait, however long that takes.
                let stale = !exited && idle > SESS_DEF_IDLE_MS && s.mode != MODE_MONITOR;
                drop(st);
                if gone || stale {
                    kill.push(Arc::clone(s));
                    return false;
                }
                true
            });
            kill
        };
        for s in kill {
            self.close_session(&s);
        }
    }

    pub(crate) fn close_all_sessions(&self) {
        let ss: Vec<Arc<PtySession>> = {
            let mut t = lock(&self.inner.sessions.mu);
            std::mem::take(&mut t.sessions).into_values().collect()
        };
        for s in ss {
            self.close_session(&s);
        }
    }

    /// Kills the session's program; jobs its shell started with `&` stay.
    pub(crate) fn close_session(&self, s: &PtySession) {
        s.kill();
        note_left_behind(&self.inner, &s.leader);
    }

    pub(crate) fn session(&self, id: &str) -> Option<Arc<PtySession>> {
        let s = lock(&self.inner.sessions.mu).sessions.get(id).cloned()?;
        lock(&s.mu).last_used = Instant::now();
        Some(s)
    }

    pub(crate) fn remove_session(&self, id: &str) {
        lock(&self.inner.sessions.mu).sessions.remove(id);
    }

    pub(crate) fn sessions(&self) -> Vec<Arc<PtySession>> {
        let t = lock(&self.inner.sessions.mu);
        let mut v: Vec<(i64, Arc<PtySession>)> = t
            .sessions
            .values()
            .map(|s| (seq_of(&s.id), Arc::clone(s)))
            .collect();
        drop(t);
        by_creation(&mut v);
        v.into_iter().map(|(_, s)| s).collect()
    }

    #[expect(clippy::too_many_arguments, reason = "session spawn options")]
    pub(crate) fn open_session(
        &self,
        command: &str,
        work_dir: Option<&Path>,
        env: &[String],
        sandbox: Option<&SandboxConfig>,
        rows: i64,
        cols: i64,
        mode: &str,
        prompt: Option<Regex>,
    ) -> Result<Arc<PtySession>> {
        if !pty_supported() {
            return Err(ToolError::Shell(
                "interactive shell (PTY) is not supported on this platform".to_owned(),
            ));
        }
        self.reap_sessions();
        let rows = if rows <= 0 {
            SESS_DEF_ROWS
        } else {
            rows.clamp(1, SESS_MAX_DIM)
        };
        let cols = if cols <= 0 {
            SESS_DEF_COLS
        } else {
            cols.clamp(1, SESS_MAX_DIM)
        };
        let sys = self.inner.sys.as_ref();
        let mut cmd = shell_command(sys, command, work_dir, env, false);
        cmd.sys_attr = true;
        if let Some(e) = self.inner.root.err() {
            return Err(ToolError::Ctx(e));
        }
        let prepared =
            sandbox::wrap_command(sys, cmd, sandbox, work_dir, true).map_err(ToolError::Shell)?;
        let (wake_rx, wake_tx) =
            std::io::pipe().map_err(|e| ToolError::Shell(format!("create wake pipe: {e}")))?;
        let (exited_rx, exited_tx) =
            std::io::pipe().map_err(|e| ToolError::Shell(format!("create exit pipe: {e}")))?;
        let (done_tx, done_rx) = watch::channel(false);
        // The reader comes first: once the program runs nothing may fail any more.
        let (session_tx, session_rx) = mpsc::channel::<Arc<PtySession>>();
        let inner = Arc::clone(&self.inner);
        thread::Builder::new()
            .spawn(move || {
                let Ok(s) = session_rx.recv() else {
                    return;
                };
                read_loop(&s, &wake_rx, &exited_rx, || {
                    let status = s.leader.reap();
                    note_left_behind(&inner, &s.leader);
                    s.finish(&status);
                    done_tx.send_replace(true);
                });
            })
            .map_err(|e| ToolError::Shell(format!("start reader: {e}")))?;
        let (ptmx, leader) = start_pty(sys, &prepared, rows, cols, move || drop(exited_tx))
            .map_err(ToolError::Shell)?;
        let id = {
            let mut t = lock(&self.inner.sessions.mu);
            t.seq += 1;
            format!("sh_{}", t.seq)
        };
        let s = Arc::new(PtySession {
            id: id.clone(),
            command: command.to_owned(),
            rows,
            cols,
            mode: mode.to_owned(),
            prompt,
            leader,
            ptmx,
            wake_tx: Mutex::new(Some(wake_tx)),
            mu: Mutex::new(SessState {
                buf: Vec::new(),
                total: 0,
                emu: None,
                emu_part: Vec::new(),
                state: "running".to_owned(),
                exit_code: None,
                last_out: Instant::now(),
                last_used: Instant::now(),
                exited_at: None,
                read_cur: 0,
            }),
            notify: Notify::new(),
            done: done_rx,
        });
        lock(&self.inner.sessions.mu)
            .sessions
            .insert(id, Arc::clone(&s));
        if let Some(warning) = self.unsandboxed_warning(&prepared) {
            s.append(warning.replace('\n', "\r\n").as_bytes());
        }
        let _ = session_tx.send(Arc::clone(&s));
        // `cleanup` cancels the root before it closes what is in the table: a session that came
        // too late for that ends here.
        if let Some(e) = self.inner.root.err() {
            s.kill();
            self.remove_session(&s.id);
            return Err(ToolError::Ctx(e));
        }
        Ok(s)
    }

    pub(crate) async fn dispatch_waiter(
        &self,
        s: Arc<PtySession>,
        quiet: Duration,
        grace: Duration,
        timeout: Duration,
    ) {
        let by = s
            .wait_complete(
                &self.inner.root,
                0,
                quiet,
                grace,
                timeout,
                s.prompt.as_ref(),
                b"",
            )
            .await;
        let from = (s.total() - 4096).max(0);
        let (tail, _, _) = s.read_since(from, 0, 4096, true);
        let summary = format!(
            "Interactive session {} ({}): {by}. Continue with shell_read(session_id={:?}), or end it with shell_close.\n{}",
            s.id,
            short(&s.command),
            s.id,
            String::from_utf8_lossy(&tail)
        );
        self.enqueue_sess_note(&s, KIND_BASH, TASK_COMPLETED, summary);
    }

    fn enqueue_sess_note(&self, s: &PtySession, kind: &str, status: &str, summary: String) {
        lock(&self.inner.mu).pending.push(Notification {
            task_id: s.id.clone(),
            kind: kind.to_owned(),
            status: status.to_owned(),
            output_path: String::new(),
            summary,
        });
        self.inner.changed.notify_waiters();
    }

    pub(crate) async fn monitor_waiter(&self, s: Arc<PtySession>, pats: Vec<Regex>) {
        let mut fired = vec![false; pats.len()];
        let mut scanned = 0;
        loop {
            // Registered before the output is looked at, so nothing printed in between is missed.
            let changed = s.notify.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let ended = *s.done.borrow();
            let (out, cur, _) = s.read_since((scanned - SESS_WATCH_OVERLAP).max(0), 0, 0, true);
            scanned = cur;
            for (i, p) in pats.iter().enumerate() {
                if fired[i] {
                    continue;
                }
                let Some(hit) = p.find(&out) else {
                    continue;
                };
                fired[i] = true;
                let end = out.len().min(hit.end() + 4096);
                let start = hit.start().min(end.saturating_sub(8192));
                let summary = format!(
                    "Monitored session {} matched /{}/:\n{}",
                    s.id,
                    p.as_str(),
                    String::from_utf8_lossy(&out[start..end])
                );
                self.enqueue_sess_note(&s, KIND_MONITOR, TASK_RUNNING, summary);
            }
            if ended {
                let from = (s.total() - 4096).max(0);
                let (tail, _, _) = s.read_since(from, 0, 4096, true);
                let summary = format!(
                    "Monitored session {} ({}) has ended (exit {}).\n{}",
                    s.id,
                    short(&s.command),
                    fmt_exit(s.exit()),
                    String::from_utf8_lossy(&tail)
                );
                self.enqueue_sess_note(&s, KIND_MONITOR, TASK_COMPLETED, summary);
                return;
            }
            tokio::select! {
                () = self.inner.root.done() => return,
                () = s.exited() => {}
                () = changed => {}
            }
        }
    }
}

/// Copies the terminal's output into the session until it is closed or nobody has the terminal
/// open any more. The session ends with its program: something that went on in the background may
/// keep the terminal open for as long as it likes.
fn read_loop(s: &Arc<PtySession>, wake_rx: &PipeReader, exited_rx: &PipeReader, finish: impl Fn()) {
    let mut b = vec![0u8; 32 * 1024];
    let mut ended = false;
    loop {
        let mut fds = [
            PollFd::new(&s.ptmx, PollFlags::IN),
            PollFd::new(wake_rx, PollFlags::IN),
            PollFd::new(exited_rx, PollFlags::IN),
        ];
        let watched = if ended { 2 } else { 3 };
        match poll(&mut fds[..watched], None) {
            Err(Errno::INTR) => continue,
            Err(_) => break,
            Ok(_) => {}
        }
        if !fds[1].revents().is_empty() {
            break;
        }
        let has_output = !fds[0].revents().is_empty();
        let has_exited = !ended && !fds[2].revents().is_empty();
        if has_output {
            match (&s.ptmx).read(&mut b) {
                Ok(n) if n > 0 => s.append(&b[..n]),
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {}
                Ok(_) | Err(_) => break,
            }
        }
        if has_exited {
            // What was printed before the exit, at most a terminal buffer full of it.
            for _ in 0..64 {
                match (&s.ptmx).read(&mut b) {
                    Ok(n) if n > 0 => s.append(&b[..n]),
                    _ => break,
                }
            }
            finish();
            ended = true;
        }
    }
    if !ended {
        finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nth() {
        assert_eq!(nth_byte(b"a\nb\nc", b'\n', 2), Some(3));
        assert_eq!(nth_byte(b"a\nb", b'\n', 2), None);
    }
}
