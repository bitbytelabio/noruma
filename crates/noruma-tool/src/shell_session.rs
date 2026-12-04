//! Interactive PTY shell sessions: persistent pseudo-terminals driven with text, named keys,
//! or raw bytes and read incrementally or as a vt10x screen snapshot.

use std::collections::HashMap;
use std::fs::File;
use std::io::{PipeReader, PipeWriter, Read as _, Write as _};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use noruma_llm::context::Ctx;
use regex::bytes::Regex;
use rustix::event::{PollFd, PollFlags, poll};
use rustix::io::Errno;
use tokio::sync::{Notify, watch};

use crate::error::{Result, ToolError};
use crate::process;
use crate::pty::{pty_supported, start_pty};
use crate::sandbox::{self, SandboxConfig};
use crate::sys::{OsSys, Sys};
use crate::task::{
    KIND_BASH, KIND_MONITOR, Manager, Notification, TASK_COMPLETED, TASK_RUNNING, lock,
    shell_command, short, switch_on,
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
    pid: u32,
    ptmx: Arc<File>,
    wake_tx: Mutex<Option<PipeWriter>>,
    mu: Mutex<SessState>,
    notify: Notify,
    done: watch::Receiver<bool>,
}

struct SessState {
    buf: Vec<u8>,
    total: i64,
    emu: Option<Terminal>,
    state: String,
    exit_code: Option<i64>,
    last_out: Instant,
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

fn utf8_cont_len(b: &[u8]) -> usize {
    b.iter()
        .take_while(|&&c| (c & 0b1100_0000) == 0b1000_0000)
        .count()
}

fn utf8_safe_len(b: &[u8], max: i64) -> usize {
    if max <= 0 {
        return 0;
    }
    let m = usize::try_from(max).unwrap_or(b.len());
    if b.len() <= m {
        return b.len();
    }
    let mut k = m;
    while k > 0 && (b[k] & 0b1100_0000) == 0b1000_0000 {
        k -= 1;
    }
    k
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
            if let Some(emu) = st.emu.as_mut() {
                emu.write(p);
            }
            st.last_out = Instant::now();
        }
        self.notify.notify_waiters();
    }

    pub(crate) fn tail(&self, n: usize) -> Vec<u8> {
        let st = lock(&self.mu);
        if n == 0 || n > st.buf.len() {
            return st.buf.clone();
        }
        st.buf[st.buf.len() - n..].to_vec()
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
        if !drain {
            if max_bytes > 0 && i64::try_from(seg.len()).unwrap_or(i64::MAX) > max_bytes {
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
            let mut emu = Terminal::new(self.cols, self.rows);
            emu.write(&st.buf);
            st.emu = Some(emu);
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
        let st = lock(&self.mu);
        st.state == "starting" || st.state == "running"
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

    pub(crate) fn write_input(&self, payload: &[u8]) -> Result<()> {
        (&*self.ptmx)
            .write_all(payload)
            .map_err(|e| ToolError::Shell(format!("write /dev/ptmx: {e}")))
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
        process::tree_kill(self.pid);
        // Closing the wake pipe interrupts `read_loop`'s poll immediately even if a grandchild
        // kept the PTY slave open, allowing `read_loop` to close ptmx and reap the child.
        drop(lock(&self.wake_tx).take());
    }

    pub(crate) async fn exited(&self) {
        let mut done = self.done.clone();
        let _ = done.wait_for(|d| *d).await;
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
                let idle = now.saturating_duration_since(st.last_out).as_millis();
                let exited = st.state == "exited";
                let gone = exited
                    && st.exited_at.is_some_and(|e| {
                        now.saturating_duration_since(e).as_millis() > SESS_REREAD_MS
                    });
                let stale = !exited && idle > SESS_DEF_IDLE_MS;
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
            s.kill();
        }
    }

    pub(crate) fn close_all_sessions(&self) {
        let ss: Vec<Arc<PtySession>> = {
            let mut t = lock(&self.inner.sessions.mu);
            std::mem::take(&mut t.sessions).into_values().collect()
        };
        for s in ss {
            s.kill();
        }
    }

    pub(crate) fn session(&self, id: &str) -> Option<Arc<PtySession>> {
        lock(&self.inner.sessions.mu).sessions.get(id).cloned()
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
        let (ptmx, child) = start_pty(sys, &prepared, rows, cols).map_err(ToolError::Shell)?;
        let id = {
            let mut t = lock(&self.inner.sessions.mu);
            t.seq += 1;
            format!("sh_{}", t.seq)
        };
        let (done_tx, done_rx) = watch::channel(false);
        let s = Arc::new(PtySession {
            id: id.clone(),
            command: command.to_owned(),
            rows,
            cols,
            mode: mode.to_owned(),
            prompt,
            pid: child.id(),
            ptmx: Arc::new(ptmx),
            wake_tx: Mutex::new(Some(wake_tx)),
            mu: Mutex::new(SessState {
                buf: Vec::new(),
                total: 0,
                emu: None,
                state: "running".to_owned(),
                exit_code: None,
                last_out: Instant::now(),
                exited_at: None,
                read_cur: 0,
            }),
            notify: Notify::new(),
            done: done_rx,
        });
        lock(&self.inner.sessions.mu)
            .sessions
            .insert(id, Arc::clone(&s));
        let reader = Arc::clone(&s);
        thread::spawn(move || read_loop(&reader, &wake_rx, child, &done_tx));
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
        loop {
            tokio::select! {
                () = self.inner.root.done() => return,
                () = s.exited() => {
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
                () = s.notify.notified() => {
                    let tail = s.tail(8192);
                    for (i, p) in pats.iter().enumerate() {
                        if !fired[i] && p.is_match(&tail) {
                            fired[i] = true;
                            let summary = format!(
                                "Monitored session {} matched /{}/:\n{}",
                                s.id,
                                p.as_str(),
                                String::from_utf8_lossy(&tail)
                            );
                            self.enqueue_sess_note(&s, KIND_MONITOR, TASK_RUNNING, summary);
                        }
                    }
                }
            }
        }
    }
}

fn read_loop(
    s: &Arc<PtySession>,
    wake_rx: &PipeReader,
    mut child: std::process::Child,
    done: &watch::Sender<bool>,
) {
    let mut b = vec![0u8; 32 * 1024];
    loop {
        let mut fds = [
            PollFd::new(&*s.ptmx, PollFlags::IN),
            PollFd::new(wake_rx, PollFlags::IN),
        ];
        match poll(&mut fds, None) {
            Err(Errno::INTR) => continue,
            Err(_) => break,
            Ok(_) => {}
        }
        let wake_revents = fds[1].revents();
        if wake_revents
            .intersects(PollFlags::IN | PollFlags::HUP | PollFlags::ERR | PollFlags::NVAL)
        {
            break;
        }
        let ptmx_revents = fds[0].revents();
        if ptmx_revents.intersects(PollFlags::IN | PollFlags::HUP | PollFlags::ERR) {
            match (&*s.ptmx).read(&mut b) {
                Ok(0) | Err(_) => break,
                Ok(n) => s.append(&b[..n]),
            }
        }
    }
    let status = child.wait();
    {
        let mut st = lock(&s.mu);
        if st.state != "closed" {
            st.state = "exited".to_owned();
        }
        if let Ok(status) = status {
            st.exit_code = Some(status.code().map_or(-1, i64::from));
        }
        st.exited_at = Some(Instant::now());
    }
    done.send_replace(true);
}

pub(crate) fn key_to_bytes(k: &str) -> Option<&'static [u8]> {
    let k = k.trim().to_lowercase();
    let named: Option<&'static [u8]> = match k.as_str() {
        "enter" | "return" => Some(b"\r"),
        "tab" => Some(b"\t"),
        "esc" | "escape" => Some(b"\x1b"),
        "backspace" => Some(b"\x7f"),
        "space" => Some(b" "),
        "up" => Some(b"\x1b[A"),
        "down" => Some(b"\x1b[B"),
        "right" => Some(b"\x1b[C"),
        "left" => Some(b"\x1b[D"),
        "home" => Some(b"\x1b[H"),
        "end" => Some(b"\x1b[F"),
        "pageup" => Some(b"\x1b[5~"),
        "pagedown" => Some(b"\x1b[6~"),
        "delete" => Some(b"\x1b[3~"),
        "insert" => Some(b"\x1b[2~"),
        _ => None,
    };
    if named.is_some() {
        return named;
    }
    let b = k.as_bytes();
    if k.starts_with("ctrl+") && b.len() == 6 {
        let c = b[5];
        return match c {
            b'a'..=b'z' => {
                let i = usize::from(c - b'a');
                Some(&CTRL_BYTES[i..=i])
            }
            b'[' => Some(b"\x1b"),
            b'\\' => Some(b"\x1c"),
            _ => None,
        };
    }
    None
}

const CTRL_BYTES: [u8; 26] = [
    0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10,
    0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a,
];

pub(crate) fn hex_to_bytes(items: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    for h in items {
        let lower = h.trim().to_lowercase();
        let h = lower.strip_prefix("0x").unwrap_or(&lower);
        if let Ok(v) = u8::from_str_radix(h, 16) {
            out.push(v);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_and_hex() {
        for (k, want) in [
            ("ctrl+c", &b"\x03"[..]),
            ("ctrl+d", b"\x04"),
            ("enter", b"\r"),
            ("tab", b"\t"),
            ("esc", b"\x1b"),
            ("up", b"\x1b[A"),
            ("backspace", b"\x7f"),
            (" CTRL+[ ", b"\x1b"),
        ] {
            assert_eq!(key_to_bytes(k), Some(want), "{k}");
        }
        assert_eq!(key_to_bytes("bogus"), None);
        assert_eq!(
            hex_to_bytes(&[
                "0x1b".into(),
                "5b".into(),
                "0x41".into(),
                "zz".into(),
                "100".into()
            ]),
            b"\x1b[A"
        );
    }

    #[test]
    fn nth() {
        assert_eq!(nth_byte(b"a\nb\nc", b'\n', 2), Some(3));
        assert_eq!(nth_byte(b"a\nb", b'\n', 2), None);
    }
}
