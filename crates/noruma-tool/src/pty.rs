//! Unix pseudo-terminal spawning (`openpt`/`grantpt`/`unlockpt` + child session setup).

use std::fs::File;
use std::os::fd::{BorrowedFd, OwnedFd};
use std::os::unix::process::CommandExt as _;
use std::path::Path;
use std::process::{Child, Stdio};

use rustix::pty::{OpenptFlags, grantpt, openpt, ptsname, unlockpt};
use rustix::termios::{Winsize, tcsetwinsize};

use super::sandbox::PreparedSandbox;
use super::sys::{self, Sys};

pub(crate) fn pty_supported() -> bool {
    true
}

fn io_text(op: &str, path: &Path, e: rustix::io::Errno) -> String {
    sys::path_error(op, path, &std::io::Error::from(e))
}

fn open() -> Result<(OwnedFd, OwnedFd), String> {
    let ptmx = Path::new("/dev/ptmx");
    let master =
        openpt(OpenptFlags::RDWR | OpenptFlags::NOCTTY).map_err(|e| io_text("open", ptmx, e))?;
    rustix::io::fcntl_setfd(&master, rustix::io::FdFlags::CLOEXEC)
        .map_err(|e| io_text("fcntl", ptmx, e))?;
    grantpt(&master).map_err(|e| io_text("ioctl", ptmx, e))?;
    unlockpt(&master).map_err(|e| io_text("ioctl", ptmx, e))?;
    let name = ptsname(&master, Vec::new()).map_err(|e| io_text("ioctl", ptmx, e))?;
    let name_str = name.to_string_lossy();
    let slave = rustix::fs::open(
        name.as_c_str(),
        rustix::fs::OFlags::RDWR | rustix::fs::OFlags::NOCTTY | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    )
    .map_err(|e| io_text("open", Path::new(name_str.as_ref()), e))?;
    Ok((master, slave))
}

pub(crate) fn start_pty(
    sys: &dyn Sys,
    prepared: &PreparedSandbox,
    rows: i64,
    cols: i64,
) -> Result<(File, Child), String> {
    let (master, slave) = open()?;
    let rows = rows.clamp(1, 500) as u16;
    let cols = cols.clamp(1, 500) as u16;
    let ws = Winsize {
        ws_row: rows,
        ws_col: cols,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    tcsetwinsize(&master, ws).map_err(|e| io_text("ioctl", Path::new("/dev/ptmx"), e))?;
    let mut c = prepared.cmd.prepare(sys)?;
    let tty = File::from(slave);
    let dup = |f: &File| f.try_clone().map_err(|e| prepared.cmd.spawn_error(&e));
    c.stdin(Stdio::from(dup(&tty)?))
        .stdout(Stdio::from(dup(&tty)?))
        .stderr(Stdio::from(tty));
    #[expect(
        unsafe_code,
        reason = "pre_exec is required on Unix for setsid + TIOCSCTTY in child"
    )]
    // SAFETY: runs between fork and exec and only calls async-signal-safe setsid and
    // TIOCSCTTY on fd 0 (the PTY slave just dup2'd by std).
    unsafe {
        c.pre_exec(|| {
            rustix::process::setsid()?;
            rustix::process::ioctl_tiocsctty(BorrowedFd::borrow_raw(0))?;
            Ok(())
        });
    }
    prepared.apply_pre_exec(&mut c);
    let child = c.spawn().map_err(|e| prepared.cmd.spawn_error(&e))?;
    Ok((File::from(master), child))
}
