//! macOS Seatbelt (`/usr/bin/sandbox-exec`) SBPL profile generation and process wrapping.

#[cfg(any(target_os = "macos", test))]
use std::fmt::Write as _;
#[cfg(target_os = "macos")]
use std::path::{Path, PathBuf};

#[cfg(any(target_os = "macos", test))]
use super::{NetworkPolicy, PathAccess, PathView, SandboxConfig};

#[cfg(target_os = "macos")]
const SANDBOX_EXEC_BIN: &str = "/usr/bin/sandbox-exec";

/// Escapes a path for embedding inside an SBPL double-quoted string literal.
#[cfg(any(target_os = "macos", test))]
fn escape_sbpl(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' | '\r' | '\0' => {}
            other => out.push(other),
        }
    }
    out
}

/// Generates an Apple Seatbelt (SBPL v1) profile enforcing `cfg` over `view`.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn build_sbpl_profile(cfg: &SandboxConfig, view: &PathView) -> String {
    let mut sb = String::from(
        "(version 1)\n\
         (deny default)\n\
         (allow process-exec)\n\
         (allow process-fork)\n\
         (allow process-info* (target same-sandbox))\n\
         (allow signal (target same-sandbox))\n\
         (allow sysctl-read)\n\
         (allow mach-lookup)\n\
         (allow ipc-posix-shm-read-data)\n\
         (allow pseudo-tty)\n\
         (allow file-ioctl)\n\
         (allow file-map-executable)\n\
         (allow file-read-metadata)\n\
         (allow file-read*)\n",
    );

    // Standard device and PTY writes required by bash, pipelines, and interactive shells.
    sb.push_str(
        "(allow file-write*\n\
         \t(literal \"/dev/null\")\n\
         \t(literal \"/dev/zero\")\n\
         \t(literal \"/dev/tty\")\n\
         \t(literal \"/dev/ptmx\")\n\
         \t(literal \"/dev/dtracehelper\")\n\
         \t(regex #\"^/dev/ttys\")\n\
         \t(regex #\"^/dev/pty\"))\n",
    );

    // The last matching rule decides, and the view lists parents before children.
    for (path, access) in view.rules() {
        let p = escape_sbpl(&path.to_string_lossy());
        if *access != PathAccess::Write {
            for dir in view.around(path) {
                let dir = escape_sbpl(&dir.to_string_lossy());
                let _ = writeln!(sb, "(deny file-write-unlink (literal \"{dir}\"))");
            }
        }
        if *access == PathAccess::Hidden {
            let _ = writeln!(sb, "(deny file-read* file-write* (subpath \"{p}\"))");
            continue;
        }
        // The way to a shown path has to be walkable, not listable.
        for above in path.ancestors().skip(1) {
            if view.access(above) == PathAccess::Hidden {
                let above = escape_sbpl(&above.to_string_lossy());
                let _ = writeln!(sb, "(allow file-read-metadata (literal \"{above}\"))");
            }
        }
        let write = if *access == PathAccess::Write {
            "allow"
        } else {
            "deny"
        };
        let _ = writeln!(
            sb,
            "(allow file-read* (subpath \"{p}\"))\n({write} file-write* (subpath \"{p}\"))"
        );
    }

    match cfg.network {
        NetworkPolicy::Allow => {
            sb.push_str("(allow network*)\n(allow system-socket)\n");
        }
        NetworkPolicy::LocalhostOnly => {
            sb.push_str(
                "(allow system-socket)\n\
                 (allow network-bind (local ip \"localhost:*\"))\n\
                 (allow network-inbound (local ip \"localhost:*\"))\n\
                 (allow network-outbound (remote ip \"localhost:*\"))\n",
            );
        }
        NetworkPolicy::Deny => {}
    }

    sb
}

#[cfg(target_os = "macos")]
fn sandbox_exec_available() -> bool {
    use std::process::{Command, Stdio};
    use std::sync::OnceLock;

    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        if !Path::new(SANDBOX_EXEC_BIN).exists() {
            return false;
        }
        Command::new(SANDBOX_EXEC_BIN)
            .args(["-p", "(version 1)(allow default)", "--", "/usr/bin/true"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

#[cfg(target_os = "macos")]
pub(crate) fn wrap(
    _sys: &dyn crate::sys::Sys,
    cmd: crate::process::ProcessCommand,
    cfg: &SandboxConfig,
    view: &PathView,
) -> Result<crate::process::ProcessCommand, String> {
    if cfg.private_processes {
        return Err("private_processes is not available on macOS".to_owned());
    }
    if !sandbox_exec_available() {
        return Err(
            "macOS /usr/bin/sandbox-exec is unavailable or cannot nest inside an active sandbox"
                .to_owned(),
        );
    }
    let orig_path = cmd
        .resolved_path()
        .map_err(str::to_owned)?
        .to_string_lossy()
        .into_owned();
    let profile = build_sbpl_profile(cfg, view);
    let mut args = Vec::with_capacity(4 + cmd.args().len());
    args.push("-p".to_owned());
    args.push(profile);
    args.push("--".to_owned());
    args.push(orig_path);
    args.extend(cmd.args().iter().cloned());
    Ok(cmd.into_wrapped(PathBuf::from(SANDBOX_EXEC_BIN), "sandbox-exec", args))
}
