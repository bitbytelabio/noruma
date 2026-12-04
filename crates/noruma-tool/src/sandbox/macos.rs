//! macOS Seatbelt (`/usr/bin/sandbox-exec`) SBPL profile generation and process wrapping.

#[cfg(any(target_os = "macos", test))]
use std::collections::BTreeSet;
#[cfg(any(target_os = "macos", test))]
use std::fmt::Write as _;
#[cfg(any(target_os = "macos", test))]
use std::path::{Path, PathBuf};

#[cfg(any(target_os = "macos", test))]
use super::{NetworkPolicy, SandboxConfig, SandboxRoots};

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

/// Expands a path into itself plus its canonicalized form (so macOS symlinks like `/tmp` ->
/// `/private/tmp` and `/var` -> `/private/var` are both covered).
#[cfg(any(target_os = "macos", test))]
fn path_variants(path: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let raw = path.to_string_lossy().into_owned();
    if !raw.is_empty() {
        out.push(raw);
    }
    if let Ok(canon) = std::fs::canonicalize(path) {
        let s = canon.to_string_lossy().into_owned();
        if !s.is_empty() && !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

/// Generates an Apple Seatbelt (SBPL v1) profile enforcing `cfg` over `roots`.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn build_sbpl_profile(cfg: &SandboxConfig, roots: &SandboxRoots) -> String {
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

    // SBPL evaluates rules with last-match precedence; place deny-read overrides after
    // `(allow file-read*)`.
    let mut denied: BTreeSet<String> = BTreeSet::new();
    for p in &roots.deny_read_paths {
        for v in path_variants(p) {
            denied.insert(v);
        }
    }
    for p in &denied {
        let _ = writeln!(sb, "(deny file-read* (subpath \"{}\"))", escape_sbpl(p));
    }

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

    // Writable roots: temp dirs plus workspace/extra writable paths (in WorkspaceWrite mode).
    let mut writable: BTreeSet<String> = BTreeSet::new();
    for base in [
        PathBuf::from("/tmp"),
        PathBuf::from("/private/tmp"),
        roots.temp_dir.clone(),
    ] {
        for v in path_variants(&base) {
            writable.insert(v);
        }
    }
    for p in &roots.writable_paths {
        for v in path_variants(p) {
            writable.insert(v);
        }
    }
    for p in &writable {
        let _ = writeln!(sb, "(allow file-write* (subpath \"{}\"))", escape_sbpl(p));
    }

    // Re-deny writes inside `deny_read_paths` if any happen to overlap a writable root.
    for p in &denied {
        let _ = writeln!(sb, "(deny file-write* (subpath \"{}\"))", escape_sbpl(p));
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
    roots: &SandboxRoots,
) -> Result<crate::process::ProcessCommand, String> {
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
    let profile = build_sbpl_profile(cfg, roots);
    let mut args = Vec::with_capacity(4 + cmd.args().len());
    args.push("-p".to_owned());
    args.push(profile);
    args.push("--".to_owned());
    args.push(orig_path);
    args.extend(cmd.args().iter().cloned());
    Ok(cmd.into_wrapped(PathBuf::from(SANDBOX_EXEC_BIN), "sandbox-exec", args))
}
