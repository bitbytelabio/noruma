//! OS-level sandboxing for shell subprocesses (`Bash`, `Monitor`, and PTY `shell_open`).
//!
//! - **macOS**: Apple Seatbelt via `/usr/bin/sandbox-exec` (zero `unsafe`).
//! - **Linux**: Two-layer auto-detection — prefers `bwrap` (bubblewrap mount + network namespace,
//!   zero `unsafe`) and falls back to Linux Landlock LSM (kernel ≥ 5.13, works in unprivileged
//!   containers without user namespaces; ABI v4+ also blocks TCP).
//!
//! Defaults to fail-closed ([`SandboxFallback::FailClosed`]) when the OS sandbox is unavailable.

pub(crate) mod linux;
pub(crate) mod macos;

use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::process::{self, ProcessCommand};
use crate::sys::{self, OsSys, Sys};

/// Filesystem isolation level enforced on sandboxed commands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SandboxMode {
    /// No OS sandboxing.
    #[default]
    Off,
    /// Read-only filesystem; writes are restricted to temp directories and standard devices.
    ReadOnly,
    /// Writes allowed inside `working_dir`, temp directories, and [`SandboxConfig::writable_paths`].
    WorkspaceWrite,
}

/// Network access policy inside the sandbox.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum NetworkPolicy {
    /// Block outbound and inbound network access.
    #[default]
    Deny,
    /// Allow loopback (`localhost` / `127.0.0.1` / `::1`) only.
    LocalhostOnly,
    /// Permit full network access (typical for RedTeam Platform runs targeting external hosts).
    Allow,
}

/// Behavior when no OS sandbox backend can run on the current host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SandboxFallback {
    /// Refuse to execute the command (fail-closed, recommended).
    #[default]
    FailClosed,
    /// Execute unsandboxed; the output of a session's first command starts with a warning.
    WarnAndRunUnsandboxed,
}

/// Preferred Linux sandboxing backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LinuxBackend {
    /// Probe `bwrap` first, falling back to Linux Landlock LSM when `bwrap` or user namespaces
    /// are unavailable (e.g. Docker containers).
    #[default]
    Auto,
    /// Require `bwrap` (bubblewrap) only.
    Bwrap,
    /// Use Linux Landlock LSM directly.
    Landlock,
}

/// Configures OS-level sandboxing for `Bash`, `Monitor`, and (optionally) PTY `shell_open`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SandboxConfig {
    /// Filesystem isolation mode (`Off` disables sandboxing).
    pub mode: SandboxMode,
    /// Network policy inside the sandbox.
    pub network: NetworkPolicy,
    /// Extra directories or files writable in [`SandboxMode::WorkspaceWrite`].
    pub writable_paths: Vec<PathBuf>,
    /// Sensitive paths hidden/blocked from reads (e.g. `~/.ssh`, `~/.aws`, `~/.noruma`).
    pub deny_read_paths: Vec<PathBuf>,
    /// Apply this sandbox to interactive PTY sessions opened via `shell_open` (default `true`).
    pub apply_to_pty: bool,
    /// Policy when the OS sandbox backend is unavailable (default [`SandboxFallback::FailClosed`]).
    pub fallback: SandboxFallback,
    /// Backend selection on Linux (default [`LinuxBackend::Auto`]).
    pub linux_backend: LinuxBackend,
    /// When `true` and `network != NetworkPolicy::Allow`, refuse Linux Landlock fallback (which
    /// cannot block UDP/ICMP or network on kernels < 6.7) and require `bwrap`.
    pub strict_network: bool,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            mode: SandboxMode::Off,
            network: NetworkPolicy::Deny,
            writable_paths: Vec::new(),
            deny_read_paths: default_deny_read_paths(),
            apply_to_pty: true,
            fallback: SandboxFallback::FailClosed,
            linux_backend: LinuxBackend::Auto,
            strict_network: false,
        }
    }
}

impl SandboxConfig {
    /// Workspace-write sandbox with network denied and standard credential directories blocked.
    #[must_use]
    pub fn workspace_write() -> Self {
        Self {
            mode: SandboxMode::WorkspaceWrite,
            network: NetworkPolicy::Deny,
            ..Self::default()
        }
    }

    /// RedTeam Platform preset: writes confined to workspace + temp, host credential directories
    /// (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.noruma`) blocked from reads, outbound network allowed
    /// for recon/exploitation tools.
    #[must_use]
    pub fn redteam() -> Self {
        Self {
            mode: SandboxMode::WorkspaceWrite,
            network: NetworkPolicy::Allow,
            ..Self::default()
        }
    }

    /// Strict read-only sandbox with network denied.
    #[must_use]
    pub fn read_only() -> Self {
        Self {
            mode: SandboxMode::ReadOnly,
            network: NetworkPolicy::Deny,
            ..Self::default()
        }
    }

    /// Returns `true` when sandboxing is active (`mode != SandboxMode::Off`).
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        !matches!(self.mode, SandboxMode::Off)
    }

    /// Returns `true` when this config applies to a command with the given `is_pty` flag.
    #[must_use]
    pub const fn applies_to(&self, is_pty: bool) -> bool {
        self.is_enabled() && (!is_pty || self.apply_to_pty)
    }
}

/// Default host credential directories protected from sandboxed reads.
#[must_use]
pub fn default_deny_read_paths() -> Vec<PathBuf> {
    let Some(home) = dirs::home_dir() else {
        return Vec::new();
    };
    vec![
        home.join(".ssh"),
        home.join(".aws"),
        home.join(".gnupg"),
        home.join(".noruma"),
    ]
}

/// Holds a wrapped [`ProcessCommand`] plus any pre-exec kernel hook (Linux Landlock ruleset fd).
///
/// Must stay alive until after `Command::spawn` returns so any kernel ruleset fd remains open.
pub(crate) struct PreparedSandbox {
    pub(crate) cmd: ProcessCommand,
    /// Set when the command runs without the sandbox it was meant to have; a line for its
    /// output.
    pub(crate) warning: Option<String>,
    #[cfg(target_os = "linux")]
    landlock: Option<linux::LandlockGuard>,
}

impl PreparedSandbox {
    pub(crate) fn passthrough(cmd: ProcessCommand) -> Self {
        Self {
            cmd,
            warning: None,
            #[cfg(target_os = "linux")]
            landlock: None,
        }
    }

    /// Builds a ready-to-spawn `std::process::Command` with any pre-exec sandbox hook attached.
    pub(crate) fn prepare(&self, sys: &dyn Sys) -> Result<Command, String> {
        let mut c = self.cmd.prepare(sys)?;
        self.apply_pre_exec(&mut c);
        Ok(c)
    }

    /// Attaches any pre-exec kernel sandbox hook (Linux Landlock) to an already-prepared command.
    pub(crate) fn apply_pre_exec(&self, c: &mut Command) {
        #[cfg(target_os = "linux")]
        if let Some(guard) = &self.landlock {
            guard.attach_pre_exec(c);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = c;
    }
}

/// Resolves the active working directory + temp directory list used by sandbox backends.
pub(crate) fn resolve_sandbox_roots(
    sys: &dyn Sys,
    cfg: &SandboxConfig,
    working_dir: Option<&Path>,
) -> SandboxRoots {
    let wd = working_dir
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .or_else(|| sys.getwd().ok());
    let tmp = sys
        .getenv("TMPDIR")
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let mut writable = Vec::new();
    if cfg.mode == SandboxMode::WorkspaceWrite {
        if let Some(w) = &wd {
            writable.push(w.clone());
        }
        writable.extend(cfg.writable_paths.iter().cloned());
    }
    let deny_read = cfg
        .deny_read_paths
        .iter()
        .map(|p| expand_tilde_path(sys, p))
        .collect();
    SandboxRoots {
        #[cfg(any(target_os = "linux", test))]
        working_dir: wd,
        temp_dir: tmp,
        writable_paths: writable,
        deny_read_paths: deny_read,
    }
}

pub(crate) struct SandboxRoots {
    #[cfg(any(target_os = "linux", test))]
    pub(crate) working_dir: Option<PathBuf>,
    pub(crate) temp_dir: PathBuf,
    pub(crate) writable_paths: Vec<PathBuf>,
    pub(crate) deny_read_paths: Vec<PathBuf>,
}

fn expand_tilde_path(sys: &dyn Sys, path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(rest) = s.strip_prefix("~/")
        && let Some(home) = sys.getenv("HOME").filter(|h| !h.is_empty())
    {
        return PathBuf::from(home).join(rest);
    }
    path.to_path_buf()
}

/// Opaque prepared shell command (sandboxed when configured, with `setpgid` enabled).
///
/// Keep this value alive until after `Command::spawn` returns so any kernel sandbox fd (Linux
/// Landlock) stays open across `fork`/`exec`.
pub struct PreparedShellCommand {
    inner: PreparedSandbox,
}

impl PreparedShellCommand {
    /// Builds a ready-to-spawn `std::process::Command` with process-group isolation and any OS
    /// sandbox pre-exec hook attached.
    pub fn prepare(&self) -> Result<Command, String> {
        self.inner.prepare(&OsSys)
    }
}

/// Prepares `shell -c <command>` with process-group isolation, merged environment, optional
/// working directory, and optional OS-level [`SandboxConfig`].
pub fn prepare_shell_command(
    shell: &str,
    command: &str,
    working_dir: Option<&Path>,
    extra_env: &[(String, String)],
    sandbox: Option<&SandboxConfig>,
) -> Result<PreparedShellCommand, String> {
    let sh = if shell.trim().is_empty() { "sh" } else { shell };
    let mut cmd = process::command(&OsSys, sh, &["-c", command]);
    cmd.setpgid = true;
    if let Some(dir) = working_dir.filter(|p| !p.as_os_str().is_empty()) {
        cmd.dir = Some(dir.to_path_buf());
    }
    if !extra_env.is_empty() {
        let mut env = OsSys.environ();
        if let Some(dir) = &cmd.dir
            && let Ok(pwd) = sys::abs(&OsSys, dir)
        {
            env.push(("PWD".to_owned(), pwd.to_string_lossy().into_owned()));
        }
        env.extend(extra_env.iter().cloned());
        cmd.env = Some(env);
    }
    let inner = wrap_command(&OsSys, cmd, sandbox, working_dir, false)?;
    Ok(PreparedShellCommand { inner })
}

/// Sends `SIGKILL` to the process group rooted at `pid` (falling back to the single process).
pub fn kill_process_group(pid: u32) {
    process::tree_kill(pid);
}

/// Wraps `cmd` in the platform's OS sandbox when `cfg` is active for this invocation.
pub(crate) fn wrap_command(
    sys: &dyn Sys,
    cmd: ProcessCommand,
    cfg: Option<&SandboxConfig>,
    working_dir: Option<&Path>,
    is_pty: bool,
) -> Result<PreparedSandbox, String> {
    let Some(cfg) = cfg.filter(|c| c.applies_to(is_pty)) else {
        return Ok(PreparedSandbox::passthrough(cmd));
    };
    let roots = resolve_sandbox_roots(sys, cfg, working_dir);
    wrap_platform(sys, cmd, cfg, &roots, is_pty)
}

#[cfg(target_os = "macos")]
fn wrap_platform(
    sys: &dyn Sys,
    cmd: ProcessCommand,
    cfg: &SandboxConfig,
    roots: &SandboxRoots,
    is_pty: bool,
) -> Result<PreparedSandbox, String> {
    let _ = is_pty;
    match macos::wrap(sys, cmd.clone(), cfg, roots) {
        Ok(wrapped) => Ok(PreparedSandbox::passthrough(wrapped)),
        Err(reason) => handle_unavailable(cmd, cfg, &reason),
    }
}

#[cfg(target_os = "linux")]
fn wrap_platform(
    sys: &dyn Sys,
    cmd: ProcessCommand,
    cfg: &SandboxConfig,
    roots: &SandboxRoots,
    is_pty: bool,
) -> Result<PreparedSandbox, String> {
    match linux::wrap(sys, cmd.clone(), cfg, roots, is_pty) {
        Ok((wrapped, landlock)) => Ok(PreparedSandbox {
            cmd: wrapped,
            warning: None,
            landlock,
        }),
        Err(reason) => handle_unavailable(cmd, cfg, &reason),
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn wrap_platform(
    _sys: &dyn Sys,
    cmd: ProcessCommand,
    cfg: &SandboxConfig,
    _roots: &SandboxRoots,
    _is_pty: bool,
) -> Result<PreparedSandbox, String> {
    handle_unavailable(cmd, cfg, "OS sandbox is only supported on macOS and Linux")
}

fn handle_unavailable(
    cmd: ProcessCommand,
    cfg: &SandboxConfig,
    reason: &str,
) -> Result<PreparedSandbox, String> {
    match cfg.fallback {
        SandboxFallback::FailClosed => Err(format!("sandbox unavailable (fail-closed): {reason}")),
        SandboxFallback::WarnAndRunUnsandboxed => Ok(PreparedSandbox {
            warning: Some(format!(
                "[warning: no OS sandbox, commands run without it: {reason}]\n"
            )),
            ..PreparedSandbox::passthrough(cmd)
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::process;
    use crate::sys::OsSys;

    #[test]
    fn presets_have_expected_policies() {
        let ws = SandboxConfig::workspace_write();
        assert_eq!(ws.mode, SandboxMode::WorkspaceWrite);
        assert_eq!(ws.network, NetworkPolicy::Deny);
        assert!(ws.apply_to_pty);
        assert_eq!(ws.fallback, SandboxFallback::FailClosed);

        let rt = SandboxConfig::redteam();
        assert_eq!(rt.mode, SandboxMode::WorkspaceWrite);
        assert_eq!(rt.network, NetworkPolicy::Allow);
        assert!(!rt.deny_read_paths.is_empty());

        let ro = SandboxConfig::read_only();
        assert_eq!(ro.mode, SandboxMode::ReadOnly);
        assert_eq!(ro.network, NetworkPolicy::Deny);
    }

    #[test]
    fn off_and_pty_opt_out_pass_through() {
        let off = SandboxConfig::default();
        assert!(!off.is_enabled());
        let cmd = process::command(&OsSys, "bash", &["-c", "echo hi"]);
        let prep = wrap_command(&OsSys, cmd, Some(&off), None, false).unwrap();
        assert_eq!(prep.cmd.arg0(), "bash");

        let mut no_pty = SandboxConfig::workspace_write();
        no_pty.apply_to_pty = false;
        assert!(no_pty.applies_to(false));
        assert!(!no_pty.applies_to(true));
        let cmd = process::command(&OsSys, "bash", &["-c", "echo hi"]);
        let prep = wrap_command(&OsSys, cmd, Some(&no_pty), None, true).unwrap();
        assert_eq!(prep.cmd.arg0(), "bash");
    }

    #[test]
    fn sbpl_profile_covers_modes_network_and_escaping() {
        let roots = SandboxRoots {
            working_dir: Some(PathBuf::from("/tmp/work \"dir\"")),
            temp_dir: PathBuf::from("/tmp"),
            writable_paths: vec![
                PathBuf::from("/tmp/work \"dir\""),
                PathBuf::from("/var/out"),
            ],
            deny_read_paths: vec![PathBuf::from("/Users/alice/.ssh")],
        };
        let profile = macos::build_sbpl_profile(&SandboxConfig::workspace_write(), &roots);
        assert!(profile.contains("(version 1)"));
        assert!(profile.contains("(deny default)"));
        assert!(profile.contains("(allow file-read*)"));
        assert!(profile.contains("(deny file-read* (subpath \"/Users/alice/.ssh\"))"));
        assert!(profile.contains("/tmp/work \\\"dir\\\""));
        assert!(!profile.contains("(allow network*)"));

        let rt = macos::build_sbpl_profile(&SandboxConfig::redteam(), &roots);
        assert!(rt.contains("(allow network*)"));

        let mut local = SandboxConfig::workspace_write();
        local.network = NetworkPolicy::LocalhostOnly;
        let lp = macos::build_sbpl_profile(&local, &roots);
        assert!(lp.contains("localhost:*"));
        assert!(!lp.contains("(allow network*)"));

        let ro_roots = SandboxRoots {
            working_dir: Some(PathBuf::from("/tmp/work")),
            temp_dir: PathBuf::from("/tmp"),
            writable_paths: Vec::new(),
            deny_read_paths: Vec::new(),
        };
        let ro = macos::build_sbpl_profile(&SandboxConfig::read_only(), &ro_roots);
        assert!(!ro.contains("(subpath \"/tmp/work\")"));
    }

    #[test]
    fn bwrap_args_cover_modes_and_network() {
        let dir = std::env::temp_dir().join(format!("noruma-bwrap-args-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let dir = std::fs::canonicalize(&dir).unwrap_or(dir);
        let secret = dir.join("secret");
        let _ = std::fs::create_dir_all(&secret);
        let secret = std::fs::canonicalize(&secret).unwrap_or(secret);

        let roots = SandboxRoots {
            working_dir: Some(dir.clone()),
            temp_dir: std::env::temp_dir(),
            writable_paths: vec![dir.clone()],
            deny_read_paths: vec![secret.clone()],
        };
        let args = linux::build_bwrap_args(
            &SandboxConfig::workspace_write(),
            &roots,
            Path::new("/bin/bash"),
            &["-c".into(), "id".into()],
        );
        assert!(args.iter().any(|a| a == "--unshare-net"));
        assert!(args.iter().any(|a| a == "--ro-bind"));
        let bind_idx = args
            .windows(3)
            .position(|w| w[0] == "--bind" && w[1] == dir.to_string_lossy())
            .expect("working dir bound");
        let deny_idx = args
            .windows(2)
            .position(|w| w[0] == "--tmpfs" && w[1] == secret.to_string_lossy())
            .expect("secret dir masked with tmpfs");
        assert!(
            deny_idx > bind_idx,
            "deny masks must come after writable binds"
        );

        let args = linux::build_bwrap_args(
            &SandboxConfig::redteam(),
            &roots,
            Path::new("/bin/bash"),
            &["-c".into(), "id".into()],
        );
        assert!(!args.iter().any(|a| a == "--unshare-net"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
