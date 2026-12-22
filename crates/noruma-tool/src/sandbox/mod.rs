//! OS-level sandboxing for shell subprocesses (`Bash`, `Monitor`, and PTY `shell_open`).
//!
//! - **macOS**: Apple Seatbelt via `/usr/bin/sandbox-exec` (zero `unsafe`).
//! - **Linux**: Two-layer auto-detection — prefers `bwrap` (bubblewrap mount + network namespace,
//!   zero `unsafe`) and falls back to Linux Landlock LSM (kernel ≥ 5.13, works in unprivileged
//!   containers without user namespaces; ABI v4+ also blocks TCP).
//!
//! Defaults to fail-closed ([`SandboxFallback::FailClosed`]) when the OS sandbox is unavailable.
//!
//! The same [`PathView`] of the file system also binds the tools that run in the host process
//! (`Read`, `Write`, the edit tools, `Glob`, `Grep`, `AstGrep`, `AstEdit`, `Find`): they resolve
//! symlinks, check the view and refuse before they touch a file, whatever the OS backend is.
//! `Eval` and `Debug` start processes of their own and refuse to run under a sandbox unless the
//! host gives them a `launcher` that confines them.
//!
//! What the backends cannot do alike:
//! - `bwrap` gives every command an empty private `/tmp`; the file tools see the host's. Hide
//!   `/tmp` with a rule and set `TMPDIR` to a writable place to have one view everywhere.
//! - Landlock and Seatbelt refuse to list a directory with a hidden one below it, and to create
//!   files directly in it; `bwrap` and the file tools list what is visible.
//! - No backend stops a command from talking to a Unix socket it can see (a D-Bus session or a
//!   container daemon would start programs outside the sandbox). Hide `/run`; only `bwrap` then
//!   makes the sockets unreachable, Landlock does not check them.
//! - `bwrap` mounts the writable directories around a stricter path, so that they cannot be renamed;
//!   `mv` across them copies, and a hard link across them fails.
//! - A path hidden before it exists is hidden in a running `bwrap` command only when its parent
//!   is hidden, too.
//! - Another name of a file (a hard link made outside the sandbox) is a path of its own.

pub(crate) mod linux;
pub(crate) mod macos;
mod view;

use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

pub(crate) use view::FileAccess;
pub use view::{PathAccess, PathRule, PathView};

use crate::process::{self, ProcessCommand};
use crate::sys::{self, OsSys, Sys};
use crate::tool::ToolContext;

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
    /// Emit a warning and execute unsandboxed.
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

/// Confines a session: OS-level sandboxing for `Bash`, `Monitor`, and (optionally) PTY
/// `shell_open`, and the same view of the file system for the tools that touch files in the host
/// process (see [`PathView`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SandboxConfig {
    /// Filesystem isolation mode (`Off` disables sandboxing).
    pub mode: SandboxMode,
    /// Network policy inside the sandbox.
    pub network: NetworkPolicy,
    /// Extra directories or files writable in [`SandboxMode::WorkspaceWrite`].
    pub writable_paths: Vec<PathBuf>,
    /// Sensitive paths hidden/blocked from reads (e.g. `~/.ssh`, `~/.aws`, `~/.noruma`), with
    /// everything below them, now and later.
    pub deny_read_paths: Vec<PathBuf>,
    /// Exceptions by path; the rule for the deepest path wins, so a directory below a hidden one
    /// can be shown (and one below that hidden again), or a part of the working directory made
    /// read-only. `Write` counts as `Read` in [`SandboxMode::ReadOnly`]. Of two rules for one path
    /// the stricter counts, `deny_read_paths` included.
    pub path_rules: Vec<PathRule>,
    /// Variables of the host's environment a sandboxed command keeps (`None` = all). Variables
    /// the host passes for commands (`ToolContext::env`) stay. Use it to keep API keys away from
    /// the shell; `PATH` and `HOME` must be listed to be kept.
    pub keep_env: Option<Vec<String>>,
    /// Apply this sandbox to interactive PTY sessions opened via `shell_open` (default `true`).
    pub apply_to_pty: bool,
    /// Policy when the OS sandbox backend is unavailable (default [`SandboxFallback::FailClosed`]).
    pub fallback: SandboxFallback,
    /// Backend selection on Linux (default [`LinuxBackend::Auto`]).
    pub linux_backend: LinuxBackend,
    /// When `true` and `network != NetworkPolicy::Allow`, refuse Linux Landlock fallback (which
    /// cannot block UDP/ICMP or network on kernels < 6.7) and require `bwrap`.
    pub strict_network: bool,
    /// Gives every command processes of its own: it sees and signals no other process, and
    /// whatever it leaves running ends with it, background children included. Requires `bwrap`;
    /// other backends refuse to run (default `false`).
    pub private_processes: bool,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            mode: SandboxMode::Off,
            network: NetworkPolicy::Deny,
            writable_paths: Vec::new(),
            deny_read_paths: default_deny_read_paths(),
            path_rules: Vec::new(),
            keep_env: None,
            apply_to_pty: true,
            fallback: SandboxFallback::FailClosed,
            linux_backend: LinuxBackend::Auto,
            strict_network: false,
            private_processes: false,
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

    /// The view of the file system this config gives a session working in `working_dir`
    /// (default: the process's directory). Sandboxing being off, it still tells what the rules say.
    ///
    /// # Errors
    /// When the path of a rule cannot be resolved.
    pub fn view(&self, working_dir: Option<&Path>) -> std::io::Result<PathView> {
        PathView::new(&OsSys, self, working_dir)
    }
}

/// Whether the session behind `tc` runs under a sandbox. Tools whose processes the sandbox does
/// not reach have to refuse then.
#[must_use]
pub fn sandboxed(tc: Option<&ToolContext>) -> bool {
    tc.and_then(|tc| tc.sandbox.as_ref())
        .is_some_and(SandboxConfig::is_enabled)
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
    #[cfg(target_os = "linux")]
    landlock: Option<linux::LandlockGuard>,
}

impl PreparedSandbox {
    pub(crate) fn passthrough(cmd: ProcessCommand) -> Self {
        Self {
            cmd,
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

/// The host's temp directory.
fn temp_dir(sys: &dyn Sys) -> PathBuf {
    sys.getenv("TMPDIR")
        .filter(|s| !s.trim().is_empty())
        .map_or_else(std::env::temp_dir, PathBuf::from)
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
    let mut env = OsSys.environ();
    if let Some(dir) = &cmd.dir
        && let Ok(pwd) = sys::abs(&OsSys, dir)
    {
        env.push(("PWD".to_owned(), pwd.to_string_lossy().into_owned()));
    }
    env.extend(extra_env.iter().cloned());
    cmd.passed_env = extra_env.iter().map(|(name, _)| name.clone()).collect();
    cmd.env = Some(env);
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
    let view = PathView::new(sys, cfg, working_dir)
        .map_err(|e| format!("sandbox view cannot be resolved (fail-closed): {e}"))?;
    let mut cmd = cmd;
    if let Some(keep) = &cfg.keep_env {
        let host = sys.environ();
        let passed = &cmd.passed_env;
        let env = cmd.env.get_or_insert_with(|| host.clone());
        // By name, too: a variable passed for the command may have the host's own value.
        env.retain(|var| keep.contains(&var.0) || passed.contains(&var.0) || !host.contains(var));
    }
    wrap_platform(sys, cmd, cfg, &view, is_pty)
}

#[cfg(target_os = "macos")]
fn wrap_platform(
    sys: &dyn Sys,
    cmd: ProcessCommand,
    cfg: &SandboxConfig,
    view: &PathView,
    is_pty: bool,
) -> Result<PreparedSandbox, String> {
    let _ = is_pty;
    match macos::wrap(sys, cmd.clone(), cfg, view) {
        Ok(wrapped) => Ok(PreparedSandbox::passthrough(wrapped)),
        Err(reason) => handle_unavailable(cmd, cfg, &reason),
    }
}

#[cfg(target_os = "linux")]
fn wrap_platform(
    sys: &dyn Sys,
    cmd: ProcessCommand,
    cfg: &SandboxConfig,
    view: &PathView,
    is_pty: bool,
) -> Result<PreparedSandbox, String> {
    match linux::wrap(sys, cmd.clone(), cfg, view, is_pty) {
        Ok((wrapped, landlock)) => Ok(PreparedSandbox {
            cmd: wrapped,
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
    _view: &PathView,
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
        SandboxFallback::WarnAndRunUnsandboxed => Ok(PreparedSandbox::passthrough(cmd)),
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

    fn view(cfg: &SandboxConfig, dir: &Path) -> PathView {
        PathView::new(&OsSys, cfg, Some(dir)).expect("view")
    }

    #[test]
    fn keep_env_drops_what_the_host_did_not_pass_itself() {
        struct Env;
        impl Sys for Env {
            fn getenv(&self, _: &str) -> Option<String> {
                None
            }
            fn getwd(&self) -> std::io::Result<PathBuf> {
                OsSys.getwd()
            }
            fn environ(&self) -> Vec<(String, String)> {
                vec![
                    ("PATH".into(), "/bin".into()),
                    ("API_KEY".into(), "secret".into()),
                    ("OFFLINE".into(), "1".into()),
                ]
            }
        }
        let cfg = SandboxConfig {
            keep_env: Some(vec!["PATH".into()]),
            fallback: SandboxFallback::WarnAndRunUnsandboxed,
            ..SandboxConfig::workspace_write()
        };
        let mut cmd = process::command(&OsSys, "bash", &["-c", "env"]);
        let mut env = Env.environ();
        env.push(("GIVEN".into(), "x".into()));
        cmd.env = Some(env);
        cmd.passed_env = vec!["OFFLINE".into()];
        let kept = wrap_command(&Env, cmd, Some(&cfg), None, false)
            .expect("wrap")
            .cmd
            .env
            .expect("env");
        let names: Vec<&str> = kept.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(names, ["PATH", "OFFLINE", "GIVEN"]);
    }

    #[test]
    fn sbpl_profile_covers_modes_network_rules_and_escaping() {
        let work = Path::new("/opt/work \"dir\"");
        let mut ws = SandboxConfig {
            writable_paths: vec![PathBuf::from("/opt/out")],
            deny_read_paths: vec![PathBuf::from("/Users/alice/data")],
            path_rules: vec![
                PathRule::read("/Users/alice/data/lab"),
                PathRule::write("/Users/alice/data/lab/out"),
            ],
            ..SandboxConfig::workspace_write()
        };
        let profile = macos::build_sbpl_profile(&ws, &view(&ws, work));
        assert!(profile.contains("(version 1)"));
        assert!(profile.contains("(deny default)"));
        assert!(profile.contains("(allow file-read*)"));
        assert!(profile.contains("(allow file-write* (subpath \"/opt/work \\\"dir\\\"\"))"));
        assert!(!profile.contains("(allow network*)"));
        // The last matching rule wins, so a deeper path has to come later.
        let at = |line: &str| {
            profile
                .find(line)
                .unwrap_or_else(|| panic!("{line}\n{profile}"))
        };
        let hidden = at("(deny file-read* file-write* (subpath \"/Users/alice/data\"))");
        let way = at("(allow file-read-metadata (literal \"/Users/alice/data\"))");
        let shown = at("(allow file-read* (subpath \"/Users/alice/data/lab\"))");
        let fixed = at("(deny file-write* (subpath \"/Users/alice/data/lab\"))");
        let written = at("(allow file-write* (subpath \"/Users/alice/data/lab/out\"))");
        assert!(hidden < way && way < shown && shown < fixed && fixed < written);

        ws.network = NetworkPolicy::Allow;
        assert!(macos::build_sbpl_profile(&ws, &view(&ws, work)).contains("(allow network*)"));
        ws.network = NetworkPolicy::LocalhostOnly;
        let lp = macos::build_sbpl_profile(&ws, &view(&ws, work));
        assert!(lp.contains("localhost:*"));
        assert!(!lp.contains("(allow network*)"));

        let ro = SandboxConfig::read_only();
        let ro = macos::build_sbpl_profile(&ro, &view(&ro, work));
        assert!(!ro.contains("/opt/work"));
    }

    #[test]
    fn bwrap_args_cover_modes_network_rules_and_pty() {
        let dir = std::env::temp_dir().join(format!("noruma-bwrap-args-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("secret/shown")).expect("fixture");
        std::fs::create_dir_all(dir.join("closed")).expect("fixture");
        std::fs::write(dir.join("token"), "x").expect("fixture");
        let dir = std::fs::canonicalize(&dir).expect("real path");
        let cfg = SandboxConfig {
            deny_read_paths: vec![
                dir.join("secret"),
                dir.join("closed"),
                dir.join("token"),
                dir.join("gone"),
            ],
            path_rules: vec![PathRule::read(dir.join("secret/shown"))],
            ..SandboxConfig::workspace_write()
        };
        let bwrap = |cfg: &SandboxConfig, pty| {
            linux::build_bwrap_args(
                cfg,
                &view(cfg, &dir),
                Path::new("/bin/bash"),
                &["-c".into(), "id".into()],
                pty,
            )
        };
        let args = bwrap(&cfg, false);
        assert!(args.iter().any(|a| a == "--new-session"));
        assert!(args.iter().any(|a| a == "--unshare-net"));
        let at = |want: &[&str]| {
            args.windows(want.len())
                .position(|w| w == want)
                .unwrap_or_else(|| panic!("{want:?} in {args:?}"))
        };
        let path = |rel: &str| dir.join(rel).to_string_lossy().into_owned();
        let (work, secret, shown) = (path(""), path("secret"), path("secret/shown"));
        let work = work.trim_end_matches('/');
        let bound = at(&["--bind", work, work]);
        let masked = at(&["--tmpfs", &secret]);
        let opened = at(&["--ro-bind", &shown, &shown]);
        let sealed = at(&["--remount-ro", &secret]);
        assert!(bound < masked && masked < opened && opened < sealed);
        at(&["--tmpfs", &path("closed")]);
        let seals = args.iter().filter(|a| *a == "--remount-ro").count();
        assert_eq!(seals, 1, "a mask without a shown part stays writable");
        at(&["--ro-bind", "/dev/null", &path("token")]);
        assert!(!args.contains(&path("gone")));
        assert!(!args.iter().any(|a| a == "--unshare-pid"));

        let pty_args = bwrap(&SandboxConfig::redteam(), true);
        assert!(!pty_args.iter().any(|a| a == "--new-session"));
        assert!(!pty_args.iter().any(|a| a == "--unshare-net"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
