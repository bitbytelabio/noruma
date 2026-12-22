//! Linux two-layer OS sandbox:
//! 1. `bwrap` (bubblewrap mount + optional network namespace, zero `unsafe`).
//! 2. Linux Landlock LSM fallback (kernel ≥ 5.13; works inside unprivileged containers without
//!    user namespaces; ABI v4+ also enforces TCP `bind`/`connect` restrictions).

#[cfg(any(target_os = "linux", test))]
use std::collections::HashSet;
#[cfg(any(target_os = "linux", test))]
use std::path::Path;

#[cfg(any(target_os = "linux", test))]
use super::{NetworkPolicy, PathAccess, PathView, SandboxConfig};

/// Builds `bwrap` command-line arguments enforcing `cfg` over `view` for `orig_path` + `orig_args`.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn build_bwrap_args(
    cfg: &SandboxConfig,
    view: &PathView,
    orig_path: &Path,
    orig_args: &[String],
    is_pty: bool,
) -> Vec<String> {
    // The end of the command's launcher ends the sandbox; with a process namespace, all in it.
    let mut args: Vec<String> = vec!["--die-with-parent".into()];
    if cfg.private_processes {
        args.extend(["--unshare-pid".into(), "--unshare-ipc".into()]);
    }
    if !is_pty {
        // `--new-session` creates a fresh session that would detach a PTY's controlling terminal.
        args.push("--new-session".into());
    }
    args.extend(
        [
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
        ]
        .map(str::to_owned),
    );

    // Parents come before children in the rules, so each mount lies on top of the one around it:
    // an empty file system hides a directory, and a bind shows a part of it again.
    let mut masks = Vec::new();
    let mut held = HashSet::new();
    for (path, access) in view.rules() {
        let real = path.to_string_lossy().into_owned();
        if *access != PathAccess::Write && path.exists() {
            // A mount point cannot be renamed. Under the private `/tmp` the next command finds
            // nothing of this one, and a bind would show the host's directory.
            let private = |p: &Path| view.rule_of(p) == Some(Path::new("/tmp"));
            let mut around: Vec<&Path> = view.around(path).filter(|p| !private(p)).collect();
            around.reverse();
            for dir in around {
                if held.insert(dir) {
                    let dir = dir.to_string_lossy().into_owned();
                    args.extend(["--bind".into(), dir.clone(), dir]);
                }
            }
        }
        match access {
            // The private `/tmp` above stands in for the host's.
            PathAccess::Write if path == Path::new("/tmp") => {}
            // Nothing to show, or already out of sight with its parent.
            _ if !path.exists() => {}
            PathAccess::Hidden
                if path
                    .parent()
                    .is_some_and(|p| view.access(p) == PathAccess::Hidden) => {}
            PathAccess::Hidden if path.is_dir() => {
                args.extend(["--tmpfs".into(), real.clone()]);
                // Beside a shown part a write would seem to last; elsewhere a program may keep
                // its scratch files, which end with the command.
                let mut inside = view.rules().iter();
                if inside.any(|(p, a)| *a != PathAccess::Hidden && p.starts_with(path)) {
                    masks.push(real);
                }
            }
            PathAccess::Hidden => args.extend(["--ro-bind".into(), "/dev/null".into(), real]),
            PathAccess::Read => args.extend(["--ro-bind".into(), real.clone(), real]),
            PathAccess::Write => args.extend(["--bind".into(), real.clone(), real]),
        }
    }
    // Last, since the mount points of the shown parts are made in the masks.
    for mask in masks {
        args.extend(["--remount-ro".into(), mask]);
    }

    match cfg.network {
        NetworkPolicy::Deny | NetworkPolicy::LocalhostOnly => {
            args.push("--unshare-net".into());
        }
        NetworkPolicy::Allow => {}
    }

    let dir = view.resolve(Path::new("."));
    if let Some(dir) = dir.ok().filter(|d| d.exists()) {
        args.extend(["--chdir".into(), dir.to_string_lossy().into_owned()]);
    }

    args.push("--".into());
    args.push(orig_path.to_string_lossy().into_owned());
    args.extend(orig_args.iter().cloned());
    args
}

#[cfg(target_os = "linux")]
pub(crate) use linux_impl::{LandlockGuard, wrap};

#[cfg(target_os = "linux")]
mod linux_impl {
    use std::ffi::CString;
    use std::fs;
    use std::io;
    use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::process::CommandExt as _;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::OnceLock;

    use super::build_bwrap_args;
    use crate::process::ProcessCommand;
    use crate::sandbox::{LinuxBackend, NetworkPolicy, PathAccess, PathView, SandboxConfig};
    use crate::sys::{self, Sys};

    // Linux Landlock UAPI constants (stable across x86_64, aarch64, riscv64).
    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
    const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

    const FS_EXECUTE: u64 = 1 << 0;
    const FS_WRITE_FILE: u64 = 1 << 1;
    const FS_READ_FILE: u64 = 1 << 2;
    const FS_READ_DIR: u64 = 1 << 3;
    const FS_REMOVE_DIR: u64 = 1 << 4;
    const FS_REMOVE_FILE: u64 = 1 << 5;
    const FS_MAKE_CHAR: u64 = 1 << 6;
    const FS_MAKE_DIR: u64 = 1 << 7;
    const FS_MAKE_REG: u64 = 1 << 8;
    const FS_MAKE_SOCK: u64 = 1 << 9;
    const FS_MAKE_FIFO: u64 = 1 << 10;
    const FS_MAKE_BLOCK: u64 = 1 << 11;
    const FS_MAKE_SYM: u64 = 1 << 12;
    const FS_REFER: u64 = 1 << 13; // ABI v2
    const FS_TRUNCATE: u64 = 1 << 14; // ABI v3

    const NET_BIND_TCP: u64 = 1 << 0; // ABI v4
    const NET_CONNECT_TCP: u64 = 1 << 1; // ABI v4

    const FS_FILE_VALID_MASK: u64 = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE;

    #[repr(C)]
    struct LandlockRulesetAttr {
        handled_access_fs: u64,
        handled_access_net: u64,
    }

    #[repr(C, packed)]
    struct LandlockPathBeneathAttr {
        allowed_access: u64,
        parent_fd: i32,
    }

    /// Holds an open Landlock ruleset fd (`O_CLOEXEC`) created in the parent before `fork`.
    pub(crate) struct LandlockGuard {
        ruleset_fd: OwnedFd,
    }

    impl LandlockGuard {
        /// Attaches an async-signal-safe `pre_exec` hook enforcing the prepared Landlock ruleset.
        pub(crate) fn attach_pre_exec(&self, c: &mut Command) {
            let fd = self.ruleset_fd.as_raw_fd();
            #[expect(
                unsafe_code,
                reason = "CommandExt::pre_exec is required on Linux to apply Landlock in the child before exec"
            )]
            // SAFETY: The closure runs between fork and exec and invokes only raw async-signal-safe
            // kernel syscalls (`prctl` + `landlock_restrict_self`) on `fd`, which stays open until
            // `LandlockGuard` drops after `Command::spawn` returns.
            unsafe {
                c.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    let rc = libc::syscall(
                        libc::SYS_landlock_restrict_self,
                        libc::c_long::from(fd),
                        libc::c_long::from(0i32),
                    );
                    if rc != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
    }

    fn bwrap_available(sys: &dyn Sys) -> Option<PathBuf> {
        static PROBED: OnceLock<Option<PathBuf>> = OnceLock::new();
        PROBED
            .get_or_init(|| {
                let path = sys::look_path(sys, "bwrap").ok()?;
                let true_bin =
                    sys::look_path(sys, "true").unwrap_or_else(|_| PathBuf::from("/bin/true"));
                let ok = Command::new(&path)
                    .arg("--ro-bind")
                    .arg("/")
                    .arg("/")
                    .arg("--")
                    .arg(&true_bin)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success());
                ok.then_some(path)
            })
            .clone()
    }

    fn landlock_abi_version() -> Option<u32> {
        static ABI: OnceLock<Option<u32>> = OnceLock::new();
        *ABI.get_or_init(|| {
            #[expect(
                unsafe_code,
                reason = "querying Linux Landlock ABI version requires the landlock_create_ruleset syscall"
            )]
            // SAFETY: Passing NULL attr with size 0 and LANDLOCK_CREATE_RULESET_VERSION queries
            // the supported ABI version without touching any memory.
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_landlock_create_ruleset,
                    std::ptr::null::<libc::c_void>(),
                    0usize,
                    LANDLOCK_CREATE_RULESET_VERSION,
                )
            };
            if rc > 0 {
                u32::try_from(rc).ok()
            } else {
                None
            }
        })
    }

    fn open_path_fd(path: &Path) -> io::Result<OwnedFd> {
        let cstr = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))?;
        #[expect(
            unsafe_code,
            reason = "Landlock rules require opening target paths with O_PATH | O_CLOEXEC"
        )]
        // SAFETY: `cstr` is a valid NUL-terminated path and the returned fd is checked for < 0
        // before wrapping in `OwnedFd`.
        let raw = unsafe { libc::open(cstr.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) };
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        #[expect(
            unsafe_code,
            reason = "wrapping a freshly opened non-negative file descriptor in OwnedFd"
        )]
        // SAFETY: `raw` is a newly opened owned file descriptor from `libc::open`.
        Ok(unsafe { OwnedFd::from_raw_fd(raw) })
    }

    fn add_path_rule(ruleset: &OwnedFd, path: &Path, access: u64) -> io::Result<()> {
        let meta = match fs::metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        let effective = if meta.is_dir() {
            access
        } else {
            access & FS_FILE_VALID_MASK
        };
        if effective == 0 {
            return Ok(());
        }
        let parent = match open_path_fd(path) {
            Ok(fd) => fd,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        let attr = LandlockPathBeneathAttr {
            allowed_access: effective,
            parent_fd: parent.as_raw_fd(),
        };
        #[expect(
            unsafe_code,
            reason = "registering a Landlock path rule requires the landlock_add_rule syscall"
        )]
        // SAFETY: `ruleset` and `parent` are valid open fds and `attr` is a properly packed
        // `landlock_path_beneath_attr` struct living for the duration of the syscall.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_landlock_add_rule,
                libc::c_long::from(ruleset.as_raw_fd()),
                libc::c_long::from(LANDLOCK_RULE_PATH_BENEATH),
                (&raw const attr).cast::<libc::c_void>(),
                libc::c_long::from(0i32),
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Grants `access` below every path the view gives at least `want`, and nowhere else.
    ///
    /// Landlock rights are inherited downwards and cannot be taken back below, so a directory
    /// with something lower inside gets its children granted one by one, and nothing itself.
    fn grant(ruleset: &OwnedFd, view: &PathView, want: PathAccess, access: u64) -> io::Result<()> {
        let has = |p: &Path| view.access(p) >= want;
        let root = Path::new("/");
        let starts = std::iter::once(root).chain(
            view.rules()
                .iter()
                .map(|(p, _)| p.as_path())
                .filter(|p| p.parent().is_some_and(|up| !has(up))),
        );
        for start in starts.filter(|p| has(p)) {
            grant_below(ruleset, view, start, &has, access)?;
        }
        Ok(())
    }

    fn grant_below(
        ruleset: &OwnedFd,
        view: &PathView,
        dir: &Path,
        has: &dyn Fn(&Path) -> bool,
        access: u64,
    ) -> io::Result<()> {
        let carved = view
            .rules()
            .iter()
            .any(|(p, _)| p != dir && p.starts_with(dir) && !has(p));
        if !carved {
            return add_path_rule(ruleset, dir, access);
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return Ok(());
        };
        for entry in entries.flatten() {
            // A symlink grants nothing: its target is reached on its own path, if at all.
            if entry.file_type().map_or(true, |t| t.is_symlink()) {
                continue;
            }
            let child = entry.path();
            if !has(&child) {
                continue;
            }
            // An entry this process cannot open is none the command could.
            if let Err(e) = grant_below(ruleset, view, &child, has, access)
                && e.kind() != io::ErrorKind::PermissionDenied
            {
                return Err(e);
            }
        }
        Ok(())
    }

    fn build_landlock(cfg: &SandboxConfig, view: &PathView) -> Result<LandlockGuard, String> {
        let abi = landlock_abi_version().ok_or_else(|| {
            "Linux kernel does not support Landlock LSM (requires ≥ 5.13)".to_owned()
        })?;
        if cfg.strict_network && cfg.network != NetworkPolicy::Allow {
            return Err(
                "strict_network requires bwrap (--unshare-net); Landlock cannot block UDP/ICMP"
                    .to_owned(),
            );
        }

        let ro_access = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR;
        let mut rw_extra = FS_WRITE_FILE
            | FS_REMOVE_DIR
            | FS_REMOVE_FILE
            | FS_MAKE_CHAR
            | FS_MAKE_DIR
            | FS_MAKE_REG
            | FS_MAKE_SOCK
            | FS_MAKE_FIFO
            | FS_MAKE_BLOCK
            | FS_MAKE_SYM;
        if abi >= 2 {
            rw_extra |= FS_REFER;
        }
        if abi >= 3 {
            rw_extra |= FS_TRUNCATE;
        }
        let all_fs = ro_access | rw_extra;
        let handled_net = if abi >= 4 && cfg.network == NetworkPolicy::Deny {
            NET_BIND_TCP | NET_CONNECT_TCP
        } else {
            0
        };

        let attr = LandlockRulesetAttr {
            handled_access_fs: all_fs,
            handled_access_net: handled_net,
        };
        let attr_size = if abi >= 4 {
            std::mem::size_of::<LandlockRulesetAttr>()
        } else {
            std::mem::size_of::<u64>()
        };
        #[expect(
            unsafe_code,
            reason = "creating a Linux Landlock ruleset requires the landlock_create_ruleset syscall"
        )]
        // SAFETY: `attr` is initialized and `attr_size` matches the kernel ABI struct prefix size.
        let raw_fd = unsafe {
            libc::syscall(
                libc::SYS_landlock_create_ruleset,
                (&raw const attr).cast::<libc::c_void>(),
                attr_size,
                0u32,
            )
        };
        if raw_fd < 0 {
            return Err(format!(
                "landlock_create_ruleset failed: {}",
                io::Error::last_os_error()
            ));
        }
        let fd_i32 = i32::try_from(raw_fd)
            .map_err(|_| "landlock_create_ruleset returned out-of-range fd".to_owned())?;
        #[expect(
            unsafe_code,
            reason = "wrapping a freshly created Landlock ruleset fd in OwnedFd"
        )]
        // SAFETY: `fd_i32` is a freshly created owned ruleset descriptor (kernel sets O_CLOEXEC).
        let ruleset = unsafe { OwnedFd::from_raw_fd(fd_i32) };

        grant(&ruleset, view, PathAccess::Read, ro_access)
            .map_err(|e| format!("landlock read rules failed: {e}"))?;
        grant(&ruleset, view, PathAccess::Write, all_fs)
            .map_err(|e| format!("landlock write rules failed: {e}"))?;
        for device in ["/dev/null", "/dev/zero", "/dev/tty", "/dev/pts"] {
            add_path_rule(&ruleset, Path::new(device), all_fs)
                .map_err(|e| format!("landlock write rule for {device}: {e}"))?;
        }

        Ok(LandlockGuard {
            ruleset_fd: ruleset,
        })
    }

    pub(crate) fn wrap(
        sys: &dyn Sys,
        cmd: ProcessCommand,
        cfg: &SandboxConfig,
        view: &PathView,
        is_pty: bool,
    ) -> Result<(ProcessCommand, Option<LandlockGuard>), String> {
        let try_bwrap = matches!(cfg.linux_backend, LinuxBackend::Auto | LinuxBackend::Bwrap);
        if try_bwrap && let Some(bwrap_bin) = bwrap_available(sys) {
            let orig_path = cmd.resolved_path().map_err(str::to_owned)?;
            let args = build_bwrap_args(cfg, view, orig_path, cmd.args(), is_pty);
            return Ok((cmd.into_wrapped(bwrap_bin, "bwrap", args), None));
        }
        if cfg.linux_backend == LinuxBackend::Bwrap {
            return Err(
                "bwrap is not installed or unprivileged user namespaces are disabled".into(),
            );
        }
        if cfg.private_processes {
            return Err("private_processes requires bwrap (--unshare-pid)".into());
        }
        let guard = build_landlock(cfg, view)?;
        Ok((cmd, Some(guard)))
    }
}
