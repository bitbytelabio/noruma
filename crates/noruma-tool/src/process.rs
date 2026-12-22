//! Subprocess construction (`std::process::Command`), PATH resolution via [`Sys`], process
//! groups, and signal delivery via `rustix`.

use std::collections::HashSet;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use rustix::process::{Pid, Signal, kill_process, kill_process_group};

use super::sys::{self, Sys};

/// Subprocess specification built before spawn.
#[derive(Clone, Debug)]
pub(crate) struct ProcessCommand {
    path: Result<PathBuf, String>,
    arg0: String,
    args: Vec<String>,
    pub dir: Option<PathBuf>,
    pub env: Option<Vec<(String, String)>>,
    /// Names of the variables in `env` that were passed for this command, not inherited.
    pub passed_env: Vec<String>,
    pub setpgid: bool,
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
        passed_env: Vec::new(),
        setpgid: false,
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
    /// while preserving `dir`, `env`, `setpgid`, and `sys_attr`.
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
        if self.setpgid {
            cmd.process_group(0);
        }
        Ok(cmd)
    }

    /// Formats a spawn failure.
    pub(crate) fn spawn_error(&self, e: &std::io::Error) -> String {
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

/// Sends SIGKILL to the process group, falling back to the single process.
pub(crate) fn tree_kill(pid: u32) {
    let Some(p) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
        return;
    };
    if kill_process_group(p, Signal::KILL).is_err() {
        let _ = kill_process(p, Signal::KILL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
