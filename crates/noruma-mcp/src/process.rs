//! Subprocess construction for stdio MCP servers.

use std::collections::HashSet;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use noruma_tool::sys::{self, Sys};

use crate::error::{McpError, Result};

#[derive(Clone, Debug)]
pub(crate) struct ProcessCommand {
    path: std::result::Result<PathBuf, String>,
    arg0: String,
    args: Vec<String>,
    pub(crate) env: Option<Vec<(String, String)>>,
}

pub(crate) fn command(sys: &dyn Sys, name: &str, args: &[String]) -> ProcessCommand {
    let path = if name.is_empty() {
        Ok(PathBuf::new())
    } else if !name.contains('/') {
        sys::look_path(sys, name).map_err(|e| e.to_string())
    } else {
        Ok(PathBuf::from(name))
    };
    ProcessCommand {
        path,
        arg0: name.to_owned(),
        args: args.to_vec(),
        env: None,
    }
}

impl ProcessCommand {
    fn path(&self) -> &Path {
        match &self.path {
            Ok(p) => p.as_path(),
            Err(_) => Path::new(&self.arg0),
        }
    }

    pub(crate) fn prepare(&self, sys: &dyn Sys) -> Result<Command> {
        let path = self.path.clone().map_err(McpError::Process)?;
        if path.as_os_str().is_empty() {
            return Err(McpError::Process("exec: no command".to_owned()));
        }
        let env = self.environ(sys)?;
        if self.args.iter().any(|a| a.contains('\0'))
            || self.arg0.contains('\0')
            || path.to_string_lossy().contains('\0')
        {
            return Err(McpError::Process(sys::path_error_text(
                "fork/exec",
                &path,
                "invalid argument",
            )));
        }
        let mut cmd = Command::new(&path);
        cmd.arg0(&self.arg0);
        cmd.args(&self.args);
        cmd.env_clear();
        for (k, v) in &env {
            cmd.env(k, v);
        }
        Ok(cmd)
    }

    pub(crate) fn spawn_error(&self, e: &std::io::Error) -> McpError {
        McpError::Process(sys::path_error("fork/exec", self.path(), e))
    }

    fn environ(&self, sys: &dyn Sys) -> Result<Vec<(String, String)>> {
        let env = match &self.env {
            Some(e) => e.clone(),
            None => sys.environ(),
        };
        let (env, err) = dedup_env(env);
        match err {
            Some(e) => Err(McpError::Process(e)),
            None => Ok(env),
        }
    }
}

fn dedup_env(env: Vec<(String, String)>) -> (Vec<(String, String)>, Option<String>) {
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

    #[test]
    fn bare_names_only_are_looked_up() {
        let sys = sys::OsSys;
        assert_eq!(
            command(&sys, "", &[])
                .prepare(&sys)
                .unwrap_err()
                .to_string(),
            "exec: no command"
        );
        let missing = command(&sys, "noruma-no-such-mcp-server", &[]);
        assert_eq!(
            missing.prepare(&sys).unwrap_err().to_string(),
            "exec: \"noruma-no-such-mcp-server\": executable file not found in $PATH"
        );
        assert_eq!(command(&sys, "/tmp/", &[]).path(), Path::new("/tmp/"));
    }
}
