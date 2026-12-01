//! Ripgrep binary discovery and execution backend for the Grep tool.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;

use super::helpers::capture;
use super::process;
use super::search::{RG_FILE_TYPES, page};
use super::sys::{self, OsSys, Sys};
use super::tool::{ToolContext, ToolResult, text};

static RG_RESOLVED: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Resolved `rg` path, or `None` when the built-in search is used.
pub fn ripgrep_path() -> Option<PathBuf> {
    ripgrep_path_with(&OsSys)
}

/// [`ripgrep_path`] reading switches and `PATH` from `sys`.
pub fn ripgrep_path_with(sys: &dyn Sys) -> Option<PathBuf> {
    if sys
        .getenv("NORMA_DISABLE_RIPGREP")
        .is_some_and(|v| !v.is_empty())
    {
        return None;
    }
    RG_RESOLVED.get_or_init(|| resolve_ripgrep(sys)).clone()
}

/// Eagerly resolves ripgrep.
pub fn ensure_ripgrep() -> Option<PathBuf> {
    ripgrep_path()
}

fn resolve_ripgrep(sys: &dyn Sys) -> Option<PathBuf> {
    if let Ok(p) = sys::look_path(sys, "rg") {
        return Some(p);
    }
    if sys
        .getenv("NORMA_RIPGREP_NO_INSTALL")
        .is_some_and(|v| !v.is_empty())
    {
        return None;
    }
    install_ripgrep_via_npm(sys)
}

fn install_ripgrep_via_npm(sys: &dyn Sys) -> Option<PathBuf> {
    if sys::look_path(sys, "npm").is_err() {
        return None;
    }
    let npm = process::command(sys, "npm", &["install", "-g", "@vscode/ripgrep"]);
    let ok = npm
        .prepare(sys)
        .ok()
        .and_then(|mut c| {
            c.stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .ok()
        })
        .is_some_and(|s| s.success());
    if !ok {
        return None;
    }
    if let Ok(p) = sys::look_path(sys, "rg") {
        return Some(p);
    }
    npm_global_ripgrep(sys)
}

fn npm_global_ripgrep(sys: &dyn Sys) -> Option<PathBuf> {
    let root = process::command(sys, "npm", &["root", "-g"]);
    let out = root
        .prepare(sys)
        .ok()
        .and_then(|mut c| c.stdin(Stdio::null()).stderr(Stdio::null()).output().ok())
        .filter(|o| o.status.success())?;
    let trimmed = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    let p = sys::join(&[
        Path::new(&trimmed),
        Path::new("@vscode"),
        Path::new("ripgrep"),
        Path::new("bin"),
        Path::new("rg"),
    ]);
    match sys::stat(&p) {
        Ok(st) if !st.is_dir => Some(p),
        _ => None,
    }
}

pub(crate) struct RipgrepReq<'a> {
    pub pattern: &'a str,
    pub glob: &'a str,
    pub typ: &'a str,
    pub mode: &'a str,
    pub ignore_case: bool,
    pub multiline: bool,
    pub show_lines: bool,
    pub before: i64,
    pub after: i64,
    pub root: &'a Path,
    pub head_limit: Option<i64>,
    pub offset: i64,
}

pub(crate) fn run_with_ripgrep(
    sys: &dyn Sys,
    rg: &Path,
    r: &RipgrepReq<'_>,
    tc: Option<&ToolContext>,
) -> Option<ToolResult> {
    let mut args: Vec<String> = vec!["--color".into(), "never".into()];
    if r.ignore_case {
        args.push("-i".into());
    }
    if r.multiline {
        args.push("-U".into());
        args.push("--multiline-dotall".into());
    }
    match r.mode {
        "files_with_matches" => args.push("-l".into()),
        "count" => args.push("-c".into()),
        _ => {
            args.push("--no-heading".into());
            if r.show_lines {
                args.push("-n".into());
            }
            if r.before > 0 {
                args.push("-B".into());
                args.push(r.before.to_string());
            }
            if r.after > 0 {
                args.push("-A".into());
                args.push(r.after.to_string());
            }
        }
    }
    if !r.glob.is_empty() {
        args.push("--glob".into());
        args.push(r.glob.to_owned());
    }
    if !r.typ.is_empty() {
        if RG_FILE_TYPES.contains_key(r.typ.to_lowercase().as_str()) {
            args.push("--type".into());
            args.push(r.typ.to_owned());
        } else {
            args.push("--glob".into());
            args.push(format!("*.{}", r.typ));
        }
    }
    let (mut dir, mut target) = (r.root.to_path_buf(), ".".to_owned());
    if let Ok(st) = sys::stat(r.root)
        && !st.is_dir
    {
        dir = r
            .root
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        target = r
            .root
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| r.root.to_string_lossy().into_owned());
    }
    args.push("-e".into());
    args.push(r.pattern.to_owned());
    args.push("--".into());
    args.push(target);

    let rg_name = rg.to_string_lossy();
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut cmd = process::command(sys, &rg_name, &arg_refs);
    cmd.dir = Some(dir);
    let mut c = cmd.prepare(sys).ok()?;
    let out = c.stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
    if !out.status.success() {
        if out.status.code() == Some(1) {
            return Some(text("No matches found"));
        }
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let trimmed = stdout.trim_end_matches('\n');
    if trimmed.is_empty() {
        return Some(text("No matches found"));
    }
    let lines: Vec<String> = trimmed.split('\n').map(str::to_owned).collect();
    Some(text(capture(
        tc,
        &page(&lines, r.head_limit.unwrap_or(250), r.offset),
    )))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::os::unix::fs::PermissionsExt as _;

    use super::*;

    struct TestSys(HashMap<&'static str, String>);

    impl Sys for TestSys {
        fn getenv(&self, key: &str) -> Option<String> {
            self.0.get(key).cloned()
        }
        fn getwd(&self) -> std::io::Result<PathBuf> {
            OsSys.getwd()
        }
        fn environ(&self) -> Vec<(String, String)> {
            self.0
                .iter()
                .map(|(k, v)| ((*k).to_owned(), v.clone()))
                .collect()
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("noruma-rg-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("scratch dir");
        d
    }

    fn script(path: &Path, body: &str) {
        std::fs::create_dir_all(path.parent().expect("parent")).expect("dirs");
        std::fs::write(path, format!("#!/bin/bash\n{body}\n")).expect("script");
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    }

    fn test_sys(path: &Path, extra: &[(&'static str, &str)]) -> TestSys {
        let mut env = HashMap::from([("PATH", path.display().to_string())]);
        for (k, v) in extra {
            env.insert(*k, (*v).to_owned());
        }
        TestSys(env)
    }

    #[test]
    fn disabled_falls_back() {
        let d = scratch("disabled");
        script(&d.join("rg"), "exit 0");
        assert!(ripgrep_path_with(&test_sys(&d, &[("NORMA_DISABLE_RIPGREP", "1")])).is_none());
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn rg_on_path_wins() {
        let d = scratch("onpath");
        script(&d.join("rg"), "exit 0");
        assert_eq!(resolve_ripgrep(&test_sys(&d, &[])), Some(d.join("rg")));
        let e = scratch("notexec");
        std::fs::create_dir_all(e.join("a/rg")).expect("dir");
        std::fs::write(e.join("b"), "").expect("file");
        let path = format!("{}:{}", e.join("a").display(), d.display());
        assert_eq!(
            resolve_ripgrep(&TestSys(HashMap::from([
                ("PATH", path),
                ("NORMA_RIPGREP_NO_INSTALL", "1".into())
            ]))),
            Some(d.join("rg"))
        );
        let _ = (std::fs::remove_dir_all(d), std::fs::remove_dir_all(e));
    }

    #[test]
    fn no_install_and_no_npm_fall_back() {
        let d = scratch("empty");
        assert!(resolve_ripgrep(&test_sys(&d, &[("NORMA_RIPGREP_NO_INSTALL", "1")])).is_none());
        assert!(resolve_ripgrep(&test_sys(&d, &[])).is_none());
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn npm_install_then_global_root() {
        let d = scratch("npmroot");
        let root = d.join("global");
        script(&root.join("@vscode/ripgrep/bin/rg"), "exit 0");
        script(
            &d.join("bin/npm"),
            &format!("[ \"$1\" = root ] && echo '  {}  '\nexit 0", root.display()),
        );
        assert_eq!(
            resolve_ripgrep(&test_sys(&d.join("bin"), &[])),
            Some(root.join("@vscode/ripgrep/bin/rg"))
        );

        let e = scratch("npmpath");
        script(
            &e.join("bin/npm"),
            &format!(
                "[ \"$1\" = install ] && printf '#!/bin/bash\\n' > {0}/rg && /bin/chmod 755 {0}/rg\nexit 0",
                e.join("bin").display()
            ),
        );
        assert_eq!(
            resolve_ripgrep(&test_sys(&e.join("bin"), &[])),
            Some(e.join("bin/rg"))
        );

        let f = scratch("npmfail");
        script(&f.join("bin/npm"), "exit 1");
        assert!(resolve_ripgrep(&test_sys(&f.join("bin"), &[])).is_none());
        script(
            &f.join("bin/npm"),
            &format!(
                "[ \"$1\" = root ] && echo {}\nexit 0",
                f.join("nothing").display()
            ),
        );
        assert!(resolve_ripgrep(&test_sys(&f.join("bin"), &[])).is_none());
        let _ = (
            std::fs::remove_dir_all(d),
            std::fs::remove_dir_all(e),
            std::fs::remove_dir_all(f),
        );
    }
}
