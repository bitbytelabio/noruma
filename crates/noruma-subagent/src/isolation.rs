//! Git-worktree isolation: an agent works in a detached worktree seeded with the spawning tree's
//! uncommitted state; its changes come back as a patch.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, LazyLock, Mutex};

use noruma_llm::noruma_home;
use tokio::io::AsyncWriteExt as _;
use tokio::process::Command;

use crate::error::{Result, SubagentError};

use super::options::IsolationOptions;

/// A live worktree.
#[derive(Debug)]
pub(crate) struct Worktree {
    pub repo_root: PathBuf,
    pub dir: PathBuf,
    /// The spawning cwd's counterpart inside the worktree.
    pub child_cwd: PathBuf,
}

/// Runs `git -C dir args…`, feeding `stdin`; returns stdout, or an error carrying stderr.
async fn git(dir: &Path, args: &[&str], stdin: Option<&[u8]>) -> Result<Vec<u8>> {
    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(dir)
        .args(args)
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd.spawn().map_err(|source| SubagentError::GitIo {
        args: args.join(" "),
        source,
    })?;
    if let (Some(input), Some(mut pipe)) = (stdin, child.stdin.take()) {
        pipe.write_all(input)
            .await
            .map_err(|source| SubagentError::GitIo {
                args: format!("{} (write stdin)", args.join(" ")),
                source,
            })?;
        drop(pipe);
    }
    let out = child
        .wait_with_output()
        .await
        .map_err(|source| SubagentError::GitIo {
            args: args.join(" "),
            source,
        })?;
    if out.status.success() {
        Ok(out.stdout)
    } else {
        Err(SubagentError::GitCommand {
            args: args.join(" "),
            stderr: String::from_utf8_lossy(&out.stderr).trim().to_owned(),
        })
    }
}

/// Creates `<worktree_dir>/<name>` from `HEAD` of the repository holding `cwd`, replays tracked
/// uncommitted changes and untracked files into it, and commits that state as the baseline the
/// patch is taken against.
pub(crate) async fn setup(
    opts: &IsolationOptions,
    cwd: Option<&Path>,
    name: &str,
) -> Result<Worktree> {
    let cwd = match cwd.filter(|p| !p.as_os_str().is_empty()) {
        Some(p) => p.to_path_buf(),
        None => std::env::current_dir()
            .map_err(|e| SubagentError::message(format!("isolated: current dir: {e}")))?,
    };
    let cwd = cwd.canonicalize().unwrap_or(cwd);
    let top = git(&cwd, &["rev-parse", "--show-toplevel"], None)
        .await
        .map_err(|_| SubagentError::NotAGitRepo { path: cwd.clone() })?;
    let root = PathBuf::from(String::from_utf8_lossy(&top).trim());
    let root = root
        .canonicalize()
        .map_err(|_| SubagentError::NotAGitRepo { path: cwd.clone() })?;
    let base = match opts
        .worktree_dir
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
    {
        Some(d) => d.to_path_buf(),
        None => noruma_home().join("wt"),
    };
    fs::create_dir_all(&base).map_err(|e| SubagentError::path_io("isolated: mkdir", &base, e))?;
    let dir = base.join(name);
    let dir_s = dir.to_string_lossy().into_owned();
    git(
        &root,
        &["worktree", "add", "--detach", &dir_s, "HEAD"],
        None,
    )
    .await?;
    let rel = cwd.strip_prefix(&root).unwrap_or(Path::new(""));
    let wt = Worktree {
        child_cwd: dir.join(rel),
        repo_root: root,
        dir,
    };
    if let Err(e) = seed(&wt).await {
        cleanup(&wt).await;
        return Err(e);
    }
    Ok(wt)
}

async fn seed(wt: &Worktree) -> Result<()> {
    let diff = git(&wt.repo_root, &["diff", "--binary", "HEAD"], None).await?;
    if !diff.is_empty() {
        git(&wt.dir, &["apply", "--whitespace=nowarn", "-"], Some(&diff)).await?;
    }
    let untracked = git(
        &wt.repo_root,
        &["ls-files", "--others", "--exclude-standard", "-z"],
        None,
    )
    .await?;
    // A trailing `/` marks an untracked nested repository, which the baseline cannot hold.
    let paths = untracked
        .split(|&b| b == 0)
        .filter(|r| !r.is_empty() && !r.ends_with(b"/"));
    for rel in paths {
        let rel = PathBuf::from(String::from_utf8_lossy(rel).into_owned());
        copy_entry(&wt.repo_root.join(&rel), &wt.dir.join(&rel))?;
    }
    git(&wt.dir, &["add", "-A"], None).await?;
    git(
        &wt.dir,
        &[
            "-c",
            "user.name=noruma",
            "-c",
            "user.email=noruma@localhost",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "--no-verify",
            "--allow-empty",
            "-m",
            "noruma isolation baseline",
        ],
        None,
    )
    .await?;
    Ok(())
}

fn copy_entry(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| SubagentError::path_io("mkdir", parent, e))?;
    }
    let meta = fs::symlink_metadata(src).map_err(|e| SubagentError::path_io("stat", src, e))?;
    #[cfg(unix)]
    if meta.file_type().is_symlink() {
        let target = fs::read_link(src).map_err(|e| SubagentError::path_io("readlink", src, e))?;
        return std::os::unix::fs::symlink(target, dst)
            .map_err(|e| SubagentError::path_io("symlink", dst, e));
    }
    if meta.is_dir() {
        tracing::warn!("isolation: skipping untracked directory {}", src.display());
        return Ok(());
    }
    fs::copy(src, dst)
        .map(|_| ())
        .map_err(|e| SubagentError::path_io("copy", src, e))
}

type RepoLocks = Mutex<HashMap<PathBuf, Arc<tokio::sync::Mutex<()>>>>;

/// Serializes patch application per repository.
static REPO_LOCKS: LazyLock<RepoLocks> = LazyLock::new(Mutex::default);

fn repo_lock(root: &Path) -> Arc<tokio::sync::Mutex<()>> {
    let mut g = REPO_LOCKS
        .lock()
        .expect("no code panics while holding the repo lock table");
    Arc::clone(g.entry(root.to_path_buf()).or_default())
}

/// Saves the worktree's changes to `patch_path` and, for a successful agent with `apply`,
/// applies them to the repository. Returns the note shown to the spawning model.
pub(crate) async fn finalize(
    wt: &Worktree,
    apply: bool,
    success: bool,
    patch_path: &Path,
) -> String {
    let patch = match git(&wt.dir, &["add", "-A"], None).await {
        Ok(_) => git(&wt.dir, &["diff", "--cached", "--binary", "HEAD"], None).await,
        Err(e) => Err(e),
    };
    let patch = match patch {
        Ok(p) => p,
        Err(e) => return format!("[isolation] could not collect changes: {e}"),
    };
    if patch.is_empty() {
        return "[isolation] no changes".into();
    }
    if let Some(parent) = patch_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Err(e) = fs::write(patch_path, &patch) {
        return format!(
            "[isolation] could not save patch {}: {e}",
            patch_path.display()
        );
    }
    let path = patch_path.display();
    if !success || !apply {
        return format!("[isolation] changes not applied; patch: {path}");
    }
    let lock = repo_lock(&wt.repo_root);
    let _held = lock.lock().await;
    let patch_s = patch_path.to_string_lossy().into_owned();
    let root = wt.repo_root.display();
    match git(
        &wt.repo_root,
        &["apply", "--whitespace=nowarn", &patch_s],
        None,
    )
    .await
    {
        Ok(_) => format!("[isolation] changes applied to {root}; patch: {path}"),
        Err(e) => {
            if git(
                &wt.repo_root,
                &["apply", "--check", "--reverse", &patch_s],
                None,
            )
            .await
            .is_ok()
            {
                return format!("[isolation] changes already present in {root}; patch: {path}");
            }
            let other_msg;
            let first = match &e {
                SubagentError::GitCommand { stderr, .. } => {
                    stderr.lines().next().unwrap_or_default()
                }
                other => {
                    other_msg = other.to_string();
                    other_msg.lines().next().unwrap_or_default()
                }
            };
            format!("[isolation] patch NOT applied ({first}); patch: {path}")
        }
    }
}

/// Removes the worktree, falling back to deleting the directory and pruning.
pub(crate) async fn cleanup(wt: &Worktree) {
    let dir_s = wt.dir.to_string_lossy().into_owned();
    if let Err(e) = git(
        &wt.repo_root,
        &["worktree", "remove", "--force", &dir_s],
        None,
    )
    .await
    {
        tracing::warn!("isolation: {e}");
        if let Err(e) = fs::remove_dir_all(&wt.dir)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("isolation: remove {}: {e}", wt.dir.display());
        }
        if let Err(e) = git(&wt.repo_root, &["worktree", "prune"], None).await {
            tracing::warn!("isolation: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sh(dir: &Path, args: &[&str]) -> String {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .expect("git runs");
        assert!(
            out.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn repo() -> PathBuf {
        let root = std::env::temp_dir()
            .join(format!("noruma-subagent-{}", uuid::Uuid::new_v4()))
            .join("repo");
        fs::create_dir_all(root.join("src")).expect("mkdir");
        sh(&root, &["init", "-q"]);
        fs::write(root.join("src/a.txt"), "one\n").expect("write");
        sh(&root, &["add", "-A"]);
        sh(
            &root,
            &[
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "init",
            ],
        );
        root.canonicalize().expect("canonical")
    }

    #[tokio::test]
    async fn worktree_round_trip() {
        let root = repo();
        fs::write(root.join("src/a.txt"), "one\ndirty\n").expect("write");
        fs::write(root.join("src/new.txt"), "untracked\n").expect("write");
        let nested = root.join("vendor/dep");
        fs::create_dir_all(&nested).expect("mkdir");
        sh(&nested, &["init", "-q"]);
        fs::write(nested.join("lib.txt"), "dep\n").expect("write");
        let opts = IsolationOptions {
            worktree_dir: Some(root.parent().expect("parent").join("wt")),
            apply: true,
        };
        let wt = setup(&opts, Some(&root.join("src")), "s-scout-1")
            .await
            .expect("setup");
        assert_eq!(wt.child_cwd, wt.dir.join("src"));
        assert_eq!(
            fs::read_to_string(wt.child_cwd.join("a.txt")).expect("read"),
            "one\ndirty\n"
        );
        assert_eq!(
            fs::read_to_string(wt.child_cwd.join("new.txt")).expect("read"),
            "untracked\n"
        );
        fs::write(wt.child_cwd.join("made.txt"), "by agent\n").expect("write");
        let patch = root.parent().expect("parent").join("art/scout-1.patch");
        let note = finalize(&wt, true, true, &patch).await;
        assert!(
            note.starts_with("[isolation] changes applied to "),
            "{note}"
        );
        assert!(sh(&root, &["status", "--porcelain"]).contains("src/made.txt"));
        cleanup(&wt).await;
        assert!(!wt.dir.exists());

        let wt = setup(&opts, Some(&root), "s-scout-2").await.expect("setup");
        fs::write(wt.dir.join("src/a.txt"), "agent edit\n").expect("write");
        fs::write(root.join("src/a.txt"), "conflicting root edit\n").expect("write");
        let patch = root.parent().expect("parent").join("art/scout-2.patch");
        let note = finalize(&wt, true, true, &patch).await;
        assert!(note.contains("patch NOT applied"), "{note}");
        assert!(patch.exists());
        cleanup(&wt).await;
        assert!(!wt.dir.exists());
        fs::remove_dir_all(root.parent().expect("parent")).expect("cleanup");
    }

    #[tokio::test]
    async fn not_a_repo() {
        let dir = std::env::temp_dir().join(format!("noruma-subagent-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let err = setup(&IsolationOptions::default(), Some(&dir), "x")
            .await
            .expect_err("not a repo");
        assert!(matches!(err, SubagentError::NotAGitRepo { .. }));
        assert!(
            err.to_string().contains("is not inside a git repository"),
            "{err}"
        );
        fs::remove_dir_all(dir).expect("cleanup");
    }
}
