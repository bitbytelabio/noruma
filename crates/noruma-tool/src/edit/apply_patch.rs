//! The `apply_patch` tool body: runs omp's Codex envelope engine ([`super::patch`]) against a
//! staging overlay of the working tree, then commits every file atomically and auto-repairs.

use std::collections::{HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use noruma_llm::context::Ctx;
use regex::Regex;
use serde::Deserialize;
use serde_json::value::RawValue;

use super::autorepair;
use super::env::EditEnv;
use super::normalize::Decoded;
use super::patch::{
    AffectedFiles, ApplyPatchOptions, FileSystem, OsFileSystem, PatchError, PatchInput,
    format_apply_codex_patch_summary, parse_apply_patch,
};
use super::write::{PlannedWrite, commit};
use crate::error::{Result, ToolError};
use crate::input::decode;
use crate::sys;
use crate::tool::{ToolContext, ToolResult};

/// One path touched by the patch: its on-disk text and its staged text (`None` = absent).
struct Staged {
    path: PathBuf,
    original: Option<String>,
    current: Option<String>,
}

/// A [`FileSystem`] that reads through to disk and keeps every write and delete in memory, so
/// a patch is fully computed before anything lands.
#[derive(Default)]
struct Overlay {
    staged: Vec<Staged>,
    index: HashMap<PathBuf, usize>,
}

fn not_found(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::NotFound,
        format!("no such file: {}", path.display()),
    )
}

impl Overlay {
    fn stage(&mut self, path: &Path) -> &mut Staged {
        let i = match self.index.get(path) {
            Some(&i) => i,
            None => {
                let original = OsFileSystem.read(path).ok();
                self.staged.push(Staged {
                    path: path.to_path_buf(),
                    current: original.clone(),
                    original,
                });
                self.index.insert(path.to_path_buf(), self.staged.len() - 1);
                self.staged.len() - 1
            }
        };
        &mut self.staged[i]
    }

    /// The staged changes as planned writes, in first-touch order. A move (`src` -> `dest`)
    /// whose destination did not exist becomes one write with `move_from`.
    fn into_writes(self, moves: &[(PathBuf, PathBuf)]) -> Vec<PlannedWrite> {
        let mut move_src: HashMap<usize, usize> = HashMap::new();
        let mut consumed: HashSet<usize> = HashSet::new();
        for (src, dest) in moves {
            let (Some(&si), Some(&di)) = (self.index.get(src), self.index.get(dest)) else {
                continue;
            };
            let (s, d) = (&self.staged[si], &self.staged[di]);
            if d.original.is_none()
                && d.current.is_some()
                && s.original.is_some()
                && s.current.is_none()
                && !consumed.contains(&si)
                && !move_src.contains_key(&di)
            {
                move_src.insert(di, si);
                consumed.insert(si);
            }
        }
        let mut writes = Vec::new();
        for (i, s) in self.staged.iter().enumerate() {
            if consumed.contains(&i) || s.original == s.current {
                continue;
            }
            let (before, move_from) = match move_src.get(&i) {
                Some(&si) => (
                    self.staged[si].original.as_deref(),
                    Some(self.staged[si].path.clone()),
                ),
                None => (s.original.as_deref(), None),
            };
            writes.push(planned(
                s.path.clone(),
                before,
                s.current.as_deref(),
                move_from,
            ));
        }
        writes
    }
}

impl FileSystem for Overlay {
    fn exists(&self, path: &Path) -> bool {
        match self.index.get(path) {
            Some(&i) => self.staged[i].current.is_some(),
            None => OsFileSystem.exists(path),
        }
    }

    fn read(&self, path: &Path) -> io::Result<String> {
        match self.index.get(path) {
            Some(&i) => self.staged[i]
                .current
                .clone()
                .ok_or_else(|| not_found(path)),
            None => OsFileSystem.read(path),
        }
    }

    fn write(&mut self, path: &Path, content: &str) -> io::Result<()> {
        self.stage(path).current = Some(content.to_owned());
        Ok(())
    }

    fn delete(&mut self, path: &Path) -> io::Result<()> {
        match self.stage(path).current.take() {
            Some(_) => Ok(()),
            None => Err(not_found(path)),
        }
    }

    fn mkdir(&mut self, _path: &Path) -> io::Result<()> {
        // `commit` creates parent directories.
        Ok(())
    }
}

/// A planned write from exact file texts: LF texts with the shared BOM/EOL when both texts
/// round-trip through them, else the raw texts verbatim.
fn planned(
    path: PathBuf,
    before: Option<&str>,
    after: Option<&str>,
    move_from: Option<PathBuf>,
) -> PlannedWrite {
    let b = before.map(Decoded::new);
    let a = after.map(Decoded::new);
    let (bom, eol) = a
        .as_ref()
        .or(b.as_ref())
        .map_or((false, "\n"), |d| (d.bom, d.eol));
    let fits = |d: &Option<Decoded>, raw: Option<&str>| match (d, raw) {
        (Some(d), Some(raw)) => d.bom == bom && d.eol == eol && d.encode(&d.text) == raw,
        _ => true,
    };
    if fits(&b, before) && fits(&a, after) {
        PlannedWrite {
            path,
            before: b.map(|d| d.text),
            after: a.map(|d| d.text),
            bom,
            eol,
            move_from,
        }
    } else {
        PlannedWrite {
            path,
            before: before.map(str::to_owned),
            after: after.map(str::to_owned),
            bom: false,
            eol: "\n",
            move_from,
        }
    }
}

/// The error for a multi-file patch whose `failed`-th section did not apply.
fn multi_file_failure(hunks: &[PatchInput], failed: usize, err: &PatchError) -> String {
    let path = &hunks[failed].path;
    let mut seen = HashSet::from([path.as_str()]);
    let others: Vec<&str> = hunks
        .iter()
        .map(|h| h.path.as_str())
        .filter(|p| seen.insert(p))
        .collect();
    let mut out = format!("Error editing {path}: {err}");
    if !others.is_empty() {
        out.push_str(&format!(
            "\nFiles NOT applied: {}; the patch applies atomically, so no file was changed. Re-read the affected files and re-issue the whole patch.",
            others.join(", ")
        ));
    }
    out
}

fn check_within_workspace(cwd: &Path, raw: &str) -> Result<()> {
    if cwd.as_os_str().is_empty() {
        return Ok(());
    }
    let root = std::fs::canonicalize(cwd).unwrap_or_else(|_| sys::clean(cwd));
    let resolved = super::patch::resolve_to_cwd(raw, cwd);
    // Reject obvious lexical escapes (`../../outside`, `/etc/...`).
    let clean_cwd = sys::clean(cwd);
    if !resolved.starts_with(&clean_cwd) && !resolved.starts_with(&root) {
        return Err(ToolError::InvalidInput(format!(
            "Path '{raw}' escapes the working directory {}",
            cwd.display()
        )));
    }
    // Resolve symlinks on the target (or its nearest existing ancestor) to block symlink escapes.
    let mut probe = resolved.as_path();
    while !probe.as_os_str().is_empty() {
        if let Ok(canon) = std::fs::canonicalize(probe) {
            if !canon.starts_with(&root) {
                return Err(ToolError::InvalidInput(format!(
                    "Path '{raw}' resolves outside the working directory {}",
                    cwd.display()
                )));
            }
            break;
        }
        let Some(parent) = probe.parent() else {
            break;
        };
        probe = parent;
    }
    Ok(())
}

/// Parses and applies a Codex envelope, commits every file atomically, and auto-repairs;
/// returns the tool result.
pub async fn run_patch(
    env: &EditEnv,
    ctx: &Ctx,
    tc: Option<&ToolContext>,
    input: &str,
) -> ToolResult {
    let hunks = match parse_apply_patch(input) {
        Ok(h) => h,
        Err(e) => return ToolResult::error(e.to_string()),
    };
    if hunks.is_empty() {
        return ToolResult::error("No files were modified.");
    }
    let cwd_path = tc
        .and_then(|tc| tc.working_dir.as_deref())
        .unwrap_or_else(|| Path::new(""));
    if !cwd_path.as_os_str().is_empty() {
        for h in &hunks {
            if let Err(e) = check_within_workspace(cwd_path, &h.path) {
                return ToolResult::error(e.to_string());
            }
            if let Some(dest) = &h.rename
                && let Err(e) = check_within_workspace(cwd_path, dest)
            {
                return ToolResult::error(e.to_string());
            }
        }
    }
    let settings = env.settings();
    let options = ApplyPatchOptions {
        fuzzy_threshold: settings.threshold(),
        allow_fuzzy: settings.fuzzy_match,
        ..ApplyPatchOptions::new(cwd_path)
    };
    let mut overlay = Overlay::default();
    let mut moves = Vec::new();
    let mut warnings = Vec::new();
    let mut affected = AffectedFiles::default();
    for (i, hunk) in hunks.iter().enumerate() {
        match super::patch::engine::apply_input(hunk, &options, &mut overlay, true) {
            Ok(result) => {
                if let Some(dest) = result.change.new_path {
                    moves.push((result.change.path, dest));
                }
                warnings.extend(result.warnings);
                affected.record(hunk);
            }
            Err(e) if hunks.len() == 1 => return ToolResult::error(e.to_string()),
            Err(e) => return ToolResult::error(multi_file_failure(&hunks, i, &e)),
        }
    }
    let written = match commit(env, overlay.into_writes(&moves)) {
        Ok(w) => w,
        Err(e) => return ToolResult::error(e.to_string()),
    };
    let notes = autorepair::check(env, ctx, tc, &written).await;
    let mut out = format_apply_codex_patch_summary(&affected);
    for w in warnings.iter().chain(&notes) {
        out.push('\n');
        out.push_str(w);
    }
    ToolResult::text(out)
}

static BASH_PREFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*apply_patch(\s|$)").expect("fixed pattern compiles"));
static BASH_SINGLE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*apply_patch\s+'([^']*)'\s*$").expect("fixed pattern compiles")
});
static BASH_DOUBLE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^\s*apply_patch\s+"((?:[^"\\]|\\[\s\S])*)"\s*$"#).expect("fixed pattern compiles")
});

/// Whether a shell command invokes `apply_patch`.
pub fn is_bash_apply_patch(command: &str) -> bool {
    BASH_PREFIX.is_match(command)
}

fn extract_heredoc(command: &str) -> Option<String> {
    let rest = command
        .trim_start()
        .strip_prefix("apply_patch")?
        .trim_start();
    let rest = rest.strip_prefix("<<")?;
    let rest = rest
        .strip_prefix('-')
        .unwrap_or(rest)
        .trim_start_matches([' ', '\t']);
    let (quote, rest) = match rest.chars().next()? {
        q @ ('\'' | '"') => (Some(q), &rest[1..]),
        _ => (None, rest),
    };
    let tag_len = rest
        .char_indices()
        .find(|&(i, c)| !(c.is_ascii_alphanumeric() || c == '_' || (i > 0 && c == '-')))
        .map_or(rest.len(), |(i, _)| i);
    let tag = &rest[..tag_len];
    if tag.is_empty() || tag.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let mut rest = &rest[tag_len..];
    if let Some(q) = quote {
        rest = rest.strip_prefix(q)?;
    }
    let normalized = rest.replace("\r\n", "\n");
    let body = normalized
        .trim_start_matches([' ', '\t'])
        .strip_prefix('\n')?;
    let lines: Vec<&str> = body.split('\n').collect();
    // Skip trailing blank lines and match the closing heredoc delimiter from the end so diff
    // context lines like ` EOF` inside the patch body do not terminate the heredoc prematurely.
    let last_non_empty = lines.iter().rposition(|l| !l.trim().is_empty())?;
    if lines[last_non_empty].trim_matches([' ', '\t']) != tag {
        return None;
    }
    Some(lines[..last_non_empty].join("\n"))
}

fn unescape_double(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('\n') => {}
            Some(e @ ('\\' | '"' | '$' | '`')) => out.push(e),
            Some(e) => {
                out.push('\\');
                out.push(e);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// The patch text of an `apply_patch` shell invocation (heredoc, single- or double-quoted).
pub fn extract_from_bash(command: &str) -> Option<String> {
    if let Some(p) = extract_heredoc(command) {
        return Some(p);
    }
    if let Some(c) = BASH_SINGLE.captures(command) {
        return Some(c[1].to_owned());
    }
    BASH_DOUBLE
        .captures(command)
        .map(|c| unescape_double(&c[1]))
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct PatchIn {
    input: String,
}

/// Runs the `apply_patch` tool.
pub async fn run_tool(
    env: &EditEnv,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    let r#in: PatchIn = decode(input)?;
    Ok(run_patch(env, ctx, tc, &r#in.input).await)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::patch::{MemoryFileSystem, Operation, apply_patch};
    use crate::edit::settings::EditSettings;
    use crate::edit::test_support::{TestDir, call};

    #[test]
    fn bash_extraction() {
        let p = "*** Begin Patch\n*** Add File: a\n+x\n*** End Patch";
        assert_eq!(
            extract_from_bash(&format!("apply_patch <<'EOF'\n{p}\nEOF\n")).as_deref(),
            Some(p)
        );
        assert_eq!(
            extract_from_bash(&format!("  apply_patch <<-PATCH\n{p}\n  PATCH")).as_deref(),
            Some(p)
        );
        assert_eq!(
            extract_from_bash(&format!("apply_patch '{p}'")).as_deref(),
            Some(p)
        );
        assert_eq!(
            extract_from_bash("apply_patch \"a\\\"b\\$c\\\nd\"").as_deref(),
            Some("a\"b$cd")
        );
        assert!(is_bash_apply_patch("apply_patch --help"));
        assert!(!is_bash_apply_patch("apply_patcher"));
        assert_eq!(extract_from_bash("apply_patch --help"), None);
        assert_eq!(
            extract_from_bash("apply_patch <<EOF\nx\nEOF\necho hi"),
            None
        );
    }

    fn update(path: &str, diff: &str) -> PatchInput {
        PatchInput {
            path: path.into(),
            op: Operation::Update,
            rename: None,
            diff: Some(diff.into()),
        }
    }

    #[test]
    fn engine_header_eof_and_missing_context() {
        let text = "def a():\n    return 1\n\ndef b():\n    return 1\n";
        let options = ApplyPatchOptions::new("/w");
        let run = |diff: &str| {
            let mut fs = MemoryFileSystem::default();
            fs.files.insert(PathBuf::from("/w/x.py"), text.to_owned());
            apply_patch(&update("x.py", diff), &options, &mut fs)
                .map(|_| fs.files[Path::new("/w/x.py")].clone())
        };
        assert_eq!(
            run("@@ def b():\n-    return 1\n+    return 2").expect("applies"),
            "def a():\n    return 1\n\ndef b():\n    return 2\n"
        );
        assert_eq!(
            run("@@\n-    return 1\n+    return 3\n*** End of File").expect("applies"),
            "def a():\n    return 1\n\ndef b():\n    return 3\n"
        );
        assert_eq!(
            run("@@ def zzz():\n-x\n+y")
                .expect_err("no context")
                .to_string(),
            "Failed to find context 'def zzz():' in x.py"
        );
    }

    #[tokio::test]
    async fn patch_literal_prefixes() {
        let d = TestDir::new("literal");
        d.write(
            "x.js",
            "let count = 0;\ncount += 2;\nconsole.log(count);\n-- count;\n",
        );
        let env = EditEnv::new(EditSettings::default(), None);
        let tool = &crate::edit::tools::apply_patch_tools(&env)[0];
        let patch = "*** Begin Patch\n*** Add File: fruit.md\n++ apple\n++ pear\n*** Update File: x.js\n@@\n let count = 0;\n-count += 2;\n+++ count;\n console.log(count);\n--- count;\n*** End Patch";
        call(tool, &d, serde_json::json!({"input":patch})).await;
        assert_eq!(d.read("fruit.md"), "+ apple\n+ pear\n");
        assert_eq!(
            d.read("x.js"),
            "let count = 0;\n++ count;\nconsole.log(count);\n"
        );
    }
    #[tokio::test]
    async fn tool_add_update_delete_move() {
        let d = TestDir::new("patch-all");
        d.write("src/app.py", "def greet():\nprint(\"Hi\")\n");
        d.write("obsolete.txt", "x\n");
        d.write("crlf.txt", "a\r\nb\r\n");
        let env = EditEnv::new(EditSettings::default(), None);
        let tool = &crate::edit::tools::apply_patch_tools(&env)[0];
        let patch = "*** Begin Patch\n*** Add File: hello.txt\n+Hello world\n*** Update File: src/app.py\n*** Move to: src/main.py\n@@ def greet():\n-print(\"Hi\")\n+print(\"Hello, world!\")\n*** Delete File: obsolete.txt\n*** Update File: crlf.txt\n-b\n+B\n*** End Patch";
        let out = call(tool, &d, serde_json::json!({ "input": patch })).await;
        assert!(!out.is_error, "{}", out.flatten());
        assert_eq!(
            out.flatten(),
            "Success. Updated the following files:\nA hello.txt\nM src/app.py\nM crlf.txt\nD obsolete.txt"
        );
        assert_eq!(d.read("hello.txt"), "Hello world\n");
        assert_eq!(
            d.read("src/main.py"),
            "def greet():\nprint(\"Hello, world!\")\n"
        );
        assert!(!d.exists("src/app.py"));
        assert!(!d.exists("obsolete.txt"));
        assert_eq!(d.read("crlf.txt"), "a\r\nB\r\n");
    }

    #[tokio::test]
    async fn tool_is_atomic_and_requires_envelope() {
        let d = TestDir::new("patch-atomic");
        d.write("a.txt", "one\n");
        let env = EditEnv::new(EditSettings::default(), None);
        let tool = &crate::edit::tools::apply_patch_tools(&env)[0];
        let bad = "*** Begin Patch\n*** Update File: a.txt\n-one\n+ONE\n*** Update File: missing.txt\n-x\n+y\n*** End Patch";
        let out = call(tool, &d, serde_json::json!({ "input": bad })).await;
        assert!(out.is_error);
        assert_eq!(
            out.flatten(),
            "Error editing missing.txt: File not found: missing.txt\nFiles NOT applied: a.txt; the patch applies atomically, so no file was changed. Re-read the affected files and re-issue the whole patch."
        );
        assert_eq!(d.read("a.txt"), "one\n");
        let bare = "*** Update File: a.txt\n-one\n+ONE";
        let out = call(tool, &d, serde_json::json!({ "input": bare })).await;
        assert!(out.is_error);
        assert_eq!(
            out.flatten(),
            "The first line of the patch must be '*** Begin Patch'"
        );
        assert_eq!(d.read("a.txt"), "one\n");
        let exists = "*** Begin Patch\n*** Add File: a.txt\n+x\n*** End Patch";
        let out = call(tool, &d, serde_json::json!({ "input": exists })).await;
        assert_eq!(
            out.flatten(),
            "Cannot create a.txt: file already exists. Use *** Update File to modify it in place."
        );
    }

    #[tokio::test]
    async fn tool_stages_sections_that_touch_the_same_paths() {
        let d = TestDir::new("patch-overlay");
        d.write("a.txt", "a\n");
        d.write("b.txt", "b\n");
        d.write("c.txt", "old\n");
        d.write("bom.txt", "\u{FEFF}foo\r\nbar\r\n");
        let env = EditEnv::new(EditSettings::default(), None);
        let tool = &crate::edit::tools::apply_patch_tools(&env)[0];
        let patch = "*** Begin Patch\n*** Delete File: c.txt\n*** Add File: c.txt\n+new\n*** Delete File: b.txt\n*** Update File: a.txt\n*** Move to: b.txt\n@@\n-a\n+A\n*** Update File: bom.txt\n@@\n-foo\n+FOO\n*** End Patch";
        let out = call(tool, &d, serde_json::json!({ "input": patch })).await;
        assert_eq!(
            out.flatten(),
            "Success. Updated the following files:\nA c.txt\nM a.txt\nM bom.txt\nD c.txt\nD b.txt"
        );
        assert_eq!(d.read("c.txt"), "new\n");
        assert_eq!(d.read("b.txt"), "A\n");
        assert!(!d.exists("a.txt"));
        assert_eq!(d.read("bom.txt"), "\u{FEFF}FOO\r\nbar\r\n");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn move_keeps_the_file_mode() {
        use std::os::unix::fs::PermissionsExt as _;
        let d = TestDir::new("patch-mode");
        d.write("run.sh", "#!/bin/sh\necho 1\n");
        std::fs::set_permissions(d.path("run.sh"), std::fs::Permissions::from_mode(0o755)).unwrap();
        let env = EditEnv::new(EditSettings::default(), None);
        let tool = &crate::edit::tools::apply_patch_tools(&env)[0];
        let patch = "*** Begin Patch\n*** Update File: run.sh\n*** Move to: bin/start.sh\n@@\n-echo 1\n+echo 2\n*** End Patch";
        let out = call(tool, &d, serde_json::json!({ "input": patch })).await;
        assert!(!out.is_error, "{}", out.flatten());
        let mode = std::fs::metadata(d.path("bin/start.sh"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o755);
    }

    #[tokio::test]
    async fn patch_keeps_bytes_and_line_endings_of_other_lines() {
        let d = TestDir::new("patch-bytes");
        d.write("a.txt", b"one\r\ntwo\nthree \xe9\r\nfour\n");
        let env = EditEnv::new(EditSettings::default(), None);
        let tool = &crate::edit::tools::apply_patch_tools(&env)[0];
        let patch = "*** Begin Patch\n*** Update File: a.txt\n@@\n-one\n+ONE\n*** End Patch";
        let out = call(tool, &d, serde_json::json!({ "input": patch })).await;
        assert!(!out.is_error, "{}", out.flatten());
        assert_eq!(
            std::fs::read(d.path("a.txt")).unwrap(),
            b"ONE\r\ntwo\nthree \xe9\r\nfour\n"
        );
    }

    /// Hunks whose lines are not in a large file fail in reasonable time.
    #[test]
    fn a_miss_in_a_large_file_is_quick() {
        let text: String = (0..20_000)
            .map(|i| {
                format!("    let value_{i} = compute_something({i}, \"argument number {i}\");\n")
            })
            .collect();
        let lines = |sign: char| -> String {
            (0..40)
                .map(|i| {
                    format!(
                        "{sign}    let other_{i} = compute_nothing({i}, \"argument number {i}\");\n"
                    )
                })
                .collect()
        };
        let options = ApplyPatchOptions::new("/w");
        for diff in [
            format!("@@\n{}+x\n", lines('-')),
            format!("@@\n{}-gone\n+x\n", lines(' ')),
        ] {
            let mut fs = MemoryFileSystem::default();
            fs.files.insert(PathBuf::from("/w/x.rs"), text.clone());
            let start = std::time::Instant::now();
            apply_patch(&update("x.rs", &diff), &options, &mut fs).expect_err("no such lines");
            let took = start.elapsed();
            assert!(took.as_secs() < 5, "{took:?} for {}", &diff[..20]);
        }
    }
}
