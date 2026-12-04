//! Atomic multi-file commit shared by every edit engine.

use std::path::{Path, PathBuf};

use super::env::EditEnv;
use crate::sys;
use crate::tool::ToolContext;

/// One file change. Texts are LF-normalized without BOM; `bom`/`eol` restore the encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedWrite {
    /// Destination path (absolute or relative to the process cwd).
    pub path: PathBuf,
    /// Text before the edit; `None` for a new file.
    pub before: Option<String>,
    /// Text after the edit; `None` deletes the file.
    pub after: Option<String>,
    pub bom: bool,
    pub eol: &'static str,
    /// Source path when the change is a move.
    pub move_from: Option<PathBuf>,
}

impl PlannedWrite {
    /// A content change for an existing or new file with LF endings and no BOM.
    pub fn new(path: PathBuf, before: Option<String>, after: Option<String>) -> Self {
        PlannedWrite {
            path,
            before,
            after,
            bom: false,
            eol: "\n",
            move_from: None,
        }
    }

    /// Encodes `text` with this file's BOM and line ending.
    pub fn encode(&self, text: &str) -> String {
        let body = super::normalize::restore_eol(text, self.eol);
        if self.bom {
            format!("\u{FEFF}{body}")
        } else {
            body
        }
    }
}

/// Snapshot-store key for a path.
pub fn snap_key(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// `path` relative to the working directory when under it, else as given.
pub fn display_path(tc: Option<&ToolContext>, path: &Path) -> String {
    if let Some(tc) = tc
        && !tc.working_dir.is_empty()
        && let Ok(rel) = path.strip_prefix(&tc.working_dir)
        && !rel.as_os_str().is_empty()
    {
        return rel.to_string_lossy().into_owned();
    }
    path.to_string_lossy().into_owned()
}

fn write_one(w: &PlannedWrite, text: &str) -> Result<(), String> {
    if let Some(parent) = w.path.parent()
        && !parent.as_os_str().is_empty()
    {
        sys::mkdir_all(parent, 0o755).map_err(|e| sys::path_error("mkdir", parent, &e))?;
    }
    // Existing files keep their mode: `write_file` applies `perm` only on create.
    sys::write_file(&w.path, w.encode(text).as_bytes(), 0o644)
        .map_err(|e| sys::path_error("write", &w.path, &e))
}

fn restore(w: &PlannedWrite) {
    match (&w.before, &w.move_from) {
        (Some(before), None) => {
            let _ = write_one(w, before);
        }
        (None, None) => sys::remove(&w.path),
        // Moves: the source is removed only after every write succeeded, so dropping the
        // destination restores the original state.
        (_, Some(_)) => sys::remove(&w.path),
    }
}

/// Writes every planned change or none: preflight checks run first, and a failed write rolls
/// back the files already written. Updates the env's snapshot store for every path touched.
pub fn commit(env: &EditEnv, files: Vec<PlannedWrite>) -> Result<Vec<PlannedWrite>, String> {
    for w in &files {
        if let Ok(info) = sys::stat(&w.path)
            && info.is_dir
        {
            return Err(format!("{} is a directory", w.path.display()));
        }
        let mut dir = w.path.parent();
        while let Some(d) = dir.filter(|d| !d.as_os_str().is_empty()) {
            match sys::stat(d) {
                Ok(info) if info.is_dir => break,
                Ok(_) => return Err(format!("{} is not a directory", d.display())),
                Err(_) => dir = d.parent(),
            }
        }
    }
    let mut done: Vec<&PlannedWrite> = Vec::new();
    for w in &files {
        let res = match &w.after {
            Some(text) => write_one(w, text),
            None => {
                std::fs::remove_file(&w.path).map_err(|e| sys::path_error("remove", &w.path, &e))
            }
        };
        if let Err(e) = res {
            for prev in done.into_iter().rev() {
                restore(prev);
            }
            return Err(e);
        }
        done.push(w);
    }
    for w in &files {
        if let Some(src) = &w.move_from
            && src != &w.path
        {
            sys::remove(src);
        }
    }
    for w in &files {
        record_snapshot(env, w);
    }
    Ok(files)
}

/// Updates the snapshot store after `w` landed: hashline mode records the new text with every
/// line seen (so the model can chain edits from the result); other modes invalidate.
pub fn record_snapshot(env: &EditEnv, w: &PlannedWrite) {
    let key = snap_key(&w.path);
    if let Some(src) = &w.move_from {
        let from = snap_key(src);
        if env.hashline() {
            env.snapshots.relocate(&from, &key);
        } else {
            env.snapshots.invalidate(&from);
        }
    }
    match &w.after {
        Some(text) if env.hashline() => {
            let n = super::hashline::format::split_addressable_file_lines(text).len();
            env.snapshots.record(&key, text, Some(&mut (1..=n)));
        }
        _ => env.snapshots.invalidate(&key),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::settings::EditSettings;

    #[test]
    fn commit_rolls_back_on_failure() {
        let dir = std::env::temp_dir().join(format!("noruma-edit-commit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let a = dir.join("a.txt");
        std::fs::write(&a, "old\n").expect("seed");
        let blocker = dir.join("blocker");
        std::fs::write(&blocker, "file").expect("seed");
        let env = EditEnv::new(EditSettings::default(), None);
        let err = commit(
            &env,
            vec![
                PlannedWrite::new(a.clone(), Some("old\n".into()), Some("new\n".into())),
                PlannedWrite::new(blocker.join("x.txt"), None, Some("x".into())),
            ],
        )
        .expect_err("parent is a file");
        assert!(err.contains("not a directory"), "{err}");
        assert_eq!(std::fs::read_to_string(&a).expect("a"), "old\n");
        std::fs::remove_dir_all(&dir).ok();
    }
}
