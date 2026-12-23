//! Atomic multi-file commit shared by every edit engine.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{PoisonError, RwLock};

use super::env::EditEnv;
use super::fuzzy::diff_slices_runs;
use super::normalize::{Decoded, detect_eol};
use crate::error::{Result, ToolError};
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

/// Snapshot-store key for a path (lexically cleaned so `./a` and `x/../a` share snapshots).
pub fn snap_key(path: &Path) -> String {
    sys::clean(path).to_string_lossy().into_owned()
}

/// `path` relative to the working directory when under it, else as given.
pub fn display_path(tc: Option<&ToolContext>, path: &Path) -> String {
    if let Some(wd) = tc
        .and_then(|tc| tc.working_dir.as_deref())
        .filter(|d| !d.as_os_str().is_empty())
        && let Ok(rel) = path.strip_prefix(wd)
        && !rel.as_os_str().is_empty()
    {
        return rel.to_string_lossy().into_owned();
    }
    path.to_string_lossy().into_owned()
}

/// Held while files are written, and shared while one is read to be edited, so that no agent of
/// this process sees or replaces a half-written file.
static FILES: RwLock<()> = RwLock::new(());

/// Reads a file whose edit will end in [`commit`].
pub(crate) fn read_for_edit(path: &Path) -> std::io::Result<Vec<u8>> {
    // A FIFO would block here until someone writes to it.
    if !std::fs::metadata(path)?.is_file() {
        return Err(std::io::Error::other("not a regular file"));
    }
    let _shared = FILES.read().unwrap_or_else(PoisonError::into_inner);
    sys::read_file(path)
}

/// [`sys::write_file`] that waits for commits and edits' reads to finish.
pub(crate) fn write_whole(path: &Path, data: &[u8], perm: u32) -> std::io::Result<()> {
    // Not for a FIFO: it may block, and nobody edits it.
    let special = std::fs::metadata(path).is_ok_and(|m| !m.is_file());
    let _exclusive = (!special).then(|| FILES.write().unwrap_or_else(PoisonError::into_inner));
    sys::write_file(path, data, perm)
}

/// The bytes of a file after an edit from `before` to `after` (LF texts decoded from `raw`).
/// Lines the edit does not touch keep their bytes: their own line ending in a file that mixes
/// them, and what is not UTF-8.
fn encode_edit(w: &PlannedWrite, raw: &[u8], before: &str, after: &str) -> Result<Vec<u8>> {
    let encoded = w.encode(after).into_bytes();
    if !before.contains('\r') && w.encode(before).as_bytes() == raw {
        return Ok(encoded);
    }
    let was = Decoded::new(&String::from_utf8_lossy(raw));
    // apply_patch passes the texts as they are in the file when they do not fit one encoding.
    let (before, after) = if before.contains('\r') || (was.bom && !w.bom) {
        (Decoded::new(before).text, Decoded::new(after).text)
    } else {
        (before.to_owned(), after.to_owned())
    };
    if was.text != before {
        return Err(ToolError::message(format!(
            "{} changed while it was being edited; read it again and repeat the edit",
            w.path.display()
        )));
    }
    let body = raw.strip_prefix("\u{FEFF}".as_bytes()).unwrap_or(raw);
    let eol = detect_eol(&String::from_utf8_lossy(body)).as_bytes();
    let old_raw = raw_lines(body);
    let old: Vec<&str> = before.split('\n').collect();
    let new: Vec<&str> = after.split('\n').collect();
    let mut out = Vec::with_capacity(encoded.len());
    if was.bom {
        out.extend_from_slice("\u{FEFF}".as_bytes());
    }
    let (mut o, mut n) = (0, 0);
    for run in diff_slices_runs(&old, &new) {
        if run.removed {
            o += run.count;
            continue;
        }
        for _ in 0..run.count {
            let (line, own_end) = if run.added {
                if new[n].contains('\u{FFFD}') && std::str::from_utf8(raw).is_err() {
                    return Err(ToolError::message(format!(
                        "{}: the edited lines hold bytes that are not valid UTF-8 and would be lost; change them with a script instead",
                        w.path.display()
                    )));
                }
                (new[n].as_bytes(), eol)
            } else {
                o += 1;
                old_raw[o - 1]
            };
            n += 1;
            let end: &[u8] = match if own_end.is_empty() { eol } else { own_end } {
                _ if n == new.len() => b"",
                // After a line that ends in CR, an empty one ending in LF would make it a CRLF.
                b"\n" if line.is_empty() && out.ends_with(b"\r") => b"\r\n",
                own => own,
            };
            out.extend_from_slice(line);
            out.extend_from_slice(end);
        }
    }
    Ok(out)
}

/// Splits at every line ending [`Decoded`] knows (CRLF, LF, CR) into lines and their endings.
fn raw_lines(raw: &[u8]) -> Vec<(&[u8], &[u8])> {
    let mut out = Vec::new();
    let mut rest = raw;
    while let Some(at) = rest.iter().position(|b| matches!(b, b'\n' | b'\r')) {
        let end = at
            + if rest[at..].starts_with(b"\r\n") {
                2
            } else {
                1
            };
        out.push((&rest[..at], &rest[at..end]));
        rest = &rest[end..];
    }
    out.push((rest, &[]));
    out
}

fn path_io(op: &'static str, path: &Path, source: std::io::Error) -> ToolError {
    ToolError::PathIo {
        op,
        path: path.to_path_buf(),
        source,
    }
}

fn create_parents(dir: &Path, created: &mut Vec<PathBuf>) -> Result<()> {
    if dir.as_os_str().is_empty() || dir.is_dir() {
        return Ok(());
    }
    if let Some(parent) = dir.parent() {
        create_parents(parent, created)?;
    }
    match std::fs::create_dir(dir) {
        Ok(()) => created.push(dir.to_owned()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && dir.is_dir() => {}
        Err(e) => return Err(path_io("mkdir", dir, e)),
    }
    Ok(())
}

fn write_one(w: &PlannedWrite, bytes: &[u8], created_dirs: &mut Vec<PathBuf>) -> Result<()> {
    if let Some(parent) = w.path.parent() {
        create_parents(parent, created_dirs)?;
    }
    // Existing files keep their mode: `write_file` applies `perm` only on create.
    sys::write_file(&w.path, bytes, 0o644).map_err(|e| path_io("write", &w.path, e))
}

fn write_raw(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        sys::mkdir_all(parent, 0o755).map_err(|e| path_io("mkdir", parent, e))?;
    }
    sys::write_file(path, bytes, 0o644).map_err(|e| path_io("write", path, e))
}

fn rollback(
    log: &[RollbackEntry],
    touched: &HashSet<PathBuf>,
    created_dirs: &[PathBuf],
    cause: ToolError,
) -> ToolError {
    let mut failures = Vec::new();
    for entry in log {
        if entry.orig.is_none()
            && touched.contains(&entry.path)
            && let Err(e) = std::fs::remove_file(&entry.path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            failures.push(path_io("remove", &entry.path, e).to_string());
        }
    }
    for dir in created_dirs.iter().rev() {
        if let Err(e) = std::fs::remove_dir(dir)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            failures.push(path_io("rmdir", dir, e).to_string());
        }
    }
    for entry in log {
        if let Some(bytes) = &entry.orig
            && touched.contains(&entry.path)
        {
            if let Err(e) = write_raw(&entry.path, bytes) {
                failures.push(e.to_string());
                continue;
            }
            #[cfg(unix)]
            if let Some(mode) = entry.mode {
                use std::os::unix::fs::PermissionsExt as _;
                if let Err(e) =
                    std::fs::set_permissions(&entry.path, std::fs::Permissions::from_mode(mode))
                {
                    failures.push(path_io("chmod", &entry.path, e).to_string());
                }
            }
        }
    }
    if failures.is_empty() {
        cause
    } else {
        ToolError::message(format!("{cause}; rollback: {}", failures.join("; ")))
    }
}

#[cfg(unix)]
#[allow(clippy::unnecessary_wraps)]
pub(crate) fn file_mode(meta: &std::fs::Metadata) -> Option<u32> {
    use std::os::unix::fs::MetadataExt as _;
    Some(meta.mode() & 0o7777)
}

#[cfg(not(unix))]
pub(crate) fn file_mode(_meta: &std::fs::Metadata) -> Option<u32> {
    None
}

struct RollbackEntry {
    path: PathBuf,
    orig: Option<Vec<u8>>,
    mode: Option<u32>,
}

/// Snapshot raw pre-commit bytes and Unix mode for rollback and checkpoint recording.
fn snapshot_existing(p: &Path) -> (Option<Vec<u8>>, Option<u32>) {
    match std::fs::symlink_metadata(p) {
        Ok(meta) => {
            let is_file = std::fs::metadata(p).is_ok_and(|m| m.is_file());
            let bytes = is_file.then(|| sys::read_file(p).ok()).flatten();
            (bytes, file_mode(&meta))
        }
        Err(_) => (None, None),
    }
}

/// Writes every planned change or none: preflight checks run first (a file that no longer holds
/// the text an edit started from is one), and a failed write or move-source removal rolls back
/// every modified path to its exact pre-commit bytes. Updates the env's snapshot store for every
/// path touched.
pub fn commit(env: &EditEnv, files: Vec<PlannedWrite>) -> Result<Vec<PlannedWrite>> {
    let _exclusive = FILES.write().unwrap_or_else(PoisonError::into_inner);
    let mut seen_dest: HashSet<PathBuf> = HashSet::with_capacity(files.len());
    let mut written_paths: HashSet<PathBuf> = HashSet::new();
    let mut removed_paths: HashSet<PathBuf> = HashSet::new();
    for w in &files {
        let clean = sys::clean(&w.path);
        if !seen_dest.insert(clean.clone()) {
            return Err(ToolError::message(format!(
                "conflicting writes to the same destination {}",
                w.path.display()
            )));
        }
        if w.after.is_some() {
            written_paths.insert(clean);
        } else {
            removed_paths.insert(clean);
        }
        if let Some(src) = &w.move_from {
            let clean_src = sys::clean(src);
            if clean_src != sys::clean(&w.path) {
                removed_paths.insert(clean_src);
            }
        }
    }

    for w in &files {
        if let Ok(info) = sys::stat(&w.path)
            && info.is_dir
        {
            return Err(ToolError::message(format!(
                "{} is a directory",
                w.path.display()
            )));
        }
        let mut dir = w.path.parent();
        while let Some(d) = dir.filter(|d| !d.as_os_str().is_empty()) {
            match sys::stat(d) {
                Ok(info) if info.is_dir => break,
                Ok(_) if removed_paths.contains(&sys::clean(d)) => {
                    dir = d.parent();
                }
                Ok(_) => {
                    return Err(ToolError::message(format!(
                        "{} is not a directory",
                        d.display()
                    )));
                }
                Err(_) => dir = d.parent(),
            }
        }
    }

    // Snapshot raw pre-commit bytes for every destination and move source so rollback restores
    // pre-existing move targets, removes failed creates, and preserves exact bytes.
    let mut rollback_log: Vec<RollbackEntry> = Vec::new();
    let mut snapshotted: HashSet<PathBuf> = HashSet::new();
    let mut snapshot_path = |p: &Path| {
        let clean = sys::clean(p);
        if snapshotted.insert(clean.clone()) {
            let (orig, mode) = snapshot_existing(p);
            rollback_log.push(RollbackEntry {
                path: clean,
                orig,
                mode,
            });
        }
    };
    for w in &files {
        snapshot_path(&w.path);
        if let Some(src) = &w.move_from {
            snapshot_path(src);
        }
    }

    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(files.len());
    for w in &files {
        let Some(after) = &w.after else {
            encoded.push(Vec::new());
            continue;
        };
        let source = sys::clean(w.move_from.as_deref().unwrap_or(&w.path));
        let raw = rollback_log
            .iter()
            .find(|e| e.path == source)
            .and_then(|e| e.orig.as_deref());
        encoded.push(match (raw, &w.before) {
            (Some(raw), Some(before)) => encode_edit(w, raw, before, after)?,
            _ => w.encode(after).into_bytes(),
        });
    }

    let mut created_dirs = Vec::new();

    let mut touched: HashSet<PathBuf> = HashSet::new();
    // Phase 1: execute pure deletions first (so replacing a file `f` with `f/child` succeeds).
    for w in files.iter().filter(|w| w.after.is_none()) {
        let clean = sys::clean(&w.path);
        if let Err(e) = std::fs::remove_file(&w.path).map_err(|e| path_io("remove", &w.path, e)) {
            return Err(rollback(&rollback_log, &touched, &created_dirs, e));
        }
        touched.insert(clean);
    }

    // Phase 2: write all creates/updates/moves.
    let mut removed_move_sources: HashSet<PathBuf> = HashSet::new();
    for (w, bytes) in files
        .iter()
        .zip(&encoded)
        .filter(|(w, _)| w.after.is_some())
    {
        // If an ancestor is a move source that is not being overwritten (e.g. Move f -> g + Add
        // f/child), remove it once its destination has been written.
        let mut dir = w.path.parent();
        while let Some(d) = dir.filter(|d| !d.as_os_str().is_empty()) {
            let clean_d = sys::clean(d);
            if removed_paths.contains(&clean_d)
                && !written_paths.contains(&clean_d)
                && !removed_move_sources.contains(&clean_d)
                && std::fs::symlink_metadata(d).is_ok()
                && !sys::stat(d).is_ok_and(|info| info.is_dir)
            {
                if let Err(e) = std::fs::remove_file(d).map_err(|e| path_io("remove", d, e)) {
                    return Err(rollback(&rollback_log, &touched, &created_dirs, e));
                }
                touched.insert(clean_d.clone());
                removed_move_sources.insert(clean_d);
            }
            dir = d.parent();
        }
        let written = write_one(w, bytes, &mut created_dirs);
        touched.insert(sys::clean(&w.path));
        if let Err(e) = written {
            return Err(rollback(&rollback_log, &touched, &created_dirs, e));
        }
        // A moved script stays executable.
        if let Some(src) = &w.move_from {
            let entry = |p: &Path| rollback_log.iter().find(|e| e.path == sys::clean(p));
            if entry(&w.path).is_some_and(|e| e.mode.is_none())
                && let Some(mode) = entry(src).and_then(|e| e.mode)
                && let Err(e) = sys::chmod(&w.path, mode).map_err(|e| path_io("chmod", &w.path, e))
            {
                return Err(rollback(&rollback_log, &touched, &created_dirs, e));
            }
        }
    }

    // Phase 3: remove move sources that were NOT overwritten as destinations in the same batch
    // (preserving swaps `a <-> b` and chained moves `a -> b, b -> c`), propagating errors.
    for w in &files {
        if let Some(src) = &w.move_from {
            let clean_src = sys::clean(src);
            if clean_src == sys::clean(&w.path)
                || written_paths.contains(&clean_src)
                || removed_move_sources.contains(&clean_src)
            {
                continue;
            }
            if let Err(e) = std::fs::remove_file(src).map_err(|e| path_io("remove", src, e)) {
                return Err(rollback(&rollback_log, &touched, &created_dirs, e));
            }
            touched.insert(clean_src.clone());
            removed_move_sources.insert(clean_src);
        }
    }

    if env.has_pre_write() {
        for entry in &rollback_log {
            env.notify_pre_write(&entry.path, entry.orig.as_deref(), entry.mode);
        }
    }
    for w in &files {
        record_snapshot(env, w);
    }
    Ok(files)
}

/// Updates the snapshot store after `w` landed: hashline mode records the new text with every
/// addressable line (including the trailing sentinel line `n + 1`) seen so the model can chain
/// edits from the result; other modes invalidate.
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
            let last = n + usize::from(text.ends_with('\n'));
            env.snapshots.record(&key, text, Some(&mut (1..=last)));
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
        assert!(err.to_string().contains("not a directory"), "{err}");
        assert_eq!(std::fs::read_to_string(&a).expect("a"), "old\n");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn commit_preserves_chained_and_swapped_moves() {
        let dir = std::env::temp_dir().join(format!("noruma-edit-swap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let a = dir.join("a.txt");
        let b = dir.join("b.txt");
        std::fs::write(&a, "from-a\n").expect("seed a");
        std::fs::write(&b, "from-b\n").expect("seed b");
        let env = EditEnv::new(EditSettings::default(), None);
        commit(
            &env,
            vec![
                PlannedWrite {
                    path: b.clone(),
                    before: Some("from-a\n".into()),
                    after: Some("from-a\n".into()),
                    bom: false,
                    eol: "\n",
                    move_from: Some(a.clone()),
                },
                PlannedWrite {
                    path: a.clone(),
                    before: Some("from-b\n".into()),
                    after: Some("from-b\n".into()),
                    bom: false,
                    eol: "\n",
                    move_from: Some(b.clone()),
                },
            ],
        )
        .expect("swap succeeds");
        assert_eq!(std::fs::read_to_string(&a).expect("a"), "from-b\n");
        assert_eq!(std::fs::read_to_string(&b).expect("b"), "from-a\n");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn failed_nested_create_restores_file() {
        for child in ["item", "deep/item"] {
            let dir = std::env::temp_dir().join(format!("noruma-rollback-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let p = dir.join("notes");
            std::fs::write(&p, "original\n").unwrap();
            let env = EditEnv::new(EditSettings::default(), None);
            assert!(
                commit(
                    &env,
                    vec![
                        PlannedWrite::new(p.clone(), Some("original\n".into()), None),
                        PlannedWrite::new(p.join(child), None, Some("hi".into())),
                        PlannedWrite::new(p.join(child).join("detail"), None, Some("bad".into()))
                    ]
                )
                .is_err()
            );
            assert_eq!(std::fs::read(&p).unwrap(), b"original\n");
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn commit_allows_delete_file_then_create_under_same_name() {
        let dir = std::env::temp_dir().join(format!("noruma-edit-del-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let f = dir.join("foo");
        std::fs::write(&f, "file\n").expect("seed");
        let env = EditEnv::new(EditSettings::default(), None);
        commit(
            &env,
            vec![
                PlannedWrite::new(f.clone(), Some("file\n".into()), None),
                PlannedWrite::new(f.join("child.txt"), None, Some("hi\n".into())),
            ],
        )
        .expect("replace file with dir");
        assert_eq!(
            std::fs::read_to_string(f.join("child.txt")).expect("child"),
            "hi\n"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The disk fills up (here: a file size limit) while a file is rewritten.
    #[test]
    fn failed_write_restores_the_file() {
        const DIR: &str = "NORUMA_TEST_SMALL_FILES";
        if let Some(dir) = std::env::var_os(DIR) {
            let dir = PathBuf::from(dir);
            let env = EditEnv::new(EditSettings::default(), None);
            let big = Some("y".repeat(10_000));
            let kept = PlannedWrite::new(dir.join("a.txt"), Some("original\n".into()), big.clone());
            let new = PlannedWrite::new(dir.join("new.txt"), None, big);
            for w in [kept, new] {
                commit(&env, vec![w]).expect_err("over the limit");
            }
            return;
        }
        let dir = std::env::temp_dir().join(format!("noruma-edit-enospc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.txt"), "original\n").unwrap();
        let out = std::process::Command::new("bash")
            .arg("-c")
            .arg("trap '' XFSZ; ulimit -f 1; exec \"$0\" --exact edit::write::tests::failed_write_restores_the_file")
            .arg(std::env::current_exe().unwrap())
            .env(DIR, &dir)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stdout)
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("a.txt")).unwrap(),
            "original\n"
        );
        assert!(
            !dir.join("new.txt").exists(),
            "a half-written new file is removed"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
