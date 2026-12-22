//! Storage seam for the hashline patcher (port of omp hashline `fs.ts`).
//!
//! The patcher does its own BOM stripping and LF normalization; backends deal only in raw
//! text. [`InMemoryFilesystem`] serves tests and dry runs, [`OsFilesystem`] reads and writes
//! disk under a working directory, and [`StagedFilesystem`] reads disk but buffers every
//! write so the host can commit a whole batch atomically.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use super::types::{FileOp, HashlineError, HlResult};
use crate::edit::write::snap_key;
use crate::sandbox::FileAccess;
use crate::sys;

/// What a write actually persisted (an adapter may transform the content).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteResult {
    pub text: String,
}

/// Whether `e` reports a missing file.
pub fn is_not_found(e: &HashlineError) -> bool {
    matches!(e, HashlineError::NotFound(_))
}

/// Storage backend the patcher reads from and writes to. `read_text` must return
/// [`HashlineError::NotFound`] for a missing path; that is how create vs update is detected.
pub trait Filesystem {
    /// The file's full raw text.
    fn read_text(&self, path: &str) -> HlResult<String>;

    /// Raw bytes, for backends whose text decoding may hide a BOM.
    fn read_binary(&self, _path: &str) -> Option<Vec<u8>> {
        None
    }

    /// Validates that `path` is writable before a batch starts committing.
    fn preflight_write(&self, _path: &str, _file_op: Option<&FileOp>) -> HlResult<()> {
        Ok(())
    }

    /// Persists `content` and reports what landed.
    fn write_text(&self, path: &str, content: &str) -> HlResult<WriteResult>;

    fn delete(&self, path: &str) -> HlResult<()> {
        Err(HashlineError::msg(format!(
            "Filesystem does not support delete: {path}"
        )))
    }

    /// Moves `from` to `to`; with `content` the destination receives that text.
    fn move_to(&self, from: &str, to: &str, _content: Option<&str>) -> HlResult<()> {
        Err(HashlineError::msg(format!(
            "Filesystem does not support move: {from} -> {to}"
        )))
    }

    /// Whether the path exists and can be read.
    fn exists(&self, path: &str) -> HlResult<bool> {
        match self.read_text(path) {
            Ok(_) => Ok(true),
            Err(e) if is_not_found(&e) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Key shared with snapshot producers (e.g. an absolute path).
    fn canonical(&self, path: &str) -> String {
        path.to_owned()
    }

    /// Whether a section whose authored path is missing may be redirected to the file its
    /// snapshot tag names.
    fn allow_tag_path_recovery(&self, _authored: &str, _resolved: &str) -> bool {
        true
    }
}

/// In-memory backend for tests, sandboxes, and dry runs.
#[derive(Debug, Default)]
pub struct InMemoryFilesystem {
    files: Mutex<HashMap<String, String>>,
}

impl InMemoryFilesystem {
    pub fn new<P: Into<String>, C: Into<String>>(
        initial: impl IntoIterator<Item = (P, C)>,
    ) -> Self {
        InMemoryFilesystem {
            files: Mutex::new(
                initial
                    .into_iter()
                    .map(|(p, c)| (p.into(), c.into()))
                    .collect(),
            ),
        }
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, String>> {
        self.files
            .lock()
            .expect("no code panics while holding the in-memory fs lock")
    }

    pub fn set(&self, path: &str, content: &str) {
        self.lock().insert(path.to_owned(), content.to_owned());
    }

    pub fn get(&self, path: &str) -> Option<String> {
        self.lock().get(path).cloned()
    }

    pub fn clear(&self) {
        self.lock().clear();
    }

    /// `(path, content)` pairs sorted by path.
    pub fn entries(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = self
            .lock()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        out.sort();
        out
    }
}

impl Filesystem for InMemoryFilesystem {
    fn read_text(&self, path: &str) -> HlResult<String> {
        self.get(path)
            .ok_or_else(|| HashlineError::NotFound(path.to_owned()))
    }

    fn write_text(&self, path: &str, content: &str) -> HlResult<WriteResult> {
        self.set(path, content);
        Ok(WriteResult {
            text: content.to_owned(),
        })
    }

    fn delete(&self, path: &str) -> HlResult<()> {
        self.lock()
            .remove(path)
            .map(drop)
            .ok_or_else(|| HashlineError::NotFound(path.to_owned()))
    }

    fn move_to(&self, from: &str, to: &str, content: Option<&str>) -> HlResult<()> {
        let mut files = self.lock();
        let existing = files
            .remove(from)
            .ok_or_else(|| HashlineError::NotFound(from.to_owned()))?;
        files.insert(to.to_owned(), content.map_or(existing, str::to_owned));
        Ok(())
    }

    fn exists(&self, path: &str) -> HlResult<bool> {
        Ok(self.lock().contains_key(path))
    }
}

/// Disk backend: relative paths resolve against `root` exactly like the tools'
/// `resolve_path`, so canonical keys match what `Read`/`Grep` recorded.
#[derive(Clone, Debug, Default)]
pub struct OsFilesystem {
    pub root: String,
    access: FileAccess,
}

impl OsFilesystem {
    pub fn new(root: impl Into<String>) -> OsFilesystem {
        Self::under(root, FileAccess::Plain)
    }

    /// [`OsFilesystem::new`] held to the view of a sandboxed session.
    pub(crate) fn under(root: impl Into<String>, access: FileAccess) -> OsFilesystem {
        OsFilesystem {
            root: root.into(),
            access,
        }
    }

    /// Absolute (or root-joined) cleaned path for `path`.
    pub fn resolve(&self, path: &str) -> PathBuf {
        let p = Path::new(path);
        if p.is_absolute() || self.root.is_empty() {
            return sys::clean(p);
        }
        sys::join(&[Path::new(&self.root), p])
    }

    fn io_error(&self, op: &str, path: &str, e: &io::Error) -> HashlineError {
        if e.kind() == io::ErrorKind::NotFound {
            return HashlineError::NotFound(path.to_owned());
        }
        HashlineError::Io(sys::path_error(op, &self.resolve(path), e))
    }
}

impl Filesystem for OsFilesystem {
    fn read_text(&self, path: &str) -> HlResult<String> {
        let bytes = self
            .access
            .read(&self.resolve(path))
            .map_err(|e| self.io_error("read", path, &e))?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn read_binary(&self, path: &str) -> Option<Vec<u8>> {
        self.access.read(&self.resolve(path)).ok()
    }

    fn write_text(&self, path: &str, content: &str) -> HlResult<WriteResult> {
        let target = self.resolve(path);
        if let Some(parent) = target.parent()
            && !parent.as_os_str().is_empty()
        {
            self.access
                .mkdir_all(parent)
                .map_err(|e| self.io_error("mkdir", path, &e))?;
        }
        self.access
            .write(&target, content.as_bytes())
            .map_err(|e| self.io_error("write", path, &e))?;
        Ok(WriteResult {
            text: content.to_owned(),
        })
    }

    fn delete(&self, path: &str) -> HlResult<()> {
        self.access
            .remove_file(&self.resolve(path))
            .map_err(|e| self.io_error("remove", path, &e))
    }

    fn move_to(&self, from: &str, to: &str, content: Option<&str>) -> HlResult<()> {
        match content {
            Some(text) => {
                self.write_text(to, text)?;
                self.delete(from)
            }
            None => self
                .access
                .rename(&self.resolve(from), &self.resolve(to))
                .map_err(|e| self.io_error("rename", from, &e)),
        }
    }

    fn exists(&self, path: &str) -> HlResult<bool> {
        Ok(self.access.is_file(&self.resolve(path)))
    }

    fn canonical(&self, path: &str) -> String {
        snap_key(&self.resolve(path))
    }

    fn allow_tag_path_recovery(&self, _authored: &str, resolved: &str) -> bool {
        if self.root.is_empty() {
            return true;
        }
        let root =
            std::fs::canonicalize(&self.root).unwrap_or_else(|_| sys::clean(Path::new(&self.root)));
        let target =
            std::fs::canonicalize(resolved).unwrap_or_else(|_| sys::clean(Path::new(resolved)));
        target.starts_with(&root)
    }
}

/// Reads through to an inner backend but buffers every write, delete, and move in memory,
/// so a whole patch can be prepared and committed by the host in one atomic step.
#[derive(Debug)]
pub struct StagedFilesystem<F> {
    inner: F,
    /// Canonical path → staged content (`None` = deleted).
    overlay: Mutex<HashMap<String, Option<String>>>,
    /// Destination canonical path → source path as passed to [`Filesystem::move_to`].
    moves: Mutex<HashMap<String, String>>,
}

impl<F: Filesystem> StagedFilesystem<F> {
    pub fn new(inner: F) -> StagedFilesystem<F> {
        StagedFilesystem {
            inner,
            overlay: Mutex::new(HashMap::new()),
            moves: Mutex::new(HashMap::new()),
        }
    }

    pub fn inner(&self) -> &F {
        &self.inner
    }

    /// Source path of the staged move whose destination is `to`.
    pub fn moved_from(&self, to: &str) -> Option<String> {
        self.moves
            .lock()
            .expect("no code panics while holding the staging lock")
            .get(&self.inner.canonical(to))
            .cloned()
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, Option<String>>> {
        self.overlay
            .lock()
            .expect("no code panics while holding the staging lock")
    }

    fn stage(&self, path: &str, content: Option<String>) {
        let key = self.inner.canonical(path);
        self.lock().insert(key, content);
    }
}

impl<F: Filesystem> Filesystem for StagedFilesystem<F> {
    fn read_text(&self, path: &str) -> HlResult<String> {
        match self.lock().get(&self.inner.canonical(path)) {
            Some(Some(text)) => return Ok(text.clone()),
            Some(None) => return Err(HashlineError::NotFound(path.to_owned())),
            None => {}
        }
        self.inner.read_text(path)
    }

    fn read_binary(&self, path: &str) -> Option<Vec<u8>> {
        if self.lock().contains_key(&self.inner.canonical(path)) {
            return None;
        }
        self.inner.read_binary(path)
    }

    fn preflight_write(&self, path: &str, file_op: Option<&FileOp>) -> HlResult<()> {
        self.inner.preflight_write(path, file_op)
    }

    fn write_text(&self, path: &str, content: &str) -> HlResult<WriteResult> {
        self.stage(path, Some(content.to_owned()));
        Ok(WriteResult {
            text: content.to_owned(),
        })
    }

    fn delete(&self, path: &str) -> HlResult<()> {
        if !self.exists(path)? {
            return Err(HashlineError::NotFound(path.to_owned()));
        }
        self.stage(path, None);
        Ok(())
    }

    fn move_to(&self, from: &str, to: &str, content: Option<&str>) -> HlResult<()> {
        let dest_canon = self.inner.canonical(to);
        {
            let moves = self
                .moves
                .lock()
                .expect("no code panics while holding the staging lock");
            if let Some(prev) = moves.get(&dest_canon)
                && self.inner.canonical(prev) != self.inner.canonical(from)
            {
                return Err(HashlineError::msg(format!(
                    "Conflicting moves to the same destination: {to}"
                )));
            }
        }
        let text = match content {
            Some(t) => t.to_owned(),
            None => self.read_text(from)?,
        };
        self.stage(to, Some(text));
        self.stage(from, None);
        self.moves
            .lock()
            .expect("no code panics while holding the staging lock")
            .insert(dest_canon, from.to_owned());
        Ok(())
    }

    fn exists(&self, path: &str) -> HlResult<bool> {
        if let Some(staged) = self.lock().get(&self.inner.canonical(path)) {
            return Ok(staged.is_some());
        }
        self.inner.exists(path)
    }

    fn canonical(&self, path: &str) -> String {
        self.inner.canonical(path)
    }

    fn allow_tag_path_recovery(&self, authored: &str, resolved: &str) -> bool {
        self.inner.allow_tag_path_recovery(authored, resolved)
    }
}
