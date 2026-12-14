//! Host-driven session conversation + file-snapshot checkpointing and rewind.
//!
//! Built-in file tools (`Write`, `Edit`, `MultiEdit`, `apply_patch`, `AstEdit`) report exact
//! pre-mutation raw bytes through [`noruma_tool::edit::EditEnv::set_pre_write`]. Each checkpoint
//! records the first pre-mutation snapshot of every file touched after it, deduplicated by
//! SHA-256, so [`crate::Session::rewind`] can deterministically restore conversation state,
//! workspace files, or both without requiring a Git repository.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use chrono::{DateTime, Utc};
use noruma_llm::types::{Message, Usage};
use noruma_tool::edit::PreWriteFn;
use noruma_transcript::{
    CheckpointRecord, FileSnapshotEntry, RewindMode, RewindRecord, generate_session_id,
};
use sha2::{Digest as _, Sha256};

use crate::agentcore::OnWarn;
use crate::error::{AgentError, Result};

/// Default per-file snapshot ceiling (`10 MiB`).
pub const DEFAULT_MAX_CHECKPOINT_FILE_BYTES: usize = 10 * 1024 * 1024;
/// Default maximum checkpoints retained in memory.
pub const DEFAULT_MAX_CHECKPOINTS: usize = 100;

/// Configures automatic and manual session/file checkpointing and [`crate::Session::rewind`].
#[derive(Clone, Debug)]
pub struct CheckpointOptions {
    /// Automatically take a checkpoint before each [`crate::Session::prompt`] turn (default `true`).
    pub auto_checkpoint: bool,
    /// Capture pre-mutation snapshots of files modified by built-in file tools
    /// (`Write`, `Edit`, `MultiEdit`, `apply_patch`, `AstEdit`) (default `true`).
    pub track_files: bool,
    /// Optional directory for content-addressed file snapshot blobs (`<dir>/<sha256>`).
    /// When `None`, blobs stay in memory and are embedded inline in transcript checkpoint records
    /// so sessions can still rewind after resume.
    pub blob_dir: Option<PathBuf>,
    /// Maximum individual file size in bytes to snapshot (`0` = unlimited; default `10 MiB`).
    pub max_file_bytes: usize,
    /// Maximum checkpoints retained in memory (`None` = unlimited; default `Some(100)`).
    pub max_checkpoints: Option<usize>,
}

impl Default for CheckpointOptions {
    fn default() -> Self {
        Self {
            auto_checkpoint: true,
            track_files: true,
            blob_dir: None,
            max_file_bytes: DEFAULT_MAX_CHECKPOINT_FILE_BYTES,
            max_checkpoints: Some(DEFAULT_MAX_CHECKPOINTS),
        }
    }
}

/// Public read-only summary of one session checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointSummary {
    pub id: String,
    pub label: String,
    pub index: usize,
    pub created_at: DateTime<Utc>,
    pub message_count: usize,
    pub model: String,
    pub usage: Usage,
    /// Files modified after this checkpoint (captured for rewind).
    pub touched_files: Vec<PathBuf>,
}

/// Result returned by [`crate::Session::rewind`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RewindReport {
    pub checkpoint_id: String,
    pub mode: RewindMode,
    pub truncated_messages: usize,
    /// Pre-existing files restored to their pre-checkpoint bytes.
    pub restored_files: Vec<PathBuf>,
    /// Files created after the checkpoint that were removed.
    pub deleted_files: Vec<PathBuf>,
    /// Files that could not be restored `(path, reason)`.
    pub skipped_files: Vec<(PathBuf, String)>,
}

#[derive(Clone, Debug)]
struct TrackedFile {
    path: PathBuf,
    sha256: Option<String>,
    mode: Option<u32>,
}

#[derive(Clone, Debug)]
struct CheckpointEntry {
    base: Option<Arc<Vec<Message>>>,
    persisted: bool,
    id: String,
    label: String,
    index: usize,
    created_at: DateTime<Utc>,
    message_count: usize,
    model: String,
    usage: Usage,
    files: Vec<TrackedFile>,
    flushed_files: usize,
}

impl CheckpointEntry {
    fn summary(&self) -> CheckpointSummary {
        CheckpointSummary {
            id: self.id.clone(),
            label: self.label.clone(),
            index: self.index,
            created_at: self.created_at,
            message_count: self.message_count,
            model: self.model.clone(),
            usage: self.usage,
            touched_files: self.files.iter().map(|f| f.path.clone()).collect(),
        }
    }
}

#[derive(Default)]
struct CheckpointState {
    entries: Vec<CheckpointEntry>,
    blobs: HashMap<String, Vec<u8>>,
    next_index: usize,
}

impl CheckpointState {
    fn reclaim(&mut self) {
        if self.blobs.is_empty() {
            return;
        }
        let live: HashSet<_> = self
            .entries
            .iter()
            .flat_map(|e| &e.files)
            .filter_map(|f| f.sha256.as_deref())
            .collect();
        self.blobs
            .retain(|digest, _| live.contains(digest.as_str()));
    }
}

pub(crate) struct RewindPlan {
    pub(crate) message_count: usize,
    pub(crate) model: String,
    pub(crate) base: Option<Arc<Vec<Message>>>,
    pub(crate) report: RewindReport,
    pub(crate) record: RewindRecord,
}

pub(crate) struct CheckpointManager {
    cfg: CheckpointOptions,
    on_warn: Option<OnWarn>,
    state: Mutex<CheckpointState>,
}

impl CheckpointManager {
    pub(crate) fn new(cfg: CheckpointOptions, on_warn: Option<OnWarn>) -> Arc<Self> {
        Arc::new(Self {
            cfg,
            on_warn,
            state: Mutex::new(CheckpointState::default()),
        })
    }

    pub(crate) const fn auto_checkpoint(&self) -> bool {
        self.cfg.auto_checkpoint
    }

    pub(crate) const fn track_files(&self) -> bool {
        self.cfg.track_files
    }

    fn warn(&self, msg: &str) {
        if let Some(f) = &self.on_warn {
            f(&format!("agentcore: checkpoint: {msg}"));
        }
    }

    /// Returns a [`PreWriteFn`] capturing first-write-wins raw file bytes into the active
    /// checkpoint.
    pub(crate) fn pre_write_hook(self: &Arc<Self>) -> PreWriteFn {
        let mgr = Arc::clone(self);
        Arc::new(
            move |path: &Path, before: Option<&[u8]>, mode: Option<u32>| {
                mgr.record_pre_write(path, before, mode);
            },
        )
    }

    fn record_pre_write(&self, path: &Path, before: Option<&[u8]>, mode: Option<u32>) {
        let mut st = self.state.lock().expect("checkpoint state lock");
        let Some(active) = st.entries.last_mut() else {
            return;
        };
        if active.files.iter().any(|f| f.path == path) {
            return;
        }
        let tracked = match before {
            Some(bytes) => {
                if self.cfg.max_file_bytes > 0 && bytes.len() > self.cfg.max_file_bytes {
                    drop(st);
                    self.warn(&format!(
                        "skipping snapshot of {} ({} bytes exceeds max_file_bytes={})",
                        path.display(),
                        bytes.len(),
                        self.cfg.max_file_bytes
                    ));
                    return;
                }
                let digest = sha256_hex(bytes);
                if let Some(dir) = &self.cfg.blob_dir
                    && let Err(e) = persist_blob(dir, &digest, bytes)
                {
                    drop(st);
                    self.warn(&format!(
                        "failed to write blob {} for {}: {e}",
                        digest,
                        path.display()
                    ));
                    return;
                }
                if self.cfg.blob_dir.is_none() {
                    st.blobs
                        .entry(digest.clone())
                        .or_insert_with(|| bytes.to_vec());
                }
                TrackedFile {
                    path: path.to_path_buf(),
                    sha256: Some(digest),
                    mode,
                }
            }
            None => TrackedFile {
                path: path.to_path_buf(),
                sha256: None,
                mode: None,
            },
        };
        if let Some(active) = st.entries.last_mut() {
            active.files.push(tracked);
        }
    }

    /// Creates a new checkpoint at the current conversation state.
    pub(crate) fn create(
        &self,
        label: String,
        message_count: usize,
        model: String,
        usage: Usage,
    ) -> (CheckpointSummary, CheckpointRecord) {
        let mut st = self.state.lock().expect("checkpoint state lock");
        let index = st.next_index;
        st.next_index = st.next_index.saturating_add(1);
        let id = format!("cp_{index}_{}", &generate_session_id()[..8]);
        let entry = CheckpointEntry {
            base: None,
            persisted: false,
            id: id.clone(),
            label: label.clone(),
            index,
            created_at: Utc::now(),
            message_count,
            model: model.clone(),
            usage,
            files: Vec::new(),
            flushed_files: 0,
        };
        let summary = entry.summary();
        let record = CheckpointRecord {
            id,
            label,
            index,
            message_count,
            model,
            usage,
            files: Vec::new(),
        };
        st.entries.push(entry);
        let drop_n = self.first_retained(st.entries.len());
        if drop_n > 0 {
            st.entries.drain(..drop_n);
            st.reclaim();
        }
        (summary, record)
    }

    /// Extracts any file snapshots added to the active checkpoint since the last transcript flush.
    pub(crate) fn take_unflushed_delta(&self) -> Option<CheckpointRecord> {
        let mut st = self.state.lock().expect("checkpoint state lock");
        let active_idx = st.entries.len().checked_sub(1)?;
        let flushed = st.entries[active_idx].flushed_files;
        let total = st.entries[active_idx].files.len();
        if flushed >= total {
            return None;
        }
        let inline = self.cfg.blob_dir.is_none();
        let end = if inline { flushed + 1 } else { total };
        let mut files = Vec::with_capacity(end - flushed);
        for f in &st.entries[active_idx].files[flushed..end] {
            let content_b64 = if inline
                && let Some(digest) = &f.sha256
                && let Some(bytes) = st.blobs.get(digest)
            {
                Some(base64::engine::general_purpose::STANDARD.encode(bytes))
            } else {
                None
            };
            files.push(FileSnapshotEntry {
                path: f.path.to_string_lossy().into_owned(),
                sha256: f.sha256.clone(),
                content_b64,
                mode: f.mode,
            });
        }
        st.entries[active_idx].flushed_files = end;
        let active = &st.entries[active_idx];
        Some(CheckpointRecord {
            id: active.id.clone(),
            label: active.label.clone(),
            index: active.index,
            message_count: active.message_count,
            model: active.model.clone(),
            usage: active.usage,
            files,
        })
    }

    /// Lists all active checkpoints in chronological order.
    pub(crate) fn list(&self) -> Vec<CheckpointSummary> {
        let st = self.state.lock().expect("checkpoint state lock");
        st.entries.iter().map(CheckpointEntry::summary).collect()
    }

    /// Clears all in-memory checkpoints and cached blobs.
    pub(crate) fn clear(&self) {
        let mut st = self.state.lock().expect("checkpoint state lock");
        st.entries.clear();
        st.blobs.clear();
        st.next_index = 0;
    }

    /// Share the pre-compaction conversation across checkpoints whose offsets refer to it.
    pub(crate) fn freeze(&self, base: &Arc<Vec<Message>>) {
        let mut st = self.state.lock().expect("checkpoint state lock");
        for entry in &mut st.entries {
            if !entry.persisted && entry.base.is_none() {
                entry.base = Some(Arc::clone(base));
            }
        }
    }
    pub(crate) fn persisted(&self, id: &str) -> bool {
        self.state
            .lock()
            .expect("checkpoint state lock")
            .entries
            .iter()
            .any(|e| e.id == id && e.persisted)
    }
    fn first_retained(&self, len: usize) -> usize {
        self.cfg
            .max_checkpoints
            .filter(|&n| n > 0)
            .map_or(0, |cap| len.saturating_sub(cap))
    }
    pub(crate) fn flush_files(&self, w: &noruma_transcript::Writer) {
        while let Some(delta) = self.take_unflushed_delta() {
            w.record_checkpoint(&delta);
        }
    }
    pub(crate) fn limit(&self) -> Option<usize> {
        self.cfg.max_checkpoints
    }
    pub(crate) fn hydrate(&self, records: Vec<CheckpointRecord>) {
        let mut st = self.state.lock().expect("checkpoint state lock");
        st.entries.clear();
        st.blobs.clear();
        let mut max_next = 0usize;
        for rec in records {
            max_next = max_next.max(rec.index.saturating_add(1));
            let mut files = Vec::with_capacity(rec.files.len());
            for f in rec.files {
                if let (Some(digest), Some(b64)) = (&f.sha256, &f.content_b64)
                    && !st.blobs.contains_key(digest)
                    && let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(b64)
                {
                    st.blobs.insert(digest.clone(), bytes);
                }
                files.push(TrackedFile {
                    path: PathBuf::from(f.path),
                    sha256: f.sha256,
                    mode: f.mode,
                });
            }
            let flushed_files = files.len();
            st.entries.push(CheckpointEntry {
                base: None,
                persisted: true,
                id: rec.id,
                label: rec.label,
                index: rec.index,
                created_at: Utc::now(),
                message_count: rec.message_count,
                model: rec.model,
                usage: rec.usage,
                files,
                flushed_files,
            });
        }
        st.next_index = max_next;
    }

    /// Executes file restoration (when `mode != ConversationOnly`), trims checkpoints according
    /// to `mode`, and returns the metadata needed for [`crate::Session::rewind`].
    pub(crate) fn rewind(
        &self,
        checkpoint_id: &str,
        mode: RewindMode,
        current_msg_len: usize,
    ) -> Result<RewindPlan> {
        let mut st = self.state.lock().expect("checkpoint state lock");
        let Some(pos) = st.entries.iter().position(|e| e.id == checkpoint_id) else {
            return Err(AgentError::CheckpointNotFound(checkpoint_id.to_owned()));
        };
        let target_message_count = st.entries[pos].message_count;
        let target_model = st.entries[pos].model.clone();
        let base = st.entries[pos].base.clone();

        let mut restored_files = Vec::new();
        let mut deleted_files = Vec::new();
        let mut skipped_files = Vec::new();

        if mode != RewindMode::ConversationOnly {
            // Walk newest -> oldest down to `pos` inclusive so the earliest pre-mutation state
            // recorded at or after `pos` wins for each touched path.
            let mut desired: BTreeMap<PathBuf, (Option<String>, Option<u32>)> = BTreeMap::new();
            for entry in st.entries[pos..].iter().rev() {
                for f in &entry.files {
                    desired.insert(f.path.clone(), (f.sha256.clone(), f.mode));
                }
            }
            // Remove descendants before restoring a file at an ancestor. Never recursively
            // remove a directory: untracked entries must cause a retryable skip.
            for (path, (digest, _)) in desired.iter().rev() {
                if digest.is_some() {
                    continue;
                }
                match fs::remove_file(path) {
                    Ok(()) => deleted_files.push(path.clone()),
                    Err(e)
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                        ) => {}
                    Err(e) => {
                        skipped_files.push((path.clone(), format!("remove failed: {e}")));
                        continue;
                    }
                }
                if let Some(root) = path
                    .ancestors()
                    .skip(1)
                    .find(|p| desired.get(*p).is_some_and(|(d, _)| d.is_some()))
                {
                    for parent in path.ancestors().skip(1) {
                        if parent == root {
                            break;
                        }
                        if fs::remove_dir(parent).is_err() {
                            break;
                        }
                    }
                }
            }
            for (path, (digest, file_mode)) in desired {
                let Some(digest) = digest else {
                    continue;
                };
                let disk;
                let bytes = if let Some(bytes) = st.blobs.get(&digest) {
                    Some(bytes.as_slice())
                } else {
                    disk = self
                        .cfg
                        .blob_dir
                        .as_deref()
                        .and_then(|dir| read_blob(dir, &digest).ok());
                    disk.as_deref()
                };
                let Some(bytes) = bytes else {
                    skipped_files.push((path, format!("snapshot blob {digest} missing")));
                    continue;
                };
                if let Some(parent) = path.parent()
                    && !parent.as_os_str().is_empty()
                    && let Err(e) = fs::create_dir_all(parent)
                {
                    skipped_files.push((path, format!("mkdir failed: {e}")));
                    continue;
                }
                if path.is_dir()
                    && let Err(e) = fs::remove_dir(&path)
                {
                    skipped_files.push((path, format!("remove directory failed: {e}")));
                    continue;
                }
                if let Err(e) = fs::write(&path, bytes) {
                    skipped_files.push((path, format!("write failed: {e}")));
                    continue;
                }
                if let Some(m) = file_mode {
                    apply_unix_mode(&path, m);
                }
                restored_files.push(path);
            }
        }

        if mode != RewindMode::ConversationOnly {
            for cp in &mut st.entries[pos..] {
                cp.files
                    .retain(|f| skipped_files.iter().any(|(p, _)| *p == f.path));
                cp.flushed_files = cp.files.len();
            }
        }
        if mode != RewindMode::FilesOnly {
            let later = st.entries.split_off(pos + 1);
            let target = &mut st.entries[pos];
            for cp in later {
                for f in cp.files {
                    if !target.files.iter().any(|old| old.path == f.path) {
                        target.files.push(f);
                    }
                }
            }
            target.flushed_files = target.files.len();
        }

        st.reclaim();
        let truncated_messages = if mode == RewindMode::FilesOnly {
            0
        } else {
            current_msg_len.saturating_sub(target_message_count)
        };
        let record = RewindRecord {
            reset: false,
            skipped_files: skipped_files
                .iter()
                .map(|(p, _)| p.to_string_lossy().into_owned())
                .collect(),
            checkpoint_id: checkpoint_id.to_owned(),
            mode,
            restored_files: restored_files
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            deleted_files: deleted_files
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            truncated_messages,
        };
        let report = RewindReport {
            checkpoint_id: checkpoint_id.to_owned(),
            mode,
            truncated_messages,
            restored_files,
            deleted_files,
            skipped_files,
        };
        Ok(RewindPlan {
            message_count: target_message_count,
            model: target_model,
            base,
            report,
            record,
        })
    }
}

/// Builds a compact single-line label from a user prompt.
pub(crate) fn prompt_checkpoint_label(input: &str) -> String {
    let clean: String = input
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(80)
        .collect();
    if clean.is_empty() {
        "turn".to_owned()
    } else {
        clean
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn persist_blob(dir: &Path, digest: &str, bytes: &[u8]) -> std::io::Result<()> {
    let dest = dir.join(digest);
    if dest.exists() {
        return Ok(());
    }
    fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(
        "{digest}.tmp.{}.{}",
        std::process::id(),
        generate_session_id()
    ));
    fs::write(&tmp, bytes)?;
    match fs::rename(&tmp, &dest) {
        Ok(()) => Ok(()),
        Err(e) if dest.exists() => {
            let _ = fs::remove_file(&tmp);
            let _ = e;
            Ok(())
        }
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(e)
        }
    }
}

fn read_blob(dir: &Path, digest: &str) -> std::io::Result<Vec<u8>> {
    fs::read(dir.join(digest))
}

#[cfg(unix)]
fn apply_unix_mode(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt as _;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
}

#[cfg(test)]
#[test]
fn retained_bytes_follow_live_digests() {
    for cap in [1, 2] {
        let ck = CheckpointManager::new(
            CheckpointOptions {
                max_checkpoints: Some(cap),
                ..Default::default()
            },
            None,
        );
        let path = std::env::temp_dir().join(generate_session_id());
        let bytes = || {
            ck.state
                .lock()
                .unwrap()
                .blobs
                .values()
                .map(Vec::len)
                .sum::<usize>()
        };
        for i in 0..100u8 {
            let (cp, _) = ck.create(String::new(), 0, String::new(), Usage::default());
            let original = vec![i / 2; 4096];
            ck.record_pre_write(&path, Some(&original), None);
            assert!(bytes() <= cap * 4096);
            if i == 99 {
                assert_eq!(bytes(), 4096);
                ck.rewind(&cp.id, RewindMode::Both, 0).unwrap();
                assert_eq!(std::fs::read(&path).unwrap(), original);
                std::fs::remove_file(&path).unwrap();
                assert_eq!(bytes(), (cap - 1) * 4096);
            }
        }
    }
}

#[cfg(not(unix))]
fn apply_unix_mode(_path: &Path, _mode: u32) {}
