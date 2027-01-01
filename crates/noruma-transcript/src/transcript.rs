//! Append-only session transcript storage and resume.
//!
//! [`Store`] fronts one backend: JSONL files ([`JsonlStore`], the zero-dependency default) or,
//! behind the `sqlite` / `postgres` features, an SQL database. A resume only materializes the
//! main chain from its last compaction boundary on ([`Resumed`]).

use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use chrono::{DateTime, SecondsFormat, Utc};
use noruma_llm::boundary::{BoundaryMeta, is_boundary_marker};
use noruma_llm::types::{ContentBlock, Message, Usage};
use serde::{Deserialize, Serialize};

pub use crate::error::{Result, TranscriptError};
use crate::jsonl::{JsonlStore, write_unit};
#[cfg(any(feature = "sqlite", feature = "postgres"))]
use crate::sql::{Op, Row, SqlStore};

/// Discriminator of a transcript [`Record`].
///
/// Serializes as `"message"`, `"boundary"`, `"ttsr_injection"`, `"fork"`, `"model"`,
/// `"checkpoint"`, or `"rewind"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordKind {
    /// A conversation message.
    #[default]
    Message,
    /// A compaction boundary (skipped by [`messages`]); a resume starts after the last one.
    Boundary,
    /// A TTSR rule injection audit record (skipped by [`messages`], restored on resume).
    TtsrInjection,
    /// Closing record of a forked session's copied history ([`Store::fork`]).
    Fork,
    /// A model switch (skipped by [`messages`]); a resume restores the last one.
    Model,
    /// A session/file checkpoint snapshot (or incremental file-delta update for an existing id).
    Checkpoint,
    /// A session/file rewind operation; conversation rewinds reset the active resume tail.
    Rewind,
}

impl RecordKind {
    /// Wire string representation of this record kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Message => "message",
            Self::Boundary => "boundary",
            Self::TtsrInjection => "ttsr_injection",
            Self::Fork => "fork",
            Self::Model => "model",
            Self::Checkpoint => "checkpoint",
            Self::Rewind => "rewind",
        }
    }
}

/// Controls which state [`RecordKind::Rewind`] and session rewind restore.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewindMode {
    /// Restore conversation history only; leave workspace files untouched.
    ConversationOnly,
    /// Restore workspace files only; keep conversation history intact.
    FilesOnly,
    /// Restore both conversation history and workspace files.
    #[default]
    Both,
}

/// Pre-mutation state of one file captured after a checkpoint.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FileSnapshotEntry {
    /// Cleaned file path on disk.
    pub path: String,
    /// SHA-256 hex digest of pre-mutation bytes, or `None` when the file did not exist yet.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Optional inline base64 bytes (used when no external blob directory is configured).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_b64: Option<String>,
    /// Original Unix permission bits, if captured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<u32>,
}

/// Metadata persisted for a [`RecordKind::Checkpoint`] record.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CheckpointRecord {
    /// Unique checkpoint identifier.
    pub id: String,
    /// Human-readable label (e.g. turn prompt preview or host label).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub label: String,
    /// Monotonic 0-based checkpoint sequence number within the session.
    pub index: usize,
    /// Number of messages in the session history when the checkpoint was created.
    pub message_count: usize,
    /// Active model key when the checkpoint was created.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub model: String,
    /// Cumulative usage snapshot when the checkpoint was created.
    pub usage: Usage,
    /// Pre-mutation file states captured for edits occurring after this checkpoint.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<FileSnapshotEntry>,
}

/// Metadata persisted for a [`RecordKind::Rewind`] record.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RewindRecord {
    /// Snapshot paths still pending after a failed restore.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub skipped_files: Vec<String>,
    /// A session reset discards the previous checkpoint chain.
    pub reset: bool,
    /// Target checkpoint id rewound to.
    pub checkpoint_id: String,
    /// What was restored.
    pub mode: RewindMode,
    /// Existing files overwritten with their pre-checkpoint contents.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub restored_files: Vec<String>,
    /// Files created after the checkpoint that were removed.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub deleted_files: Vec<String>,
    /// Number of trailing conversation messages dropped (0 for [`RewindMode::FilesOnly`]).
    pub truncated_messages: usize,
}

impl fmt::Display for RecordKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(b: &bool) -> bool {
    !*b
}

/// One transcript record (one JSONL line, one SQL row).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Record {
    /// 32 random hex digits.
    pub uuid: String,
    /// Previous record UUID in the chain, or `""` for the first.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub parent_uuid: String,
    /// Session identifier.
    pub session_id: String,
    /// Set on subagent sidechains.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub agent_id: String,
    /// True for subagent sidechain records.
    #[serde(skip_serializing_if = "is_false")]
    pub is_sidechain: bool,
    /// UTC RFC3339 timestamp with fractional seconds trimmed.
    pub timestamp: String,
    /// Record kind (`"message"`, `"boundary"`, `"ttsr_injection"`, `"fork"`, or `"model"`).
    #[serde(rename = "type")]
    pub kind: RecordKind,
    /// Message payload (omitted when `None`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<Message>,
    /// Token usage (assistant turns).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Boundary metadata when `kind` is [`RecordKind::Boundary`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boundary: Option<BoundaryMeta>,
    /// Injected TTSR rule names when `kind` is [`RecordKind::TtsrInjection`].
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub injected_rules: Vec<String>,
    /// Model key when `kind` is [`RecordKind::Model`].
    #[serde(skip_serializing_if = "String::is_empty")]
    pub model: String,
    /// Source session id when `kind` is [`RecordKind::Fork`].
    #[serde(skip_serializing_if = "String::is_empty")]
    pub parent_session: String,
    /// Checkpoint snapshot metadata when `kind` is [`RecordKind::Checkpoint`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<CheckpointRecord>,
    /// Rewind audit/boundary metadata when `kind` is [`RecordKind::Rewind`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rewind: Option<RewindRecord>,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_empty_str(s: &&str) -> bool {
    s.is_empty()
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_empty_slice(s: &&[String]) -> bool {
    s.is_empty()
}

/// Borrowing mirror of [`Record`] (same field order and skip rules) so a write never clones the
/// message.
#[derive(Serialize)]
struct RecordRef<'a> {
    uuid: &'a str,
    #[serde(skip_serializing_if = "is_empty_str")]
    parent_uuid: &'a str,
    session_id: &'a str,
    #[serde(skip_serializing_if = "is_empty_str")]
    agent_id: &'a str,
    #[serde(skip_serializing_if = "is_false")]
    is_sidechain: bool,
    timestamp: &'a str,
    #[serde(rename = "type")]
    kind: RecordKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<&'a Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    boundary: Option<&'a BoundaryMeta>,
    #[serde(skip_serializing_if = "is_empty_slice")]
    injected_rules: &'a [String],
    #[serde(skip_serializing_if = "is_empty_str")]
    model: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    checkpoint: Option<&'a CheckpointRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rewind: Option<&'a RewindRecord>,
}

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock()
        .expect("transcript lock: no code panics while holding it")
}

/// Appends the unseen non-empty names of `names` to `dst`, keeping first-seen order.
pub(crate) fn push_rules(dst: &mut Vec<String>, names: &[String]) {
    for name in names {
        if !name.is_empty() && !dst.contains(name) {
            dst.push(name.clone());
        }
    }
}

/// Listing preview of a message: its trimmed text, at most 200 chars.
pub(crate) fn preview_of(m: &Message) -> String {
    let mut texts = m.blocks().iter().filter_map(ContentBlock::as_text);
    if let Some(only) = texts.next()
        && texts.next().is_none()
    {
        return only.trim().chars().take(200).collect();
    }
    m.text().trim().chars().take(200).collect()
}

/// What a resume needs; history before the last compaction boundary is never materialized.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Resumed {
    /// Messages from the last boundary marker on; every message when there is none.
    pub messages: Vec<Message>,
    /// Usage summed over the whole chain.
    pub usage: Usage,
    /// Injected TTSR rule names over the whole chain, first-seen order.
    pub injected_rules: Vec<String>,
    /// UUID of the last record, `""` for a missing session.
    pub last_uuid: String,
    /// Model key of the last model record over the whole chain; `""` when none (or when the
    /// last switch was to the unnamed provider).
    pub model: String,
    /// Distinguishes a switch back to the unnamed provider from no model record.
    pub model_recorded: bool,
    /// Populated only by resume_with_checkpoints.
    pub checkpoints: Vec<CheckpointRecord>,
}

/// One main chain in [`Store::list_sessions`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SessionInfo {
    /// Session identifier.
    pub session_id: String,
    /// Timestamp of the first record, Unix milliseconds.
    pub created_at_ms: i64,
    /// Timestamp of the last record, Unix milliseconds.
    pub updated_at_ms: i64,
    /// Records in the main chain.
    pub records: u64,
    /// Text of the first user message, at most 200 chars.
    pub preview: String,
    /// Usage summed over the main chain.
    pub usage: Usage,
    /// Source session of the latest fork marker, `""` unless forked.
    pub parent_session: String,
}

/// Session transcripts on one backend.
pub struct Store {
    backend: Backend,
}

enum Backend {
    Jsonl(Arc<JsonlStore>),
    #[cfg(any(feature = "sqlite", feature = "postgres"))]
    Sql(SqlStore),
}

impl fmt::Debug for Store {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.backend {
            Backend::Jsonl(j) => f.debug_tuple("Store").field(j).finish(),
            #[cfg(any(feature = "sqlite", feature = "postgres"))]
            Backend::Sql(s) => f.debug_tuple("Store").field(&s.kind()).finish(),
        }
    }
}

/// Runs blocking file I/O off the async worker threads.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| TranscriptError::Message(format!("transcript: load task failed: {e}")))
}

fn not_found(session_id: &str) -> TranscriptError {
    TranscriptError::NotFound(format!("transcript: session {session_id:?} not found"))
}

impl Store {
    /// Opens a JSONL store rooted at `dir` (created lazily on first write).
    #[must_use]
    pub fn open(dir: impl Into<PathBuf>) -> Self {
        Self {
            backend: Backend::Jsonl(Arc::new(JsonlStore::new(dir))),
        }
    }

    /// Opens (creating if missing) an SQLite database at `path`: parent directory `0700`, file
    /// `0600`, WAL journal.
    #[cfg(feature = "sqlite")]
    pub async fn open_sqlite(path: impl AsRef<Path>) -> Result<Self> {
        let s = crate::sql::sqlite::SqliteStore::open(path.as_ref()).await?;
        Ok(Self {
            backend: Backend::Sql(SqlStore::Sqlite(s)),
        })
    }

    /// Uses an existing SQLite pool, creating the transcript tables if missing.
    #[cfg(feature = "sqlite")]
    pub async fn from_sqlite_pool(pool: sqlx::SqlitePool) -> Result<Self> {
        let s = crate::sql::sqlite::SqliteStore::from_pool(pool).await?;
        Ok(Self {
            backend: Backend::Sql(SqlStore::Sqlite(s)),
        })
    }

    /// Connects to PostgreSQL with a URL `dsn` and keeps the tables in `schema` (`""` means
    /// `public`; otherwise `[A-Za-z_][A-Za-z0-9_]*`, at most 63 chars), creating them if
    /// missing. Errors never echo the DSN.
    #[cfg(feature = "postgres")]
    pub async fn open_postgres(dsn: &str, schema: &str) -> Result<Self> {
        let s = crate::sql::postgres::PgStore::open(dsn, schema).await?;
        Ok(Self {
            backend: Backend::Sql(SqlStore::Postgres(s)),
        })
    }

    /// Uses an existing PostgreSQL pool; `schema` as for [`Store::open_postgres`].
    #[cfg(feature = "postgres")]
    pub async fn from_pg_pool(pool: sqlx::PgPool, schema: &str) -> Result<Self> {
        let s = crate::sql::postgres::PgStore::from_pool(pool, schema).await?;
        Ok(Self {
            backend: Backend::Sql(SqlStore::Postgres(s)),
        })
    }

    /// Creates a writer for a fresh chain: the main chain for `agent_id == ""`, a subagent
    /// sidechain otherwise. On an SQL backend the writes go through an ordered background
    /// queue on the runtime that opened the store; [`Writer::flush`] waits for it.
    #[must_use]
    pub fn new_writer(&self, session_id: &str, agent_id: &str) -> Writer {
        let err = Arc::new(Mutex::new(None));
        let sink = match &self.backend {
            Backend::Jsonl(j) => Sink::Jsonl {
                store: Arc::clone(j),
                path: j.chain_path(session_id, agent_id),
            },
            #[cfg(any(feature = "sqlite", feature = "postgres"))]
            Backend::Sql(s) => Sink::Sql(s.spawn_writer(session_id, agent_id, Arc::clone(&err))),
        };
        Writer {
            sink,
            session_id: session_id.to_owned(),
            agent_id: agent_id.to_owned(),
            is_sidechain: !agent_id.is_empty(),
            state: Mutex::new(WriterState {
                preview_sent: !agent_id.is_empty(),
                ..WriterState::default()
            }),
            err,
            now: Box::new(Utc::now),
        }
    }

    /// Creates a writer continuing the main chain after `last_uuid`.
    #[must_use]
    pub fn resume_writer(&self, session_id: &str, last_uuid: &str) -> Writer {
        let w = self.new_writer(session_id, "");
        {
            let mut st = lock(&w.state);
            last_uuid.clone_into(&mut st.last);
            // Leave `preview_sent = false`: `Head::apply` preserves any existing non-empty
            // preview, while a resumed chain that had no user message yet still gets one.
            st.preview_sent = false;
        }
        w
    }

    /// Appends `recs` unchanged to a chain (`agent_id == ""` for the main chain) as one write.
    pub async fn append(&self, session_id: &str, agent_id: &str, recs: &[Record]) -> Result<()> {
        match &self.backend {
            Backend::Jsonl(j) => {
                let j = Arc::clone(j);
                let path = j.chain_path(session_id, agent_id);
                let recs = recs.to_vec();
                blocking(move || j.append(&path, &recs)).await?
            }
            #[cfg(any(feature = "sqlite", feature = "postgres"))]
            Backend::Sql(s) => s.append(session_id, agent_id, recs).await,
        }
    }

    async fn append_if_empty(
        &self,
        session_id: &str,
        agent_id: &str,
        recs: &[Record],
    ) -> Result<bool> {
        match &self.backend {
            Backend::Jsonl(j) => {
                let j = Arc::clone(j);
                let path = j.chain_path(session_id, agent_id);
                let recs = recs.to_vec();
                blocking(move || j.append_if_empty(&path, &recs)).await?
            }
            #[cfg(any(feature = "sqlite", feature = "postgres"))]
            Backend::Sql(s) => s.append_if_empty(session_id, agent_id, recs).await,
        }
    }

    /// Loads every record of a chain (`agent_id == ""` for the main chain). A missing chain is
    /// empty. On failure returns [`TranscriptError::Load`] carrying any records decoded prior to
    /// the error.
    pub async fn load(&self, session_id: &str, agent_id: &str) -> Result<Vec<Record>> {
        match &self.backend {
            Backend::Jsonl(j) => {
                let j = Arc::clone(j);
                let path = j.chain_path(session_id, agent_id);
                blocking(move || j.load(&path))
                    .await
                    .map_err(|err| err.into_load(Vec::new()))?
            }
            #[cfg(any(feature = "sqlite", feature = "postgres"))]
            Backend::Sql(s) => s.load(session_id, agent_id).await,
        }
    }

    /// The main chain from its last compaction boundary on, plus whole-chain totals.
    pub async fn resume(&self, session_id: &str) -> Result<Resumed> {
        self.resume_inner(session_id, None).await
    }

    /// Restore the active checkpoint ledger without loading historical message payloads.
    pub async fn resume_with_checkpoints(
        &self,
        session_id: &str,
        max: Option<usize>,
    ) -> Result<Resumed> {
        self.resume_inner(session_id, Some(max.unwrap_or(0))).await
    }

    async fn resume_inner(&self, session_id: &str, checkpoints: Option<usize>) -> Result<Resumed> {
        match &self.backend {
            Backend::Jsonl(j) => {
                let (j, sid) = (Arc::clone(j), session_id.to_owned());
                blocking(move || j.resume(&sid, checkpoints)).await?
            }
            #[cfg(any(feature = "sqlite", feature = "postgres"))]
            Backend::Sql(s) => s.resume(session_id, checkpoints).await,
        }
    }

    /// Subagent ids with a sidechain under `session_id`, sorted.
    pub async fn agent_ids(&self, session_id: &str) -> Result<Vec<String>> {
        match &self.backend {
            Backend::Jsonl(j) => {
                let (j, sid) = (Arc::clone(j), session_id.to_owned());
                blocking(move || j.agent_ids(&sid)).await?
            }
            #[cfg(any(feature = "sqlite", feature = "postgres"))]
            Backend::Sql(s) => s.agent_ids(session_id).await,
        }
    }

    /// Main chains, newest first; `None` returns all sessions.
    pub async fn list_sessions(&self, limit: Option<usize>) -> Result<Vec<SessionInfo>> {
        match &self.backend {
            Backend::Jsonl(j) => {
                let j = Arc::clone(j);
                blocking(move || j.list(limit)).await?
            }
            #[cfg(any(feature = "sqlite", feature = "postgres"))]
            Backend::Sql(s) => s.list(limit).await,
        }
    }

    /// Copies the main chain up to and including the message record `at_uuid` (all of it for
    /// `None`) into the empty session `new_session_id`, closed by a [`RecordKind::Fork`] record.
    /// Sidechains are not copied. Returns the number of records copied.
    pub async fn fork(
        &self,
        session_id: &str,
        at_uuid: Option<&str>,
        new_session_id: &str,
    ) -> Result<usize> {
        let mut recs = self
            .load(session_id, "")
            .await
            .map_err(TranscriptError::into_inner)?;
        if recs.is_empty() {
            return Err(not_found(session_id));
        }
        if let Some(u) = at_uuid {
            let Some(i) = recs.iter().position(|r| r.uuid == u) else {
                return Err(TranscriptError::NotFound(format!(
                    "transcript: record {u:?} not found in session {session_id:?}"
                )));
            };
            let r = &recs[i];
            if r.kind != RecordKind::Message || r.message.as_ref().is_none_or(is_boundary_marker) {
                return Err(TranscriptError::InvalidInput(
                    "transcript: cannot fork at a non-message or compaction-boundary record".into(),
                ));
            }
            recs.truncate(i + 1);
        }
        let copied = recs.len();
        for r in &mut recs {
            new_session_id.clone_into(&mut r.session_id);
        }
        let parent_uuid = recs.last().map_or_default(|r| r.uuid.clone());
        recs.push(Record {
            uuid: new_id(),
            parent_uuid,
            session_id: new_session_id.to_owned(),
            timestamp: format_ts(Utc::now()),
            kind: RecordKind::Fork,
            parent_session: session_id.to_owned(),
            ..Record::default()
        });
        if !self.append_if_empty(new_session_id, "", &recs).await? {
            return Err(TranscriptError::InvalidInput(format!(
                "transcript: session {new_session_id:?} already exists"
            )));
        }
        Ok(copied)
    }

    /// Reconstructs active checkpoints for `session_id` by merging incremental file-delta records
    /// and trimming checkpoints invalidated by prior rewinds.
    pub async fn checkpoints(&self, session_id: &str) -> Result<Vec<CheckpointRecord>> {
        let recs = self
            .load(session_id, "")
            .await
            .map_err(TranscriptError::into_inner)?;
        Ok(reconstruct_checkpoints(&recs))
    }

    /// Copies the main chain and sidechains of `session_id` from `src`, skipping chains already
    /// present here. Each chain lands in one write, so a failed import is safe to rerun.
    /// Returns the number of records copied.
    pub async fn import_session(&self, src: &Store, session_id: &str) -> Result<usize> {
        let main = src
            .load(session_id, "")
            .await
            .map_err(TranscriptError::into_inner)?;
        if main.is_empty() {
            return Err(not_found(session_id));
        }
        let mut copied = self.import_chain(session_id, "", &main).await?;
        for agent_id in src.agent_ids(session_id).await? {
            let recs = src
                .load(session_id, &agent_id)
                .await
                .map_err(TranscriptError::into_inner)?;
            copied += self.import_chain(session_id, &agent_id, &recs).await?;
        }
        Ok(copied)
    }

    async fn import_chain(
        &self,
        session_id: &str,
        agent_id: &str,
        recs: &[Record],
    ) -> Result<usize> {
        if recs.is_empty() {
            return Ok(0);
        }
        if !self.append_if_empty(session_id, agent_id, recs).await? {
            return Ok(0);
        }
        Ok(recs.len())
    }
}

/// Reconstructs the active checkpoint list from a transcript record slice.
///
/// Multiple [`RecordKind::Checkpoint`] records with the same `id` merge their file entries
/// (first-recorded pre-mutation state wins per path). [`RecordKind::Rewind`] records trim
/// checkpoints or clear restored file deltas according to [`RewindMode`].
#[must_use]
pub fn reconstruct_checkpoints(recs: &[Record]) -> Vec<CheckpointRecord> {
    reconstruct_checkpoints_bounded(recs, None)
}
/// Replay the live retention policy before each rewind, so evicted checkpoints stay evicted.
#[must_use]
pub fn reconstruct_checkpoints_bounded(
    recs: &[Record],
    max: Option<usize>,
) -> Vec<CheckpointRecord> {
    let mut out: Vec<CheckpointRecord> = Vec::new();
    for r in recs {
        replay_checkpoint(&mut out, r, max);
    }
    out
}

pub(crate) fn replay_checkpoint(out: &mut Vec<CheckpointRecord>, r: &Record, max: Option<usize>) {
    match r.kind {
        RecordKind::Checkpoint => {
            let Some(cp) = &r.checkpoint else { return };
            if let Some(existing) = out.iter_mut().find(|e| e.id == cp.id) {
                for f in &cp.files {
                    if !existing.files.iter().any(|ef| ef.path == f.path) {
                        existing.files.push(f.clone());
                    }
                }
            } else {
                if max.is_some_and(|cap| cap > 0 && out.len() == cap) {
                    out.remove(0);
                }
                out.push(cp.clone());
            }
        }
        RecordKind::Rewind => {
            let Some(rw) = &r.rewind else { return };
            if rw.reset {
                out.clear();
                return;
            }
            let Some(pos) = out.iter().position(|e| e.id == rw.checkpoint_id) else {
                return;
            };
            if rw.mode != RewindMode::ConversationOnly {
                for entry in &mut out[pos..] {
                    entry.files.retain(|f| rw.skipped_files.contains(&f.path));
                }
            }
            if rw.mode != RewindMode::FilesOnly {
                let later = out.split_off(pos + 1);
                let files = &mut out[pos].files;
                for entry in later {
                    for f in entry.files {
                        if !files.iter().any(|old| old.path == f.path) {
                            files.push(f);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Reconstructs conversation messages and summed usage, skipping boundaries and empty records.
#[must_use]
pub fn messages(recs: &[Record]) -> (Vec<Message>, Usage) {
    let mut msgs = Vec::with_capacity(recs.len());
    let mut total = Usage::default();
    for r in recs {
        if r.rewind.as_ref().is_some_and(|rw| rw.reset) {
            total = Usage::default();
            msgs.clear();
        }
        if let Some(u) = r.usage {
            total += u;
        }
        if let Some(m) = &r.message {
            msgs.push(m.clone());
        }
    }
    (msgs, total)
}

/// Returns the UUID of the last record, or `None` when empty.
#[must_use]
pub fn last_uuid(recs: &[Record]) -> Option<&str> {
    recs.last().map(|r| r.uuid.as_str())
}

/// Returns all unique TTSR rule names recorded across `recs` (in first-seen order), scanning the
/// entire transcript across compaction boundaries.
#[must_use]
pub fn injected_ttsr_rules(recs: &[Record]) -> Vec<String> {
    let mut out = Vec::new();
    for r in recs {
        if r.rewind.as_ref().is_some_and(|rw| rw.reset) {
            out.clear();
        }
        if r.kind == RecordKind::TtsrInjection {
            push_rules(&mut out, &r.injected_rules);
        }
    }
    out
}

pub(crate) fn latch(slot: &Mutex<Option<Arc<TranscriptError>>>, e: TranscriptError) {
    let mut g = lock(slot);
    if g.is_none() {
        *g = Some(Arc::new(e));
    }
}

#[derive(Default)]
struct WriterState {
    last: String,
    /// Encoded JSONL records; not empty between writes when the last one failed, so that the
    /// next one writes them too.
    buf: Vec<u8>,
    /// The latched error is that of the records still in `buf`.
    pending_err: bool,
    /// Too many records waited for the file; a transcript with a hole would mislead a resume.
    gave_up: bool,
    file: Option<File>,
    preview_sent: bool,
}

enum Sink {
    Jsonl {
        store: Arc<JsonlStore>,
        path: PathBuf,
    },
    #[cfg(any(feature = "sqlite", feature = "postgres"))]
    Sql(tokio::sync::mpsc::UnboundedSender<Op>),
}

enum Item<'a> {
    Usage(Usage),
    Message(&'a Message, Usage),
    Boundary(&'a BoundaryMeta),
    Ttsr(&'a [String]),
    Model(&'a str),
    Checkpoint(&'a CheckpointRecord),
    Rewind(&'a RewindRecord),
}

/// Appends timestamped, parent-chained records for one session or subagent sidechain. Write
/// errors never interrupt the caller: the first one is kept for [`Writer::err`] and
/// [`Writer::flush`]. JSONL records of a failed write wait for the next one; the error is
/// forgotten once they are stored.
pub struct Writer {
    sink: Sink,
    session_id: String,
    agent_id: String,
    is_sidechain: bool,
    state: Mutex<WriterState>,
    err: Arc<Mutex<Option<Arc<TranscriptError>>>>,
    pub(crate) now: Box<dyn Fn() -> DateTime<Utc> + Send + Sync>,
}

impl fmt::Debug for Writer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Writer")
            .field("session_id", &self.session_id)
            .field("agent_id", &self.agent_id)
            .finish_non_exhaustive()
    }
}

pub(crate) fn format_ts(t: DateTime<Utc>) -> String {
    t.to_rfc3339_opts(SecondsFormat::AutoSi, true)
}

const WRITE_BUF_KEEP: usize = 64 * 1024;

impl Writer {
    /// Returns the JSONL file this writer appends to, or `None` for SQL backends.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        match &self.sink {
            Sink::Jsonl { path, .. } => Some(path),
            #[cfg(any(feature = "sqlite", feature = "postgres"))]
            Sink::Sql(_) => None,
        }
    }

    /// Returns the first error of a record that is not stored, if any.
    #[must_use]
    pub fn err(&self) -> Option<Arc<TranscriptError>> {
        lock(&self.err).clone()
    }

    /// Waits until every record handed to this writer is stored, then returns the first append
    /// error, if any.
    pub async fn flush(&self) -> std::result::Result<(), Arc<TranscriptError>> {
        match &self.sink {
            Sink::Jsonl { .. } => self.write([]),
            #[cfg(any(feature = "sqlite", feature = "postgres"))]
            Sink::Sql(tx) => {
                let (done, wait) = tokio::sync::oneshot::channel();
                if tx.send(Op::Flush(done)).is_err() || wait.await.is_err() {
                    latch(
                        &self.err,
                        TranscriptError::Message("transcript: writer task stopped".into()),
                    );
                }
            }
        }
        self.err().map_or(Ok(()), Err)
    }

    /// Records `items` as one unit: one write, sharing one timestamp.
    fn write<'a>(&self, items: impl IntoIterator<Item = Item<'a>>) {
        let mut guard = lock(&self.state);
        let st = &mut *guard;
        let refused = match &self.sink {
            Sink::Jsonl { .. } => st.gave_up,
            #[cfg(any(feature = "sqlite", feature = "postgres"))]
            Sink::Sql(_) => lock(&self.err).is_some(),
        };
        if refused {
            return;
        }
        let unit = st.buf.len();
        let now = (self.now)();
        let ts = format_ts(now);
        let mut last = st.last.clone();
        #[cfg(any(feature = "sqlite", feature = "postgres"))]
        let mut rows = Vec::new();
        let mut encoded = Ok(());
        for item in items {
            let uuid = new_id();
            let mut rec = RecordRef {
                uuid: &uuid,
                parent_uuid: &last,
                session_id: &self.session_id,
                agent_id: &self.agent_id,
                is_sidechain: self.is_sidechain,
                timestamp: &ts,
                kind: RecordKind::Message,
                message: None,
                usage: None,
                boundary: None,
                injected_rules: &[],
                model: "",
                checkpoint: None,
                rewind: None,
            };
            match item {
                Item::Usage(u) => rec.usage = Some(u),
                Item::Message(m, u) => {
                    rec.message = Some(m);
                    rec.usage = (u != Usage::default()).then_some(u);
                }
                Item::Boundary(meta) => {
                    rec.kind = RecordKind::Boundary;
                    rec.boundary = Some(meta);
                }
                Item::Ttsr(names) => {
                    rec.kind = RecordKind::TtsrInjection;
                    rec.injected_rules = names;
                }
                Item::Model(key) => {
                    rec.kind = RecordKind::Model;
                    rec.model = key;
                }
                Item::Checkpoint(cp) => {
                    rec.kind = RecordKind::Checkpoint;
                    rec.checkpoint = Some(cp);
                }
                Item::Rewind(rw) => {
                    rec.kind = RecordKind::Rewind;
                    rec.rewind = Some(rw);
                }
            }
            match &self.sink {
                Sink::Jsonl { .. } => {
                    let start = st.buf.len();
                    encoded = serde_json::to_writer(&mut st.buf, &rec);
                    crate::jsonl::replace_raw_newlines(&mut st.buf[start..]);
                    st.buf.push(b'\n');
                    if st.buf.len() - start > crate::jsonl::MAX_LINE_BYTES {
                        // Only this record is lost.
                        latch(
                            &self.err,
                            TranscriptError::Message("transcript: line too long".into()),
                        );
                        st.buf.truncate(start);
                        continue;
                    }
                }
                #[cfg(any(feature = "sqlite", feature = "postgres"))]
                Sink::Sql(_) => match serde_json::to_string(&rec) {
                    Ok(payload) => {
                        let mut preview = String::new();
                        if !st.preview_sent
                            && let Some(m) = rec.message
                            && m.role.is_user()
                        {
                            preview = preview_of(m);
                            st.preview_sent = !preview.is_empty();
                        }
                        rows.push(Row {
                            reset: rec.rewind.is_some_and(|rw| rw.reset),
                            boundary: rec.kind == RecordKind::Boundary
                                || (rec.kind == RecordKind::Rewind
                                    && rec
                                        .rewind
                                        .is_some_and(|rw| rw.mode != RewindMode::FilesOnly)),
                            uuid: uuid.clone(),
                            payload,
                            ts_ms: now.timestamp_millis(),
                            usage: rec.usage,
                            rules: rec.injected_rules.to_vec(),
                            preview,
                            parent_session: String::new(),
                            model: (rec.kind == RecordKind::Model).then(|| rec.model.to_owned()),
                        });
                    }
                    Err(e) => encoded = Err(e),
                },
            }
            if encoded.is_err() {
                break;
            }
            last = uuid;
        }
        if let Err(e) = encoded {
            st.buf.truncate(unit);
            latch(&self.err, TranscriptError::Json(e));
            return;
        }
        match &self.sink {
            Sink::Jsonl { store, path } => {
                if st.buf.is_empty() {
                    return;
                }
                let _g = lock(&store.mu);
                let file = match st.file.take() {
                    Some(f) => Ok(f),
                    None => store.open_for_append(path),
                };
                let written = file.and_then(|mut f| {
                    write_unit(path, &mut f, &st.buf)?;
                    // Kept open only after a whole write; a reopen repairs a torn line.
                    st.file = Some(f);
                    Ok(())
                });
                st.last = last;
                match written {
                    Ok(()) => {
                        if std::mem::take(&mut st.pending_err) {
                            *lock(&self.err) = None;
                        }
                    }
                    Err(e) => {
                        st.pending_err |= lock(&self.err).is_none();
                        latch(&self.err, e);
                        if st.buf.len() <= crate::jsonl::MAX_LINE_BYTES {
                            return;
                        }
                        st.gave_up = true;
                    }
                }
                st.buf.clear();
                st.buf.shrink_to(WRITE_BUF_KEEP);
            }
            #[cfg(any(feature = "sqlite", feature = "postgres"))]
            Sink::Sql(tx) => match tx.send(Op::Rows(rows)) {
                Ok(()) => st.last = last,
                Err(_) => latch(
                    &self.err,
                    TranscriptError::Message("transcript: writer task stopped".into()),
                ),
            },
        }
    }

    /// Persists usage without adding discarded content to the conversation.
    pub fn record_usage(&self, usage: Usage) {
        if usage != Usage::default() {
            self.write([Item::Usage(usage)]);
        }
    }
    /// Persists a conversation message.
    pub fn record_message(&self, m: &Message, usage: Usage) {
        self.write([Item::Message(m, usage)]);
    }

    /// Persists a boundary compaction as one unit: the boundary record, then `snapshot` (the
    /// working history from the new marker on), so a resume can start from it.
    pub fn record_compaction(&self, meta: &BoundaryMeta, snapshot: &[Message]) {
        let msgs = snapshot.iter().map(|m| Item::Message(m, Usage::default()));
        self.write(std::iter::once(Item::Boundary(meta)).chain(msgs));
    }

    /// Persists a model switch; `key` may be `""` (the session's unnamed provider).
    pub fn record_model(&self, key: &str) {
        self.write([Item::Model(key)]);
    }

    /// Persists a TTSR rule-injection audit record.
    pub fn record_ttsr_injection(&self, rule_names: &[String]) {
        if rule_names.is_empty() {
            return;
        }
        self.write([Item::Ttsr(rule_names)]);
    }

    /// Persists a checkpoint snapshot (or incremental file-delta update for an existing id).
    pub fn record_checkpoint(&self, cp: &CheckpointRecord) {
        self.write([Item::Checkpoint(cp)]);
    }

    /// Persists a rewind operation. When `snapshot` is `Some`, atomically writes the rewind
    /// boundary followed by the rewound conversation snapshot so [`Store::resume`] materializes
    /// the exact rewound history across all backends.
    pub fn record_rewind(&self, rw: &RewindRecord, snapshot: Option<&[Message]>) {
        match snapshot {
            Some(msgs) => {
                let items = msgs.iter().map(|m| Item::Message(m, Usage::default()));
                self.write(std::iter::once(Item::Rewind(rw)).chain(items));
            }
            None => self.write([Item::Rewind(rw)]),
        }
    }
}

const HEX: &[u8; 16] = b"0123456789abcdef";

fn hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for &c in b {
        s.push(char::from(HEX[usize::from(c >> 4)]));
        s.push(char::from(HEX[usize::from(c & 15)]));
    }
    s
}

pub(crate) fn new_id() -> String {
    let mut b = [0u8; 16];
    match getrandom::fill(&mut b) {
        Ok(()) => hex(&b),
        Err(_) => hex(format_ts(Utc::now()).as_bytes()),
    }
}

/// Generates a fresh session id (32 lowercase hex chars).
#[must_use]
pub fn generate_session_id() -> String {
    new_id()
}

/// Generates a fresh subagent id (32 lowercase hex chars).
#[must_use]
pub fn generate_agent_id() -> String {
    new_id()
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone as _;

    use super::*;

    fn temp_store(tag: &str) -> (Store, PathBuf) {
        let dir = std::env::temp_dir().join(format!("ftr-unit-{tag}-{}", new_id()));
        (Store::open(&dir), dir)
    }

    /// One record too long for a line is left out alone.
    #[tokio::test]
    async fn an_oversized_record_does_not_end_the_transcript() {
        let (store, dir) = temp_store("oversize");
        let w = store.new_writer("sess", "");
        let huge = "x".repeat(crate::jsonl::MAX_LINE_BYTES + 1);
        w.record_message(&Message::user_text(huge), Usage::default());
        w.record_message(&Message::user_text("after"), Usage::default());
        assert!(w.flush().await.is_err(), "the loss is reported");
        let recs = store.load("sess", "").await.expect("load");
        assert_eq!(recs.len(), 1);
        assert_eq!(
            recs[0].message.as_ref().map(Message::text).as_deref(),
            Some("after")
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn timestamps_are_utc_rfc3339() {
        let (s, dir) = temp_store("ts");
        let t = Utc.timestamp_opt(1_700_000_000, 120_000_000).unwrap();
        let mut w = s.new_writer("sess", "");
        w.now = Box::new(move || t);
        w.record_message(&Message::user_text("x"), Usage::default());
        assert!(w.err().is_none());
        let recs = s.load("sess", "").await.expect("load");
        assert_eq!(recs[0].timestamp, "2023-11-14T22:13:20.120Z");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_kind_wire_compat() {
        for (kind, wire) in [
            (RecordKind::Message, "\"message\""),
            (RecordKind::Boundary, "\"boundary\""),
            (RecordKind::TtsrInjection, "\"ttsr_injection\""),
            (RecordKind::Fork, "\"fork\""),
            (RecordKind::Model, "\"model\""),
            (RecordKind::Checkpoint, "\"checkpoint\""),
            (RecordKind::Rewind, "\"rewind\""),
        ] {
            assert_eq!(serde_json::to_string(&kind).unwrap(), wire);
            assert_eq!(serde_json::from_str::<RecordKind>(wire).unwrap(), kind);
            assert_eq!(kind.to_string(), wire.trim_matches('"'));
        }
    }

    #[test]
    fn record_ref_serializes_like_record() {
        let msg = Message::assistant_text("yo");
        let meta = BoundaryMeta {
            trigger: "auto".into(),
            pre_tokens: 7,
            ..BoundaryMeta::default()
        };
        let rules = vec!["a".to_owned(), "b".to_owned()];
        let usage = Usage {
            input_tokens: 1,
            output_tokens: 2,
            cache_read_tokens: 3,
            cache_write_tokens: 4,
        };
        let full = Record {
            uuid: "u".into(),
            parent_uuid: "p".into(),
            session_id: "s".into(),
            agent_id: "a".into(),
            is_sidechain: true,
            timestamp: "t".into(),
            kind: RecordKind::TtsrInjection,
            message: Some(msg.clone()),
            usage: Some(usage),
            boundary: Some(meta.clone()),
            injected_rules: rules.clone(),
            model: "m".into(),
            parent_session: String::new(),
            checkpoint: None,
            rewind: None,
        };
        let r = RecordRef {
            uuid: "u",
            parent_uuid: "p",
            session_id: "s",
            agent_id: "a",
            is_sidechain: true,
            timestamp: "t",
            kind: RecordKind::TtsrInjection,
            message: Some(&msg),
            usage: Some(usage),
            boundary: Some(&meta),
            injected_rules: &rules,
            model: "m",
            checkpoint: None,
            rewind: None,
        };
        let encoded_ref = serde_json::to_string(&r).unwrap();
        let encoded_full = serde_json::to_string(&full).unwrap();
        assert_eq!(encoded_ref, encoded_full);
        assert!(encoded_full.contains(r#""type":"ttsr_injection""#));

        let empty = RecordRef {
            uuid: "u",
            parent_uuid: "",
            session_id: "s",
            agent_id: "",
            is_sidechain: false,
            timestamp: "t",
            kind: RecordKind::Message,
            message: None,
            usage: None,
            boundary: None,
            injected_rules: &[],
            model: "",
            checkpoint: None,
            rewind: None,
        };
        let bare = Record {
            uuid: "u".into(),
            session_id: "s".into(),
            timestamp: "t".into(),
            kind: RecordKind::Message,
            ..Record::default()
        };
        assert_eq!(
            serde_json::to_string(&empty).unwrap(),
            serde_json::to_string(&bare).unwrap()
        );
    }

    #[tokio::test]
    async fn streaming_jsonl_writer_keeps_raw_newline_tool_input_on_one_line() {
        let dir = std::env::temp_dir().join(format!(
            "noruma-transcript-stream-{}-{}",
            std::process::id(),
            generate_session_id()
        ));
        let store = Store::open(&dir);
        let raw =
            serde_json::value::RawValue::from_string("{\"cmd\":\"a\",\r\n\"x\":1}".to_owned())
                .unwrap();
        let msg = Message::new(
            noruma_llm::types::Role::Assistant,
            vec![noruma_llm::types::ContentBlock::ToolUse {
                id: "c1".to_owned(),
                name: "Bash".to_owned(),
                input: Some(raw),
                thought_signature: String::new(),
            }],
        );
        let w = store.new_writer("sid", "");
        w.record_message(&msg, Usage::default());
        w.flush().await.unwrap();
        let path = dir.join("sid.jsonl");
        let content = std::fs::read_to_string(&path).unwrap();
        assert_eq!(content.lines().count(), 1, "{content}");
        let loaded = store.load("sid", "").await.unwrap();
        assert_eq!(loaded.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
