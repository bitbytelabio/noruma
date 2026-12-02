//! Append-only JSONL session transcript storage and reconstruction for resume.
//!
//! The main session goes to `<dir>/<session_id>.jsonl`; each subagent writes to its own sidechain
//! `<dir>/<session_id>/subagents/agent-<agent_id>.jsonl`.

use std::error::Error as StdError;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use chrono::{DateTime, SecondsFormat, Utc};
use noruma_llm::boundary::BoundaryMeta;
use noruma_llm::context::{self, Ctx, Error, MessageError};
use noruma_llm::types::{Message, Usage};
use serde::{Deserialize, Serialize};

/// Record type for a conversation message.
pub const TYPE_MESSAGE: &str = "message";
/// Record type for a compaction boundary (observability only, skipped by [`messages`]).
pub const TYPE_BOUNDARY: &str = "boundary";
/// Record type for a TTSR rule injection audit record (skipped by [`messages`], restored on resume).
pub const TYPE_TTSR_INJECTION: &str = "ttsr_injection";

const MAX_LINE_BYTES: usize = 64 * 1024 * 1024;

fn is_false(b: &bool) -> bool {
    !*b
}

/// One line of a JSONL transcript.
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
    /// [`TYPE_MESSAGE`] or [`TYPE_BOUNDARY`].
    pub r#type: String,
    /// Message payload (omitted when `None`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<Message>,
    /// Token usage (assistant turns).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Boundary metadata when `type` is `"boundary"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boundary: Option<BoundaryMeta>,
    /// Injected TTSR rule names when `type` is `"ttsr_injection"`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub injected_rules: Vec<String>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock()
        .expect("transcript lock: no code panics while holding it")
}

/// Error returned by [`Store::load`].
#[derive(Debug)]
pub struct LoadError {
    /// Records decoded before the failure.
    pub records: Vec<Record>,
    /// Underlying error.
    pub err: Error,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.err.fmt(f)
    }
}

impl StdError for LoadError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.err.source()
    }
}

/// Directory of session transcripts.
#[derive(Debug)]
pub struct Store {
    dir: PathBuf,
    mu: Mutex<()>,
}

/// Creates an `Arc<Store>` rooted at `dir` (created lazily on first write).
pub fn new_store(dir: impl Into<PathBuf>) -> Arc<Store> {
    Arc::new(Store::new(dir))
}

impl Store {
    /// Creates a store rooted at `dir`.
    pub fn new(dir: impl Into<PathBuf>) -> Store {
        Store {
            dir: dir.into(),
            mu: Mutex::new(()),
        }
    }

    /// `<dir>/<session_id>.jsonl`.
    pub fn main_path(&self, session_id: &str) -> PathBuf {
        self.dir.join(format!("{session_id}.jsonl"))
    }

    /// `<dir>/<session_id>/subagents/agent-<agent_id>.jsonl`.
    pub fn agent_path(&self, session_id: &str, agent_id: &str) -> PathBuf {
        self.dir
            .join(session_id)
            .join("subagents")
            .join(format!("agent-{agent_id}.jsonl"))
    }

    /// Appends `recs` to `path` as JSONL, creating parent directories and file lazily.
    pub fn append(&self, path: &Path, recs: &[Record]) -> Result<(), Error> {
        if recs.is_empty() {
            return Ok(());
        }
        let _g = lock(&self.mu);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| Box::new(e) as Error)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| Box::new(e) as Error)?;
        let mut w = BufWriter::new(file);
        for r in recs {
            serde_json::to_writer(&mut w, r).map_err(|e| Box::new(e) as Error)?;
            w.write_all(b"\n").map_err(|e| Box::new(e) as Error)?;
        }
        w.flush().map_err(|e| Box::new(e) as Error)
    }

    /// Loads all records from `path`. A missing file is a fresh session (empty vec).
    pub fn load(&self, path: &Path) -> Result<Vec<Record>, LoadError> {
        let fail = |records, err| Err(LoadError { records, err });
        let file = match fs::File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return fail(Vec::new(), Box::new(e)),
        };
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let mut recs = Vec::new();
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let n = match reader.read_until(b'\n', &mut buf) {
                Ok(n) => n,
                Err(e) => return fail(recs, Box::new(e)),
            };
            if n == 0 {
                break;
            }
            if buf.len() > MAX_LINE_BYTES {
                return fail(
                    recs,
                    Box::new(MessageError("transcript: line too long".into())),
                );
            }
            while matches!(buf.last(), Some(b'\n' | b'\r')) {
                buf.pop();
            }
            if buf.is_empty() {
                continue;
            }
            match serde_json::from_slice::<Record>(&buf) {
                Ok(r) => recs.push(r),
                Err(e) => {
                    let msg = format!("transcript: corrupt line: {e}");
                    return fail(Vec::new(), context::wrap(msg, Box::new(e)));
                }
            }
        }
        Ok(recs)
    }

    /// Creates a writer for a fresh transcript file.
    pub fn new_writer(self: &Arc<Self>, session_id: &str, agent_id: &str) -> Writer {
        let (path, is_sidechain) = if agent_id.is_empty() {
            (self.main_path(session_id), false)
        } else {
            (self.agent_path(session_id, agent_id), true)
        };
        Writer {
            store: Arc::clone(self),
            path,
            session_id: session_id.to_owned(),
            agent_id: agent_id.to_owned(),
            is_sidechain,
            state: Mutex::new(WriterState::default()),
            now: Box::new(Utc::now),
        }
    }

    /// Creates a writer continuing the main-session file after `last_uuid`.
    pub fn resume_writer(self: &Arc<Self>, session_id: &str, last_uuid: &str) -> Writer {
        let w = self.new_writer(session_id, "");
        lock(&w.state).last = last_uuid.to_owned();
        w
    }
}

/// Reconstructs conversation messages and summed usage, skipping boundaries and empty records.
pub fn messages(recs: &[Record]) -> (Vec<Message>, Usage) {
    let mut msgs = Vec::new();
    let mut total = Usage::default();
    for r in recs {
        let Some(m) = &r.message else { continue };
        if r.r#type == TYPE_BOUNDARY {
            continue;
        }
        msgs.push(m.clone());
        if let Some(u) = r.usage {
            total.add(u);
        }
    }
    (msgs, total)
}

/// Returns the UUID of the last record, or `""` when empty.
pub fn last_uuid(recs: &[Record]) -> String {
    recs.last().map(|r| r.uuid.clone()).unwrap_or_default()
}

/// Returns all unique TTSR rule names recorded across `recs` (in first-seen order), scanning the
/// entire transcript across compaction boundaries.
pub fn injected_ttsr_rules(recs: &[Record]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for r in recs {
        if r.r#type != TYPE_TTSR_INJECTION {
            continue;
        }
        for name in &r.injected_rules {
            if !name.is_empty() && seen.insert(name.as_str()) {
                out.push(name.clone());
            }
        }
    }
    out
}

/// First append error observed by a [`Writer`].
pub type SharedError = Arc<dyn StdError + Send + Sync + 'static>;

#[derive(Default)]
struct WriterState {
    last: String,
    err: Option<SharedError>,
}

/// Appends timestamped, parent-chained records for one session or subagent sidechain.
pub struct Writer {
    store: Arc<Store>,
    path: PathBuf,
    session_id: String,
    agent_id: String,
    is_sidechain: bool,
    state: Mutex<WriterState>,
    pub(crate) now: Box<dyn Fn() -> DateTime<Utc> + Send + Sync>,
}

impl std::fmt::Debug for Writer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Writer")
            .field("path", &self.path)
            .field("session_id", &self.session_id)
            .field("agent_id", &self.agent_id)
            .finish_non_exhaustive()
    }
}

fn format_ts(t: DateTime<Utc>) -> String {
    t.to_rfc3339_opts(SecondsFormat::AutoSi, true)
}

impl Writer {
    /// Returns the first append error, if any.
    pub fn err(&self) -> Option<SharedError> {
        lock(&self.state).err.clone()
    }

    fn write(&self, mut r: Record) {
        let mut st = lock(&self.state);
        r.session_id.clone_from(&self.session_id);
        r.agent_id.clone_from(&self.agent_id);
        r.is_sidechain = self.is_sidechain;
        r.uuid = new_id();
        r.parent_uuid.clone_from(&st.last);
        r.timestamp = format_ts((self.now)());
        if let Err(e) = self.store.append(&self.path, std::slice::from_ref(&r)) {
            if st.err.is_none() {
                st.err = Some(Arc::from(e));
            }
            return;
        }
        st.last = r.uuid;
    }

    /// Persists a message record with optional non-zero usage.
    pub fn record_message(&self, m: &Message, usage: Usage) {
        self.write(Record {
            r#type: TYPE_MESSAGE.into(),
            message: Some(m.clone()),
            usage: (usage != Usage::default()).then_some(usage),
            ..Record::default()
        });
    }

    /// Persists a compaction boundary record.
    pub fn record_boundary(&self, meta: &BoundaryMeta) {
        self.write(Record {
            r#type: TYPE_BOUNDARY.into(),
            boundary: Some(meta.clone()),
            ..Record::default()
        });
    }

    /// Persists a TTSR rule-injection audit record.
    pub fn record_ttsr_injection(&self, rule_names: &[String]) {
        if rule_names.is_empty() {
            return;
        }
        self.write(Record {
            r#type: TYPE_TTSR_INJECTION.into(),
            injected_rules: rule_names.to_vec(),
            ..Record::default()
        });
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

fn new_id() -> String {
    let mut b = [0u8; 16];
    match getrandom::fill(&mut b) {
        Ok(()) => hex(&b),
        Err(_) => hex(format_ts(Utc::now()).as_bytes()),
    }
}

/// Generates a fresh session id (32 hex chars).
pub fn new_session_id() -> String {
    new_id()
}

/// Generates a fresh subagent id (32 hex chars).
pub fn new_agent_id() -> String {
    new_id()
}

#[derive(Clone, Debug)]
struct SessionIdKey(String);

/// Attaches the active session id to `ctx`.
pub fn with_session_id(ctx: &Ctx, session_id: impl Into<String>) -> Ctx {
    ctx.with_value(SessionIdKey(session_id.into()))
}

/// Reads the session id from `ctx`, or `""` if absent.
pub fn session_id_from(ctx: &Ctx) -> String {
    ctx.value::<SessionIdKey>()
        .map(|k| k.0.clone())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone as _;
    use noruma_llm::types::user_text;

    use super::*;

    fn temp_store(tag: &str) -> (Arc<Store>, PathBuf) {
        let dir = std::env::temp_dir().join(format!("ftr-unit-{tag}-{}", new_id()));
        (new_store(&dir), dir)
    }

    #[test]
    fn timestamps_are_utc_rfc3339() {
        let (s, dir) = temp_store("ts");
        let t = Utc.timestamp_opt(1_700_000_000, 120_000_000).unwrap();
        let mut w = s.new_writer("sess", "");
        w.now = Box::new(move || t);
        w.record_message(&user_text("x"), Usage::default());
        assert!(w.err().is_none());
        let recs = s.load(&s.main_path("sess")).expect("load");
        assert_eq!(recs[0].timestamp, "2023-11-14T22:13:20.120Z");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
