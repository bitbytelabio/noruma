//! Zero-dependency JSONL backend: one file per chain.
//!
//! The main session goes to `<dir>/<session_id>.jsonl`; each subagent writes to its own sidechain
//! `<dir>/<session_id>/subagents/agent-<agent_id>.jsonl`. A final line torn by a crash is
//! ignored on read and repaired (completed or cut) before the next append.

use std::borrow::Cow;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::DateTime;
use noruma_llm::types::{Message, Usage};
use serde::Deserialize;

use crate::error::{Result, TranscriptError};
use crate::transcript::{
    Record, RecordKind, Resumed, RewindMode, SessionInfo, lock, preview_of, push_rules,
};

pub(crate) const MAX_LINE_BYTES: usize = if cfg!(test) { 2 << 20 } else { 64 << 20 };
const MAX_JOINED_BYTES: usize = 1024 * 1024;
const MAX_JOINED_LINES: usize = 256;
const TAIL_CHUNK: usize = 64 * 1024;

/// Replaces raw CR and LF (valid JSON allows them only outside strings) with spaces so an encoded
/// record always stays on one physical line.
pub(crate) fn replace_raw_newlines(bytes: &mut [u8]) {
    for b in bytes {
        if matches!(*b, b'\r' | b'\n') {
            *b = b' ';
        }
    }
}

fn encode_records(recs: &[Record]) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    for r in recs {
        let start = buf.len();
        serde_json::to_writer(&mut buf, r)?;
        replace_raw_newlines(&mut buf[start..]);
        buf.push(b'\n');
    }
    Ok(buf)
}

/// `Record` defaults every field, so ordinary objects in old multiline tool
/// arguments also deserialize. Require both a marker and actual record content.
fn is_record_boundary(line: &[u8]) -> bool {
    #[derive(Deserialize)]
    struct ExplicitKind {
        #[serde(rename = "type")]
        _kind: RecordKind,
    }

    let Ok(record) = serde_json::from_slice::<Record>(line) else {
        return false;
    };
    let content = record.message.is_some()
        || record.usage.is_some()
        || record.boundary.is_some()
        || record.checkpoint.is_some()
        || record.rewind.is_some()
        || !record.injected_rules.is_empty()
        || !record.model.is_empty()
        || !record.parent_session.is_empty();
    content && (!record.uuid.is_empty() || serde_json::from_slice::<ExplicitKind>(line).is_ok())
}

/// Rescue old split records, but never join a complete record to a damaged
/// prefix. Ordinary single-line records are not subject to the rescue cap.
fn read_record<T>(
    reader: &mut impl BufRead,
    buf: &mut Vec<u8>,
    mut parse: impl FnMut(&[u8]) -> serde_json::Result<T>,
) -> Result<Option<T>> {
    buf.clear();
    let mut lines = 0;
    loop {
        let start = buf.len();
        if reader
            .take(MAX_LINE_BYTES as u64 + 1)
            .read_until(b'\n', buf)?
            == 0
        {
            if start == 0 {
                return Ok(None);
            }
            return Err(TranscriptError::Message(
                "transcript: corrupt line: incomplete record".into(),
            ));
        }
        if buf.len() - start > MAX_LINE_BYTES {
            return Err(TranscriptError::Message("transcript: line too long".into()));
        }
        let torn = buf.last() != Some(&b'\n');
        if !torn {
            buf.pop();
        }
        if start == 0 && buf.iter().all(u8::is_ascii_whitespace) {
            buf.clear();
            continue;
        }
        lines += 1;
        if start > 0 && is_record_boundary(&buf[start..]) {
            tracing::warn!(
                bytes = start,
                "transcript: skipping damage before a complete record"
            );
            buf.drain(..start);
            lines = 1;
        } else if start > 0 && buf.len() > MAX_JOINED_BYTES {
            return Err(TranscriptError::Message(
                "transcript: corrupt line: multiline record too long".into(),
            ));
        }
        match parse(buf) {
            Ok(record) => {
                if lines > 1 {
                    replace_raw_newlines(buf);
                }
                return Ok(Some(record));
            }
            Err(_) if torn => return Ok(None),
            Err(err) if lines == MAX_JOINED_LINES || buf.len() >= MAX_JOINED_BYTES => {
                return Err(corrupt_line(err));
            }
            // Let JSON reject raw line breaks in strings before normalizing
            // whitespace between tokens for the one-line scan tail.
            Err(_) => buf.push(b'\n'),
        }
    }
}

/// Directory of JSONL session transcripts.
#[derive(Debug)]
pub struct JsonlStore {
    dir: PathBuf,
    pub(crate) mu: Mutex<()>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RewindProbe {
    reset: bool,
    mode: RewindMode,
}

/// Fields of a record a scan keeps; `message` and `boundary` are skipped without allocating.
#[derive(Deserialize, Default)]
#[serde(default)]
struct Probe<'a> {
    #[serde(borrow)]
    uuid: Cow<'a, str>,
    #[serde(rename = "type")]
    kind: RecordKind,
    #[serde(borrow)]
    timestamp: Cow<'a, str>,
    usage: Option<Usage>,
    injected_rules: Vec<String>,
    #[serde(borrow)]
    parent_session: Cow<'a, str>,
    #[serde(borrow)]
    model: Cow<'a, str>,
    rewind: Option<RewindProbe>,
}

/// The message of a record, nothing else.
#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct MsgProbe {
    pub(crate) message: Option<Message>,
}

/// Summary of one chain gathered in a single pass.
#[derive(Default)]
pub(crate) struct Scan {
    pub(crate) records: u64,
    pub(crate) usage: Usage,
    pub(crate) injected_rules: Vec<String>,
    pub(crate) last_uuid: String,
    pub(crate) first_ts: String,
    pub(crate) last_ts: String,
    pub(crate) parent_session: String,
    pub(crate) model: String,
    model_recorded: bool,
    checkpoints: Vec<crate::CheckpointRecord>,
    pub(crate) preview: String,
    /// Raw lines after the last boundary record, each ending in `\n`.
    pub(crate) tail: Vec<u8>,
}

fn open_read(path: &Path) -> Result<Option<File>> {
    match File::open(path) {
        Ok(f) => Ok(Some(f)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn ts_ms(ts: &str) -> i64 {
    DateTime::parse_from_rfc3339(ts).map_or(0, |t| t.timestamp_millis())
}

fn corrupt_line(e: serde_json::Error) -> TranscriptError {
    TranscriptError::Json(e).with_context("transcript: corrupt line")
}

impl JsonlStore {
    /// Creates a store rooted at `dir` (created lazily on first write).
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            mu: Mutex::new(()),
        }
    }

    /// `<dir>/<session_id>.jsonl`.
    #[must_use]
    pub fn main_path(&self, session_id: &str) -> PathBuf {
        self.dir.join(format!("{session_id}.jsonl"))
    }

    /// `<dir>/<session_id>/subagents/agent-<agent_id>.jsonl`.
    #[must_use]
    pub fn agent_path(&self, session_id: &str, agent_id: &str) -> PathBuf {
        self.dir
            .join(session_id)
            .join("subagents")
            .join(format!("agent-{agent_id}.jsonl"))
    }

    /// The main chain for `agent_id == ""`, the sidechain otherwise.
    pub(crate) fn chain_path(&self, session_id: &str, agent_id: &str) -> PathBuf {
        if agent_id.is_empty() {
            self.main_path(session_id)
        } else {
            self.agent_path(session_id, agent_id)
        }
    }

    /// Appends `recs` to `path` in one write, creating parent directories and file lazily.
    pub fn append(&self, path: &Path, recs: &[Record]) -> Result<()> {
        if recs.is_empty() {
            return Ok(());
        }
        let buf = encode_records(recs)?;
        let _g = lock(&self.mu);
        let mut f = self.open_for_append(path)?;
        write_unit(path, &mut f, &buf)
    }

    /// Atomically appends `recs` to `path` only if the chain currently has no records.
    pub(crate) fn append_if_empty(&self, path: &Path, recs: &[Record]) -> Result<bool> {
        if recs.is_empty() {
            return Ok(false);
        }
        let buf = encode_records(recs)?;
        let _g = lock(&self.mu);
        if self.scan(path, false, false)?.records > 0 {
            return Ok(false);
        }
        let mut f = self.open_for_append(path)?;
        write_unit(path, &mut f, &buf)?;
        Ok(true)
    }

    /// Opens `path` for appending after repairing a torn final line. The caller holds `mu`.
    pub(crate) fn open_for_append(&self, path: &Path) -> Result<File> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        match repair_tail(path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        Ok(OpenOptions::new().create(true).append(true).open(path)?)
    }

    /// Loads all records from `path`. A missing file is a fresh session (empty vec); a final
    /// line without a newline that does not decode (a torn append) is ignored.
    ///
    /// On failure returns [`TranscriptError::Load`] carrying any records decoded prior to the
    /// failure.
    pub fn load(&self, path: &Path) -> Result<Vec<Record>> {
        let file = match open_read(path) {
            Ok(Some(f)) => f,
            Ok(None) => return Ok(Vec::new()),
            Err(e) => return Err(e.into_load(Vec::new())),
        };
        let mut reader = BufReader::with_capacity(TAIL_CHUNK, file);
        let mut recs = Vec::new();
        let mut buf = Vec::new();
        loop {
            match read_record(&mut reader, &mut buf, |line| {
                serde_json::from_slice::<Record>(line)
            }) {
                Ok(Some(rec)) => recs.push(rec),
                Ok(None) => break,
                Err(e @ TranscriptError::Io(_)) => return Err(e.into_load(recs)),
                Err(e) => return Err(e.into_load(Vec::new())),
            }
        }
        Ok(recs)
    }

    /// One forward pass over `path` without decoding messages (except for the preview). With
    /// `want_tail`, keeps the raw lines after the last boundary record.
    pub(crate) fn scan(&self, path: &Path, want_tail: bool, want_preview: bool) -> Result<Scan> {
        self.scan_inner(path, want_tail, want_preview, None)
    }
    fn scan_inner(
        &self,
        path: &Path,
        want_tail: bool,
        want_preview: bool,
        checkpoints: Option<usize>,
    ) -> Result<Scan> {
        let mut s = Scan::default();
        let Some(file) = open_read(path)? else {
            return Ok(s);
        };
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        let mut tail_offset = 0;
        let mut buf = Vec::new();
        while let Some(resets_tail) = read_record(&mut reader, &mut buf, |line| {
            let p = serde_json::from_slice::<Probe<'_>>(line)?;
            if checkpoints.is_some()
                && matches!(p.kind, RecordKind::Checkpoint | RecordKind::Rewind)
            {
                let record = serde_json::from_slice(line)?;
                crate::transcript::replay_checkpoint(&mut s.checkpoints, &record, checkpoints);
            }
            s.records += 1;
            if p.rewind.as_ref().is_some_and(|rw| rw.reset) {
                s.usage = Usage::default();
                s.injected_rules.clear();
            }
            if let Some(u) = p.usage {
                s.usage += u;
            }
            match p.kind {
                RecordKind::TtsrInjection => push_rules(&mut s.injected_rules, &p.injected_rules),
                RecordKind::Model => {
                    s.model_recorded = true;
                    s.model.clear();
                    s.model.push_str(&p.model);
                }
                _ => {}
            }
            s.last_uuid.clear();
            s.last_uuid.push_str(&p.uuid);
            if s.first_ts.is_empty() {
                s.first_ts.push_str(&p.timestamp);
            }
            s.last_ts.clear();
            s.last_ts.push_str(&p.timestamp);
            // The latest fork marker names the direct parent.
            if !p.parent_session.is_empty() {
                s.parent_session.clear();
                s.parent_session.push_str(&p.parent_session);
            }
            if want_preview
                && s.preview.is_empty()
                && p.kind == RecordKind::Message
                && let Ok(MsgProbe { message: Some(m) }) = serde_json::from_slice(line)
                && m.role.is_user()
            {
                s.preview = preview_of(&m);
            }
            Ok(p.kind == RecordKind::Boundary
                || (p.kind == RecordKind::Rewind
                    && p.rewind.is_some_and(|r| r.mode != RewindMode::FilesOnly)))
        })? {
            if want_tail && resets_tail {
                tail_offset = reader.stream_position()?;
            }
        }
        if want_tail {
            // Revisit only the live suffix; never buffer each discarded prefix.
            let end = reader.stream_position()?;
            reader.seek(SeekFrom::Start(tail_offset))?;
            let mut tail = reader.take(end - tail_offset);
            while let Some(kind) = read_record(&mut tail, &mut buf, |line| {
                serde_json::from_slice::<Probe<'_>>(line).map(|p| p.kind)
            })? {
                if kind == RecordKind::Message {
                    s.tail.extend_from_slice(&buf);
                    s.tail.push(b'\n');
                }
            }
        }
        Ok(s)
    }

    /// The main chain from its last compaction boundary on.
    pub(crate) fn resume(&self, session_id: &str, checkpoints: Option<usize>) -> Result<Resumed> {
        let s = self.scan_inner(&self.main_path(session_id), true, false, checkpoints)?;
        let mut messages = Vec::new();
        for line in s.tail.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
            let p: MsgProbe = serde_json::from_slice(line).map_err(corrupt_line)?;
            messages.extend(p.message);
        }
        Ok(Resumed {
            messages,
            usage: s.usage,
            injected_rules: s.injected_rules,
            last_uuid: s.last_uuid,
            model: s.model,
            model_recorded: s.model_recorded,
            checkpoints: s.checkpoints,
        })
    }

    /// Subagent ids with a sidechain under `session_id`, sorted.
    pub(crate) fn agent_ids(&self, session_id: &str) -> Result<Vec<String>> {
        let rd = match fs::read_dir(self.dir.join(session_id).join("subagents")) {
            Ok(rd) => rd,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        let mut ids = Vec::new();
        for ent in rd {
            let name = ent?.file_name();
            if let Some(id) = name
                .to_str()
                .and_then(|n| n.strip_prefix("agent-"))
                .and_then(|n| n.strip_suffix(".jsonl"))
                .filter(|id| !id.is_empty())
            {
                ids.push(id.to_owned());
            }
        }
        ids.sort_unstable();
        Ok(ids)
    }

    /// Main chains, newest first; `None` returns all. One light pass per listed file.
    pub(crate) fn list(&self, limit: Option<usize>) -> Result<Vec<SessionInfo>> {
        let rd = match fs::read_dir(&self.dir) {
            Ok(rd) => rd,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        let mut files = Vec::new();
        for ent in rd {
            let ent = ent?;
            let path = ent.path();
            if path.extension().is_none_or(|e| e != "jsonl") {
                continue;
            }
            if !ent.metadata()?.is_file() {
                continue;
            }
            let Some(sid) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            files.push((sid.to_owned(), path));
        }
        let mut out = Vec::with_capacity(files.len());
        for (session_id, path) in files {
            let Ok(s) = self.scan(&path, false, true) else {
                continue;
            };
            if s.records == 0 {
                continue;
            }
            out.push(SessionInfo {
                session_id,
                created_at_ms: ts_ms(&s.first_ts),
                updated_at_ms: ts_ms(&s.last_ts),
                records: s.records,
                preview: s.preview,
                usage: s.usage,
                parent_session: s.parent_session,
            });
        }
        out.sort_by_key(|i| std::cmp::Reverse(i.updated_at_ms));
        if let Some(limit) = limit {
            out.truncate(limit);
        }
        Ok(out)
    }
}

/// Appends `buf` to `f` (opened on `path` for appending) as one unit: when the write fails
/// partway, the file is cut back to its previous length so no prefix of the unit (say a
/// boundary without its snapshot) survives. The caller holds `mu`.
pub(crate) fn write_unit(path: &Path, f: &mut File, buf: &[u8]) -> Result<()> {
    let before = f.metadata()?.len();
    if let Err(e) = f.write_all(buf) {
        // A separate handle: an append-only handle cannot truncate on Windows. Should the cut
        // fail too, the next open repairs the torn final line.
        let _ = OpenOptions::new()
            .write(true)
            .open(path)
            .and_then(|t| t.set_len(before));
        return Err(e.into());
    }
    Ok(())
}

/// Makes sure the file ends in a newline: a final line that decodes gets its missing `\n`, a
/// torn one is cut off.
fn repair_tail(path: &Path) -> io::Result<()> {
    // A separate read/write handle: an append-only handle cannot truncate on Windows.
    let mut f = OpenOptions::new().read(true).write(true).open(path)?;
    let len = f.metadata()?.len();
    if len == 0 {
        return Ok(());
    }
    let mut last = [0u8];
    f.seek(SeekFrom::Start(len - 1))?;
    f.read_exact(&mut last)?;
    if last[0] == b'\n' {
        return Ok(());
    }
    // Only the rare unterminated file needs a scan. The last physical newline
    // can be inside an old record, not at the last safe append position.
    f.rewind()?;
    let mut reader = BufReader::with_capacity(TAIL_CHUNK, &mut f);
    let mut buf = Vec::new();
    let mut good = 0;
    while read_record(&mut reader, &mut buf, |line| {
        serde_json::from_slice::<Record>(line).map(|_| ())
    })
    .map_err(io::Error::other)?
    .is_some()
    {
        good = reader.stream_position()?;
    }
    if good == len {
        f.seek(SeekFrom::End(0))?;
        f.write_all(b"\n")
    } else {
        f.set_len(good)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::generate_session_id;

    /// Temp dir removed on drop.
    struct Tmp(PathBuf);

    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn tmp() -> Tmp {
        Tmp(std::env::temp_dir().join(format!(
            "noruma-transcript-{}-{}",
            std::process::id(),
            generate_session_id()
        )))
    }

    fn rec(uuid: &str, kind: RecordKind, msg: Option<Message>) -> Record {
        Record {
            uuid: uuid.to_owned(),
            session_id: "s".to_owned(),
            timestamp: "2023-11-14T22:13:20Z".to_owned(),
            kind,
            message: msg,
            ..Record::default()
        }
    }

    fn line(r: &Record) -> String {
        serde_json::to_string(r).unwrap()
    }

    fn write(path: &Path, content: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, content).unwrap();
    }

    fn uuids(recs: &[Record]) -> Vec<&str> {
        recs.iter().map(|r| r.uuid.as_str()).collect()
    }

    #[test]
    fn append_empty_slice_creates_nothing() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = t.0.join("sub").join("x.jsonl");
        store.append(&path, &[]).unwrap();
        assert!(!t.0.exists());
    }

    #[test]
    fn load_skips_blank_lines_and_strips_crlf() {
        let t = tmp();
        let path = t.0.join("s.jsonl");
        let (a, b) = (
            rec("u1", RecordKind::Message, None),
            rec("u2", RecordKind::Message, None),
        );
        write(&path, &format!("{}\r\n\r\n\n{}\n", line(&a), line(&b)));
        let recs = JsonlStore::new(&t.0).load(&path).unwrap();
        assert_eq!(uuids(&recs), ["u1", "u2"]);
    }

    #[test]
    fn torn_line_with_newline_is_corrupt_not_torn() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = t.0.join("s.jsonl");
        let ok = line(&rec("u1", RecordKind::Message, None));
        write(&path, &format!("{ok}\nbad\n"));
        let err = store.load(&path).unwrap_err();
        assert!(err.loaded_records().is_empty());
        assert!(
            err.to_string().contains("transcript: corrupt line:"),
            "{err}"
        );

        write(&path, &format!("{ok}\nbad"));
        assert_eq!(uuids(&store.load(&path).unwrap()), ["u1"]);
    }

    #[test]
    fn repair_tail_spans_chunk_boundary() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = t.0.join("s.jsonl");
        let garbage = "x".repeat(TAIL_CHUNK + 4096);
        write(
            &path,
            &format!("{}\n{garbage}", line(&rec("u1", RecordKind::Message, None))),
        );
        store
            .append(&path, &[rec("u2", RecordKind::Message, None)])
            .unwrap();
        let content = fs::read_to_string(&path).unwrap();
        assert!(!content.contains("xxx"));
        assert_eq!(content.lines().count(), 2);
        assert_eq!(uuids(&store.load(&path).unwrap()), ["u1", "u2"]);

        // A decodable final line ending in `\r` is completed, not cut.
        write(
            &path,
            &format!("{}\r", line(&rec("u3", RecordKind::Message, None))),
        );
        repair_tail(&path).unwrap();
        assert!(fs::read_to_string(&path).unwrap().ends_with("\r\n"));
        assert_eq!(uuids(&store.load(&path).unwrap()), ["u3"]);
    }

    #[test]
    fn repair_tail_on_empty_file_and_missing_parent_ok() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = t.0.join("s.jsonl");
        write(&path, "");
        store
            .append(&path, &[rec("u1", RecordKind::Message, None)])
            .unwrap();
        assert_eq!(uuids(&store.load(&path).unwrap()), ["u1"]);

        let deep = t.0.join("a").join("b").join("c.jsonl");
        store
            .append(&deep, &[rec("u2", RecordKind::Message, None)])
            .unwrap();
        assert_eq!(uuids(&store.load(&deep).unwrap()), ["u2"]);
    }

    #[test]
    fn agent_ids_filters_and_sorts() {
        let t = tmp();
        let sub = t.0.join("s").join("subagents");
        for f in [
            "agent-b.jsonl",
            "agent-a.jsonl",
            "agent-.jsonl",
            "notes.txt",
            "agent-c.txt",
            "other.jsonl",
        ] {
            write(&sub.join(f), "");
        }
        let store = JsonlStore::new(&t.0);
        assert_eq!(store.agent_ids("s").unwrap(), ["a", "b"]);
        assert!(store.agent_ids("missing").unwrap().is_empty());
    }

    #[test]
    fn list_skips_non_jsonl_dirs_empty_and_corrupt_chains() {
        let t = tmp();
        let ok = line(&rec(
            "u1",
            RecordKind::Message,
            Some(Message::user_text("hi")),
        ));
        write(&t.0.join("x.txt"), &format!("{ok}\n"));
        fs::create_dir_all(t.0.join("d.jsonl")).unwrap();
        write(&t.0.join("e.jsonl"), "");
        write(&t.0.join("c.jsonl"), "bad\n");
        write(&t.0.join("ok.jsonl"), &format!("{ok}\n"));
        let list = JsonlStore::new(&t.0).list(None).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].session_id, "ok");
        assert_eq!(list[0].preview, "hi");
        assert_eq!(list[0].records, 1);

        // `Some(1)` still returns `ok` even if newer empty/corrupt files exist.
        write(&t.0.join("z_empty.jsonl"), "");
        write(&t.0.join("z_corrupt.jsonl"), "not-json\n");
        let top1 = JsonlStore::new(&t.0).list(Some(1)).unwrap();
        assert_eq!(top1.len(), 1);
        assert_eq!(top1[0].session_id, "ok");
    }

    #[test]
    fn scan_tail_resets_at_each_boundary_and_preview_is_first_user_text() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = t.0.join("s.jsonl");
        let mut first = rec(
            "u1",
            RecordKind::Message,
            Some(Message::user_text("  hello  ")),
        );
        first.timestamp = "2023-11-14T22:13:19Z".to_owned();
        let last = rec("u5", RecordKind::Message, Some(Message::user_text("tail")));
        let recs = [
            first,
            rec("u2", RecordKind::Boundary, None),
            rec(
                "u3",
                RecordKind::Message,
                Some(Message::assistant_text("a")),
            ),
            rec("u4", RecordKind::Boundary, None),
            last.clone(),
        ];
        store.append(&path, &recs).unwrap();
        let s = store.scan(&path, true, true).unwrap();
        assert_eq!(s.records, 5);
        assert_eq!(s.preview, "hello");
        assert_eq!(s.tail, format!("{}\n", line(&last)).into_bytes());
        assert_eq!(s.last_uuid, "u5");
        assert_eq!(s.first_ts, "2023-11-14T22:13:19Z");
        assert_eq!(s.last_ts, "2023-11-14T22:13:20Z");

        let long = t.0.join("long.jsonl");
        store
            .append(
                &long,
                &[
                    rec(
                        "a1",
                        RecordKind::Message,
                        Some(Message::assistant_text("first")),
                    ),
                    rec(
                        "a2",
                        RecordKind::Message,
                        Some(Message::user_text("é".repeat(300))),
                    ),
                ],
            )
            .unwrap();
        let s = store.scan(&long, false, true).unwrap();
        assert_eq!(s.preview, "é".repeat(200));
        assert!(s.tail.is_empty());
    }

    #[test]
    fn ts_ms_invalid_is_zero() {
        assert_eq!(ts_ms("garbage"), 0);
        assert_eq!(ts_ms(""), 0);
        assert_eq!(ts_ms("2023-11-14T22:13:20Z"), 1_700_000_000_000);
        assert_eq!(ts_ms("2023-11-14T22:13:20.5+00:00"), 1_700_000_000_500);

        let t = tmp();
        let mut r = rec("u1", RecordKind::Message, None);
        r.timestamp = "garbage".to_owned();
        write(&t.0.join("g.jsonl"), &format!("{}\n", line(&r)));
        let list = JsonlStore::new(&t.0).list(None).unwrap();
        assert_eq!(list[0].created_at_ms, 0);
        assert_eq!(list[0].updated_at_ms, 0);
    }

    #[test]
    fn scan_parent_session_takes_latest_fork_marker() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = t.0.join("s.jsonl");
        let mut a = rec("f1", RecordKind::Fork, None);
        a.parent_session = "a".to_owned();
        let mut b = rec("f2", RecordKind::Fork, None);
        b.parent_session = "b".to_owned();
        store
            .append(&path, &[a, rec("m", RecordKind::Message, None), b])
            .unwrap();
        assert_eq!(store.scan(&path, false, false).unwrap().parent_session, "b");
    }

    #[test]
    fn resume_skips_records_without_message() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let mut ttsr = rec("u3", RecordKind::TtsrInjection, None);
        ttsr.injected_rules = vec!["r".to_owned()];
        store
            .append(
                &store.main_path("sid"),
                &[
                    rec("u1", RecordKind::Message, Some(Message::user_text("old"))),
                    rec("u2", RecordKind::Boundary, None),
                    ttsr,
                    rec("u4", RecordKind::Message, Some(Message::user_text("new"))),
                ],
            )
            .unwrap();
        let r = store.resume("sid", None).unwrap();
        let texts: Vec<String> = r.messages.iter().map(Message::text).collect();
        assert_eq!(texts, ["new"]);
        assert_eq!(r.injected_rules, ["r"]);
        assert_eq!(r.last_uuid, "u4");
    }

    #[test]
    fn encode_replaces_raw_newlines_in_raw_json_with_spaces() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = t.0.join("raw.jsonl");
        let raw =
            serde_json::value::RawValue::from_string("{\"a\":1,\r\n\"b\":\"x\\ny\"}".to_owned())
                .unwrap();
        let msg = Message::new(
            noruma_llm::types::Role::Assistant,
            vec![noruma_llm::types::ContentBlock::ToolUse {
                id: "t1".to_owned(),
                name: "Bash".to_owned(),
                input: Some(raw),
                thought_signature: String::new(),
            }],
        );
        store
            .append(&path, &[rec("u1", RecordKind::Message, Some(msg))])
            .unwrap();
        let content = fs::read_to_string(&path).unwrap();
        assert_eq!(content.lines().count(), 1, "{content}");
        let recs = store.load(&path).unwrap();
        assert_eq!(uuids(&recs), ["u1"]);
        let raw_out = match &recs[0].message.as_ref().unwrap().content[0] {
            noruma_llm::types::ContentBlock::ToolUse { input, .. } => input.as_ref().unwrap().get(),
            other => panic!("unexpected block: {other:?}"),
        };
        assert_eq!(raw_out, r#"{"a":1,  "b":"x\ny"}"#);
    }

    #[test]
    fn damaged_record_cannot_swallow_a_following_record() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = store.main_path("broken");
        let next = line(&rec(
            "u2",
            RecordKind::Message,
            Some(Message::user_text("hello")),
        ));
        let first = line(&rec("u0", RecordKind::Message, None));
        let missing_uuid = r#"{"type":"message","message":{"role":"user","content":[{"type":"text","text":"hi"}]}}"#;
        write(
            &path,
            &format!("{first}\n{{\"uuid\":\"bad\",\"extra\":\n{missing_uuid}\n}}\n{next}"),
        );
        assert_eq!(uuids(&store.load(&path).unwrap()), ["u0", "", "u2"]);
        let resumed = store.resume("broken", None).unwrap();
        assert_eq!(resumed.messages.len(), 2);
        assert_eq!(resumed.messages[0].text(), "hi");
        store
            .append(&path, &[rec("u3", RecordKind::Message, None)])
            .unwrap();
        assert_eq!(uuids(&store.load(&path).unwrap()), ["u0", "", "u2", "u3"]);
    }

    #[test]
    fn recovery_limit_does_not_limit_standalone_records() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = store.main_path("large");
        let large = "x".repeat(MAX_JOINED_BYTES);
        write(
            &path,
            &format!("{{\"uuid\":\"split\",\n\"model\":\"{large}\"}}\n"),
        );
        assert!(store.load(&path).is_err());
        write(
            &path,
            &format!("bad\n{{\"uuid\":\"large\",\"model\":\"{large}\"}}\n"),
        );
        assert_eq!(uuids(&store.load(&path).unwrap()), ["large"]);
    }

    #[test]
    fn tool_input_may_contain_record_shaped_data() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = store.main_path("data");
        for object in [
            "{}",
            r#"{"a":1}"#,
            r#"{"uuid":"nested","type":"message"}"#,
            r#"{"uuid":"","model":"data"}"#,
        ] {
            let prefix = r#"{"uuid":"outer","type":"message","message":{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Read","input":{"items":["#;
            write(&path, &format!("{prefix}\n{object}\n]}}}}]}}}}\n"));
            assert_eq!(uuids(&store.load(&path).unwrap()), ["outer"]);
            let resumed = store.resume("data", None).unwrap();
            assert_eq!(resumed.last_uuid, "outer");
            let messages = serde_json::to_value(&resumed.messages).unwrap();
            assert_eq!(
                messages[0]["content"][0]["input"]["items"][0],
                serde_json::from_str::<serde_json::Value>(object).unwrap()
            );
        }
    }

    #[test]
    fn a_newline_in_a_string_is_corruption_not_a_space() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = store.main_path("damaged");
        write(&path, "{\"uuid\":\"u\n1\",\"type\":\"message\"}\n");
        assert!(store.load(&path).is_err());
        assert!(store.resume("damaged", None).is_err());
    }

    #[test]
    fn repair_uses_the_last_complete_logical_record() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = store.main_path("torn");
        let first = line(&rec("u1", RecordKind::Message, None));
        let last = rec("u3", RecordKind::Message, Some(Message::user_text("after")));
        for (tail, expected) in [
            ("{\"uuid\":\"u2\",\n\"type\":\"message\"}", vec!["u1", "u2"]),
            ("{\"uuid\":\"u2\",\n\"type\":\"mess", vec!["u1"]),
        ] {
            write(&path, &format!("{first}\n{tail}"));
            assert_eq!(uuids(&store.load(&path).unwrap()), expected);
            store.append(&path, std::slice::from_ref(&last)).unwrap();
            let mut expected = expected;
            expected.push("u3");
            assert_eq!(uuids(&store.load(&path).unwrap()), expected);
            assert_eq!(store.resume("torn", None).unwrap().last_uuid, "u3");
        }
    }

    #[test]
    fn blank_continuations_also_count_against_the_recovery_bound() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = store.main_path("limit");
        write(
            &path,
            &format!(
                "{{\"uuid\":\"u1\",{}\"type\":\"message\"}}\n",
                "\n".repeat(MAX_JOINED_LINES)
            ),
        );
        assert!(store.load(&path).is_err());
        assert!(store.resume("limit", None).is_err());
    }

    #[test]
    fn load_scan_and_resume_join_old_multiline_records_within_bound() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = store.main_path("old");
        let split_msg = "{\"uuid\":\"u1\",\"session_id\":\"s\",\"timestamp\":\"2023-11-14T22:13:20Z\",\"type\":\"message\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"Bash\",\"input\":{\"a\":1,\r\n\r\n\"b\":2}}]}}\n";
        let tail = line(&rec(
            "u2",
            RecordKind::Message,
            Some(Message::user_text("after")),
        ));
        write(&path, &format!("{split_msg}{tail}\n"));

        let recs = store.load(&path).unwrap();
        assert_eq!(uuids(&recs), ["u1", "u2"]);
        let resumed = store.resume("old", None).unwrap();
        assert_eq!(resumed.messages.len(), 2);
        assert_eq!(resumed.last_uuid, "u2");

        let too_many = format!(
            "{{\"uuid\":\"u1\",\n{}\n\"type\":\"message\"}}\n",
            vec![" "; MAX_JOINED_LINES + 1].join("\n")
        );
        write(&path, &too_many);
        let err = store.load(&path).unwrap_err();
        assert!(
            err.to_string().contains("transcript: corrupt line:"),
            "{err}"
        );
    }
}
