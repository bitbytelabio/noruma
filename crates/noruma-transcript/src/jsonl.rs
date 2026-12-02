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
use std::time::SystemTime;

use chrono::DateTime;
use noruma_llm::context::{self, Error, MessageError};
use noruma_llm::types::{Message, Usage};
use serde::Deserialize;

use crate::transcript::{
    LoadError, Record, Resumed, SessionInfo, TYPE_BOUNDARY, TYPE_MESSAGE, TYPE_TTSR_INJECTION,
    lock, preview_of, push_rules,
};

const MAX_LINE_BYTES: usize = 64 * 1024 * 1024;
const TAIL_CHUNK: usize = 64 * 1024;

fn boxed(e: impl std::error::Error + Send + Sync + 'static) -> Error {
    Box::new(e)
}

/// Directory of JSONL session transcripts.
#[derive(Debug)]
pub struct JsonlStore {
    dir: PathBuf,
    pub(crate) mu: Mutex<()>,
}

/// Fields of a record a scan keeps; `message` and `boundary` are skipped without allocating.
#[derive(Deserialize, Default)]
#[serde(default)]
struct Probe<'a> {
    #[serde(borrow)]
    uuid: Cow<'a, str>,
    #[serde(borrow)]
    r#type: Cow<'a, str>,
    #[serde(borrow)]
    timestamp: Cow<'a, str>,
    usage: Option<Usage>,
    injected_rules: Vec<String>,
    #[serde(borrow)]
    parent_session: Cow<'a, str>,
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
    pub(crate) preview: String,
    /// Raw lines after the last boundary record, each ending in `\n`.
    pub(crate) tail: Vec<u8>,
}

/// One line read by [`read_line`]: its bytes without the line ending, and whether it had one.
enum Line {
    Eof,
    Line { torn: bool },
}

/// Reads the next non-empty line into `buf` (line ending stripped).
fn read_line(r: &mut impl BufRead, buf: &mut Vec<u8>) -> Result<Line, Error> {
    loop {
        buf.clear();
        if r.read_until(b'\n', buf).map_err(boxed)? == 0 {
            return Ok(Line::Eof);
        }
        if buf.len() > MAX_LINE_BYTES {
            return Err(Box::new(MessageError("transcript: line too long".into())));
        }
        let torn = buf.last() != Some(&b'\n');
        while matches!(buf.last(), Some(b'\n' | b'\r')) {
            buf.pop();
        }
        if !buf.is_empty() {
            return Ok(Line::Line { torn });
        }
    }
}

fn open_read(path: &Path) -> Result<Option<File>, Error> {
    match File::open(path) {
        Ok(f) => Ok(Some(f)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(boxed(e)),
    }
}

fn ts_ms(ts: &str) -> i64 {
    DateTime::parse_from_rfc3339(ts).map_or(0, |t| t.timestamp_millis())
}

impl JsonlStore {
    /// Creates a store rooted at `dir` (created lazily on first write).
    pub fn new(dir: impl Into<PathBuf>) -> JsonlStore {
        JsonlStore {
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

    /// The main chain for `agent_id == ""`, the sidechain otherwise.
    pub(crate) fn chain_path(&self, session_id: &str, agent_id: &str) -> PathBuf {
        if agent_id.is_empty() {
            self.main_path(session_id)
        } else {
            self.agent_path(session_id, agent_id)
        }
    }

    /// Appends `recs` to `path` in one write, creating parent directories and file lazily.
    pub fn append(&self, path: &Path, recs: &[Record]) -> Result<(), Error> {
        if recs.is_empty() {
            return Ok(());
        }
        let mut buf = Vec::new();
        for r in recs {
            serde_json::to_writer(&mut buf, r).map_err(boxed)?;
            buf.push(b'\n');
        }
        let _g = lock(&self.mu);
        let mut f = self.open_for_append(path)?;
        write_unit(path, &mut f, &buf)
    }

    /// Opens `path` for appending after repairing a torn final line. The caller holds `mu`.
    pub(crate) fn open_for_append(&self, path: &Path) -> Result<File, Error> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(boxed)?;
        }
        match repair_tail(path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(boxed(e)),
        }
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(boxed)
    }

    /// Loads all records from `path`. A missing file is a fresh session (empty vec); a final
    /// line without a newline that does not decode (a torn append) is ignored.
    pub fn load(&self, path: &Path) -> Result<Vec<Record>, LoadError> {
        let fail = |records, err| Err(LoadError { records, err });
        let file = match open_read(path) {
            Ok(Some(f)) => f,
            Ok(None) => return Ok(Vec::new()),
            Err(e) => return fail(Vec::new(), e),
        };
        let mut reader = BufReader::with_capacity(TAIL_CHUNK, file);
        let mut recs = Vec::new();
        let mut buf = Vec::new();
        loop {
            let torn = match read_line(&mut reader, &mut buf) {
                Ok(Line::Eof) => break,
                Ok(Line::Line { torn }) => torn,
                Err(e) => return fail(recs, e),
            };
            match serde_json::from_slice::<Record>(&buf) {
                Ok(r) => recs.push(r),
                Err(_) if torn => break,
                Err(e) => {
                    let msg = format!("transcript: corrupt line: {e}");
                    return fail(Vec::new(), context::wrap(msg, Box::new(e)));
                }
            }
        }
        Ok(recs)
    }

    /// One forward pass over `path` without decoding messages (except for the preview). With
    /// `want_tail`, keeps the raw lines after the last boundary record.
    pub(crate) fn scan(
        &self,
        path: &Path,
        want_tail: bool,
        want_preview: bool,
    ) -> Result<Scan, Error> {
        let mut s = Scan::default();
        let Some(file) = open_read(path)? else {
            return Ok(s);
        };
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        let mut buf = Vec::new();
        while let Line::Line { torn } = read_line(&mut reader, &mut buf)? {
            let p = match serde_json::from_slice::<Probe<'_>>(&buf) {
                Ok(p) => p,
                Err(_) if torn => break,
                Err(e) => {
                    let msg = format!("transcript: corrupt line: {e}");
                    return Err(context::wrap(msg, Box::new(e)));
                }
            };
            s.records += 1;
            if let Some(u) = p.usage {
                s.usage.add(u);
            }
            if p.r#type == TYPE_TTSR_INJECTION {
                push_rules(&mut s.injected_rules, &p.injected_rules);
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
            if want_tail {
                if p.r#type == TYPE_BOUNDARY {
                    s.tail.clear();
                } else {
                    s.tail.extend_from_slice(&buf);
                    s.tail.push(b'\n');
                }
            }
            if want_preview
                && s.preview.is_empty()
                && p.r#type == TYPE_MESSAGE
                && let Ok(MsgProbe { message: Some(m) }) = serde_json::from_slice(&buf)
                && m.role == noruma_llm::types::ROLE_USER
            {
                s.preview = preview_of(&m);
            }
        }
        Ok(s)
    }

    /// The main chain from its last compaction boundary on.
    pub(crate) fn resume(&self, session_id: &str) -> Result<Resumed, Error> {
        let s = self.scan(&self.main_path(session_id), true, false)?;
        let mut messages = Vec::new();
        for line in s.tail.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
            let p: MsgProbe = serde_json::from_slice(line).map_err(|e| {
                let msg = format!("transcript: corrupt line: {e}");
                context::wrap(msg, Box::new(e))
            })?;
            messages.extend(p.message);
        }
        Ok(Resumed {
            messages,
            usage: s.usage,
            injected_rules: s.injected_rules,
            last_uuid: s.last_uuid,
        })
    }

    /// Subagent ids with a sidechain under `session_id`, sorted.
    pub(crate) fn agent_ids(&self, session_id: &str) -> Result<Vec<String>, Error> {
        let rd = match fs::read_dir(self.dir.join(session_id).join("subagents")) {
            Ok(rd) => rd,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(boxed(e)),
        };
        let mut ids = Vec::new();
        for ent in rd {
            let name = ent.map_err(boxed)?.file_name();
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

    /// Main chains, newest first; `limit == 0` means all. One light pass per listed file.
    pub(crate) fn list(&self, limit: usize) -> Result<Vec<SessionInfo>, Error> {
        let rd = match fs::read_dir(&self.dir) {
            Ok(rd) => rd,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(boxed(e)),
        };
        let mut files = Vec::new();
        for ent in rd {
            let ent = ent.map_err(boxed)?;
            let path = ent.path();
            if path.extension().is_none_or(|e| e != "jsonl") {
                continue;
            }
            let md = ent.metadata().map_err(boxed)?;
            if !md.is_file() {
                continue;
            }
            let Some(sid) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let mtime = md.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            files.push((mtime, sid.to_owned(), path));
        }
        files.sort_unstable_by_key(|f| std::cmp::Reverse(f.0));
        if limit > 0 {
            files.truncate(limit);
        }
        let mut out = Vec::with_capacity(files.len());
        for (_, session_id, path) in files {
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
        Ok(out)
    }
}

/// Appends `buf` to `f` (opened on `path` for appending) as one unit: when the write fails
/// partway, the file is cut back to its previous length so no prefix of the unit (say a
/// boundary without its snapshot) survives. The caller holds `mu`.
pub(crate) fn write_unit(path: &Path, f: &mut File, buf: &[u8]) -> Result<(), Error> {
    let before = f.metadata().map_err(boxed)?.len();
    if let Err(e) = f.write_all(buf) {
        // A separate handle: an append-only handle cannot truncate on Windows. Should the cut
        // fail too, the next open repairs the torn final line.
        let _ = OpenOptions::new()
            .write(true)
            .open(path)
            .and_then(|t| t.set_len(before));
        return Err(boxed(e));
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
    let mut start = 0;
    let mut end = len;
    let mut chunk = vec![0u8; TAIL_CHUNK];
    while end > 0 {
        let n = end.min(TAIL_CHUNK as u64);
        let off = end - n;
        let c = &mut chunk[..usize::try_from(n).expect("chunk fits usize")];
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(c)?;
        if let Some(i) = c.iter().rposition(|&b| b == b'\n') {
            start = off + i as u64 + 1;
            break;
        }
        end = off;
    }
    let mut line = Vec::new();
    f.seek(SeekFrom::Start(start))?;
    (&mut f).take(len - start).read_to_end(&mut line)?;
    while line.last() == Some(&b'\r') {
        line.pop();
    }
    if serde_json::from_slice::<Record>(&line).is_ok() {
        f.seek(SeekFrom::End(0))?;
        f.write_all(b"\n")
    } else {
        f.set_len(start)
    }
}
