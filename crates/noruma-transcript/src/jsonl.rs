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
use noruma_llm::context::{self, Error, MessageError};
use noruma_llm::types::{Message, Usage};
use serde::Deserialize;

use crate::transcript::{
    LoadError, Record, Resumed, SessionInfo, TYPE_BOUNDARY, TYPE_MESSAGE, TYPE_MODEL,
    TYPE_TTSR_INJECTION, lock, preview_of, push_rules,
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
    #[serde(borrow)]
    model: Cow<'a, str>,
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

    /// Atomically appends `recs` to `path` only if the chain currently has no records.
    pub(crate) fn append_if_empty(&self, path: &Path, recs: &[Record]) -> Result<bool, Error> {
        if recs.is_empty() {
            return Ok(false);
        }
        let mut buf = Vec::new();
        for r in recs {
            serde_json::to_writer(&mut buf, r).map_err(boxed)?;
            buf.push(b'\n');
        }
        let _g = lock(&self.mu);
        if self.scan(path, false, false)?.records > 0 {
            return Ok(false);
        }
        let mut f = self.open_for_append(path)?;
        write_unit(path, &mut f, &buf)?;
        Ok(true)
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
            if p.r#type == TYPE_MODEL {
                s.model.clear();
                s.model.push_str(&p.model);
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
            model: s.model,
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
        if limit > 0 {
            out.truncate(limit);
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::{TYPE_FORK, new_session_id};
    use noruma_llm::types::{ROLE_ASSISTANT, text_block, user_text};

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
            new_session_id()
        )))
    }

    fn rec(uuid: &str, typ: &str, msg: Option<Message>) -> Record {
        Record {
            uuid: uuid.to_owned(),
            session_id: "s".to_owned(),
            timestamp: "2023-11-14T22:13:20Z".to_owned(),
            r#type: typ.to_owned(),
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

    fn assistant(s: &str) -> Message {
        Message::new(ROLE_ASSISTANT, vec![text_block(s)])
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
        let (a, b) = (rec("u1", TYPE_MESSAGE, None), rec("u2", TYPE_MESSAGE, None));
        write(&path, &format!("{}\r\n\r\n\n{}\n", line(&a), line(&b)));
        let recs = JsonlStore::new(&t.0).load(&path).unwrap();
        assert_eq!(uuids(&recs), ["u1", "u2"]);
    }

    #[test]
    fn torn_line_with_newline_is_corrupt_not_torn() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = t.0.join("s.jsonl");
        let ok = line(&rec("u1", TYPE_MESSAGE, None));
        write(&path, &format!("{ok}\nbad\n"));
        let err = store.load(&path).unwrap_err();
        assert!(err.records.is_empty());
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
            &format!("{}\n{garbage}", line(&rec("u1", TYPE_MESSAGE, None))),
        );
        store
            .append(&path, &[rec("u2", TYPE_MESSAGE, None)])
            .unwrap();
        let content = fs::read_to_string(&path).unwrap();
        assert!(!content.contains("xxx"));
        assert_eq!(content.lines().count(), 2);
        assert_eq!(uuids(&store.load(&path).unwrap()), ["u1", "u2"]);

        // A decodable final line ending in `\r` is completed, not cut.
        write(
            &path,
            &format!("{}\r", line(&rec("u3", TYPE_MESSAGE, None))),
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
            .append(&path, &[rec("u1", TYPE_MESSAGE, None)])
            .unwrap();
        assert_eq!(uuids(&store.load(&path).unwrap()), ["u1"]);

        let deep = t.0.join("a").join("b").join("c.jsonl");
        store
            .append(&deep, &[rec("u2", TYPE_MESSAGE, None)])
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
        let ok = line(&rec("u1", TYPE_MESSAGE, Some(user_text("hi"))));
        write(&t.0.join("x.txt"), &format!("{ok}\n"));
        fs::create_dir_all(t.0.join("d.jsonl")).unwrap();
        write(&t.0.join("e.jsonl"), "");
        write(&t.0.join("c.jsonl"), "bad\n");
        write(&t.0.join("ok.jsonl"), &format!("{ok}\n"));
        let list = JsonlStore::new(&t.0).list(0).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].session_id, "ok");
        assert_eq!(list[0].preview, "hi");
        assert_eq!(list[0].records, 1);

        // `limit: 1` still returns `ok` even if newer empty/corrupt files exist.
        write(&t.0.join("z_empty.jsonl"), "");
        write(&t.0.join("z_corrupt.jsonl"), "not-json\n");
        let top1 = JsonlStore::new(&t.0).list(1).unwrap();
        assert_eq!(top1.len(), 1);
        assert_eq!(top1[0].session_id, "ok");
    }

    #[test]
    fn scan_tail_resets_at_each_boundary_and_preview_is_first_user_text() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = t.0.join("s.jsonl");
        let mut first = rec("u1", TYPE_MESSAGE, Some(user_text("  hello  ")));
        first.timestamp = "2023-11-14T22:13:19Z".to_owned();
        let last = rec("u5", TYPE_MESSAGE, Some(user_text("tail")));
        let recs = [
            first,
            rec("u2", TYPE_BOUNDARY, None),
            rec("u3", TYPE_MESSAGE, Some(assistant("a"))),
            rec("u4", TYPE_BOUNDARY, None),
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
                    rec("a1", TYPE_MESSAGE, Some(assistant("first"))),
                    rec("a2", TYPE_MESSAGE, Some(user_text("é".repeat(300)))),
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
        let mut r = rec("u1", TYPE_MESSAGE, None);
        r.timestamp = "garbage".to_owned();
        write(&t.0.join("g.jsonl"), &format!("{}\n", line(&r)));
        let list = JsonlStore::new(&t.0).list(0).unwrap();
        assert_eq!(list[0].created_at_ms, 0);
        assert_eq!(list[0].updated_at_ms, 0);
    }

    #[test]
    fn scan_parent_session_takes_latest_fork_marker() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let path = t.0.join("s.jsonl");
        let mut a = rec("f1", TYPE_FORK, None);
        a.parent_session = "a".to_owned();
        let mut b = rec("f2", TYPE_FORK, None);
        b.parent_session = "b".to_owned();
        store
            .append(&path, &[a, rec("m", TYPE_MESSAGE, None), b])
            .unwrap();
        assert_eq!(store.scan(&path, false, false).unwrap().parent_session, "b");
    }

    #[test]
    fn resume_skips_records_without_message() {
        let t = tmp();
        let store = JsonlStore::new(&t.0);
        let mut ttsr = rec("u3", TYPE_TTSR_INJECTION, None);
        ttsr.injected_rules = vec!["r".to_owned()];
        store
            .append(
                &store.main_path("sid"),
                &[
                    rec("u1", TYPE_MESSAGE, Some(user_text("old"))),
                    rec("u2", TYPE_BOUNDARY, None),
                    ttsr,
                    rec("u4", TYPE_MESSAGE, Some(user_text("new"))),
                ],
            )
            .unwrap();
        let r = store.resume("sid").unwrap();
        let texts: Vec<String> = r.messages.iter().map(Message::text).collect();
        assert_eq!(texts, ["new"]);
        assert_eq!(r.injected_rules, ["r"]);
        assert_eq!(r.last_uuid, "u4");
    }
}
