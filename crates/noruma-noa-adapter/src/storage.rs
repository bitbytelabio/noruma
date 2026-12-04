//! Disk archives, atomic JSON state store, and subagent ledger inheritance.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::mem::DropGuard;
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use noruma_noa::{
    Archiver, CompressionBlock, CompressionState, NoaError, NudgeState, Stats, Tier,
    archive_file_name, archive_tier_dir, create_initial_state,
};
use noruma_tool::sys::{self, path_error};
use serde::{Deserialize, Serialize};

use crate::error::{NoaAdapterError, Result};

fn join(a: &str, b: &str) -> String {
    sys::join(&[Path::new(a), Path::new(b)])
        .to_string_lossy()
        .into_owned()
}

fn dir(p: &str) -> String {
    Path::new(p)
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .map(|d| d.to_string_lossy().into_owned())
        .unwrap_or_else(|| ".".to_owned())
}

pub(crate) fn exists(p: &str) -> bool {
    fs::metadata(p).is_ok()
}

pub(crate) fn remove(p: &str) -> Result<(), io::Error> {
    let path = Path::new(p);
    let Err(e) = fs::remove_file(path) else {
        return Ok(());
    };
    match fs::remove_dir(path) {
        Ok(()) => Ok(()),
        Err(e1) if e1.raw_os_error() == Some(20) => Err(e),
        Err(e1) => Err(e1),
    }
}

fn remove_text(p: &str, e: &io::Error) -> String {
    path_error("remove", Path::new(p), e)
}

static RAND: AtomicU32 = AtomicU32::new(0);

fn next_random() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let n = RAND.fetch_add(0x9e37_79b9, Ordering::Relaxed) ^ nanos ^ std::process::id();
    n.to_string()
}

fn create_temp(
    dir: &str,
    prefix: &str,
    suffix: &str,
) -> std::result::Result<(File, String), String> {
    let mut tries = 0;
    loop {
        let name = format!("{}{prefix}{}{suffix}", with_slash(dir), next_random());
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&name)
        {
            Ok(f) => return Ok((f, name)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                tries += 1;
                if tries < 10000 {
                    continue;
                }
                return Err(format!(
                    "createtemp {}{prefix}*{suffix}: file already exists",
                    with_slash(dir)
                ));
            }
            Err(e) => return Err(path_error("open", Path::new(&name), &e)),
        }
    }
}

fn with_slash(dir: &str) -> String {
    if dir.is_empty() || dir.ends_with('/') {
        dir.to_owned()
    } else {
        format!("{dir}/")
    }
}

fn write_atomic(
    target: &str,
    content: &[u8],
    pattern: &str,
    what: &str,
) -> std::result::Result<(), String> {
    let (mut f, tmp) = create_temp(&dir(target), pattern, ".tmp")
        .map_err(|e| format!("create temp {what}: {e}"))?;
    let guard = DropGuard::new(tmp.clone(), |path| {
        let _ = remove(&path);
    });
    if let Err(e) = f.write_all(content) {
        drop(f);
        return Err(format!(
            "write {what}: {}",
            path_error("write", Path::new(&tmp), &e)
        ));
    }
    drop(f);
    if let Err(e) = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o644)) {
        let text = path_error("chmod", Path::new(&tmp), &e);
        return Err(if what == "archive" {
            format!("chmod archive: {text}")
        } else {
            text
        });
    }
    if let Err(e) = rename(&tmp, target) {
        let verb = if what == "archive" {
            "install archive"
        } else {
            "install state"
        };
        return Err(format!("{verb}: rename {tmp} {target}: {e}"));
    }
    DropGuard::dismiss(guard);
    Ok(())
}

fn rename(old: &str, new: &str) -> std::result::Result<(), String> {
    use std::os::unix::fs::MetadataExt as _;
    if let Ok(fi) = fs::symlink_metadata(new)
        && fi.is_dir()
    {
        match fs::symlink_metadata(old) {
            Err(e) => return Err(e.to_string()),
            Ok(ofi) if new == old || (ofi.dev(), ofi.ino()) != (fi.dev(), fi.ino()) => {
                return Err("file exists".to_owned());
            }
            Ok(_) => {}
        }
    }
    fs::rename(old, new).map_err(|e| e.to_string())
}

#[derive(Debug)]
pub struct FileArchiver {
    mu: Mutex<()>,
    root: String,
}

#[must_use]
pub fn new_file_archiver(root: impl AsRef<Path>) -> Arc<dyn Archiver + Send + Sync> {
    Arc::new(FileArchiver {
        mu: Mutex::new(()),
        root: root.as_ref().to_string_lossy().into_owned(),
    })
}

fn archive_paths(
    root: &str,
    tier: Tier,
    block_id: &str,
    start: &str,
    end: &str,
) -> (String, String) {
    let rel = join(
        &archive_tier_dir(tier),
        &archive_file_name(block_id, start, end),
    );
    (join(root, &rel), rel)
}

impl Archiver for FileArchiver {
    fn write(
        &self,
        tier: Tier,
        block_id: &str,
        start_ref: &str,
        end_ref: &str,
        content: &[u8],
    ) -> noruma_noa::Result<(String, String)> {
        let _g = self
            .mu
            .lock()
            .unwrap_or_else(|e| panic!("noaadapter: archive lock: {e}"));
        let (abs, rel) = archive_paths(&self.root, tier, block_id, start_ref, end_ref);
        let d = dir(&abs);
        sys::mkdir_all(Path::new(&d), 0o755).map_err(|e| {
            NoaError::archive(format!(
                "create archive dir: {}",
                path_error("mkdir", Path::new(&d), &e)
            ))
        })?;
        write_atomic(&abs, content, ".noa-", "archive").map_err(NoaError::archive)?;
        Ok((abs, rel))
    }

    fn remove(&self, abs: &str) -> noruma_noa::Result<()> {
        let _g = self
            .mu
            .lock()
            .unwrap_or_else(|e| panic!("noaadapter: archive lock: {e}"));
        match remove(abs) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => {
                Err(NoaError::archive(remove_text(abs, &e)))
            }
            _ => Ok(()),
        }
    }
}

pub struct ReuseArchiver {
    inner: Arc<dyn Archiver + Send + Sync>,
    root: String,
}

#[must_use]
pub fn new_reuse_archiver(root: impl AsRef<Path>) -> Arc<dyn Archiver + Send + Sync> {
    let root = root.as_ref().to_string_lossy().into_owned();
    Arc::new(ReuseArchiver {
        inner: new_file_archiver(&root),
        root,
    })
}

impl Archiver for ReuseArchiver {
    fn write(
        &self,
        tier: Tier,
        block_id: &str,
        start_ref: &str,
        end_ref: &str,
        content: &[u8],
    ) -> noruma_noa::Result<(String, String)> {
        let (abs, rel) = archive_paths(&self.root, tier, block_id, start_ref, end_ref);
        if exists(&abs) {
            return Ok((abs, rel));
        }
        self.inner
            .write(tier, block_id, start_ref, end_ref, content)
    }

    fn remove(&self, _abs: &str) -> noruma_noa::Result<()> {
        Ok(())
    }
}

// --- state file (wire-compatible v1 JSON) ----------------------------------------

const STATE_FILE_VERSION: i64 = 1;

fn is_empty_vec(v: &Option<Vec<String>>) -> bool {
    v.as_ref().is_none_or(Vec::is_empty)
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct StateFile {
    version: i64,
    #[serde(rename = "sessionId")]
    session_id: String,
    #[serde(rename = "nextBlockId")]
    next_block_id: u64,
    blocks: Option<Vec<BlockJson>>,
    #[serde(rename = "messageRefs")]
    message_refs: RefMapJson,
    #[serde(rename = "tokenSnapshot", skip_serializing_if = "Option::is_none")]
    token_snapshot: Option<BTreeMap<String, u64>>,
    nudge: NudgeJson,
    stats: StatsJson,
    #[serde(rename = "derivedFrom", skip_serializing_if = "String::is_empty")]
    derived_from: String,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct BlockJson {
    #[serde(rename = "blockId")]
    block_id: String,
    tier: i64,
    #[serde(skip_serializing_if = "String::is_empty")]
    topic: String,
    summary: String,
    #[serde(rename = "directMessageIds", skip_serializing_if = "is_empty_vec")]
    direct_message_ids: Option<Vec<String>>,
    #[serde(rename = "effectiveMessageIds", skip_serializing_if = "is_empty_vec")]
    effective_message_ids: Option<Vec<String>>,
    #[serde(rename = "directBlockIds", skip_serializing_if = "is_empty_vec")]
    direct_block_ids: Option<Vec<String>>,
    #[serde(rename = "archivePath", skip_serializing_if = "String::is_empty")]
    archive_path: String,
    #[serde(rename = "archiveRel", skip_serializing_if = "String::is_empty")]
    archive_rel: String,
    #[serde(rename = "compressedTokens")]
    compressed_tokens: u64,
    #[serde(rename = "startRef", skip_serializing_if = "String::is_empty")]
    start_ref: String,
    #[serde(rename = "endRef", skip_serializing_if = "String::is_empty")]
    end_ref: String,
    #[serde(rename = "createdAt", skip_serializing_if = "is_zero")]
    created_at: i64,
    active: bool,
    #[serde(rename = "compressCallId", skip_serializing_if = "String::is_empty")]
    compress_call_id: String,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(n: &i64) -> bool {
    *n == 0
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct RefMapJson {
    #[serde(rename = "byRaw")]
    by_raw: Option<BTreeMap<String, String>>,
    #[serde(rename = "byRef")]
    by_ref: Option<BTreeMap<String, String>>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct NudgeJson {
    #[serde(rename = "lastPerMessageNudgeTokens")]
    last_per_message_nudge_tokens: u64,
    #[serde(rename = "lastNudgeShownTokens")]
    last_nudge_shown_tokens: u64,
    #[serde(rename = "lastShownByTier", skip_serializing_if = "Option::is_none")]
    last_shown_by_tier: Option<BTreeMap<String, u64>>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct StatsJson {
    #[serde(rename = "tokensCompressed")]
    tokens_compressed: u64,
    #[serde(rename = "compressionCount")]
    compression_count: u64,
}

#[derive(Debug)]
pub struct StateStore {
    path: String,
    cache: Mutex<Option<CompressionState>>,
}

impl StateStore {
    #[must_use]
    pub fn new(root: impl AsRef<Path>) -> StateStore {
        let root_str = root.as_ref().to_string_lossy();
        let path = if root_str.is_empty() {
            String::new()
        } else {
            join(&root_str, "state.json")
        };
        StateStore {
            path,
            cache: Mutex::new(None),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<CompressionState>> {
        self.cache
            .lock()
            .unwrap_or_else(|e| panic!("noaadapter: state store lock: {e}"))
    }

    pub fn save(&self, st: &CompressionState) -> Result<()> {
        let mut cache = self.lock();
        *cache = Some(st.clone());
        if self.path.is_empty() {
            return Ok(());
        }
        self.write_atomic(st).map_err(NoaAdapterError::Store)
    }

    pub fn load(&self, session_id: &str, archive_root: &str) -> Result<CompressionState> {
        let mut cache = self.lock();
        if let Some(st) = cache.as_ref() {
            return Ok(st.clone());
        }
        if self.path.is_empty() {
            let st = create_initial_state(session_id, archive_root);
            *cache = Some(st.clone());
            return Ok(st);
        }
        let st = self
            .read_file(session_id, archive_root)
            .map_err(NoaAdapterError::Store)?;
        *cache = Some(st.clone());
        Ok(st)
    }

    #[must_use]
    pub fn exists(&self) -> bool {
        !self.path.is_empty() && exists(&self.path)
    }

    fn read_file(
        &self,
        session_id: &str,
        archive_root: &str,
    ) -> std::result::Result<CompressionState, String> {
        let path = Path::new(&self.path);
        let mut file = match File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Ok(create_initial_state(session_id, archive_root));
            }
            Err(e) => return Err(path_error("open", path, &e)),
        };
        let mut raw = Vec::new();
        file.read_to_end(&mut raw)
            .map_err(|e| path_error("read", path, &e))?;
        let f: StateFile =
            serde_json::from_slice(&raw).map_err(|e| format!("parse state file: {e}"))?;
        if f.version != STATE_FILE_VERSION {
            return Err(format!(
                "state file version {}, want {STATE_FILE_VERSION}",
                f.version
            ));
        }
        Ok(from_file(f, session_id, archive_root))
    }

    fn write_atomic(&self, st: &CompressionState) -> std::result::Result<(), String> {
        let d = dir(&self.path);
        sys::mkdir_all(Path::new(&d), 0o755).map_err(|e| {
            format!(
                "create state dir: {}",
                path_error("mkdir", Path::new(&d), &e)
            )
        })?;
        let data =
            serde_json::to_vec_pretty(&to_file(st)).map_err(|e| format!("encode state: {e}"))?;
        write_atomic(&self.path, &data, ".noa-state-", "state")
    }
}

fn to_file(st: &CompressionState) -> StateFile {
    let blocks: Vec<BlockJson> = st
        .blocks()
        .iter()
        .map(|b| BlockJson {
            block_id: b.block_id.clone(),
            tier: b.tier.as_i64(),
            topic: b.topic.clone(),
            summary: b.summary.clone(),
            direct_message_ids: (!b.direct_message_ids.is_empty())
                .then(|| b.direct_message_ids.clone()),
            effective_message_ids: (!b.effective_message_ids.is_empty())
                .then(|| b.effective_message_ids.clone()),
            direct_block_ids: (!b.direct_block_ids.is_empty()).then(|| b.direct_block_ids.clone()),
            archive_path: b.archive_path.clone(),
            archive_rel: b.archive_rel.clone(),
            compressed_tokens: b.compressed_tokens,
            start_ref: b.start_ref.clone(),
            end_ref: b.end_ref.clone(),
            created_at: b.created_at,
            active: b.active,
            compress_call_id: b.compress_call_id.clone(),
        })
        .collect();
    let by_tier: BTreeMap<String, u64> = st
        .nudge
        .last_shown_by_tier
        .iter()
        .map(|(t, n)| (t.to_string(), *n))
        .collect();
    StateFile {
        version: STATE_FILE_VERSION,
        session_id: st.session_id.clone(),
        next_block_id: st.next_block_id,
        blocks: (!blocks.is_empty()).then_some(blocks),
        message_refs: RefMapJson {
            by_raw: Some(st.message_refs.by_raw.clone()),
            by_ref: Some(st.message_refs.by_ref.clone()),
        },
        token_snapshot: (!st.token_snapshot.is_empty()).then(|| st.token_snapshot.clone()),
        nudge: NudgeJson {
            last_per_message_nudge_tokens: st.nudge.last_per_message_nudge_tokens,
            last_nudge_shown_tokens: st.nudge.last_nudge_shown_tokens,
            last_shown_by_tier: (!by_tier.is_empty()).then_some(by_tier),
        },
        stats: StatsJson {
            tokens_compressed: st.stats.tokens_compressed,
            compression_count: st.stats.compression_count,
        },
        derived_from: String::new(),
    }
}

fn sscan_d(k: &str) -> Option<i64> {
    let mut rest = k;
    loop {
        let c = rest.chars().next()?;
        if c == '\n' {
            return None;
        }
        if c == '\r' && rest[1..].starts_with('\n') {
            return None;
        }
        if !c.is_whitespace() {
            break;
        }
        rest = &rest[c.len_utf8()..];
    }
    let mut tok = String::new();
    if let Some(c) = rest.chars().next()
        && (c == '+' || c == '-')
    {
        tok.push(c);
        rest = &rest[1..];
    }
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    if digits.is_empty() {
        return None;
    }
    tok.push_str(&digits);
    tok.parse::<i64>().ok()
}

fn from_file(f: StateFile, session_id: &str, archive_root: &str) -> CompressionState {
    let mut st = create_initial_state(session_id, archive_root);
    if !f.session_id.is_empty() {
        st.session_id = f.session_id;
    }
    st.next_block_id = f.next_block_id.max(1);
    if let Some(m) = f.message_refs.by_raw {
        st.message_refs.by_raw = m;
    }
    if let Some(m) = f.message_refs.by_ref {
        st.message_refs.by_ref = m;
    }
    if let Some(m) = f.token_snapshot {
        st.token_snapshot = m;
    }
    st.nudge = NudgeState {
        last_per_message_nudge_tokens: f.nudge.last_per_message_nudge_tokens,
        last_nudge_shown_tokens: f.nudge.last_nudge_shown_tokens,
        last_shown_by_tier: BTreeMap::new(),
    };
    for (k, v) in f.nudge.last_shown_by_tier.unwrap_or_default() {
        if let Some(n) = sscan_d(&k)
            && let Ok(t) = Tier::try_from(n)
        {
            st.nudge.last_shown_by_tier.insert(t, v);
        }
    }
    st.stats = Stats {
        tokens_compressed: f.stats.tokens_compressed,
        compression_count: f.stats.compression_count,
    };
    st.blocks = f
        .blocks
        .unwrap_or_default()
        .into_iter()
        .map(|b| CompressionBlock {
            block_id: b.block_id,
            tier: Tier::try_from(b.tier).unwrap_or(Tier::T1),
            topic: b.topic,
            summary: b.summary,
            direct_message_ids: b.direct_message_ids.unwrap_or_default(),
            effective_message_ids: b.effective_message_ids.unwrap_or_default(),
            direct_block_ids: b.direct_block_ids.unwrap_or_default(),
            archive_path: b.archive_path,
            archive_rel: b.archive_rel,
            compressed_tokens: b.compressed_tokens,
            start_ref: b.start_ref,
            end_ref: b.end_ref,
            created_at: b.created_at,
            active: b.active,
            compress_call_id: b.compress_call_id,
        })
        .collect();
    st
}

const MAX_INHERIT_DEPTH: usize = 8;

#[must_use]
pub fn derive_child_state(
    parent: &CompressionState,
    child_session_id: &str,
    child_archive_root: &str,
) -> CompressionState {
    let mut child = parent.clone();
    child.session_id = child_session_id.to_owned();
    child.archive_root = child_archive_root.to_owned();
    child.nudge = NudgeState::default();
    child.stats = Stats::default();
    child
}

#[must_use]
pub fn subagent_archive_root(base: impl AsRef<Path>, session_id: &str, agent_id: &str) -> PathBuf {
    sys::join(&[
        base.as_ref(),
        Path::new(session_id),
        Path::new("subagents"),
        Path::new(agent_id),
    ])
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct InheritOptions {
    #[serde(alias = "ArchiveBaseDir")]
    pub archive_base_dir: PathBuf,
    #[serde(alias = "SessionID")]
    pub session_id: String,
    #[serde(alias = "ParentIDs")]
    pub parent_ids: Vec<String>,
}

#[must_use]
pub fn inherit_state(o: &InheritOptions) -> Option<(CompressionState, String)> {
    let base = o.archive_base_dir.to_string_lossy();
    let root = join(&base, &o.session_id);
    for (i, parent_id) in o.parent_ids.iter().enumerate() {
        if i >= MAX_INHERIT_DEPTH {
            break;
        }
        if parent_id.is_empty() || *parent_id == o.session_id {
            continue;
        }
        let parent_root = join(&base, parent_id);
        let store = StateStore::new(&parent_root);
        if !store.exists() {
            continue;
        }
        match store.load(parent_id, &parent_root) {
            Ok(st) if !st.blocks().is_empty() => {
                return Some((
                    derive_child_state(&st, &o.session_id, &root),
                    parent_id.clone(),
                ));
            }
            _ => {}
        }
    }
    None
}

pub(crate) fn join_path(a: &Path, b: &str) -> String {
    join(&a.to_string_lossy(), b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sscanf_d() {
        for (k, want) in [
            ("2", Some(2)),
            (" 3x", Some(3)),
            ("+4", Some(4)),
            ("-1", Some(-1)),
            ("\n1", None),
            ("1_0", Some(1)),
            ("x", None),
            ("", None),
            ("99999999999999999999", None),
        ] {
            assert_eq!(sscan_d(k), want, "{k:?}");
        }
    }
}
