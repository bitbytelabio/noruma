//! File-backed persistent memory store. Each memory is a markdown file with frontmatter
//! (name / description / type) inside the store directory, indexed by `MEMORY.md`.

use std::fmt::{self, Write as _};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{LazyLock, Mutex, MutexGuard};

use chrono::{DateTime, Utc};
use noruma_tool::sys;
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::error::{MemoryError, Result};
use crate::learned::LEARNED_FILE;
use crate::redact::redact_memory_secrets;

/// Classification of a stored [`Memory`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    /// Facts about the user (role, preferences, background).
    User,
    /// Guidance on how the agent should work or respond.
    Feedback,
    /// Ongoing project state, architecture, or constraints.
    Project,
    /// Pointers to external resources, docs, or systems.
    Reference,
}

impl MemoryKind {
    /// Canonical lowercase frontmatter and wire identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Feedback => "feedback",
            Self::Project => "project",
            Self::Reference => "reference",
        }
    }
}

impl fmt::Display for MemoryKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MemoryKind {
    type Err = MemoryError;

    fn from_str(s: &str) -> Result<Self> {
        let trimmed = s.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "user" => Ok(Self::User),
            "feedback" => Ok(Self::Feedback),
            "project" => Ok(Self::Project),
            "reference" => Ok(Self::Reference),
            _ => Err(MemoryError::InvalidKind(trimmed.to_owned())),
        }
    }
}

/// Single stored memory fact.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub name: String,
    pub description: String,
    pub kind: Option<MemoryKind>,
    pub content: String,
    pub path: PathBuf,
    /// Last modification time (`None` when unknown).
    pub mod_time: Option<DateTime<Utc>>,
}

/// Directory-backed memory store.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Store {
    pub dir: PathBuf,
}

pub const INDEX_FILE: &str = "MEMORY.md";

static SLUG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new("[^a-z0-9]+").expect("valid pattern"));

/// Converts `name` to a lowercase alphanumeric-and-hyphen slug.
#[must_use]
pub fn slug(name: &str) -> String {
    let lower = name.to_lowercase();
    let s = SLUG_RE.replace_all(&lower, "-");
    s.trim_matches('-').to_owned()
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Safe filename stem for `name`: never empty (deterministic hash fallback for non-ASCII /
/// punctuation-only names) and never collides with reserved files (`MEMORY.md`, `learned.md`).
#[must_use]
pub fn file_slug(name: &str) -> String {
    let base = slug(name);
    if base.is_empty() {
        return format!("mem-{:016x}", fnv1a_64(name.trim().as_bytes()));
    }
    if base == "memory" || base == "learned" {
        return format!("mem-{base}");
    }
    base
}

fn sanitize_frontmatter_field(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c == '\r' || c == '\n' || c == '\t' {
                ' '
            } else {
                c
            }
        })
        .filter(|c| !c.is_control())
        .collect();
    cleaned.trim().to_owned()
}

/// Serializes the read-change-write of index and lessons: parallel agents of one task each hold
/// their own [`Store`] on the same directory.
pub(crate) fn lock_writes() -> MutexGuard<'static, ()> {
    static WRITES: Mutex<()> = Mutex::new(());
    WRITES
        .lock()
        .expect("no code panics while writing a memory file")
}

/// Writes `path` through a temporary file, so that a reader sees the old text or the new one and
/// a crash or a full disk leaves the old one. The caller holds [`lock_writes`].
pub(crate) fn replace_file(path: &Path, text: &str) -> Result<()> {
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    sys::write_file(&tmp, text.as_bytes(), 0o644)
        .and_then(|()| fs::rename(&tmp, path))
        .map_err(|e| {
            let _ = fs::remove_file(&tmp);
            MemoryError::path_io("write", path, e)
        })
}

impl Store {
    /// Roots a store at `dir` (created lazily on first write).
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    fn ensure(&self) -> Result<()> {
        sys::mkdir_all(&self.dir, 0o755).map_err(|e| MemoryError::path_io("mkdir", &self.dir, e))
    }

    /// Scans all memory files (excluding `MEMORY.md` and `learned.md`), newest first.
    pub fn scan(&self) -> Result<Vec<Memory>> {
        let rd = match fs::read_dir(&self.dir) {
            Ok(rd) => rd,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(MemoryError::path_io("open", &self.dir, e)),
        };
        let mut entries = Vec::new();
        for ent in rd {
            let ent = ent.map_err(|e| MemoryError::path_io("readdirent", &self.dir, e))?;
            let is_dir = ent.file_type().is_ok_and(|t| t.is_dir());
            let name = ent.file_name().to_string_lossy().into_owned();
            entries.push((name, is_dir));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));

        let mut out = Vec::new();
        for (name, is_dir) in entries {
            if is_dir
                || name.eq_ignore_ascii_case(INDEX_FILE)
                || name.eq_ignore_ascii_case(LEARNED_FILE)
                || !name.ends_with(".md")
            {
                continue;
            }
            if let Ok(m) = self.read_file(&self.dir.join(&name)) {
                out.push(m);
            }
        }
        out.sort_by_key(|a| std::cmp::Reverse(a.mod_time));
        Ok(out)
    }

    /// Reads the memory with the given name (or slug).
    pub fn read(&self, name: &str) -> Result<Memory> {
        if name.trim().is_empty() {
            return Err(MemoryError::EmptyName);
        }
        let p = self.dir.join(format!("{}.md", file_slug(name)));
        self.read_file(&p)
    }

    fn read_file(&self, path: &Path) -> Result<Memory> {
        let data = sys::read_file(path).map_err(|e| MemoryError::path_io("read", path, e))?;
        let text = String::from_utf8_lossy(&data);
        let mut m = parse_frontmatter(&text);
        m.path = path.to_path_buf();
        if m.name.is_empty()
            && let Some(stem) = path.file_stem()
        {
            m.name = stem.to_string_lossy().into_owned();
        }
        if let Ok(info) = fs::metadata(path)
            && let Ok(mt) = info.modified()
        {
            m.mod_time = Some(DateTime::<Utc>::from(mt));
        }
        Ok(m)
    }

    /// Writes a memory file (redacting recognizable secrets) and rebuilds `MEMORY.md`.
    pub fn save(&self, m: &Memory) -> Result<()> {
        self.ensure()?;
        if m.name.trim().is_empty() {
            return Err(MemoryError::EmptyName);
        }
        let sanitized = Memory {
            name: sanitize_frontmatter_field(&redact_memory_secrets(&m.name)),
            description: sanitize_frontmatter_field(&redact_memory_secrets(&m.description)),
            kind: m.kind,
            content: redact_memory_secrets(&m.content),
            ..Memory::default()
        };
        let path = self.dir.join(format!("{}.md", file_slug(&sanitized.name)));
        let _writing = lock_writes();
        replace_file(&path, &render_frontmatter(&sanitized))?;
        self.rebuild_index()
    }

    /// Returns `MEMORY.md` content, rebuilding from scan if absent.
    #[must_use]
    pub fn index(&self) -> String {
        match sys::read_file(&self.dir.join(INDEX_FILE)) {
            Ok(data) => String::from_utf8_lossy(&data).into_owned(),
            Err(_) => self.build_index(),
        }
    }

    fn rebuild_index(&self) -> Result<()> {
        replace_file(&self.dir.join(INDEX_FILE), &self.build_index())
    }

    fn build_index(&self) -> String {
        let mems = self.scan().unwrap_or_default();
        let mut b = String::from("# Memory\n\n");
        if mems.is_empty() {
            b.push_str("(no memories yet)\n");
            return b;
        }
        for m in &mems {
            let _ = writeln!(
                b,
                "- [{}]({}.md) — {}",
                sanitize_frontmatter_field(&m.name),
                file_slug(&m.name),
                sanitize_frontmatter_field(&m.description),
            );
        }
        b
    }
}

/// Parses optional `---` frontmatter (`name`, `description`, `type`) and markdown body.
#[must_use]
pub fn parse_frontmatter(s: &str) -> Memory {
    let mut m = Memory::default();
    if let Some(rest) = s.strip_prefix("---") {
        let rest = rest.trim_start_matches(['\r', '\n']);
        if let Some(i) = rest.find("\n---") {
            let head = &rest[..i];
            let body = rest[i + 4..]
                .trim_start_matches('-')
                .trim_start_matches(['\r', '\n']);
            m.content = body.to_owned();
            for line in head.split('\n') {
                let Some((k, v)) = line.split_once(':') else {
                    continue;
                };
                match k.trim() {
                    "name" => m.name = v.trim().to_owned(),
                    "description" => m.description = v.trim().to_owned(),
                    "type" => m.kind = v.trim().parse().ok(),
                    _ => {}
                }
            }
            return m;
        }
    }
    m.content = s.to_owned();
    m
}

/// Serializes `m` as markdown with YAML-like frontmatter.
#[must_use]
pub fn render_frontmatter(m: &Memory) -> String {
    let name = sanitize_frontmatter_field(&m.name);
    let description = sanitize_frontmatter_field(&m.description);
    let mut b = format!("---\nname: {name}\ndescription: {description}\n");
    if let Some(kind) = m.kind {
        let _ = writeln!(b, "type: {kind}");
    }
    b.push_str("---\n\n");
    b.push_str(m.content.trim_end_matches('\n'));
    b.push('\n');
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slug_normalizes() {
        assert_eq!(slug("User Role"), "user-role");
        assert_eq!(slug("  --a--b--  "), "a-b");
        assert_eq!(slug("!!!"), "");
    }

    #[test]
    fn memory_kind_parse_display_and_serde() {
        for (raw, want) in [
            ("user", MemoryKind::User),
            ("feedback", MemoryKind::Feedback),
            ("project", MemoryKind::Project),
            ("reference", MemoryKind::Reference),
            ("  Project ", MemoryKind::Project),
        ] {
            assert_eq!(raw.parse::<MemoryKind>().unwrap(), want);
            assert_eq!(want.to_string(), want.as_str());
            let json = serde_json::to_string(&want).unwrap();
            assert_eq!(json, format!("\"{}\"", want.as_str()));
            assert_eq!(serde_json::from_str::<MemoryKind>(&json).unwrap(), want);
        }
        assert!(matches!(
            "unknown".parse::<MemoryKind>(),
            Err(MemoryError::InvalidKind(_))
        ));
        assert!(matches!(
            "".parse::<MemoryKind>(),
            Err(MemoryError::InvalidKind(_))
        ));
    }

    #[test]
    fn frontmatter_round_trip() {
        let m = Memory {
            name: "N".into(),
            description: "D".into(),
            kind: Some(MemoryKind::User),
            content: "Body line".into(),
            ..Memory::default()
        };
        let rendered = render_frontmatter(&m);
        assert_eq!(
            rendered,
            "---\nname: N\ndescription: D\ntype: user\n---\n\nBody line\n"
        );
        let parsed = parse_frontmatter(&rendered);
        assert_eq!(parsed.name, "N");
        assert_eq!(parsed.description, "D");
        assert_eq!(parsed.kind, Some(MemoryKind::User));
        assert_eq!(parsed.content.trim(), "Body line");

        let untyped = Memory {
            name: "Untyped".into(),
            description: "Desc".into(),
            kind: None,
            content: "Hello".into(),
            ..Memory::default()
        };
        let rendered_untyped = render_frontmatter(&untyped);
        assert_eq!(
            rendered_untyped,
            "---\nname: Untyped\ndescription: Desc\n---\n\nHello\n"
        );
        assert_eq!(parse_frontmatter(&rendered_untyped).kind, None);
    }

    #[test]
    fn reserved_non_ascii_frontmatter_injection_and_secret_redaction() {
        let dir = std::env::temp_dir().join(format!("noruma-mem-p21-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = Store::new(&dir);

        // Reserved names ("learned", "MEMORY") must not clobber reserved files or vanish on scan.
        for name in ["learned", "MEMORY", "日本語"] {
            store
                .save(&Memory {
                    name: name.into(),
                    description: format!("desc for {name}\ntype: forged"),
                    kind: Some(MemoryKind::Project),
                    content: "Use token sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456".into(),
                    ..Memory::default()
                })
                .expect("save");
            let loaded = store.read(name).expect("read back");
            assert_eq!(loaded.name, name);
            assert_eq!(loaded.kind, Some(MemoryKind::Project));
            assert!(!loaded.description.contains('\n'));
            assert!(!loaded.content.contains("sk-ant-api03"));
            assert!(loaded.content.contains("[REDACTED]"));
        }
        assert!(!dir.join(LEARNED_FILE).exists());
        assert_eq!(store.scan().expect("scan").len(), 3);
        let _ = fs::remove_dir_all(&dir);
    }
}
