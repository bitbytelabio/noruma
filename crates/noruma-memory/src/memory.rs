//! File-backed persistent memory store. Each memory is a markdown file with frontmatter
//! (name / description / type) inside the store directory, indexed by `MEMORY.md`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use chrono::{DateTime, Utc};
use noruma_tool::sys;
use regex::Regex;

use crate::learned::LEARNED_FILE;
use crate::redact::redact_memory_secrets;

/// Memory classification string.
pub type Type = String;

pub const TYPE_USER: &str = "user";
pub const TYPE_FEEDBACK: &str = "feedback";
pub const TYPE_PROJECT: &str = "project";
pub const TYPE_REFERENCE: &str = "reference";

/// Single stored memory fact.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub name: String,
    pub description: String,
    pub typ: Type,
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

fn slug_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new("[^a-z0-9]+").expect("valid pattern"))
}

/// Converts `name` to a lowercase alphanumeric-and-hyphen slug.
pub fn slug(name: &str) -> String {
    let lower = name.to_lowercase();
    let s = slug_re().replace_all(&lower, "-");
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

impl Store {
    /// Roots a store at `dir` (created lazily on first write).
    pub fn new(dir: impl Into<PathBuf>) -> Store {
        Store { dir: dir.into() }
    }

    fn ensure(&self) -> Result<(), String> {
        sys::mkdir_all(&self.dir, 0o755).map_err(|e| sys::path_error("mkdir", &self.dir, &e))
    }

    /// Scans all memory files (excluding `MEMORY.md`), newest first.
    pub fn scan(&self) -> Result<Vec<Memory>, String> {
        let rd = match fs::read_dir(&self.dir) {
            Ok(rd) => rd,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(sys::path_error("open", &self.dir, &e)),
        };
        let mut entries = Vec::new();
        for ent in rd {
            let ent = ent.map_err(|e| sys::path_error("readdirent", &self.dir, &e))?;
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
    pub fn read(&self, name: &str) -> Result<Memory, String> {
        if name.trim().is_empty() {
            return Err("memory: name is required".to_owned());
        }
        let p = self.dir.join(format!("{}.md", file_slug(name)));
        self.read_file(&p)
    }

    fn read_file(&self, path: &Path) -> Result<Memory, String> {
        let data = sys::read_file(path).map_err(|e| sys::path_error("read", path, &e))?;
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
    pub fn save(&self, m: &Memory) -> Result<(), String> {
        self.ensure()?;
        if m.name.trim().is_empty() {
            return Err("memory: name is required".to_owned());
        }
        let sanitized = Memory {
            name: sanitize_frontmatter_field(&redact_memory_secrets(&m.name)),
            description: sanitize_frontmatter_field(&redact_memory_secrets(&m.description)),
            typ: sanitize_frontmatter_field(&m.typ),
            content: redact_memory_secrets(&m.content),
            ..Memory::default()
        };
        let path = self.dir.join(format!("{}.md", file_slug(&sanitized.name)));
        sys::write_file(&path, render_frontmatter(&sanitized).as_bytes(), 0o644)
            .map_err(|e| sys::path_error("write", &path, &e))?;
        self.rebuild_index()
    }

    /// Returns `MEMORY.md` content, rebuilding from scan if absent.
    pub fn index(&self) -> String {
        match sys::read_file(&self.dir.join(INDEX_FILE)) {
            Ok(data) => String::from_utf8_lossy(&data).into_owned(),
            Err(_) => self.build_index(),
        }
    }

    fn rebuild_index(&self) -> Result<(), String> {
        let p = self.dir.join(INDEX_FILE);
        sys::write_file(&p, self.build_index().as_bytes(), 0o644)
            .map_err(|e| sys::path_error("write", &p, &e))
    }

    fn build_index(&self) -> String {
        let mems = self.scan().unwrap_or_default();
        let mut b = String::from("# Memory\n\n");
        if mems.is_empty() {
            b.push_str("(no memories yet)\n");
            return b;
        }
        for m in &mems {
            b.push_str(&format!(
                "- [{}]({}.md) — {}\n",
                sanitize_frontmatter_field(&m.name),
                file_slug(&m.name),
                sanitize_frontmatter_field(&m.description),
            ));
        }
        b
    }
}

/// Parses optional `---` frontmatter (`name`, `description`, `type`) and markdown body.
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
                    "type" => m.typ = v.trim().to_owned(),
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
pub fn render_frontmatter(m: &Memory) -> String {
    let name = sanitize_frontmatter_field(&m.name);
    let description = sanitize_frontmatter_field(&m.description);
    let typ = sanitize_frontmatter_field(&m.typ);
    let mut b = format!("---\nname: {name}\ndescription: {description}\n");
    if !typ.is_empty() {
        b.push_str(&format!("type: {typ}\n"));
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
    fn frontmatter_round_trip() {
        let m = Memory {
            name: "N".into(),
            description: "D".into(),
            typ: TYPE_USER.into(),
            content: "Body line".into(),
            ..Memory::default()
        };
        let rendered = render_frontmatter(&m);
        let parsed = parse_frontmatter(&rendered);
        assert_eq!(parsed.name, "N");
        assert_eq!(parsed.description, "D");
        assert_eq!(parsed.typ, TYPE_USER);
        assert_eq!(parsed.content.trim(), "Body line");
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
                    typ: TYPE_PROJECT.into(),
                    content: "Use token sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456".into(),
                    ..Memory::default()
                })
                .expect("save");
            let loaded = store.read(name).expect("read back");
            assert_eq!(loaded.name, name);
            assert_eq!(loaded.typ, TYPE_PROJECT);
            assert!(!loaded.description.contains('\n'));
            assert!(!loaded.content.contains("sk-ant-api03"));
            assert!(loaded.content.contains("[REDACTED]"));
        }
        assert!(!dir.join(LEARNED_FILE).exists());
        assert_eq!(store.scan().expect("scan").len(), 3);
        let _ = fs::remove_dir_all(&dir);
    }
}
