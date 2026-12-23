//! Local autolearn persistence (`learned.md`) — newest-first, deduplicated, secret-redacted,
//! capped at 100 entries with 2,000-char content and 400-char context limits.

use std::collections::HashSet;
use std::io;

use chrono::{DateTime, Utc};
use noruma_tool::sys;

use crate::error::{MemoryError, Result};
use crate::memory::{Store, lock_writes, replace_file};
use crate::redact::{escape_memories_tag, redact_memory_secrets};

/// Filename holding local autolearned lessons inside a [`Store`] directory.
pub const LEARNED_FILE: &str = "learned.md";
/// Maximum entries retained in `learned.md` (oldest dropped first).
pub const MAX_LEARNED_ENTRIES: usize = 100;
/// Maximum character length of a single learned lesson body.
pub const MAX_LEARNED_CONTENT_CHARS: usize = 2_000;
/// Maximum character length of optional lesson context.
pub const MAX_LEARNED_CONTEXT_CHARS: usize = 400;

const ENTRY_PREFIX: &str = "## ";

/// One persisted lesson entry in `learned.md`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnedEntry {
    pub timestamp: String,
    pub context: Option<String>,
    pub content: String,
}

/// Outcome of [`Store::save_learned_lesson`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveLearnedResult {
    /// Number of newly stored (non-duplicate) entries (0 or 1).
    pub stored: usize,
    /// Total entries currently kept in `learned.md`.
    pub total: usize,
}

fn sanitize_text(raw: &str, max_chars: usize) -> String {
    let redacted = redact_memory_secrets(raw);
    let cleaned: String = redacted
        .chars()
        .filter(|&c| c == '\n' || c == '\t' || !c.is_control())
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    truncate_chars(trimmed, max_chars)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut iter = s.chars();
    let prefix: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{prefix}…")
    } else {
        prefix
    }
}

fn normalize_key(content: &str) -> String {
    content
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn escape_learned_line(line: &str) -> String {
    // Prefix any line matching `^\\*## ` with one extra `\` so embedded markdown `## ` headings
    // cannot split a single entry into multiple sections on reload, while remaining invertible.
    let trimmed = line.trim_start_matches('\\');
    if trimmed.starts_with(ENTRY_PREFIX) {
        format!("\\{line}")
    } else {
        line.to_owned()
    }
}

fn unescape_learned_line(line: &str) -> &str {
    if let Some(rest) = line.strip_prefix('\\')
        && rest.trim_start_matches('\\').starts_with(ENTRY_PREFIX)
    {
        return rest;
    }
    line
}

/// Parses `learned.md` into newest-first entries.
pub fn parse_learned_markdown(text: &str) -> Vec<LearnedEntry> {
    let mut entries = Vec::new();
    let mut current_ts: Option<String> = None;
    let mut current_ctx: Option<String> = None;
    let mut body_lines: Vec<&str> = Vec::new();

    let flush = |ts: Option<String>,
                 ctx: Option<String>,
                 lines: &mut Vec<&str>,
                 out: &mut Vec<LearnedEntry>| {
        if let Some(timestamp) = ts {
            let content = lines.join("\n").trim().to_owned();
            if !content.is_empty() {
                out.push(LearnedEntry {
                    timestamp,
                    context: ctx.filter(|c| !c.trim().is_empty()),
                    content,
                });
            }
        }
        lines.clear();
    };

    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(ENTRY_PREFIX) {
            flush(
                current_ts.take(),
                current_ctx.take(),
                &mut body_lines,
                &mut entries,
            );
            current_ts = Some(rest.trim().to_owned());
            continue;
        }
        if current_ts.is_none() {
            continue;
        }
        if body_lines.is_empty()
            && current_ctx.is_none()
            && let Some(ctx) = line.strip_prefix("_Context:_ ")
        {
            current_ctx = Some(ctx.trim().to_owned());
            continue;
        }
        body_lines.push(unescape_learned_line(line));
    }
    flush(current_ts, current_ctx, &mut body_lines, &mut entries);
    entries
}

/// Renders newest-first entries into `learned.md`.
pub fn render_learned_markdown(entries: &[LearnedEntry]) -> String {
    let mut out = String::from("# Learned Lessons\n");
    for e in entries {
        out.push('\n');
        out.push_str(ENTRY_PREFIX);
        out.push_str(&e.timestamp.replace(['\r', '\n'], " "));
        out.push('\n');
        if let Some(ctx) = &e.context
            && !ctx.trim().is_empty()
        {
            out.push_str("_Context:_ ");
            out.push_str(&ctx.replace(['\r', '\n'], " "));
            out.push('\n');
        }
        out.push('\n');
        for (i, line) in e.content.trim().lines().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            out.push_str(&escape_learned_line(line));
        }
        out.push('\n');
    }
    out
}

impl Store {
    /// Loads persisted learned lessons from `learned.md` (empty when absent).
    pub fn load_learned_lessons(&self) -> Vec<LearnedEntry> {
        let path = self.dir.join(LEARNED_FILE);
        match sys::read_file(&path) {
            Ok(data) => parse_learned_markdown(&String::from_utf8_lossy(&data)),
            Err(_) => Vec::new(),
        }
    }

    /// Saves a single learned lesson to `learned.md` (newest-first, deduplicated, secret-redacted,
    /// capped at 100 entries with 2,000-char content and 400-char context limits).
    pub fn save_learned_lesson(
        &self,
        memory: &str,
        context: Option<&str>,
    ) -> Result<SaveLearnedResult> {
        self.save_learned_lesson_at(memory, context, Utc::now())
    }

    /// [`Store::save_learned_lesson`] with an explicit timestamp (deterministic tests).
    pub fn save_learned_lesson_at(
        &self,
        memory: &str,
        context: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<SaveLearnedResult> {
        let content = sanitize_text(memory, MAX_LEARNED_CONTENT_CHARS);
        if content.is_empty() {
            return Err(MemoryError::EmptyLesson);
        }
        let ctx = context
            .map(|c| sanitize_text(c, MAX_LEARNED_CONTEXT_CHARS))
            .filter(|c| !c.is_empty());

        let _writing = lock_writes();
        let path = self.dir.join(LEARNED_FILE);
        let existing = match sys::read_file(&path) {
            Ok(data) => parse_learned_markdown(&String::from_utf8_lossy(&data)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
            // Going on would replace every kept lesson with the new one.
            Err(e) => return Err(MemoryError::path_io("read", &path, e)),
        };
        let new_key = normalize_key(&content);
        let mut seen = HashSet::new();
        seen.insert(new_key.clone());

        let mut merged = Vec::with_capacity((existing.len() + 1).min(MAX_LEARNED_ENTRIES));
        let mut already_present = false;
        merged.push(LearnedEntry {
            timestamp: now.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
            context: ctx,
            content,
        });

        for e in existing {
            let k = normalize_key(&e.content);
            if k == new_key {
                already_present = true;
                continue;
            }
            if seen.insert(k) {
                merged.push(e);
            }
            if merged.len() >= MAX_LEARNED_ENTRIES {
                break;
            }
        }
        merged.truncate(MAX_LEARNED_ENTRIES);

        sys::mkdir_all(&self.dir, 0o755)
            .map_err(|e| MemoryError::path_io("mkdir", &self.dir, e))?;
        replace_file(&path, &render_learned_markdown(&merged))?;

        Ok(SaveLearnedResult {
            stored: usize::from(!already_present),
            total: merged.len(),
        })
    }

    /// Renders persisted learned lessons as a `<memories>` prompt block (empty if none exist).
    pub fn render_learned_for_injection(&self, max_entries: usize) -> String {
        let entries = self.load_learned_lessons();
        if entries.is_empty() {
            return String::new();
        }
        let limit = if max_entries == 0 {
            entries.len()
        } else {
            max_entries
        };
        let mut out = String::from("<memories>\nLearned project lessons from prior sessions:\n");
        for e in entries.into_iter().take(limit) {
            out.push_str("\n- [");
            out.push_str(&e.timestamp);
            out.push_str("] ");
            if let Some(ctx) = e.context {
                out.push('(');
                out.push_str(&escape_memories_tag(&ctx));
                out.push_str(") ");
            }
            out.push_str(&escape_memories_tag(e.content.trim()));
        }
        out.push_str("\n</memories>");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "noruma-memory-learned-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create temp dir");
        p
    }

    #[test]
    fn saves_newest_first_dedups_redacts_and_caps() {
        let dir = temp_dir("cap");
        let store = Store::new(&dir);

        let err = store
            .save_learned_lesson("   \x00\x07  ", None)
            .expect_err("empty after sanitize");
        assert!(matches!(err, MemoryError::EmptyLesson));
        assert!(err.to_string().contains("empty after sanitization"));

        let res = store
            .save_learned_lesson(
                "Use API_KEY=sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456 carefully",
                Some("debugging auth"),
            )
            .expect("save first");
        assert_eq!(res.stored, 1);
        assert_eq!(res.total, 1);

        let dup = store
            .save_learned_lesson(
                "Use   API_KEY=sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456   carefully",
                Some("debugging auth"),
            )
            .expect("save dup");
        assert_eq!(dup.stored, 0);
        assert_eq!(dup.total, 1);

        let entries = store.load_learned_lessons();
        assert_eq!(entries.len(), 1);
        assert!(!entries[0].content.contains("sk-ant-api03"));
        assert!(entries[0].content.contains("[REDACTED]"));

        // Ensure learned.md does not leak into Store::scan().
        assert!(store.scan().expect("scan").is_empty());

        // Verify 100-entry cap & truncation limits.
        let long_body = "a".repeat(2_500);
        let long_ctx = "c".repeat(600);
        store
            .save_learned_lesson(&long_body, Some(&long_ctx))
            .expect("save long");
        let entries = store.load_learned_lessons();
        assert_eq!(
            entries[0].content.chars().count(),
            MAX_LEARNED_CONTENT_CHARS + 1
        );
        assert_eq!(
            entries[0].context.as_deref().unwrap().chars().count(),
            MAX_LEARNED_CONTEXT_CHARS + 1
        );

        for i in 0..105 {
            store
                .save_learned_lesson(&format!("Lesson number {i}"), None)
                .expect("save loop");
        }
        let entries = store.load_learned_lessons();
        assert_eq!(entries.len(), MAX_LEARNED_ENTRIES);
        assert_eq!(entries[0].content, "Lesson number 104");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn heading_inside_learned_body_round_trips_as_single_entry() {
        let dir = temp_dir("heading");
        let store = Store::new(&dir);
        let body = "First line\n## Forged Heading\n\\## Escaped Heading\nLast line";
        store.save_learned_lesson(body, Some("ctx")).expect("save");
        let entries = store.load_learned_lessons();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].content, body);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
