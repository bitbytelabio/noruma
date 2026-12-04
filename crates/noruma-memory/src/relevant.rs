//! Keyword recall, memory age formatting, and prompt injection rendering.

use std::fmt::Write as _;
use std::sync::LazyLock;

use chrono::{DateTime, Utc};
use regex::Regex;

use super::memory::{Memory, MemoryKind, Store};

static WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new("[a-z0-9_]+").expect("valid pattern"));

const STOP: &[&str] = &[
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "for", "on", "do", "i", "you",
    "my", "me", "what", "how", "can", "with", "this", "that",
];

/// Lower-cased ASCII words of length >= 2 with stop words dropped.
#[must_use]
pub fn tokenize(s: &str) -> Vec<String> {
    let lower = s.to_lowercase();
    WORD_RE
        .find_iter(&lower)
        .map(|m| m.as_str())
        .filter(|w| w.len() >= 2 && !STOP.contains(w))
        .map(str::to_owned)
        .collect()
}

fn score(m: &Memory, tokens: &[String]) -> i64 {
    let kind = m.kind.map_or("", MemoryKind::as_str);
    let name = format!("{} {kind}", m.name).to_lowercase();
    let desc = m.description.to_lowercase();
    let body = m.content.to_lowercase();
    let mut s = 0;
    for t in tokens {
        if name.contains(t.as_str()) {
            s += 3;
        }
        if desc.contains(t.as_str()) {
            s += 2;
        }
        if body.contains(t.as_str()) {
            s += 1;
        }
    }
    s
}

impl Store {
    /// Returns up to `max` memories ranked by keyword relevance (recency breaks ties).
    /// `max == 0` returns all matches.
    #[must_use]
    pub fn relevant(&self, query: &str, max: usize) -> Vec<Memory> {
        let mems = self.scan().unwrap_or_default();
        let tokens = tokenize(query);
        if tokens.is_empty() {
            return Vec::new();
        }
        let mut ranked: Vec<(Memory, i64)> = mems
            .into_iter()
            .filter_map(|m| {
                let v = score(&m, &tokens);
                (v > 0).then_some((m, v))
            })
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.mod_time.cmp(&a.0.mod_time)));
        if max > 0 {
            ranked.truncate(max);
        }
        ranked.into_iter().map(|(m, _)| m).collect()
    }

    /// Memory index block for the system prompt.
    #[must_use]
    pub fn system_segment(&self) -> String {
        format!(
            "# Memory\nYou have persistent long-term memory. Index of saved memories — call RecallMemory to read full content, and RecordMemory to save a durable fact:\n\n{}",
            self.index()
        )
    }
}

/// Formats a memory's age relative to `now`.
#[must_use]
pub fn age(m: &Memory, now: DateTime<Utc>) -> String {
    let Some(mt) = m.mod_time else {
        return "unknown age".to_owned();
    };
    let days = (now - mt).num_days();
    match days {
        ..=0 => "today".to_owned(),
        1 => "yesterday".to_owned(),
        _ => format!("{days} days ago"),
    }
}

fn staleness_note(m: &Memory, now: DateTime<Utc>) -> &'static str {
    let Some(mt) = m.mod_time else {
        return "";
    };
    if (now - mt).num_hours() < 48 {
        return "";
    }
    "(This memory is a point-in-time note, not live state — verify claims about code against the current source before relying on them.)"
}

/// Renders memories for injection before a user turn; empty when `mems` is empty.
#[must_use]
pub fn render_for_injection(mems: &[Memory], now: DateTime<Utc>) -> String {
    if mems.is_empty() {
        return String::new();
    }
    let mut b = String::from("Relevant memories (saved earlier):\n");
    for m in mems {
        let _ = writeln!(b, "\n--- {} (saved {}) ---", m.name, age(m, now));
        let note = staleness_note(m, now);
        if !note.is_empty() {
            b.push_str(note);
            b.push('\n');
        }
        b.push_str(m.content.trim());
        b.push('\n');
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_drops_stop_words_and_short_tokens() {
        assert_eq!(
            tokenize("What is the user's ROLE, a b go_x"),
            ["user", "role", "go_x"]
        );
    }
}
