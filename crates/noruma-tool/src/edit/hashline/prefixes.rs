//! Detection and stripping of `Read`/`Grep` line-number prefixes and diff `+` echoes on
//! payload rows (port of omp hashline `prefixes.ts`).

use std::borrow::Cow;
use std::sync::LazyLock;

use regex::Regex;

static HL_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*(?:>>>|>>)?\s*(?:[+*-]\s*)?[0-9]+[:|]").expect("fixed pattern compiles")
});
static HL_PREFIX_PLUS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*(?:>>>|>>)?\s*\+\s*[0-9]+:").expect("fixed pattern compiles")
});
static HL_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*\[[^#\r\n]+#[0-9a-fA-F]{4}\]\s*$").expect("fixed pattern compiles")
});
static READ_TRUNCATION_NOTICE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^\s*\[(?:(?:Showing lines [0-9]+-[0-9]+ of [0-9]+|[0-9]+ more lines? in (?:file|\S+))\b.*\bUse :L?[0-9]+|(?:…|\.\.\.)?[0-9]+\s*ln elided;\s*re-read needed ranges with .+)\]\s*$",
    )
    .expect("fixed pattern compiles")
});
static READ_RANGE_ELISION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*[1-9][0-9]*\s*-\s*[1-9][0-9]*:.*(?:…|\.\.\.).*$")
        .expect("fixed pattern compiles")
});
static READ_SINGLE_ELISION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:…|\.\.\.)\s*$").expect("fixed pattern compiles"));

/// Diff `+` echo: a leading `+` not followed by another `+`.
fn diff_plus(line: &str) -> bool {
    line.starts_with('+') && !line[1..].starts_with('+')
}

/// Whether a row is display-only metadata emitted by `Read`, never source.
pub fn is_read_metadata_line(line: &str) -> bool {
    READ_TRUNCATION_NOTICE_RE.is_match(line)
        || READ_RANGE_ELISION_RE.is_match(line)
        || READ_SINGLE_ELISION_RE.is_match(line)
}

fn strip_leading_hashline_prefixes(line: &str) -> String {
    let mut result = line.to_owned();
    loop {
        let next = HL_PREFIX_RE.replace(&result, "").into_owned();
        if next == result {
            return result;
        }
        result = next;
    }
}

/// Strips at most one leading line-number prefix (`N:`, `N|`, `>>>N:`, `+N:`); never loops,
/// so content that itself starts with a number prefix survives.
pub fn strip_one_leading_hashline_prefix(line: &str) -> Cow<'_, str> {
    HL_PREFIX_RE.replace(line, "")
}

#[derive(Default)]
struct LinePrefixStats {
    non_empty: usize,
    header_count: usize,
    hash_prefix_count: usize,
    diff_plus_hash_prefix_count: usize,
    diff_plus_count: usize,
}

fn collect_line_prefix_stats<S: AsRef<str>>(lines: &[S]) -> LinePrefixStats {
    let mut stats = LinePrefixStats::default();
    for line in lines {
        let line = line.as_ref();
        if line.is_empty() || is_read_metadata_line(line) {
            continue;
        }
        stats.non_empty += 1;
        if HL_HEADER_RE.is_match(line) {
            stats.header_count += 1;
            continue;
        }
        if HL_PREFIX_RE.is_match(line) {
            stats.hash_prefix_count += 1;
        }
        if HL_PREFIX_PLUS_RE.is_match(line) {
            stats.diff_plus_hash_prefix_count += 1;
        }
        if diff_plus(line) {
            stats.diff_plus_count += 1;
        }
    }
    stats
}

/// Strips whichever prefix scheme the lines carry: line-number prefixes when every content
/// line has one, a leading diff `+` when at least half do, or the mixed `+N:` form. Lines
/// pass through untouched when no scheme is recognized.
pub fn strip_new_line_prefixes<S: AsRef<str>>(lines: &[S]) -> Vec<String> {
    let owned = || lines.iter().map(|l| l.as_ref().to_owned()).collect();
    let stats = collect_line_prefix_stats(lines);
    if stats.non_empty == 0 {
        return owned();
    }
    let content = stats.non_empty - stats.header_count;
    let strip_hash = content > 0 && stats.hash_prefix_count == content;
    let strip_plus = !strip_hash
        && stats.diff_plus_hash_prefix_count == 0
        && stats.diff_plus_count > 0
        && stats.diff_plus_count * 2 >= stats.non_empty;
    if !strip_hash && !strip_plus && stats.diff_plus_hash_prefix_count == 0 {
        return owned();
    }
    lines
        .iter()
        .map(AsRef::as_ref)
        .filter(|l| !is_read_metadata_line(l) && !(strip_hash && HL_HEADER_RE.is_match(l)))
        .map(|l| {
            if strip_hash {
                strip_leading_hashline_prefixes(l)
            } else if strip_plus {
                if diff_plus(l) {
                    l[1..].to_owned()
                } else {
                    l.to_owned()
                }
            } else if stats.diff_plus_hash_prefix_count > 0 && HL_PREFIX_PLUS_RE.is_match(l) {
                HL_PREFIX_RE.replace(l, "").into_owned()
            } else {
                l.to_owned()
            }
        })
        .collect()
}

/// Strict variant: strips hashline prefixes only when every content line carries one.
pub fn strip_hashline_prefixes<S: AsRef<str>>(lines: &[S]) -> Vec<String> {
    let stats = collect_line_prefix_stats(lines);
    let content = stats.non_empty - stats.header_count;
    if stats.non_empty == 0 || content == 0 || stats.hash_prefix_count != content {
        return lines.iter().map(|l| l.as_ref().to_owned()).collect();
    }
    lines
        .iter()
        .map(AsRef::as_ref)
        .filter(|l| !is_read_metadata_line(l) && !HL_HEADER_RE.is_match(l))
        .map(strip_leading_hashline_prefixes)
        .collect()
}

/// Line payload input for [`hashline_parse_text`].
#[derive(Clone, Copy, Debug)]
pub enum ParseTextInput<'a> {
    Lines(&'a [String]),
    Text(&'a str),
}

/// Normalizes payload lines by stripping read/search line prefixes; a single multiline
/// string is split on `\n` (one trailing newline dropped, `\r` removed).
pub fn hashline_parse_text(edit: Option<ParseTextInput<'_>>) -> Vec<String> {
    match edit {
        None => Vec::new(),
        Some(ParseTextInput::Lines(lines)) => strip_new_line_prefixes(lines),
        Some(ParseTextInput::Text(text)) => {
            let trimmed = text.strip_suffix('\n').unwrap_or(text).replace('\r', "");
            let lines: Vec<&str> = trimmed.split('\n').collect();
            strip_new_line_prefixes(&lines)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_uniform_prefixes_only() {
        assert_eq!(strip_new_line_prefixes(&["1:a", "2:b"]), ["a", "b"]);
        assert_eq!(strip_new_line_prefixes(&["1:a", "b"]), ["1:a", "b"]);
        assert_eq!(strip_new_line_prefixes(&["+a", "+b", "c"]), ["a", "b", "c"]);
        assert_eq!(strip_one_leading_hashline_prefix("12:30:x"), "30:x");
        assert!(is_read_metadata_line("…"));
        assert!(is_read_metadata_line("10-20: fn x() { … }"));
    }
}
