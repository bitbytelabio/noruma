//! Port of the hunk parser in omp `edit/diff.ts`: `DiffHunk`, `ParseError`,
//! `ApplyPatchError`, `normalizeDiff`, `normalizeCreateContent`, and `parseDiffHunks`.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::sync::LazyLock;

use regex::Regex;

use super::normalize::{split_js_space, trim, trim_end, trim_start};

/// One `@@` hunk of a single-file diff.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiffHunk {
    /// `@@ <context>` anchor(s); nested anchors are joined with `\n`.
    pub change_context: Option<String>,
    /// 1-based line hint from a unified header or `@@ line N`.
    pub old_start_line: Option<usize>,
    pub new_start_line: Option<usize>,
    pub has_context_lines: bool,
    pub old_lines: Vec<String>,
    pub new_lines: Vec<String>,
    pub is_end_of_file: bool,
}

/// A malformed patch; displays as `Line {n}: {message}` when the line is known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub line_number: Option<usize>,
}

impl ParseError {
    pub(crate) fn new(message: impl Into<String>, line_number: Option<usize>) -> Self {
        ParseError {
            message: message.into(),
            line_number,
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.line_number {
            Some(n) => write!(f, "Line {n}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for ParseError {}

/// Every failure of the patch engine; `Display` is the omp message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PatchError {
    /// omp `ParseError`.
    Parse(ParseError),
    /// omp `ApplyPatchError`.
    Apply(String),
    /// A filesystem error other than a missing file.
    Io(String),
}

impl PatchError {
    pub(crate) fn apply(message: impl Into<String>) -> Self {
        PatchError::Apply(message.into())
    }
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PatchError::Parse(e) => e.fmt(f),
            PatchError::Apply(m) | PatchError::Io(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for PatchError {}

impl From<ParseError> for PatchError {
    fn from(e: ParseError) -> Self {
        PatchError::Parse(e)
    }
}

const EOF_MARKER: &str = "*** End of File";
const CHANGE_CONTEXT_MARKER: &str = "@@ ";
const EMPTY_CHANGE_CONTEXT_MARKER: &str = "@@";
const MULTI_FILE_MARKERS: [&str; 4] = [
    "*** Update File:",
    "*** Add File:",
    "*** Delete File:",
    "diff --git ",
];
const DIFF_METADATA_PREFIXES: [&str; 15] = [
    "*** Update File:",
    "*** Add File:",
    "*** Delete File:",
    "diff --git ",
    "index ",
    "--- ",
    "+++ ",
    "new file mode ",
    "deleted file mode ",
    "rename from ",
    "rename to ",
    "similarity index ",
    "dissimilarity index ",
    "old mode ",
    "new mode ",
];
const PATCH_WRAPPER_PREFIXES: [&str; 2] = ["*** Begin Patch", "*** End Patch"];

// JavaScript regex classes: `\s` (WhiteSpace + LineTerminator), `.` (no line terminators),
// and ASCII-only `\d`.
macro_rules! ws {
    () => {
        r"[\t\n\x0B\x0C\r \x{A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}\x{FEFF}]"
    };
}
macro_rules! dot {
    () => {
        r"[^\n\r\x{2028}\x{2029}]"
    };
}

fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("fixed pattern compiles")
}

static UNIFIED_HUNK_HEADER: LazyLock<Regex> = LazyLock::new(|| {
    regex(concat!(
        "^@@",
        ws!(),
        "*-([0-9]+)(?:,([0-9]+))?",
        ws!(),
        r"+\+([0-9]+)(?:,([0-9]+))?",
        ws!(),
        "*@@(?:",
        ws!(),
        "*(",
        dot!(),
        "*))?$"
    ))
});
static LINE_HINT: LazyLock<Regex> = LazyLock::new(|| {
    regex(concat!(
        "(?i)^lines?",
        ws!(),
        "+([0-9]+)(?:",
        ws!(),
        "*-",
        ws!(),
        "*([0-9]+))?(?:",
        ws!(),
        "*@@)?$"
    ))
});
static TOP_OF_FILE: LazyLock<Regex> = LazyLock::new(|| {
    regex(concat!(
        "(?i)^(top|start|beginning)",
        ws!(),
        "+of",
        ws!(),
        "+file$"
    ))
});
static EMPTY_CONTEXT_MARKER: LazyLock<Regex> =
    LazyLock::new(|| regex(concat!("^@@", ws!(), "*@@$")));
static LEADING_AT_AT: LazyLock<Regex> = LazyLock::new(|| regex(concat!("^@@", ws!(), "*")));
static LINE_NUMBER_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    regex(concat!(
        "^",
        ws!(),
        "*([0-9]{1,6})",
        ws!(),
        "+(",
        dot!(),
        "+)$"
    ))
});

fn is_diff_content_line(line: &str) -> bool {
    match line.as_bytes().first() {
        Some(b' ') => true,
        Some(b'+') => !line.starts_with("+++ "),
        Some(b'-') => !line.starts_with("--- "),
        _ => false,
    }
}

fn matches_prefix(line: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| line.starts_with(p))
}

fn is_patch_wrapper_line(line: &str) -> bool {
    line == "***" || matches_prefix(line, &PATCH_WRAPPER_PREFIXES)
}

/// Strips trailing blank lines, a `*** Begin/End Patch` (or bare `***`) wrapper line at either
/// end, and diff metadata lines (`diff --git`, `index`, `---`/`+++`, file-op markers, ...).
pub fn normalize_diff(diff: &str) -> String {
    let mut lines: Vec<&str> = diff.split('\n').collect();
    while let Some(last) = lines.last() {
        if last.is_empty() || (trim(last).is_empty() && !is_diff_content_line(last)) {
            lines.pop();
        } else {
            break;
        }
    }
    if lines
        .first()
        .is_some_and(|l| !l.is_empty() && is_patch_wrapper_line(trim(l)))
    {
        lines.remove(0);
    }
    if lines.last().is_some_and(|l| is_patch_wrapper_line(trim(l))) {
        lines.pop();
    }
    lines
        .into_iter()
        .filter(|line| {
            is_diff_content_line(line) || !matches_prefix(trim(line), &DIFF_METADATA_PREFIXES)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Strips `+ `/`+` prefixes from create content when every non-empty line has one.
pub fn normalize_create_content(content: &str) -> String {
    let lines: Vec<&str> = content.split('\n').collect();
    let mut non_empty = lines.iter().filter(|l| !l.is_empty()).peekable();
    if non_empty.peek().is_none() || !non_empty.all(|l| l.starts_with('+')) {
        return content.to_owned();
    }
    lines
        .iter()
        .map(|line| {
            line.strip_prefix("+ ")
                .or_else(|| line.strip_prefix('+'))
                .unwrap_or(line)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

struct UnifiedHunkHeader {
    old_start_line: usize,
    new_start_line: usize,
    change_context: Option<String>,
}

fn parse_number(digits: &str) -> usize {
    digits.parse().unwrap_or(usize::MAX)
}

fn parse_unified_hunk_header(line: &str) -> Option<UnifiedHunkHeader> {
    let caps = UNIFIED_HUNK_HEADER.captures(line)?;
    let change_context = caps
        .get(5)
        .map(|m| trim(m.as_str()))
        .filter(|c| !c.is_empty())
        .map(str::to_owned);
    Some(UnifiedHunkHeader {
        old_start_line: parse_number(&caps[1]),
        new_start_line: parse_number(&caps[3]),
        change_context,
    })
}

fn is_unified_diff_metadata_line(line: &str) -> bool {
    DIFF_METADATA_PREFIXES
        .iter()
        .filter(|p| !p.starts_with("*** "))
        .any(|p| line.starts_with(p))
}

fn parse_one_hunk(
    lines: &[&str],
    line_number: usize,
    allow_missing_context: bool,
) -> Result<(DiffHunk, usize), ParseError> {
    let Some(&header_line) = lines.first() else {
        return Err(ParseError::new(
            "Diff does not contain any lines",
            Some(line_number),
        ));
    };
    let mut change_contexts: Vec<String> = Vec::new();
    let mut old_start_line = None;
    let mut new_start_line = None;
    let header_trimmed = trim_end(header_line);
    let is_header_line = header_line.starts_with("@@");
    let unified_header = if is_header_line {
        parse_unified_hunk_header(header_trimmed)
    } else {
        None
    };
    let is_empty_context_marker = EMPTY_CONTEXT_MARKER.is_match(header_trimmed);

    let mut start_index = 1;
    if is_header_line && (header_trimmed == EMPTY_CHANGE_CONTEXT_MARKER || is_empty_context_marker)
    {
        // `@@` / `@@ @@`: a header without context.
    } else if let Some(h) = unified_header {
        if h.old_start_line < 1 || h.new_start_line < 1 {
            return Err(ParseError::new(
                "Line numbers in @@ header must be >= 1",
                Some(line_number),
            ));
        }
        change_contexts.extend(h.change_context);
        old_start_line = Some(h.old_start_line);
        new_start_line = Some(h.new_start_line);
    } else if is_header_line && header_trimmed.starts_with(CHANGE_CONTEXT_MARKER) {
        let context_value = &header_trimmed[CHANGE_CONTEXT_MARKER.len()..];
        let trimmed_context_value = trim(context_value);
        let normalized = LEADING_AT_AT.replace(trimmed_context_value, "");
        if let Some(caps) = LINE_HINT.captures(&normalized) {
            let hint = parse_number(&caps[1]);
            old_start_line = Some(hint);
            new_start_line = Some(hint);
            if hint < 1 {
                return Err(ParseError::new("Line hint must be >= 1", Some(line_number)));
            }
        } else if TOP_OF_FILE.is_match(&normalized) {
            old_start_line = Some(1);
            new_start_line = Some(1);
        } else if !trimmed_context_value.is_empty() {
            change_contexts.push(context_value.to_owned());
        }
    } else if is_header_line {
        let context_value = trim(&header_trimmed[2..]);
        if !context_value.is_empty() {
            change_contexts.push(context_value.to_owned());
        }
    } else {
        if !allow_missing_context {
            return Err(ParseError::new(
                format!("Expected hunk to start with @@ context marker, got: '{header_line}'"),
                Some(line_number),
            ));
        }
        start_index = 0;
    }

    while let Some(next) = lines.get(start_index) {
        if !next.starts_with("@@") {
            break;
        }
        let trimmed = trim_end(next);
        if let Some(nested) = trimmed.strip_prefix(CHANGE_CONTEXT_MARKER) {
            if !trim(nested).is_empty() {
                change_contexts.push(nested.to_owned());
            }
            start_index += 1;
        } else if trimmed == EMPTY_CHANGE_CONTEXT_MARKER {
            start_index += 1;
        } else {
            break;
        }
    }

    if start_index >= lines.len() {
        return Err(ParseError::new(
            "Hunk does not contain any lines",
            Some(line_number + 1),
        ));
    }

    let mut hunk = DiffHunk {
        change_context: (!change_contexts.is_empty()).then(|| change_contexts.join("\n")),
        old_start_line,
        new_start_line,
        ..DiffHunk::default()
    };
    let mut parsed_lines = 0;
    for (i, &line) in lines.iter().enumerate().skip(start_index) {
        let trimmed = trim(line);
        if line.is_empty()
            && parsed_lines > 0
            && lines
                .get(i + 1)
                .is_some_and(|next| trim_start(next).starts_with("@@"))
        {
            break;
        }
        if !is_diff_content_line(line)
            && trim_end(line) == EOF_MARKER
            && line.starts_with(EOF_MARKER)
        {
            if parsed_lines == 0 {
                return Err(ParseError::new(
                    "Hunk does not contain any lines",
                    Some(line_number + 1),
                ));
            }
            hunk.is_end_of_file = true;
            parsed_lines += 1;
            break;
        }
        if trimmed == "..." || trimmed == "…" {
            hunk.has_context_lines = true;
            parsed_lines += 1;
            continue;
        }
        match line.as_bytes().first() {
            None => {
                hunk.has_context_lines = true;
                hunk.old_lines.push(String::new());
                hunk.new_lines.push(String::new());
            }
            Some(b' ') => {
                hunk.has_context_lines = true;
                hunk.old_lines.push(line[1..].to_owned());
                hunk.new_lines.push(line[1..].to_owned());
            }
            Some(b'+') => hunk.new_lines.push(line[1..].to_owned()),
            Some(b'-') => hunk.old_lines.push(line[1..].to_owned()),
            Some(_) if !line.starts_with("@@") => {
                hunk.has_context_lines = true;
                hunk.old_lines.push(line.to_owned());
                hunk.new_lines.push(line.to_owned());
            }
            Some(_) => {
                if parsed_lines == 0 {
                    return Err(ParseError::new(
                        format!(
                            "Unexpected line in hunk: '{line}'. Lines must start with ' ' (context), '+' (add), or '-' (remove)"
                        ),
                        Some(line_number + 1),
                    ));
                }
                break;
            }
        }
        parsed_lines += 1;
    }

    if parsed_lines == 0 {
        return Err(ParseError::new(
            "Hunk does not contain any lines",
            Some(line_number + start_index),
        ));
    }
    strip_line_number_prefixes(&mut hunk);
    Ok((hunk, parsed_lines + start_index))
}

/// Strips `N  ` line-number prefixes when most hunk lines carry sequential ones.
fn strip_line_number_prefixes(hunk: &mut DiffHunk) {
    let all_lines: Vec<&String> = hunk
        .old_lines
        .iter()
        .chain(&hunk.new_lines)
        .filter(|l| !trim(l).is_empty())
        .collect();
    if all_lines.len() < 2 {
        return;
    }
    let numbers: Vec<usize> = all_lines
        .iter()
        .filter_map(|l| LINE_NUMBER_PREFIX.captures(l))
        .map(|c| parse_number(&c[1]))
        .collect();
    if numbers.len() < 2.max(all_lines.len().saturating_mul(3).div_ceil(5)) {
        return;
    }
    let sequential = numbers.windows(2).filter(|w| w[1] == w[0] + 1).count();
    if numbers.len() >= 3 && sequential < 1.max(numbers.len() - 2) {
        return;
    }
    for line in hunk.old_lines.iter_mut().chain(hunk.new_lines.iter_mut()) {
        if let Some(rest) = LINE_NUMBER_PREFIX.captures(line).map(|c| c[2].to_owned()) {
            *line = rest;
        }
    }
}

fn extract_marker_path(line: &str) -> Option<String> {
    if line.starts_with("diff --git ") {
        let parts: Vec<&str> = split_js_space(line).collect();
        let candidate = parts.get(3).or(parts.get(2))?;
        let path = candidate
            .strip_prefix("a/")
            .or_else(|| candidate.strip_prefix("b/"))
            .unwrap_or(candidate);
        return Some(path.to_owned());
    }
    ["*** Update File:", "*** Add File:", "*** Delete File:"]
        .iter()
        .find_map(|m| line.strip_prefix(m))
        .map(|rest| trim(rest).to_owned())
}

fn count_multi_file_markers(diff: &str) -> usize {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    let mut paths: BTreeSet<String> = BTreeSet::new();
    for line in diff.split('\n') {
        if is_diff_content_line(line) {
            continue;
        }
        let trimmed = trim(line);
        if let Some(marker) = MULTI_FILE_MARKERS.iter().find(|m| trimmed.starts_with(*m)) {
            if let Some(path) = extract_marker_path(trimmed).filter(|p| !p.is_empty()) {
                paths.insert(path);
            }
            *counts.entry(marker).or_default() += 1;
        }
    }
    if !paths.is_empty() {
        return paths.len();
    }
    counts.into_values().max().unwrap_or(0)
}

/// Parses a single-file diff body into hunks.
pub fn parse_diff_hunks(diff: &str) -> Result<Vec<DiffHunk>, PatchError> {
    let multi_file_count = count_multi_file_markers(diff);
    if multi_file_count > 1 {
        return Err(PatchError::apply(format!(
            "Diff contains {multi_file_count} file markers. Single-file patches cannot contain multi-file markers."
        )));
    }
    let normalized = normalize_diff(diff);
    let lines: Vec<&str> = normalized.split('\n').collect();
    let mut hunks = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = trim(line);
        if trimmed.is_empty() {
            i += 1;
            continue;
        }
        let is_diff_content = matches!(line.as_bytes().first(), Some(b' ' | b'+' | b'-'));
        if !is_diff_content && is_unified_diff_metadata_line(trimmed) {
            i += 1;
            continue;
        }
        if trimmed.starts_with("@@") && lines[i + 1..].iter().all(|next| trim(next).is_empty()) {
            break;
        }
        let (hunk, consumed) = parse_one_hunk(&lines[i..], i + 1, true)?;
        hunks.push(hunk);
        i += consumed;
    }
    Ok(hunks)
}
