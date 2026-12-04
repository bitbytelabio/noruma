//! Stateful, line-oriented classifier for hashline diff text (port of omp hashline
//! `tokenizer.ts`).
//!
//! Scanning works on bytes: every delimiter is ASCII except the `…` range separator, which is
//! matched as its full UTF-8 sequence, so slice indices always land on char boundaries.

use super::format::{
    HL_CUT_KEYWORD, HL_FILE_HASH_LENGTH, HL_FILE_HASH_SEP, HL_FILE_PREFIX, HL_FILE_SUFFIX,
    HL_MOVE_KEYWORD, HL_PUT_KEYWORD, HL_REM_KEYWORD, describe_anchor_examples,
};
use super::messages::{ABORT_MARKER, BEGIN_PATCH_MARKER, END_PATCH_MARKER, json_string};
use super::types::{Anchor, HashlineError, HlResult, ParsedRange};

const ELLIPSIS: &[u8] = "\u{2026}".as_bytes();
/// `Number.MAX_SAFE_INTEGER`: line numbers past it are rejected like the TS scanner does.
const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;
/// Maximum accepted register-name length.
const REGISTER_NAME_MAX: usize = 64;

fn is_ws(b: u8) -> bool {
    b == b' ' || (b'\t'..=b'\r').contains(&b)
}

fn skip_whitespace(line: &[u8], mut index: usize, end: usize) -> usize {
    while index < end && is_ws(line[index]) {
        index += 1;
    }
    index
}

fn trim_end_index(line: &[u8]) -> usize {
    let mut end = line.len();
    while end > 0 && is_ws(line[end - 1]) {
        end -= 1;
    }
    end
}

fn marker_line_equals(line: &str, marker: &str) -> bool {
    trim_end_index(line.as_bytes()) == marker.len() && line.starts_with(marker)
}

/// Splits on `\n`, stripping one trailing `\r` per line; an empty text is one empty line
/// and a terminal newline adds no line.
pub fn split_hashline_lines(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return vec![""];
    }
    let mut lines = Vec::new();
    let mut start = 0;
    for (i, b) in text.bytes().enumerate() {
        if b != b'\n' {
            continue;
        }
        lines.push(strip_cr(&text[start..i]));
        start = i + 1;
    }
    if start < text.len() {
        lines.push(strip_cr(&text[start..]));
    }
    lines
}

fn strip_cr(s: &str) -> &str {
    s.strip_suffix('\r').unwrap_or(s)
}

struct NumberScan {
    line: usize,
    next: usize,
}

fn scan_line_number(line: &[u8], index: usize, end: usize) -> Option<NumberScan> {
    if index >= end || !(b'1'..=b'9').contains(&line[index]) {
        return None;
    }
    let mut value: u64 = 0;
    let mut next = index;
    while next < end && line[next].is_ascii_digit() {
        value = value * 10 + u64::from(line[next] - b'0');
        if value > MAX_SAFE_INTEGER {
            return None;
        }
        next += 1;
    }
    Some(NumberScan {
        line: usize::try_from(value).ok()?,
        next,
    })
}

/// Parses a bare line-number anchor.
pub fn parse_lid(raw: &str, line_num: usize) -> HlResult<Anchor> {
    let bytes = raw.as_bytes();
    let end = trim_end_index(bytes);
    let start = skip_whitespace(bytes, 0, end);
    match scan_line_number(bytes, start, end) {
        Some(n) if skip_whitespace(bytes, n.next, end) == end => Ok(Anchor { line: n.line }),
        _ => Err(HashlineError::msg(format!(
            "line {line_num}: expected a line number such as {}; got {}. Use {HL_FILE_PREFIX}PATH{HL_FILE_HASH_SEP}hash{HL_FILE_SUFFIX} from your latest read for file-version binding.",
            describe_anchor_examples("119"),
            json_string(raw)
        ))),
    }
}

fn starts_with_ellipsis(line: &[u8], index: usize, end: usize) -> bool {
    index + ELLIPSIS.len() <= end && &line[index..index + ELLIPSIS.len()] == ELLIPSIS
}

/// Range separator: canonical `.=`, leniently any run of whitespace, `-`, `=`, `.`, `…`.
fn scan_range_separator(line: &[u8], index: usize, end: usize) -> Option<usize> {
    let mut cursor = index;
    let mut consumed = false;
    while cursor < end {
        let b = line[cursor];
        if is_ws(b) || b == b'-' || b == b'.' || b == b'=' {
            cursor += 1;
            consumed = true;
        } else if starts_with_ellipsis(line, cursor, end) {
            cursor += ELLIPSIS.len();
            consumed = true;
        } else {
            break;
        }
    }
    if !consumed || cursor >= end || !(b'1'..=b'9').contains(&line[cursor]) {
        return None;
    }
    Some(cursor)
}

/// Dangling separator after `N` with no end number (`244.=:`, `5-`, `12.. @reg`): collapses
/// to `N.=N` when followed by `:`, `@`, or end of header.
fn scan_dangling_separator(line: &[u8], index: usize, end: usize) -> Option<usize> {
    let mut cursor = index;
    let mut saw_separator = false;
    while cursor < end {
        let b = line[cursor];
        if b == b'-' || b == b'.' || b == b'=' {
            saw_separator = true;
            cursor += 1;
        } else if starts_with_ellipsis(line, cursor, end) {
            saw_separator = true;
            cursor += ELLIPSIS.len();
        } else if is_ws(b) {
            cursor += 1;
        } else {
            break;
        }
    }
    if !saw_separator {
        return None;
    }
    if cursor < end && line[cursor] != b':' && line[cursor] != b'@' {
        return None;
    }
    Some(cursor)
}

struct RangeScan {
    range: ParsedRange,
    next: usize,
    had_separator: bool,
}

fn scan_header_range(
    line: &[u8],
    index: usize,
    end: usize,
    allow_single: bool,
) -> Option<RangeScan> {
    let number_start = skip_whitespace(line, index, end);
    let start = scan_line_number(line, number_start, end)?;
    let Some(after_first) = scan_range_separator(line, start.next, end) else {
        if !allow_single {
            return None;
        }
        let single = ParsedRange::new(start.line, start.line);
        if let Some(dangling) = scan_dangling_separator(line, start.next, end) {
            return Some(RangeScan {
                range: single,
                next: dangling,
                had_separator: true,
            });
        }
        return Some(RangeScan {
            range: single,
            next: skip_whitespace(line, start.next, end),
            had_separator: false,
        });
    };
    let end_number = scan_line_number(line, after_first, end)?;
    Some(RangeScan {
        range: ParsedRange::new(start.line, end_number.line),
        next: skip_whitespace(line, end_number.next, end),
        had_separator: true,
    })
}

/// Locator of a hunk header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockTarget {
    Replace {
        range: ParsedRange,
        register: Option<String>,
    },
    Block {
        anchor: Anchor,
        register: Option<String>,
    },
    InsertBefore {
        anchor: Anchor,
        register: Option<String>,
    },
    InsertAfter {
        anchor: Anchor,
        register: Option<String>,
    },
    InsertAfterBlock {
        anchor: Anchor,
        register: Option<String>,
    },
    Cut {
        range: ParsedRange,
        register: Option<String>,
    },
    CutBlock {
        anchor: Anchor,
        register: Option<String>,
    },
    Bof {
        register: Option<String>,
    },
    Eof {
        register: Option<String>,
    },
    Rem,
    Move {
        dest: String,
    },
}

impl BlockTarget {
    /// Register of a `PUT`/`CUT` target; `None` for `REM`/`MV` and register-less targets.
    pub fn register(&self) -> Option<&str> {
        match self {
            BlockTarget::Replace { register, .. }
            | BlockTarget::Block { register, .. }
            | BlockTarget::InsertBefore { register, .. }
            | BlockTarget::InsertAfter { register, .. }
            | BlockTarget::InsertAfterBlock { register, .. }
            | BlockTarget::Cut { register, .. }
            | BlockTarget::CutBlock { register, .. }
            | BlockTarget::Bof { register }
            | BlockTarget::Eof { register } => register.as_deref(),
            BlockTarget::Rem | BlockTarget::Move { .. } => None,
        }
    }

    fn set_register(&mut self, name: String) {
        match self {
            BlockTarget::Replace { register, .. }
            | BlockTarget::Block { register, .. }
            | BlockTarget::InsertBefore { register, .. }
            | BlockTarget::InsertAfter { register, .. }
            | BlockTarget::InsertAfterBlock { register, .. }
            | BlockTarget::Cut { register, .. }
            | BlockTarget::CutBlock { register, .. }
            | BlockTarget::Bof { register }
            | BlockTarget::Eof { register } => *register = Some(name),
            BlockTarget::Rem | BlockTarget::Move { .. } => {}
        }
    }
}

struct TargetScan {
    target: BlockTarget,
    next: usize,
    had_colon: bool,
}

fn scan_keyword(line: &[u8], index: usize, end: usize, keyword: &str) -> Option<usize> {
    if !line[index..].starts_with(keyword.as_bytes()) {
        return None;
    }
    let next = index + keyword.len();
    if next < end && !is_ws(line[next]) && line[next] != b':' {
        return None;
    }
    Some(next)
}

fn consume_optional_colon(line: &[u8], index: usize, end: usize) -> (usize, bool) {
    let cursor = skip_whitespace(line, index, end);
    if cursor < end && line[cursor] == b':' {
        return (skip_whitespace(line, cursor + 1, end), true);
    }
    (cursor, false)
}

fn is_register_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn scan_register(line: &[u8], index: usize, end: usize) -> Option<(String, usize)> {
    if index >= end || line[index] != b'@' {
        return None;
    }
    let start = index + 1;
    let mut cursor = start;
    while cursor < end && is_register_name_byte(line[cursor]) {
        cursor += 1;
    }
    if cursor == start || cursor - start > REGISTER_NAME_MAX {
        return None;
    }
    let name = String::from_utf8_lossy(&line[start..cursor]).into_owned();
    Some((name, cursor))
}

/// Finishes a `PUT`/`CUT` header: optional `@register`, optional trailing `:`.
fn finish_target_scan(
    line: &[u8],
    index: usize,
    end: usize,
    mut target: BlockTarget,
) -> TargetScan {
    let mut cursor = skip_whitespace(line, index, end);
    if let Some((name, next)) = scan_register(line, cursor, end) {
        target.set_register(name);
        cursor = next;
    }
    let (next, had_colon) = consume_optional_colon(line, cursor, end);
    TargetScan {
        target,
        next,
        had_colon,
    }
}

fn scan_put_target(line: &[u8], index: usize, end: usize) -> Option<TargetScan> {
    let cursor = skip_whitespace(line, index, end);
    if cursor >= end {
        return None;
    }
    let sigil = line[cursor];
    if sigil == b'<' || sigil == b'>' {
        let is_after = sigil == b'>';
        let probe = skip_whitespace(line, cursor + 1, end);
        if is_after && probe < end && line[probe] == b'$' {
            return Some(finish_target_scan(
                line,
                probe + 1,
                end,
                BlockTarget::Eof { register: None },
            ));
        }
        let anchor = scan_line_number(line, probe, end)?;
        let mut next = anchor.next;
        let mut block = false;
        if next < end && line[next] == b'*' {
            block = true;
            next += 1;
        }
        let a = Anchor { line: anchor.line };
        let target = if is_after {
            if block {
                BlockTarget::InsertAfterBlock {
                    anchor: a,
                    register: None,
                }
            } else {
                BlockTarget::InsertAfter {
                    anchor: a,
                    register: None,
                }
            }
        } else if anchor.line == 1 {
            // `<1` is head: position-stable and valid on empty files. `<N*` is the same gap
            // as `<N` (a block anchored at N begins on line N), so the star is dropped.
            BlockTarget::Bof { register: None }
        } else {
            BlockTarget::InsertBefore {
                anchor: a,
                register: None,
            }
        };
        return Some(finish_target_scan(line, next, end, target));
    }
    let range = scan_header_range(line, cursor, end, true)?;
    let next = range.next;
    if next < end && line[next] == b'*' {
        // Block locators are single opening lines (`N*`), never ranges.
        if range.had_separator {
            return None;
        }
        return Some(finish_target_scan(
            line,
            next + 1,
            end,
            BlockTarget::Block {
                anchor: range.range.start,
                register: None,
            },
        ));
    }
    Some(finish_target_scan(
        line,
        next,
        end,
        BlockTarget::Replace {
            range: range.range,
            register: None,
        },
    ))
}

fn scan_cut_target(line: &[u8], index: usize, end: usize) -> Option<TargetScan> {
    let range = scan_header_range(line, index, end, true)?;
    let next = range.next;
    if next < end && line[next] == b'*' {
        if range.had_separator {
            return None;
        }
        return Some(finish_target_scan(
            line,
            next + 1,
            end,
            BlockTarget::CutBlock {
                anchor: range.range.start,
                register: None,
            },
        ));
    }
    Some(finish_target_scan(
        line,
        next,
        end,
        BlockTarget::Cut {
            range: range.range,
            register: None,
        },
    ))
}

fn unquote_path(path: &str) -> &str {
    let b = path.as_bytes();
    if b.len() >= 2 && (b[0] == b'"' || b[0] == b'\'') && b[0] == b[b.len() - 1] {
        return &path[1..path.len() - 1];
    }
    path
}

fn scan_move_dest(line: &str, index: usize, end: usize) -> Option<String> {
    let bytes = line.as_bytes();
    let cursor = skip_whitespace(bytes, index, end);
    if cursor >= end {
        return None;
    }
    let quote = bytes[cursor];
    if quote == b'"' || quote == b'\'' {
        let mut next = cursor + 1;
        while next < end {
            let b = bytes[next];
            if b == b'\\' && next + 1 < end {
                next += 2;
                continue;
            }
            if b == quote {
                let after = skip_whitespace(bytes, next + 1, end);
                return (after == end).then(|| unquote_path(&line[cursor..=next]).to_owned());
            }
            next += 1;
        }
        return None;
    }
    Some(unquote_path(line[cursor..end].trim()).to_owned())
}

fn scan_hunk_anchor(line: &str, start: usize, end: usize) -> Option<TargetScan> {
    let bytes = line.as_bytes();
    let cursor = skip_whitespace(bytes, start, end);
    if let Some(rem_end) = scan_keyword(bytes, cursor, end, HL_REM_KEYWORD) {
        let next = skip_whitespace(bytes, rem_end, end);
        if next != end {
            return None;
        }
        return Some(TargetScan {
            target: BlockTarget::Rem,
            next,
            had_colon: false,
        });
    }
    if let Some(move_end) = scan_keyword(bytes, cursor, end, HL_MOVE_KEYWORD) {
        let dest = scan_move_dest(line, move_end, end).filter(|d| !d.is_empty())?;
        return Some(TargetScan {
            target: BlockTarget::Move { dest },
            next: end,
            had_colon: false,
        });
    }
    if let Some(put_end) = scan_keyword(bytes, cursor, end, HL_PUT_KEYWORD) {
        return scan_put_target(bytes, put_end, end);
    }
    if let Some(cut_end) = scan_keyword(bytes, cursor, end, HL_CUT_KEYWORD) {
        return scan_cut_target(bytes, cut_end, end);
    }
    None
}

fn try_parse_hunk_header(line: &str) -> Option<(BlockTarget, bool)> {
    let bytes = line.as_bytes();
    let end = trim_end_index(bytes);
    let start = skip_whitespace(bytes, 0, end);
    if start >= end {
        return None;
    }
    let scan = scan_hunk_anchor(line, start, end)?;
    (scan.next == end).then_some((scan.target, scan.had_colon))
}

fn is_hunk_lead(line: &str) -> bool {
    let lead = &line[skip_whitespace(line.as_bytes(), 0, line.len())..];
    [
        HL_PUT_KEYWORD,
        HL_CUT_KEYWORD,
        HL_REM_KEYWORD,
        HL_MOVE_KEYWORD,
    ]
    .iter()
    .any(|k| lead.starts_with(k))
}

/// Whether `text` would parse as a hunk header on its own (`PUT …`, `CUT …`, `REM`, `MV …`).
pub fn is_hunk_header_text(text: &str) -> bool {
    let trimmed = &text[..trim_end_index(text.as_bytes())];
    is_hunk_lead(trimmed) && try_parse_hunk_header(text).is_some()
}

fn try_parse_header(line: &str) -> Option<(String, Option<String>)> {
    if !line.starts_with(HL_FILE_PREFIX) {
        return None;
    }
    let bytes = line.as_bytes();
    let end = trim_end_index(bytes);
    let prefix = HL_FILE_PREFIX.len();
    let suffix = HL_FILE_SUFFIX.len();
    if prefix + suffix >= end || !line[..end].ends_with(HL_FILE_SUFFIX) {
        return None;
    }
    let body_end = end - suffix;
    if prefix >= body_end {
        return None;
    }
    // The trailing `#XXXX` is the tag, detected from the suffix so paths may contain spaces.
    let mut path_end = body_end;
    let mut file_hash = None;
    if let Some(hash_start) = body_end.checked_sub(HL_FILE_HASH_LENGTH + 1)
        && hash_start >= prefix
        && bytes[hash_start] == b'#'
        && bytes[hash_start + 1..body_end]
            .iter()
            .all(u8::is_ascii_hexdigit)
    {
        path_end = hash_start;
        file_hash = Some(line[hash_start + 1..body_end].to_ascii_uppercase());
    }
    // `#` is the path/tag separator and never part of a filename: any `#` left in the path
    // means a malformed tag.
    if bytes[prefix..path_end].contains(&b'#') || path_end == prefix {
        return None;
    }
    Some((line[prefix..path_end].to_owned(), file_hash))
}

/// One classified input line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Blank,
    EnvelopeBegin,
    EnvelopeEnd,
    Abort,
    Header {
        path: String,
        file_hash: Option<String>,
    },
    OpBlock {
        target: BlockTarget,
        had_colon: bool,
    },
    PayloadLiteral {
        text: String,
    },
    Raw {
        text: String,
    },
}

/// A classified line with its 1-indexed patch line number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub line_num: usize,
    pub kind: TokenKind,
}

fn classify_line(line: &str, line_num: usize) -> Token {
    let kind = classify_kind(line);
    Token { line_num, kind }
}

fn classify_kind(line: &str) -> TokenKind {
    if line.is_empty() {
        return TokenKind::Blank;
    }
    if marker_line_equals(line, BEGIN_PATCH_MARKER) {
        return TokenKind::EnvelopeBegin;
    }
    if marker_line_equals(line, END_PATCH_MARKER) {
        return TokenKind::EnvelopeEnd;
    }
    if marker_line_equals(line, ABORT_MARKER) {
        return TokenKind::Abort;
    }
    if let Some((path, file_hash)) = try_parse_header(line) {
        return TokenKind::Header { path, file_hash };
    }
    if is_hunk_lead(line)
        && let Some((target, had_colon)) = try_parse_hunk_header(line)
    {
        return TokenKind::OpBlock { target, had_colon };
    }
    if let Some(text) = line.strip_prefix('+') {
        return TokenKind::PayloadLiteral {
            text: text.to_owned(),
        };
    }
    TokenKind::Raw {
        text: line.to_owned(),
    }
}

/// Incremental tokenizer: feed chunks, then [`Tokenizer::end`] flushes the final line.
#[derive(Debug)]
pub struct Tokenizer {
    buffer: String,
    next_line_num: usize,
    closed: bool,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Tokenizer {
            buffer: String::new(),
            next_line_num: 1,
            closed: false,
        }
    }
}

impl Tokenizer {
    pub fn new() -> Tokenizer {
        Tokenizer::default()
    }

    /// Buffers `chunk` and returns tokens for every completed line.
    pub fn feed(&mut self, chunk: &str) -> HlResult<Vec<Token>> {
        if self.closed {
            return Err(HashlineError::msg(
                "Tokenizer is closed; call reset() before reusing.",
            ));
        }
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        self.buffer.push_str(chunk);
        Ok(self.drain_complete_lines())
    }

    /// Closes the tokenizer and classifies any unterminated final line.
    pub fn end(&mut self) -> Vec<Token> {
        if self.closed {
            return Vec::new();
        }
        self.closed = true;
        let buf = std::mem::take(&mut self.buffer);
        if buf.is_empty() {
            return Vec::new();
        }
        let line_num = self.next_line_num;
        self.next_line_num += 1;
        vec![classify_line(strip_cr(&buf), line_num)]
    }

    pub fn reset(&mut self) {
        *self = Tokenizer::default();
    }

    /// Tokenizes a complete text.
    pub fn tokenize_all(&mut self, text: &str) -> Vec<Token> {
        self.reset();
        let mut tokens = self.feed(text).unwrap_or_default();
        tokens.extend(self.end());
        tokens
    }

    /// Classifies one line without touching the buffer.
    pub fn tokenize(&self, line: &str, line_num: usize) -> Token {
        classify_line(line, line_num)
    }

    pub fn is_op(&self, line: &str) -> bool {
        try_parse_hunk_header(line).is_some()
    }

    pub fn is_header(&self, line: &str) -> bool {
        try_parse_header(line).is_some()
    }

    pub fn is_envelope_marker(&self, line: &str) -> bool {
        marker_line_equals(line, BEGIN_PATCH_MARKER)
            || marker_line_equals(line, END_PATCH_MARKER)
            || marker_line_equals(line, ABORT_MARKER)
    }

    fn drain_complete_lines(&mut self) -> Vec<Token> {
        let mut tokens = Vec::new();
        let mut start = 0;
        for (i, b) in self.buffer.bytes().enumerate() {
            if b != b'\n' {
                continue;
            }
            let line_num = self.next_line_num;
            self.next_line_num += 1;
            tokens.push(classify_line(strip_cr(&self.buffer[start..i]), line_num));
            start = i + 1;
        }
        self.buffer.drain(..start);
        tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(line: &str) -> Option<(BlockTarget, bool)> {
        try_parse_hunk_header(line)
    }

    #[test]
    fn headers_and_ops() {
        assert_eq!(
            try_parse_header("[src/a b.rs#1a2b]"),
            Some(("src/a b.rs".into(), Some("1A2B".into())))
        );
        assert_eq!(try_parse_header("[a#1A2]"), None);
        assert_eq!(
            op("PUT 5.=9:"),
            Some((
                BlockTarget::Replace {
                    range: ParsedRange::new(5, 9),
                    register: None
                },
                true
            ))
        );
        assert_eq!(
            op("PUT 5…9:").map(|o| o.0),
            Some(BlockTarget::Replace {
                range: ParsedRange::new(5, 9),
                register: None
            })
        );
        assert_eq!(
            op("PUT 244.=:").map(|o| o.0),
            Some(BlockTarget::Replace {
                range: ParsedRange::new(244, 244),
                register: None
            })
        );
        assert_eq!(
            op("CUT 3* @fn"),
            Some((
                BlockTarget::CutBlock {
                    anchor: Anchor { line: 3 },
                    register: Some("fn".into())
                },
                false
            ))
        );
        assert_eq!(
            op("PUT <1"),
            Some((BlockTarget::Bof { register: None }, false))
        );
        assert_eq!(
            op("PUT >$:"),
            Some((BlockTarget::Eof { register: None }, true))
        );
        assert_eq!(
            op("MV \"a b/c.rs\""),
            Some((
                BlockTarget::Move {
                    dest: "a b/c.rs".into()
                },
                false
            ))
        );
        assert_eq!(op("PUT 5-9*:"), None);
        assert!(is_hunk_header_text("CUT 4.=4"));
        assert!(!is_hunk_header_text("PUTTER 4"));
    }

    #[test]
    fn tokenizer_streams_lines() {
        let mut t = Tokenizer::new();
        let mut toks = t.feed("[a.rs#1A2B]\r\nPUT 1.=1:\n+x").expect("open");
        assert_eq!(toks.len(), 2);
        toks.extend(t.end());
        assert_eq!(toks[2].kind, TokenKind::PayloadLiteral { text: "x".into() });
        assert_eq!(toks[2].line_num, 3);
        assert_eq!(split_hashline_lines("a\r\nb\n"), ["a", "b"]);
    }
}
