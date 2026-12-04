//! Hashline format primitives: sigils, separators, regex fragments, and display helpers
//! (port of omp hashline `format.ts`).

use super::types::Cursor;

/// File-section header delimiters: `[path#hash]`.
pub const HL_FILE_PREFIX: &str = "[";
pub const HL_FILE_SUFFIX: &str = "]";
/// Payload sigil for literal body rows.
pub const HL_PAYLOAD_REPLACE: &str = "+";
/// `PUT` writes content (body rows) or a register at a span or gap.
pub const HL_PUT_KEYWORD: &str = "PUT";
/// `CUT N.=M` / `CUT N*` deletes lines and captures them.
pub const HL_CUT_KEYWORD: &str = "CUT";
/// `REM` deletes the whole file named by the section header.
pub const HL_REM_KEYWORD: &str = "REM";
/// `MV DEST` renames/moves the section file to `DEST`.
pub const HL_MOVE_KEYWORD: &str = "MV";
pub const HL_HEADER_COLON: &str = ":";
/// `<N` targets the gap before line N (`<1` = head).
pub const HL_GAP_BEFORE: &str = "<";
/// `>N` targets the gap after line N (`>$` = tail).
pub const HL_GAP_AFTER: &str = ">";
/// `N*` extends the anchor to the syntactic block opening at N.
pub const HL_BLOCK_SUFFIX: &str = "*";
/// `$` names the last line, so `>$` is end-of-file.
pub const HL_EOF_ANCHOR: &str = "$";
/// `@name` selects a named clipboard register on `PUT`/`CUT`.
pub const HL_REGISTER_SIGIL: &str = "@";
/// Separator between a file path and its snapshot tag.
pub const HL_FILE_HASH_SEP: &str = "#";
/// Separator between inclusive range endpoints, e.g. `5.=10`.
pub const HL_RANGE_SEP: &str = ".=";
/// Separator between a line number and displayed line content.
pub const HL_LINE_BODY_SEP: &str = ":";
/// Bare positive line number.
pub const HL_LINE_RE_RAW: &str = r"[1-9]\d*";
/// Capture-group form of [`HL_LINE_RE_RAW`].
pub const HL_LINE_CAPTURE_RE_RAW: &str = r"([1-9]\d*)";
/// Hex characters in a file tag.
pub const HL_FILE_HASH_LENGTH: usize = 4;
pub const HL_FILE_HASH_RE_RAW: &str = "[0-9A-F]{4}";
pub const HL_FILE_HASH_CAPTURE_RE_RAW: &str = "([0-9A-F]{4})";
/// Regex-escaped [`HL_LINE_BODY_SEP`].
pub const HL_LINE_BODY_SEP_RE_RAW: &str = ":";
/// Representative tags for error messages and prompt examples.
pub const HL_FILE_HASH_EXAMPLES: [&str; 3] = ["1A2B", "3C4D", "9F3E"];

/// `PUT 5.=9:`
pub fn format_replace_header(start: usize, end: usize) -> String {
    format!("{HL_PUT_KEYWORD} {start}{HL_RANGE_SEP}{end}{HL_HEADER_COLON}")
}

/// `CUT 5.=9`
pub fn format_cut_header(start: usize, end: usize) -> String {
    format!("{HL_CUT_KEYWORD} {start}{HL_RANGE_SEP}{end}")
}

/// Gap locator for a cursor: `<5`, `>5`, `<1`, `>$`.
pub fn format_gap_locator(cursor: &Cursor) -> String {
    match cursor {
        Cursor::BeforeAnchor(a) => format!("{HL_GAP_BEFORE}{}", a.line),
        Cursor::AfterAnchor(a) => format!("{HL_GAP_AFTER}{}", a.line),
        Cursor::Bof => format!("{HL_GAP_BEFORE}1"),
        Cursor::Eof => format!("{HL_GAP_AFTER}{HL_EOF_ANCHOR}"),
    }
}

/// `PUT <5:` / `PUT >$:`
pub fn format_insert_header(cursor: &Cursor) -> String {
    format!(
        "{HL_PUT_KEYWORD} {}{HL_HEADER_COLON}",
        format_gap_locator(cursor)
    )
}

/// `@name`
pub fn format_register(name: &str) -> String {
    format!("{HL_REGISTER_SIGIL}{name}")
}

/// Trims trailing `[ \t\r]` from every line so CRLF and display trimming keep the tag.
fn normalize_file_hash_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (i, line) in text.split('\n').enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(line.trim_end_matches([' ', '\t', '\r']));
    }
    out
}

/// 4-hex content tag of the whole file's normalized text.
pub fn compute_file_hash(text: &str) -> String {
    let normalized = normalize_file_hash_text(text);
    let low16 = xxhash_rust::xxh32::xxh32(normalized.as_bytes(), 0) & 0xffff;
    format!("{low16:04X}")
}

/// Quoted example anchors for error messages: `"160", "42", "7"`.
pub fn describe_anchor_examples(line_prefix: &str) -> String {
    let examples: Vec<String> = if line_prefix.is_empty() {
        vec!["160".into(), "42".into(), "7".into()]
    } else {
        let mut head = line_prefix.to_owned();
        head.pop();
        if head.is_empty() {
            head = "4".into();
        }
        vec![line_prefix.to_owned(), format!("{head}2"), "7".into()]
    };
    examples
        .iter()
        .map(|e| format!("\"{e}\""))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `[path#TAG]`
pub fn format_hashline_header(file_path: &str, file_hash: &str) -> String {
    format!("{HL_FILE_PREFIX}{file_path}{HL_FILE_HASH_SEP}{file_hash}{HL_FILE_SUFFIX}")
}

/// `LINE:TEXT`
pub fn format_numbered_line(line_number: usize, line: &str) -> String {
    format!("{line_number}{HL_LINE_BODY_SEP}{line}")
}

/// LF text split into addressable lines; a terminal newline is not a line.
pub fn split_addressable_file_lines(text: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = text.split('\n').collect();
    if lines.len() > 1 && lines.last() == Some(&"") {
        lines.pop();
    }
    lines
}

/// Text with hashline line-number prefixes, starting at `start_line`.
pub fn format_numbered_lines(text: &str, start_line: usize) -> String {
    text.split('\n')
        .enumerate()
        .map(|(i, l)| format_numbered_line(start_line + i, l))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_ignores_trailing_space_and_cr() {
        let a = compute_file_hash("fn a() {}\nx\n");
        assert_eq!(a.len(), 4);
        assert_eq!(a, compute_file_hash("fn a() {}  \r\nx\t\n"));
        assert_ne!(a, compute_file_hash("fn b() {}\nx\n"));
    }

    #[test]
    fn display_helpers() {
        assert_eq!(format_hashline_header("a.rs", "1A2B"), "[a.rs#1A2B]");
        assert_eq!(split_addressable_file_lines("a\nb\n"), ["a", "b"]);
        assert_eq!(split_addressable_file_lines(""), [""]);
        assert_eq!(format_numbered_lines("a\nb", 3), "3:a\n4:b");
        assert_eq!(describe_anchor_examples(""), "\"160\", \"42\", \"7\"");
    }
}
