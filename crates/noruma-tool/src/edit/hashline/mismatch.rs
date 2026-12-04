//! Snapshot-tag mismatch diagnostics and line-reference parsing (port of omp hashline
//! `mismatch.ts`).

use std::sync::LazyLock;

use regex::Regex;

use super::format::{HL_FILE_HASH_EXAMPLES, HL_FILE_HASH_SEP, HL_FILE_PREFIX, HL_FILE_SUFFIX};
use super::messages::{format_anchored_context, json_string};
use super::types::{Anchor, HashlineError, HlResult};

static LINE_REF_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*[>+\-*]*\s*([0-9]+)(?::.*)?\s*$").expect("fixed pattern compiles")
});

/// The required-shape diagnostic shown when a line reference is malformed.
pub fn format_full_anchor_requirement(raw: Option<&str>) -> String {
    let received = raw.map_or(String::new(), |r| format!(" Received {}.", json_string(r)));
    format!(
        "a bare line number from Read/Grep output plus the section header content-hash tag (for example {HL_FILE_PREFIX}src/foo.ts{HL_FILE_HASH_SEP}{}{HL_FILE_SUFFIX} and line \"160\"){received}",
        HL_FILE_HASH_EXAMPLES[0]
    )
}

/// Parses a decorated bare line-number anchor like `42`, `*42:foo`, ` > 7`.
pub fn parse_tag(r: &str) -> HlResult<Anchor> {
    let Some(caps) = LINE_REF_RE.captures(r) else {
        return Err(HashlineError::msg(format!(
            "Invalid line reference. Expected {}.",
            format_full_anchor_requirement(Some(r))
        )));
    };
    let digits = &caps[1];
    let line: usize = digits.parse().unwrap_or(usize::MAX);
    if line < 1 {
        return Err(HashlineError::msg(format!(
            "Line number must be >= 1, got {line} in \"{r}\"."
        )));
    }
    Ok(Anchor { line })
}

/// Context carried by a tag mismatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MismatchDetails {
    pub path: Option<String>,
    pub expected_file_hash: String,
    pub actual_file_hash: String,
    pub file_lines: Vec<String>,
    pub anchor_lines: Vec<usize>,
    /// `true` when the expected hash names a recorded snapshot (the file drifted since);
    /// `false` when no snapshot was ever recorded for it (likely fabricated).
    pub hash_recognized: bool,
}

impl MismatchDetails {
    /// The two-line rejection header.
    pub fn rejection_header(&self) -> Vec<String> {
        let path_text = self
            .path
            .as_deref()
            .filter(|p| !p.is_empty())
            .map_or(String::new(), |p| format!(" for {p}"));
        if !self.hash_recognized {
            return vec![
                format!(
                    "Edit rejected{path_text}: hash {HL_FILE_HASH_SEP}{} is not from this session.",
                    self.expected_file_hash
                ),
                format!(
                    "The current file hashes to {HL_FILE_HASH_SEP}{}. Re-read the file with `Read` to copy a current {HL_FILE_PREFIX}path{HL_FILE_HASH_SEP}tag{HL_FILE_SUFFIX} header — never invent the tag and never reuse one from a prior session.",
                    self.actual_file_hash
                ),
            ];
        }
        vec![
            format!("Edit rejected{path_text}: file changed between read and edit."),
            format!(
                "Section is bound to {HL_FILE_HASH_SEP}{}, but the current file hashes to {HL_FILE_HASH_SEP}{}. If a prior edit in this session modified this file, copy the {HL_FILE_PREFIX}path{HL_FILE_HASH_SEP}newhash{HL_FILE_SUFFIX} header from that edit's response; otherwise re-read the file with `Read` to refresh the tag before retrying.",
                self.expected_file_hash, self.actual_file_hash
            ),
        ]
    }

    /// Full rejection message: header plus anchored context.
    pub fn format_message(&self) -> String {
        let mut lines = self.rejection_header();
        let context = format_anchored_context(&self.anchor_lines, &self.file_lines);
        if context.is_empty() {
            return lines.join("\n");
        }
        lines.push(String::new());
        lines.extend(context);
        lines.join("\n")
    }

    /// Same as [`MismatchDetails::format_message`] (renderer hook).
    pub fn display_message(&self) -> String {
        self.format_message()
    }
}

/// Rejects a line reference outside a file of `line_count` lines.
pub fn validate_line_ref(r: Anchor, line_count: usize) -> HlResult<()> {
    if r.line < 1 || r.line > line_count {
        return Err(HashlineError::msg(format!(
            "Line {} does not exist (file has {line_count} lines)",
            r.line
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tag_accepts_decorations() {
        assert_eq!(parse_tag("*42:foo").expect("valid").line, 42);
        assert_eq!(parse_tag(" > 7").expect("valid").line, 7);
        assert!(parse_tag("abc").is_err());
        assert!(parse_tag("0").is_err());
    }
}
