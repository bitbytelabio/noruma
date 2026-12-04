//! Compact current-file previews of numbered diffs (port of omp hashline
//! `diff-preview.ts`), plus the numbered-diff producer the host feeds it.
//!
//! The diff format is `<sign><lineNum>|<content>`: `+` rows carry post-edit numbers, `-` and
//! context rows pre-edit numbers. The preview drops removed rows, renumbers context rows to
//! post-edit positions so follow-up edits can reuse them, and elides long added runs.

use similar::{Algorithm, DiffOp, TextDiff};

use super::format::split_addressable_file_lines;
use super::types::{CompactDiffOptions, CompactDiffPreview};

const DEFAULT_ADDED_RUN_CONTEXT_LINES: usize = 2;
const PREVIEW_ELISION_MARKER: &str = "…";
/// Blank row separating non-contiguous regions.
const PREVIEW_GAP_ROW: &str = "";

fn is_preview_separator(line: Option<&String>) -> bool {
    line.is_some_and(|l| l == PREVIEW_ELISION_MARKER || l == PREVIEW_GAP_ROW)
}

fn append_preview_line(output: &mut Vec<String>, line: &str) {
    let normalized = match line {
        "..." | "…" | "+…" => PREVIEW_ELISION_MARKER,
        other => other,
    };
    let separator = normalized == PREVIEW_ELISION_MARKER || normalized == PREVIEW_GAP_ROW;
    // Separators never stack, and a leading separator is dropped.
    if separator && (output.is_empty() || is_preview_separator(output.last())) {
        return;
    }
    output.push(normalized.to_owned());
}

struct ParsedDiffLine<'a> {
    kind: u8,
    line_number: usize,
    content: &'a str,
}

fn parse_numbered_diff_line(line: &str) -> Option<ParsedDiffLine<'_>> {
    let kind = *line.as_bytes().first()?;
    if !matches!(kind, b'+' | b'-' | b' ') {
        return None;
    }
    let body = &line[1..];
    let sep = body.find('|')?;
    Some(ParsedDiffLine {
        kind,
        line_number: parse_int_prefix(&body[..sep])?,
        content: &body[sep + 1..],
    })
}

/// `Number.parseInt`: optional leading whitespace and sign, then leading digits.
fn parse_int_prefix(s: &str) -> Option<usize> {
    let t = s.trim_start();
    let t = t.strip_prefix('+').unwrap_or(t);
    let digits: &str = &t[..t.bytes().take_while(u8::is_ascii_digit).count()];
    digits.parse().ok()
}

fn append_added_run(output: &mut Vec<String>, run: &[String], edge: usize) {
    if run.is_empty() {
        return;
    }
    if run.len() <= edge * 2 + 1 {
        for text in run {
            append_preview_line(output, text);
        }
        return;
    }
    for text in &run[..edge] {
        append_preview_line(output, text);
    }
    append_preview_line(output, PREVIEW_ELISION_MARKER);
    for text in &run[run.len() - edge..] {
        append_preview_line(output, text);
    }
}

/// Renumbers a `<sign><lineNum>|<content>` diff into a compact post-edit preview.
pub fn build_compact_diff_preview(diff: &str, options: CompactDiffOptions) -> CompactDiffPreview {
    let edge = options
        .max_added_run_context
        .or(options.max_unchanged_run)
        .map_or(DEFAULT_ADDED_RUN_CONTEXT_LINES, |v| v.max(1));
    let mut added = 0usize;
    let mut removed = 0usize;
    let mut formatted: Vec<String> = Vec::new();
    let mut run: Vec<String> = Vec::new();
    let flush = |formatted: &mut Vec<String>, run: &mut Vec<String>| {
        append_added_run(formatted, run, edge);
        run.clear();
    };
    let lines = if diff.is_empty() {
        Vec::new()
    } else {
        diff.split('\n').collect()
    };
    for line in lines {
        let Some(parsed) = parse_numbered_diff_line(line) else {
            flush(&mut formatted, &mut run);
            append_preview_line(&mut formatted, line);
            continue;
        };
        match parsed.kind {
            b'+' => {
                added += 1;
                run.push(format!("{}:{}", parsed.line_number, parsed.content));
            }
            b'-' => {
                flush(&mut formatted, &mut run);
                removed += 1;
            }
            _ => {
                flush(&mut formatted, &mut run);
                // Context rows carry pre-edit numbers; shift by the running offset.
                let n = (parsed.line_number + added).saturating_sub(removed);
                append_preview_line(&mut formatted, &format!("{n}:{}", parsed.content));
            }
        }
    }
    flush(&mut formatted, &mut run);
    while is_preview_separator(formatted.last()) {
        formatted.pop();
    }
    CompactDiffPreview {
        preview: formatted.join("\n"),
        added_lines: added,
        removed_lines: removed,
    }
}

/// A numbered diff and the first changed post-edit line.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NumberedDiff {
    pub diff: String,
    pub first_changed_line: Option<usize>,
}

/// Unchanged lines shown around each change.
pub const DIFF_CONTEXT_LINES: usize = 2;

/// Numbered line diff of `old` → `new` (Myers), showing `context` unchanged lines around
/// every change. A terminal newline is not a line.
pub fn generate_diff_string(old: &str, new: &str, context: usize) -> NumberedDiff {
    let a = split_addressable_file_lines(old);
    let b = split_addressable_file_lines(new);
    let diff = TextDiff::configure()
        .algorithm(Algorithm::Myers)
        .diff_slices(&a, &b);
    // (sign, number, text) per diff row in order.
    let mut rows: Vec<(u8, usize, &str)> = Vec::new();
    for op in diff.ops() {
        match *op {
            DiffOp::Equal { old_index, len, .. } => {
                rows.extend((0..len).map(|i| (b' ', old_index + i + 1, a[old_index + i])))
            }
            DiffOp::Delete {
                old_index, old_len, ..
            } => rows.extend((0..old_len).map(|i| (b'-', old_index + i + 1, a[old_index + i]))),
            DiffOp::Insert {
                new_index, new_len, ..
            } => rows.extend((0..new_len).map(|i| (b'+', new_index + i + 1, b[new_index + i]))),
            DiffOp::Replace {
                old_index,
                old_len,
                new_index,
                new_len,
            } => {
                rows.extend((0..old_len).map(|i| (b'-', old_index + i + 1, a[old_index + i])));
                rows.extend((0..new_len).map(|i| (b'+', new_index + i + 1, b[new_index + i])));
            }
        }
    }
    let mut show = vec![false; rows.len()];
    for (i, row) in rows.iter().enumerate() {
        if row.0 != b' ' {
            let hi = (i + context).min(rows.len() - 1);
            show[i.saturating_sub(context)..=hi].fill(true);
        }
    }
    let first_changed_line = diff.ops().iter().find_map(|op| match *op {
        DiffOp::Equal { .. } => None,
        DiffOp::Delete { new_index, .. }
        | DiffOp::Insert { new_index, .. }
        | DiffOp::Replace { new_index, .. } => Some(new_index + 1),
    });
    let out: Vec<String> = rows
        .iter()
        .zip(&show)
        .filter(|(_, shown)| **shown)
        .map(|(&(sign, n, text), _)| format!("{}{n}|{text}", char::from(sign)))
        .collect();
    NumberedDiff {
        diff: out.join("\n"),
        first_changed_line,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbered_diff_matches_omp_shape() {
        let d = generate_diff_string(
            "a\nb\nc\nd\ne\nf\ng\nh\ni\nj\nk\n",
            "a\nb\nc\nX\nY\ne\nf\ng\nh\ni\nj\nZ\nk\n",
            DIFF_CONTEXT_LINES,
        );
        assert_eq!(
            d.diff,
            " 2|b\n 3|c\n-4|d\n+4|X\n+5|Y\n 5|e\n 6|f\n 9|i\n 10|j\n+12|Z\n 11|k"
        );
        assert_eq!(d.first_changed_line, Some(4));
        let p = build_compact_diff_preview(&d.diff, CompactDiffOptions::default());
        assert_eq!(
            p.preview,
            "2:b\n3:c\n4:X\n5:Y\n6:e\n7:f\n10:i\n11:j\n12:Z\n13:k"
        );
        assert_eq!((p.added_lines, p.removed_lines), (3, 1));
    }
}
