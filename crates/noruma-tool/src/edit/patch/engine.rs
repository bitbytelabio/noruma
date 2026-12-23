//! Port of omp `edit/modes/patch.ts`: applies one file operation (create, delete, or update
//! with diff hunks) through a [`FileSystem`], using hierarchical `@@` context search, hunk
//! fallback variants, character-level matching for context-free hunks, and indentation repair.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};

use super::diff::{DiffHunk, PatchError, normalize_create_content, parse_diff_hunks};
use super::matching::{
    ContextLineResult, DEFAULT_FUZZY_THRESHOLD, SequenceMatchStrategy, SequenceSearchResult,
    find_closest_sequence_match, find_context_line, find_match, format_preview_window,
    seek_sequence,
};
use super::normalize::{
    adjust_indentation, convert_leading_tabs_to_spaces, count_leading_whitespace,
    leading_whitespace, normalize_for_fuzzy, normalize_to_lf, shift_line, split_js_space, trim,
};
use crate::edit::normalize::{detect_eol, restore_eol, strip_bom};
use crate::edit::write::read_for_edit;
use crate::sys;

/// The kind of file operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Create,
    Delete,
    Update,
}

/// One file operation; `diff` is the content for a create and the hunks for an update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchInput {
    pub path: String,
    pub op: Operation,
    pub rename: Option<String>,
    pub diff: Option<String>,
}

/// File access used by the engine; paths are already resolved against the working directory.
pub trait FileSystem {
    fn exists(&self, path: &Path) -> bool;
    /// Reads a file as text; a missing file must fail with [`io::ErrorKind::NotFound`].
    fn read(&self, path: &Path) -> io::Result<String>;
    fn write(&mut self, path: &Path, content: &str) -> io::Result<()>;
    fn delete(&mut self, path: &Path) -> io::Result<()>;
    /// Creates a directory and its parents.
    fn mkdir(&mut self, path: &Path) -> io::Result<()>;
}

/// The real filesystem; writes land immediately.
#[derive(Clone, Copy, Debug, Default)]
pub struct OsFileSystem;

impl FileSystem for OsFileSystem {
    fn exists(&self, path: &Path) -> bool {
        // Use symlink_metadata (lstat) so broken symlinks are treated as existing and cannot
        // bypass non-overwrite guards to create files outside the workspace.
        std::fs::symlink_metadata(path).is_ok()
    }

    fn read(&self, path: &Path) -> io::Result<String> {
        read_for_edit(path).map(|raw| String::from_utf8_lossy(&raw).into_owned())
    }

    fn write(&mut self, path: &Path, content: &str) -> io::Result<()> {
        sys::write_file(path, content.as_bytes(), 0o644)
    }

    fn delete(&mut self, path: &Path) -> io::Result<()> {
        std::fs::remove_file(path)
    }

    fn mkdir(&mut self, path: &Path) -> io::Result<()> {
        sys::mkdir_all(path, 0o755)
    }
}

/// An in-memory filesystem holding files by path; directories are implicit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryFileSystem {
    pub files: BTreeMap<PathBuf, String>,
}

fn not_found(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::NotFound,
        format!("no such file: {}", path.display()),
    )
}

impl FileSystem for MemoryFileSystem {
    fn exists(&self, path: &Path) -> bool {
        self.files.contains_key(path) || self.files.keys().any(|k| k.starts_with(path))
    }

    fn read(&self, path: &Path) -> io::Result<String> {
        self.files.get(path).cloned().ok_or_else(|| not_found(path))
    }

    fn write(&mut self, path: &Path, content: &str) -> io::Result<()> {
        self.files.insert(path.to_path_buf(), content.to_owned());
        Ok(())
    }

    fn delete(&mut self, path: &Path) -> io::Result<()> {
        self.files
            .remove(path)
            .map(drop)
            .ok_or_else(|| not_found(path))
    }

    fn mkdir(&mut self, _path: &Path) -> io::Result<()> {
        Ok(())
    }
}

/// Engine options.
#[derive(Clone, Debug, PartialEq)]
pub struct ApplyPatchOptions {
    /// Directory relative paths resolve against.
    pub cwd: PathBuf,
    /// Compute the change without writing.
    pub dry_run: bool,
    /// Similarity threshold of the character-level match for context-free hunks.
    pub fuzzy_threshold: f64,
    pub allow_fuzzy: bool,
    /// Let a create replace an existing file. The Codex envelope's `*** Add File` is strictly
    /// non-overwriting and leaves this unset.
    pub allow_create_overwrite: bool,
}

impl ApplyPatchOptions {
    /// omp's defaults: writes on, fuzzy matching at [`DEFAULT_FUZZY_THRESHOLD`], no overwrite.
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        ApplyPatchOptions {
            cwd: cwd.into(),
            dry_run: false,
            fuzzy_threshold: DEFAULT_FUZZY_THRESHOLD,
            allow_fuzzy: true,
            allow_create_overwrite: false,
        }
    }
}

/// What an operation changed; contents are the exact file texts (BOM and line endings kept).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileChange {
    pub op: Operation,
    /// Absolute source path.
    pub path: PathBuf,
    /// Destination of a move.
    pub new_path: Option<PathBuf>,
    pub old_content: Option<String>,
    pub new_content: Option<String>,
}

/// Result of [`apply_patch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApplyPatchResult {
    pub change: FileChange,
    /// Inexact or dominant-fuzzy match notices.
    pub warnings: Vec<String>,
}

#[derive(Debug)]
struct Replacement {
    start_index: usize,
    old_len: usize,
    new_lines: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HunkVariantKind {
    TrimCommon,
    DedupeShared,
    CollapseRepeated,
    SingleLine,
}

#[derive(Clone, Debug)]
struct HunkVariant {
    old_lines: Vec<String>,
    new_lines: Vec<String>,
    kind: HunkVariantKind,
}

fn is_blank_line(line: &str) -> bool {
    trim(line).is_empty()
}

fn are_equal_trimmed_lines(left: &[String], right: &[String]) -> bool {
    left.len() == right.len() && left.iter().zip(right).all(|(l, r)| trim(l) == trim(r))
}

fn get_indent_char(lines: &[String]) -> char {
    lines
        .iter()
        .find_map(|l| leading_whitespace(l).chars().next())
        .unwrap_or(' ')
}

fn collect_indent_deltas(old_lines: &[String], actual_lines: &[String]) -> Vec<i64> {
    old_lines
        .iter()
        .zip(actual_lines)
        .filter(|(o, a)| !is_blank_line(o) && !is_blank_line(a))
        .map(|(o, a)| count_leading_whitespace(a) as i64 - count_leading_whitespace(o) as i64)
        .collect()
}

fn can_convert_tabs_to_spaces(
    old_lines: &[String],
    actual_lines: &[String],
    spaces_per_tab: usize,
) -> bool {
    old_lines.iter().zip(actual_lines).all(|(o, a)| {
        if is_blank_line(o) || is_blank_line(a) {
            return true;
        }
        let old_indent = leading_whitespace(o).len();
        old_indent == 0 || leading_whitespace(a).len() == old_indent * spaces_per_tab
    })
}

struct IndentStyle {
    tab_only: bool,
    space_only: bool,
    mixed: bool,
}

fn indent_style(lines: &[String]) -> IndentStyle {
    let mut style = IndentStyle {
        tab_only: true,
        space_only: true,
        mixed: false,
    };
    for line in lines.iter().filter(|l| !trim(l).is_empty()) {
        let ws = leading_whitespace(line);
        let (space, tab) = (ws.contains(' '), ws.contains('\t'));
        if space {
            style.tab_only = false;
        }
        if tab {
            style.space_only = false;
        }
        if space && tab {
            style.mixed = true;
        }
    }
    style
}

/// Pattern tabs vs. file spaces: a consistent integer ratio converts the new lines' tabs.
fn tabs_to_spaces(
    pattern_lines: &[String],
    actual_lines: &[String],
    new_lines: &[String],
) -> Option<Vec<String>> {
    let mut ratio = 0;
    for (p, a) in pattern_lines.iter().zip(actual_lines) {
        if trim(p).is_empty() || trim(a).is_empty() {
            continue;
        }
        let pattern_indent = count_leading_whitespace(p);
        let actual_indent = count_leading_whitespace(a);
        if pattern_indent == 0 {
            continue;
        }
        if !actual_indent.is_multiple_of(pattern_indent) {
            return None;
        }
        let next = actual_indent / pattern_indent;
        if ratio == 0 {
            ratio = next;
        } else if ratio != next {
            return None;
        }
    }
    if ratio == 0 || !can_convert_tabs_to_spaces(pattern_lines, actual_lines, ratio) {
        return None;
    }
    Some(
        convert_leading_tabs_to_spaces(&new_lines.join("\n"), ratio)
            .split('\n')
            .map(str::to_owned)
            .collect(),
    )
}

/// Pattern spaces vs. file tabs: solve `spaces = tabs * width + offset` from the matched lines
/// and convert the new lines' spaces back to tabs.
fn spaces_to_tabs(
    pattern_lines: &[String],
    actual_lines: &[String],
    new_lines: &[String],
) -> Option<Vec<String>> {
    // tabs -> spaces, in insertion order.
    let mut samples: Vec<(i64, i64)> = Vec::new();
    for (p, a) in pattern_lines.iter().zip(actual_lines) {
        if trim(p).is_empty() || trim(a).is_empty() {
            continue;
        }
        let spaces = count_leading_whitespace(p) as i64;
        let tabs = count_leading_whitespace(a) as i64;
        if tabs == 0 {
            continue;
        }
        match samples.iter().find(|(t, _)| *t == tabs) {
            Some(&(_, existing)) if existing != spaces => return None,
            Some(_) => {}
            None => samples.push((tabs, spaces)),
        }
    }
    let (tab_width, offset) = match samples.as_slice() {
        [] => return None,
        [(tabs, spaces)] => (spaces % tabs == 0).then(|| (spaces / tabs, 0))?,
        [(t1, s1), (t2, s2), ..] => {
            let (ds, dt) = (s2 - s1, t2 - t1);
            if ds % dt != 0 || ds / dt <= 0 {
                return None;
            }
            let w = ds / dt;
            let b = s1 - t1 * w;
            samples
                .iter()
                .all(|&(t, s)| t * w + b == s)
                .then_some((w, b))?
        }
    };
    if tab_width <= 0 {
        return None;
    }
    Some(
        new_lines
            .iter()
            .map(|line| {
                if trim(line).is_empty() {
                    return line.clone();
                }
                let ws = count_leading_whitespace(line);
                if ws == 0 {
                    return line.clone();
                }
                let adjusted = ws as i64 - offset;
                let rest = &line[ws..];
                if adjusted >= 0 && adjusted % tab_width == 0 {
                    return format!("{}{rest}", "\t".repeat((adjusted / tab_width) as usize));
                }
                let tab_count = adjusted.div_euclid(tab_width);
                let remainder = adjusted - tab_count * tab_width;
                if tab_count >= 0 {
                    return format!(
                        "{}{}{rest}",
                        "\t".repeat(tab_count as usize),
                        " ".repeat(remainder as usize)
                    );
                }
                line.clone()
            })
            .collect(),
    )
}

/// Adjust the indentation of `new_lines` to the delta between `pattern_lines` and the lines the
/// pattern actually matched; context lines take the file's own text.
fn adjust_lines_indentation(
    pattern_lines: &[String],
    actual_lines: &[String],
    new_lines: &[String],
) -> Vec<String> {
    if pattern_lines.is_empty() || actual_lines.is_empty() || new_lines.is_empty() {
        return new_lines.to_vec();
    }
    // The pattern matched verbatim: keep the intended changes.
    if pattern_lines == actual_lines {
        return new_lines.to_vec();
    }
    // A pure indentation change applies exactly as specified.
    if are_equal_trimmed_lines(pattern_lines, new_lines) {
        return new_lines.to_vec();
    }
    let indent_char = get_indent_char(actual_lines);
    let pattern = indent_style(pattern_lines);
    let actual = indent_style(actual_lines);
    let unmixed = !pattern.mixed && !actual.mixed;
    if unmixed
        && pattern.tab_only
        && actual.space_only
        && let Some(converted) = tabs_to_spaces(pattern_lines, actual_lines, new_lines)
    {
        return converted;
    }
    if unmixed
        && pattern.space_only
        && actual.tab_only
        && let Some(converted) = spaces_to_tabs(pattern_lines, actual_lines, new_lines)
    {
        return converted;
    }

    // Map trimmed content to the file's lines (by content, not position): fuzzy matches may not
    // align positionally.
    let mut content_to_actual: HashMap<&str, Vec<&String>> = HashMap::new();
    for line in actual_lines {
        let trimmed = trim(line);
        if !trimmed.is_empty() {
            content_to_actual.entry(trimmed).or_default().push(line);
        }
    }
    let pattern_min = pattern_lines
        .iter()
        .filter(|l| !trim(l).is_empty())
        .map(|l| count_leading_whitespace(l))
        .min()
        .unwrap_or(0);
    let deltas = collect_indent_deltas(pattern_lines, actual_lines);
    let delta = deltas
        .first()
        .copied()
        .filter(|&d| deltas.iter().all(|&v| v == d));
    // Trimmed content -> how many of its file lines were used, for duplicate context lines.
    let mut used: HashMap<&str, usize> = HashMap::new();
    new_lines
        .iter()
        .map(|new_line| {
            let trimmed = trim(new_line);
            if trimmed.is_empty() {
                return new_line.clone();
            }
            if let Some(matching) = content_to_actual.get(trimmed) {
                if matching.len() == 1 {
                    return matching[0].clone();
                }
                if matching.contains(&new_line) {
                    return new_line.clone();
                }
                let used_count = used.entry(trimmed).or_default();
                if *used_count < matching.len() {
                    *used_count += 1;
                    return matching[*used_count - 1].clone();
                }
            }
            // An added line: shift by the uniform delta when it sits at the pattern's base indent.
            if let Some(d) = delta
                && d != 0
                && count_leading_whitespace(new_line) == pattern_min
            {
                return shift_line(new_line, d, indent_char);
            }
            new_line.clone()
        })
        .collect()
}

fn trim_common_context(old_lines: &[String], new_lines: &[String]) -> Option<HunkVariant> {
    let mut start = 0;
    let (mut end_old, mut end_new) = (old_lines.len(), new_lines.len());
    while start < end_old && start < end_new && old_lines[start] == new_lines[start] {
        start += 1;
    }
    while end_old > start && end_new > start && old_lines[end_old - 1] == new_lines[end_new - 1] {
        end_old -= 1;
        end_new -= 1;
    }
    if start == 0 && end_old == old_lines.len() && end_new == new_lines.len() {
        return None;
    }
    let trimmed_old = old_lines[start..end_old].to_vec();
    let trimmed_new = new_lines[start..end_new].to_vec();
    if trimmed_old.is_empty() && trimmed_new.is_empty() {
        return None;
    }
    Some(HunkVariant {
        old_lines: trimmed_old,
        new_lines: trimmed_new,
        kind: HunkVariantKind::TrimCommon,
    })
}

fn shared_lines<'a>(old_lines: &'a [String], new_lines: &[String]) -> HashSet<&'a str> {
    let new_set: HashSet<&str> = new_lines.iter().map(String::as_str).collect();
    old_lines
        .iter()
        .map(String::as_str)
        .filter(|l| new_set.contains(l))
        .collect()
}

fn collapse_consecutive_shared_lines(
    old_lines: &[String],
    new_lines: &[String],
) -> Option<HunkVariant> {
    let shared = shared_lines(old_lines, new_lines);
    let collapse = |lines: &[String]| -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut i = 0;
        while i < lines.len() {
            let line = &lines[i];
            out.push(line.clone());
            let mut j = i + 1;
            while j < lines.len() && &lines[j] == line && shared.contains(line.as_str()) {
                j += 1;
            }
            i = j;
        }
        out
    };
    let collapsed_old = collapse(old_lines);
    let collapsed_new = collapse(new_lines);
    if collapsed_old.len() == old_lines.len() && collapsed_new.len() == new_lines.len() {
        return None;
    }
    Some(HunkVariant {
        old_lines: collapsed_old,
        new_lines: collapsed_new,
        kind: HunkVariantKind::DedupeShared,
    })
}

fn collapse_repeated_blocks(old_lines: &[String], new_lines: &[String]) -> Option<HunkVariant> {
    let shared = shared_lines(old_lines, new_lines);
    let collapse = |lines: &[String]| -> Vec<String> {
        let mut output = lines.to_vec();
        let mut i = 0;
        while i < output.len() {
            let mut collapsed = false;
            // Only blocks whose lines are all shared collapse; an unshared first line rules out
            // every size.
            if shared.contains(output[i].as_str()) {
                for size in (2..=(output.len() - i) / 2).rev() {
                    let same = (0..size).all(|idx| {
                        output[i + idx] == output[i + size + idx]
                            && shared.contains(output[i + idx].as_str())
                    });
                    if same {
                        output.drain(i + size..i + 2 * size);
                        collapsed = true;
                        break;
                    }
                }
            }
            if !collapsed {
                i += 1;
            }
        }
        output
    };
    let collapsed_old = collapse(old_lines);
    let collapsed_new = collapse(new_lines);
    if collapsed_old.len() == old_lines.len() && collapsed_new.len() == new_lines.len() {
        return None;
    }
    Some(HunkVariant {
        old_lines: collapsed_old,
        new_lines: collapsed_new,
        kind: HunkVariantKind::CollapseRepeated,
    })
}

fn reduce_to_single_line_change(old_lines: &[String], new_lines: &[String]) -> Option<HunkVariant> {
    if old_lines.len() != new_lines.len() || old_lines.is_empty() {
        return None;
    }
    let mut changed = old_lines
        .iter()
        .zip(new_lines)
        .enumerate()
        .filter(|(_, (o, n))| o != n)
        .map(|(i, _)| i);
    let index = changed.next()?;
    if changed.next().is_some() {
        return None;
    }
    Some(HunkVariant {
        old_lines: vec![old_lines[index].clone()],
        new_lines: vec![new_lines[index].clone()],
        kind: HunkVariantKind::SingleLine,
    })
}

fn build_fallback_variants(hunk: &DiffHunk) -> Vec<HunkVariant> {
    let trimmed = trim_common_context(&hunk.old_lines, &hunk.new_lines);
    let (base_old, base_new) = match &trimmed {
        Some(t) => (&t.old_lines, &t.new_lines),
        None => (&hunk.old_lines, &hunk.new_lines),
    };
    let deduped = collapse_consecutive_shared_lines(base_old, base_new);
    let collapsed = match &deduped {
        Some(d) => collapse_repeated_blocks(&d.old_lines, &d.new_lines),
        None => collapse_repeated_blocks(base_old, base_new),
    };
    let single_line = reduce_to_single_line_change(base_old, base_new);
    let mut seen = HashSet::new();
    [trimmed, deduped, collapsed, single_line]
        .into_iter()
        .flatten()
        .filter(|v| !(v.old_lines.is_empty() && v.new_lines.is_empty()))
        .filter(|v| seen.insert((v.old_lines.join("\n"), v.new_lines.join("\n"))))
        .collect()
}

fn filter_fallback_variants(
    variants: Vec<HunkVariant>,
    allow_aggressive: bool,
) -> Vec<HunkVariant> {
    if allow_aggressive {
        return variants;
    }
    variants
        .into_iter()
        .filter(|v| {
            v.kind != HunkVariantKind::CollapseRepeated && v.kind != HunkVariantKind::SingleLine
        })
        .collect()
}

/// The line matching `pattern_line` (trimmed) nearest after `context_index`, else before it.
fn find_context_relative_match(
    lines: &[String],
    pattern_line: &str,
    context_index: usize,
    prefer_second_forward_match: bool,
) -> Option<usize> {
    let trimmed = trim(pattern_line);
    let mut forward = (context_index + 1..lines.len()).filter(|&i| trim(&lines[i]) == trimmed);
    if let Some(first) = forward.next() {
        if prefer_second_forward_match && let Some(second) = forward.next() {
            return Some(second);
        }
        return Some(first);
    }
    (0..context_index)
        .rev()
        .find(|&i| trim(&lines[i]) == trimmed)
}

const AMBIGUITY_HINT_WINDOW: usize = 200;
const MATCH_PREVIEW_CONTEXT: usize = 2;
const MATCH_PREVIEW_MAX_LEN: usize = 80;

fn format_sequence_match_preview(lines: &[String], start_idx: usize) -> String {
    format_preview_window(
        lines,
        start_idx,
        MATCH_PREVIEW_CONTEXT,
        MATCH_PREVIEW_MAX_LEN,
    )
}

fn format_sequence_match_previews(
    lines: &[String],
    match_indices: Option<&[usize]>,
    match_count: Option<usize>,
) -> Option<String> {
    let indices = match_indices.filter(|i| !i.is_empty())?;
    let previews: Vec<String> = indices
        .iter()
        .map(|&i| format_sequence_match_preview(lines, i))
        .collect();
    let more = match match_count {
        Some(c) if c > indices.len() => format!(" (showing first {} of {c})", indices.len()),
        _ => String::new(),
    };
    Some(format!("{}{more}", previews.join("\n\n")))
}

fn choose_hinted_match(
    match_indices: Option<&[usize]>,
    hint_index: Option<usize>,
    window: usize,
) -> Option<usize> {
    let hint = hint_index?;
    let mut candidates = match_indices?
        .iter()
        .filter(|&&i| i.abs_diff(hint) <= window);
    let first = *candidates.next()?;
    candidates.next().is_none().then_some(first)
}

/// The hunk's 0-based line hint when it is at or after `current_index`.
fn get_hunk_hint_index(hunk: &DiffHunk, current_index: usize) -> Option<usize> {
    let hint = hunk.old_start_line?.saturating_sub(1);
    (hint >= current_index).then_some(hint)
}

fn pin_single(mut result: ContextLineResult) -> ContextLineResult {
    result.match_count = Some(1);
    result.match_indices = result.index.map(|i| vec![i]);
    result
}

fn ambiguous_context(result: ContextLineResult) -> ContextLineResult {
    ContextLineResult {
        index: None,
        ..result
    }
}

/// Outcome of an `outer inner` anchor search for contexts like `class Foo method`.
enum OuterInner {
    /// The outer anchor matched several lines.
    Ambiguous(ContextLineResult),
    /// The outer anchor matched nothing; carries its best confidence.
    OuterMissing(f64),
    InnerMissing,
    Found(ContextLineResult),
}

fn find_outer_inner(
    lines: &[String],
    outer: &str,
    inner: &str,
    start_from: usize,
    allow_fuzzy: bool,
) -> OuterInner {
    let outer_result = find_context_line(lines, outer, start_from, allow_fuzzy);
    if outer_result.is_ambiguous() {
        return OuterInner::Ambiguous(ambiguous_context(outer_result));
    }
    let Some(outer_index) = outer_result.index else {
        return OuterInner::OuterMissing(outer_result.confidence);
    };
    let inner_result = find_context_line(lines, inner, outer_index + 1, allow_fuzzy);
    if inner_result.index.is_some() {
        return OuterInner::Found(if inner_result.is_ambiguous() {
            pin_single(inner_result)
        } else {
            inner_result
        });
    }
    if inner_result.is_ambiguous() {
        return OuterInner::Found(ContextLineResult {
            match_count: Some(1),
            ..inner_result
        });
    }
    OuterInner::InnerMissing
}

/// Find hierarchical context: a simple line (`function foo`), newline-separated nested anchors
/// (`class Foo\nmethod`), or space-separated anchors (`class Foo method`, tried literally first).
fn find_hierarchical_context(
    lines: &[String],
    context: &str,
    start_from: usize,
    line_hint: Option<usize>,
    allow_fuzzy: bool,
) -> ContextLineResult {
    let hinted = |part: &str, current_start: usize| -> Option<ContextLineResult> {
        let hint_start = line_hint?.saturating_sub(1);
        if hint_start < current_start {
            return None;
        }
        let r = find_context_line(lines, part, hint_start, allow_fuzzy);
        r.index.is_some().then(|| pin_single(r))
    };

    if context.contains('\n') {
        let parts: Vec<&str> = context
            .split('\n')
            .map(trim)
            .filter(|p| !p.is_empty())
            .collect();
        let mut current_start = start_from;
        for (i, part) in parts.iter().enumerate() {
            let is_last = i == parts.len() - 1;
            let result = find_context_line(lines, part, current_start, allow_fuzzy);
            if result.is_ambiguous() {
                if is_last && let Some(r) = hinted(part, current_start) {
                    return r;
                }
                return ambiguous_context(result);
            }
            let Some(index) = result.index else {
                if is_last && let Some(r) = hinted(part, current_start) {
                    return r;
                }
                return ContextLineResult::miss(result.confidence);
            };
            if is_last {
                return result;
            }
            current_start = index + 1;
        }
        return ContextLineResult::miss(0.0);
    }

    let space_parts: Vec<&str> = split_js_space(context).collect();
    let has_signature_chars = context.contains(['(', ')', '{', '}', '[', ']']);
    let split_outer_inner = || {
        let (inner, outer) = space_parts.split_last().expect("at least two parts");
        (outer.join(" "), *inner)
    };

    // Try `outer inner` first when the context has three or more words.
    if !has_signature_chars && space_parts.len() > 2 {
        let (outer, inner) = split_outer_inner();
        match find_outer_inner(lines, &outer, inner, start_from, allow_fuzzy) {
            OuterInner::Ambiguous(r) | OuterInner::Found(r) => return r,
            OuterInner::OuterMissing(_) | OuterInner::InnerMissing => {}
        }
    }

    let result = find_context_line(lines, context, start_from, allow_fuzzy);
    // A line hint resolves an ambiguous or missing match.
    if (result.index.is_none() || result.is_ambiguous())
        && let Some(r) = hinted(context, 0)
    {
        return r;
    }
    if result.index.is_some() || result.is_ambiguous() {
        return result;
    }
    // Retry from the beginning.
    if start_from != 0 {
        let from_start = find_context_line(lines, context, 0, allow_fuzzy);
        if from_start.index.is_some() || from_start.is_ambiguous() {
            return from_start;
        }
    }
    // Space-separated hierarchical fallback: "class PatchTool constructor" -> find
    // "class PatchTool", then "constructor" after it.
    if !has_signature_chars && space_parts.len() > 1 {
        let (outer, inner) = split_outer_inner();
        match find_outer_inner(lines, &outer, inner, start_from, allow_fuzzy) {
            OuterInner::Ambiguous(r) | OuterInner::Found(r) => return r,
            OuterInner::OuterMissing(confidence) => return ContextLineResult::miss(confidence),
            OuterInner::InnerMissing => {}
        }
    }
    result
}

fn found_or_ambiguous(r: &SequenceSearchResult) -> bool {
    r.index.is_some() || r.is_ambiguous()
}

/// Sequence search preferring `current_index`, then the hint, then the whole file.
fn find_sequence_with_hint(
    lines: &[String],
    pattern: &[String],
    current_index: usize,
    hint_index: Option<usize>,
    eof: bool,
    allow_fuzzy: bool,
) -> SequenceSearchResult {
    let primary = seek_sequence(lines, pattern, current_index, eof, allow_fuzzy);
    let other_hint = hint_index.filter(|&h| h != current_index);
    if primary.is_ambiguous()
        && let Some(hint) = other_hint
    {
        let hinted = seek_sequence(lines, pattern, hint, eof, allow_fuzzy);
        if hinted.index.is_some() && hinted.match_count.unwrap_or(1) <= 1 {
            return hinted;
        }
        if hinted.is_ambiguous() {
            return hinted;
        }
    }
    if found_or_ambiguous(&primary) {
        return primary;
    }
    // The line hint biases the search only when needed.
    if let Some(hint) = other_hint {
        let hinted = seek_sequence(lines, pattern, hint, eof, allow_fuzzy);
        if found_or_ambiguous(&hinted) {
            return hinted;
        }
    }
    // Last resort: from the beginning (out-of-order hunks).
    if current_index != 0 {
        let from_start = seek_sequence(lines, pattern, 0, eof, allow_fuzzy);
        if found_or_ambiguous(&from_start) {
            return from_start;
        }
    }
    primary
}

fn is_unique(r: &SequenceSearchResult) -> bool {
    r.index.is_some() && r.match_count.unwrap_or(1) <= 1
}

/// When `@@` context fails, locate the hunk by its old lines (or a fallback variant) alone.
fn attempt_sequence_fallback(
    lines: &[String],
    hunk: &DiffHunk,
    current_index: usize,
    line_hint: Option<usize>,
    allow_fuzzy: bool,
    allow_aggressive: bool,
) -> Option<usize> {
    if hunk.old_lines.is_empty() {
        return None;
    }
    let hint = get_hunk_hint_index(hunk, current_index).or(line_hint);
    let result = find_sequence_with_hint(
        lines,
        &hunk.old_lines,
        current_index,
        hint,
        false,
        allow_fuzzy,
    );
    if let Some(index) = result.index.filter(|_| is_unique(&result)) {
        let next_index = index + 1;
        if next_index + hunk.old_lines.len() <= lines.len()
            && seek_sequence(lines, &hunk.old_lines, next_index, false, allow_fuzzy)
                .index
                .is_some()
        {
            return None;
        }
        return Some(index);
    }
    let variants = filter_fallback_variants(build_fallback_variants(hunk), allow_aggressive);
    variants
        .iter()
        .filter(|v| !v.old_lines.is_empty())
        .map(|v| {
            find_sequence_with_hint(lines, &v.old_lines, current_index, hint, false, allow_fuzzy)
        })
        .find(is_unique)
        .and_then(|r| r.index)
}

fn round_percent(confidence: f64) -> i64 {
    (confidence * 100.0).round() as i64
}

/// Apply a context-free hunk (only `-`/`+` lines) with character-level fuzzy matching.
fn apply_character_match(
    original_content: &str,
    path: &str,
    hunk: &DiffHunk,
    fuzzy_threshold: f64,
    allow_fuzzy: bool,
) -> Result<(String, Vec<String>), PatchError> {
    let old_text = hunk.old_lines.join("\n");
    let new_text = hunk.new_lines.join("\n");
    let content = normalize_to_lf(original_content);
    let old_norm = normalize_to_lf(&old_text);

    let mut outcome = find_match(&content, &old_norm, allow_fuzzy, fuzzy_threshold);
    if outcome.found.is_none() && allow_fuzzy {
        let relaxed = fuzzy_threshold.min(0.92);
        if relaxed < fuzzy_threshold {
            let relaxed_outcome = find_match(&content, &old_norm, allow_fuzzy, relaxed);
            if relaxed_outcome.found.is_some() {
                outcome = relaxed_outcome;
            }
        }
    }
    if let Some(n) = outcome.occurrences.filter(|&n| n > 1) {
        let previews = outcome
            .occurrence_previews
            .as_deref()
            .unwrap_or_default()
            .join("\n\n");
        let more = if n > 5 {
            format!(" (showing first 5 of {n})")
        } else {
            String::new()
        };
        return Err(PatchError::apply(format!(
            "Found {n} occurrences in {path}{more}:\n\n{previews}\n\nAdd more context lines to disambiguate."
        )));
    }
    if let Some(n) = outcome.fuzzy_matches.filter(|&n| n > 1) {
        return Err(PatchError::apply(format!(
            "Found {n} high-confidence matches in {path}. The text must be unique. Please provide more context to make it unique."
        )));
    }
    let Some(found) = &outcome.found else {
        if let Some(closest) = &outcome.closest {
            return Err(PatchError::apply(format!(
                "Could not find a close enough match in {path}. Closest match ({}% similar) at line {}.",
                round_percent(closest.confidence),
                closest.start_line
            )));
        }
        return Err(PatchError::apply(format!(
            "Failed to find expected lines in {path}:\n{old_text}"
        )));
    };
    // Adjust indentation to what was actually found.
    let adjusted = adjust_indentation(&old_norm, &found.actual_text, &new_text);
    let mut warnings = Vec::new();
    if outcome.dominant_fuzzy {
        warnings.push(format!(
            "Dominant fuzzy match selected in {path} near line {} ({}% similar).",
            found.start_line,
            round_percent(found.confidence)
        ));
    }
    let before = &content[..found.start_index];
    let after = &content[found.start_index + found.actual_text.len()..];
    Ok((format!("{before}{adjusted}{after}"), warnings))
}

fn apply_trailing_newline_policy(content: String, had_final_newline: bool) -> String {
    if had_final_newline {
        if content.ends_with('\n') {
            content
        } else {
            content + "\n"
        }
    } else {
        content.trim_end_matches('\n').to_owned()
    }
}

fn read_existing_patch_file(
    fs: &dyn FileSystem,
    absolute_path: &Path,
    path: &str,
) -> Result<String, PatchError> {
    fs.read(absolute_path).map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound {
            PatchError::apply(format!("File not found: {path}"))
        } else {
            PatchError::Io(sys::path_error("read", absolute_path, &e))
        }
    })
}

/// A prefix/substring match covers only part of the file lines; replacing whole lines would
/// drop text the model never saw. Allow it only when every discarded piece (normalized)
/// survives somewhere in the new lines.
fn assert_partial_match_preserves_discarded_text(
    path: &str,
    pattern: &[String],
    matched_lines: &[String],
    new_lines: &[String],
    match_start_index: usize,
) -> Result<(), PatchError> {
    let mut new_lines_norm: Option<String> = None;
    for (j, (line, pat)) in matched_lines.iter().zip(pattern).enumerate() {
        let line_norm = normalize_for_fuzzy(line);
        let pattern_norm = normalize_for_fuzzy(pat);
        if line_norm == pattern_norm {
            continue;
        }
        let Some(at) = line_norm.find(&pattern_norm) else {
            continue;
        };
        let discarded = [
            trim(&line_norm[..at]),
            trim(&line_norm[at + pattern_norm.len()..]),
        ];
        for part in discarded.into_iter().filter(|p| !p.is_empty()) {
            let norm = new_lines_norm.get_or_insert_with(|| {
                new_lines
                    .iter()
                    .map(|l| normalize_for_fuzzy(l))
                    .collect::<Vec<_>>()
                    .join("\n")
            });
            if !norm.contains(part) {
                let quoted = serde_json::to_string(part).unwrap_or_else(|_| format!("\"{part}\""));
                return Err(PatchError::apply(format!(
                    "Refusing partial-line match in {path} at line {}: the file line also contains {quoted}, which the replacement would silently drop. Provide the complete line in the hunk.",
                    match_start_index + j + 1
                )));
            }
        }
    }
    Ok(())
}

fn ambiguous_text_error(path: &str, lines: &[String], result: &SequenceSearchResult) -> PatchError {
    let previews =
        format_sequence_match_previews(lines, result.match_indices.as_deref(), result.match_count);
    let strategy_hint = result
        .strategy
        .map(|s| format!(" Matching strategy: {s}."))
        .unwrap_or_default();
    let preview_text = previews.map(|p| format!("\n\n{p}")).unwrap_or_default();
    PatchError::apply(format!(
        "Found {} matches for the text in {path}.{strategy_hint}{preview_text}\n\nAdd more surrounding context or additional @@ anchors to make it unique.",
        result.match_count.unwrap_or(0)
    ))
}

/// Compute the replacements that transform `original_lines` by `hunks`.
fn compute_replacements(
    original_lines: &[String],
    path: &str,
    hunks: &[DiffHunk],
    allow_fuzzy: bool,
) -> Result<(Vec<Replacement>, Vec<String>), PatchError> {
    let lines = original_lines;
    let mut replacements: Vec<Replacement> = Vec::new();
    let mut warnings = Vec::new();
    let mut line_index = 0;

    for hunk in hunks {
        let mut context_index = None;
        for hint in [hunk.old_start_line, hunk.new_start_line] {
            if hint == Some(0) {
                return Err(PatchError::apply(format!(
                    "Line hint 0 is out of range for {path} (line numbers start at 1)"
                )));
            }
        }
        let line_hint = hunk.old_start_line;
        let allow_aggressive =
            hunk.change_context.is_some() || line_hint.is_some() || hunk.is_end_of_file;
        let fallback_variants =
            filter_fallback_variants(build_fallback_variants(hunk), allow_aggressive);
        if let Some(hint) = line_hint
            && hunk.change_context.is_none()
            && !hunk.has_context_lines
        {
            line_index = (hint - 1).min(lines.len().saturating_sub(1));
        }

        if let Some(change_context) = &hunk.change_context {
            let result = find_hierarchical_context(
                lines,
                change_context,
                line_index,
                line_hint,
                allow_fuzzy,
            );
            context_index = result.index;
            match result.index.filter(|_| !result.is_ambiguous()) {
                None => {
                    let fallback = attempt_sequence_fallback(
                        lines,
                        hunk,
                        line_index,
                        line_hint,
                        allow_fuzzy,
                        allow_aggressive,
                    );
                    if let Some(f) = fallback {
                        line_index = f;
                    } else if result.is_ambiguous() {
                        let display = change_context.rsplit('\n').next().unwrap_or_default();
                        let previews = format_sequence_match_previews(
                            lines,
                            result.match_indices.as_deref(),
                            result.match_count,
                        );
                        let strategy_hint = result
                            .strategy
                            .map(|s| format!(" Matching strategy: {s}."))
                            .unwrap_or_default();
                        let preview_text = previews.map(|p| format!("\n\n{p}")).unwrap_or_default();
                        return Err(PatchError::apply(format!(
                            "Found {} matches for context '{display}' in {path}.{strategy_hint}{preview_text}\n\nAdd more surrounding context or additional @@ anchors to make it unique.",
                            result.match_count.unwrap_or(0)
                        )));
                    } else {
                        let display = change_context.replace('\n', " > ");
                        return Err(PatchError::apply(format!(
                            "Failed to find context '{display}' in {path}"
                        )));
                    }
                }
                Some(idx) => {
                    // When the first old line repeats the final @@ anchor, start at the anchor
                    // itself rather than after it.
                    let final_context =
                        trim(change_context.rsplit('\n').next().unwrap_or_default());
                    let is_hierarchical = change_context.contains('\n')
                        || split_js_space(trim(change_context)).count() > 2;
                    line_index = match hunk.old_lines.first() {
                        Some(first) if trim(first) == final_context || is_hierarchical => idx,
                        _ => idx + 1,
                    };
                }
            }
        }

        if hunk.old_lines.is_empty() {
            // Pure addition: @@ context position, then line hint, then end of file.
            let insertion_idx = if hunk.change_context.is_some() {
                line_index
            } else if let Some(hint) = hunk.old_start_line.or(hunk.new_start_line) {
                if hint > lines.len() + 1 {
                    return Err(PatchError::apply(format!(
                        "Line hint {hint} is out of range for insertion in {path} (file has {} lines)",
                        lines.len()
                    )));
                }
                hint - 1
            } else if lines.last().is_some_and(String::is_empty) {
                lines.len() - 1
            } else {
                lines.len()
            };
            replacements.push(Replacement {
                start_index: insertion_idx,
                old_len: 0,
                new_lines: hunk.new_lines.clone(),
            });
            continue;
        }

        let mut pattern = hunk.old_lines.clone();
        let match_hint = get_hunk_hint_index(hunk, line_index);
        let eof = hunk.is_end_of_file;
        let mut search =
            find_sequence_with_hint(lines, &pattern, line_index, match_hint, eof, allow_fuzzy);
        let mut new_slice = hunk.new_lines.clone();

        // Retry without a trailing empty line.
        if search.index.is_none() && pattern.last().is_some_and(String::is_empty) {
            pattern.pop();
            if new_slice.last().is_some_and(String::is_empty) {
                new_slice.pop();
            }
            search =
                find_sequence_with_hint(lines, &pattern, line_index, match_hint, eof, allow_fuzzy);
        }

        if search.index.is_none() || search.is_ambiguous() {
            for variant in fallback_variants.iter().filter(|v| !v.old_lines.is_empty()) {
                let r = find_sequence_with_hint(
                    lines,
                    &variant.old_lines,
                    line_index,
                    match_hint,
                    eof,
                    allow_fuzzy,
                );
                if is_unique(&r) {
                    pattern.clone_from(&variant.old_lines);
                    new_slice.clone_from(&variant.new_lines);
                    search = r;
                    break;
                }
            }
        }

        if search.index.is_none()
            && let Some(ci) = context_index
        {
            let single_line = fallback_variants
                .iter()
                .filter(|v| v.old_lines.len() == 1 && v.new_lines.len() == 1);
            for variant in single_line {
                let removed = &variant.old_lines[0];
                let has_shared_duplicate = hunk.new_lines.iter().any(|l| trim(l) == trim(removed));
                if let Some(adjacent) =
                    find_context_relative_match(lines, removed, ci, has_shared_duplicate)
                {
                    pattern.clone_from(&variant.old_lines);
                    new_slice.clone_from(&variant.new_lines);
                    search = SequenceSearchResult::at(adjacent, 0.95);
                    break;
                }
            }
        }

        if search.index.is_some()
            && let Some(ci) = context_index
            && pattern.len() == 1
        {
            let trimmed = trim(&pattern[0]);
            let occurrences = lines.iter().filter(|l| trim(l) == trimmed).count();
            if occurrences > 1 {
                let has_shared_duplicate = hunk.new_lines.iter().any(|l| trim(l) == trimmed);
                if let Some(m) =
                    find_context_relative_match(lines, &pattern[0], ci, has_shared_duplicate)
                {
                    search = SequenceSearchResult::at(m, search.confidence);
                }
            }
        }

        if search.is_ambiguous() {
            let hint_index = match_hint.or_else(|| line_hint.map(|h| h - 1));
            if let Some(h) = choose_hinted_match(
                search.match_indices.as_deref(),
                hint_index,
                AMBIGUITY_HINT_WINDOW,
            ) {
                search.index = Some(h);
                search.match_count = Some(1);
            }
        }

        let Some(found) = search.index else {
            if search.is_ambiguous() {
                return Err(ambiguous_text_error(path, lines, &search));
            }
            let old = hunk.old_lines.join("\n");
            let closest = find_closest_sequence_match(lines, &pattern, line_index, eof);
            if let Some(ci) = closest.index
                && closest.confidence > 0.0
            {
                return Err(PatchError::apply(format!(
                    "Failed to find expected lines in {path}:\n{old}\n\nClosest match ({}% similar) near line {}:\n{}",
                    round_percent(closest.confidence),
                    ci + 1,
                    format_sequence_match_preview(lines, ci)
                )));
            }
            return Err(PatchError::apply(format!(
                "Failed to find expected lines in {path}:\n{old}"
            )));
        };

        match search.strategy {
            Some(SequenceMatchStrategy::FuzzyDominant) => warnings.push(format!(
                "Dominant fuzzy match selected in {path} near line {} ({}% similar).",
                found + 1,
                round_percent(search.confidence)
            )),
            Some(
                s @ (SequenceMatchStrategy::CommentPrefix
                | SequenceMatchStrategy::Prefix
                | SequenceMatchStrategy::Substring
                | SequenceMatchStrategy::Fuzzy
                | SequenceMatchStrategy::Character),
            ) => warnings.push(format!(
                "Inexact match in {path} near line {}: matched via {s} strategy ({}% similar). Re-read the file if the result is not what you intended.",
                found + 1,
                round_percent(search.confidence)
            )),
            _ => {}
        }

        // Prefix/substring strategies can still be ambiguous.
        if search.is_ambiguous() {
            return Err(ambiguous_text_error(path, lines, &search));
        }

        // Simple diffs (no anchor, no context lines, no EOF marker, no hint) must be unique.
        if hunk.change_context.is_none() && !hunk.has_context_lines && !eof && line_hint.is_none() {
            let second = seek_sequence(lines, &pattern, found + 1, false, allow_fuzzy);
            if let Some(second) = second.index {
                return Err(PatchError::apply(format!(
                    "Found 2 occurrences in {path}:\n\n{}\n\n{}\n\nAdd more context lines to disambiguate.",
                    format_sequence_match_preview(lines, found),
                    format_sequence_match_preview(lines, second)
                )));
            }
        }

        let end = (found + pattern.len()).min(lines.len());
        let actual_matched = &lines[found.min(end)..end];

        // Pure-context hunks only advance the cursor for later hunks.
        if pattern == new_slice {
            line_index = found + pattern.len();
            continue;
        }

        if matches!(
            search.strategy,
            Some(
                SequenceMatchStrategy::Prefix
                    | SequenceMatchStrategy::Substring
                    | SequenceMatchStrategy::Character
            )
        ) {
            assert_partial_match_preserves_discarded_text(
                path,
                &pattern,
                actual_matched,
                &new_slice,
                found,
            )?;
        }

        let adjusted = adjust_lines_indentation(&pattern, actual_matched, &new_slice);
        replacements.push(Replacement {
            start_index: found,
            old_len: pattern.len(),
            new_lines: adjusted,
        });
        line_index = found + pattern.len();
    }

    replacements.sort_by_key(|r| r.start_index);
    for pair in replacements.windows(2) {
        let (prev, next) = (&pair[0], &pair[1]);
        if next.start_index < prev.start_index + prev.old_len {
            let range = |r: &Replacement| {
                if r.old_len == 0 {
                    format!("{} (insertion)", r.start_index + 1)
                } else {
                    format!("{}-{}", r.start_index + 1, r.start_index + r.old_len)
                }
            };
            return Err(PatchError::apply(format!(
                "Overlapping hunks detected in {path} at lines {} and {}. Split hunks or add more context to avoid overlap.",
                range(prev),
                range(next)
            )));
        }
    }
    Ok((replacements, warnings))
}

fn apply_replacements(lines: &[String], replacements: Vec<Replacement>) -> Vec<String> {
    let mut result = lines.to_vec();
    for r in replacements.into_iter().rev() {
        // Array.prototype.splice clamps both ends to the array (a character-level match can
        // land one past the last line).
        let start = r.start_index.min(result.len());
        let end = (r.start_index + r.old_len).min(result.len());
        result.splice(start..end, r.new_lines);
    }
    result
}

/// Apply diff hunks to LF content.
fn apply_hunks_to_content(
    original_content: &str,
    path: &str,
    hunks: &[DiffHunk],
    fuzzy_threshold: f64,
    allow_fuzzy: bool,
) -> Result<(String, Vec<String>), PatchError> {
    let had_final_newline = original_content.ends_with('\n');

    // A single context-free hunk without hints uses character-based matching.
    if let [hunk] = hunks
        && hunk.change_context.is_none()
        && !hunk.has_context_lines
        && !hunk.old_lines.is_empty()
        && hunk.old_start_line.is_none()
        && !hunk.is_end_of_file
    {
        let (content, warnings) =
            apply_character_match(original_content, path, hunk, fuzzy_threshold, allow_fuzzy)?;
        return Ok((
            apply_trailing_newline_policy(content, had_final_newline),
            warnings,
        ));
    }

    let mut original_lines: Vec<String> = original_content.split('\n').map(str::to_owned).collect();
    // Strip only the final newline's empty element; real blank lines stay.
    let stripped_trailing_empty =
        had_final_newline && original_lines.last().is_some_and(String::is_empty);
    if stripped_trailing_empty {
        original_lines.pop();
    }
    let (replacements, warnings) = compute_replacements(&original_lines, path, hunks, allow_fuzzy)?;
    let mut new_lines = apply_replacements(&original_lines, replacements);
    if stripped_trailing_empty {
        new_lines.push(String::new());
    }
    Ok((
        apply_trailing_newline_policy(new_lines.join("\n"), had_final_newline),
        warnings,
    ))
}

/// Resolves `path` against `cwd` and cleans it lexically.
pub fn resolve_to_cwd(path: &str, cwd: &Path) -> PathBuf {
    let p = Path::new(path);
    if p.is_absolute() {
        sys::clean(p)
    } else {
        sys::join(&[cwd, p])
    }
}

fn mkdir_parent(fs: &mut dyn FileSystem, path: &Path) -> Result<(), PatchError> {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() && parent != Path::new(".") => fs
            .mkdir(parent)
            .map_err(|e| PatchError::Io(sys::path_error("mkdir", parent, &e))),
        _ => Ok(()),
    }
}

fn io_error<'a>(op: &'static str, path: &'a Path) -> impl FnOnce(io::Error) -> PatchError + 'a {
    move |e| PatchError::Io(sys::path_error(op, path, &e))
}

/// Apply one file operation through `fs`.
pub fn apply_patch(
    input: &PatchInput,
    options: &ApplyPatchOptions,
    fs: &mut dyn FileSystem,
) -> Result<ApplyPatchResult, PatchError> {
    apply_input(input, options, fs, false)
}
pub(crate) fn apply_input(
    input: &PatchInput,
    options: &ApplyPatchOptions,
    fs: &mut dyn FileSystem,
    decoded: bool,
) -> Result<ApplyPatchResult, PatchError> {
    let resolve = |p: &str| resolve_to_cwd(p, &options.cwd);
    let absolute_path = resolve(&input.path);

    // An empty rename is no rename, as in the TS truthiness check.
    let dest_path = match input.rename.as_deref().filter(|r| !r.is_empty()) {
        Some(rename) => {
            let dest = resolve(rename);
            if dest == absolute_path {
                return Err(PatchError::apply("rename path is the same as source path"));
            }
            // Moves never overwrite: reject before anything is read or written.
            if fs.exists(&dest) {
                return Err(PatchError::apply(format!(
                    "Cannot rename {} to {rename}: destination already exists.",
                    input.path
                )));
            }
            Some(dest)
        }
        None => None,
    };

    match input.op {
        Operation::Create => {
            let Some(diff) = input.diff.as_deref().filter(|d| !d.is_empty()) else {
                return Err(PatchError::apply(
                    "Create operation requires diff (file content)",
                ));
            };
            if !options.allow_create_overwrite && fs.exists(&absolute_path) {
                return Err(PatchError::apply(format!(
                    "Cannot create {}: file already exists. Use *** Update File to modify it in place.",
                    input.path
                )));
            }
            let mut content = if decoded {
                diff.to_owned()
            } else {
                normalize_create_content(diff)
            };
            if !content.ends_with('\n') {
                content.push('\n');
            }
            if !options.dry_run {
                mkdir_parent(fs, &absolute_path)?;
                fs.write(&absolute_path, &content)
                    .map_err(io_error("write", &absolute_path))?;
            }
            Ok(ApplyPatchResult {
                change: FileChange {
                    op: Operation::Create,
                    path: absolute_path,
                    new_path: None,
                    old_content: None,
                    new_content: Some(content),
                },
                warnings: Vec::new(),
            })
        }
        Operation::Delete => {
            let old_content = read_existing_patch_file(fs, &absolute_path, &input.path)?;
            if !options.dry_run {
                fs.delete(&absolute_path)
                    .map_err(io_error("remove", &absolute_path))?;
            }
            Ok(ApplyPatchResult {
                change: FileChange {
                    op: Operation::Delete,
                    path: absolute_path,
                    new_path: None,
                    old_content: Some(old_content),
                    new_content: None,
                },
                warnings: Vec::new(),
            })
        }
        Operation::Update => {
            let Some(diff) = input.diff.as_deref().filter(|d| !d.is_empty()) else {
                return Err(PatchError::apply("Update operation requires diff (hunks)"));
            };
            let original_content = read_existing_patch_file(fs, &absolute_path, &input.path)?;
            let (has_bom, stripped) = strip_bom(&original_content);
            let line_ending = detect_eol(stripped);
            let normalized = normalize_to_lf(stripped);
            let hunks = parse_diff_hunks(diff)?;
            if hunks.is_empty() {
                return Err(PatchError::apply("Diff contains no hunks"));
            }
            let (new_content, warnings) = apply_hunks_to_content(
                &normalized,
                &input.path,
                &hunks,
                options.fuzzy_threshold,
                options.allow_fuzzy,
            )?;
            let bom = if has_bom { "\u{FEFF}" } else { "" };
            let final_content = format!("{bom}{}", restore_eol(&new_content, line_ending));
            if !options.dry_run {
                match &dest_path {
                    Some(dest) => {
                        mkdir_parent(fs, dest)?;
                        fs.write(dest, &final_content)
                            .map_err(io_error("write", dest))?;
                        fs.delete(&absolute_path)
                            .map_err(io_error("remove", &absolute_path))?;
                    }
                    None => fs
                        .write(&absolute_path, &final_content)
                        .map_err(io_error("write", &absolute_path))?,
                }
            }
            Ok(ApplyPatchResult {
                change: FileChange {
                    op: Operation::Update,
                    path: absolute_path,
                    new_path: dest_path,
                    old_content: Some(original_content),
                    new_content: Some(final_content),
                },
                warnings,
            })
        }
    }
}
