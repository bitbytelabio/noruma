//! Applies a parsed list of [`Edit`]s to a text body (port of omp hashline `apply.ts`).
//!
//! Pure: no I/O. Mis-set replacement range boundaries are repaired by a bounded candidate
//! search. Exact line equality, indentation, tree-sitter structure, and a narrow pure-closer
//! shape gate constrain candidates; tree-sitter validates the selected result.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;

use super::clipboard::{OnEmptyPaste, ResolveClipboardEditsOptions, resolve_clipboard_edits};
use super::messages::{
    BoundarySide, REPLACEMENT_INDENT_AUTO_SHIFT_WARNING, UNRESOLVED_BLOCK_INTERNAL,
    UNRESOLVED_CLIPBOARD_INTERNAL, after_insert_landing_shift_warning,
    after_insert_opener_escape_warning, ambiguous_boundary_echo_message,
    ambiguous_boundary_placement_message, block_insert_landing_shift_warning,
    boundary_variant_repair_warning, edit_broke_parse_warning, textual_boundary_echo_warning,
};
use super::syntax::{enclosing_boundaries, node_chain, parses_cleanly};
use super::types::{
    Anchor, ApplyResult, Clipboard, Cursor, DeleteEdit, Edit, HashlineError, HlResult, InsertEdit,
};

/// An edit the applier materializes: every clipboard and block edit has been lowered.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Applied {
    Insert(InsertEdit),
    Delete(DeleteEdit),
}

impl Applied {
    fn anchor(&self) -> Option<Anchor> {
        match self {
            Applied::Delete(d) => Some(d.anchor),
            Applied::Insert(i) => i.cursor.anchor(),
        }
    }

    fn with_index(&self, index: usize) -> Applied {
        match self {
            Applied::Insert(i) => Applied::Insert(InsertEdit { index, ..i.clone() }),
            Applied::Delete(d) => Applied::Delete(DeleteEdit { index, ..d.clone() }),
        }
    }

    fn insert(&self) -> Option<&InsertEdit> {
        match self {
            Applied::Insert(i) => Some(i),
            Applied::Delete(_) => None,
        }
    }

    fn is_delete_of(&self, line: usize) -> bool {
        matches!(self, Applied::Delete(d) if d.anchor.line == line)
    }
}

fn insert_text(edits: &[Applied], idx: usize) -> &str {
    edits[idx].insert().map_or("", |i| i.text.as_str())
}

/// `split("\n")` on a newline-terminated file yields a trailing `""` sentinel. It is
/// addressable for inserts but is not content; deleting it would only strip the final
/// newline, so deletes landing there are ignored.
fn trailing_phantom_line(file_lines: &[&str]) -> usize {
    if file_lines.len() > 1 && file_lines.last() == Some(&"") {
        file_lines.len()
    } else {
        0
    }
}

fn drop_trailing_phantom_deletes(edits: Vec<Applied>, file_lines: &[&str]) -> Vec<Applied> {
    let phantom = trailing_phantom_line(file_lines);
    if phantom == 0 {
        return edits;
    }
    edits
        .into_iter()
        .filter(|e| !e.is_delete_of(phantom))
        .collect()
}

/// Every anchored edit must point at an existing line.
fn validate_line_bounds(edits: &[Applied], file_lines: &[&str]) -> HlResult<()> {
    for e in edits {
        if let Some(a) = e.anchor()
            && (a.line < 1 || a.line > file_lines.len())
        {
            return Err(HashlineError::msg(format!(
                "Line {} does not exist (file has {} lines)",
                a.line,
                file_lines.len()
            )));
        }
    }
    Ok(())
}

fn insert_at_start<'a>(file_lines: &mut Vec<&'a str>, lines: Vec<&'a str>) {
    if lines.is_empty() {
        return;
    }
    if file_lines.len() == 1 && file_lines[0].is_empty() {
        file_lines.splice(0..1, lines);
        return;
    }
    file_lines.splice(0..0, lines);
}

fn insert_at_end<'a>(file_lines: &mut Vec<&'a str>, lines: Vec<&'a str>) -> Option<usize> {
    if lines.is_empty() {
        return None;
    }
    if file_lines.len() == 1 && file_lines[0].is_empty() {
        file_lines.splice(0..1, lines);
        return Some(1);
    }
    let at = if file_lines.last() == Some(&"") {
        file_lines.len() - 1
    } else {
        file_lines.len()
    };
    file_lines.splice(at..at, lines);
    Some(at + 1)
}

static STRUCTURAL_CLOSER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*[)\]}]+[;,]?\s*$").expect("fixed pattern compiles"));

/// A line that is nothing but closing delimiters: `}`, `)`, `];`, `})`, `},`.
pub fn is_structural_closer(line: &str) -> bool {
    STRUCTURAL_CLOSER_RE.is_match(line)
}

/// Grammar node kinds for attribute/decorator/annotation rows. Annotations on one item never
/// repeat verbatim on adjacent lines, so an exact adjacent copy is a boundary echo.
const ANNOTATION_NODE_KINDS: [&str; 6] = [
    "attribute_item",       // rust `#[...]`
    "inner_attribute_item", // rust `#![...]`
    "decorator",            // typescript/tsx/javascript/python
    "annotation",           // kotlin, java `@Foo(...)`
    "marker_annotation",    // java `@Override`
    "attribute_list",       // c# `[Fact]`
];

fn is_annotation_line(file_lines: &[&str], path: &str, line: usize) -> bool {
    node_chain(file_lines, path, line).iter().any(|n| {
        n.start_line == line
            && n.end_line == line
            && ANNOTATION_NODE_KINDS.contains(&n.kind.as_str())
    })
}

fn is_annotation_echo_run(
    file_lines: &[&str],
    path: Option<&str>,
    first: usize,
    last: usize,
) -> bool {
    let Some(path) = path else {
        return false;
    };
    (first..=last).all(|line| is_annotation_line(file_lines, path, line))
}

#[derive(Clone, Debug)]
struct ReplacementGroup {
    /// Positions of the payload inserts, in payload order.
    insert_indices: Vec<usize>,
    /// Positions of the range deletes, ascending by line.
    delete_indices: Vec<usize>,
    payload: Vec<String>,
    start_line: usize,
    end_line: usize,
}

impl ReplacementGroup {
    fn last_index(&self) -> usize {
        self.delete_indices.last().copied().unwrap_or_default()
    }
}

/// A run of `before_anchor` replacement inserts sharing one op line, followed by that op's
/// contiguous range deletes — the lowering of a `PUT N.=M:` hunk with a body.
fn find_replacement_group(edits: &[Applied], start: usize) -> Option<ReplacementGroup> {
    let Some(Applied::Insert(first)) = edits.get(start) else {
        return None;
    };
    let Cursor::BeforeAnchor(anchor) = first.cursor else {
        return None;
    };
    if !first.replacement {
        return None;
    }
    let line_num = first.line_num;
    let mut insert_indices = Vec::new();
    let mut payload = Vec::new();
    let mut i = start;
    while let Some(Applied::Insert(e)) = edits.get(i) {
        if !e.replacement || e.line_num != line_num || e.cursor != Cursor::BeforeAnchor(anchor) {
            break;
        }
        insert_indices.push(i);
        payload.push(e.text.clone());
        i += 1;
    }
    let mut delete_indices = Vec::new();
    let mut expected = anchor.line;
    while let Some(Applied::Delete(d)) = edits.get(i) {
        if d.line_num != line_num || d.anchor.line != expected {
            break;
        }
        delete_indices.push(i);
        expected += 1;
        i += 1;
    }
    if delete_indices.is_empty() {
        return None;
    }
    let end_line = anchor.line + delete_indices.len() - 1;
    Some(ReplacementGroup {
        insert_indices,
        delete_indices,
        payload,
        start_line: anchor.line,
        end_line,
    })
}

fn line_at<'a>(file_lines: &[&'a str], line: usize) -> &'a str {
    line.checked_sub(1)
        .and_then(|i| file_lines.get(i).copied())
        .unwrap_or("")
}

/// Restores a uniformly omitted base indent only when the payload would escape a surviving
/// `{` opener immediately above the replacement.
fn repair_replacement_indentation(edits: &mut [Applied], file_lines: &[&str]) -> Vec<String> {
    let mut repaired = false;
    let mut start = 0;
    while start < edits.len() {
        let Some(group) = find_replacement_group(edits, start) else {
            start += 1;
            continue;
        };
        start = group.last_index() + 1;
        if group.payload.len() != group.delete_indices.len() {
            continue;
        }
        let preceding = if group.start_line >= 2 {
            line_at(file_lines, group.start_line - 1)
        } else {
            ""
        };
        let source_first = line_at(file_lines, group.start_line);
        let payload_first = group.payload.first().map_or("", String::as_str);
        if !preceding.trim_end().ends_with('{')
            || !is_indent_deeper(leading_indent(source_first), leading_indent(preceding))
            || is_indent_deeper(leading_indent(payload_first), leading_indent(preceding))
        {
            continue;
        }
        let mut shift: Option<&str> = None;
        let mut matches = 0;
        let mut consistent = true;
        for (offset, payload) in group.payload.iter().enumerate() {
            let source = line_at(file_lines, group.start_line + offset);
            if source.trim().is_empty() || source.trim_start() != payload.trim_start() {
                continue;
            }
            let source_indent = leading_indent(source);
            let payload_indent = leading_indent(payload);
            if !source_indent.ends_with(payload_indent) {
                consistent = false;
                break;
            }
            let candidate = &source_indent[..source_indent.len() - payload_indent.len()];
            match shift {
                None => shift = Some(candidate),
                Some(s) if s != candidate => {
                    consistent = false;
                    break;
                }
                Some(_) => {}
            }
            matches += 1;
        }
        let Some(shift) = shift.filter(|s| !s.is_empty()) else {
            continue;
        };
        if !consistent || matches < 2 || matches * 2 <= group.payload.len() {
            continue;
        }
        let shift = shift.to_owned();
        for &idx in &group.insert_indices {
            if let Applied::Insert(e) = &mut edits[idx]
                && !e.text.trim().is_empty()
            {
                e.text = format!("{shift}{}", e.text);
            }
        }
        repaired = true;
    }
    if repaired {
        vec![REPLACEMENT_INDENT_AUTO_SHIFT_WARNING.to_owned()]
    } else {
        Vec::new()
    }
}

fn has_non_whitespace(text: &str) -> bool {
    text.bytes()
        .any(|b| !matches!(b, b'\t' | b'\n' | 0x0B | 0x0C | b'\r' | b' '))
}

fn count_duplicate_leading_boundary_lines(group: &ReplacementGroup, file_lines: &[&str]) -> usize {
    let payload = &group.payload;
    let max = payload.len().min(group.start_line - 1);
    for count in (1..=max).rev() {
        let mut has_content = false;
        let matches = (0..count).all(|offset| {
            let line = &payload[offset];
            let same =
                file_lines.get(group.start_line - 1 - count + offset) == Some(&line.as_str());
            has_content |= same && has_non_whitespace(line);
            same
        });
        if matches && has_content {
            return count;
        }
    }
    0
}

fn count_duplicate_trailing_boundary_lines(group: &ReplacementGroup, file_lines: &[&str]) -> usize {
    let payload = &group.payload;
    let max = payload
        .len()
        .min(file_lines.len().saturating_sub(group.end_line));
    for count in (1..=max).rev() {
        let mut has_content = false;
        let matches = (0..count).all(|offset| {
            let line = &payload[payload.len() - count + offset];
            let same = file_lines.get(group.end_line + offset) == Some(&line.as_str());
            has_content |= same && has_non_whitespace(line);
            same
        });
        if matches && has_content {
            return count;
        }
    }
    0
}

#[derive(Clone, Copy, Debug)]
struct TextualBoundaryAmbiguity {
    start_line: usize,
    end_line: usize,
    side: BoundarySide,
    count: usize,
}

struct TextualBoundaryNormalization {
    edits: Vec<Applied>,
    warnings: Vec<String>,
    ambiguities: Vec<TextualBoundaryAmbiguity>,
}

fn replacement_inserts(group: &ReplacementGroup, edits: &[Applied]) -> Vec<InsertEdit> {
    group
        .insert_indices
        .iter()
        .filter_map(|&i| edits[i].insert().cloned())
        .collect()
}

fn replacement_deletes(group: &ReplacementGroup, edits: &[Applied]) -> Vec<DeleteEdit> {
    group
        .delete_indices
        .iter()
        .filter_map(|&i| match &edits[i] {
            Applied::Delete(d) => Some(d.clone()),
            Applied::Insert(_) => None,
        })
        .collect()
}

/// Normalizes exact boundary echoes. Two-sided echoes drop when what remains is one payload
/// row per range line; one-sided echoes drop when the rest still covers the range (on
/// single-line ranges only for annotation rows). An under-filled one-sided echo is recorded
/// as ambiguous so the syntax-probe search gets the first chance to resolve it.
fn normalize_textual_boundary_echoes(
    edits: &[Applied],
    file_lines: &[&str],
    path: Option<&str>,
) -> TextualBoundaryNormalization {
    let mut out = Vec::with_capacity(edits.len());
    let mut warnings = Vec::new();
    let mut ambiguities = Vec::new();
    let mut i = 0;
    while i < edits.len() {
        let Some(group) = find_replacement_group(edits, i) else {
            out.push(edits[i].with_index(i));
            i += 1;
            continue;
        };
        let leading = count_duplicate_leading_boundary_lines(&group, file_lines);
        let trailing = count_duplicate_trailing_boundary_lines(&group, file_lines);
        let range_len = group.delete_indices.len();
        let payload_len = group.payload.len();
        let (mut drop_leading, mut drop_trailing) = (0, 0);
        if leading > 0 && trailing > 0 {
            if payload_len == leading + trailing + range_len {
                drop_leading = leading;
                drop_trailing = trailing;
            }
        } else if leading > 0
            && (range_len > 1
                || is_annotation_echo_run(
                    file_lines,
                    path,
                    group.start_line - leading,
                    group.start_line - 1,
                ))
        {
            if payload_len - leading >= range_len {
                drop_leading = leading;
            } else {
                ambiguities.push(TextualBoundaryAmbiguity {
                    start_line: group.start_line,
                    end_line: group.end_line,
                    side: BoundarySide::Leading,
                    count: leading,
                });
            }
        } else if trailing > 0
            && (range_len > 1
                || is_annotation_echo_run(
                    file_lines,
                    path,
                    group.end_line + 1,
                    group.end_line + trailing,
                ))
        {
            if payload_len - trailing >= range_len {
                drop_trailing = trailing;
            } else {
                ambiguities.push(TextualBoundaryAmbiguity {
                    start_line: group.start_line,
                    end_line: group.end_line,
                    side: BoundarySide::Trailing,
                    count: trailing,
                });
            }
        }
        if drop_leading > 0 || drop_trailing > 0 {
            let inserts = replacement_inserts(&group, edits);
            let kept = inserts.len() - drop_trailing;
            out.extend(
                inserts
                    .into_iter()
                    .take(kept)
                    .skip(drop_leading)
                    .map(Applied::Insert),
            );
            out.extend(
                replacement_deletes(&group, edits)
                    .into_iter()
                    .map(Applied::Delete),
            );
            warnings.push(textual_boundary_echo_warning(
                group.start_line,
                drop_leading,
                drop_trailing,
            ));
        } else {
            for &idx in group.insert_indices.iter().chain(&group.delete_indices) {
                out.push(edits[idx].with_index(idx));
            }
        }
        i = group.last_index() + 1;
    }
    TextualBoundaryNormalization {
        edits: out,
        warnings,
        ambiguities,
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct KeepPlan {
    before_line: Option<usize>,
    after_line: Option<usize>,
    kept: usize,
}

#[derive(Clone, Debug)]
struct GroupVariant {
    edits: Vec<Applied>,
    /// Original boundary rows retained from the selected range.
    kept: usize,
    /// Exact payload echoes removed from outside the selected range.
    dropped: usize,
}

const INDENT_TAB_WIDTH: usize = 4;

fn indent_columns(line: &str) -> usize {
    let mut column = 0;
    for b in line.bytes() {
        match b {
            b' ' => column += 1,
            b'\t' => column += INDENT_TAB_WIDTH - (column % INDENT_TAB_WIDTH),
            _ => break,
        }
    }
    column
}

/// Nearest line with content from 0-based `start`, walking by `step`.
fn nearest_content_line<'a>(file_lines: &[&'a str], start: isize, step: isize) -> Option<&'a str> {
    let mut index = start;
    while let Ok(i) = usize::try_from(index) {
        let line = *file_lines.get(i)?;
        if has_non_whitespace(line) {
            return Some(line);
        }
        index += step;
    }
    None
}

fn payload_edge(payload: &[String], leading: bool) -> Option<&str> {
    let mut iter: Box<dyn Iterator<Item = &String>> = if leading {
        Box::new(payload.iter())
    } else {
        Box::new(payload.iter().rev())
    };
    iter.find(|l| has_non_whitespace(l)).map(String::as_str)
}

fn is_source_line_deleted(edits: &[Applied], line: usize) -> bool {
    edits.iter().any(|e| e.is_delete_of(line))
}

/// Ignores a deleted trailing row only when the identical next source row survives every
/// hunk; the preceding deleted row then becomes the effective range edge.
fn effective_trailing_boundary(
    group: &ReplacementGroup,
    edits: &[Applied],
    file_lines: &[&str],
) -> usize {
    let mut line = group.end_line;
    let mut survivor = group.end_line + 1;
    while line > group.start_line
        && survivor <= file_lines.len()
        && !is_source_line_deleted(edits, survivor)
        && file_lines[line - 1] == file_lines[survivor - 1]
    {
        line -= 1;
        survivor += 1;
    }
    line
}

/// Whether deleting one source row from an otherwise valid file breaks it.
fn is_syntax_essential_row(
    file_lines: &[&str],
    path: &str,
    line: usize,
    baseline_parses: bool,
) -> bool {
    if !baseline_parses {
        return true;
    }
    let without: Vec<&str> = file_lines
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != line - 1)
        .map(|(_, l)| *l)
        .collect();
    !parses_cleanly(Some(path), &without.join("\n"))
}

#[derive(Clone, Copy, Debug)]
struct EdgeEvidence {
    first: bool,
    last: bool,
    leading_structure: bool,
}

fn edge_evidence(
    file_lines: &[&str],
    path: &str,
    group: &ReplacementGroup,
    trailing_line: usize,
    baseline_parses: bool,
) -> EdgeEvidence {
    if !baseline_parses {
        return EdgeEvidence {
            first: true,
            last: true,
            leading_structure: false,
        };
    }
    let first = is_syntax_essential_row(file_lines, path, group.start_line, true);
    let last = if trailing_line == group.start_line {
        first
    } else {
        is_syntax_essential_row(file_lines, path, trailing_line, true)
    };
    let inner_start = group.start_line + 1;
    let leading_structure = inner_start <= trailing_line
        && enclosing_boundaries(file_lines, path, inner_start, trailing_line)
            .contains(&group.start_line);
    EdgeEvidence {
        first,
        last,
        leading_structure,
    }
}

/// Retention is limited to the selected range's first and effective-last rows, and needs
/// syntax plus structure or indentation evidence.
fn build_keep_plans(
    group: &ReplacementGroup,
    trailing_line: usize,
    payload: &[String],
    file_lines: &[&str],
    evidence: EdgeEvidence,
    path: &str,
    baseline_parses: bool,
) -> (Vec<KeepPlan>, bool) {
    let mut plans = vec![KeepPlan::default()];
    let (Some(leading_payload), Some(trailing_payload)) =
        (payload_edge(payload, true), payload_edge(payload, false))
    else {
        return (plans, false);
    };
    let first = line_at(file_lines, group.start_line);
    let last = line_at(file_lines, trailing_line);
    let leading_indent_cols = indent_columns(leading_payload);
    let trailing_indent = indent_columns(trailing_payload);
    let first_indent = indent_columns(first);
    let last_indent = indent_columns(last);
    let start = group.start_line as isize;
    let mut ambiguous = false;

    if group.start_line == trailing_line {
        let previous = nearest_content_line(file_lines, start - 2, -1);
        let fits_before = previous.is_none_or(|p| indent_columns(p) == trailing_indent);
        if evidence.first && fits_before && trailing_indent > first_indent {
            plans.push(KeepPlan {
                after_line: Some(group.start_line),
                kept: 1,
                ..KeepPlan::default()
            });
        } else if baseline_parses && evidence.first && trailing_indent == first_indent {
            ambiguous = true;
        }
        return (plans, ambiguous);
    }

    let next = nearest_content_line(file_lines, start, 1);
    let previous = nearest_content_line(file_lines, trailing_line as isize - 2, -1);
    let before_first = nearest_content_line(file_lines, start - 2, -1);
    let selected_leading_boundary =
        enclosing_boundaries(file_lines, path, group.start_line + 1, group.end_line)
            .contains(&group.start_line);
    let selected_structural_edge = is_structural_closer(first.trim())
        && first_indent == leading_indent_cols
        && first_indent == indent_columns(line_at(file_lines, group.end_line));
    let underfilled_effective_edge =
        trailing_line < group.end_line && payload.len() < group.end_line - group.start_line + 1;
    let keeps_leading = evidence.first
        && (evidence.leading_structure
            || selected_leading_boundary
            || selected_structural_edge
            || underfilled_effective_edge)
        && match next {
            Some(n) if !selected_structural_edge => indent_columns(n) == leading_indent_cols,
            _ => leading_indent_cols >= first_indent,
        };
    let keeps_trailing = (evidence.last || underfilled_effective_edge)
        && !keeps_leading
        && trailing_indent > last_indent
        && previous.is_none_or(|p| indent_columns(p) == trailing_indent);
    if keeps_leading {
        plans.push(KeepPlan {
            before_line: Some(group.start_line),
            kept: 1,
            ..KeepPlan::default()
        });
    }
    if keeps_trailing {
        plans.push(KeepPlan {
            after_line: Some(trailing_line),
            kept: 1,
            ..KeepPlan::default()
        });
    }
    // Retaining both edges can silently resurrect an intentionally removed wrapper or
    // signature; parsing cannot tell that from omission.
    if baseline_parses
        && evidence.first
        && before_first.is_some_and(|b| first_indent < indent_columns(b))
        && leading_indent_cols > first_indent
    {
        ambiguous = true;
    }
    (plans, ambiguous)
}

fn compare_group_variant(a: &GroupVariant, b: &GroupVariant) -> Ordering {
    a.kept.cmp(&b.kept).then(a.dropped.cmp(&b.dropped))
}

/// Enumerates repair hypotheses for one replacement group.
fn build_group_variants(
    group: &ReplacementGroup,
    edits: &[Applied],
    file_lines: &[&str],
    path: &str,
    baseline_parses: bool,
) -> (Vec<GroupVariant>, bool) {
    let inserts = replacement_inserts(group, edits);
    let deletes = replacement_deletes(group, edits);
    let trailing_line = effective_trailing_boundary(group, edits, file_lines);
    let evidence = edge_evidence(file_lines, path, group, trailing_line, baseline_parses);
    let drop_j = count_duplicate_leading_boundary_lines(group, file_lines);
    let drop_k = count_duplicate_trailing_boundary_lines(group, file_lines);
    let leading_drops: &[usize] = if drop_j > 0 { &[0, drop_j] } else { &[0] };
    let trailing_drops: &[usize] = if drop_k > 0 { &[0, drop_k] } else { &[0] };
    let mut variants = Vec::new();
    let mut ambiguous = false;
    for &leading_drop in leading_drops {
        for &trailing_drop in trailing_drops {
            let dropped = leading_drop + trailing_drop;
            if dropped >= inserts.len() {
                continue;
            }
            let payload = &group.payload[leading_drop..group.payload.len() - trailing_drop];
            let (plans, amb) = build_keep_plans(
                group,
                trailing_line,
                payload,
                file_lines,
                evidence,
                path,
                baseline_parses,
            );
            ambiguous |= amb;
            for keep in plans {
                if keep.kept == 0 && dropped == 0 {
                    continue;
                }
                if keep.kept > 0 && deletes.len() > 1 && payload.len() > deletes.len() {
                    continue;
                }
                variants.push(GroupVariant {
                    kept: keep.kept,
                    dropped,
                    edits: apply_group_variant(
                        &inserts,
                        &deletes,
                        keep,
                        leading_drop,
                        trailing_drop,
                        file_lines.len(),
                    ),
                });
            }
        }
    }
    variants.sort_by(compare_group_variant);
    (variants, ambiguous)
}

fn apply_group_variant(
    inserts: &[InsertEdit],
    deletes: &[DeleteEdit],
    keep: KeepPlan,
    drop_leading: usize,
    drop_trailing: usize,
    file_line_count: usize,
) -> Vec<Applied> {
    let retained = &inserts[drop_leading..inserts.len() - drop_trailing];
    let cursor = keep.before_line.map(|b| {
        if b >= file_line_count {
            Cursor::Eof
        } else {
            Cursor::BeforeAnchor(Anchor { line: b + 1 })
        }
    });
    let mut out: Vec<Applied> = retained
        .iter()
        .map(|e| {
            Applied::Insert(InsertEdit {
                cursor: cursor.unwrap_or(e.cursor),
                ..e.clone()
            })
        })
        .collect();
    out.extend(
        deletes
            .iter()
            .filter(|d| {
                Some(d.anchor.line) != keep.before_line && Some(d.anchor.line) != keep.after_line
            })
            .cloned()
            .map(Applied::Delete),
    );
    out
}

/// One choice per broken group (`None` keeps the group as authored).
#[derive(Clone, Debug)]
struct BoundaryCombo {
    variants: Vec<Option<usize>>,
    touched: usize,
    kept: usize,
    dropped: usize,
}

/// Combinatorial cap after each group joins the candidate beam.
const MAX_BOUNDARY_COMBOS: usize = 512;

fn compare_boundary_combo(a: &BoundaryCombo, b: &BoundaryCombo) -> Ordering {
    a.touched
        .cmp(&b.touched)
        .then(a.kept.cmp(&b.kept))
        .then(a.dropped.cmp(&b.dropped))
}

type Groups = Vec<(ReplacementGroup, Vec<GroupVariant>)>;

/// Searches boundary hypotheses across the whole patch. Parsing is the semantic filter;
/// the deterministic cost prefers fewer touched groups, retained rows, then echo drops.
/// Distinct texts tied at the minimum cost are not guessed.
fn repair_boundary_variants(
    edits: &[Applied],
    file_lines: &[&str],
    path: Option<&str>,
    baseline_parses: bool,
) -> HlResult<Option<(Vec<Applied>, Vec<String>)>> {
    let Some(path) = path else {
        return Ok(None);
    };
    let mut groups: Groups = Vec::new();
    let mut ambiguous_group: Option<(usize, usize)> = None;
    let mut i = 0;
    while i < edits.len() {
        let Some(group) = find_replacement_group(edits, i) else {
            i += 1;
            continue;
        };
        let (variants, ambiguous) =
            build_group_variants(&group, edits, file_lines, path, baseline_parses);
        if ambiguous && ambiguous_group.is_none() {
            ambiguous_group = Some((group.start_line, group.end_line));
        }
        i = group.last_index() + 1;
        if !variants.is_empty() {
            groups.push((group, variants));
        }
    }
    let ambiguity = |g: Option<(usize, usize)>| -> HlResult<Option<(Vec<Applied>, Vec<String>)>> {
        match g {
            Some((s, e)) => Err(HashlineError::msg(ambiguous_boundary_placement_message(
                s, e,
            ))),
            None => Ok(None),
        }
    };
    if groups.is_empty() {
        return ambiguity(ambiguous_group);
    }

    let mut combos = vec![BoundaryCombo {
        variants: Vec::new(),
        touched: 0,
        kept: 0,
        dropped: 0,
    }];
    for (_, variants) in &groups {
        let mut next = Vec::with_capacity(combos.len() * (variants.len() + 1));
        for combo in &combos {
            let mut unchanged = combo.clone();
            unchanged.variants.push(None);
            next.push(unchanged);
            for (vi, v) in variants.iter().enumerate() {
                let mut chosen = combo.variants.clone();
                chosen.push(Some(vi));
                next.push(BoundaryCombo {
                    variants: chosen,
                    touched: combo.touched + 1,
                    kept: combo.kept + v.kept,
                    dropped: combo.dropped + v.dropped,
                });
            }
        }
        next.sort_by(compare_boundary_combo);
        next.truncate(MAX_BOUNDARY_COMBOS);
        combos = next;
    }

    let indexed: Vec<Applied> = edits
        .iter()
        .enumerate()
        .map(|(i, e)| e.with_index(i))
        .collect();
    let authored = materialize_edits(file_lines, &indexed).text;
    let mut candidates: Vec<&BoundaryCombo> = combos.iter().filter(|c| c.touched > 0).collect();
    candidates.sort_by(|a, b| compare_boundary_combo(a, b));

    let mut best: Option<(&BoundaryCombo, String)> = None;
    for combo in candidates {
        if let Some((b, _)) = &best
            && compare_boundary_combo(combo, b) == Ordering::Greater
        {
            break;
        }
        let candidate = splice_boundary_combo(edits, &groups, combo);
        let text = materialize_edits(file_lines, &candidate).text;
        if text == authored || !parses_cleanly(Some(path), &text) {
            continue;
        }
        match &best {
            None => best = Some((combo, text)),
            Some((_, best_text)) if text != *best_text => return ambiguity(ambiguous_group),
            Some(_) => {}
        }
    }
    let Some((best, _)) = best else {
        return ambiguity(ambiguous_group);
    };
    let warnings = groups
        .iter()
        .zip(&best.variants)
        .filter_map(|((group, variants), choice)| {
            choice.map(|vi| {
                boundary_variant_repair_warning(
                    group.start_line,
                    variants[vi].kept,
                    variants[vi].dropped,
                )
            })
        })
        .collect();
    Ok(Some((
        splice_boundary_combo(edits, &groups, best),
        warnings,
    )))
}

/// Replaces each group's authored edits with its combo variant. Groups are keyed by their
/// first insert index, since groups are rebuilt on every scan.
fn splice_boundary_combo(
    edits: &[Applied],
    groups: &Groups,
    combo: &BoundaryCombo,
) -> Vec<Applied> {
    let chosen: HashMap<usize, &GroupVariant> = groups
        .iter()
        .zip(&combo.variants)
        .filter_map(|((group, variants), choice)| {
            choice.map(|vi| (group.insert_indices[0], &variants[vi]))
        })
        .collect();
    let mut out = Vec::with_capacity(edits.len());
    let mut i = 0;
    while i < edits.len() {
        let Some(group) = find_replacement_group(edits, i) else {
            out.push(edits[i].with_index(i));
            i += 1;
            continue;
        };
        match chosen.get(&group.insert_indices[0]) {
            Some(v) => out.extend(v.edits.iter().cloned()),
            None => {
                for &idx in group.insert_indices.iter().chain(&group.delete_indices) {
                    out.push(edits[idx].with_index(idx));
                }
            }
        }
        i = group.last_index() + 1;
    }
    out
}

// After-insert landing correction: the body rows of a `PUT >N:` hunk carry a depth claim.
// Outward (any after-insert): a body shallower than line N slides forward across the
// structural closers below it. Inward (block-lowered only): a body deeper than the block's
// closer slides back inside the block. Both cross only pure closers, stop at the claimed
// depth, never cross a line another hunk targets, and warn.

/// Leading run of tabs and spaces.
fn leading_indent(line: &str) -> &str {
    let end = line
        .bytes()
        .take_while(|&b| b == b'\t' || b == b' ')
        .count();
    &line[..end]
}

/// `deeper` strictly extends `shallower` (same indent style, more depth).
fn is_indent_deeper(deeper: &str, shallower: &str) -> bool {
    deeper.len() > shallower.len() && deeper.starts_with(shallower)
}

#[derive(Clone, Debug)]
struct AfterInsertGroup {
    anchor: usize,
    members: Vec<usize>,
    block_start: Option<usize>,
}

/// Depth claimed by an after-insert body: the shallowest indentation of its non-blank rows;
/// `None` for an all-blank or all-closer body or mixed indentation styles.
fn body_target_indent<'a>(rows: &[&'a str]) -> Option<&'a str> {
    let non_blank: Vec<&str> = rows
        .iter()
        .copied()
        .filter(|r| has_non_whitespace(r))
        .collect();
    if non_blank.is_empty() || non_blank.iter().all(|r| is_structural_closer(r)) {
        return None;
    }
    let mut target = leading_indent(non_blank[0]);
    for row in &non_blank {
        let indent = leading_indent(row);
        if indent.starts_with(target) {
            continue;
        }
        if target.starts_with(indent) {
            target = indent;
        } else {
            return None;
        }
    }
    Some(target)
}

fn resolve_shifted_landing(
    group: &AfterInsertGroup,
    target: &str,
    file_lines: &[&str],
    targeted: &HashSet<usize>,
) -> Option<(usize, usize)> {
    let anchor_text = *file_lines.get(group.anchor.checked_sub(1)?)?;
    if !has_non_whitespace(anchor_text) || !is_indent_deeper(leading_indent(anchor_text), target) {
        return None;
    }
    let mut landing = group.anchor;
    let mut crossed = 0;
    for line in group.anchor + 1..=file_lines.len() {
        let text = file_lines[line - 1];
        if !has_non_whitespace(text) {
            continue;
        }
        if !is_structural_closer(text) {
            break;
        }
        let indent = leading_indent(text);
        if !indent.starts_with(target) {
            break;
        }
        if targeted.contains(&line) {
            return None;
        }
        landing = line;
        crossed += 1;
        if indent.len() == target.len() {
            break;
        }
    }
    (landing != group.anchor).then_some((landing, crossed))
}

/// The body tiles into leading single-line nodes followed by one multi-line construct
/// reaching its last content row — a self-contained item that can move past a block.
fn body_is_relocatable_construct(rows: &[&str], path: &str) -> bool {
    let mut last = rows.len();
    while last > 0 && !has_non_whitespace(rows[last - 1]) {
        last -= 1;
    }
    if last == 0 {
        return false;
    }
    let mut line = 1;
    while line <= last {
        if !has_non_whitespace(rows[line - 1]) {
            line += 1;
            continue;
        }
        let end = node_chain(rows, path, line)
            .iter()
            .filter(|s| s.start_line == line)
            .map(|s| s.end_line)
            .max()
            .unwrap_or(0);
        if end == 0 {
            return false;
        }
        if end >= last {
            return end > line;
        }
        line = end + 1;
    }
    false
}

fn resolve_inward_landing(
    group: &AfterInsertGroup,
    target: &str,
    block_start: usize,
    file_lines: &[&str],
    targeted: &HashSet<usize>,
) -> Option<usize> {
    let anchor_text = *file_lines.get(group.anchor.checked_sub(1)?)?;
    if !has_non_whitespace(anchor_text)
        || !is_structural_closer(anchor_text)
        || !is_indent_deeper(target, leading_indent(anchor_text))
    {
        return None;
    }
    let mut landing = group.anchor;
    let mut line = group.anchor;
    while line > block_start {
        let text = line_at(file_lines, line);
        if !has_non_whitespace(text) {
            landing = line - 1;
            line -= 1;
            continue;
        }
        if !is_structural_closer(text) || !is_indent_deeper(target, leading_indent(text)) {
            break;
        }
        if line != group.anchor && targeted.contains(&line) {
            return None;
        }
        landing = line - 1;
        line -= 1;
    }
    (landing != group.anchor).then_some(landing)
}

fn retarget(edits: &mut [Applied], members: &[usize], line: usize) {
    for &idx in members {
        if let Applied::Insert(e) = &mut edits[idx] {
            e.cursor = Cursor::AfterAnchor(Anchor { line });
        }
    }
}

/// Slides mis-anchored after-insert hunks to the depth their body indentation claims.
fn repair_after_insert_landings(
    edits: Vec<Applied>,
    file_lines: &[&str],
    path: Option<&str>,
) -> (Vec<Applied>, Vec<String>) {
    let mut groups: Vec<AfterInsertGroup> = Vec::new();
    let mut keys: HashMap<(usize, usize), usize> = HashMap::new();
    for (idx, e) in edits.iter().enumerate() {
        let Applied::Insert(ins) = e else { continue };
        let Cursor::AfterAnchor(anchor) = ins.cursor else {
            continue;
        };
        if ins.replacement {
            continue;
        }
        match keys.get(&(anchor.line, ins.line_num)) {
            Some(&g) => groups[g].members.push(idx),
            None => {
                keys.insert((anchor.line, ins.line_num), groups.len());
                groups.push(AfterInsertGroup {
                    anchor: anchor.line,
                    members: vec![idx],
                    block_start: ins.block_start,
                });
            }
        }
    }
    if groups.is_empty() {
        return (edits, Vec::new());
    }
    let targeted: HashSet<usize> = edits
        .iter()
        .filter_map(Applied::anchor)
        .map(|a| a.line)
        .collect();

    let mut out: Option<Vec<Applied>> = None;
    let mut warnings = Vec::new();
    for group in &groups {
        let rows: Vec<&str> = group
            .members
            .iter()
            .map(|&i| insert_text(&edits, i))
            .collect();
        let Some(target) = body_target_indent(&rows) else {
            continue;
        };
        if let Some((line, crossed)) = resolve_shifted_landing(group, target, file_lines, &targeted)
        {
            retarget(
                out.get_or_insert_with(|| edits.clone()),
                &group.members,
                line,
            );
            warnings.push(after_insert_landing_shift_warning(
                group.anchor,
                line,
                crossed,
            ));
            continue;
        }
        let Some(block_start) = group.block_start else {
            // Opener escape: `PUT >N:` on a line that OPENS a construct, with a
            // self-contained construct body claiming a depth strictly above the opener.
            // Candidates are the enclosing constructs' end lines; the first whose relocated
            // result passes the syntax probe wins.
            let Some(path) = path else { continue };
            let target_cols = indent_columns(target);
            if target_cols >= indent_columns(line_at(file_lines, group.anchor)) {
                continue;
            }
            let chain = node_chain(file_lines, path, group.anchor);
            if !chain
                .iter()
                .any(|n| n.start_line == group.anchor && n.end_line > group.anchor)
            {
                continue;
            }
            if !body_is_relocatable_construct(&rows, path) {
                continue;
            }
            let candidates: BTreeSet<usize> = chain
                .iter()
                .filter(|n| {
                    n.end_line > group.anchor
                        && indent_columns(line_at(file_lines, n.start_line)) <= target_cols
                })
                .map(|n| n.end_line)
                .collect();
            for landing in candidates {
                // Farther candidates cross the same targeted line, so stop outright.
                if targeted.iter().any(|&t| t > group.anchor && t <= landing) {
                    break;
                }
                let mut trial = out.clone().unwrap_or_else(|| edits.clone());
                retarget(&mut trial, &group.members, landing);
                if parses_cleanly(Some(path), &materialize_edits(file_lines, &trial).text) {
                    out = Some(trial);
                    warnings.push(after_insert_opener_escape_warning(group.anchor, landing));
                    break;
                }
            }
            continue;
        };
        if let Some(inward) =
            resolve_inward_landing(group, target, block_start, file_lines, &targeted)
        {
            retarget(
                out.get_or_insert_with(|| edits.clone()),
                &group.members,
                inward,
            );
            warnings.push(block_insert_landing_shift_warning(
                block_start,
                group.anchor,
                inward,
            ));
        }
    }
    (out.unwrap_or(edits), warnings)
}

/// Knobs for [`apply_edits`].
#[derive(Debug, Default)]
pub struct ApplyEditsOptions<'a> {
    /// Register filled by `CUT` and read by register `PUT`s; a private one when `None`.
    pub clipboard: Option<&'a mut Clipboard>,
    /// Anonymous paste with an empty register: reject (default) or drop.
    pub on_empty_paste: OnEmptyPaste,
    /// Target path for the syntax probe; without it only exact-text boundary normalization
    /// runs.
    pub path: Option<&'a str>,
}

struct Materialized {
    text: String,
    first_changed_line: Option<usize>,
}

/// Splices one candidate edit list into the original lines.
fn materialize_edits(original: &[&str], edits: &[Applied]) -> Materialized {
    let mut file_lines: Vec<&str> = original.to_vec();
    let mut first: Option<usize> = None;
    let mut track = |line: usize| {
        if first.is_none_or(|f| line < f) {
            first = Some(line);
        }
    };
    let mut bof: Vec<&str> = Vec::new();
    let mut eof: Vec<&str> = Vec::new();
    let mut by_line: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (idx, e) in edits.iter().enumerate() {
        match e {
            Applied::Insert(i) if i.cursor == Cursor::Bof => bof.push(&i.text),
            Applied::Insert(i) if i.cursor == Cursor::Eof => eof.push(&i.text),
            _ => {
                let line = e.anchor().map_or(0, |a| a.line);
                by_line.entry(line).or_default().push(idx);
            }
        }
    }
    // Bottom-up so earlier indices stay valid.
    for (&line, bucket) in by_line.iter().rev() {
        let idx = line.saturating_sub(1).min(file_lines.len());
        let current = file_lines.get(idx).copied().unwrap_or("");
        let mut before: Vec<&str> = Vec::new();
        let mut after: Vec<&str> = Vec::new();
        let mut replacement: Vec<&str> = Vec::new();
        let mut delete = false;
        for &i in bucket {
            match &edits[i] {
                Applied::Insert(e) if e.replacement => replacement.push(&e.text),
                Applied::Insert(e) if matches!(e.cursor, Cursor::AfterAnchor(_)) => {
                    after.push(&e.text)
                }
                Applied::Insert(e) => before.push(&e.text),
                Applied::Delete(_) => delete = true,
            }
        }
        if before.is_empty() && replacement.is_empty() && after.is_empty() && !delete {
            continue;
        }
        let mut lines = before;
        lines.extend(replacement);
        if !delete {
            lines.push(current);
        }
        lines.extend(after);
        let end = (idx + 1).min(file_lines.len());
        file_lines.splice(idx..end, lines);
        track(line);
    }
    if !bof.is_empty() {
        insert_at_start(&mut file_lines, bof);
        track(1);
    }
    if let Some(line) = insert_at_end(&mut file_lines, eof) {
        track(line);
    }
    Materialized {
        text: file_lines.join("\n"),
        first_changed_line: first,
    }
}

/// Applies a parsed list of edits to `text`. Rejects out-of-bounds anchors.
///
/// Mis-set replacement boundaries are repaired when `options.path` lets tree-sitter judge
/// the result; a parsing authored result is never second-guessed.
pub fn apply_edits(
    text: &str,
    edits: &[Edit],
    options: ApplyEditsOptions<'_>,
) -> HlResult<ApplyResult> {
    if edits.is_empty() {
        return Ok(ApplyResult {
            text: text.to_owned(),
            ..ApplyResult::default()
        });
    }
    let ApplyEditsOptions {
        clipboard,
        on_empty_paste,
        path,
    } = options;
    let file_lines: Vec<&str> = text.split('\n').collect();

    // Clipboard pre-pass: capture cut ranges from the original lines and expand pastes.
    let mut private = Clipboard::default();
    let clipboard = clipboard.unwrap_or(&mut private);
    let mut clipboard_warnings = Vec::new();
    let concrete = resolve_clipboard_edits(
        edits,
        &file_lines,
        clipboard,
        ResolveClipboardEditsOptions {
            on_empty_paste,
            warnings: Some(&mut clipboard_warnings),
        },
    )?;

    let mut applied = Vec::with_capacity(concrete.len());
    for (index, e) in concrete.iter().enumerate() {
        match e {
            Edit::Block(_) => return Err(HashlineError::msg(UNRESOLVED_BLOCK_INTERNAL)),
            Edit::Cut(_) | Edit::Paste(_) => {
                return Err(HashlineError::msg(UNRESOLVED_CLIPBOARD_INTERNAL));
            }
            Edit::Insert(i) => applied.push(Applied::Insert(InsertEdit { index, ..i.clone() })),
            Edit::Delete(d) => applied.push(Applied::Delete(DeleteEdit { index, ..d.clone() })),
        }
    }

    let mut target = drop_trailing_phantom_deletes(applied, &file_lines);
    validate_line_bounds(&target, &file_lines)?;
    let indentation_warnings = repair_replacement_indentation(&mut target, &file_lines);
    let (landed, landed_warnings) = repair_after_insert_landings(target, &file_lines, path);
    let normalized = normalize_textual_boundary_echoes(&landed, &file_lines, path);
    let mut leading = clipboard_warnings;
    leading.extend(indentation_warnings);
    leading.extend(landed_warnings);
    leading.extend(normalized.warnings.iter().cloned());

    let authored = materialize_edits(&file_lines, &normalized.edits);
    let baseline_parses = parses_cleanly(path, text);
    let authored_parses = parses_cleanly(path, &authored.text);
    let finish = |result: Materialized, mut warnings: Vec<String>| -> ApplyResult {
        // The result stopped parsing while the pre-edit text parsed: this patch caused it.
        if baseline_parses && !parses_cleanly(path, &result.text) {
            warnings.push(edit_broke_parse_warning(result.first_changed_line));
        }
        ApplyResult {
            text: result.text,
            first_changed_line: result.first_changed_line,
            warnings,
            block_resolutions: Vec::new(),
        }
    };
    let ambiguity_error = |a: &TextualBoundaryAmbiguity| {
        HashlineError::msg(ambiguous_boundary_echo_message(
            a.start_line,
            a.end_line,
            a.side,
            a.count,
        ))
    };
    let ambiguity = normalized.ambiguities.first();
    // Exact-text normalization is evidence-complete: a parsing result is never second-guessed.
    if authored_parses {
        if let Some(a) = ambiguity {
            return Err(ambiguity_error(a));
        }
        return Ok(finish(authored, leading));
    }
    if let Some((repaired_edits, repaired_warnings)) =
        repair_boundary_variants(&normalized.edits, &file_lines, path, baseline_parses)?
    {
        let repaired = materialize_edits(&file_lines, &repaired_edits);
        if parses_cleanly(path, &repaired.text) {
            leading.extend(repaired_warnings);
            return Ok(finish(repaired, leading));
        }
    }
    if let Some(a) = ambiguity {
        return Err(ambiguity_error(a));
    }
    // Nothing proven: leave the authored edit exactly as written and report the damage.
    Ok(finish(authored, leading))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::hashline::parser::parse_patch;

    fn apply(text: &str, patch: &str, path: Option<&str>) -> HlResult<ApplyResult> {
        let parsed = parse_patch(patch)?;
        apply_edits(
            text,
            &parsed.edits,
            ApplyEditsOptions {
                path,
                ..ApplyEditsOptions::default()
            },
        )
    }

    #[test]
    fn replace_insert_delete() {
        let r = apply("a\nb\nc\n", "PUT 2.=2:\n+B\nPUT >3:\n+d", None).expect("applies");
        assert_eq!(r.text, "a\nB\nc\nd\n");
        assert_eq!(r.first_changed_line, Some(2));
        let r = apply("a\nb\nc\n", "CUT 1.=3", None).expect("applies");
        assert_eq!(r.text, "");
        let r = apply("a\nb\n", "PUT <1:\n+h\nPUT >$:\n+t", None).expect("applies");
        assert_eq!(r.text, "h\na\nb\nt\n");
    }

    #[test]
    fn out_of_bounds_anchor_rejected() {
        let err = apply("a\nb\n", "PUT 5.=5:\n+x", None).expect_err("oob");
        assert_eq!(err.to_string(), "Line 5 does not exist (file has 3 lines)");
    }

    #[test]
    fn two_sided_echo_dropped() {
        let text = "fn a() {\n    one();\n    two();\n}\n";
        let r =
            apply(text, "PUT 2.=2:\n+fn a() {\n+    uno();\n+    two();", None).expect("applies");
        assert_eq!(r.text, "fn a() {\n    uno();\n    two();\n}\n");
        assert!(r.warnings[0].starts_with("Auto-repaired a replacement boundary echo at line 2"));
    }

    #[test]
    fn closer_slide_for_shallow_after_insert() {
        let text = "fn a() {\n    if x {\n        y();\n    }\n}\n";
        let r = apply(text, "PUT >3:\n+    z();", Some("a.rs")).expect("applies");
        assert_eq!(
            r.text,
            "fn a() {\n    if x {\n        y();\n    }\n    z();\n}\n"
        );
        assert_eq!(r.warnings, [after_insert_landing_shift_warning(3, 4, 1)]);
    }

    #[test]
    fn syntax_essential_closer_retained() {
        let text = "fn a() {\n    one();\n}\n";
        let r = apply(text, "PUT 3.=3:\n+    two();", Some("a.rs")).expect("applies");
        assert_eq!(r.text, "fn a() {\n    one();\n    two();\n}\n");
        assert!(r.warnings[0].starts_with("Auto-repaired replacement boundaries at line 3"));
    }

    #[test]
    fn broken_result_flagged() {
        let text = "fn a() {\n    one();\n}\n";
        let r = apply(text, "PUT 2.=2:\n+    one(;", Some("a.rs")).expect("applies");
        assert_eq!(r.text, "fn a() {\n    one(;\n}\n");
        assert_eq!(r.warnings, [edit_broke_parse_warning(Some(2))]);
    }
}
