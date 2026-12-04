//! Recovers stale section tags by proving every anchored line maps to one unchanged,
//! contiguous region of the current file, then replaying the edit on live content (port of
//! omp hashline `recovery.ts`). Fails closed on changed or ambiguous targets.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::apply::{ApplyEditsOptions, apply_edits};
use super::messages::{
    RECOVERY_EXTERNAL_WARNING, RECOVERY_LINE_REMAP_WARNING, RECOVERY_SESSION_CHAIN_WARNING,
};
use super::snapshots::InMemorySnapshotStore;
use super::types::{Anchor, Clipboard, Cursor, Edit, ParsedRange, PasteTarget};
use crate::edit::fuzzy::diff_line_runs;

/// Inputs of one recovery attempt.
pub struct RecoveryArgs<'a> {
    pub path: &'a str,
    pub current_text: &'a str,
    pub file_hash: &'a str,
    pub edits: &'a [Edit],
    /// Shared register for `CUT`/`PUT` edits, threaded into the replay apply.
    pub clipboard: Option<&'a mut Clipboard>,
}

/// A successful recovery.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveryResult {
    pub text: String,
    /// First changed line relative to the live text.
    pub first_changed_line: Option<usize>,
    /// Warnings, led by the user-facing recovery banner.
    pub warnings: Vec<String>,
}

fn range_lines(range: &ParsedRange) -> impl Iterator<Item = usize> {
    range.start.line..=range.end.line
}

fn edit_anchor_lines(edit: &Edit) -> Vec<usize> {
    match edit {
        Edit::Delete(d) => vec![d.anchor.line],
        Edit::Block(b) => vec![b.anchor.line],
        // Every captured line is an anchor: changed interior content is unsafe.
        Edit::Cut(c) => range_lines(&c.range).collect(),
        Edit::Paste(p) => match p.at {
            PasteTarget::Span(r) => range_lines(&r).collect(),
            PasteTarget::Gap(c) => c.anchor().map(|a| a.line).into_iter().collect(),
        },
        Edit::Insert(i) => i.cursor.anchor().map(|a| a.line).into_iter().collect(),
    }
}

fn build_line_map(previous: &str, current: &str) -> HashMap<usize, usize> {
    let mut map = HashMap::new();
    let (mut prev_line, mut cur_line) = (1, 1);
    for run in diff_line_runs(previous, current) {
        if run.added {
            cur_line += run.count;
            continue;
        }
        if run.removed {
            prev_line += run.count;
            continue;
        }
        for offset in 0..run.count {
            map.insert(prev_line + offset, cur_line + offset);
        }
        prev_line += run.count;
        cur_line += run.count;
    }
    map
}

fn duplicated_values<'a>(lines: &[&'a str]) -> HashSet<&'a str> {
    let mut seen = HashSet::new();
    let mut dup = HashSet::new();
    for &v in lines {
        if !seen.insert(v) {
            dup.insert(v);
        }
    }
    dup
}

#[derive(Clone, Copy, Debug)]
struct AnchorNeighbors {
    /// Nearest non-anchor line above the anchor's run.
    before: Option<usize>,
    /// Nearest non-anchor line below the anchor's run.
    after: Option<usize>,
}

/// Nearest non-anchor context line on each side of every anchor, in one sweep: anchors in
/// one contiguous run share the lines just outside it.
fn anchor_neighbors(anchors: &BTreeSet<usize>, line_count: usize) -> Vec<(usize, AnchorNeighbors)> {
    let sorted: Vec<usize> = anchors.iter().copied().collect();
    let mut out = Vec::with_capacity(sorted.len());
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i;
        while j + 1 < sorted.len() && sorted[j + 1] == sorted[j] + 1 {
            j += 1;
        }
        let (start, end) = (sorted[i], sorted[j]);
        let before = (start >= 2 && start - 1 <= line_count).then(|| start - 1);
        let after = (end < line_count).then_some(end + 1);
        for &line in &sorted[i..=j] {
            out.push((line, AnchorNeighbors { before, after }));
        }
        i = j + 1;
    }
    out
}

/// `line` maps to exactly `expected` (an unmapped line or impossible target never matches).
fn maps_to(map: &HashMap<usize, usize>, line: usize, expected: Option<usize>) -> bool {
    expected.is_some_and(|e| map.get(&line) == Some(&e))
}

fn validate_duplicate_anchor_context(
    line: usize,
    mapped: usize,
    n: AnchorNeighbors,
    map: &HashMap<usize, usize>,
) -> bool {
    let mut checked = false;
    if let Some(before) = n.before {
        checked = true;
        if !maps_to(map, before, mapped.checked_sub(line - before)) {
            return false;
        }
    }
    if let Some(after) = n.after {
        checked = true;
        if !maps_to(map, after, Some(mapped + (after - line))) {
            return false;
        }
    }
    checked
}

fn validate_unique_anchor_context(
    line: usize,
    mapped: usize,
    n: AnchorNeighbors,
    map: &HashMap<usize, usize>,
) -> bool {
    let shifted = |l: usize| (l + mapped).checked_sub(line);
    if let Some(after) = n.after
        && maps_to(map, after, shifted(after))
    {
        return true;
    }
    n.before
        .is_some_and(|before| maps_to(map, before, shifted(before)))
}

fn validate_remapped_anchor_context(
    previous: &str,
    current: &str,
    map: &HashMap<usize, usize>,
    edits: &[Edit],
) -> bool {
    let previous_lines: Vec<&str> = previous.split('\n').collect();
    let current_lines: Vec<&str> = current.split('\n').collect();
    let anchors: BTreeSet<usize> = edits.iter().flat_map(edit_anchor_lines).collect();
    let dup_prev = duplicated_values(&previous_lines);
    let dup_cur = duplicated_values(&current_lines);
    for (line, neighbors) in anchor_neighbors(&anchors, previous_lines.len()) {
        let Some(&mapped) = map.get(&line) else {
            return false;
        };
        let prev_text = previous_lines.get(line - 1).copied();
        let cur_text = current_lines.get(mapped - 1).copied();
        let unique = !prev_text.is_some_and(|t| dup_prev.contains(t))
            && !cur_text.is_some_and(|t| dup_cur.contains(t));
        let ok = if unique {
            validate_unique_anchor_context(line, mapped, neighbors, map)
        } else {
            validate_duplicate_anchor_context(line, mapped, neighbors, map)
        };
        if !ok {
            return false;
        }
    }
    true
}

type LineMapper<'a> = dyn FnMut(usize) -> Option<usize> + 'a;

/// Maps every line of `r`; an unmapped interior line means the content drifted. Uniform
/// offsets (checked by the caller) keep the mapped range contiguous.
fn map_range(r: &ParsedRange, map_line: &mut LineMapper<'_>) -> Option<ParsedRange> {
    let start = map_line(r.start.line)?;
    let mut end = start;
    for line in r.start.line + 1..=r.end.line {
        end = map_line(line)?;
    }
    Some(ParsedRange::new(start, end))
}

fn map_cursor(c: Cursor, map_line: &mut LineMapper<'_>) -> Option<Cursor> {
    match c {
        Cursor::BeforeAnchor(a) => Some(Cursor::BeforeAnchor(Anchor {
            line: map_line(a.line)?,
        })),
        Cursor::AfterAnchor(a) => Some(Cursor::AfterAnchor(Anchor {
            line: map_line(a.line)?,
        })),
        other => Some(other),
    }
}

struct Remapped {
    edits: Vec<Edit>,
    offset: isize,
}

fn remap_edits_to_current(previous: &str, current: &str, edits: &[Edit]) -> Option<Remapped> {
    let map = build_line_map(previous, current);
    if !validate_remapped_anchor_context(previous, current, &map, edits) {
        return None;
    }
    let mut offsets: Vec<isize> = Vec::new();
    let mut map_line = |line: usize| -> Option<usize> {
        let mapped = *map.get(&line)?;
        offsets.push(mapped as isize - line as isize);
        Some(mapped)
    };
    let mut remapped = Vec::with_capacity(edits.len());
    for edit in edits {
        let next = match edit {
            Edit::Delete(d) => {
                let mut d = d.clone();
                d.anchor.line = map_line(d.anchor.line)?;
                Edit::Delete(d)
            }
            Edit::Block(b) => {
                let mut b = b.clone();
                b.anchor.line = map_line(b.anchor.line)?;
                Edit::Block(b)
            }
            Edit::Cut(c) => {
                let mut c = c.clone();
                c.range = map_range(&c.range, &mut map_line)?;
                Edit::Cut(c)
            }
            Edit::Paste(p) => {
                let mut p = p.clone();
                if let Some(bs) = p.block_start {
                    p.block_start = Some(map_line(bs)?);
                }
                p.at = match p.at {
                    PasteTarget::Span(r) => PasteTarget::Span(map_range(&r, &mut map_line)?),
                    PasteTarget::Gap(c) => PasteTarget::Gap(map_cursor(c, &mut map_line)?),
                };
                Edit::Paste(p)
            }
            Edit::Insert(i) => {
                let mut i = i.clone();
                if let Some(bs) = i.block_start {
                    i.block_start = Some(map_line(bs)?);
                }
                i.cursor = map_cursor(i.cursor, &mut map_line)?;
                Edit::Insert(i)
            }
        };
        remapped.push(next);
    }
    let first = *offsets.first()?;
    offsets.iter().all(|&o| o == first).then_some(Remapped {
        edits: remapped,
        offset: first,
    })
}

fn replay_remapped_anchors_on_current(
    previous: &str,
    current: &str,
    edits: &[Edit],
    recovery_warning: &str,
    clipboard: Option<&mut Clipboard>,
    path: &str,
) -> Option<RecoveryResult> {
    let remapped = remap_edits_to_current(previous, current, edits)?;
    let applied = apply_edits(
        current,
        &remapped.edits,
        ApplyEditsOptions {
            clipboard,
            path: Some(path),
            ..ApplyEditsOptions::default()
        },
    )
    .ok()?;
    if applied.text == current {
        return None;
    }
    let banner = if remapped.offset == 0 {
        recovery_warning
    } else {
        RECOVERY_LINE_REMAP_WARNING
    };
    let mut warnings = vec![banner.to_owned()];
    warnings.extend(applied.warnings);
    Some(RecoveryResult {
        text: applied.text,
        first_changed_line: applied.first_changed_line,
        warnings,
    })
}

/// Stateless recovery driver over a snapshot store.
#[derive(Clone, Copy)]
pub struct Recovery<'s> {
    pub store: &'s InMemorySnapshotStore,
}

impl<'s> Recovery<'s> {
    pub fn new(store: &'s InMemorySnapshotStore) -> Recovery<'s> {
        Recovery { store }
    }

    /// Attempts recovery; `None` means the caller should surface a mismatch.
    pub fn try_recover(&self, args: RecoveryArgs<'_>) -> Option<RecoveryResult> {
        // On a 16-bit tag collision the latest retained text wins; anchors and context must
        // still map unambiguously.
        let snapshot = self.store.by_hash(args.path, args.file_hash)?;
        let is_head = self
            .store
            .head(args.path)
            .is_some_and(|h| h.hash == snapshot.hash && h.text == snapshot.text);
        let warning = if is_head {
            RECOVERY_EXTERNAL_WARNING
        } else {
            RECOVERY_SESSION_CHAIN_WARNING
        };
        replay_remapped_anchors_on_current(
            &snapshot.text,
            args.current_text,
            args.edits,
            warning,
            args.clipboard,
            args.path,
        )
    }
}
