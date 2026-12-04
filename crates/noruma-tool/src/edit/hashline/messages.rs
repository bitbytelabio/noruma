//! Centralized error/warning text for the hashline parser, applier, and patcher
//! (port of omp hashline `messages.ts`).

use std::collections::{BTreeSet, HashSet};

use super::format::{
    HL_FILE_HASH_SEP, HL_FILE_PREFIX, HL_FILE_SUFFIX, HL_PAYLOAD_REPLACE, HL_RANGE_SEP,
    format_numbered_line,
};
use super::types::{BlockOp, BlockSpan};

/// Lines of context shown either side of a hash mismatch.
pub const MISMATCH_CONTEXT: usize = 2;

/// JSON string literal for `s` (TS `JSON.stringify`).
pub(crate) fn json_string(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\""))
}

/// Numbered `LINE:TEXT` rows around `anchor_lines` (±[`MISMATCH_CONTEXT`]), `*`-marking
/// anchors, `...` between non-adjacent runs. Out-of-range anchors contribute no rows.
pub fn format_anchored_context<S: AsRef<str>>(
    anchor_lines: &[usize],
    file_lines: &[S],
) -> Vec<String> {
    let mut display = BTreeSet::new();
    for &line in anchor_lines {
        if line < 1 || line > file_lines.len() {
            continue;
        }
        let lo = line.saturating_sub(MISMATCH_CONTEXT).max(1);
        let hi = (line + MISMATCH_CONTEXT).min(file_lines.len());
        display.extend(lo..=hi);
    }
    let anchors: HashSet<usize> = anchor_lines.iter().copied().collect();
    let mut rows = Vec::new();
    let mut previous: Option<usize> = None;
    for line in display {
        if previous.is_some_and(|p| line > p + 1) {
            rows.push("...".to_owned());
        }
        previous = Some(line);
        let marker = if anchors.contains(&line) { "*" } else { " " };
        let text = file_lines.get(line - 1).map_or("", AsRef::as_ref);
        rows.push(format!("{marker}{}", format_numbered_line(line, text)));
    }
    rows
}

/// Concrete range operation rejected because its absolute end precedes its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbsoluteRangeOp {
    Replace,
    Cut,
}

impl AbsoluteRangeOp {
    /// Wire name used in messages (`replace` / `cut`).
    pub fn as_str(self) -> &'static str {
        match self {
            AbsoluteRangeOp::Replace => "replace",
            AbsoluteRangeOp::Cut => "cut",
        }
    }
}

fn reg_suffix(register: Option<&str>) -> String {
    match register {
        Some(r) if !r.is_empty() => format!(" @{r}"),
        _ => String::new(),
    }
}

fn has_reg(register: Option<&str>) -> bool {
    register.is_some_and(|r| !r.is_empty())
}

fn range_form_single(op: AbsoluteRangeOp, line: usize, reg: Option<&str>) -> String {
    match op {
        AbsoluteRangeOp::Replace if has_reg(reg) => format!("PUT {line}{}", reg_suffix(reg)),
        AbsoluteRangeOp::Replace => format!("PUT {line}:"),
        AbsoluteRangeOp::Cut => format!("CUT {line}{}", reg_suffix(reg)),
    }
}

fn range_form_range(op: AbsoluteRangeOp, start: usize, end: usize, reg: Option<&str>) -> String {
    match op {
        AbsoluteRangeOp::Replace if has_reg(reg) => {
            format!("PUT {start}{HL_RANGE_SEP}{end}{}", reg_suffix(reg))
        }
        AbsoluteRangeOp::Replace => format!("PUT {start}{HL_RANGE_SEP}{end}:"),
        AbsoluteRangeOp::Cut => format!("CUT {start}{HL_RANGE_SEP}{end}{}", reg_suffix(reg)),
    }
}

/// Block-locator header for a concrete-range op (`PUT 5*:` / `CUT 5*`).
fn block_form_at(op: AbsoluteRangeOp, line: usize, reg: Option<&str>) -> String {
    match op {
        AbsoluteRangeOp::Replace if has_reg(reg) => format!("PUT {line}*{}", reg_suffix(reg)),
        AbsoluteRangeOp::Replace => format!("PUT {line}*:"),
        AbsoluteRangeOp::Cut => format!("CUT {line}*{}", reg_suffix(reg)),
    }
}

/// Explains absolute range endpoints and gives safe, non-applying retry forms.
pub fn invalid_absolute_range_message(
    patch_line: usize,
    start: usize,
    end: usize,
    op: AbsoluteRangeOp,
    block: Option<BlockSpan>,
    register: Option<&str>,
) -> String {
    let single = range_form_single(op, start, register);
    let counted_end = (start + end).checked_sub(1).filter(|&c| c >= start);
    let block_form = block_form_at(op, start, register);
    let mut message = format!(
        "line {patch_line}: Invalid absolute range: start {start}, end {end}. The value after `{HL_RANGE_SEP}` is an absolute source line, not a line count or replacement length. For one line use `{single}`."
    );
    if let Some(counted_end) = counted_end {
        let counted = range_form_range(op, start, counted_end, register);
        message.push_str(&format!(
            " For {end} lines starting at {start}, use `{counted}`."
        ));
    }
    if let Some(b) = block
        && b.start == start
        && b.end > start
    {
        message.push_str(&format!(
            " The syntactic block beginning at {start} ends at {}, so `{block_form}` is also valid.",
            b.end
        ));
    }
    message
}

/// Optional patch envelope start marker; silently consumed.
pub const BEGIN_PATCH_MARKER: &str = "*** Begin Patch";
/// Optional patch envelope end marker; terminates parsing.
pub const END_PATCH_MARKER: &str = "*** End Patch";
/// Truncation sentinel emitted by an agent loop mid-call; ends parsing without a warning.
pub const ABORT_MARKER: &str = "*** Abort";

/// Exact-range duplicate hunks were normalized to the final hunk.
pub const REPLACE_PAIR_COALESCED_WARNING: &str = "Multiple hunks targeted the same exact range; kept only the last. Issue one `PUT` or `CUT` hunk per range.";

/// Replacement body indentation was aligned from unchanged structural rows.
pub const REPLACEMENT_INDENT_AUTO_SHIFT_WARNING: &str =
    "Auto-indented a replacement body to match unchanged structural rows in its source range.";

/// Bare body rows auto-converted to literal `+` rows.
pub const BARE_BODY_AUTO_PIPED_WARNING: &str =
    "Auto-prefixed bare body row(s) with `+`. Body rows must be `+TEXT` literal lines.";

/// Top-level read-output rows recovered as single-line replacements.
pub const SNAPSHOT_ROWS_AUTO_PUT_WARNING: &str = "Recovered top-level `N:TEXT` snapshot row(s) as single-line `PUT N.=N:` replacements. Use explicit `PUT` headers for reliable edits.";

/// Two or more top-level `N:TEXT` rows named the same source line.
pub fn repeated_snapshot_row_message(line: usize) -> String {
    format!(
        "two or more pasted `{line}:TEXT` read-output rows name line {line}. Such rows are recovered as single-line `PUT {line}{HL_RANGE_SEP}{line}:` replacements, so repeating a number would keep only the last row and drop the rest. Write the hunk explicitly: one `PUT {line}{HL_RANGE_SEP}M:` header covering exactly the lines that change, followed by `+TEXT` body rows holding their complete final content."
    )
}

/// A `+` body row whose text is itself a valid hunk header.
pub fn literal_op_row_warning(line: usize, text: &str) -> String {
    format!(
        "line {line}: body row `{HL_PAYLOAD_REPLACE}{text}` is itself a valid hunk header, so it was inserted into the file as literal text rather than executed. Ops are never `{HL_PAYLOAD_REPLACE}`-prefixed — drop the `{HL_PAYLOAD_REPLACE}` to run it, and re-issue if this line landed in the file by mistake."
    )
}

/// Bare range header recovered as an implicit replacement hunk.
pub const BARE_RANGE_AUTO_PUT_WARNING: &str =
    "Recovered a bare `N.=M:` header as `PUT N.=M:`. Prefix replacement ranges with `PUT`.";

/// Copied read-output elision rows were ignored rather than written as source.
pub const READ_METADATA_IGNORED_WARNING: &str =
    "Ignored copied read-output elision row(s). Re-read elided ranges before editing them.";

/// Empty span/block PUT recovered as a delete-only edit.
pub const EMPTY_PUT_AUTO_CUT_WARNING: &str =
    "Interpreted an empty `PUT` body as deletion. Use `CUT N.=M` or `CUT N*` for bodyless deletes.";

/// A bodyless CUT carried a harmless trailing colon.
pub const CUT_COLON_IGNORED_WARNING: &str =
    "Ignored a trailing `:` on bodyless `CUT`. Prefer `CUT N.=M` / `CUT N*` without a colon.";

/// Bare `-` body rows accepted as literal Markdown bullets.
pub const MINUS_BULLET_AUTO_PIPED_WARNING: &str = "Auto-prefixed bare `- ` bullet row(s) as literal content. `-` rows never remove lines — the range does that; always prefix literal body rows with `+`: `+- item`.";

/// Unified-diff old rows were discarded; explicit `+` rows are final content.
pub const DIFF_OLD_ROWS_IGNORED_WARNING: &str = "Ignored unified-diff `-old` row(s); the range already removes old content, so only `+new` rows were kept.";

/// Unified-diff-style `-` row in a hunk body.
pub const MINUS_ROW_REJECTED: &str = "`-` rows are not valid; the range already names the lines being changed. For Markdown bullets or other literal `-` lines, prefix the literal row with `+`: `+- item`.";

/// Optional source-aware suggestions appended to block-anchor diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockDiagnosticSuggestions {
    /// Closest following multi-line block beginning after the authored anchor.
    pub next_block: Option<BlockSpan>,
    /// Closest preceding multi-line block whose span contains the authored anchor.
    pub enclosing_block: Option<BlockSpan>,
}

/// A block-anchored replace/cut could not resolve to a syntactic block.
pub fn block_unresolved_message<S: AsRef<str>>(
    line: usize,
    op: AbsoluteRangeOp,
    file_lines: Option<&[S]>,
    suggestions: BlockDiagnosticSuggestions,
    register: Option<&str>,
) -> String {
    let phrase = block_form_at(op, line, register);
    let fallback = match (op, register) {
        (AbsoluteRangeOp::Replace, Some(r)) if !r.is_empty() => {
            format!("PUT {line}{HL_RANGE_SEP}M @{r}")
        }
        (AbsoluteRangeOp::Replace, _) => format!("PUT {line}{HL_RANGE_SEP}M:"),
        (AbsoluteRangeOp::Cut, Some(r)) if !r.is_empty() => {
            format!("CUT {line}{HL_RANGE_SEP}M @{r}")
        }
        (AbsoluteRangeOp::Cut, _) => format!("CUT {line}{HL_RANGE_SEP}M"),
    };
    let anchor_text = file_lines.and_then(|l| l.get(line.wrapping_sub(1)).map(AsRef::as_ref));
    let mut message = match (anchor_text, suggestions.next_block) {
        (Some(t), Some(next)) if t.trim().is_empty() => {
            let retry = block_form_at(op, next.start, register);
            format!(
                "Line {line} is blank; no syntactic block can begin there. The next multi-line block begins at line {} and ends at line {}. Retry `{retry}`.",
                next.start, next.end
            )
        }
        _ => format!(
            "`{phrase}` could not resolve a syntactic block beginning on line {line} (unsupported language, blank/closer line, or parse error). Use `{fallback}` with explicit lines."
        ),
    };
    if let Some(enc) = suggestions.enclosing_block {
        let retry = block_form_at(op, enc.start, register);
        message.push_str(&format!(
            " The nearest enclosing multi-line block begins at line {} and ends at line {}; use `{retry}` to target it.",
            enc.start, enc.end
        ));
    }
    if let Some(lines) = file_lines {
        let context = format_anchored_context(&[line], lines);
        if !context.is_empty() {
            message.push_str("\n\n");
            message.push_str(&context.join("\n"));
        }
    }
    message
}

/// Block-anchored edit reached a path with no block resolver wired in.
pub const BLOCK_RESOLVER_UNAVAILABLE: &str = "Block locators (`N*` in `PUT N*:`, `PUT >N*`, `CUT N*`) are not available here (no block resolver configured). Use a concrete line range.";

fn closer_lowered_warning(block_form: &str, plain_form: &str) -> String {
    format!(
        "`{block_form}` anchors on a closing delimiter, so it was applied as plain `{plain_form}`. Anchor on the line that OPENS the construct."
    )
}

fn unresolved_lowered_warning(block_form: &str, line: usize, plain_form: &str) -> String {
    format!(
        "`{block_form}` could not resolve a syntactic block on line {line}, so it was applied as plain `{plain_form}`. Verify the landing line; anchor on a line that OPENS a construct."
    )
}

/// `PUT >N*:` anchored on a closing-delimiter line; applied as `PUT >N:`.
pub fn insert_after_block_closer_lowered_warning(line: usize) -> String {
    closer_lowered_warning(&format!("PUT >{line}*:"), &format!("PUT >{line}:"))
}

/// `PUT >N*:` anchor unresolvable; applied as `PUT >N:`.
pub fn insert_after_block_unresolved_lowered_warning(line: usize) -> String {
    unresolved_lowered_warning(&format!("PUT >{line}*:"), line, &format!("PUT >{line}:"))
}

/// Register `PUT >N*` anchored on a closing-delimiter line; applied as `PUT >N`.
pub fn paste_after_block_closer_lowered_warning(line: usize) -> String {
    closer_lowered_warning(&format!("PUT >{line}*"), &format!("PUT >{line}"))
}

/// Register `PUT >N*` anchor unresolvable; applied as `PUT >N`.
pub fn paste_after_block_unresolved_lowered_warning(line: usize) -> String {
    unresolved_lowered_warning(&format!("PUT >{line}*"), line, &format!("PUT >{line}"))
}

/// Side of a one-sided boundary echo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundarySide {
    Leading,
    Trailing,
}

/// A one-sided exact boundary echo too short to cover the selected range.
pub fn ambiguous_boundary_echo_message(
    start_line: usize,
    end_line: usize,
    side: BoundarySide,
    count: usize,
) -> String {
    let at = match side {
        BoundarySide::Leading => {
            format!("opens by restating the {count} line(s) just above the range")
        }
        BoundarySide::Trailing => {
            format!("ends by restating the {count} line(s) just below the range")
        }
    };
    format!(
        "`PUT {start_line}{HL_RANGE_SEP}{end_line}:` rejected: the body {at}, but is too short to be the full final content of the selected range. Re-issue with the range covering exactly the lines that change and the body as their complete final content."
    )
}

/// A syntax-essential selected edge can be retained on either side of the payload.
pub fn ambiguous_boundary_placement_message(start_line: usize, end_line: usize) -> String {
    format!(
        "`PUT {start_line}{HL_RANGE_SEP}{end_line}:` rejected: a selected boundary row is required for the file to parse, but the body indentation does not establish whether it belongs before or after that row. Re-read the region and re-issue with a range that excludes every unchanged boundary row."
    )
}

/// Exact-text boundary rows dropped because the same rows survive just outside the range.
pub fn textual_boundary_echo_warning(start_line: usize, leading: usize, trailing: usize) -> String {
    let mut parts = Vec::new();
    if leading > 0 {
        parts.push(format!("{leading} leading"));
    }
    if trailing > 0 {
        parts.push(format!("{trailing} trailing"));
    }
    format!(
        "Auto-repaired a replacement boundary echo at line {start_line}: dropped {} body line(s) already present outside the range. Issue the body as final content for the selected range only.",
        parts.join(" and ")
    )
}

/// A replacement range's boundary disposition was corrected by the syntax-probe search.
pub fn boundary_variant_repair_warning(start_line: usize, kept: usize, dropped: usize) -> String {
    let mut parts = Vec::new();
    if kept != 0 {
        parts.push(format!(
            "retained {kept} syntax-essential source boundary row(s) selected by the range"
        ));
    }
    if dropped != 0 {
        parts.push(format!(
            "dropped {dropped} body row(s) duplicated just outside the range"
        ));
    }
    format!(
        "Auto-repaired replacement boundaries at line {start_line}: {}. The result was verified by the syntax probe — re-issue with the range covering exactly the changed lines and the body as their complete final content.",
        parts.join(" and ")
    )
}

/// The applied result no longer parses while the pre-edit content did.
pub fn edit_broke_parse_warning(first_changed_line: Option<usize>) -> String {
    let at = first_changed_line.map_or(String::new(), |l| format!(" near line {l}"));
    format!(
        "This edit introduced a syntax error{at}: the file parsed before the patch and no longer does. It was applied exactly as written, so a line number or range endpoint is likely wrong — re-read the touched region and re-issue a correcting edit."
    )
}

/// Internal invariant: the applier received an unresolved block edit.
pub const UNRESOLVED_BLOCK_INTERNAL: &str =
    "internal error: unresolved block edit reached the applier (resolveBlockEdits was not run).";

/// Internal invariant: clipboard edits must be concrete before application.
pub const UNRESOLVED_CLIPBOARD_INTERNAL: &str = "internal error: unresolved clipboard edit reached the applier (resolveClipboardEdits was not run).";

/// `REM` received a body row or coexists with line edits.
pub const REM_TAKES_NO_BODY: &str = "`REM` deletes the whole file and takes no body rows or line ops. Issue it alone under the header.";

/// `MV` received a body row.
pub const MOVE_TAKES_NO_BODY: &str = "`MV DEST` does not take body rows. Put line edits above the `MV` row; the destination path follows `MV` on the same line.";

/// `CUT` hunk received a body row.
pub const CUT_TAKES_NO_BODY: &str = "`CUT` deletes (and captures) the named lines and takes no body rows. To write new content, use `PUT N.=M:` with `+TEXT` rows.";

/// Register `PUT` header carried a `:`.
pub const COLON_ON_REGISTER_PUT: &str = "`PUT … @name` pastes the register and never takes `:` — the colon promises body rows. Drop the colon (`PUT >40 @name`), or drop `@name` and write `+TEXT` body rows.";

/// Register `PUT` hunk received a body row.
pub const REGISTER_PUT_TAKES_NO_BODY: &str = "A register `PUT` pastes captured lines and takes no `+` body rows. To write literal text, drop the `@name` and use `PUT …:` with body rows.";

/// Colonless `PUT` hunk received a body row.
pub const COLONLESS_PUT_TAKES_NO_BODY: &str = "`PUT` without `:` is clipboard-backed and takes no body rows. Add `:` after the locator to write literal content (`PUT >40:` then `+TEXT` rows).";

/// Colonless anonymous `PUT` on a span target.
pub const COLONLESS_SPAN_PUT: &str = "Colonless `PUT` is clipboard-backed, and span targets need a named register (`PUT 5.=9 @name`); the anonymous register pastes only at gaps (`PUT >40`). To write literal content, add `:` and `+TEXT` body rows.";

/// Anonymous paste ran with an empty anonymous register.
pub const EMPTY_PASTE: &str = "Nothing to paste: no unlabeled `CUT` precedes this `PUT` in this call, and the anonymous register never carries across calls. Put `CUT N.=M` / `CUT N*` above it, or use named registers (`CUT … @name` → `PUT … @name`) for cross-call moves.";

fn available_registers(known: &[String]) -> String {
    known
        .iter()
        .map(|k| format!("`@{k}`"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Named gap paste read an empty register; nothing was pasted.
pub fn empty_register_paste_warning(name: &str, known: &[String]) -> String {
    let base = format!(
        "`@{name}` was empty — no `CUT … @{name}` precedes this op in this call and no persisted register has that name — so nothing was pasted."
    );
    if known.is_empty() {
        base
    } else {
        format!(
            "{base} Available registers: {}.",
            available_registers(known)
        )
    }
}

/// Named span paste read an empty register; rejected because it would delete the span.
pub fn empty_register_span_paste_message(name: &str, known: &[String]) -> String {
    let base = format!(
        "`@{name}` is empty — no `CUT … @{name}` precedes this op in this call and no persisted register has that name — so pasting it over a range would delete those lines and write nothing back. Capture the register first (`CUT … @{name}`), or use `CUT` if deleting the range is what you meant."
    );
    if known.is_empty() {
        base
    } else {
        format!(
            "{base} Available registers: {}.",
            available_registers(known)
        )
    }
}

/// Unlabeled paste with two or more unlabeled cuts pending.
pub fn ambiguous_anonymous_paste_message(pending: &[String]) -> String {
    format!(
        "{} unlabeled `CUT`s are pending ({}) — an unlabeled paste cannot tell which one you meant. Label the moves (`CUT … @name` → `PUT … @name`), or keep at most one unlabeled `CUT` before each unlabeled paste.",
        pending.len(),
        pending.join(", ")
    )
}

/// Clipboard ops inside a same-path section merged across another file's section.
pub const CLIPBOARD_INTERLEAVED_SECTIONS: &str = "`CUT`/register-`PUT` ops cannot be used in a file whose sections are interleaved with another file's: same-path sections merge into the first occurrence, which would reorder the register sequence. Keep each file's ops under ONE `[path#TAG]` header.";

/// Gap `PUT` with `:` but no body.
pub const EMPTY_INSERT: &str = "`PUT <N:` / `PUT >N:` promises body rows and got none. Write `+TEXT` rows, or drop the `:` to paste a register (`PUT >N` = anonymous, `PUT >N @name` = named).";

/// `PUT >N:` body shallower than the anchor: the landing slid past trailing closers.
pub fn after_insert_landing_shift_warning(
    anchor_line: usize,
    landing_line: usize,
    crossed: usize,
) -> String {
    let plural = if crossed == 1 { "" } else { "s" };
    format!(
        "PUT >{anchor_line}: body indented shallower than the anchor, so the landing moved past {crossed} closing line{plural} to after line {landing_line}. For the deeper position inside the block, re-issue with the body indented to match."
    )
}

/// `PUT >N*:` body deeper than the block's closer: the landing was pulled inside the block.
pub fn block_insert_landing_shift_warning(
    block_start: usize,
    closer_line: usize,
    landing_line: usize,
) -> String {
    format!(
        "PUT >{block_start}*: body indented deeper than closing line {closer_line}, so it was placed inside the block, after line {landing_line}. `PUT >N*` lands AFTER the block at sibling depth — if inside was intended, use plain `PUT >{closer_line}:`."
    )
}

/// Plain `PUT >N:` on a block opener with a shallower construct body: landed past the block.
pub fn after_insert_opener_escape_warning(anchor_line: usize, landing_line: usize) -> String {
    format!(
        "PUT >{anchor_line}: line {anchor_line} opens a block, and the body's indentation claims a position outside it, so the body was landed after line {landing_line} (verified by the syntax probe). To insert after a whole construct, anchor on its closing line or use `PUT >N*:`."
    )
}

/// Recovery: an external write matched a cached snapshot.
pub const RECOVERY_EXTERNAL_WARNING: &str = "Recovered from a stale file hash using a previous read snapshot (file changed externally between read and edit).";

/// Recovery: a prior in-session edit advanced the hash.
pub const RECOVERY_SESSION_CHAIN_WARNING: &str = "Recovered from a stale file hash using an earlier in-session snapshot (a prior edit in this session advanced the hash).";

/// Recovery: stale anchors were relocated to unchanged live lines after drift.
pub const RECOVERY_LINE_REMAP_WARNING: &str = "Recovered by remapping stale line anchors to unchanged current lines (file changed since the tagged read). Verify the diff matches your intent.";

/// Head/tail insert applied despite a stale snapshot tag.
pub const HEADTAIL_DRIFT_WARNING: &str = "Applied the `PUT <1:`/`PUT >$:` edit despite a stale snapshot tag (file changed since your read) — head/tail position is content-independent. Re-read if the drift was unexpected.";

/// What landed on disk differs from what was written (e.g. format-on-save).
pub fn write_drift_warning(path: &str) -> String {
    format!(
        "{path}: the file on disk after this write differs from what was sent — the client (editor/IDE) likely reformatted it on save (e.g. format-on-save, tab/space settings). The returned snapshot reflects the actual file; re-read before further edits if the extra changes were unexpected."
    )
}

/// Section omitted the mandatory snapshot tag.
pub fn missing_snapshot_tag_message(section_path: &str) -> String {
    format!(
        "Missing hashline snapshot tag for {section_path}; use `{HL_FILE_PREFIX}{section_path}{HL_FILE_HASH_SEP}tag{HL_FILE_SUFFIX}` from your latest Read/Grep output. To create a new file, use the Write tool."
    )
}

/// A missing authored path was rebound to the file its filename and tag match.
pub fn path_recovered_from_tag_message(
    authored_path: &str,
    resolved_path: &str,
    tag: &str,
) -> String {
    format!(
        "Path \"{authored_path}\" does not exist; matched its filename and snapshot tag {HL_FILE_HASH_SEP}{tag} to {resolved_path} (read earlier this session). Anchor future edits on {HL_FILE_PREFIX}{resolved_path}{HL_FILE_HASH_SEP}TAG{HL_FILE_SUFFIX}."
    )
}

/// Compresses a line list into a sorted `1-4, 7, 10-12` range string.
fn format_line_ranges(lines: &[usize]) -> String {
    let sorted: BTreeSet<usize> = lines.iter().copied().collect();
    let mut parts = Vec::new();
    let mut run: Option<(usize, usize)> = None;
    for line in sorted {
        run = match run {
            Some((start, prev)) if line == prev + 1 => Some((start, line)),
            Some((start, prev)) => {
                parts.push(range_part(start, prev));
                Some((line, line))
            }
            None => Some((line, line)),
        };
    }
    if let Some((start, prev)) = run {
        parts.push(range_part(start, prev));
    }
    parts.join(", ")
}

fn range_part(start: usize, end: usize) -> String {
    if start == end {
        format!("{start}")
    } else {
        format!("{start}-{end}")
    }
}

/// One anchored line whose actual content is surfaced in an error message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RevealedLine {
    pub line: usize,
    pub text: String,
}

/// Content preview handed to [`unseen_lines_message`]; `truncated` means the reveal did not
/// cover every unseen line in full width.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnseenLinesReveal {
    pub lines: Vec<RevealedLine>,
    pub truncated: bool,
}

/// An anchored edit referenced lines the read that minted the tag never displayed.
pub fn unseen_lines_message(
    section_path: &str,
    unseen_lines: &[usize],
    tag: &str,
    reveal: &UnseenLinesReveal,
) -> String {
    let ranges = format_line_ranges(unseen_lines);
    let selector = ranges.replace(", ", ",");
    let header = format!(
        "This edit anchors to lines {ranges} of {section_path} that {HL_FILE_PREFIX}{section_path}{HL_FILE_HASH_SEP}{tag}{HL_FILE_SUFFIX} never displayed (it showed a partial range, a search hit, or a folded summary)."
    );
    if reveal.lines.is_empty() {
        return format!(
            "{header} Re-read them in full first with a ranged read like `{section_path}:{selector}` — it skips summarization and mints a fresh tag (a plain re-read just re-folds them) — then re-issue the edit."
        );
    }
    let preview = reveal
        .lines
        .iter()
        .map(|r| format!("  {}", format_numbered_line(r.line, &r.text)))
        .collect::<Vec<_>>()
        .join("\n");
    if reveal.truncated {
        return format!(
            "{header} Preview of the actual file content at the first {} unseen line(s):\n{preview}\nThe range exceeds the inline preview cap — re-read the remainder with `{section_path}:{selector}` before re-issuing the edit.",
            reveal.lines.len()
        );
    }
    format!(
        "{header} Actual file content at those lines:\n{preview}\nVerify the content matches what you intend to touch, then re-issue the edit with the same {HL_FILE_PREFIX}path{HL_FILE_HASH_SEP}tag{HL_FILE_SUFFIX} header — a straight retry now succeeds without a re-read. If the content does NOT match, fix your line numbers."
    )
}

/// Display form of a deferred-block op header (`PUT 5*:`, `CUT 5*`, …).
pub fn block_op_form(op: BlockOp, line: usize) -> String {
    match op {
        BlockOp::Replace => format!("PUT {line}*:"),
        BlockOp::InsertAfter => format!("PUT >{line}*:"),
        BlockOp::Cut => format!("CUT {line}*"),
        BlockOp::PasteAfter => format!("PUT >{line}*"),
    }
}

fn block_op_plain(op: BlockOp, line: usize) -> String {
    match op {
        BlockOp::Replace => format!("PUT {line}:"),
        BlockOp::InsertAfter => format!("PUT >{line}:"),
        BlockOp::Cut => format!("CUT {line}"),
        BlockOp::PasteAfter => format!("PUT >{line}"),
    }
}

/// A block-op anchor resolved to a single line: line N is a bare statement.
pub fn block_single_line_message(
    line: usize,
    op: BlockOp,
    enclosing_block: Option<BlockSpan>,
) -> String {
    let plain = block_op_plain(op, line);
    let mut message = format!(
        "`{}` resolved a single-line block — line {line} is a bare statement, not the opening line of a multi-line construct. For only this statement use `{plain}`.",
        block_op_form(op, line)
    );
    if let Some(enc) = enclosing_block {
        message.push_str(&format!(
            " The nearest enclosing multi-line block begins at line {} and ends at line {}; use `{}` to target it.",
            enc.start,
            enc.end,
            block_op_form(op, enc.start)
        ));
    }
    message
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchored_context_marks_and_elides() {
        let lines: Vec<String> = (1..=12).map(|i| format!("l{i}")).collect();
        let rows = format_anchored_context(&[2, 10], &lines);
        assert_eq!(
            rows,
            [
                " 1:l1", "*2:l2", " 3:l3", " 4:l4", "...", " 8:l8", " 9:l9", "*10:l10", " 11:l11",
                " 12:l12"
            ]
        );
    }

    #[test]
    fn line_ranges_compress() {
        assert_eq!(
            format_line_ranges(&[7, 1, 2, 3, 4, 10, 11, 12]),
            "1-4, 7, 10-12"
        );
    }
}
