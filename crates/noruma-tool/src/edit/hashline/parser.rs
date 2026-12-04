//! Token-driven state machine turning [`Token`]s into a flat list of [`Edit`]s (port of omp
//! hashline `parser.ts`).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::mem;
use std::sync::LazyLock;

use regex::Regex;

use super::format::{HL_PAYLOAD_REPLACE, HL_RANGE_SEP};
use super::messages::{
    AbsoluteRangeOp, BARE_BODY_AUTO_PIPED_WARNING, BARE_RANGE_AUTO_PUT_WARNING,
    COLON_ON_REGISTER_PUT, COLONLESS_PUT_TAKES_NO_BODY, COLONLESS_SPAN_PUT,
    CUT_COLON_IGNORED_WARNING, CUT_TAKES_NO_BODY, DIFF_OLD_ROWS_IGNORED_WARNING, EMPTY_INSERT,
    EMPTY_PUT_AUTO_CUT_WARNING, MINUS_BULLET_AUTO_PIPED_WARNING, MINUS_ROW_REJECTED,
    MOVE_TAKES_NO_BODY, READ_METADATA_IGNORED_WARNING, REGISTER_PUT_TAKES_NO_BODY,
    REM_TAKES_NO_BODY, REPLACE_PAIR_COALESCED_WARNING, SNAPSHOT_ROWS_AUTO_PUT_WARNING,
    invalid_absolute_range_message, json_string, literal_op_row_warning,
    repeated_snapshot_row_message,
};
use super::prefixes::{is_read_metadata_line, strip_one_leading_hashline_prefix};
use super::tokenizer::{BlockTarget, Token, TokenKind, Tokenizer, is_hunk_header_text};
use super::types::Cursor;
use super::types::{
    Anchor, BlockEdit, BlockMode, BlockSpan, CutEdit, DeleteEdit, Edit, FileOp, HashlineError,
    HlResult, InsertEdit, ParsedRange, PasteEdit, PasteTarget,
};

/// Bounds parser amplification before the target file's line count is known.
const MAX_EXPANDED_RANGE_LINES: usize = 100_000;

/// A range whose absolute end precedes its start, with the metadata for source-aware
/// diagnostic enrichment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvalidAbsoluteRangeError {
    /// Patch-language line holding the invalid header.
    pub patch_line: usize,
    pub start_line: usize,
    pub end_line: usize,
    pub op: AbsoluteRangeOp,
    pub register: Option<String>,
    /// Proven syntactic block beginning at `start_line`, when known.
    pub block: Option<BlockSpan>,
}

impl InvalidAbsoluteRangeError {
    /// The model-facing message.
    pub fn message(&self) -> String {
        invalid_absolute_range_message(
            self.patch_line,
            self.start_line,
            self.end_line,
            self.op,
            self.block,
            self.register.as_deref(),
        )
    }

    /// This error with a proven syntactic-block endpoint suggestion.
    pub fn with_block(&self, block: BlockSpan) -> InvalidAbsoluteRangeError {
        InvalidAbsoluteRangeError {
            block: Some(block),
            ..self.clone()
        }
    }
}

fn validate_range(
    range: &ParsedRange,
    line_num: usize,
    op: AbsoluteRangeOp,
    register: Option<&str>,
) -> HlResult<()> {
    if range.start.line < 1 || range.end.line < 1 {
        return Err(HashlineError::msg(format!(
            "line {line_num}: {} range endpoints must be positive safe integers; got {} and {}.",
            op.as_str(),
            range.start.line,
            range.end.line
        )));
    }
    if range.end.line < range.start.line {
        return Err(HashlineError::InvalidAbsoluteRange(
            InvalidAbsoluteRangeError {
                patch_line: line_num,
                start_line: range.start.line,
                end_line: range.end.line,
                op,
                register: register.map(str::to_owned),
                block: None,
            },
        ));
    }
    let span = range.end.line - range.start.line + 1;
    if span > MAX_EXPANDED_RANGE_LINES {
        return Err(HashlineError::msg(format!(
            "line {line_num}: {} range spans {span} lines; the maximum is {MAX_EXPANDED_RANGE_LINES}. Split it into smaller hunks.",
            op.as_str()
        )));
    }
    Ok(())
}

fn is_skippable_comment_line(line: &str) -> bool {
    line.trim_start().starts_with('#')
}

/// Body-row rejection for ops that take no `+TEXT` rows; `None` when the header promises one.
fn bodyless_target_message(target: &BlockTarget, had_colon: bool) -> Option<&'static str> {
    match target {
        BlockTarget::Cut { .. } | BlockTarget::CutBlock { .. } => Some(CUT_TAKES_NO_BODY),
        BlockTarget::Rem | BlockTarget::Move { .. } => None,
        t if t.register().is_some() => Some(REGISTER_PUT_TAKES_NO_BODY),
        _ if !had_colon => Some(COLONLESS_PUT_TAKES_NO_BODY),
        _ => None,
    }
}

static BARE_LITERAL_VALUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^\s*(?:"[^"]*"|'[^']*'|[-+]?[0-9]+(?:\.[0-9]+)?)\s*,?\s*$"#)
        .expect("fixed pattern compiles")
});
static TOP_LEVEL_SNAPSHOT_ROW_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*([1-9][0-9]*)[:|](.*)$").expect("fixed pattern compiles"));
static TOP_LEVEL_BARE_RANGE_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*([1-9][0-9]*)(?:\s|[-.=…])+([1-9][0-9]*)\s*:\s*$")
        .expect("fixed pattern compiles")
});
static MD_BULLET_ROW_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*- \S").expect("fixed pattern compiles"));
static UNIFIED_HUNK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^@@\s+[-+]?[0-9]+,[0-9]+\s+[-+]?[0-9]+,[0-9]+\s+@@")
        .expect("fixed pattern compiles")
});
static BARE_NUMBER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[1-9][0-9]*\s*$").expect("fixed pattern compiles"));
static BARE_RANGE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^([1-9][0-9]*)\s+(?:[1-9][0-9]*)\s*:?$").expect("fixed pattern compiles")
});

/// `Number.MAX_SAFE_INTEGER`-bounded parse of a captured line number.
fn safe_line(digits: &str) -> Option<usize> {
    digits
        .parse::<u64>()
        .ok()
        .filter(|&n| n < (1 << 53))
        .and_then(|n| usize::try_from(n).ok())
}

fn parse_top_level_snapshot_row(text: &str) -> Option<(usize, String)> {
    let caps = TOP_LEVEL_SNAPSHOT_ROW_RE.captures(text)?;
    Some((safe_line(&caps[1])?, caps[2].to_owned()))
}

fn parse_top_level_bare_range_header(text: &str) -> Option<ParsedRange> {
    let caps = TOP_LEVEL_BARE_RANGE_HEADER_RE.captures(text)?;
    Some(ParsedRange::new(safe_line(&caps[1])?, safe_line(&caps[2])?))
}

/// First 48 chars of `s` with `…` when longer (TS preview helper).
fn preview48(s: &str) -> String {
    if s.chars().count() > 48 {
        format!("{}…", s.chars().take(48).collect::<String>())
    } else {
        s.to_owned()
    }
}

fn detect_apply_patch_contamination(text: &str) -> Option<String> {
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    if [
        "*** Update File:",
        "*** Add File:",
        "*** Delete File:",
        "*** Move to:",
    ]
    .iter()
    .any(|p| trimmed.starts_with(p))
    {
        return Some(format!(
            "apply_patch sentinel {} is not valid in hashline. File sections start with `[path#HASH]` (no `Update File:` / `Add File:` keyword). Use `PUT N{HL_RANGE_SEP}M:`, `CUT N{HL_RANGE_SEP}M`, or `PUT <N:`/`PUT >N:` ops.",
            json_string(&preview48(trimmed))
        ));
    }
    if UNIFIED_HUNK_RE.is_match(trimmed) {
        return Some(format!(
            "unified-diff hunk header (`@@ -N,M +N,M @@`) is not valid in hashline. Use `PUT N{HL_RANGE_SEP}M:`, `CUT N{HL_RANGE_SEP}M`, or `PUT <N:`/`PUT >N:` ops."
        ));
    }
    if trimmed.starts_with("@@") {
        return Some(format!(
            "`@@`-bracketed hunk header {} is not valid in hashline. Drop the `@@ ... @@` brackets and write a header such as `PUT N{HL_RANGE_SEP}M:`.",
            json_string(&preview48(trimmed))
        ));
    }
    if BARE_NUMBER_RE.is_match(trimmed) {
        return Some(format!(
            "hunk headers need a verb and both endpoints. Use `PUT {trimmed}{HL_RANGE_SEP}{trimmed}:` to replace, or `CUT {trimmed}{HL_RANGE_SEP}{trimmed}` to delete."
        ));
    }
    if BARE_RANGE_RE.is_match(trimmed) {
        return Some(format!(
            "bare range hunk header {} is not valid. Hunk headers need a verb: use `PUT N{HL_RANGE_SEP}M:` or `CUT N{HL_RANGE_SEP}M`.",
            json_string(trimmed)
        ));
    }
    None
}

#[derive(Clone, Debug)]
struct PayloadRow {
    text: String,
    line_num: usize,
    bare: bool,
    minus: bool,
}

#[derive(Clone, Debug)]
struct Pending {
    target: BlockTarget,
    line_num: usize,
    payloads: Vec<PayloadRow>,
    /// Whether the header carried `:` — the promise that body rows follow.
    had_colon: bool,
    /// Blank rows after the body started; committed when a later non-blank row proves them
    /// interior, discarded on flush otherwise.
    deferred_blanks: Vec<PayloadRow>,
}

/// One parsed section body.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParseOutput {
    pub edits: Vec<Edit>,
    pub file_op: Option<FileOp>,
    pub warnings: Vec<String>,
}

fn warn_once(warnings: &mut Vec<String>, w: &str) {
    if !warnings.iter().any(|x| x == w) {
        warnings.push(w.to_owned());
    }
}

fn commit_deferred_blanks(pending: &mut Pending, warnings: &mut Vec<String>) {
    if pending.deferred_blanks.is_empty() {
        return;
    }
    warn_once(warnings, BARE_BODY_AUTO_PIPED_WARNING);
    pending.payloads.append(&mut pending.deferred_blanks);
}

/// Judges bare `-` body rows once the whole hunk body is known.
fn resolve_minus_rows(payloads: &mut Vec<PayloadRow>, warnings: &mut Vec<String>) -> HlResult<()> {
    let mut first_minus: Option<usize> = None;
    let mut all_bullet_shaped = true;
    let mut has_explicit = false;
    let mut has_explicit_bullet = false;
    for row in payloads.iter() {
        if row.minus {
            first_minus.get_or_insert(row.line_num);
            all_bullet_shaped &= MD_BULLET_ROW_RE.is_match(&row.text);
        } else if !row.bare {
            has_explicit = true;
            has_explicit_bullet |= MD_BULLET_ROW_RE.is_match(&row.text);
        }
    }
    let Some(first_minus) = first_minus else {
        return Ok(());
    };
    if all_bullet_shaped && (!has_explicit || has_explicit_bullet) {
        warn_once(warnings, MINUS_BULLET_AUTO_PIPED_WARNING);
        return Ok(());
    }
    if has_explicit && !all_bullet_shaped {
        payloads.retain(|r| !r.minus);
        warn_once(warnings, DIFF_OLD_ROWS_IGNORED_WARNING);
        return Ok(());
    }
    Err(HashlineError::msg(format!(
        "line {first_minus}: {MINUS_ROW_REJECTED}"
    )))
}

/// Strips one read-output `N:`/`N|` prefix from every bare row, only when all bare rows
/// carry one (a uniform set is the signature of pasted `Read` output) and the remainders are
/// not all lone literals (a numeric-keyed dict/YAML body).
fn strip_bare_prefixes_if_uniform(payloads: &mut [PayloadRow]) {
    let mut saw_bare = false;
    let mut all_literal_values = true;
    for row in payloads.iter() {
        if !row.bare || row.text.trim().is_empty() {
            continue;
        }
        saw_bare = true;
        let stripped = strip_one_leading_hashline_prefix(&row.text);
        if stripped == row.text {
            return;
        }
        all_literal_values &= BARE_LITERAL_VALUE_RE.is_match(&stripped);
    }
    if !saw_bare || all_literal_values {
        return;
    }
    for row in payloads.iter_mut() {
        if row.bare && !row.text.trim().is_empty() {
            row.text = strip_one_leading_hashline_prefix(&row.text).into_owned();
        }
    }
}

/// Feeds tokens and accumulates the section's edits, file op, and warnings.
#[derive(Debug, Default)]
pub struct Executor {
    edits: Vec<Edit>,
    warnings: Vec<String>,
    edit_index: usize,
    pending: Option<Pending>,
    file_op: Option<FileOp>,
    terminated: bool,
    skippable_comments: Vec<(usize, String)>,
    /// Source lines already recovered from top-level `N:TEXT` rows in this section.
    recovered_snapshot_lines: HashSet<usize>,
}

impl Executor {
    pub fn new() -> Executor {
        Executor::default()
    }

    fn consume_pending_skippable_comments(&mut self) -> HlResult<()> {
        if self.skippable_comments.is_empty() {
            return Ok(());
        }
        for (line_num, text) in mem::take(&mut self.skippable_comments) {
            self.handle_raw(&text, line_num)?;
        }
        Ok(())
    }

    pub fn feed(&mut self, token: Token) -> HlResult<()> {
        if self.terminated {
            return Ok(());
        }
        let line_num = token.line_num;
        match token.kind {
            TokenKind::EnvelopeBegin => self.consume_pending_skippable_comments(),
            TokenKind::EnvelopeEnd => {
                self.consume_pending_skippable_comments()?;
                self.terminated = true;
                Ok(())
            }
            TokenKind::Abort => {
                self.terminated = true;
                Ok(())
            }
            TokenKind::Header { .. } => {
                self.consume_pending_skippable_comments()?;
                self.flush_pending()
            }
            TokenKind::Blank => {
                self.consume_pending_skippable_comments()?;
                self.handle_blank("", line_num);
                Ok(())
            }
            TokenKind::PayloadLiteral { text } => {
                self.consume_pending_skippable_comments()?;
                self.handle_literal_payload(text, line_num)
            }
            TokenKind::Raw { text } => {
                if self.pending.is_none() && is_skippable_comment_line(&text) {
                    self.skippable_comments.push((line_num, text));
                    return Ok(());
                }
                self.consume_pending_skippable_comments()?;
                self.handle_raw(&text, line_num)
            }
            TokenKind::OpBlock { target, had_colon } => {
                self.skippable_comments.clear();
                self.handle_op(target, had_colon, line_num)
            }
        }
    }

    fn handle_op(&mut self, target: BlockTarget, had_colon: bool, line_num: usize) -> HlResult<()> {
        match &target {
            BlockTarget::Replace { range, register } => {
                validate_range(
                    range,
                    line_num,
                    AbsoluteRangeOp::Replace,
                    register.as_deref(),
                )?;
            }
            BlockTarget::Cut { range, register } => {
                validate_range(range, line_num, AbsoluteRangeOp::Cut, register.as_deref())?;
            }
            _ => {}
        }
        // `:` exclusively promises body rows.
        if had_colon
            && matches!(
                target,
                BlockTarget::Cut { .. } | BlockTarget::CutBlock { .. }
            )
        {
            warn_once(&mut self.warnings, CUT_COLON_IGNORED_WARNING);
        }
        if had_colon && target.register().is_some() {
            return Err(HashlineError::msg(format!(
                "line {line_num}: {COLON_ON_REGISTER_PUT}"
            )));
        }
        match target {
            BlockTarget::Rem => {
                self.flush_pending()?;
                self.set_file_op(FileOp::Rem, line_num)
            }
            BlockTarget::Move { dest } => {
                self.flush_pending()?;
                self.set_file_op(FileOp::Move { dest }, line_num)
            }
            target => {
                self.flush_pending()?;
                self.pending = Some(Pending {
                    target,
                    line_num,
                    payloads: Vec::new(),
                    had_colon,
                    deferred_blanks: Vec::new(),
                });
                Ok(())
            }
        }
    }

    /// Finishes the section: flushes the pending op and validates the result.
    pub fn end(&mut self) -> HlResult<ParseOutput> {
        self.consume_pending_skippable_comments()?;
        self.flush_pending()?;
        self.finish()
    }

    /// Streaming-tolerant [`Executor::end`]: an in-flight op still awaiting body rows is
    /// dropped instead of emitting a phantom empty edit.
    pub fn end_streaming(&mut self) -> HlResult<ParseOutput> {
        self.consume_pending_skippable_comments()?;
        let complete = self
            .pending
            .as_ref()
            .is_some_and(|p| !p.payloads.is_empty() || is_complete_bodyless_op(p));
        if complete {
            self.flush_pending()?;
        } else {
            self.pending = None;
        }
        self.finish()
    }

    fn finish(&mut self) -> HlResult<ParseOutput> {
        self.validate_file_op()?;
        self.normalize_overlapping_ranges()?;
        Ok(ParseOutput {
            edits: mem::take(&mut self.edits),
            file_op: self.file_op.clone(),
            warnings: self.warnings.clone(),
        })
    }

    pub fn reset(&mut self) {
        self.edits.clear();
        self.warnings.clear();
        self.edit_index = 0;
        self.pending = None;
        self.file_op = None;
        self.skippable_comments.clear();
        self.terminated = false;
    }

    fn set_file_op(&mut self, file_op: FileOp, line_num: usize) -> HlResult<()> {
        if self.file_op.is_some() {
            return Err(HashlineError::msg(format!(
                "line {line_num}: only one file-level op (`REM` or `MV`) per section. Merge them under one header."
            )));
        }
        if file_op == FileOp::Rem && !self.edits.is_empty() {
            return Err(HashlineError::msg(format!(
                "line {line_num}: {REM_TAKES_NO_BODY}"
            )));
        }
        self.file_op = Some(file_op);
        Ok(())
    }

    fn validate_file_op(&self) -> HlResult<()> {
        if self.file_op == Some(FileOp::Rem) && !self.edits.is_empty() {
            return Err(HashlineError::msg(
                "`REM` deletes the whole file and cannot be combined with line ops.",
            ));
        }
        Ok(())
    }

    fn normalize_overlapping_ranges(&mut self) -> HlResult<()> {
        struct ConcreteHunk {
            line_num: usize,
            source_lines: BTreeSet<usize>,
            clipboard_dependent: bool,
        }
        let mut hunks: Vec<ConcreteHunk> = Vec::new();
        let mut by_line_num: HashMap<usize, usize> = HashMap::new();
        let mut hunk_for = |hunks: &mut Vec<ConcreteHunk>, line_num: usize| -> usize {
            *by_line_num.entry(line_num).or_insert_with(|| {
                hunks.push(ConcreteHunk {
                    line_num,
                    source_lines: BTreeSet::new(),
                    clipboard_dependent: false,
                });
                hunks.len() - 1
            })
        };
        for edit in &self.edits {
            match edit {
                Edit::Cut(c) => {
                    let h = hunk_for(&mut hunks, c.line_num);
                    hunks[h].clipboard_dependent = true;
                }
                Edit::Paste(PasteEdit {
                    at: PasteTarget::Span(range),
                    line_num,
                    ..
                }) => {
                    let h = hunk_for(&mut hunks, *line_num);
                    hunks[h].clipboard_dependent = true;
                    hunks[h]
                        .source_lines
                        .extend(range.start.line..=range.end.line);
                }
                Edit::Delete(d) => {
                    let h = hunk_for(&mut hunks, d.line_num);
                    hunks[h].source_lines.insert(d.anchor.line);
                }
                _ => {}
            }
        }

        let mut owner_by_line: HashMap<usize, usize> = HashMap::new();
        let mut dropped: HashSet<usize> = HashSet::new();
        for hi in 0..hunks.len() {
            if hunks[hi].source_lines.is_empty() {
                continue;
            }
            let mut overlaps: Vec<usize> = Vec::new();
            let mut first_overlap: Option<usize> = None;
            for line in &hunks[hi].source_lines {
                let Some(&owner) = owner_by_line.get(line) else {
                    continue;
                };
                if !overlaps.contains(&owner) {
                    overlaps.push(owner);
                }
                first_overlap.get_or_insert(*line);
            }
            if overlaps.is_empty() {
                for &line in &hunks[hi].source_lines {
                    owner_by_line.insert(line, hi);
                }
                continue;
            }
            let previous = (overlaps.len() == 1).then(|| overlaps[0]);
            if let Some(p) = previous
                && hunks[p].source_lines == hunks[hi].source_lines
                && !hunks[p].clipboard_dependent
            {
                dropped.insert(hunks[p].line_num);
                for line in &hunks[p].source_lines {
                    if owner_by_line.get(line) == Some(&p) {
                        owner_by_line.remove(line);
                    }
                }
                for &line in &hunks[hi].source_lines {
                    owner_by_line.insert(line, hi);
                }
                warn_once(&mut self.warnings, REPLACE_PAIR_COALESCED_WARNING);
                continue;
            }
            let on = previous.map_or("an earlier line".to_owned(), |p| {
                hunks[p].line_num.to_string()
            });
            return Err(HashlineError::msg(format!(
                "line {}: anchor line {} is already targeted by another hunk on line {on}. Issue ONE hunk per range; payload is only the final desired content, never a before/after pair.",
                hunks[hi].line_num,
                first_overlap.unwrap_or_default()
            )));
        }
        if !dropped.is_empty() {
            self.edits.retain(|e| !dropped.contains(&e.line_num()));
        }
        Ok(())
    }

    fn handle_literal_payload(&mut self, text: String, line_num: usize) -> HlResult<()> {
        let Some(pending) = self.pending.as_mut() else {
            if self.file_op.is_some() {
                return Err(HashlineError::msg(format!(
                    "line {line_num}: {MOVE_TAKES_NO_BODY}"
                )));
            }
            return Err(HashlineError::msg(format!(
                "line {line_num}: payload line has no preceding hunk header. Got {}.",
                json_string(&format!("{HL_PAYLOAD_REPLACE}{text}"))
            )));
        };
        if let Some(msg) = bodyless_target_message(&pending.target, pending.had_colon) {
            return Err(HashlineError::msg(format!("line {line_num}: {msg}")));
        }
        commit_deferred_blanks(pending, &mut self.warnings);
        // A `+`-prefixed op is literal text; name it the moment it lands in the file.
        if is_hunk_header_text(&text) {
            self.warnings.push(literal_op_row_warning(line_num, &text));
        }
        pending.payloads.push(PayloadRow {
            text,
            line_num,
            bare: false,
            minus: false,
        });
        Ok(())
    }

    fn handle_raw(&mut self, text: &str, line_num: usize) -> HlResult<()> {
        if self.pending.is_none() && is_read_metadata_line(text) {
            warn_once(&mut self.warnings, READ_METADATA_IGNORED_WARNING);
            return Ok(());
        }
        if let Some(c) = detect_apply_patch_contamination(text) {
            return Err(HashlineError::msg(format!("line {line_num}: {c}")));
        }
        if self.file_op.is_some() {
            return Err(HashlineError::msg(format!(
                "line {line_num}: {MOVE_TAKES_NO_BODY}"
            )));
        }
        if let Some(pending) = self.pending.as_mut() {
            if text.trim().is_empty() {
                self.handle_blank(text, line_num);
                return Ok(());
            }
            if let Some(msg) = bodyless_target_message(&pending.target, pending.had_colon) {
                return Err(HashlineError::msg(format!("line {line_num}: {msg}")));
            }
            // `-` rows are judged at flush time, once the whole body is visible.
            let minus = text.trim_start().starts_with('-');
            if !minus {
                warn_once(&mut self.warnings, BARE_BODY_AUTO_PIPED_WARNING);
            }
            commit_deferred_blanks(pending, &mut self.warnings);
            // Read-output prefix stripping is deferred to flush: a bare `N:text` row is only
            // a paste artifact when every bare row in the hunk carries one.
            pending.payloads.push(PayloadRow {
                text: text.to_owned(),
                line_num,
                bare: true,
                minus,
            });
            return Ok(());
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        if let Some(range) = parse_top_level_bare_range_header(text) {
            validate_range(&range, line_num, AbsoluteRangeOp::Replace, None)?;
            self.pending = Some(Pending {
                target: BlockTarget::Replace {
                    range,
                    register: None,
                },
                line_num,
                payloads: Vec::new(),
                had_colon: true,
                deferred_blanks: Vec::new(),
            });
            warn_once(&mut self.warnings, BARE_RANGE_AUTO_PUT_WARNING);
            return Ok(());
        }
        if let Some((line, row_text)) = parse_top_level_snapshot_row(text) {
            // A repeated number is a body written under one number, never a set of
            // single-line replacements; collapsing it would drop rows.
            if !self.recovered_snapshot_lines.insert(line) {
                return Err(HashlineError::msg(format!(
                    "line {line_num}: {}",
                    repeated_snapshot_row_message(line)
                )));
            }
            let range = ParsedRange::new(line, line);
            validate_range(&range, line_num, AbsoluteRangeOp::Replace, None)?;
            self.push_insert(
                Cursor::BeforeAnchor(Anchor { line }),
                row_text,
                line_num,
                true,
            );
            self.push_delete_range(range, line_num);
            warn_once(&mut self.warnings, SNAPSHOT_ROWS_AUTO_PUT_WARNING);
            return Ok(());
        }
        Err(HashlineError::msg(format!(
            "line {line_num}: payload line has no preceding hunk header. Use `PUT N{HL_RANGE_SEP}M:`, `CUT N{HL_RANGE_SEP}M`, or `PUT <N:`/`PUT >N:` above the body. Got {}.",
            json_string(text)
        )))
    }

    /// Defers a blank row inside a hunk body: interior blanks are content, blanks before the
    /// body or trailing into the next op are layout.
    fn handle_blank(&mut self, text: &str, line_num: usize) {
        let Some(pending) = self.pending.as_mut() else {
            return;
        };
        if bodyless_target_message(&pending.target, pending.had_colon).is_some()
            || pending.payloads.is_empty()
        {
            return;
        }
        pending.deferred_blanks.push(PayloadRow {
            text: text.to_owned(),
            line_num,
            bare: true,
            minus: false,
        });
    }

    fn next_index(&mut self) -> usize {
        let i = self.edit_index;
        self.edit_index += 1;
        i
    }

    fn push_insert(&mut self, cursor: Cursor, text: String, line_num: usize, replacement: bool) {
        let index = self.next_index();
        self.edits.push(Edit::Insert(InsertEdit {
            cursor,
            text,
            line_num,
            index,
            replacement,
            block_start: None,
        }));
    }

    fn push_delete_range(&mut self, range: ParsedRange, line_num: usize) {
        for line in range.start.line..=range.end.line {
            let index = self.next_index();
            self.edits.push(Edit::Delete(DeleteEdit {
                anchor: Anchor { line },
                line_num,
                index,
            }));
        }
    }

    fn push_cut(&mut self, range: ParsedRange, line_num: usize, register: Option<String>) {
        let index = self.next_index();
        self.edits.push(Edit::Cut(CutEdit {
            range,
            register,
            line_num,
            index,
        }));
        // Capture before the per-line deletes apply; keeping deletes low-level preserves
        // overlap validation and recovery remapping.
        self.push_delete_range(range, line_num);
    }

    fn push_paste(&mut self, at: PasteTarget, register: Option<String>, line_num: usize) {
        let index = self.next_index();
        self.edits.push(Edit::Paste(PasteEdit {
            at,
            register,
            line_num,
            index,
            block_start: None,
        }));
    }

    fn push_block(
        &mut self,
        anchor: Anchor,
        payloads: &[PayloadRow],
        line_num: usize,
        mode: Option<BlockMode>,
        register: Option<String>,
    ) {
        let index = self.next_index();
        self.edits.push(Edit::Block(BlockEdit {
            anchor,
            payloads: payloads.iter().map(|p| p.text.clone()).collect(),
            mode,
            register,
            line_num,
            index,
        }));
    }

    fn emit_payload_rows(
        &mut self,
        cursor: Cursor,
        payloads: Vec<PayloadRow>,
        line_num: usize,
        replacement: bool,
    ) {
        for p in payloads {
            self.push_insert(cursor, p.text, line_num, replacement);
        }
    }

    fn flush_pending(&mut self) -> HlResult<()> {
        let Some(pending) = self.pending.take() else {
            return Ok(());
        };
        let Pending {
            target,
            line_num,
            mut payloads,
            had_colon,
            ..
        } = pending;
        resolve_minus_rows(&mut payloads, &mut self.warnings)?;
        strip_bare_prefixes_if_uniform(&mut payloads);
        match target {
            BlockTarget::Rem | BlockTarget::Move { .. } => Ok(()),
            BlockTarget::Cut { range, register } => {
                self.push_cut(range, line_num, register);
                Ok(())
            }
            BlockTarget::CutBlock { anchor, register } => {
                self.push_block(anchor, &[], line_num, Some(BlockMode::Cut), register);
                Ok(())
            }
            // Span targets: the anonymous register never pastes over a span (too easy to fire
            // by forgetting `:` + body on a replace).
            BlockTarget::Replace { range, register } => {
                if register.is_some() {
                    self.push_paste(PasteTarget::Span(range), register, line_num);
                    return Ok(());
                }
                if payloads.is_empty() {
                    if !had_colon {
                        return Err(HashlineError::msg(format!(
                            "line {line_num}: {COLONLESS_SPAN_PUT}"
                        )));
                    }
                    self.push_delete_range(range, line_num);
                    warn_once(&mut self.warnings, EMPTY_PUT_AUTO_CUT_WARNING);
                    return Ok(());
                }
                self.emit_payload_rows(Cursor::BeforeAnchor(range.start), payloads, line_num, true);
                self.push_delete_range(range, line_num);
                Ok(())
            }
            BlockTarget::Block { anchor, register } => {
                if register.is_some() {
                    self.push_block(anchor, &[], line_num, None, register);
                    return Ok(());
                }
                if payloads.is_empty() {
                    if !had_colon {
                        return Err(HashlineError::msg(format!(
                            "line {line_num}: {COLONLESS_SPAN_PUT}"
                        )));
                    }
                    self.push_block(anchor, &[], line_num, None, None);
                    warn_once(&mut self.warnings, EMPTY_PUT_AUTO_CUT_WARNING);
                    return Ok(());
                }
                self.push_block(anchor, &payloads, line_num, None, None);
                Ok(())
            }
            BlockTarget::InsertAfterBlock { anchor, register } => {
                if register.is_some() || (!had_colon && payloads.is_empty()) {
                    self.push_block(anchor, &[], line_num, Some(BlockMode::PasteAfter), register);
                    return Ok(());
                }
                if payloads.is_empty() {
                    return Err(HashlineError::msg(format!(
                        "line {line_num}: {EMPTY_INSERT}"
                    )));
                }
                self.push_block(
                    anchor,
                    &payloads,
                    line_num,
                    Some(BlockMode::InsertAfter),
                    None,
                );
                Ok(())
            }
            BlockTarget::InsertBefore { anchor, register } => self.flush_gap(
                Cursor::BeforeAnchor(anchor),
                register,
                payloads,
                had_colon,
                line_num,
            ),
            BlockTarget::InsertAfter { anchor, register } => self.flush_gap(
                Cursor::AfterAnchor(anchor),
                register,
                payloads,
                had_colon,
                line_num,
            ),
            BlockTarget::Bof { register } => {
                self.flush_gap(Cursor::Bof, register, payloads, had_colon, line_num)
            }
            BlockTarget::Eof { register } => {
                self.flush_gap(Cursor::Eof, register, payloads, had_colon, line_num)
            }
        }
    }

    /// Gap targets: body inserts, register pastes, and the colonless bodyless form is an
    /// anonymous paste.
    fn flush_gap(
        &mut self,
        cursor: Cursor,
        register: Option<String>,
        payloads: Vec<PayloadRow>,
        had_colon: bool,
        line_num: usize,
    ) -> HlResult<()> {
        if register.is_some() || (!had_colon && payloads.is_empty()) {
            self.push_paste(PasteTarget::Gap(cursor), register, line_num);
            return Ok(());
        }
        if payloads.is_empty() {
            return Err(HashlineError::msg(format!(
                "line {line_num}: {EMPTY_INSERT}"
            )));
        }
        self.emit_payload_rows(cursor, payloads, line_num, false);
        Ok(())
    }
}

/// A payload-less pending op that is already complete and safe to flush at the end of a
/// streaming parse.
fn is_complete_bodyless_op(pending: &Pending) -> bool {
    match &pending.target {
        BlockTarget::Cut { .. } | BlockTarget::CutBlock { .. } => true,
        BlockTarget::Rem | BlockTarget::Move { .. } => false,
        t if t.register().is_some() => true,
        _ if pending.had_colon => false,
        BlockTarget::InsertBefore { .. }
        | BlockTarget::InsertAfter { .. }
        | BlockTarget::InsertAfterBlock { .. }
        | BlockTarget::Bof { .. }
        | BlockTarget::Eof { .. } => true,
        BlockTarget::Replace { .. } | BlockTarget::Block { .. } => false,
    }
}

fn run(diff: &str, streaming: bool) -> HlResult<ParseOutput> {
    let mut tokenizer = Tokenizer::new();
    let mut executor = Executor::new();
    for token in tokenizer.feed(diff)? {
        executor.feed(token)?;
    }
    for token in tokenizer.end() {
        executor.feed(token)?;
    }
    if streaming {
        executor.end_streaming()
    } else {
        executor.end()
    }
}

/// Parses one section body.
pub fn parse_patch(diff: &str) -> HlResult<ParseOutput> {
    run(diff, false)
}

/// Streaming-tolerant [`parse_patch`] for incremental previews.
pub fn parse_patch_streaming(diff: &str) -> HlResult<ParseOutput> {
    run(diff, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replace_lowers_to_inserts_and_deletes() {
        let out = parse_patch("PUT 2.=3:\n+a\n+b").expect("parses");
        assert_eq!(out.edits.len(), 4);
        assert!(matches!(&out.edits[0], Edit::Insert(i) if i.replacement && i.text == "a"));
        assert!(matches!(&out.edits[3], Edit::Delete(d) if d.anchor.line == 3));
    }

    #[test]
    fn inverted_range_is_invalid_absolute_range() {
        let err = parse_patch("PUT 5.=2:\n+x").expect_err("inverted");
        assert!(matches!(err, HashlineError::InvalidAbsoluteRange(_)));
        assert!(
            err.to_string()
                .starts_with("line 1: Invalid absolute range: start 5, end 2.")
        );
    }

    #[test]
    fn duplicate_exact_ranges_keep_last() {
        let out = parse_patch("PUT 2.=2:\n+a\nPUT 2.=2:\n+b").expect("parses");
        assert_eq!(out.warnings, [REPLACE_PAIR_COALESCED_WARNING]);
        assert!(matches!(&out.edits[0], Edit::Insert(i) if i.text == "b"));
    }

    #[test]
    fn overlapping_ranges_rejected() {
        let err = parse_patch("PUT 2.=3:\n+a\nPUT 3.=4:\n+b").expect_err("overlap");
        assert!(
            err.to_string()
                .contains("anchor line 3 is already targeted by another hunk on line 1")
        );
    }

    #[test]
    fn markdown_minus_rows_kept() {
        let out = parse_patch("PUT >2:\n- a\n- b").expect("parses");
        assert_eq!(out.warnings, [MINUS_BULLET_AUTO_PIPED_WARNING]);
        assert_eq!(out.edits.len(), 2);
    }
}
