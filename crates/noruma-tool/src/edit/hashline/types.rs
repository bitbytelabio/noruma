//! Pure data types shared across the hashline parser, applier, and patcher
//! (port of omp hashline `types.ts`). Nothing here touches a filesystem.

use std::collections::HashMap;
use std::fmt;

use super::mismatch::MismatchDetails;
use super::parser::InvalidAbsoluteRangeError;

/// A 1-indexed line anchor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Anchor {
    pub line: usize,
}

/// Where an insert lands relative to existing content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cursor {
    Bof,
    Eof,
    BeforeAnchor(Anchor),
    AfterAnchor(Anchor),
}

impl Cursor {
    /// The anchor of a `before_anchor` / `after_anchor` cursor.
    pub fn anchor(&self) -> Option<Anchor> {
        match self {
            Cursor::BeforeAnchor(a) | Cursor::AfterAnchor(a) => Some(*a),
            Cursor::Bof | Cursor::Eof => None,
        }
    }
}

/// A parsed `A.=B` inclusive line range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedRange {
    pub start: Anchor,
    pub end: Anchor,
}

impl ParsedRange {
    pub fn new(start: usize, end: usize) -> ParsedRange {
        ParsedRange {
            start: Anchor { line: start },
            end: Anchor { line: end },
        }
    }
}

/// Literal insertion (or replacement content when `replacement` is set).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InsertEdit {
    pub cursor: Cursor,
    pub text: String,
    pub line_num: usize,
    pub index: usize,
    /// New content for a deleted line (`mode: "replacement"`).
    pub replacement: bool,
    /// First line of the resolved block for inserts lowered from `PUT >N*:`; lets landing
    /// correction slide the body back across the block's trailing closers.
    pub block_start: Option<usize>,
}

/// Deletes one source line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeleteEdit {
    pub anchor: Anchor,
    pub line_num: usize,
    pub index: usize,
}

/// Clipboard capture of a range (`CUT N.=M @r`); lowers to per-line deletes at parse time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutEdit {
    pub range: ParsedRange,
    /// Named register; `None` is the batch-local anonymous register.
    pub register: Option<String>,
    pub line_num: usize,
    pub index: usize,
}

/// Where a paste lands: an insertion gap, or a span it replaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PasteTarget {
    Gap(Cursor),
    Span(ParsedRange),
}

/// Clipboard insertion or replacement (`PUT <N @r`, `PUT N.=M @r`, …).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PasteEdit {
    pub at: PasteTarget,
    pub register: Option<String>,
    pub line_num: usize,
    pub index: usize,
    pub block_start: Option<usize>,
}

/// Mode of a deferred block edit; `None` on [`BlockEdit`] is a block replacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockMode {
    InsertAfter,
    Cut,
    PasteAfter,
}

/// Deferred block edit (`PUT N*:`, `PUT >N*:`, `CUT N*`, register forms); its span is
/// resolved once file text and language are known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockEdit {
    pub anchor: Anchor,
    pub payloads: Vec<String>,
    pub mode: Option<BlockMode>,
    pub register: Option<String>,
    pub line_num: usize,
    pub index: usize,
}

/// A single low-level edit produced by the parser and consumed by the applier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Edit {
    Insert(InsertEdit),
    Delete(DeleteEdit),
    Cut(CutEdit),
    Paste(PasteEdit),
    Block(BlockEdit),
}

impl Edit {
    /// Patch-language line that produced this edit.
    pub fn line_num(&self) -> usize {
        match self {
            Edit::Insert(e) => e.line_num,
            Edit::Delete(e) => e.line_num,
            Edit::Cut(e) => e.line_num,
            Edit::Paste(e) => e.line_num,
            Edit::Block(e) => e.line_num,
        }
    }
}

/// File-level operation parsed from a section body (`REM` / `MV`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileOp {
    Rem,
    Move { dest: String },
}

/// Result of applying a parsed set of edits to a text body.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ApplyResult {
    pub text: String,
    /// First line (1-indexed) that changed; `None` for a no-op apply.
    pub first_changed_line: Option<usize>,
    /// Diagnostics from the parser, applier, or recovery.
    pub warnings: Vec<String>,
    /// Resolved spans for each block op, in patch order; empty when the apply did not match
    /// the tagged content or had no block ops.
    pub block_resolutions: Vec<BlockResolution>,
}

/// Optional hints for [`super::input::Patch::parse`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SplitOptions {
    /// Resolves absolute paths inside headers to cwd-relative form.
    pub cwd: Option<String>,
    /// Fallback path when the input lacks a `[PATH]` header but carries hashline ops.
    pub path: Option<String>,
}

/// Streaming-formatter knobs for [`super::stream::StreamHashLines`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamOptions {
    /// First line number (1-indexed).
    pub start_line: usize,
    /// Maximum formatted lines per chunk.
    pub max_chunk_lines: usize,
    /// Maximum UTF-8 bytes per chunk.
    pub max_chunk_bytes: usize,
}

impl Default for StreamOptions {
    fn default() -> Self {
        StreamOptions {
            start_line: 1,
            max_chunk_lines: 200,
            max_chunk_bytes: 64 * 1024,
        }
    }
}

/// Result of [`super::diff_preview::build_compact_diff_preview`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactDiffPreview {
    pub preview: String,
    pub added_lines: usize,
    pub removed_lines: usize,
}

/// Knobs for [`super::diff_preview::build_compact_diff_preview`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompactDiffOptions {
    /// Added lines kept on each side of a long added-run elision (default 2).
    pub max_added_run_context: Option<usize>,
    /// Back-compat alias for `max_added_run_context`.
    pub max_unchanged_run: Option<usize>,
}

/// Resolved 1-indexed inclusive line span of a block target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSpan {
    pub start: usize,
    pub end: usize,
}

/// Op kind of a deferred block edit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockOp {
    Replace,
    InsertAfter,
    Cut,
    PasteAfter,
}

/// One block-op anchor resolved to its concrete span, echoed so the model can catch an
/// anchor on the wrong opener.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockResolution {
    pub anchor_line: usize,
    pub start: usize,
    pub end: usize,
    pub op: BlockOp,
}

/// Request handed to a [`BlockResolver`].
#[derive(Clone, Copy, Debug)]
pub struct BlockResolverRequest<'a> {
    /// Target file path (language inferred by extension).
    pub path: &'a str,
    /// Full text the block resolves against (the snapshot the tag names).
    pub text: &'a str,
    /// 1-indexed line the block must begin on.
    pub line: usize,
}

/// Resolves a block-op anchor to the span of the syntactic block beginning on that line;
/// `None` for an unsupported language, invalid line, absent opener, or syntax error.
pub type BlockResolver = dyn Fn(&BlockResolverRequest<'_>) -> Option<BlockSpan> + Send + Sync;

/// Clipboard registers threaded through patch application. The anonymous register is
/// batch-local; named registers persist across calls when the host owns the clipboard.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Clipboard {
    /// Lines captured by the latest unlabeled `CUT` in this batch.
    pub lines: Option<Vec<String>>,
    /// Registers captured by `CUT … @name`.
    pub named: HashMap<String, Vec<String>>,
    /// Headers of unlabeled `CUT`s since the last unlabeled paste in this batch.
    pub pending_anon_cuts: Vec<String>,
}

/// Every failure the hashline pipeline reports. `Display` is the model-facing message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HashlineError {
    /// The section tag does not match the live file and recovery declined.
    Mismatch(Box<MismatchDetails>),
    /// A range whose absolute end precedes its start.
    InvalidAbsoluteRange(InvalidAbsoluteRangeError),
    /// Any other rejection of authored input or its application.
    Parse(String),
    /// A missing file (`File not found: PATH`).
    NotFound(String),
    /// A storage failure.
    Io(String),
}

impl HashlineError {
    /// Generic rejection carrying `message` verbatim.
    pub fn msg(message: impl Into<String>) -> HashlineError {
        HashlineError::Parse(message.into())
    }
}

impl fmt::Display for HashlineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HashlineError::Mismatch(d) => f.write_str(&d.format_message()),
            HashlineError::InvalidAbsoluteRange(e) => f.write_str(&e.message()),
            HashlineError::Parse(m) | HashlineError::Io(m) => f.write_str(m),
            HashlineError::NotFound(p) => write!(f, "File not found: {p}"),
        }
    }
}

impl std::error::Error for HashlineError {}

/// Shorthand for hashline results.
pub type HlResult<T> = Result<T, HashlineError>;
