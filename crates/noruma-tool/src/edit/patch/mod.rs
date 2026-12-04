//! Port of omp's (v18.0.5) patch engine: the Codex `apply_patch` envelope and the single-file
//! diff applier behind it, with its fuzzy matching and indentation repair. Messages match omp
//! verbatim. The engine works through a [`FileSystem`] so callers can apply for real, in memory,
//! or into a staging overlay.

pub mod codex;
pub mod diff;
pub mod engine;
pub mod matching;
pub mod normalize;

#[cfg(test)]
mod tests;

pub use codex::{
    AffectedFiles, ApplyCodexPatchResult, apply_codex_patch, format_apply_codex_patch_summary,
    parse_apply_patch,
};
pub use diff::{
    DiffHunk, ParseError, PatchError, normalize_create_content, normalize_diff, parse_diff_hunks,
};
pub use engine::{
    ApplyPatchOptions, ApplyPatchResult, FileChange, FileSystem, MemoryFileSystem, Operation,
    OsFileSystem, PatchInput, apply_patch, resolve_to_cwd,
};
pub use matching::{
    ContextLineResult, ContextMatchStrategy, DEFAULT_FUZZY_THRESHOLD, SequenceMatchStrategy,
    SequenceSearchResult, find_closest_sequence_match, find_context_line, find_match,
    seek_sequence, similarity,
};
