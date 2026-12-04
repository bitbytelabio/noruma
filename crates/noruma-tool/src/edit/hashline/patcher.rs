//! High-level patch orchestrator (port of omp hashline `patcher.ts`).
//!
//! Reads each section's file through a [`Filesystem`], strips the BOM and normalizes line
//! endings, validates the section tag (with [`Recovery`]), applies the edits, and writes the
//! result back. [`Patcher::apply`] prepares every section in memory before any write, so a
//! batch fails as a whole on any authored-input problem.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use super::apply::{ApplyEditsOptions, apply_edits};
use super::block::{OnUnresolved, ResolveBlockEditsOptions, has_block_edit, resolve_block_edits};
use super::clipboard::{
    commit_clipboard, fork_clipboard, start_clipboard_batch, validate_clipboard_sequence,
};
use super::format::{compute_file_hash, format_hashline_header};
use super::fs::{Filesystem, is_not_found};
use super::input::{Patch, PatchSection, has_anchor_scoped_edit};
use super::messages::{
    HEADTAIL_DRIFT_WARNING, RevealedLine, UnseenLinesReveal, missing_snapshot_tag_message,
    path_recovered_from_tag_message, unseen_lines_message, write_drift_warning,
};
use super::mismatch::MismatchDetails;
use super::normalize::{BOM, detect_line_ending, normalize_to_lf, restore_line_endings, strip_bom};
use super::parser::ParseOutput;
use super::recovery::{Recovery, RecoveryArgs};
use super::snapshots::{InMemorySnapshotStore, Snapshot};
use super::types::{
    ApplyResult, BlockResolution, BlockResolver, BlockResolverRequest, Clipboard, Edit, FileOp,
    HashlineError, HlResult,
};

/// Unseen anchor lines whose content is inlined into a rejection.
const SEEN_LINE_REVEAL_CAP: usize = 40;
/// Per-revealed-line character cap; a longer line marks the whole reveal truncated.
const SEEN_LINE_REVEAL_MAX_COLUMNS: usize = 512;

/// Wiring for a [`Patcher`].
pub struct PatcherOptions<'a> {
    pub fs: &'a dyn Filesystem,
    /// Store that minted and resolves section tags.
    pub snapshots: &'a InMemorySnapshotStore,
    /// Resolves `N*` block anchors; block edits reject without one.
    pub block_resolver: Option<&'a BlockResolver>,
    /// Reject anchored edits on lines the tag's producer never displayed.
    pub enforce_seen_lines: bool,
    /// Host-owned register persisting named registers across batches.
    pub clipboard: Option<&'a mut Clipboard>,
}

/// What a section did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SectionOp {
    Create,
    Update,
    Delete,
    Noop,
}

/// Per-section result of [`Patcher::apply`] / [`Patcher::commit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchSectionResult {
    /// Section path (as authored, after cwd resolution); the destination for a move.
    pub path: String,
    /// Filesystem-canonical key.
    pub canonical_path: String,
    pub op: SectionOp,
    /// Pre-edit text (LF, no BOM).
    pub before: String,
    /// Post-edit text (LF, no BOM).
    pub after: String,
    /// `after` with the original BOM and line ending restored.
    pub persisted: String,
    /// What the filesystem reports it wrote.
    pub written: String,
    /// Tag of the content that landed.
    pub file_hash: String,
    /// `[path#tag]` of the post-edit content.
    pub header: String,
    pub first_changed_line: Option<usize>,
    pub warnings: Vec<String>,
    /// Destination when the section moves the file.
    pub move_dest: Option<String>,
    /// Resolved block spans (only when the apply matched the tagged content).
    pub block_resolutions: Vec<BlockResolution>,
}

/// Result of [`Patcher::apply`], one entry per section in patch order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatcherApplyResult {
    pub sections: Vec<PatchSectionResult>,
}

/// A section read, validated, and applied in memory, ready for [`Patcher::commit`].
#[derive(Clone, Debug)]
pub struct PreparedSection {
    pub section: PatchSection,
    pub canonical_path: String,
    pub exists: bool,
    pub raw_content: String,
    pub bom: &'static str,
    pub line_ending: &'static str,
    pub normalized: String,
    pub apply_result: ApplyResult,
    pub parse_warnings: Vec<String>,
    pub file_op: Option<FileOp>,
}

impl PreparedSection {
    /// The apply produced no change and there is no file op.
    pub fn is_noop(&self) -> bool {
        self.file_op.is_none() && self.apply_result.text == self.normalized
    }
}

struct ReadResult {
    exists: bool,
    raw: String,
}

fn assert_unique_canonical_paths(prepared: &[PreparedSection]) -> HlResult<()> {
    let mut seen: HashMap<&str, &str> = HashMap::new();
    for entry in prepared {
        if let Some(previous) = seen.insert(&entry.canonical_path, &entry.section.path) {
            return Err(HashlineError::msg(format!(
                "Multiple hashline sections resolve to the same file ({previous} and {}). Merge their ops under one header before applying.",
                entry.section.path
            )));
        }
    }
    Ok(())
}

fn noop_error(path: &str) -> HashlineError {
    HashlineError::msg(format!(
        "Edits to {path} resulted in no changes being made."
    ))
}

fn basename(p: &str) -> Option<&str> {
    Path::new(p).file_name().and_then(|n| n.to_str())
}

/// Wires a filesystem and snapshot store to the parsing and applying core.
pub struct Patcher<'a> {
    pub fs: &'a dyn Filesystem,
    pub snapshots: &'a InMemorySnapshotStore,
    pub recovery: Recovery<'a>,
    pub block_resolver: Option<&'a BlockResolver>,
    pub clipboard: Option<&'a mut Clipboard>,
    enforce_seen_lines: bool,
}

impl<'a> Patcher<'a> {
    pub fn new(options: PatcherOptions<'a>) -> Patcher<'a> {
        Patcher {
            fs: options.fs,
            snapshots: options.snapshots,
            recovery: Recovery::new(options.snapshots),
            block_resolver: options.block_resolver,
            clipboard: options.clipboard,
            enforce_seen_lines: options.enforce_seen_lines,
        }
    }

    /// Applies every section: all are prepared in memory before any write. A host clipboard
    /// receives the named registers of each landed section.
    pub fn apply(&mut self, patch: &Patch) -> HlResult<PatcherApplyResult> {
        let mut clipboard = start_clipboard_batch(self.clipboard.as_deref());
        if let [section] = patch.sections.as_slice() {
            let prepared = self.prepare(section, &mut clipboard)?;
            let result = self.commit(&prepared)?;
            if let Some(host) = self.clipboard.as_deref_mut() {
                commit_clipboard(&clipboard, host);
            }
            return Ok(PatcherApplyResult {
                sections: vec![result],
            });
        }
        let mut prepared = Vec::with_capacity(patch.sections.len());
        // Register state after each prepare: commits are not atomic, so the host register
        // must reflect exactly the landed prefix.
        let mut states = Vec::with_capacity(patch.sections.len());
        for section in &patch.sections {
            prepared.push(self.prepare(section, &mut clipboard)?);
            states.push(fork_clipboard(Some(&clipboard)));
        }
        assert_unique_canonical_paths(&prepared)?;
        if let Some(noop) = prepared.iter().find(|p| p.is_noop()) {
            return Err(noop_error(&noop.section.path));
        }
        let mut results = Vec::with_capacity(prepared.len());
        for (index, entry) in prepared.iter().enumerate() {
            match self.commit(entry) {
                Ok(r) => results.push(r),
                Err(e) => {
                    let written: Vec<&str> = prepared[..index]
                        .iter()
                        .map(|p| p.section.path.as_str())
                        .collect();
                    let not_written: Vec<&str> = prepared[index + 1..]
                        .iter()
                        .map(|p| p.section.path.as_str())
                        .collect();
                    let mut message = format!("Failed to write {}: {e}", entry.section.path);
                    if !written.is_empty() {
                        message.push_str(&format!(
                            " Sections already written: {}.",
                            written.join(", ")
                        ));
                    }
                    if !not_written.is_empty() {
                        message.push_str(&format!(
                            " Sections not written: {}.",
                            not_written.join(", ")
                        ));
                    }
                    return Err(HashlineError::Io(message));
                }
            }
            if let Some(host) = self.clipboard.as_deref_mut() {
                commit_clipboard(&states[index], host);
            }
        }
        Ok(PatcherApplyResult { sections: results })
    }

    /// Dry run: read, parse, validate, and apply in memory; nothing is written.
    pub fn preflight(&self, patch: &Patch) -> HlResult<()> {
        let mut clipboard = start_clipboard_batch(self.clipboard.as_deref());
        let mut prepared = Vec::with_capacity(patch.sections.len());
        for section in &patch.sections {
            prepared.push(self.prepare(section, &mut clipboard)?);
        }
        assert_unique_canonical_paths(&prepared)?;
        match prepared.iter().find(|p| p.is_noop()) {
            Some(noop) => Err(noop_error(&noop.section.path)),
            None => Ok(()),
        }
    }

    fn parse_with_range_diagnostics(&self, section: &PatchSection) -> HlResult<ParseOutput> {
        let err = match section.parse() {
            Err(HashlineError::InvalidAbsoluteRange(e)) => e,
            other => return other,
        };
        let Some(resolver) = self.block_resolver else {
            return Err(HashlineError::InvalidAbsoluteRange(err));
        };
        // Source-aware enrichment is best-effort; the parser error stays authoritative.
        let span = self
            .try_read(&section.path)
            .ok()
            .filter(|r| r.exists)
            .and_then(|r| {
                let text = normalize_to_lf(strip_bom(&r.raw).text).into_owned();
                resolver(&BlockResolverRequest {
                    path: &section.path,
                    text: &text,
                    line: err.start_line,
                })
            });
        Err(HashlineError::InvalidAbsoluteRange(match span {
            Some(s) if s.start == err.start_line && s.end > s.start => err.with_block(s),
            _ => err,
        }))
    }

    /// Reads a section's file, parses it, validates the tag (with recovery), and applies the
    /// edits in memory. `clipboard` is the batch register shared across sections.
    pub fn prepare(
        &self,
        section: &PatchSection,
        clipboard: &mut Clipboard,
    ) -> HlResult<PreparedSection> {
        let parsed = self.parse_with_range_diagnostics(section)?;
        let mut parse_warnings = parsed.warnings.clone();
        let file_op = parsed.file_op.clone();
        let Some(tag) = section.file_hash.clone() else {
            return Err(HashlineError::msg(missing_snapshot_tag_message(
                &section.path,
            )));
        };

        let mut target = section.clone();
        let mut canonical = self.fs.canonical(&target.path);
        let mut read = self.try_read(&target.path)?;

        // Path recovery: the authored path is missing, but its filename and tag may name a
        // file read this session. Runs before the write gate so a recoverable path is
        // rebound to its real location instead of rejected against the literal one.
        if !read.exists
            && let Some((recovered, recovered_canonical)) =
                self.recover_section_path_from_tag(&target, &canonical)
            && self
                .fs
                .allow_tag_path_recovery(&target.path, &recovered.path)
        {
            parse_warnings.push(path_recovered_from_tag_message(
                &target.path,
                &recovered.path,
                &tag,
            ));
            target = recovered;
            canonical = recovered_canonical;
            read = self.try_read(&target.path)?;
        }

        self.fs.preflight_write(&target.path, file_op.as_ref())?;
        if !read.exists {
            return Err(HashlineError::msg(format!(
                "File not found: {}. Use the Write tool to create new files.",
                target.path
            )));
        }
        if let Some(FileOp::Move { dest }) = &file_op
            && self.fs.canonical(dest) == canonical
        {
            return Err(HashlineError::msg(format!(
                "MV destination is the same as {}.",
                target.path
            )));
        }

        let stripped = strip_bom(&read.raw);
        let bom = if stripped.bom.is_empty() {
            self.read_binary_bom(&target.path)
        } else {
            stripped.bom
        };
        let line_ending = detect_line_ending(stripped.text);
        let normalized = normalize_to_lf(stripped.text).into_owned();
        let edits: &[Edit] = if file_op == Some(FileOp::Rem) {
            &[]
        } else {
            &parsed.edits
        };
        let apply_result = self.apply_with_recovery(
            &target,
            &canonical,
            read.exists,
            &normalized,
            edits,
            clipboard,
        )?;
        Ok(PreparedSection {
            section: target,
            canonical_path: canonical,
            exists: read.exists,
            raw_content: read.raw,
            bom,
            line_ending,
            normalized,
            apply_result,
            parse_warnings,
            file_op,
        })
    }

    /// Rebinds a missing authored path to the unique retained file whose basename and tag
    /// both match; the authored file's own stale record is excluded.
    fn recover_section_path_from_tag(
        &self,
        section: &PatchSection,
        original_canonical: &str,
    ) -> Option<(PatchSection, String)> {
        let hash = section.file_hash.as_deref()?;
        let authored = basename(&section.path);
        let candidates: BTreeSet<String> = self
            .snapshots
            .find_by_hash(hash)
            .into_iter()
            .filter(|s| basename(&s.path) == authored)
            .map(|s| s.path)
            .filter(|c| self.fs.canonical(c) != original_canonical)
            .collect();
        let mut iter = candidates.into_iter();
        let resolved = iter.next()?;
        if iter.next().is_some() {
            return None;
        }
        let canonical = self.fs.canonical(&resolved);
        Some((section.with_path(&resolved), canonical))
    }

    /// Writes a prepared section (BOM and line endings restored) and records a fresh
    /// snapshot keyed by the canonical path.
    pub fn commit(&self, prepared: &PreparedSection) -> HlResult<PatchSectionResult> {
        let PreparedSection {
            section,
            canonical_path,
            exists,
            raw_content,
            bom,
            line_ending,
            normalized,
            apply_result,
            parse_warnings,
            file_op,
        } = prepared;
        let after = &apply_result.text;
        let mut warnings = parse_warnings.clone();
        warnings.extend(apply_result.warnings.iter().cloned());
        let move_dest = match file_op {
            Some(FileOp::Move { dest }) => Some(dest.clone()),
            _ => None,
        };

        if *file_op == Some(FileOp::Rem) {
            self.fs.delete(&section.path)?;
            self.snapshots.invalidate(canonical_path);
            let hash = compute_file_hash(normalized);
            return Ok(PatchSectionResult {
                path: section.path.clone(),
                canonical_path: canonical_path.clone(),
                op: SectionOp::Delete,
                before: normalized.clone(),
                after: normalized.clone(),
                persisted: raw_content.clone(),
                written: raw_content.clone(),
                header: format_hashline_header(&section.path, &hash),
                file_hash: hash,
                first_changed_line: None,
                warnings,
                move_dest: None,
                block_resolutions: Vec::new(),
            });
        }

        if after == normalized && move_dest.is_none() {
            let hash = self.snapshots.record(canonical_path, normalized, None);
            return Ok(PatchSectionResult {
                path: section.path.clone(),
                canonical_path: canonical_path.clone(),
                op: SectionOp::Noop,
                before: normalized.clone(),
                after: normalized.clone(),
                persisted: raw_content.clone(),
                written: raw_content.clone(),
                header: format_hashline_header(&section.path, &hash),
                file_hash: hash,
                first_changed_line: None,
                warnings,
                move_dest: None,
                block_resolutions: Vec::new(),
            });
        }

        let persisted = format!("{bom}{}", restore_line_endings(after, line_ending));

        if let Some(dest) = move_dest {
            let dest_canonical = self.fs.canonical(&dest);
            self.snapshots.relocate(canonical_path, &dest_canonical);
            self.fs.move_to(&section.path, &dest, Some(&persisted))?;
            let hash = self.snapshots.record(&dest_canonical, after, None);
            return Ok(PatchSectionResult {
                path: dest.clone(),
                canonical_path: dest_canonical,
                op: SectionOp::Update,
                before: normalized.clone(),
                after: after.clone(),
                persisted: persisted.clone(),
                written: persisted,
                header: format_hashline_header(&dest, &hash),
                file_hash: hash,
                first_changed_line: apply_result.first_changed_line,
                warnings,
                move_dest: Some(dest),
                block_resolutions: apply_result.block_resolutions.clone(),
            });
        }

        let write = self.fs.write_text(&section.path, &persisted)?;
        // Key the snapshot on what actually landed (a client may reformat on save), while
        // `after` stays the content this section asked for.
        let recorded = normalize_to_lf(strip_bom(&write.text).text).into_owned();
        if recorded != *after {
            warnings.push(write_drift_warning(&section.path));
        }
        let hash = self.snapshots.record(canonical_path, &recorded, None);
        Ok(PatchSectionResult {
            path: section.path.clone(),
            canonical_path: canonical_path.clone(),
            op: if *exists {
                SectionOp::Update
            } else {
                SectionOp::Create
            },
            before: normalized.clone(),
            after: after.clone(),
            persisted,
            written: write.text,
            header: format_hashline_header(&section.path, &hash),
            file_hash: hash,
            first_changed_line: apply_result.first_changed_line,
            warnings,
            move_dest: None,
            block_resolutions: apply_result.block_resolutions.clone(),
        })
    }

    fn read_binary_bom(&self, path: &str) -> &'static str {
        match self.fs.read_binary(path) {
            Some(bytes) if bytes.starts_with(&[0xef, 0xbb, 0xbf]) => BOM,
            _ => "",
        }
    }

    fn try_read(&self, path: &str) -> HlResult<ReadResult> {
        match self.fs.read_text(path) {
            Ok(raw) => Ok(ReadResult { exists: true, raw }),
            Err(e) if is_not_found(&e) => Ok(ReadResult {
                exists: false,
                raw: String::new(),
            }),
            Err(e) => Err(e),
        }
    }

    /// Rejects an anchored edit on lines the read that minted `expected` never displayed.
    /// The rejection inlines the actual content; when that reveal covers every unseen line in
    /// full width those lines join the seen set, so a straight retry succeeds.
    fn assert_seen_lines(
        &self,
        section: &PatchSection,
        expected: &str,
        canonical: &str,
        matched: Option<&Snapshot>,
    ) -> HlResult<()> {
        let Some(snapshot) = matched else {
            return Ok(());
        };
        let Some(seen) = snapshot.seen_lines.as_ref().filter(|s| !s.is_empty()) else {
            return Ok(());
        };
        let unseen: Vec<usize> = section
            .collect_anchor_lines()?
            .into_iter()
            .filter(|l| !seen.contains(l))
            .collect();
        if unseen.is_empty() {
            return Ok(());
        }
        let source_lines: Vec<&str> = snapshot.text.split('\n').collect();
        let mut revealed = Vec::new();
        let mut column_truncated = false;
        for &line in unseen.iter().take(SEEN_LINE_REVEAL_CAP) {
            // Out-of-range anchors get a better message from parse/apply.
            if line < 1 || line > source_lines.len() {
                continue;
            }
            let source = source_lines[line - 1];
            if source.chars().count() > SEEN_LINE_REVEAL_MAX_COLUMNS {
                let head: String = source.chars().take(SEEN_LINE_REVEAL_MAX_COLUMNS).collect();
                revealed.push(RevealedLine {
                    line,
                    text: format!("{head}…"),
                });
                column_truncated = true;
            } else {
                revealed.push(RevealedLine {
                    line,
                    text: source.to_owned(),
                });
            }
        }
        let truncated = unseen.len() > revealed.len() || column_truncated;
        if !truncated {
            self.snapshots.record_seen_lines(
                canonical,
                &snapshot.hash,
                &mut revealed.iter().map(|r| r.line),
            );
        }
        Err(HashlineError::msg(unseen_lines_message(
            &section.path,
            &unseen,
            expected,
            &UnseenLinesReveal {
                lines: revealed,
                truncated,
            },
        )))
    }

    fn mismatch_error(
        &self,
        section: &PatchSection,
        canonical: &str,
        normalized: &str,
        expected: &str,
        hash_recognized: bool,
    ) -> HashlineError {
        let actual = self.snapshots.record(canonical, normalized, None);
        HashlineError::Mismatch(Box::new(MismatchDetails {
            path: Some(section.path.clone()),
            expected_file_hash: expected.to_owned(),
            actual_file_hash: actual,
            file_lines: normalized.split('\n').map(str::to_owned).collect(),
            anchor_lines: section.collect_anchor_lines().unwrap_or_default(),
            hash_recognized,
        }))
    }

    fn apply_with_recovery(
        &self,
        section: &PatchSection,
        canonical: &str,
        exists: bool,
        normalized: &str,
        edits: &[Edit],
        clipboard: &mut Clipboard,
    ) -> HlResult<ApplyResult> {
        let expected = if exists {
            section.file_hash.as_deref()
        } else {
            None
        };
        // The tag is content-derived: when the live text hashes to it, apply directly. The
        // stored snapshot feeds the drift paths (block resolution, anchor remapping).
        let stored = expected.and_then(|e| self.snapshots.by_hash(canonical, e));
        let live_matches = expected.is_some_and(|e| compute_file_hash(normalized) == e);
        let matched = if live_matches {
            self.snapshots.by_content(canonical, normalized)
        } else {
            None
        };

        // Block anchors are expressed against the tagged snapshot: resolve against the live
        // text when it matches the tag, else against the tagged snapshot's text so spans can
        // map onto unchanged live lines.
        let mut resolutions = Vec::new();
        let mut resolve_warnings = Vec::new();
        let resolved: Cow<'_, [Edit]> = if has_block_edit(edits) {
            let base = if expected.is_none() || live_matches {
                Some(normalized)
            } else {
                stored.as_ref().map(|s| s.text.as_str())
            };
            let Some(base) = base else {
                return Err(self.mismatch_error(
                    section,
                    canonical,
                    normalized,
                    expected.unwrap_or_default(),
                    false,
                ));
            };
            resolve_block_edits(
                edits,
                base,
                &section.path,
                self.block_resolver,
                ResolveBlockEditsOptions {
                    on_unresolved: OnUnresolved::Throw,
                    resolutions: Some(&mut resolutions),
                    warnings: Some(&mut resolve_warnings),
                },
            )?
        } else {
            Cow::Borrowed(edits)
        };
        // Surface clipboard sequencing mistakes before recovery, which would otherwise
        // re-surface apply failures as tag mismatches.
        validate_clipboard_sequence(&resolved, clipboard)?;
        let with_resolve_warnings = |mut result: ApplyResult| -> ApplyResult {
            if !resolve_warnings.is_empty() {
                let mut warnings = resolve_warnings.clone();
                warnings.append(&mut result.warnings);
                result.warnings = warnings;
            }
            result
        };

        let Some(expected) = expected.filter(|_| !live_matches) else {
            // No tag, or the tag names the live content: line numbers index exactly what the
            // caller read, so unseen anchors are rejected and block spans are echoed.
            if let Some(tag) = expected
                && self.enforce_seen_lines
            {
                self.assert_seen_lines(section, tag, canonical, matched.as_ref())?;
            }
            let mut result = apply_edits(
                normalized,
                &resolved,
                ApplyEditsOptions {
                    clipboard: Some(clipboard),
                    path: Some(canonical),
                    ..ApplyEditsOptions::default()
                },
            )?;
            result.block_resolutions = resolutions;
            return Ok(with_resolve_warnings(result));
        };
        // Head/tail-only inserts are position-stable: drift is non-fatal.
        if !has_anchor_scoped_edit(&resolved) {
            let mut result = apply_edits(
                normalized,
                &resolved,
                ApplyEditsOptions {
                    clipboard: Some(clipboard),
                    path: Some(canonical),
                    ..ApplyEditsOptions::default()
                },
            )?;
            result.warnings.insert(0, HEADTAIL_DRIFT_WARNING.to_owned());
            return Ok(with_resolve_warnings(result));
        }
        // Drifted: map every anchor from the tagged snapshot to unchanged live lines.
        if let Some(r) = self.recovery.try_recover(RecoveryArgs {
            path: canonical,
            current_text: normalized,
            file_hash: expected,
            edits: &resolved,
            clipboard: Some(clipboard),
        }) {
            return Ok(with_resolve_warnings(ApplyResult {
                text: r.text,
                first_changed_line: r.first_changed_line,
                warnings: r.warnings,
                block_resolutions: Vec::new(),
            }));
        }
        let recognized = self.snapshots.by_hash(canonical, expected).is_some();
        Err(self.mismatch_error(section, canonical, normalized, expected, recognized))
    }
}
