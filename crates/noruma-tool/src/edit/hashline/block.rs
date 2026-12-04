//! Expansion of deferred block edits into concrete inserts, cuts, pastes, and deletes (port
//! of omp hashline `block.ts`). After it runs no `Block` edits remain.

use std::borrow::Cow;

use super::apply::is_structural_closer;
use super::messages::{
    AbsoluteRangeOp, BLOCK_RESOLVER_UNAVAILABLE, BlockDiagnosticSuggestions,
    block_single_line_message, block_unresolved_message, insert_after_block_closer_lowered_warning,
    insert_after_block_unresolved_lowered_warning, paste_after_block_closer_lowered_warning,
    paste_after_block_unresolved_lowered_warning,
};
use super::types::Cursor;
use super::types::{
    Anchor, BlockMode, BlockOp, BlockResolution, BlockResolver, BlockResolverRequest, BlockSpan,
    CutEdit, DeleteEdit, Edit, HashlineError, HlResult, InsertEdit, ParsedRange, PasteEdit,
    PasteTarget,
};

/// Nearby lines inspected only after a block anchor has already failed.
const BLOCK_SUGGESTION_SCAN_LIMIT: usize = 64;

fn find_next_block(
    anchor_line: usize,
    lines: &[&str],
    path: &str,
    text: &str,
    resolver: &BlockResolver,
) -> Option<BlockSpan> {
    let last = lines.len().min(anchor_line + BLOCK_SUGGESTION_SCAN_LIMIT);
    for line in anchor_line + 1..=last {
        if lines.get(line - 1).is_some_and(|l| l.trim().is_empty()) {
            continue;
        }
        if let Some(span) = resolver(&BlockResolverRequest { path, text, line })
            && span.start == line
            && span.end > line
        {
            return Some(span);
        }
    }
    None
}

fn find_enclosing_block(
    anchor_line: usize,
    lines: &[&str],
    path: &str,
    text: &str,
    resolver: &BlockResolver,
) -> Option<BlockSpan> {
    let first = anchor_line
        .saturating_sub(BLOCK_SUGGESTION_SCAN_LIMIT)
        .max(1);
    for line in (first..anchor_line).rev() {
        if lines.get(line - 1).is_some_and(|l| l.trim().is_empty()) {
            continue;
        }
        if let Some(span) = resolver(&BlockResolverRequest { path, text, line })
            && span.start == line
            && span.end >= anchor_line
            && span.end > line
        {
            return Some(span);
        }
    }
    None
}

/// How a replace/cut block edit that cannot be resolved is handled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OnUnresolved {
    /// Reject with a block error (the authoritative path).
    #[default]
    Throw,
    /// Skip it (streaming previews).
    Drop,
}

/// Knobs and sinks for [`resolve_block_edits`].
#[derive(Debug, Default)]
pub struct ResolveBlockEditsOptions<'s> {
    pub on_unresolved: OnUnresolved,
    /// Receives one resolution per resolved block edit, in patch order.
    pub resolutions: Option<&'s mut Vec<BlockResolution>>,
    /// Receives lowering diagnostics (after-block ops applied in plain form).
    pub warnings: Option<&'s mut Vec<String>>,
}

/// True when at least one edit is an unresolved deferred block edit.
pub fn has_block_edit(edits: &[Edit]) -> bool {
    edits.iter().any(|e| matches!(e, Edit::Block(_)))
}

fn block_op(mode: Option<BlockMode>) -> BlockOp {
    match mode {
        None => BlockOp::Replace,
        Some(BlockMode::InsertAfter) => BlockOp::InsertAfter,
        Some(BlockMode::Cut) => BlockOp::Cut,
        Some(BlockMode::PasteAfter) => BlockOp::PasteAfter,
    }
}

/// Resolves every deferred block edit against `text` (language inferred from `path`).
/// Non-block edits pass through; the fast path borrows the input when there is nothing to do.
pub fn resolve_block_edits<'e>(
    edits: &'e [Edit],
    text: &str,
    path: &str,
    resolver: Option<&BlockResolver>,
    mut options: ResolveBlockEditsOptions<'_>,
) -> HlResult<Cow<'e, [Edit]>> {
    if !has_block_edit(edits) {
        return Ok(Cow::Borrowed(edits));
    }
    let mut resolved = Vec::with_capacity(edits.len());
    let mut synth = 0usize;
    let mut next = || {
        let i = synth;
        synth += 1;
        i
    };
    for edit in edits {
        let Edit::Block(block) = edit else {
            resolved.push(edit.clone());
            continue;
        };
        let op = block_op(block.mode);
        let anchor_line = block.anchor.line;
        let span = resolver.and_then(|r| {
            r(&BlockResolverRequest {
                path,
                text,
                line: anchor_line,
            })
        });
        let Some(span) = span else {
            // After-block ops never fail the patch: they lower to the plain after-line form
            // with a warning (closer anchor, or unresolvable block).
            if matches!(op, BlockOp::InsertAfter | BlockOp::PasteAfter) {
                let is_closer = text
                    .split('\n')
                    .nth(anchor_line.wrapping_sub(1))
                    .is_some_and(is_structural_closer);
                let cursor = Cursor::AfterAnchor(Anchor { line: anchor_line });
                if op == BlockOp::PasteAfter {
                    if let Some(w) = options.warnings.as_deref_mut() {
                        w.push(if is_closer {
                            paste_after_block_closer_lowered_warning(anchor_line)
                        } else {
                            paste_after_block_unresolved_lowered_warning(anchor_line)
                        });
                    }
                    resolved.push(Edit::Paste(PasteEdit {
                        at: PasteTarget::Gap(cursor),
                        register: block.register.clone(),
                        line_num: block.line_num,
                        index: next(),
                        block_start: None,
                    }));
                    continue;
                }
                if let Some(w) = options.warnings.as_deref_mut() {
                    w.push(if is_closer {
                        insert_after_block_closer_lowered_warning(anchor_line)
                    } else {
                        insert_after_block_unresolved_lowered_warning(anchor_line)
                    });
                }
                for payload in &block.payloads {
                    resolved.push(Edit::Insert(InsertEdit {
                        cursor,
                        text: payload.clone(),
                        line_num: block.line_num,
                        index: next(),
                        replacement: false,
                        block_start: None,
                    }));
                }
                continue;
            }
            if options.on_unresolved == OnUnresolved::Drop {
                continue;
            }
            let Some(resolver) = resolver else {
                return Err(HashlineError::msg(format!(
                    "line {}: {BLOCK_RESOLVER_UNAVAILABLE}",
                    block.line_num
                )));
            };
            let lines: Vec<&str> = text.split('\n').collect();
            let blank = lines
                .get(anchor_line.wrapping_sub(1))
                .is_some_and(|l| l.trim().is_empty());
            let next_block = if blank {
                find_next_block(anchor_line, &lines, path, text, resolver)
            } else {
                None
            };
            let enclosing_block = if next_block.is_none() {
                find_enclosing_block(anchor_line, &lines, path, text, resolver)
            } else {
                None
            };
            let range_op = if op == BlockOp::Cut {
                AbsoluteRangeOp::Cut
            } else {
                AbsoluteRangeOp::Replace
            };
            return Err(HashlineError::msg(format!(
                "line {}: {}",
                block.line_num,
                block_unresolved_message(
                    anchor_line,
                    range_op,
                    Some(&lines),
                    BlockDiagnosticSuggestions {
                        next_block,
                        enclosing_block,
                    },
                    block.register.as_deref(),
                )
            )));
        };
        if span.start == span.end {
            // A single-line resolution means line N is a bare statement, not an opener — the
            // common mis-anchor that lands a body in the wrong scope.
            if options.on_unresolved == OnUnresolved::Drop {
                continue;
            }
            let enclosing = resolver.and_then(|r| {
                let lines: Vec<&str> = text.split('\n').collect();
                find_enclosing_block(anchor_line, &lines, path, text, r)
            });
            return Err(HashlineError::msg(format!(
                "line {}: {}",
                block.line_num,
                block_single_line_message(anchor_line, op, enclosing)
            )));
        }
        if let Some(r) = options.resolutions.as_deref_mut() {
            r.push(BlockResolution {
                anchor_line,
                start: span.start,
                end: span.end,
                op,
            });
        }
        match op {
            BlockOp::PasteAfter => {
                // Paste after the block's last line; `block_start` lets landing correction
                // slide a deeper body back across the block's trailing closers.
                resolved.push(Edit::Paste(PasteEdit {
                    at: PasteTarget::Gap(Cursor::AfterAnchor(Anchor { line: span.end })),
                    register: block.register.clone(),
                    line_num: block.line_num,
                    index: next(),
                    block_start: Some(span.start),
                }));
            }
            BlockOp::Cut => {
                resolved.push(Edit::Cut(CutEdit {
                    range: ParsedRange::new(span.start, span.end),
                    register: block.register.clone(),
                    line_num: block.line_num,
                    index: next(),
                }));
                push_deletes(&mut resolved, span, block.line_num, &mut next);
            }
            BlockOp::InsertAfter => {
                for payload in &block.payloads {
                    resolved.push(Edit::Insert(InsertEdit {
                        cursor: Cursor::AfterAnchor(Anchor { line: span.end }),
                        text: payload.clone(),
                        line_num: block.line_num,
                        index: next(),
                        replacement: false,
                        block_start: Some(span.start),
                    }));
                }
            }
            BlockOp::Replace if block.register.is_some() => {
                resolved.push(Edit::Paste(PasteEdit {
                    at: PasteTarget::Span(ParsedRange::new(span.start, span.end)),
                    register: block.register.clone(),
                    line_num: block.line_num,
                    index: next(),
                    block_start: None,
                }));
            }
            BlockOp::Replace => {
                for payload in &block.payloads {
                    resolved.push(Edit::Insert(InsertEdit {
                        cursor: Cursor::BeforeAnchor(Anchor { line: span.start }),
                        text: payload.clone(),
                        line_num: block.line_num,
                        index: next(),
                        replacement: true,
                        block_start: None,
                    }));
                }
                push_deletes(&mut resolved, span, block.line_num, &mut next);
            }
        }
    }
    Ok(Cow::Owned(resolved))
}

fn push_deletes(
    out: &mut Vec<Edit>,
    span: BlockSpan,
    line_num: usize,
    next: &mut impl FnMut() -> usize,
) {
    for line in span.start..=span.end {
        out.push(Edit::Delete(DeleteEdit {
            anchor: Anchor { line },
            line_num,
            index: next(),
        }));
    }
}
