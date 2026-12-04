//! Clipboard register support for `CUT` and register `PUT` ops (port of omp hashline
//! `clipboard.ts`).
//!
//! `CUT` captures source lines before ordinary deletes apply; register `PUT`s expand captured
//! lines into inserts (plus per-line deletes for `span` targets). Named registers persist
//! across batches when host-owned; the anonymous register is batch-local.

use std::borrow::Cow;

use super::format::{HL_CUT_KEYWORD, HL_PUT_KEYWORD, HL_RANGE_SEP};
use super::messages::{
    EMPTY_PASTE, ambiguous_anonymous_paste_message, empty_register_paste_warning,
    empty_register_span_paste_message,
};
use super::types::Cursor;
use super::types::{
    Anchor, BlockMode, Clipboard, CutEdit, DeleteEdit, Edit, HashlineError, HlResult, InsertEdit,
    PasteTarget,
};

/// What an empty-register paste does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OnEmptyPaste {
    /// Reject (the authoritative apply path).
    #[default]
    Throw,
    /// Skip silently (streaming previews).
    Drop,
}

fn describe_cut_edit(edit: &CutEdit) -> String {
    let (start, end) = (edit.range.start.line, edit.range.end.line);
    let span = if start == end {
        format!("{start}")
    } else {
        format!("{start}{HL_RANGE_SEP}{end}")
    };
    let reg = edit
        .register
        .as_deref()
        .filter(|r| !r.is_empty())
        .map_or(String::new(), |r| format!(" @{r}"));
    format!("{HL_CUT_KEYWORD} {span}{reg}")
}

/// True when at least one edit reads or writes a clipboard register.
pub fn has_clipboard_edit(edits: &[Edit]) -> bool {
    edits.iter().any(|e| match e {
        Edit::Cut(_) | Edit::Paste(_) => true,
        Edit::Block(b) => {
            matches!(b.mode, Some(BlockMode::Cut | BlockMode::PasteAfter)) || b.register.is_some()
        }
        Edit::Insert(_) | Edit::Delete(_) => false,
    })
}

/// Sorted register names (TS lists them in insertion order; a `HashMap` has none).
fn known_registers(clipboard: &Clipboard) -> Vec<String> {
    let mut known: Vec<String> = clipboard.named.keys().cloned().collect();
    known.sort();
    known
}

/// Reads a register. A missing named register reads as empty for a gap paste (warned) but
/// rejects a span paste, where pasting empty would delete the range; anonymous misuse
/// rejects unless `on_empty` is [`OnEmptyPaste::Drop`]. `None` means the paste is dropped.
fn read_register(
    register: Option<&str>,
    span_target: bool,
    clipboard: &mut Clipboard,
    line_num: usize,
    on_empty: OnEmptyPaste,
    warnings: Option<&mut Vec<String>>,
) -> HlResult<Option<Vec<String>>> {
    if let Some(name) = register {
        if let Some(lines) = clipboard.named.get(name) {
            return Ok(Some(lines.clone()));
        }
        if on_empty == OnEmptyPaste::Drop {
            return Ok(None);
        }
        let known = known_registers(clipboard);
        if span_target {
            return Err(HashlineError::msg(format!(
                "line {line_num}: {}",
                empty_register_span_paste_message(name, &known)
            )));
        }
        if let Some(w) = warnings {
            w.push(format!(
                "line {line_num}: {}",
                empty_register_paste_warning(name, &known)
            ));
        }
        return Ok(Some(Vec::new()));
    }
    if clipboard.pending_anon_cuts.len() > 1 {
        if on_empty == OnEmptyPaste::Drop {
            return Ok(None);
        }
        return Err(HashlineError::msg(format!(
            "line {line_num}: {}",
            ambiguous_anonymous_paste_message(&clipboard.pending_anon_cuts)
        )));
    }
    let Some(lines) = clipboard.lines.clone() else {
        if on_empty == OnEmptyPaste::Drop {
            return Ok(None);
        }
        return Err(HashlineError::msg(format!(
            "line {line_num}: {EMPTY_PASTE}"
        )));
    };
    // A successful anonymous read clears the pending-ambiguity counter.
    clipboard.pending_anon_cuts.clear();
    Ok(Some(lines))
}

fn write_register<S: AsRef<str>>(
    edit: &CutEdit,
    file_lines: &[S],
    clipboard: &mut Clipboard,
) -> HlResult<()> {
    let (start, end) = (edit.range.start.line, edit.range.end.line);
    if start < 1 || end > file_lines.len() {
        return Err(HashlineError::msg(format!(
            "line {}: `{}` is out of range (file has {} lines).",
            edit.line_num,
            describe_cut_edit(edit),
            file_lines.len()
        )));
    }
    let captured: Vec<String> = file_lines[start - 1..end.max(start - 1)]
        .iter()
        .map(|l| l.as_ref().to_owned())
        .collect();
    match &edit.register {
        Some(name) => {
            clipboard.named.insert(name.clone(), captured);
        }
        None => {
            clipboard.lines = Some(captured);
            clipboard.pending_anon_cuts.push(describe_cut_edit(edit));
        }
    }
    Ok(())
}

/// Knobs for [`resolve_clipboard_edits`].
#[derive(Debug, Default)]
pub struct ResolveClipboardEditsOptions<'w> {
    /// Anonymous paste with an empty register: reject (default) or drop. Named registers
    /// never reject a gap paste.
    pub on_empty_paste: OnEmptyPaste,
    /// Receives non-fatal diagnostics (an empty named-register paste).
    pub warnings: Option<&'w mut Vec<String>>,
}

/// Resolves clipboard edits against the original file lines in authored order: cuts fill
/// registers and emit nothing; pastes expand to inserts (plus deletes for span targets).
pub fn resolve_clipboard_edits<'e, S: AsRef<str>>(
    edits: &'e [Edit],
    file_lines: &[S],
    clipboard: &mut Clipboard,
    mut options: ResolveClipboardEditsOptions<'_>,
) -> HlResult<Cow<'e, [Edit]>> {
    if !has_clipboard_edit(edits) {
        return Ok(Cow::Borrowed(edits));
    }
    let mut resolved = Vec::with_capacity(edits.len());
    let mut synth_index = 0;
    let mut next = || {
        let i = synth_index;
        synth_index += 1;
        i
    };
    for edit in edits {
        match edit {
            Edit::Cut(cut) => write_register(cut, file_lines, clipboard)?,
            Edit::Paste(paste) => {
                let span_target = matches!(paste.at, PasteTarget::Span(_));
                let Some(lines) = read_register(
                    paste.register.as_deref(),
                    span_target,
                    clipboard,
                    paste.line_num,
                    options.on_empty_paste,
                    options.warnings.as_deref_mut(),
                )?
                else {
                    continue;
                };
                match paste.at {
                    PasteTarget::Gap(cursor) => {
                        for text in lines {
                            resolved.push(Edit::Insert(InsertEdit {
                                cursor,
                                text,
                                line_num: paste.line_num,
                                index: next(),
                                replacement: false,
                                block_start: paste.block_start,
                            }));
                        }
                    }
                    PasteTarget::Span(range) => {
                        if range.start.line < 1 || range.end.line > file_lines.len() {
                            let reg = paste
                                .register
                                .as_deref()
                                .filter(|r| !r.is_empty())
                                .map_or(String::new(), |r| format!(" @{r}"));
                            return Err(HashlineError::msg(format!(
                                "line {}: `{HL_PUT_KEYWORD} {}{HL_RANGE_SEP}{}{reg}` is out of range (file has {} lines).",
                                paste.line_num,
                                range.start.line,
                                range.end.line,
                                file_lines.len()
                            )));
                        }
                        let cursor = Cursor::BeforeAnchor(range.start);
                        for text in lines {
                            resolved.push(Edit::Insert(InsertEdit {
                                cursor,
                                text,
                                line_num: paste.line_num,
                                index: next(),
                                replacement: true,
                                block_start: None,
                            }));
                        }
                        for line in range.start.line..=range.end.line {
                            resolved.push(Edit::Delete(DeleteEdit {
                                anchor: Anchor { line },
                                line_num: paste.line_num,
                                index: next(),
                            }));
                        }
                    }
                }
            }
            other => resolved.push(other.clone()),
        }
    }
    Ok(Cow::Owned(resolved))
}

/// Starts a batch with persisted named registers but no anonymous state.
pub fn start_clipboard_batch(source: Option<&Clipboard>) -> Clipboard {
    Clipboard {
        named: source.map(|s| s.named.clone()).unwrap_or_default(),
        ..Clipboard::default()
    }
}

/// A transactional working copy of a clipboard.
pub fn fork_clipboard(source: Option<&Clipboard>) -> Clipboard {
    source.cloned().unwrap_or_default()
}

/// Publishes a fork back to its source (only named registers persist across batches).
pub fn commit_clipboard(fork: &Clipboard, target: &mut Clipboard) {
    for (k, v) in &fork.named {
        target.named.insert(k.clone(), v.clone());
    }
}

/// Validates anonymous clipboard sequencing (empty or ambiguous unlabeled paste) without
/// mutating the register or reading file content.
pub fn validate_clipboard_sequence(edits: &[Edit], clipboard: &Clipboard) -> HlResult<()> {
    let mut fork = fork_clipboard(Some(clipboard));
    for edit in edits {
        match edit {
            Edit::Cut(cut) => match &cut.register {
                Some(name) => {
                    fork.named.insert(name.clone(), Vec::new());
                }
                None => {
                    fork.lines = Some(Vec::new());
                    fork.pending_anon_cuts.push(describe_cut_edit(cut));
                }
            },
            Edit::Paste(paste) => {
                read_register(
                    paste.register.as_deref(),
                    matches!(paste.at, PasteTarget::Span(_)),
                    &mut fork,
                    paste.line_num,
                    OnEmptyPaste::Throw,
                    None,
                )?;
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::hashline::types::ParsedRange;

    #[test]
    fn cut_then_paste_moves_lines() {
        let edits = vec![
            Edit::Cut(CutEdit {
                range: ParsedRange::new(1, 2),
                register: Some("r".into()),
                line_num: 1,
                index: 0,
            }),
            Edit::Paste(crate::edit::hashline::types::PasteEdit {
                at: PasteTarget::Gap(Cursor::Eof),
                register: Some("r".into()),
                line_num: 2,
                index: 1,
                block_start: None,
            }),
        ];
        let mut clip = Clipboard::default();
        let out = resolve_clipboard_edits(
            &edits,
            &["a", "b", "c"],
            &mut clip,
            ResolveClipboardEditsOptions::default(),
        )
        .expect("resolves");
        assert_eq!(out.len(), 2);
        assert_eq!(clip.named["r"], ["a", "b"]);
    }

    #[test]
    fn anonymous_paste_without_cut_rejected() {
        let edits = vec![Edit::Paste(crate::edit::hashline::types::PasteEdit {
            at: PasteTarget::Gap(Cursor::Eof),
            register: None,
            line_num: 3,
            index: 0,
            block_start: None,
        })];
        let err = validate_clipboard_sequence(&edits, &Clipboard::default()).expect_err("empty");
        assert_eq!(err.to_string(), format!("line 3: {EMPTY_PASTE}"));
    }
}
