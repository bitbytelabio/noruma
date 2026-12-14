//! Port of omp `edit/apply-patch/{parser,index}.ts`: the Codex `*** Begin Patch` envelope
//! parser, the multi-file orchestrator, and the A/M/D summary.
//!
//! ```text
//! *** Begin Patch
//! *** Add File: <path>
//! +<line>
//! *** Delete File: <path>
//! *** Update File: <path>
//! *** Move to: <newpath>
//! @@ <optional context>
//! -old
//! +new
//!  context
//! *** End of File
//! *** End Patch
//! ```

use super::diff::{ParseError, PatchError};
use super::engine::{
    ApplyPatchOptions, ApplyPatchResult, FileSystem, Operation, PatchInput, apply_input,
};
use super::normalize::trim;

const BEGIN_PATCH_MARKER: &str = "*** Begin Patch";
const END_PATCH_MARKER: &str = "*** End Patch";
const ADD_FILE_MARKER: &str = "*** Add File: ";
const DELETE_FILE_MARKER: &str = "*** Delete File: ";
const UPDATE_FILE_MARKER: &str = "*** Update File: ";
const MOVE_TO_MARKER: &str = "*** Move to: ";

/// Parse a Codex envelope (optionally wrapped in a `<<EOF` / `<<'EOF'` / `<<"EOF"` heredoc)
/// into single-file patch inputs.
pub fn parse_apply_patch(patch_text: &str) -> Result<Vec<PatchInput>, ParseError> {
    let normalized = patch_text.replace("\r\n", "\n");
    let mut lines: Vec<&str> = trim(&normalized).split('\n').collect();

    // Lenient heredoc strip.
    if lines.len() >= 2
        && ["<<EOF", "<<'EOF'", "<<\"EOF\""].contains(&lines[0])
        && trim(lines[lines.len() - 1]) == "EOF"
    {
        lines = lines[1..lines.len() - 1].to_vec();
    }

    if lines.first().is_none_or(|l| trim(l) != BEGIN_PATCH_MARKER) {
        return Err(ParseError::new(
            "The first line of the patch must be '*** Begin Patch'",
            None,
        ));
    }
    if lines.last().is_none_or(|l| trim(l) != END_PATCH_MARKER) {
        return Err(ParseError::new(
            "The last line of the patch must be '*** End Patch'",
            None,
        ));
    }

    let mut hunks = Vec::new();
    let mut remaining = &lines[1..lines.len() - 1];
    // 1-based, counting the `*** Begin Patch` line as 1.
    let mut line_number = 2;

    while let Some(&head) = remaining.first() {
        // Blank separator lines between hunks are ignored.
        if trim(head).is_empty() {
            remaining = &remaining[1..];
            line_number += 1;
            continue;
        }
        let first_line = trim(head);

        if let Some(path) = first_line.strip_prefix(ADD_FILE_MARKER) {
            let mut contents = String::new();
            let mut consumed = 1;
            for line in &remaining[1..] {
                let Some(body) = line.strip_prefix('+') else {
                    break;
                };
                contents.push_str(body);
                contents.push('\n');
                consumed += 1;
            }
            hunks.push(PatchInput {
                path: path.to_owned(),
                op: Operation::Create,
                rename: None,
                diff: Some(contents),
            });
            remaining = &remaining[consumed..];
            line_number += consumed;
            continue;
        }

        if let Some(path) = first_line.strip_prefix(DELETE_FILE_MARKER) {
            hunks.push(PatchInput {
                path: path.to_owned(),
                op: Operation::Delete,
                rename: None,
                diff: None,
            });
            remaining = &remaining[1..];
            line_number += 1;
            continue;
        }

        if let Some(path) = first_line.strip_prefix(UPDATE_FILE_MARKER) {
            remaining = &remaining[1..];
            line_number += 1;
            let mut rename = None;
            if let Some(target) = remaining
                .first()
                .and_then(|l| trim(l).strip_prefix(MOVE_TO_MARKER))
            {
                rename = Some(trim(target).to_owned());
                remaining = &remaining[1..];
                line_number += 1;
            }
            // The body runs until the next file-op marker; `*** End of File` stays inside it for
            // the hunk parser.
            let body_len = remaining
                .iter()
                .position(|l| {
                    let t = trim(l);
                    ["*** Add File:", "*** Delete File:", "*** Update File:"]
                        .iter()
                        .any(|m| t.starts_with(m))
                })
                .unwrap_or(remaining.len());
            let diff_lines = &remaining[..body_len];
            remaining = &remaining[body_len..];
            line_number += body_len;
            if diff_lines.is_empty() {
                return Err(ParseError::new(
                    format!("Update file hunk for path '{path}' is empty"),
                    Some(line_number),
                ));
            }
            hunks.push(PatchInput {
                path: path.to_owned(),
                op: Operation::Update,
                rename,
                diff: Some(diff_lines.join("\n")),
            });
            continue;
        }

        return Err(ParseError::new(
            format!(
                "'{first_line}' is not a valid hunk header. Valid hunk headers: '*** Add File: {{path}}', '*** Delete File: {{path}}', '*** Update File: {{path}}'"
            ),
            Some(line_number),
        ));
    }
    Ok(hunks)
}

/// Affected paths by operation, as authored in the patch. Moves count as modified under the
/// source path.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AffectedFiles {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub deleted: Vec<String>,
}

impl AffectedFiles {
    /// Lists `input.path` under its operation.
    pub fn record(&mut self, input: &PatchInput) {
        let list = match input.op {
            Operation::Create => &mut self.added,
            Operation::Delete => &mut self.deleted,
            Operation::Update => &mut self.modified,
        };
        list.push(input.path.clone());
    }
}

/// Result of [`apply_codex_patch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApplyCodexPatchResult {
    /// Single-file results in application order.
    pub results: Vec<ApplyPatchResult>,
    pub affected: AffectedFiles,
}

/// Apply a full Codex envelope. Hunks apply in order and not atomically: when hunk N fails,
/// hunks `0..N` are already written through `fs`.
pub fn apply_codex_patch(
    patch_text: &str,
    options: &ApplyPatchOptions,
    fs: &mut dyn FileSystem,
) -> Result<ApplyCodexPatchResult, PatchError> {
    let hunks = parse_apply_patch(patch_text)?;
    if hunks.is_empty() {
        return Err(PatchError::apply("No files were modified."));
    }
    let mut results = Vec::with_capacity(hunks.len());
    let mut affected = AffectedFiles::default();
    for hunk in &hunks {
        results.push(apply_input(hunk, options, fs, true)?);
        affected.record(hunk);
    }
    Ok(ApplyCodexPatchResult { results, affected })
}

/// The Codex A/M/D summary.
pub fn format_apply_codex_patch_summary(affected: &AffectedFiles) -> String {
    let mut out = String::from("Success. Updated the following files:");
    let rows = [
        ("A", &affected.added),
        ("M", &affected.modified),
        ("D", &affected.deleted),
    ];
    for (tag, paths) in rows {
        for p in paths {
            out.push('\n');
            out.push_str(tag);
            out.push(' ');
            out.push_str(p);
        }
    }
    out
}
