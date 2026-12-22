//! The hashline `Edit` tool: parses a `[PATH#TAG]` patch, applies every section in memory
//! against the session snapshot store, then commits all files atomically.

use std::sync::Arc;

use noruma_llm::context::Ctx;
use serde::Deserialize;
use serde_json::value::RawValue;

use super::diff_preview::{DIFF_CONTEXT_LINES, build_compact_diff_preview, generate_diff_string};
use super::fs::{Filesystem as _, OsFilesystem, StagedFilesystem};
use super::input::Patch;
use super::messages::block_op_form;
use super::normalize::{BOM, detect_line_ending, strip_bom};
use super::patcher::{PatchSectionResult, Patcher, PatcherOptions, SectionOp};
use super::syntax::resolve_block;
use super::types::{
    BlockResolver, Clipboard, CompactDiffOptions, HashlineError, HlResult, SplitOptions,
};
use crate::edit::autorepair;
use crate::edit::env::EditEnv;
use crate::edit::write::{PlannedWrite, commit};
use crate::error::Result;
use crate::input::decode;
use crate::sandbox::FileAccess;
use crate::schema::{Value, any_strings, map, prop, s};
use crate::tool::{Spec, Tool, ToolContext, ToolResult, build, run_fn};

/// Model-facing spec of the patch language (the tool description).
pub const PROMPT: &str = include_str!("prompt.md");

/// Hashline-mode `Edit`.
pub fn hashline_edit_tool(env: &Arc<EditEnv>) -> Tool {
    let e = Arc::clone(env);
    build(Spec {
        name: "Edit".into(),
        description: PROMPT.into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([(
                    "input",
                    prop("string", "Hashline patch: one or more [PATH#TAG] sections."),
                )])),
            ),
            ("required", any_strings(&["input"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(move |ctx, input, tc| {
            let env = Arc::clone(&e);
            Box::pin(async move { run(&env, ctx, input, tc).await })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct EditIn {
    input: String,
}

/// Every section applied in memory, ready to commit.
struct Staged {
    writes: Vec<PlannedWrite>,
    rendered: Vec<String>,
    clipboard: Clipboard,
}

async fn run(
    env: &EditEnv,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    let r#in: EditIn = decode(input)?;
    let staged = match stage(env, tc, &r#in.input) {
        Ok(s) => s,
        Err(e) => return Ok(ToolResult::error(e.to_string())),
    };
    let written = match commit(env, tc, staged.writes) {
        Ok(w) => w,
        Err(e) => return Ok(ToolResult::error(format!("Error writing: {e}"))),
    };
    // Named registers persist only once the batch landed.
    *env.clipboard
        .lock()
        .expect("no code panics while holding the clipboard lock") = staged.clipboard;
    let notes = autorepair::check(env, ctx, tc, &written).await;
    let mut out = staged.rendered.join("\n\n");
    for n in notes {
        out.push_str("\n\n");
        out.push_str(&n);
    }
    Ok(ToolResult::text(out))
}

fn stage(env: &EditEnv, tc: Option<&ToolContext>, input: &str) -> HlResult<Staged> {
    let root = tc
        .and_then(|t| t.working_dir.as_deref())
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let patch = Patch::parse(
        input,
        &SplitOptions {
            cwd: (!root.is_empty()).then(|| root.clone()),
            path: None,
        },
    )?;
    let fs = StagedFilesystem::new(OsFilesystem::under(root, FileAccess::of(tc)));
    let mut clipboard = env
        .clipboard
        .lock()
        .expect("no code panics while holding the clipboard lock")
        .clone();
    let resolver: &BlockResolver = &resolve_block;
    // The patcher records, relocates, and invalidates snapshots as it applies; run it on a fork
    // so a rejected or failed batch leaves the session store untouched. `commit` does the real
    // bookkeeping once the files land.
    let scratch = env.snapshots.fork();
    let applied = Patcher::new(PatcherOptions {
        fs: &fs,
        snapshots: &scratch,
        block_resolver: Some(resolver),
        enforce_seen_lines: env.settings().enforce_seen_lines,
        clipboard: Some(&mut clipboard),
    })
    .apply(&patch);
    // Lines an unseen-lines rejection revealed stay revealed, so a same-tag retry succeeds.
    env.snapshots.merge_seen_lines_from(&scratch);
    let results = applied?;
    if results.sections.is_empty() {
        return Err(HashlineError::msg("No edits found in patch."));
    }
    if let Some(noop) = results.sections.iter().find(|r| r.op == SectionOp::Noop) {
        return Err(HashlineError::msg(format!(
            "Edits to {} resulted in no changes being made.",
            noop.path
        )));
    }
    let os = fs.inner();
    let mut writes = Vec::with_capacity(results.sections.len());
    let mut rendered = Vec::with_capacity(results.sections.len());
    for r in &results.sections {
        let move_from = r.move_dest.as_ref().and_then(|d| fs.moved_from(d));
        let stripped = strip_bom(&r.persisted);
        // Prefer the original file's EOL over post-edit detection when the edited body has no
        // newlines (single-line file) or could contain a bare `\r` payload line.
        let src_path = move_from.as_deref().unwrap_or(&r.path);
        let eol = if r.op != SectionOp::Create
            && let Ok(orig_raw) = os.read_text(src_path)
            && orig_raw.contains('\n')
        {
            detect_line_ending(strip_bom(&orig_raw).text)
        } else {
            detect_line_ending(stripped.text)
        };
        writes.push(PlannedWrite {
            path: os.resolve(&r.path),
            before: (r.op != SectionOp::Create).then(|| r.before.clone()),
            after: (r.op != SectionOp::Delete).then(|| r.after.clone()),
            bom: stripped.bom == BOM,
            eol,
            move_from: move_from.as_deref().map(|f| os.resolve(f)),
        });
        rendered.push(render(r, move_from.as_deref()));
    }
    Ok(Staged {
        writes,
        rendered,
        clipboard,
    })
}

/// One section's response: `[path#TAG]`, resolved block spans, the compact post-edit
/// preview, then warnings.
fn render(r: &PatchSectionResult, moved_from: Option<&str>) -> String {
    if r.op == SectionOp::Delete {
        let mut out = format!("Deleted {}", r.path);
        push_warnings(&mut out, &r.warnings);
        return out;
    }
    let mut out = r.header.clone();
    if let Some(from) = moved_from {
        out.push_str(&format!("\nMoved from {from}"));
    }
    for b in &r.block_resolutions {
        out.push_str(&format!(
            "\n{} → resolved lines {}-{} ({} lines)",
            block_op_form(b.op, b.anchor_line),
            b.start,
            b.end,
            b.end - b.start + 1
        ));
    }
    let diff = generate_diff_string(&r.before, &r.after, DIFF_CONTEXT_LINES);
    let preview = build_compact_diff_preview(&diff.diff, CompactDiffOptions::default()).preview;
    if !preview.is_empty() {
        out.push('\n');
        out.push_str(&preview);
    }
    push_warnings(&mut out, &r.warnings);
    out
}

fn push_warnings(out: &mut String, warnings: &[String]) {
    if warnings.is_empty() {
        return;
    }
    out.push_str("\n\nWarnings:\n");
    out.push_str(&warnings.join("\n"));
}
