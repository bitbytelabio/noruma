//! Tool specs for each edit variant.

use std::sync::Arc;

use super::env::EditEnv;
use super::settings::EditMode;
use super::{apply_patch, hashline, replace};
use crate::schema::{Value, any_strings, map, prop, s};
use crate::tool::{Spec, Tool, build, run_fn};

/// Edit tools for the env's current mode.
pub fn edit_tools(env: &Arc<EditEnv>) -> Vec<Tool> {
    match env.mode() {
        EditMode::Replace => replace_tools(env),
        EditMode::ApplyPatch => apply_patch_tools(env),
        EditMode::Hashline => vec![hashline::tool::hashline_edit_tool(env)],
    }
}

/// Replace-mode `Edit` and `MultiEdit`.
pub fn replace_tools(env: &Arc<EditEnv>) -> Vec<Tool> {
    let e = Arc::clone(env);
    let edit = build(Spec {
        name: "Edit".into(),
        description: "Performs an exact string replacement in a file. old_string must match exactly once unless replace_all is set. Read the file first so old_string matches precisely.".into(),
        prompt: "old_string must match the file exactly (whitespace included) and be unique unless replace_all is true. new_string must differ from old_string. Whitespace-only differences are tolerated when unambiguous.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("file_path", prop("string", "Path of the file to edit.")),
                    ("old_string", prop("string", "Exact text to replace.")),
                    ("new_string", prop("string", "Replacement text.")),
                    ("replace_all", prop("boolean", "Replace all occurrences.")),
                ])),
            ),
            ("required", any_strings(&["file_path", "old_string", "new_string"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(move |ctx, input, tc| {
            let env = Arc::clone(&e);
            Box::pin(async move { replace::run_edit(&env, ctx, input, tc).await })
        }),
        raw_input: false,
    });
    let e = Arc::clone(env);
    let multi = build(Spec {
        name: "MultiEdit".into(),
        description: "Applies several exact string replacements to a single file in one atomic operation. Edits are applied in order; if any old_string fails to match (or isn't unique without replace_all), the whole operation aborts and the file is left unchanged.".into(),
        prompt: "Use this instead of multiple Edit calls on the same file. Each edit's old_string must match the file as modified by the preceding edits. Read the file first.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("file_path", prop("string", "Path of the file to edit.")),
                    (
                        "edits",
                        Value::Object(map([
                            ("type", s("array")),
                            ("description", s("Edits to apply in order.")),
                            (
                                "items",
                                Value::Object(map([
                                    ("type", s("object")),
                                    (
                                        "properties",
                                        Value::Object(map([
                                            ("old_string", prop("string", "Exact text to replace.")),
                                            ("new_string", prop("string", "Replacement text.")),
                                            ("replace_all", prop("boolean", "Replace all occurrences.")),
                                        ])),
                                    ),
                                    ("required", any_strings(&["old_string", "new_string"])),
                                ])),
                            ),
                        ])),
                    ),
                ])),
            ),
            ("required", any_strings(&["file_path", "edits"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(move |ctx, input, tc| {
            let env = Arc::clone(&e);
            Box::pin(async move { replace::run_multi_edit(&env, ctx, input, tc).await })
        }),
        raw_input: false,
    });
    vec![edit, multi]
}

const APPLY_PATCH_EXAMPLE: &str = "Example:\n*** Begin Patch\n*** Add File: hello.txt\n+Hello world\n*** Update File: src/app.py\n*** Move to: src/main.py\n@@ def greet():\n-print(\"Hi\")\n+print(\"Hello, world!\")\n*** Delete File: obsolete.txt\n*** End Patch";

/// Codex-style `apply_patch`.
pub fn apply_patch_tools(env: &Arc<EditEnv>) -> Vec<Tool> {
    let e = Arc::clone(env);
    vec![build(Spec {
        name: "apply_patch".into(),
        description: "Edit files with a patch: *** Begin Patch, then per file *** Add File: P (+ lines) | *** Delete File: P | *** Update File: P [*** Move to: Q] with @@ context headers and ' '/-/+ lines, then *** End Patch. Paths are relative to the working directory. All files apply atomically.".into(),
        prompt: APPLY_PATCH_EXAMPLE.into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([(
                    "input",
                    prop(
                        "string",
                        "The entire patch, *** Begin Patch … *** End Patch.",
                    ),
                )])),
            ),
            ("required", any_strings(&["input"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(move |ctx, input, tc| {
            let env = Arc::clone(&e);
            Box::pin(async move { apply_patch::run_tool(&env, ctx, input, tc).await })
        }),
        raw_input: false,
    })]
}
