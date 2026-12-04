//! Port of `test/core/apply-patch.test.ts`.

use std::collections::BTreeMap;
use std::path::Path;

use super::{Sandbox, create, delete, update, update_rename};
use crate::edit::env::EditEnv;
use crate::edit::patch::{
    ApplyPatchOptions, Operation, OsFileSystem, PatchError, PatchInput, apply_codex_patch,
    parse_apply_patch, parse_diff_hunks, seek_sequence,
};
use crate::edit::settings::EditSettings;
use crate::edit::test_support::{TestDir, call};

const NONE: &[&str] = &[];

// ─── seekSequence ───────────────────────────────────────────────────────────

#[test]
fn seek_sequence_exact_match_finds_sequence() {
    let r = seek_sequence(&["foo", "bar", "baz"], &["bar", "baz"], 0, false, true);
    assert_eq!(r.index, Some(1));
}

#[test]
fn seek_sequence_rstrip_match_ignores_trailing_whitespace() {
    let r = seek_sequence(&["foo   ", "bar\t\t"], &["foo", "bar"], 0, false, true);
    assert_eq!(r.index, Some(0));
}

#[test]
fn seek_sequence_trim_match_ignores_leading_and_trailing_whitespace() {
    let r = seek_sequence(&["    foo   ", "   bar\t"], &["foo", "bar"], 0, false, true);
    assert_eq!(r.index, Some(0));
}

#[test]
fn seek_sequence_pattern_longer_than_input_returns_none() {
    let r = seek_sequence(
        &["just one line"],
        &["too", "many", "lines"],
        0,
        false,
        true,
    );
    assert_eq!(r.index, None);
}

#[test]
fn seek_sequence_empty_pattern_returns_start() {
    let lines = ["foo", "bar"];
    assert_eq!(seek_sequence(&lines, NONE, 0, false, true).index, Some(0));
    assert_eq!(seek_sequence(&lines, NONE, 5, false, true).index, Some(5));
}

#[test]
fn seek_sequence_eof_mode_prefers_end_of_file() {
    let r = seek_sequence(&["a", "b", "c", "d", "e"], &["d", "e"], 0, true, true);
    assert_eq!(r.index, Some(3));
}

#[test]
fn seek_sequence_unicode_normalization_matches_dashes() {
    let lines = ["import asyncio  # local import \u{2013} avoids top\u{2011}level dep"];
    let pattern = ["import asyncio  # local import - avoids top-level dep"];
    assert_eq!(
        seek_sequence(&lines, &pattern, 0, false, true).index,
        Some(0)
    );
}

#[test]
fn seek_sequence_fuzzy_match_finds_sequence_with_minor_differences() {
    let lines = ["function greet() {", "  console.log(\"Hello!\");", "}"];
    let pattern = ["function greet() {", "  console.log(\"Hello!\")  ", "}"];
    let r = seek_sequence(&lines, &pattern, 0, false, true);
    assert_eq!(r.index, Some(0));
    assert!(r.confidence >= 0.92, "{}", r.confidence);
}

// ─── parseLegacyPatch (the production parser in the legacy test shape) ─────

fn wrap(body: &str) -> String {
    format!("*** Begin Patch\n{body}\n*** End Patch")
}

#[test]
fn legacy_rejects_invalid_first_line() {
    assert!(parse_apply_patch("bad").is_err());
}

#[test]
fn legacy_rejects_missing_end_marker() {
    assert!(parse_apply_patch("*** Begin Patch\nbad").is_err());
}

#[test]
fn legacy_parses_add_file_with_whitespace_padded_markers() {
    let result = parse_apply_patch("*** Begin Patch \n*** Add File: foo\n+hi\n *** End Patch")
        .expect("parses");
    assert_eq!(result, [create("foo", "hi\n")]);
}

#[test]
fn legacy_rejects_empty_update_file_hunk() {
    assert!(parse_apply_patch(&wrap("*** Update File: test.py")).is_err());
}

#[test]
fn legacy_parses_empty_patch() {
    assert_eq!(parse_apply_patch(&wrap("")).expect("parses"), []);
}

#[test]
fn legacy_parses_full_patch_with_all_operations() {
    let patch = wrap(
        "*** Add File: path/add.py\n+abc\n+def\n*** Delete File: path/delete.py\n*** Update File: path/update.py\n*** Move to: path/update2.py\n@@ def f():\n-    pass\n+    return 123",
    );
    let result = parse_apply_patch(&patch).expect("parses");
    assert_eq!(result.len(), 3);
    assert_eq!(result[0], create("path/add.py", "abc\ndef\n"));
    assert_eq!(result[1], delete("path/delete.py"));
    assert_eq!(result[2].op, Operation::Update);
    assert_eq!(result[2].path, "path/update.py");
    assert_eq!(result[2].rename.as_deref(), Some("path/update2.py"));
}

#[test]
fn legacy_parses_heredoc_wrapped_patch() {
    let patch = "*** Begin Patch\n*** Add File: test.txt\n+hello\n*** End Patch";
    let result = parse_apply_patch(&format!("<<'EOF'\n{patch}\nEOF\n")).expect("parses");
    assert_eq!(result.len(), 1);
}

// ─── parseDiffHunks ─────────────────────────────────────────────────────────

#[test]
fn parse_diff_hunks_parses_simple_hunk() {
    let chunks = parse_diff_hunks("@@ def f():\n-    pass\n+    return 123").expect("parses");
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].change_context.as_deref(), Some("def f():"));
    assert_eq!(chunks[0].old_lines, ["    pass"]);
    assert_eq!(chunks[0].new_lines, ["    return 123"]);
}

#[test]
fn parse_diff_hunks_parses_multiple_hunks() {
    let chunks = parse_diff_hunks("@@\n-bar\n+BAR\n@@\n-qux\n+QUX").expect("parses");
    assert_eq!(chunks.len(), 2);
}

#[test]
fn parse_diff_hunks_parses_context_lines() {
    let chunks = parse_diff_hunks("@@\n foo\n-bar\n+baz\n qux").expect("parses");
    assert_eq!(chunks[0].old_lines, ["foo", "bar", "qux"]);
    assert_eq!(chunks[0].new_lines, ["foo", "baz", "qux"]);
}

#[test]
fn parse_diff_hunks_handles_empty_marker() {
    let chunks = parse_diff_hunks("@@\n+new line").expect("parses");
    assert_eq!(chunks[0].change_context, None);
}

#[test]
fn parse_diff_hunks_handles_end_of_file_marker() {
    let chunks = parse_diff_hunks("@@\n+line\n*** End of File").expect("parses");
    assert!(chunks[0].is_end_of_file);
}

// ─── Fixture-based scenarios ────────────────────────────────────────────────

const SCENARIOS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/edit/patch/tests/fixtures/scenarios"
);

/// Relative path → file text, or `None` for a directory.
fn snapshot_dir(dir: &Path) -> BTreeMap<String, Option<String>> {
    fn walk(dir: &Path, rel: &str, out: &mut BTreeMap<String, Option<String>>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let rel_path = if rel.is_empty() {
                name
            } else {
                format!("{rel}/{name}")
            };
            let path = entry.path();
            if path.is_dir() {
                out.insert(rel_path.clone(), None);
                walk(&path, &rel_path, out);
            } else {
                let text = std::fs::read_to_string(&path).expect("read snapshot file");
                out.insert(rel_path, Some(text));
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, "", &mut out);
    out
}

fn copy_dir(src: &Path, dst: &Path) {
    let Ok(entries) = std::fs::read_dir(src) else {
        return;
    };
    for entry in entries.flatten() {
        let target = dst.join(entry.file_name());
        if entry.path().is_dir() {
            std::fs::create_dir_all(&target).expect("create dir");
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).expect("copy file");
        }
    }
}

fn run_scenario(name: &str) {
    let scenario = Path::new(SCENARIOS).join(name);
    let dir = TestDir::new("apply-patch-scenario");
    copy_dir(&scenario.join("input"), &dir.root);
    let patch = std::fs::read_to_string(scenario.join("patch.txt")).expect("patch.txt");
    // Rejection scenarios fail here; the final tree is what counts.
    let _ = apply_codex_patch(
        &patch,
        &ApplyPatchOptions::new(&dir.root),
        &mut OsFileSystem,
    );
    assert_eq!(
        snapshot_dir(&dir.root),
        snapshot_dir(&scenario.join("expected")),
        "{name}"
    );
}

#[test]
fn scenario_001_add_file() {
    run_scenario("001_add_file");
}

#[test]
fn scenario_003_multiple_chunks() {
    run_scenario("003_multiple_chunks");
}

#[test]
fn scenario_004_move_to_new_directory() {
    run_scenario("004_move_to_new_directory");
}

#[test]
fn scenario_005_rejects_empty_patch() {
    run_scenario("005_rejects_empty_patch");
}

#[test]
fn scenario_006_rejects_missing_context() {
    run_scenario("006_rejects_missing_context");
}

#[test]
fn scenario_007_rejects_missing_file_delete() {
    run_scenario("007_rejects_missing_file_delete");
}

#[test]
fn scenario_008_rejects_empty_update_hunk() {
    run_scenario("008_rejects_empty_update_hunk");
}

#[test]
fn scenario_009_requires_existing_file_for_update() {
    run_scenario("009_requires_existing_file_for_update");
}

#[test]
fn scenario_010_move_rejects_existing_destination() {
    run_scenario("010_move_rejects_existing_destination");
}

#[test]
fn scenario_011_add_rejects_existing_file() {
    run_scenario("011_add_rejects_existing_file");
}

#[test]
fn scenario_012_delete_directory_fails() {
    run_scenario("012_delete_directory_fails");
}

#[test]
fn scenario_013_rejects_invalid_hunk_header() {
    run_scenario("013_rejects_invalid_hunk_header");
}

#[test]
fn scenario_014_update_file_appends_trailing_newline() {
    run_scenario("014_update_file_appends_trailing_newline");
}

#[test]
fn scenario_016_pure_addition_update_chunk() {
    run_scenario("016_pure_addition_update_chunk");
}

#[test]
fn scenario_017_whitespace_padded_hunk_header() {
    run_scenario("017_whitespace_padded_hunk_header");
}

#[test]
fn scenario_018_whitespace_padded_patch_markers() {
    run_scenario("018_whitespace_padded_patch_markers");
}

#[test]
fn scenario_019_unicode_simple() {
    run_scenario("019_unicode_simple");
}

#[test]
fn scenario_020_delete_file_success() {
    run_scenario("020_delete_file_success");
}

#[test]
fn scenario_020_whitespace_padded_patch_marker_lines() {
    run_scenario("020_whitespace_padded_patch_marker_lines");
}

#[test]
fn scenario_021_update_file_deletion_only() {
    run_scenario("021_update_file_deletion_only");
}

#[test]
fn scenario_022_update_file_end_of_file_marker() {
    run_scenario("022_update_file_end_of_file_marker");
}

// ─── applyPatch ─────────────────────────────────────────────────────────────

#[test]
fn apply_patch_create_file() {
    let s = Sandbox::new("apply-patch-unit");
    s.apply(&create("add.txt", "ab\ncd")).expect("applies");
    assert_eq!(s.read("add.txt"), "ab\ncd\n");
}

#[test]
fn apply_patch_create_with_allow_create_overwrite_replaces_an_existing_file() {
    let s = Sandbox::new("apply-patch-unit");
    s.write("exists.txt", "original\n");
    let options = ApplyPatchOptions {
        allow_create_overwrite: true,
        ..s.options()
    };
    s.apply_with(&create("exists.txt", "replacement\n"), &options)
        .expect("applies");
    assert_eq!(s.read("exists.txt"), "replacement\n");
}

#[test]
fn apply_patch_delete_file() {
    let s = Sandbox::new("apply-patch-unit");
    s.write("del.txt", "x");
    s.apply(&delete("del.txt")).expect("applies");
    assert!(!s.exists("del.txt"));
}

#[test]
fn apply_patch_update_file() {
    let s = Sandbox::new("apply-patch-unit");
    s.write("update.txt", "foo\nbar\n");
    s.update("update.txt", "@@\n foo\n-bar\n+baz")
        .expect("applies");
    assert_eq!(s.read("update.txt"), "foo\nbaz\n");
}

#[test]
fn apply_patch_update_with_move() {
    let s = Sandbox::new("apply-patch-unit");
    s.write("src.txt", "line\n");
    let result = s
        .apply(&update_rename("src.txt", "dst.txt", "@@\n-line\n+line2"))
        .expect("applies");
    assert_eq!(result.change.new_path, Some(s.path("dst.txt")));
    assert!(!s.exists("src.txt"));
    assert_eq!(s.read("dst.txt"), "line2\n");
}

#[test]
fn apply_patch_multiple_hunks_in_single_update() {
    let s = Sandbox::new("apply-patch-unit");
    s.write("multi.txt", "foo\nbar\nbaz\nqux\n");
    s.update("multi.txt", "@@\n-bar\n+BAR\n@@\n-qux\n+QUX")
        .expect("applies");
    assert_eq!(s.read("multi.txt"), "foo\nBAR\nbaz\nQUX\n");
}

#[test]
fn apply_patch_scope_and_first_context_line_can_be_identical() {
    let s = Sandbox::new("apply-patch-unit");
    s.write(
        "scope.txt",
        "## [Unreleased]\n\n### Changed\n\n- Old entry\n",
    );
    s.update(
        "scope.txt",
        "@@ ## [Unreleased]\n ## [Unreleased]\n \n+### Added\n+\n+- New feature\n+\n ### Changed",
    )
    .expect("applies");
    assert_eq!(
        s.read("scope.txt"),
        "## [Unreleased]\n\n### Added\n\n- New feature\n\n### Changed\n\n- Old entry\n"
    );
}

#[test]
fn apply_patch_unicode_dash_matching() {
    let s = Sandbox::new("apply-patch-unit");
    s.write(
        "unicode.py",
        "import asyncio  # local import \u{2013} avoids top\u{2011}level dep\n",
    );
    s.update(
        "unicode.py",
        "@@\n-import asyncio  # local import - avoids top-level dep\n+import asyncio  # HELLO",
    )
    .expect("applies");
    assert_eq!(s.read("unicode.py"), "import asyncio  # HELLO\n");
}

#[test]
fn apply_patch_dry_run_does_not_modify_files() {
    let s = Sandbox::new("apply-patch-unit");
    s.write("dryrun.txt", "original\n");
    let options = ApplyPatchOptions {
        dry_run: true,
        ..s.options()
    };
    let result = s
        .apply_with(&update("dryrun.txt", "@@\n-original\n+modified"), &options)
        .expect("applies");
    assert_eq!(result.change.new_content.as_deref(), Some("modified\n"));
    assert_eq!(s.read("dryrun.txt"), "original\n");
}

#[test]
fn apply_patch_missing_file_for_update_fails() {
    let s = Sandbox::new("apply-patch-unit");
    let err = s
        .update("nonexistent.txt", "@@\n-foo\n+bar")
        .expect_err("missing file");
    assert!(matches!(err, PatchError::Apply(_)), "{err:?}");
}

#[test]
fn apply_patch_update_without_diff_fails() {
    let s = Sandbox::new("apply-patch-unit");
    s.write("nodiff.txt", "content\n");
    let err = s
        .apply(&PatchInput {
            diff: None,
            ..update("nodiff.txt", "")
        })
        .expect_err("no diff");
    assert!(err.to_string().contains("requires diff"), "{err}");
}

#[test]
fn apply_patch_creates_parent_directories_for_create() {
    let s = Sandbox::new("apply-patch-unit");
    s.apply(&create("nested/deep/file.txt", "content"))
        .expect("applies");
    assert_eq!(s.read("nested/deep/file.txt"), "content\n");
}

#[test]
fn apply_patch_creates_parent_directories_for_move() {
    let s = Sandbox::new("apply-patch-unit");
    s.write("src.txt", "line\n");
    s.apply(&update_rename(
        "src.txt",
        "nested/deep/dst.txt",
        "@@\n-line\n+newline",
    ))
    .expect("applies");
    assert_eq!(s.read("nested/deep/dst.txt"), "newline\n");
}

// ─── Simple replace mode (character-based fuzzy matching) ───────────────────

#[test]
fn simple_minus_plus_only_diff_uses_character_based_fuzzy_matching() {
    let s = Sandbox::new("simple-replace-test");
    s.write("fuzzy.txt", "console.log(\"Hello\");\n");
    s.update(
        "fuzzy.txt",
        "-console.log(\"Hello\");\n+console.log(\"World\");",
    )
    .expect("applies");
    assert_eq!(s.read("fuzzy.txt"), "console.log(\"World\");\n");
}

#[test]
fn simple_diff_adjusts_indentation_to_match_actual_content() {
    let s = Sandbox::new("simple-replace-test");
    s.write(
        "indent.ts",
        "function test() {\n    const x = 1;\n    return x;\n}\n",
    );
    s.update("indent.ts", "-const x = 1;\n+const x = 42;")
        .expect("applies");
    assert_eq!(
        s.read("indent.ts"),
        "function test() {\n    const x = 42;\n    return x;\n}\n"
    );
}

#[test]
fn simple_diff_with_context_lines_falls_back_to_line_based_matching() {
    let s = Sandbox::new("simple-replace-test");
    s.write(
        "context.txt",
        "header\nfoo\nbar\nmiddle\nfoo\nbaz\nfooter\n",
    );
    s.update("context.txt", "@@\n middle\n-foo\n+FOO")
        .expect("applies");
    assert_eq!(
        s.read("context.txt"),
        "header\nfoo\nbar\nmiddle\nFOO\nbaz\nfooter\n"
    );
}

#[test]
fn simple_multiple_chunks_use_line_based_matching() {
    let s = Sandbox::new("simple-replace-test");
    s.write("multi.txt", "aaa\nbbb\nccc\nddd\n");
    s.update("multi.txt", "@@\n-bbb\n+BBB\n@@\n-ddd\n+DDD")
        .expect("applies");
    assert_eq!(s.read("multi.txt"), "aaa\nBBB\nccc\nDDD\n");
}

#[test]
fn simple_diff_with_context_marker_uses_line_based_matching() {
    let s = Sandbox::new("simple-replace-test");
    s.write(
        "scoped.txt",
        "class Foo {\n  method() {\n    return 1;\n  }\n}\n",
    );
    s.update(
        "scoped.txt",
        "@@ class Foo {\n-    return 1;\n+    return 42;",
    )
    .expect("applies");
    assert_eq!(
        s.read("scoped.txt"),
        "class Foo {\n  method() {\n    return 42;\n  }\n}\n"
    );
}

#[test]
fn simple_diff_rejects_multiple_occurrences() {
    let s = Sandbox::new("simple-replace-test");
    s.write("dupe.txt", "foo\nbar\nfoo\n");
    let err = s.update("dupe.txt", "-foo\n+FOO").expect_err("ambiguous");
    assert!(err.to_string().contains("2 occurrences"), "{err}");
}

// ─── parseApplyPatch (production) ───────────────────────────────────────────

#[test]
fn parse_apply_patch_returns_patch_inputs_directly() {
    let result = parse_apply_patch(&wrap("*** Add File: foo.txt\n+hi")).expect("parses");
    assert_eq!(result, [create("foo.txt", "hi\n")]);
}

#[test]
fn parse_apply_patch_maps_update_with_rename() {
    let result = parse_apply_patch(&wrap(
        "*** Update File: a.py\n*** Move to: b.py\n@@\n-old\n+new",
    ))
    .expect("parses");
    assert_eq!(result[0].path, "a.py");
    assert_eq!(result[0].op, Operation::Update);
    assert_eq!(result[0].rename.as_deref(), Some("b.py"));
    assert!(
        result[0]
            .diff
            .as_deref()
            .is_some_and(|d| d.contains("-old"))
    );
}

#[test]
fn parse_apply_patch_zero_hunk_patch_returns_empty() {
    assert_eq!(parse_apply_patch(&wrap("")).expect("parses"), []);
}

#[test]
fn parse_apply_patch_strips_double_quoted_heredoc() {
    let inner = wrap("*** Add File: x.txt\n+content");
    let result = parse_apply_patch(&format!("<<\"EOF\"\n{inner}\nEOF")).expect("parses");
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].op, Operation::Create);
}

#[test]
fn parse_apply_patch_strips_bare_heredoc() {
    let inner = wrap("*** Add File: x.txt\n+content");
    let result = parse_apply_patch(&format!("<<EOF\n{inner}\nEOF")).expect("parses");
    assert_eq!(result.len(), 1);
}

#[test]
fn parse_apply_patch_keeps_mismatched_heredoc_quotes() {
    let inner = wrap("*** Add File: x.txt\n+content");
    assert!(parse_apply_patch(&format!("<<\"EOF'\n{inner}\nEOF")).is_err());
}

#[test]
fn parse_apply_patch_rejects_unknown_file_directive() {
    let err = parse_apply_patch(&wrap("*** Rename File: a")).expect_err("invalid header");
    assert!(
        err.to_string().contains("is not a valid hunk header"),
        "{err}"
    );
}

#[test]
fn parse_apply_patch_preserves_end_of_file_marker_inside_update_body() {
    let result = parse_apply_patch(&wrap("*** Update File: a.py\n@@\n-x\n+y\n*** End of File"))
        .expect("parses");
    assert!(
        result[0]
            .diff
            .as_deref()
            .is_some_and(|d| d.contains("*** End of File"))
    );
}

// ─── applyCodexPatch (production) ───────────────────────────────────────────

fn codex(
    s: &Sandbox,
    patch: &str,
) -> Result<crate::edit::patch::ApplyCodexPatchResult, PatchError> {
    apply_codex_patch(patch, &s.options(), &mut OsFileSystem)
}

#[test]
fn codex_zero_hunk_patch_throws_no_files_were_modified() {
    let s = Sandbox::new("codex-patch");
    let err = codex(&s, "*** Begin Patch\n*** End Patch").expect_err("empty");
    assert_eq!(err.to_string(), "No files were modified.");
}

#[test]
fn codex_multi_op_patch_applies_in_order() {
    let s = Sandbox::new("codex-patch");
    s.write("old.txt", "to delete\n");
    s.write("keep.txt", "hello\n");
    let patch = "*** Begin Patch\n*** Add File: new.txt\n+brand new\n*** Update File: keep.txt\n@@\n-hello\n+HELLO\n*** Delete File: old.txt\n*** End Patch";
    let result = codex(&s, patch).expect("applies");
    assert_eq!(result.affected.added, ["new.txt"]);
    assert_eq!(result.affected.modified, ["keep.txt"]);
    assert_eq!(result.affected.deleted, ["old.txt"]);
    assert_eq!(s.read("new.txt"), "brand new\n");
    assert_eq!(s.read("keep.txt"), "HELLO\n");
    assert!(!s.exists("old.txt"));
}

#[test]
fn codex_rename_reports_modified_under_original_path() {
    let s = Sandbox::new("codex-patch");
    s.write("src.txt", "body\n");
    let patch = "*** Begin Patch\n*** Update File: src.txt\n*** Move to: dst.txt\n@@\n-body\n+body2\n*** End Patch";
    let result = codex(&s, patch).expect("applies");
    assert_eq!(result.affected.modified, ["src.txt"]);
    assert!(result.affected.added.is_empty());
    assert!(result.affected.deleted.is_empty());
    assert!(!s.exists("src.txt"));
    assert_eq!(s.read("dst.txt"), "body2\n");
}

#[test]
fn codex_partial_success_keeps_earlier_ops_when_a_later_op_fails() {
    let s = Sandbox::new("codex-patch");
    s.write("first.txt", "a\n");
    let patch = "*** Begin Patch\n*** Update File: first.txt\n@@\n-a\n+A\n*** Update File: missing.txt\n@@\n-x\n+y\n*** End Patch";
    assert!(codex(&s, patch).is_err());
    assert_eq!(s.read("first.txt"), "A\n");
}

#[test]
fn codex_apply_patch_create_refuses_to_overwrite_an_existing_file() {
    let s = Sandbox::new("codex-patch");
    s.write("exists.txt", "original\n");
    let err = s
        .apply(&create("exists.txt", "replacement\n"))
        .expect_err("exists");
    assert!(matches!(err, PatchError::Apply(_)), "{err:?}");
    assert_eq!(s.read("exists.txt"), "original\n");
}

#[test]
fn codex_apply_patch_rename_refuses_to_overwrite_an_existing_destination() {
    let s = Sandbox::new("codex-patch");
    s.write("src.txt", "source\n");
    s.write("dst.txt", "destination\n");
    let err = s
        .apply(&update_rename(
            "src.txt",
            "dst.txt",
            "@@\n-source\n+source2",
        ))
        .expect_err("destination exists");
    assert!(matches!(err, PatchError::Apply(_)), "{err:?}");
    assert_eq!(s.read("src.txt"), "source\n");
    assert_eq!(s.read("dst.txt"), "destination\n");
}

#[test]
fn codex_add_file_over_existing_file_rejects_and_preserves_content() {
    let s = Sandbox::new("codex-patch");
    s.write("hello.txt", "kept\n");
    let patch = "*** Begin Patch\n*** Add File: hello.txt\n+overwritten\n*** End Patch";
    let err = codex(&s, patch).expect_err("exists");
    assert!(matches!(err, PatchError::Apply(_)), "{err:?}");
    assert_eq!(s.read("hello.txt"), "kept\n");
}

#[test]
fn codex_move_to_over_existing_destination_rejects_and_preserves_both_files() {
    let s = Sandbox::new("codex-patch");
    s.write("src.txt", "hello\n");
    s.write("dst.txt", "will-be-preserved\n");
    let patch = "*** Begin Patch\n*** Update File: src.txt\n*** Move to: dst.txt\n@@\n-hello\n+HELLO\n*** End Patch";
    let err = codex(&s, patch).expect_err("destination exists");
    assert!(matches!(err, PatchError::Apply(_)), "{err:?}");
    assert_eq!(s.read("src.txt"), "hello\n");
    assert_eq!(s.read("dst.txt"), "will-be-preserved\n");
}

// ─── Create-over-existing mode split ────────────────────────────────────────

// noruma has no JSON `patch` edit mode; its create-as-overwrite contract is the engine's
// `allow_create_overwrite` option.
#[test]
fn create_overwrite_option_is_a_full_file_overwrite() {
    let s = Sandbox::new("omp-apply-patch-overwrite");
    s.write("exists.txt", "original\n");
    let options = ApplyPatchOptions {
        allow_create_overwrite: true,
        ..s.options()
    };
    s.apply_with(&create("exists.txt", "replacement\n"), &options)
        .expect("applies");
    assert_eq!(s.read("exists.txt"), "replacement\n");
}

#[tokio::test]
async fn apply_patch_tool_add_file_over_an_existing_file_still_rejects() {
    let d = TestDir::new("omp-apply-patch-overwrite");
    d.write("exists.txt", "original\n");
    let env = EditEnv::new(EditSettings::default(), None);
    let tool = &crate::edit::tools::apply_patch_tools(&env)[0];
    let patch = "*** Begin Patch\n*** Add File: exists.txt\n+replacement\n*** End Patch\n";
    let out = call(tool, &d, serde_json::json!({ "input": patch })).await;
    assert!(out.is_error);
    assert!(
        out.flatten().contains("already exists"),
        "{}",
        out.flatten()
    );
    assert_eq!(d.read("exists.txt"), "original\n");
}
