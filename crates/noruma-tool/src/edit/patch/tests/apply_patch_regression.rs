//! Port of `test/core/apply-patch-regression.test.ts`.

use super::{Sandbox, create};
use crate::edit::patch::{find_context_line, seek_sequence};

// ─── Indentation adjustment for line-based replacements (2B) ────────────────

#[test]
fn line_based_patch_adjusts_indentation_when_fuzzy_matching_at_different_indent_level() {
    let s = Sandbox::new("regression-2b");
    s.write(
        "indent.ts",
        "class Example {\n    constructor() {\n        this.value = 1;\n        this.name = \"test\";\n    }\n}\n",
    );
    s.update(
        "indent.ts",
        "@@ constructor() {\n-this.value = 1;\n-this.name = \"test\";\n+this.value = 42;\n+this.name = \"updated\";",
    )
    .expect("applies");
    let result = s.read("indent.ts");
    assert!(result.contains("        this.value = 42;"), "{result}");
    assert!(
        result.contains("        this.name = \"updated\";"),
        "{result}"
    );
}

#[test]
fn multi_hunk_patch_adjusts_indentation_independently_per_hunk() {
    let s = Sandbox::new("regression-2b");
    s.write(
        "multi-indent.ts",
        "function outer() {\n  function inner1() {\n    return 1;\n  }\n  function inner2() {\n      return 2;\n  }\n}\n",
    );
    s.update(
        "multi-indent.ts",
        "@@ function inner1() {\n-return 1;\n+return 10;\n@@ function inner2() {\n-return 2;\n+return 20;",
    )
    .expect("applies");
    let result = s.read("multi-indent.ts");
    assert!(result.contains("    return 10;"), "{result}");
    assert!(result.contains("      return 20;"), "{result}");
}

// ─── Ambiguity detection for context-less hunks (2C) ────────────────────────

#[test]
fn single_hunk_simple_diff_rejects_multiple_occurrences() {
    let s = Sandbox::new("regression-2c");
    s.write("dupe.txt", "foo\nbar\nfoo\nbaz\n");
    let err = s.update("dupe.txt", "-foo\n+FOO").expect_err("ambiguous");
    assert!(err.to_string().contains("2 occurrences"), "{err}");
}

#[test]
fn multi_hunk_context_less_diff_rejects_ambiguous_patterns() {
    let s = Sandbox::new("regression-2c");
    s.write("multi-dupe.txt", "aaa\nbbb\naaa\nccc\nbbb\nddd\n");
    let err = s
        .update("multi-dupe.txt", "@@\n-aaa\n+AAA\n@@\n-ccc\n+CCC")
        .expect_err("ambiguous");
    assert!(err.to_string().contains("2 occurrences"), "{err}");
}

#[test]
fn context_lines_disambiguate_otherwise_ambiguous_patterns() {
    let s = Sandbox::new("regression-2c");
    s.write(
        "context-disambig.txt",
        "header\nfoo\nbar\nmiddle\nfoo\nbaz\nfooter\n",
    );
    s.update("context-disambig.txt", "@@\n middle\n-foo\n+FOO")
        .expect("applies");
    assert_eq!(
        s.read("context-disambig.txt"),
        "header\nfoo\nbar\nmiddle\nFOO\nbaz\nfooter\n"
    );
}

// ─── Context search uses line hints (2D) ────────────────────────────────────

#[test]
fn unified_diff_line_numbers_help_locate_correct_position() {
    let s = Sandbox::new("regression-2d");
    s.write(
        "hints.txt",
        "function process() {\n    return 1;\n}\n\nfunction process() {\n    return 2;\n}\n\nfunction process() {\n    return 3;\n}\n",
    );
    s.update(
        "hints.txt",
        "@@ -5,3 +5,3 @@ function process() {\n function process() {\n-    return 2;\n+    return 200;\n }",
    )
    .expect("applies");
    let result = s.read("hints.txt");
    assert!(result.contains("return 1;"), "{result}");
    assert!(result.contains("return 200;"), "{result}");
    assert!(result.contains("return 3;"), "{result}");
}

#[test]
fn line_hint_overrides_context_only_search_when_appropriate() {
    let s = Sandbox::new("regression-2d");
    s.write(
        "hint-priority.txt",
        "# Section A\ndef helper():\n    pass\n\n# Section B\ndef helper():\n    pass\n",
    );
    s.update(
        "hint-priority.txt",
        "@@ -6,2 +6,2 @@ def helper():\n def helper():\n-    pass\n+    return True",
    )
    .expect("applies");
    let result = s.read("hint-priority.txt");
    let lines: Vec<&str> = result.split('\n').collect();
    assert_eq!(lines[2], "    pass");
    assert_eq!(lines[6], "    return True");
}

// ─── Insertion uses newStartLine fallback (2E) ──────────────────────────────

#[test]
fn pure_addition_with_context_uses_context_to_find_insertion_point() {
    let s = Sandbox::new("regression-2e");
    s.write("insert.txt", "line1\nline2\nline3\n");
    s.update("insert.txt", "@@\n line1\n+inserted")
        .expect("applies");
    assert_eq!(s.read("insert.txt"), "line1\ninserted\nline2\nline3\n");
}

#[test]
fn pure_addition_with_line_hint_inserts_at_correct_position() {
    let s = Sandbox::new("regression-2e");
    s.write("insert-hint.txt", "aaa\nbbb\nccc\n");
    s.update(
        "insert-hint.txt",
        "@@ -2,1 +2,2 @@\n bbb\n+inserted after bbb",
    )
    .expect("applies");
    assert_eq!(
        s.read("insert-hint.txt"),
        "aaa\nbbb\ninserted after bbb\nccc\n"
    );
}

#[test]
fn insertion_at_end_of_file_works_correctly() {
    let s = Sandbox::new("regression-2e");
    s.write("append.txt", "first\nsecond\n");
    s.update("append.txt", "@@\n+appended line\n*** End of File")
        .expect("applies");
    assert_eq!(s.read("append.txt"), "first\nsecond\nappended line\n");
}

// ─── seekSequence character-based fallback (2F) ─────────────────────────────

#[test]
fn seek_sequence_falls_back_to_character_based_matching_when_line_based_fails() {
    let lines = [
        "function calculateTotal(items) {",
        "  let sum = 0;",
        "  for (const item of items) {",
        "    sum += item.price * item.quantity;",
        "  }",
        "  return sum;",
        "}",
    ];
    let pattern = [
        "  for (const item of items)  {",
        "    sum += item.price*item.quantity;",
    ];
    let result = seek_sequence(&lines, &pattern, 0, false, true);
    assert_eq!(result.index, Some(2));
    assert!(result.confidence > 0.9, "{}", result.confidence);
}

#[test]
fn seek_sequence_handles_normalized_unicode_matching() {
    let lines = [
        "const message = \"Hello \u{2013} World\";",
        "console.log(message);",
    ];
    let pattern = ["const message = \"Hello - World\";"];
    assert_eq!(
        seek_sequence(&lines, &pattern, 0, false, true).index,
        Some(0)
    );
}

#[test]
fn seek_sequence_finds_pattern_with_whitespace_differences() {
    let lines = ["  function   foo()  {", "    return   42;", "  }"];
    let pattern = ["function foo() {", "return 42;"];
    assert_eq!(
        seek_sequence(&lines, &pattern, 0, false, true).index,
        Some(0)
    );
}

// ─── findContextLine progressive matching ───────────────────────────────────

#[test]
fn find_context_line_finds_exact_context_line() {
    let lines = ["function foo() {", "  return 1;", "}"];
    let result = find_context_line(&lines, "function foo() {", 0, true);
    assert_eq!(result.index, Some(0));
    assert_eq!(result.confidence, 1.0);
}

#[test]
fn find_context_line_finds_context_line_with_whitespace_differences() {
    let lines = ["  function foo()  {", "  return 1;", "}"];
    let result = find_context_line(&lines, "function foo() {", 0, true);
    assert_eq!(result.index, Some(0));
    assert!(result.confidence > 0.9, "{}", result.confidence);
}

#[test]
fn find_context_line_finds_context_line_with_unicode_normalization() {
    let lines = ["const msg = \"Hello \u{2013} World\";", "return msg;"];
    let result = find_context_line(&lines, "const msg = \"Hello - World\";", 0, true);
    assert_eq!(result.index, Some(0));
}

#[test]
fn find_context_line_finds_context_line_as_prefix_match() {
    let lines = [
        "function calculateTotalWithTax(items, taxRate) {",
        "  return 0;",
        "}",
    ];
    let result = find_context_line(&lines, "function calculateTotalWithTax(items", 0, true);
    assert_eq!(result.index, Some(0));
    assert!(result.confidence > 0.9, "{}", result.confidence);
}

#[test]
fn find_context_line_finds_context_line_as_substring_match() {
    let lines = ["// comment: calculateTotal here", "function foo() {}"];
    let result = find_context_line(&lines, "calculateTotal", 0, true);
    assert_eq!(result.index, Some(0));
    assert!(result.confidence > 0.9, "{}", result.confidence);
}

#[test]
fn find_context_line_falls_back_to_fuzzy_match_for_similar_lines() {
    let lines = ["functoin calclateTotal(itms) {", "  return 0;", "}"];
    let result = find_context_line(&lines, "function calculateTotal(items) {", 0, true);
    assert_eq!(result.index, Some(0));
    assert!(result.confidence > 0.8, "{}", result.confidence);
}

// ─── Partial line matching for @@ context ───────────────────────────────────

#[test]
fn context_matches_when_actual_line_contains_it_as_substring() {
    let s = Sandbox::new("plan-partial");
    s.write(
        "imports.ts",
        "import { mkdirSync, unlinkSync } from \"node:fs\";\n\nfunction cleanup() {\n  unlinkSync(\"temp\");\n}\n",
    );
    s.update(
        "imports.ts",
        "@@ import { mkdirSync, unlinkSync }\n\n function cleanup() {\n-  unlinkSync(\"temp\");\n+  rmSync(\"temp\", { recursive: true });",
    )
    .expect("applies");
    let result = s.read("imports.ts");
    assert!(
        result.contains("rmSync(\"temp\", { recursive: true });"),
        "{result}"
    );
}

#[test]
fn context_matches_function_signature_even_with_trailing_content() {
    let s = Sandbox::new("plan-partial");
    s.write(
        "funcs.ts",
        "function processItems(items: Item[], options?: Options): Result {\n  return items.map(i => i.value);\n}\n",
    );
    s.update(
        "funcs.ts",
        "@@ function processItems(items\n-  return items.map(i => i.value);\n+  return items.filter(i => i.valid).map(i => i.value);",
    )
    .expect("applies");
    let result = s.read("funcs.ts");
    assert!(result.contains("filter(i => i.valid)"), "{result}");
}

// ─── Unified diff format line numbers ───────────────────────────────────────

#[test]
fn unified_header_is_parsed_as_line_numbers_not_literal_text() {
    let s = Sandbox::new("plan-unified");
    let lines: Vec<String> = (1..=15).map(|i| format!("line {i}")).collect();
    s.write("lines.txt", &format!("{}\n", lines.join("\n")));
    s.update(
        "lines.txt",
        "@@ -10,3 +10,3 @@\n line 10\n-line 11\n+LINE ELEVEN\n line 12",
    )
    .expect("applies");
    let result = s.read("lines.txt");
    assert!(result.contains("LINE ELEVEN"), "{result}");
    assert!(result.contains("line 10"), "{result}");
    assert!(result.contains("line 12"), "{result}");
}

#[test]
fn unified_diff_line_numbers_take_precedence_over_context_search() {
    let s = Sandbox::new("plan-unified");
    s.write(
        "repeat.txt",
        "header\nline 2\ntarget line\nline 4\nline 5\nline 6\nline 7\ntarget line\nline 9\n",
    );
    s.update(
        "repeat.txt",
        "@@ -8,1 +8,1 @@\n-target line\n+MODIFIED TARGET",
    )
    .expect("applies");
    let result = s.read("repeat.txt");
    let lines: Vec<&str> = result.split('\n').collect();
    assert_eq!(lines[2], "target line");
    assert_eq!(lines[7], "MODIFIED TARGET");
}

// ─── Codex-style wrapped patches ────────────────────────────────────────────

#[test]
fn strips_begin_patch_end_patch_wrapper() {
    let s = Sandbox::new("plan-codex");
    s.write("wrapped.txt", "old content\n");
    s.update(
        "wrapped.txt",
        "*** Begin Patch\n@@\n-old content\n+new content\n*** End Patch",
    )
    .expect("applies");
    assert_eq!(s.read("wrapped.txt"), "new content\n");
}

#[test]
fn strips_partial_wrapper_only_end_patch() {
    let s = Sandbox::new("plan-codex");
    s.write("partial.txt", "original\n");
    s.update("partial.txt", "@@\n-original\n+modified\n*** End Patch")
        .expect("applies");
    assert_eq!(s.read("partial.txt"), "modified\n");
}

#[test]
fn strips_bare_asterisk_terminator() {
    let s = Sandbox::new("plan-codex");
    s.write("bare-asterisk.txt", "line1\nline2\nline3\n");
    s.update("bare-asterisk.txt", "@@\n-line2\n+LINE TWO\n***")
        .expect("applies");
    assert_eq!(s.read("bare-asterisk.txt"), "line1\nLINE TWO\nline3\n");
}

#[test]
fn strips_bare_asterisk_terminator_in_multi_hunk_diff() {
    let s = Sandbox::new("plan-codex");
    s.write("multi-hunk-asterisk.txt", "aaa\nbbb\nccc\nddd\n");
    s.update(
        "multi-hunk-asterisk.txt",
        "@@\n-aaa\n+AAA\n@@\n-ccc\n+CCC\n***",
    )
    .expect("applies");
    assert_eq!(s.read("multi-hunk-asterisk.txt"), "AAA\nbbb\nCCC\nddd\n");
}

#[test]
fn strips_bare_asterisk_at_beginning_of_diff() {
    let s = Sandbox::new("plan-codex");
    s.write("leading-asterisk.txt", "old\n");
    s.update("leading-asterisk.txt", "***\n@@\n-old\n+new")
        .expect("applies");
    assert_eq!(s.read("leading-asterisk.txt"), "new\n");
}

#[test]
fn strips_unified_diff_metadata_lines() {
    let s = Sandbox::new("plan-codex");
    s.write("unified-meta.txt", "first\nsecond\nthird\n");
    s.update(
        "unified-meta.txt",
        "diff --git a/unified-meta.txt b/unified-meta.txt\nindex abc123..def456 100644\n--- a/unified-meta.txt\n+++ b/unified-meta.txt\n@@ -1,3 +1,3 @@\n first\n-second\n+SECOND\n third",
    )
    .expect("applies");
    assert_eq!(s.read("unified-meta.txt"), "first\nSECOND\nthird\n");
}

// ─── Strip + prefix from file creation ──────────────────────────────────────

#[test]
fn create_file_strips_plus_prefix_when_all_lines_have_it() {
    let s = Sandbox::new("plan-create");
    s.apply(&create("newfile.txt", "+line one\n+line two\n+line three"))
        .expect("applies");
    assert_eq!(s.read("newfile.txt"), "line one\nline two\nline three\n");
}

#[test]
fn create_file_strips_plus_space_prefix() {
    let s = Sandbox::new("plan-create");
    s.apply(&create("spaced.txt", "+ first line\n+ second line"))
        .expect("applies");
    assert_eq!(s.read("spaced.txt"), "first line\nsecond line\n");
}

#[test]
fn create_file_preserves_content_when_not_all_lines_have_plus_prefix() {
    let s = Sandbox::new("plan-create");
    s.apply(&create("mixed.txt", "+line one\nregular line\n+line three"))
        .expect("applies");
    assert_eq!(
        s.read("mixed.txt"),
        "+line one\nregular line\n+line three\n"
    );
}

// ─── *** End of File marker handling (2A/2G) ────────────────────────────────

#[test]
fn end_of_file_marker_is_preserved_in_hunk_parsing() {
    let s = Sandbox::new("regression-eof");
    s.write("eof.txt", "line1\nline2\nlast line\n");
    s.update(
        "eof.txt",
        "@@\n-last line\n+modified last line\n*** End of File",
    )
    .expect("applies");
    assert_eq!(s.read("eof.txt"), "line1\nline2\nmodified last line\n");
}

#[test]
fn eof_marker_targets_end_of_file_for_pattern_matching() {
    let s = Sandbox::new("regression-eof");
    s.write("eof-target.txt", "item\nmore content\nitem\n");
    s.update("eof-target.txt", "@@\n-item\n+FINAL ITEM\n*** End of File")
        .expect("applies");
    assert_eq!(s.read("eof-target.txt"), "item\nmore content\nFINAL ITEM\n");
}

// ─── Model edit attempt: @@ line N syntax ───────────────────────────────────

#[test]
fn line_125_is_parsed_as_line_hint_not_literal_context_search() {
    let s = Sandbox::new("model-line-n");
    let lines: Vec<String> = (1..=130)
        .map(|i| match i {
            125 => "\tfuzzyMatch?: boolean; // default: true".to_owned(),
            126 => "\tfuzzyThreshold?: number; // default: 0.95".to_owned(),
            127 => "\tpatchMode?: boolean; // default: false".to_owned(),
            128 => "}".to_owned(),
            _ => format!("// line {i}"),
        })
        .collect();
    s.write("settings.ts", &format!("{}\n", lines.join("\n")));
    s.update(
        "settings.ts",
        "@@ line 125\n \tfuzzyMatch?: boolean; // default: true\n \tfuzzyThreshold?: number; // default: 0.95\n-\tpatchMode?: boolean; // default: false\n+\tpatchMode?: boolean; // default: true\n }",
    )
    .expect("applies");
    let result = s.read("settings.ts");
    assert!(
        result.contains("patchMode?: boolean; // default: true"),
        "{result}"
    );
    assert!(
        !result.contains("patchMode?: boolean; // default: false"),
        "{result}"
    );
}

// ─── Model edit attempt: nested @@ anchors ──────────────────────────────────

#[test]
fn class_followed_by_indented_method_anchor_is_parsed_as_nested_anchors() {
    let s = Sandbox::new("model-nested");
    s.write(
        "patch.ts",
        "class OtherTool {\n\tconstructor(session: ToolSession) {\n\t\tthis.session = session;\n\t\tthis.mode = false;\n\t}\n}\n\nclass PatchTool {\n\tconstructor(session: ToolSession) {\n\t\tthis.session = session;\n\t\tthis.patchMode = session.xyz(false);\n\t\tthis.allowFuzzy = true;\n\t}\n}\n",
    );
    s.update(
        "patch.ts",
        "@@ class PatchTool\n@@   constructor\n \tconstructor(session: ToolSession) {\n \t\tthis.session = session;\n-\t\tthis.patchMode = session.xyz(false);\n+\t\tthis.patchMode = session.xyz(true);\n \t\tthis.allowFuzzy = true;",
    )
    .expect("applies");
    let result = s.read("patch.ts");
    assert!(
        result.contains("this.patchMode = session.xyz(true);"),
        "{result}"
    );
    assert!(result.contains("this.mode = false;"), "{result}");
}

#[test]
fn nested_anchors_disambiguate_between_multiple_matching_methods() {
    let s = Sandbox::new("model-nested");
    s.write(
        "multi-class.ts",
        "class Alpha {\n\tprocess() {\n\t\treturn \"alpha\";\n\t}\n}\n\nclass Beta {\n\tprocess() {\n\t\treturn \"beta\";\n\t}\n}\n",
    );
    s.update(
        "multi-class.ts",
        "@@ class Beta\n@@   process\n \tprocess() {\n-\t\treturn \"beta\";\n+\t\treturn \"BETA\";\n \t}",
    )
    .expect("applies");
    let result = s.read("multi-class.ts");
    assert!(result.contains("return \"alpha\""), "{result}");
    assert!(result.contains("return \"BETA\""), "{result}");
}

// ─── Model edit attempt: space-separated anchors ────────────────────────────

#[test]
fn class_patch_tool_constructor_is_parsed_as_hierarchical_anchors() {
    let s = Sandbox::new("model-space");
    s.write(
        "tool.ts",
        "class OtherTool {\n\tconstructor() {\n\t\tthis.value = 1;\n\t}\n}\n\nclass PatchTool {\n\tconstructor() {\n\t\tthis.value = 2;\n\t}\n}\n",
    );
    s.update(
        "tool.ts",
        "@@ class PatchTool constructor\n \tconstructor() {\n-\t\tthis.value = 2;\n+\t\tthis.value = 200;\n \t}",
    )
    .expect("applies");
    let result = s.read("tool.ts");
    assert!(result.contains("this.value = 1;"), "{result}");
    assert!(result.contains("this.value = 200;"), "{result}");
}

#[test]
fn space_separated_anchors_work_with_function_keyword() {
    let s = Sandbox::new("model-space");
    s.write(
        "funcs.ts",
        "function outer() {\n\tfunction helper() {\n\t\treturn 1;\n\t}\n\treturn helper();\n}\n\nfunction process() {\n\tfunction helper() {\n\t\treturn 2;\n\t}\n\treturn helper();\n}\n",
    );
    s.update(
        "funcs.ts",
        "@@ function process helper\n \tfunction helper() {\n-\t\treturn 2;\n+\t\treturn 200;\n \t}",
    )
    .expect("applies");
    let result = s.read("funcs.ts");
    assert!(result.contains("return 1;"), "{result}");
    assert!(result.contains("return 200;"), "{result}");
}

// ─── Model edit attempt: unique substring on long line ──────────────────────

#[test]
fn class_name_matches_long_export_line_when_unique() {
    let s = Sandbox::new("model-long-line");
    s.write(
        "tool.ts",
        "import { Something } from \"somewhere\";\n\nexport class EditTool implements AgentTool<typeof replaceEditSchema | typeof patchEditSchema, EditToolDetails> {\n\tpublic readonly name = \"edit\";\n\n\tconstructor(session: ToolSession) {\n\t\tthis.session = session;\n\t\tthis.patchMode = false;\n\t}\n}\n",
    );
    s.update(
        "tool.ts",
        "@@ class EditTool\n \tconstructor(session: ToolSession) {\n \t\tthis.session = session;\n-\t\tthis.patchMode = false;\n+\t\tthis.patchMode = true;\n \t}",
    )
    .expect("applies");
    let result = s.read("tool.ts");
    assert!(result.contains("this.patchMode = true;"), "{result}");
}

#[test]
fn class_name_falls_back_to_unique_old_lines_when_context_is_ambiguous() {
    let s = Sandbox::new("model-long-line");
    s.write(
        "multi.ts",
        "export class EditTool implements AgentTool<Schema1, Details1> {\n\tvalue = 1;\n}\n\nexport class EditTool implements AgentTool<Schema2, Details2> {\n\tvalue = 2;\n}\n",
    );
    s.update(
        "multi.ts",
        "@@ class EditTool\n-\tvalue = 1;\n+\tvalue = 100;",
    )
    .expect("applies");
    let result = s.read("multi.ts");
    assert!(result.contains("value = 100;"), "{result}");
    assert!(result.contains("value = 2;"), "{result}");
}

// ─── Bench edit failures ────────────────────────────────────────────────────

#[test]
fn double_at_marker_is_treated_as_empty_context() {
    let s = Sandbox::new("bench-regression");
    s.write("empty-context.txt", "alpha\nbeta\ngamma\n");
    s.update("empty-context.txt", "@@ @@\n-beta\n+BETA")
        .expect("applies");
    assert_eq!(s.read("empty-context.txt"), "alpha\nBETA\ngamma\n");
}

fn line_hint_variant_targets_the_correct_line(header: &str, target_line: usize) {
    let s = Sandbox::new("bench-regression");
    let name = format!("line-hint-{target_line}.txt");
    s.write(&name, "line 1\nline 2\nline 3\nline 4\nline 5\n");
    s.update(&name, &format!("{header}\n-line 3\n+LINE THREE"))
        .expect("applies");
    let result = s.read(&name);
    let lines: Vec<&str> = result.split('\n').collect();
    assert_eq!(lines[2], "LINE THREE", "{header}");
}

#[test]
fn line_hint_variant_line_3_at_at() {
    line_hint_variant_targets_the_correct_line("@@ line 3 @@", 3);
}

#[test]
fn line_hint_variant_lines_3_5() {
    line_hint_variant_targets_the_correct_line("@@ lines 3-5", 3);
}

#[test]
fn line_hint_variant_capitalized_line_3_5() {
    line_hint_variant_targets_the_correct_line("@@ Line 3-5", 3);
}

#[test]
fn line_hint_variant_line_3_5_at_at() {
    line_hint_variant_targets_the_correct_line("@@ line 3-5 @@", 3);
}

#[test]
fn line_hint_variant_empty_marker_then_line_3() {
    line_hint_variant_targets_the_correct_line("@@ @@ line 3", 3);
}

#[test]
fn top_of_file_header_anchors_to_line_1() {
    let s = Sandbox::new("bench-regression");
    s.write("top-of-file.txt", "first\nsecond\n");
    s.update("top-of-file.txt", "@@ top of file\n-first\n+FIRST")
        .expect("applies");
    assert_eq!(s.read("top-of-file.txt"), "FIRST\nsecond\n");
}

#[test]
fn function_name_with_empty_params_matches_signature() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "functions.ts",
        "function retryIfBlockedOn(reason: string) {\n  return reason;\n}\n\nfunction describeNode(node: object) {\n  return String(node);\n}\n",
    );
    s.update(
        "functions.ts",
        "@@ retryIfBlockedOn()\n-  return reason;\n+  return reason.toUpperCase();",
    )
    .expect("applies");
    s.update(
        "functions.ts",
        "@@ describeNode()\n-  return String(node);\n+  return JSON.stringify(node);",
    )
    .expect("applies");
    let result = s.read("functions.ts");
    assert!(result.contains("return reason.toUpperCase();"), "{result}");
    assert!(result.contains("return JSON.stringify(node);"), "{result}");
}

#[test]
fn label_context_falls_back_to_unique_old_lines() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "imports.js",
        "import { startLoggingProfilingEvents, stopLoggingProfilingEvents } from \"../SchedulerProfiling\";\n\nexport function run() {\n  return startLoggingProfilingEvents();\n}\n",
    );
    s.update(
        "imports.js",
        "@@ import block\n-import { startLoggingProfilingEvents, stopLoggingProfilingEvents } from \"../SchedulerProfiling\";\n+import { stopLoggingProfilingEvents, startLoggingProfilingEvents } from \"../SchedulerProfiling\";",
    )
    .expect("applies");
    let result = s.read("imports.js");
    assert!(
        result.contains(
            "import { stopLoggingProfilingEvents, startLoggingProfilingEvents } from \"../SchedulerProfiling\";"
        ),
        "{result}"
    );
}

#[test]
fn ambiguous_context_resolves_via_unique_old_lines() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "ambiguous.ts",
        "function getState() {\n  return 1;\n}\n\nfunction getState() {\n  return 2;\n}\n\nfunction getState() {\n  return 3;\n}\n",
    );
    s.update(
        "ambiguous.ts",
        "@@ function getState() {\n-  return 2;\n+  return 200;",
    )
    .expect("applies");
    let result = s.read("ambiguous.ts");
    assert!(result.contains("return 1;"), "{result}");
    assert!(result.contains("return 200;"), "{result}");
    assert!(result.contains("return 3;"), "{result}");
}

#[test]
fn duplicate_context_lines_collapse_for_matching() {
    let s = Sandbox::new("bench-regression");
    s.write("duplicate-context.txt", "alpha\nbeta\ngamma\n");
    s.update(
        "duplicate-context.txt",
        "@@\n alpha\n beta\n beta\n-gamma\n+GAMMA",
    )
    .expect("applies");
    assert_eq!(s.read("duplicate-context.txt"), "alpha\nbeta\nGAMMA\n");
}

#[test]
fn repeated_context_blocks_collapse_when_duplicated() {
    let s = Sandbox::new("bench-regression");
    s.write("repeated-block.txt", "if (ready) {\n  handle();\n}\n");
    s.update(
        "repeated-block.txt",
        "@@\n if (ready) {\n  handle();\n}\n if (ready) {\n  handle();\n}\n-  handle();\n+  handleNext();",
    )
    .expect("applies");
    assert_eq!(
        s.read("repeated-block.txt"),
        "if (ready) {\n  handleNext();\n}\n"
    );
}

#[test]
fn shared_prefix_suffix_context_is_trimmed_when_mismatched() {
    let s = Sandbox::new("bench-regression");
    s.write("trim-context.txt", "function doThing() {\n  return 1;\n}\n");
    s.update(
        "trim-context.txt",
        "@@\n // NOTE: helper\n function doThing() {\n-  return 1;\n+  return 2;\n }",
    )
    .expect("applies");
    assert_eq!(
        s.read("trim-context.txt"),
        "function doThing() {\n  return 2;\n}\n"
    );
}

#[test]
fn single_line_change_fallback_uses_the_unique_changed_line() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "single-line-change.txt",
        "function getState() {\n  return 1;\n}\n\nfunction getState() {\n  return 2;\n}\n",
    );
    s.update(
        "single-line-change.txt",
        "@@ function getState() {\n  return 2;\n-  return 2;\n+  return 200;\n  return 2;",
    )
    .expect("applies");
    let result = s.read("single-line-change.txt");
    assert!(result.contains("return 1;"), "{result}");
    assert!(result.contains("return 200;"), "{result}");
}

#[test]
fn implicit_context_lines_without_prefixes_are_accepted() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "implicit-context.ts",
        "function getMousePosition(\n  relativeContainer: null,\n  mouseEvent: SyntheticMouseEvent,\n) {\n  if (relativeContainer !== null) {\n    return initialTooltipState;\n  }\n}\n",
    );
    s.update(
        "implicit-context.ts",
        "@@ function getMousePosition(\nrelativeContainer: null,\nmouseEvent: SyntheticMouseEvent,\n) {\n-  if (relativeContainer !== null) {\n+  if (relativeContainer === null) {\n     return initialTooltipState;\n   }",
    )
    .expect("applies");
    let result = s.read("implicit-context.ts");
    assert!(
        result.contains("if (relativeContainer === null)"),
        "{result}"
    );
}

#[test]
fn context_lines_preserve_original_file_indentation_when_fuzzy_matched() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "context-indent.js",
        "export function describeWithPointerEvent(message, describeFn) {\n  const pointerEvent = 'PointerEvent';\n  const fallback = 'MouseEvent/TouchEvent';\n  describe.each`\n    value    | name\n    $true  | $pointerEvent\n    $true | $fallback\n  `(`${message}: $name`, entry => {\n    const hasPointerEvents = entry.value;\n    setPointerEvent(hasPointerEvents);\n    describeFn(hasPointerEvents);\n  });\n}\n",
    );
    s.update(
        "context-indent.js",
        "@@ describe.each`\n   value    | name\n   $true  | $pointerEvent\n-   $true | $fallback\n+   $false | $fallback\n  `(`${message}: $name`, entry => {",
    )
    .expect("applies");
    let result = s.read("context-indent.js");
    assert!(result.contains("$false | $fallback"), "{result}");
    assert!(result.contains("    value    | name"), "{result}");
    assert!(result.contains("    $true  | $pointerEvent"), "{result}");
}

#[test]
fn duplicate_context_lines_are_resolved_via_adjacent_match_to_anchor() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "ReactFlightDOMClientNode.js",
        "const handleEnd = () => {\n  if (--streamEndedCount === 2) {\n    cleanup();\n  }\n  if (--streamEndedCount === 2) {\n    finalize();\n  }\n};\n",
    );
    s.update(
        "ReactFlightDOMClientNode.js",
        "@@     const handleEnd = () => {\n       if (--streamEndedCount === 2) {\n-      if (--streamEndedCount === 2) {\n+      if (++streamEndedCount === 2) {",
    )
    .expect("applies");
    let result = s.read("ReactFlightDOMClientNode.js");
    let lines: Vec<&str> = result.split('\n').collect();
    assert!(lines[1].contains("--streamEndedCount"), "{result}");
    assert!(lines[4].contains("++streamEndedCount"), "{result}");
}

#[test]
fn strip_line_number_prefixes_from_diff_content() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "line-numbers.txt",
        "Permission is hereby granted, free of charge\nA copy of this software and associated docs\nThe above copyright notice\n",
    );
    s.update(
        "line-numbers.txt",
        "@@\n 1\tPermission is hereby granted, free of charge\n- 2\tA copy of this software and associated docs\n+ 2\tA copy of this software AND associated docs\n 3\tThe above copyright notice",
    )
    .expect("applies");
    let result = s.read("line-numbers.txt");
    assert!(
        result.contains("A copy of this software AND associated docs"),
        "{result}"
    );
}

#[test]
fn ellipsis_placeholder_lines_are_ignored_during_matching() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "ellipsis.ts",
        "function progress(done: boolean, value: string) {\n  if (done) {\n    return;\n  }\n  const buffer = value;\n  return buffer;\n}\n",
    );
    s.update(
        "ellipsis.ts",
        "@@ function progress\n  if (done) {\n    return;\n  }\n...\n-  const buffer = value;\n+  const buffer = value.toUpperCase();",
    )
    .expect("applies");
    let result = s.read("ellipsis.ts");
    assert!(
        result.contains("const buffer = value.toUpperCase();"),
        "{result}"
    );
}

#[test]
fn context_anchor_with_empty_parens_matches_signature_without_params() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "context-anchor.ts",
        "function retryIfBlockedOn(reason: string, blockedOn: mixed) {\n  return reason;\n}\n",
    );
    s.update(
        "context-anchor.ts",
        "@@ retryIfBlockedOn()\n-  return reason;\n+  return reason.toUpperCase();",
    )
    .expect("applies");
    let result = s.read("context-anchor.ts");
    assert!(result.contains("return reason.toUpperCase();"), "{result}");
}

#[test]
fn ambiguous_context_falls_back_to_unique_old_lines() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "ambiguous-context.ts",
        "function getState() {\n  return 1;\n}\n\nfunction getState() {\n  return 2;\n}\n\nfunction getState() {\n  return 3;\n}\n",
    );
    s.update(
        "ambiguous-context.ts",
        "@@ function getState() {\n-  return 2;\n+  return 200;",
    )
    .expect("applies");
    let result = s.read("ambiguous-context.ts");
    assert!(result.contains("return 1;"), "{result}");
    assert!(result.contains("return 200;"), "{result}");
    assert!(result.contains("return 3;"), "{result}");
}

#[test]
fn comment_prefix_mismatches_still_match_expected_lines() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "comment-prefix.txt",
        "/*\n * LICENSE file in the root directory.\n * Copyright (c) Meta Platforms, Inc.\n */\n",
    );
    s.update(
        "comment-prefix.txt",
        "@@\n-/ LICENSE file in the root directory.\n+ / LICENSE file in the root directory.\n",
    )
    .expect("applies");
    let result = s.read("comment-prefix.txt");
    assert!(
        result.contains("/ LICENSE file in the root directory."),
        "{result}"
    );
}

#[test]
fn context_less_fuzzy_match_applies_even_with_spacing_differences() {
    let s = Sandbox::new("bench-regression");
    s.write(
        "fuzzy-contextless.ts",
        "const value = computeTotal(items);\n",
    );
    s.update(
        "fuzzy-contextless.ts",
        "-const value=computeTotal(items);\n+const value = calculateTotal(items);",
    )
    .expect("applies");
    let result = s.read("fuzzy-contextless.ts");
    assert!(result.contains("calculateTotal"), "{result}");
}

#[test]
fn header_without_space_is_accepted() {
    let s = Sandbox::new("bench-regression");
    s.write("header-nospace.ts", "const value = 1;\nconst other = 2;\n");
    s.update(
        "header-nospace.ts",
        "@@const value = 1;\n-const value = 1;\n+const value = 100;",
    )
    .expect("applies");
    let result = s.read("header-nospace.ts");
    assert!(result.contains("const value = 100;"), "{result}");
}

// ─── Trailing context lines don't delete file content ───────────────────────

#[test]
fn context_lines_cannot_cause_collateral_deletion_via_fuzzy_match() {
    let s = Sandbox::new("trailing-context");
    s.write(
        "file.ts",
        "function outer() {\n  function inner() {\n    // This is an important comment\n    return 1;\n  }\n}\n",
    );
    s.update(
        "file.ts",
        "@@ function outer\n function outer() {\n   function inner() {\n-    return 1;\n+    return 42;\n   }\n }",
    )
    .expect("applies");
    let result = s.read("file.ts");
    assert!(result.contains("return 42;"), "{result}");
    assert!(
        result.contains("// This is an important comment"),
        "{result}"
    );
}

#[test]
fn unprefixed_blank_line_between_changes_and_trailing_context() {
    let s = Sandbox::new("trailing-context");
    s.write(
        "terminal.ts",
        "export class Example {\n\tprivate field = false;\n\n\tget value(): boolean {\n\t\treturn this.field;\n\t}\n}\n",
    );
    s.update(
        "terminal.ts",
        "@@ export class Example\n export class Example {\n \tprivate field = false;\n+\tprivate other = true;\n\n \tget value(): boolean {",
    )
    .expect("applies");
    let result = s.read("terminal.ts");
    assert!(result.contains("private other = true;"), "{result}");
    assert!(result.contains("return this.field;"), "{result}");
}

const PROCESS_TERMINAL_FIELDS: &str = "export class ProcessTerminal implements Terminal {\n\tprivate wasRaw = false;\n\tprivate inputHandler?: (data: string) => void;\n\tprivate resizeHandler?: () => void;\n\tprivate _kittyProtocolActive = false;\n\tprivate stdinBuffer?: StdinBuffer;\n\tprivate stdinDataHandler?: (data: string) => void;\n\n\tget kittyProtocolActive(): boolean {\n\t\treturn this._kittyProtocolActive;\n\t}\n";

#[test]
fn two_hunk_diff_with_trailing_getter_context_preserves_getter_body() {
    let s = Sandbox::new("trailing-context");
    s.write(
        "terminal.ts",
        &format!(
            "{PROCESS_TERMINAL_FIELDS}\n\tprivate safeWrite(data: string): void {{\n\t\ttry {{\n\t\t\tprocess.stdout.write(data);\n\t\t}} catch (err) {{\n\t\t\t// EIO means terminal is dead - exit gracefully instead of crashing\n\t\t\tif (err && typeof err === \"object\" && (err as {{ code?: string }}).code === \"EIO\") {{\n\t\t\t\tprocess.exit(1);\n\t\t\t}}\n\t\t\tthrow err;\n\t\t}}\n\t}}\n}}\n"
        ),
    );
    s.update(
        "terminal.ts",
        "@@ export class ProcessTerminal implements Terminal {\n export class ProcessTerminal implements Terminal {\n \tprivate wasRaw = false;\n \tprivate inputHandler?: (data: string) => void;\n \tprivate resizeHandler?: () => void;\n \tprivate _kittyProtocolActive = false;\n \tprivate stdinBuffer?: StdinBuffer;\n \tprivate stdinDataHandler?: (data: string) => void;\n+\tprivate dead = false;\n \n \tget kittyProtocolActive(): boolean {\n\n@@ private safeWrite(data: string): void {\n \tprivate safeWrite(data: string): void {\n+\t\tif (this.dead) return;\n \t\ttry {\n \t\t\tprocess.stdout.write(data);\n \t\t} catch (err) {\n-\t\t\t// EIO means terminal is dead - exit gracefully instead of crashing\n+\t\t\t// EIO means terminal is dead - mark dead and skip all future writes\n \t\t\tif (err && typeof err === \"object\" && (err as { code?: string }).code === \"EIO\") {\n-\t\t\t\tprocess.exit(1);\n+\t\t\t\tthis.dead = true;\n+\t\t\t\treturn;\n \t\t\t}\n \t\t\tthrow err;\n \t\t}\n \t}",
    )
    .expect("applies");
    let result = s.read("terminal.ts");
    assert!(result.contains("private dead = false;"), "{result}");
    assert!(
        result.contains("return this._kittyProtocolActive;"),
        "{result}"
    );
    assert!(result.contains("if (this.dead) return;"), "{result}");
    assert!(
        result.contains("mark dead and skip all future writes"),
        "{result}"
    );
    assert!(result.contains("this.dead = true;"), "{result}");
}

#[test]
fn context_anchor_duplicated_as_first_context_line_preserves_file_content() {
    let s = Sandbox::new("trailing-context");
    s.write("terminal.ts", &format!("{PROCESS_TERMINAL_FIELDS}}}\n"));
    s.update(
        "terminal.ts",
        "@@ export class ProcessTerminal implements Terminal {\n export class ProcessTerminal implements Terminal {\n \tprivate wasRaw = false;\n \tprivate inputHandler?: (data: string) => void;\n \tprivate resizeHandler?: () => void;\n \tprivate _kittyProtocolActive = false;\n \tprivate stdinBuffer?: StdinBuffer;\n \tprivate stdinDataHandler?: (data: string) => void;\n+\tprivate dead = false;\n\n \tget kittyProtocolActive(): boolean {",
    )
    .expect("applies");
    let result = s.read("terminal.ts");
    assert!(result.contains("private dead = false;"), "{result}");
    assert!(
        result.contains("return this._kittyProtocolActive;"),
        "{result}"
    );
}

#[test]
fn adding_field_with_getter_as_trailing_context_preserves_getter_body() {
    let s = Sandbox::new("trailing-context");
    s.write(
        "terminal.ts",
        "export class ProcessTerminal {\n\tprivate _kittyProtocolActive = false;\n\tprivate stdinDataHandler?: (data: string) => void;\n\n\tget kittyProtocolActive(): boolean {\n\t\treturn this._kittyProtocolActive;\n\t}\n}\n",
    );
    s.update(
        "terminal.ts",
        "@@ export class ProcessTerminal\n export class ProcessTerminal {\n \tprivate _kittyProtocolActive = false;\n \tprivate stdinDataHandler?: (data: string) => void;\n+\tprivate dead = false;\n\n \tget kittyProtocolActive(): boolean {",
    )
    .expect("applies");
    let result = s.read("terminal.ts");
    assert!(result.contains("private dead = false;"), "{result}");
    assert!(
        result.contains("return this._kittyProtocolActive;"),
        "{result}"
    );
}

// ─── Context-only hunks between @@ markers keep indentation ─────────────────

#[test]
fn pure_context_hunk_does_not_alter_tab_indented_file_content() {
    let s = Sandbox::new("regression-ctx-noop");
    let file_content = [
        "class AgentSession {",
        "\tasync newSession(options?: NewSessionOptions): Promise<boolean> {",
        "\t\tconst previousSessionFile = this.sessionFile;",
        "",
        "\t\tthis._disconnectFromAgent();",
        "\t\tawait this.abort();",
        "\t\tthis.agent.reset();",
        "\t\tawait this.sessionManager.flush();",
        "\t\tthis.sessionManager.newSession(options);",
        "\t\tthis.agent.sessionId = this.sessionManager.getSessionId();",
        "\t\tthis._steeringMessages = [];",
        "\t\tthis._followUpMessages = [];",
        "\t\tthis._pendingNextTurnMessages = [];",
        "\t}",
        "}",
        "",
    ]
    .join("\n");
    s.write("agent-session.ts", &file_content);
    let diff = [
        "@@",
        "         async newSession(options?: NewSessionOptions): Promise<boolean> {",
        "             const previousSessionFile = this.sessionFile;",
        "@@",
        "             this._disconnectFromAgent();",
        "             await this.abort();",
        "             this.agent.reset();",
        "             await this.sessionManager.flush();",
        "-            this.sessionManager.newSession(options);",
        "+            await this.sessionManager.newSession(options);",
        "             this.agent.sessionId = this.sessionManager.getSessionId();",
        "             this._steeringMessages = [];",
        "             this._followUpMessages = [];",
        "             this._pendingNextTurnMessages = [];",
    ]
    .join("\n");
    s.update("agent-session.ts", &diff).expect("applies");
    let result = s.read("agent-session.ts");
    assert!(
        result.contains("\t\tawait this.sessionManager.newSession(options);"),
        "{result}"
    );
    assert!(
        result.contains("\tasync newSession(options?: NewSessionOptions): Promise<boolean> {"),
        "{result}"
    );
    assert!(
        result.contains("\t\tconst previousSessionFile = this.sessionFile;"),
        "{result}"
    );
    assert!(
        result.contains("\t\tthis._disconnectFromAgent();"),
        "{result}"
    );
}

#[test]
fn space_to_tab_conversion_with_offset() {
    let s = Sandbox::new("regression-ctx-noop");
    let file_content = [
        "class Foo {",
        "\tbar() {",
        "\t\tif (true) {",
        "\t\t\tthis.x = 1;",
        "\t\t}",
        "\t}",
        "}",
        "",
    ]
    .join("\n");
    s.write("offset.ts", &file_content);
    // Tabs rendered as 3 columns plus 1: 1 tab -> 4, 2 -> 7, 3 -> 10 spaces.
    let diff = [
        "@@ class Foo {",
        "     bar() {",
        "-       if (true) {",
        "-          this.x = 1;",
        "+       if (ready) {",
        "+          this.x = 42;",
        "        }",
    ]
    .join("\n");
    s.update("offset.ts", &diff).expect("applies");
    let result = s.read("offset.ts");
    assert!(result.contains("\t\tif (ready) {"), "{result}");
    assert!(result.contains("\t\t\tthis.x = 42;"), "{result}");
    assert!(result.contains("\tbar() {"), "{result}");
}
