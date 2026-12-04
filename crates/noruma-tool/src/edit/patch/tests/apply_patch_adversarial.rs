//! Port of `test/core/apply-patch-adverserial.test.ts`.

use std::assert_matches;

use super::{Sandbox, update_rename};
use crate::edit::patch::PatchError;

fn sandbox() -> Sandbox {
    Sandbox::new("apply-patch-adversarial")
}

#[test]
fn rejects_rename_when_it_matches_path() {
    let s = sandbox();
    s.write("same.txt", "foo\n");
    let err = s
        .apply(&update_rename("same.txt", "same.txt", "@@\n-foo\n+bar"))
        .expect_err("same path");
    assert_matches!(err, PatchError::Apply(_));
    assert_eq!(s.read("same.txt"), "foo\n");
}

#[test]
fn respects_change_context_for_pure_additions() {
    let s = sandbox();
    s.write(
        "add-context.ts",
        "function foo() {\n  return 1;\n}\nfunction bar() {\n  return 2;\n}\n",
    );
    s.update("add-context.ts", "@@ function bar\n+  console.log('x');")
        .expect("applies");
    assert_eq!(
        s.read("add-context.ts"),
        "function foo() {\n  return 1;\n}\nfunction bar() {\n  console.log('x');\n  return 2;\n}\n"
    );
}

#[test]
fn rejects_multi_file_patch_markers_in_a_single_file_update() {
    let s = sandbox();
    s.write("single.txt", "foo\nbar\n");
    let err = s
        .update(
            "single.txt",
            "*** Begin Patch\n*** Update File: single.txt\n@@\n-foo\n+FOO\n*** Update File: other.txt\n@@\n-bar\n+BAR\n*** End Patch",
        )
        .expect_err("multi-file markers");
    assert_matches!(err, PatchError::Apply(_));
}

#[test]
fn preserves_context_lines_that_look_like_diff_metadata() {
    let s = sandbox();
    s.write(
        "metadata-context.txt",
        "diff --git a b\nalpha\nmid\ndiff --git a b\nalpha\n",
    );
    s.update(
        "metadata-context.txt",
        "@@\n diff --git a b\n-alpha\n+ALPHA",
    )
    .expect("applies");
    assert_eq!(
        s.read("metadata-context.txt"),
        "diff --git a b\nALPHA\nmid\ndiff --git a b\nalpha\n"
    );
}

#[test]
fn applies_hunks_regardless_of_order() {
    let s = sandbox();
    s.write("order.txt", "first\nkeep\nsecond\nkeep\n");
    s.update(
        "order.txt",
        "@@ second\n-keep\n+KEEP2\n@@ first\n-keep\n+KEEP1",
    )
    .expect("applies");
    assert_eq!(s.read("order.txt"), "first\nKEEP1\nsecond\nKEEP2\n");
}

#[test]
fn rejects_ambiguous_change_context_matches() {
    let s = sandbox();
    s.write(
        "ambiguous-context.ts",
        "if (a) {\n  return foo;\n}\nif (b) {\n  return foo;\n}\n",
    );
    let err = s
        .update(
            "ambiguous-context.ts",
            "@@ return foo;\n-  return foo;\n+  return bar;",
        )
        .expect_err("ambiguous");
    assert_matches!(err, PatchError::Apply(_));
}

#[test]
fn rejects_ambiguous_prefix_substring_matches() {
    let s = sandbox();
    s.write(
        "ambiguous-prefix.ts",
        "const enabled = true;\nconst enabled = true; // secondary\n",
    );
    let err = s
        .update(
            "ambiguous-prefix.ts",
            "@@\n-const enabled = true\n+const enabled = false",
        )
        .expect_err("ambiguous");
    assert_matches!(err, PatchError::Apply(_));
}

#[test]
fn rejects_out_of_range_line_hints_for_insertions() {
    let s = sandbox();
    s.write("line-hint.txt", "a\nb\n");
    let err = s
        .update("line-hint.txt", "@@ -999,0 +999,1 @@\n+tail")
        .expect_err("out of range");
    assert_matches!(err, PatchError::Apply(_));
}

#[test]
fn retains_trailing_blank_context_lines_for_disambiguation() {
    let s = sandbox();
    s.write("blank-context.txt", "section\nvalue\nx\nsection\nvalue\n\n");
    s.update("blank-context.txt", "@@\n section\n-value\n+VALUE\n ")
        .expect("applies");
    assert_eq!(
        s.read("blank-context.txt"),
        "section\nvalue\nx\nsection\nVALUE\n\n"
    );
}

#[test]
fn fuzzy_under_indented_context_can_shift_indentation() {
    let s = sandbox();
    s.write(
        "under-indent.ts",
        "function sum(values, offset) {\n  let total = 0;\n  for (const value of values) {\n    total += value + offset;\n    total += 1;\n  }\n  return total + 1;\n}\n",
    );
    s.update(
        "under-indent.ts",
        "@@ -1,6 +1,7 @@\n function sum(values, offset) {\n-let total = 0;\n-for (const value of values) {\n+let total = 0;\n+  const tag = \"sum\";\n+for (const value of values) {\n     total += value + offset;\n     total += 1;\n   }\n",
    )
    .expect("applies");
    assert_eq!(
        s.read("under-indent.ts"),
        "function sum(values, offset) {\n  let total = 0;\n  const tag = \"sum\";\n  for (const value of values) {\n    total += value + offset;\n    total += 1;\n  }\n  return total + 1;\n}\n"
    );
}

#[test]
fn preserves_crlf_endings_and_trailing_newline() {
    let s = sandbox();
    s.write("crlf.txt", "foo\r\nbar\r\n");
    s.update("crlf.txt", "@@\n-foo\n+FOO").expect("applies");
    assert_eq!(s.read("crlf.txt"), "FOO\r\nbar\r\n");
}

#[test]
fn preserves_utf8_bom_and_crlf_endings() {
    let s = sandbox();
    s.write("bom.txt", "\u{FEFF}foo\r\nbar\r\n");
    s.update("bom.txt", "@@\n-foo\n+FOO").expect("applies");
    assert_eq!(s.read("bom.txt"), "\u{FEFF}FOO\r\nbar\r\n");
}

#[test]
fn preserves_missing_trailing_newline() {
    let s = sandbox();
    s.write("nonewline.txt", "foo\nbar");
    s.update("nonewline.txt", "@@\n-bar\n+baz")
        .expect("applies");
    assert_eq!(s.read("nonewline.txt"), "foo\nbaz");
}

#[test]
fn normalizes_tab_indented_diff_to_space_indented_file() {
    let s = sandbox();
    s.write(
        "tabs-to-spaces.js",
        "class Foo {\n    method() {\n        const x = 1;\n        return x;\n    }\n}\n",
    );
    s.update(
        "tabs-to-spaces.js",
        "@@ method() {\n\tmethod() {\n\t\tconst x = 1;\n+\t\tconsole.log(x);\n\t\treturn x;",
    )
    .expect("applies");
    let content = s.read("tabs-to-spaces.js");
    assert_eq!(
        content,
        "class Foo {\n    method() {\n        const x = 1;\n        console.log(x);\n        return x;\n    }\n}\n"
    );
    assert!(!content.contains('\t'), "added lines must use spaces");
}

#[test]
fn preserves_indentation_when_trailing_context_has_less_indent_than_additions() {
    let s = sandbox();
    s.write(
        "dedent-context.js",
        "class Foo {\n    method() {\n    }\n}\n",
    );
    s.update(
        "dedent-context.js",
        "@@\n     method() {\n     }\n+\n+    other() {\n+        return 1;\n+    }\n }",
    )
    .expect("applies");
    assert_eq!(
        s.read("dedent-context.js"),
        "class Foo {\n    method() {\n    }\n\n    other() {\n        return 1;\n    }\n}\n"
    );
}
