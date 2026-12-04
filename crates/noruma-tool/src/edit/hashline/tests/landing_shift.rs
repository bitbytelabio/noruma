//! Port of omp hashline `landing-shift` tests.

use regex::Regex;

use crate::edit::hashline::apply::{ApplyEditsOptions, apply_edits};
use crate::edit::hashline::input::{Patch, PatchSection};
use crate::edit::hashline::parser::parse_patch;
use crate::edit::hashline::types::{
    ApplyResult, BlockResolver, BlockResolverRequest, BlockSpan, SplitOptions,
};

fn file() -> String {
    [
        "function f() {", // 1
        "    if (x) {",   // 2
        "        a();",   // 3
        "    }",          // 4
        "    b();",       // 5
        "}",              // 6
        "",
    ]
    .join("\n")
}

fn apply_with(text: &str, patch: &str, path: Option<&str>) -> ApplyResult {
    let edits = parse_patch(patch).expect("patch parses").edits;
    apply_edits(
        text,
        &edits,
        ApplyEditsOptions {
            path,
            ..Default::default()
        },
    )
    .expect("edits apply")
}

fn apply(text: &str, patch: &str) -> ApplyResult {
    apply_with(text, patch, None)
}

fn line(text: &str, index: usize) -> &str {
    text.split('\n').nth(index).expect("line exists")
}

fn section(input: &str) -> PatchSection {
    Patch::parse_single(input, &SplitOptions::default()).expect("section parses")
}

fn apply_section(input: &str, text: &str, resolver: &BlockResolver) -> ApplyResult {
    section(input)
        .apply_to(text, Some(resolver), None)
        .expect("section applies")
}

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("valid regex")
}

fn any_match(warnings: &[String], pattern: &str) -> bool {
    let re = re(pattern);
    warnings.iter().any(|w| re.is_match(w))
}

fn assert_match(text: &str, pattern: &str) {
    assert!(re(pattern).is_match(text), "{text:?} !~ /{pattern}/");
}

#[allow(clippy::unnecessary_wraps)]
fn stub_resolver(r: &BlockResolverRequest<'_>) -> Option<BlockSpan> {
    Some(BlockSpan {
        start: r.line,
        end: r.line + 1,
    })
}

#[allow(clippy::unnecessary_wraps)]
fn span_two_resolver(r: &BlockResolverRequest<'_>) -> Option<BlockSpan> {
    Some(BlockSpan {
        start: r.line,
        end: r.line + 2,
    })
}

#[allow(clippy::unnecessary_wraps)]
fn whole_resolver(_: &BlockResolverRequest<'_>) -> Option<BlockSpan> {
    Some(BlockSpan { start: 1, end: 5 })
}

// ── after-insert landing shift ──

#[test]
fn after_insert_slides_shallower_body_past_closing_line_and_warns() {
    let result = apply(&file(), "PUT >3:\n+    c();");

    assert_eq!(
        result.text,
        [
            "function f() {",
            "    if (x) {",
            "        a();",
            "    }",
            "    c();",
            "    b();",
            "}",
            ""
        ]
        .join("\n")
    );
    assert_eq!(result.warnings.len(), 1, "{:?}", result.warnings);
    assert_match(
        &result.warnings[0],
        r"PUT >3: .*moved past 1 closing line to after line 4",
    );
}

#[test]
fn after_insert_crosses_multiple_closers_and_stops_at_body_depth() {
    let nested = [
        "function f() {",    // 1
        "    if (x) {",      // 2
        "        for (y) {", // 3
        "            a();",  // 4
        "        }",         // 5
        "    }",             // 6
        "    b();",          // 7
        "}",                 // 8
        "",
    ]
    .join("\n");

    // Body at depth 4 escapes both the `for` and the `if`.
    let outer = apply(&nested, "PUT >4:\n+    c();");
    assert_eq!(line(&outer.text, 6), "    c();");
    assert_match(
        &outer.warnings[0],
        r"moved past 2 closing lines to after line 6",
    );

    // Body at depth 8 escapes only the `for`, staying inside the `if`.
    let inner = apply(&nested, "PUT >4:\n+        c();");
    assert_eq!(line(&inner.text, 5), "        c();");
    assert_match(
        &inner.warnings[0],
        r"moved past 1 closing line to after line 5",
    );
}

#[test]
fn after_insert_no_shift_when_body_matches_anchor_depth() {
    let result = apply(&file(), "PUT >3:\n+        c();");
    assert_eq!(line(&result.text, 3), "        c();");
}

#[test]
fn after_insert_never_crosses_content_lines() {
    let py = ["def f():", "    if x:", "        a()", "    b()", ""].join("\n");
    let result = apply(&py, "PUT >3:\n+    c()");
    assert_eq!(
        result.text,
        [
            "def f():",
            "    if x:",
            "        a()",
            "    c()",
            "    b()",
            ""
        ]
        .join("\n")
    );
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
}

#[test]
fn after_insert_pure_closer_body_is_depth_neutral() {
    let result = apply(&file(), "PUT >3:\n+    }");
    assert_eq!(line(&result.text, 3), "    }");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
}

#[test]
fn after_insert_skips_incomparable_indentation_styles() {
    let tabs = [
        "function f() {",
        "\tif (x) {",
        "\t\ta();",
        "\t}",
        "\tb();",
        "}",
        "",
    ]
    .join("\n");
    let result = apply(&tabs, "PUT >3:\n+    c();");
    assert_eq!(line(&result.text, 3), "    c();");
}

#[test]
fn after_insert_refuses_to_cross_line_targeted_by_another_hunk() {
    let result = apply(&file(), "PUT >3:\n+    c();\nCUT 4");
    // The closer on line 4 is owned by the cut; the insert stays put.
    assert_eq!(
        result.text,
        [
            "function f() {",
            "    if (x) {",
            "        a();",
            "    c();",
            "    b();",
            "}",
            ""
        ]
        .join("\n")
    );
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
}

#[test]
fn after_insert_looks_past_blank_lines_before_closer() {
    let gapped = [
        "function f() {",
        "    if (x) {",
        "        a();",
        "",
        "    }",
        "    b();",
        "}",
        "",
    ]
    .join("\n");
    let result = apply(&gapped, "PUT >3:\n+    c();");
    assert_eq!(
        result.text,
        [
            "function f() {",
            "    if (x) {",
            "        a();",
            "",
            "    }",
            "    c();",
            "    b();",
            "}",
            ""
        ]
        .join("\n")
    );
    assert_match(&result.warnings[0], r"after line 5");
}

#[test]
fn after_insert_leaves_put_before_untouched() {
    let result = apply(&file(), "PUT <4:\n+    c();");
    assert_eq!(line(&result.text, 3), "    c();");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
}

#[test]
fn after_insert_composes_with_put_after_block_to_escape_closers() {
    // stub: block beginning on N spans [N, N+1] → `block 2` ends on line 3.
    let text = [
        "function f() {",
        "    const t = mk({",
        "    });",
        "}",
        "x();",
        "",
    ]
    .join("\n");

    let result = apply_section("[x.ts#1A2B]\nPUT >2*:\n+ref = t;", &text, &stub_resolver);

    // after_anchor lands on span.end (line 3); the depth-0 body then slides past the
    // function's closing `}` on line 4.
    assert_eq!(
        result.text,
        [
            "function f() {",
            "    const t = mk({",
            "    });",
            "}",
            "ref = t;",
            "x();",
            ""
        ]
        .join("\n")
    );
    assert!(
        any_match(
            &result.warnings,
            r"moved past 1 closing line to after line 4"
        ),
        "{:?}",
        result.warnings
    );
}

// ── insert-after-block inward landing shift ──

fn block_file() -> String {
    [
        "function f() {",        // 1
        "    afterEach(() => {", // 2
        "        destroy();",    // 3
        "    });",               // 4
        "}",                     // 5
        "",
    ]
    .join("\n")
}

fn nested_callbacks() -> String {
    [
        "foo(() => {",
        "    bar(() => {",
        "        x();",
        "    });",
        "});",
        "",
    ]
    .join("\n")
}

#[test]
fn inward_shift_pulls_deeper_body_inside_block_after_last_content_line() {
    let result = apply_section(
        "[x.ts#1A2B]\nPUT >2*:\n+        setup();",
        &block_file(),
        &span_two_resolver,
    );

    assert_eq!(
        result.text,
        [
            "function f() {",
            "    afterEach(() => {",
            "        destroy();",
            "        setup();",
            "    });",
            "}",
            ""
        ]
        .join("\n")
    );
    assert!(
        any_match(
            &result.warnings,
            r"PUT >2\*: .*placed inside the block, after line 3"
        ),
        "{:?}",
        result.warnings
    );
}

#[test]
fn inward_shift_lands_right_after_opener_of_empty_block() {
    let text = [
        "function f() {",
        "    afterEach(() => {",
        "    });",
        "}",
        "",
    ]
    .join("\n");

    let result = apply_section(
        "[x.ts#1A2B]\nPUT >2*:\n+        setup();",
        &text,
        &stub_resolver,
    );

    assert_eq!(
        result.text,
        [
            "function f() {",
            "    afterEach(() => {",
            "        setup();",
            "    });",
            "}",
            ""
        ]
        .join("\n")
    );
    assert!(
        any_match(&result.warnings, r"placed inside the block, after line 2"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn inward_shift_crosses_nested_closers_and_stops_at_claimed_depth() {
    let result = apply_section(
        "[x.ts#1A2B]\nPUT >1*:\n+    baz();",
        &nested_callbacks(),
        &whole_resolver,
    );

    // depth-4 body = sibling of `bar(...)` inside `foo`: crosses the outer `});` only,
    // stopping at the inner closer that sits at its depth.
    assert_eq!(
        result.text,
        [
            "foo(() => {",
            "    bar(() => {",
            "        x();",
            "    });",
            "    baz();",
            "});",
            ""
        ]
        .join("\n")
    );
    assert!(
        any_match(&result.warnings, r"placed inside the block, after line 4"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn inward_shift_leaves_sibling_depth_body_after_block() {
    let result = apply_section(
        "[x.ts#1A2B]\nPUT >2*:\n+    cleanup();",
        &block_file(),
        &span_two_resolver,
    );

    assert_eq!(
        result.text,
        [
            "function f() {",
            "    afterEach(() => {",
            "        destroy();",
            "    });",
            "    cleanup();",
            "}",
            ""
        ]
        .join("\n")
    );
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
}

#[test]
fn inward_shift_never_shifts_plain_insert_after_closer() {
    let result = apply(&block_file(), "PUT >4:\n+        leak();");

    assert_eq!(line(&result.text, 4), "        leak();");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
}

#[test]
fn inward_shift_refuses_to_cross_closer_targeted_by_another_hunk() {
    let result = apply_section(
        "[x.ts#1A2B]\nPUT 4-4:\n+    }); // bar\nPUT >1*:\n+        y();",
        &nested_callbacks(),
        &whole_resolver,
    );

    assert_eq!(
        result.text,
        [
            "foo(() => {",
            "    bar(() => {",
            "        x();",
            "    }); // bar",
            "});",
            "        y();",
            ""
        ]
        .join("\n")
    );
    assert!(
        !any_match(&result.warnings, r"placed inside the block"),
        "{:?}",
        result.warnings
    );
}

// ── opener-anchored after-insert escape (the stdout_policy incident) ──

/// Mirrors crates/pi-builtins/src/host.rs: 3-space file, tab-indented body.
fn rust_file() -> String {
    [
        "mod testing {",                       // 1
        "   struct MemStream;",                // 2
        "",                                    // 3
        "   impl Stream for MemStream {",      // 4
        "      fn clone_box(&self) -> u32 {",  // 5
        "         1",                          // 6
        "      }",                             // 7
        "",                                    // 8
        "      fn try_borrow(&self) -> u32 {", // 9
        "         7",                          // 10
        "      }",                             // 11
        "   }",                                // 12
        "}",                                   // 13
        "",
    ]
    .join("\n")
}

fn mod_body() -> String {
    [
        "PUT >5:",
        "+",
        "+\tmod stdout_policy {",
        "+\t\tuse super::MemStream;",
        "+",
        "+\t\t#[test]",
        "+\t\tfn line_policy() {",
        "+\t\t\tassert!(true);",
        "+\t\t}",
        "+\t}",
    ]
    .join("\n")
}

fn apply_rust(text: &str, patch: &str) -> ApplyResult {
    apply_with(text, patch, Some("fixture.rs"))
}

#[test]
fn opener_escape_lands_tab_indented_construct_after_block() {
    let result = apply_rust(&rust_file(), &mod_body());
    let lines: Vec<&str> = result.text.split('\n').collect();
    // The fn body stays contiguous with its opener.
    assert_eq!(lines[4], "      fn clone_box(&self) -> u32 {");
    assert_eq!(lines[5], "         1");
    // The mod landed after the impl closer (line 12), inside `mod testing`.
    assert_eq!(lines[11], "   }");
    assert_eq!(lines[13], "\tmod stdout_policy {");
    assert!(
        any_match(&result.warnings, r"PUT >5: line 5 opens a block"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn opener_escape_keeps_bare_shallower_statement_literal() {
    let result = apply_rust(&rust_file(), "PUT >5:\n+   let x = 1;");
    assert_eq!(line(&result.text, 5), "   let x = 1;");
    assert!(
        !any_match(&result.warnings, r"opens a block"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn opener_escape_keeps_equal_depth_body_literal() {
    let body = [
        "PUT >5:",
        "+      fn extra(&self) -> u32 {",
        "+         2",
        "+      }",
    ]
    .join("\n");
    let result = apply_rust(&rust_file(), &body);
    assert_eq!(line(&result.text, 5), "      fn extra(&self) -> u32 {");
    assert!(
        !any_match(&result.warnings, r"opens a block"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn opener_escape_abandoned_when_relocated_result_does_not_parse() {
    // Balanced `{`-construct that is not a legal item: relocating it to `mod testing`
    // scope would break the parse, so it stays literal.
    let body = ["PUT >5:", "+   Some(1) => {", "+   }"].join("\n");
    let result = apply_rust(&rust_file(), &body);
    assert_eq!(line(&result.text, 5), "   Some(1) => {");
    assert!(
        !any_match(&result.warnings, r"opens a block"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn opener_escape_stays_literal_without_parseable_path() {
    let result = apply(&rust_file(), &mod_body());
    assert_eq!(line(&result.text, 6), "\tmod stdout_policy {");
    assert!(
        !any_match(&result.warnings, r"opens a block"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn opener_escape_shallower_function_past_class_in_typescript() {
    let file = [
        "class A {",
        "   method() {",
        "      return 1;",
        "   }",
        "}",
        "",
    ]
    .join("\n");
    let body = ["PUT >2:", "+function helper() {", "+   return 2;", "+}"].join("\n");
    let result = apply_with(&file, &body, Some("fixture.ts"));
    assert_eq!(
        result.text,
        [
            "class A {",
            "   method() {",
            "      return 1;",
            "   }",
            "}",
            "function helper() {",
            "   return 2;",
            "}",
            "",
        ]
        .join("\n")
    );
    assert!(
        any_match(&result.warnings, r"PUT >2: line 2 opens a block"),
        "{:?}",
        result.warnings
    );
}
