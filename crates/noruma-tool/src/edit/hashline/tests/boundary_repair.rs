//! Port of omp hashline `boundary-repair.test.ts`.

use regex::Regex;

use crate::edit::hashline::apply::{ApplyEditsOptions, apply_edits};
use crate::edit::hashline::parser::parse_patch;
use crate::edit::hashline::types::{ApplyResult, HlResult};

/// Parses `diff` and applies it to `text` with an optional target path.
fn try_apply_at(path: Option<&str>, text: &str, diff: &str) -> HlResult<ApplyResult> {
    let parsed = parse_patch(diff)?;
    apply_edits(
        text,
        &parsed.edits,
        ApplyEditsOptions {
            path,
            ..Default::default()
        },
    )
}

/// Applies with a target path and returns `(text, warnings)`.
fn apply_at(path: &str, text: &str, diff: &str) -> (String, Vec<String>) {
    let result = try_apply_at(Some(path), text, diff).expect("patch applies");
    (result.text, result.warnings)
}

/// Applies with a code path, so the tree-sitter probe can judge whether an authored range
/// boundary broke the file — the shape every production call site supplies.
fn apply(text: &str, diff: &str) -> (String, Vec<String>) {
    apply_at("fixture.ts", text, diff)
}

/// Applies JSX/TSX fixtures with the parser production `.tsx` files use.
fn apply_tsx(text: &str, diff: &str) -> (String, Vec<String>) {
    apply_at("fixture.tsx", text, diff)
}

/// Applies with a Rust path, for Rust-shaped fixtures.
fn apply_rust(text: &str, diff: &str) -> (String, Vec<String>) {
    apply_at("fixture.rs", text, diff)
}

/// Applies with a Markdown path: braces there are prose, not syntax.
fn apply_prose(text: &str, diff: &str) -> (String, Vec<String>) {
    apply_at("fixture.md", text, diff)
}

/// Error message of an apply expected to throw.
fn apply_err_at(path: Option<&str>, text: &str, diff: &str) -> String {
    match try_apply_at(path, text, diff) {
        Ok(result) => panic!("expected an error, got text {:?}", result.text),
        Err(err) => err.to_string(),
    }
}

fn boundary_repair_warnings(warnings: &[String]) -> Vec<&String> {
    let re = Regex::new("Auto-repaired (?:a )?replacement boundar").expect("valid regex");
    warnings.iter().filter(|w| re.is_match(w)).collect()
}

fn lines(parts: &[&str]) -> String {
    parts.join("\n")
}

fn count_lines(text: &str, pred: impl Fn(&str) -> bool) -> usize {
    text.split('\n').filter(|l| pred(l)).count()
}

/// TS `expect(warnings).toEqual([expect.stringContaining(needle)])`.
fn assert_single_warning_containing(warnings: &[String], needle: &str) {
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains(needle), "{warnings:?}");
}

fn assert_err_contains(message: &str, needle: &str) {
    assert!(message.contains(needle), "{message}");
}

mod boundary_balance_repair {
    use super::*;

    #[test]
    fn restores_a_uniformly_omitted_base_indent_from_unchanged_structural_rows() {
        let file = lines(&[
            "    if (value > 90) {",
            "      result = error;",
            "    } else if (value > 70) {",
            "      result = plain;",
            "    } else {",
            "      result = warning;",
            "    }",
        ]);
        let diff = lines(&[
            "PUT 2.=6:",
            "+  result = error;",
            "+} else if (value > 70) {",
            "+  result = warning;",
            "+} else {",
            "+  result = plain;",
        ]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "    if (value > 90) {",
                "      result = error;",
                "    } else if (value > 70) {",
                "      result = warning;",
                "    } else {",
                "      result = plain;",
                "    }",
            ])
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("Auto-indented a replacement body")),
            "{warnings:?}"
        );
    }

    #[test]
    fn preserves_intentional_indentation_only_replacements() {
        let file = lines(&["    first();", "    second();"]);
        let (text, warnings) = apply(&file, "PUT 1.=2:\n+first();\n+second();");
        assert_eq!(text, "first();\nsecond();");
        assert!(
            !warnings
                .iter()
                .any(|w| w.contains("Auto-indented a replacement body")),
            "{warnings:?}"
        );
    }

    #[test]
    fn retains_a_swallowed_opening_comment_fence_when_syntax_and_indentation_prove_the_boundary() {
        let file = lines(&[
            "class C {",
            "\t/**",
            "\t * Old summary.",
            "\t */",
            "\tmethod() {}",
            "}",
        ]);
        let diff = lines(&["PUT 2-4:", "+\t * New summary.", "+\t */"]);

        let (text, warnings) = apply(&file, &diff);

        assert_eq!(
            text,
            lines(&[
                "class C {",
                "\t/**",
                "\t * New summary.",
                "\t */",
                "\tmethod() {}",
                "}",
            ])
        );
        assert_single_warning_containing(&warnings, "Auto-repaired replacement boundaries");
    }

    // The canonical incident: a range-replace whose payload restates the fragment + paren
    // close that still live just below the range, doubling `</>` and `);`.
    #[test]
    fn drops_a_duplicated_multi_line_closing_block_the_root_tsx_incident() {
        let file = lines(&[
            "import type React from \"react\";",
            "import { Composition } from \"remotion\";",
            "import { Sizzle, type SizzleProps } from \"./compositions/Sizzle\";",
            "import { FPS, totalDurationInFrames } from \"./lib/scenes\";",
            "",
            "export const RemotionRoot: React.FC = () => {",
            "\tconst durationInFrames = totalDurationInFrames();",
            "\treturn (",
            "\t\t<>",
            "\t\t\t<Composition",
            "\t\t\t\tid=\"Sizzle\"",
            "\t\t\t\tcomponent={Sizzle}",
            "\t\t\t\tdurationInFrames={durationInFrames}",
            "\t\t\t\twidth={1920}",
            "\t\t\t\tdefaultProps={{ layout: \"landscape\" }}",
            "\t\t\t/>",
            "\t\t</>",
            "\t);",
            "};",
        ]);
        // Range 7..16 = `const …` through the first `/>`; payload restates the `</>` + `);`
        // that survive at lines 17-18.
        let diff = lines(&[
            "PUT 7-16:",
            "+\treturn (",
            "+\t\t<>",
            "+\t\t\t<Composition",
            "+\t\t\t\tid=\"Sizzle\"",
            "+\t\t\t\tcomponent={Sizzle}",
            "+\t\t\t\tdurationInFrames={durationInFrames}",
            "+\t\t\t\twidth={1920}",
            "+\t\t\t\tdefaultProps={{ layout: \"landscape\" } satisfies SizzleProps}",
            "+\t\t\t/>",
            "+\t\t</>",
            "+\t);",
        ]);
        let (text, warnings) = apply_tsx(&file, &diff);
        // Exactly one `</>` and one `);` survive — no doubling.
        assert_eq!(count_lines(&text, |l| l.trim() == "</>"), 1, "{text}");
        assert_eq!(count_lines(&text, |l| l.trim() == ");"), 1, "{text}");
        assert!(text.ends_with("\t\t</>\n\t);\n};"), "{text}");
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // Single structural-closer duplication: the range ends one line short and the payload
    // restates the `});` that survives just below it.
    #[test]
    fn drops_a_single_duplicated_structural_closer() {
        let file = lines(&[
            "it('a', () => {",
            "\tsetup();",
            "\trun();",
            "});",
            "after();",
        ]);
        let diff = lines(&["PUT 2-3:", "+\tsetup2();", "+\trun2();", "+});"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "it('a', () => {",
                "\tsetup2();",
                "\trun2();",
                "});",
                "after();"
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // Single structural-opener duplication: the range starts one line late and the payload
    // restates the method-signature opener that survives just above it.
    #[test]
    fn drops_a_single_duplicated_structural_opener_plan_render() {
        let file = lines(&[
            "class Foo {",
            "\t/** doc */",
            "\tplanRender(",
            "\t\ta: string[],",
            "\t\tb: boolean,",
            "\t): Intent {",
            "\t\treturn x;",
            "\t}",
            "}",
        ]);
        let diff = lines(&[
            "PUT 4-6:",
            "+\tplanRender(",
            "+\t\ta: string[],",
            "+\t\tb: boolean,",
            "+\t\tc: number,",
            "+\t): Intent {",
        ]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "class Foo {",
                "\t/** doc */",
                "\tplanRender(",
                "\t\ta: string[],",
                "\t\tb: boolean,",
                "\t\tc: number,",
                "\t): Intent {",
                "\t\treturn x;",
                "\t}",
                "}",
            ])
        );
        assert_eq!(count_lines(&text, |l| l == "\tplanRender("), 1);
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // A duplicated opener whose imbalance does NOT explain the delta is left alone.
    #[test]
    fn preserves_a_duplicated_opener_when_it_does_not_account_for_the_imbalance() {
        let file = lines(&["if (a) {", "\tfoo();", "}", "bar();"]);
        let diff = lines(&["PUT 2-2:", "+if (a) {", "+\tif (b) {", "+\t\tfoo();"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "if (a) {",
                "if (a) {",
                "\tif (b) {",
                "\t\tfoo();",
                "}",
                "bar();"
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 0, "{warnings:?}");
        assert_single_warning_containing(&warnings, "introduced a syntax error");
    }

    // Genuine missing-closer: payload omits the trailing `});`.
    #[test]
    fn spares_the_deleted_closing_line_when_the_payload_omits_it() {
        let file = lines(&[
            "const handlers = {",
            "\ta() {",
            "\t\treturn 1;",
            "\t},",
            "};",
        ]);
        let diff = lines(&["PUT 5-5:", "+\tb() {", "+\t\treturn 2;", "+\t},"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "const handlers = {",
                "\ta() {",
                "\t\treturn 1;",
                "\t},",
                "\tb() {",
                "\t\treturn 2;",
                "\t},",
                "};",
            ])
        );
        let repairs = boundary_repair_warnings(&warnings);
        assert_eq!(repairs.len(), 1, "{warnings:?}");
        assert!(repairs[0].starts_with("Auto-repaired replacement boundaries at line 5"));
    }

    // If the selected range is already imbalanced internally, a payload that restates the
    // range's final closer must not trigger "missing closer" repair.
    #[test]
    fn does_not_spare_a_deleted_closing_line_that_the_payload_already_restates() {
        let file = lines(&["class Foo {", "\tok();", "\t}", "}"]);
        let diff = lines(&["PUT 1-4:", "+class Foo {", "+\tok();", "+}"]);
        let (text, warnings) = apply(&file, &diff);

        assert_eq!(text, lines(&["class Foo {", "\tok();", "}"]));
        assert_eq!(count_lines(&text, |l| l == "}"), 1);
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn drops_duplicated_leading_and_trailing_boundary_lines_around_a_range_replacement() {
        let file = lines(&[
            "func _cmd_travel_homeworld():",
            "\tvar destination = get_homeworld()",
            "\ttravel_to(destination)",
            "\tprint_status()",
        ]);
        let diff = lines(&[
            "PUT 2-3:",
            "+func _cmd_travel_homeworld():",
            "+\tvar destination = find_homeworld()",
            "+\ttravel_to(destination)",
            "+\tprint_status()",
        ]);

        let (text, warnings) = apply(&file, &diff);

        assert_eq!(
            text,
            lines(&[
                "func _cmd_travel_homeworld():",
                "\tvar destination = find_homeworld()",
                "\ttravel_to(destination)",
                "\tprint_status()",
            ])
        );
        assert_eq!(
            count_lines(&text, |l| l == "func _cmd_travel_homeworld():"),
            1
        );
        assert_eq!(count_lines(&text, |l| l == "\tprint_status()"), 1);
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn preserves_payloads_where_multi_line_boundary_echoes_cover_every_line() {
        let file = lines(&["A", "B", "old", "C", "D"]);
        let diff = lines(&["PUT 3-3:", "+A", "+B", "+C", "+D"]);

        let (text, warnings) = apply(&file, &diff);

        assert_eq!(text, lines(&["A", "B", "A", "B", "C", "D", "C", "D"]));
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn preserves_payloads_made_only_of_lines_matching_both_replacement_neighbors() {
        let file = lines(&["a", "old", "c"]);
        let diff = lines(&["PUT 2-2:", "+a", "+c"]);

        let (text, warnings) = apply(&file, &diff);

        assert_eq!(text, lines(&["a", "a", "c", "c"]));
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    // An echo whose dropped edges shift delimiter balance without explaining a
    // payload/range delta is intentional structural content, not a boundary mistake.
    #[test]
    fn preserves_balance_shifting_boundary_echoes_that_do_not_explain_the_delta() {
        let file = lines(&["}", "old();", "}"]);
        let diff = lines(&["PUT 2-2:", "+}", "+if (a) {", "+if (b) {", "+x();", "+}"]);

        let (text, warnings) = apply(&file, &diff);

        assert_eq!(
            text,
            lines(&["}", "}", "if (a) {", "if (b) {", "x();", "}", "}"])
        );
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    // The common wrapper-echo mistake stays repaired.
    #[test]
    fn still_drops_a_balance_neutral_wrapper_echo() {
        let file = lines(&["function f() {", "old();", "}"]);
        let diff = lines(&["PUT 2-2:", "+function f() {", "+fresh();", "+}"]);

        let (text, warnings) = apply(&file, &diff);

        assert_eq!(text, lines(&["function f() {", "fresh();", "}"]));
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // Balance-preserving edits are never touched, even when the payload's last line
    // coincidentally equals the line just below the range.
    #[test]
    fn leaves_a_balance_preserving_replacement_alone_no_false_positive() {
        let file = lines(&["foo();", "bar();", "bar();", "baz();"]);
        let diff = lines(&["PUT 2-2:", "+qux();", "+bar();"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&["foo();", "qux();", "bar();", "bar();", "baz();"])
        );
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    // A duplicated full statement (balance-neutral) is left intact.
    #[test]
    fn does_not_drop_a_balance_neutral_duplicated_statement() {
        let file = lines(&["a = 1;", "b = 2;", "c = 3;"]);
        let diff = lines(&["PUT 1-1:", "+a = 1;", "+b = 2;"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(text, lines(&["a = 1;", "b = 2;", "b = 2;", "c = 3;"]));
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    // Brackets inside strings must not trigger a spurious balance mismatch.
    #[test]
    fn ignores_brackets_inside_string_literals() {
        let file = lines(&["const a = \"}\";", "const b = \"x\";", "const c = \"y\";"]);
        let diff = lines(&["PUT 2-2:", "+const b = \"}}}\";"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&["const a = \"}\";", "const b = \"}}}\";", "const c = \"y\";",])
        );
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    // A MULTI-line construct rewrite whose payload restates the keeper that survives just
    // below the range.
    #[test]
    fn drops_a_one_sided_trailing_keeper_echo_in_a_multi_line_rewrite() {
        let file = lines(&[
            "function f() {",
            "  a();",
            "  b();",
            "  const out = [];",
            "  return out;",
            "}",
        ]);
        let diff = lines(&["PUT 2-3:", "+  a2();", "+  b2();", "+  const out = [];"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "function f() {",
                "  a2();",
                "  b2();",
                "  const out = [];",
                "  return out;",
                "}",
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn drops_a_one_sided_jsx_closer_echo_in_a_single_line_expansion() {
        let file = lines(&[
            "const view = (",
            "  <section>",
            "    <Old />",
            "  </section>",
            ");",
        ]);
        let diff = lines(&["PUT 3-3:", "+    <New />", "+  </section>"]);
        let (text, warnings) = apply_tsx(&file, &diff);

        assert_eq!(
            text,
            lines(&[
                "const view = (",
                "  <section>",
                "    <New />",
                "  </section>",
                ");",
            ])
        );
        assert_eq!(count_lines(&text, |l| l == "  </section>"), 1);
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn drops_a_jsx_closer_echo_after_a_self_closing_tag_with_a_greater_than_prop_expression() {
        let file = lines(&["const view = (", "<Foo>", "old text", "</Foo>", ");"]);
        let diff = lines(&["PUT 3-3:", "+<Foo value={a > b} />", "+</Foo>"]);
        let (text, warnings) = apply_tsx(&file, &diff);

        assert_eq!(
            text,
            lines(&[
                "const view = (",
                "<Foo>",
                "<Foo value={a > b} />",
                "</Foo>",
                ");",
            ])
        );
        assert_eq!(count_lines(&text, |l| l == "</Foo>"), 1);
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn preserves_a_nested_jsx_closer_that_matches_the_surviving_parent_closer() {
        let file = lines(&[
            "const view = (",
            "<section className=\"outer\">",
            "old text",
            "</section>",
            ");",
        ]);
        let diff = lines(&["PUT 3-3:", "+<section>", "+new text", "+</section>"]);
        let (text, warnings) = apply_tsx(&file, &diff);

        assert_eq!(
            text,
            lines(&[
                "const view = (",
                "<section className=\"outer\">",
                "<section>",
                "new text",
                "</section>",
                "</section>",
                ");",
            ])
        );
        assert_eq!(count_lines(&text, |l| l.trim() == "</section>"), 2);
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn preserves_a_nested_jsx_closer_when_the_opener_spans_payload_lines() {
        let file = lines(&[
            "const view = (",
            "<section className=\"outer\">",
            "old text",
            "</section>",
            ");",
        ]);
        let diff = lines(&[
            "PUT 3-3:",
            "+<section",
            "+  className=\"inner\"",
            "+>",
            "+new text",
            "+</section>",
        ]);
        let (text, warnings) = apply_tsx(&file, &diff);

        assert_eq!(
            text,
            lines(&[
                "const view = (",
                "<section className=\"outer\">",
                "<section",
                "  className=\"inner\"",
                ">",
                "new text",
                "</section>",
                "</section>",
                ");",
            ])
        );
        assert_eq!(count_lines(&text, |l| l.trim() == "</section>"), 2);
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    // Mirror direction: the payload restates the keeper that survives just above the
    // multi-line range.
    #[test]
    fn drops_a_one_sided_leading_keeper_echo_in_a_multi_line_rewrite() {
        let file = lines(&["setup();", "a();", "b();", "c();"]);
        let diff = lines(&["PUT 3-4:", "+a();", "+B();", "+C();"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(text, lines(&["setup();", "a();", "B();", "C();"]));
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // A one-sided echo whose payload cannot fill the widened range is rejected, not
    // repaired (the PyThreadRuntime incident).
    #[test]
    fn rejects_a_leading_keeper_echo_when_the_payload_cannot_fill_the_widened_range() {
        let file = lines(&[
            "{",
            "    auto* handle = payloadFor<PyThreadHandle>(self);",
            "    if (!handle)",
            "        return threadError(globalObject, \"thread not started\");",
            "    handle.setDone();",
            "}",
        ]);
        let diff = lines(&[
            "PUT 3-4:",
            "+    auto* handle = payloadFor<PyThreadHandle>(self);",
            "+    if (!handle || !handle.isStarted())",
        ]);
        let err = apply_err_at(Some("fixture.ts"), &file, &diff);
        assert_err_contains(&err, "rejected: the body opens by restating");
    }

    // Mirror direction: trailing echo, payload one line short of the widened range.
    #[test]
    fn rejects_a_trailing_keeper_echo_when_the_payload_cannot_fill_the_widened_range() {
        let file = lines(&["a();", "b();", "c();", "keep();"]);
        let diff = lines(&["PUT 2-3:", "+B();", "+keep();"]);
        let err = apply_err_at(Some("fixture.ts"), &file, &diff);
        assert_err_contains(&err, "rejected: the body ends by restating");
    }

    // A statement swapped onto a lone closer at the closer's own depth claims no position
    // inside the block (the PyThreadRuntime setIdent incident).
    #[test]
    fn rejects_sparing_a_deleted_closer_when_the_payload_claims_no_position_inside_the_block() {
        let file = lines(&[
            "        if (!global) {",
            "            handle.setDone();",
            "            return;",
            "        }",
            "        handle.setIdent(currentIdent());",
        ]);
        let diff = lines(&["PUT 4-4:", "+        after();"]);
        let err = apply_err_at(Some("fixture.ts"), &file, &diff);
        assert_err_contains(&err, "selected boundary row is required");
    }

    // Contrast with the rejection above: a payload indented deeper than the spared closer
    // claims the inside of the block, so the spare still fires.
    #[test]
    fn still_spares_a_closer_when_the_payload_indentation_claims_the_block_interior() {
        let file = lines(&[
            "if (!global) {",
            "    setDone();",
            "    return;",
            "}",
            "after();",
        ]);
        let diff = lines(&["PUT 4-4:", "+    setIdent();"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "if (!global) {",
                "    setDone();",
                "    return;",
                "    setIdent();",
                "}",
                "after();",
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // #3142: the range's deleted `}` is matched by an opener another hunk deletes.
    #[test]
    fn does_not_keep_a_deleted_closer_when_another_hunk_removes_its_opener_3142() {
        let file = lines(&["if enabled {", "\tText(\"Old\")", "}", "\tText(\"Tail\")"]);
        let diff = lines(&["CUT 1", "PUT 2-3:", "+Text(\"New\")"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(text, lines(&["Text(\"New\")", "\tText(\"Tail\")"]));
        assert_eq!(boundary_repair_warnings(&warnings).len(), 0, "{warnings:?}");
    }

    // A wrapper removal and a genuine missing closer in the same patch: the residual must
    // be spent on the genuine hunk.
    #[test]
    fn spends_the_missing_closer_residual_on_the_genuine_hunk_not_an_earlier_wrapper_removal() {
        let file = lines(&[
            "if enabled {",
            "\tText(\"Old\")",
            "}",
            "const config = {",
            "\ta: 1,",
            "};",
        ]);
        let diff = lines(&[
            "CUT 1",
            "PUT 2-3:",
            "+Text(\"New\")",
            "PUT 6-6:",
            "+\tb: 2,",
        ]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "Text(\"New\")",
                "const config = {",
                "\ta: 1,",
                "\tb: 2,",
                "};"
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // A replaced opener (not removed) leaves a genuine missing closer downstream.
    #[test]
    fn keeps_the_closer_when_the_matching_opener_is_replaced_rather_than_removed() {
        let file = lines(&["if (a) {", "\told();", "}"]);
        let diff = lines(&["PUT 1-1:", "+if (b) {", "PUT 2-3:", "+\tfresh();"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(text, lines(&["if (b) {", "\tfresh();", "}"]));
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn does_not_keep_deleted_closer_suffixes_whose_tail_the_payload_already_restates() {
        let file = lines(&[
            "const REASONING_LABEL_PATTERN = /think/i;",
            "const NO_REASONING_LABEL_PATTERN = /no/i;",
            "",
            "\treturn config.supportsThinking === true;",
            "}",
            "}",
        ]);
        let diff = lines(&[
            "PUT 3-6:",
            "+function supportsDevinThinking(config: ClientModelConfig): boolean {",
            "+\tif (NO_REASONING_LABEL_PATTERN.test(config.label)) return false;",
            "+\treturn config.supportsThinking === true;",
            "+}",
        ]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "const REASONING_LABEL_PATTERN = /think/i;",
                "const NO_REASONING_LABEL_PATTERN = /no/i;",
                "function supportsDevinThinking(config: ClientModelConfig): boolean {",
                "\tif (NO_REASONING_LABEL_PATTERN.test(config.label)) return false;",
                "\treturn config.supportsThinking === true;",
                "}",
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 0, "{warnings:?}");
    }

    #[test]
    fn keeps_only_the_non_restated_outer_closer_for_a_nested_deleted_suffix() {
        let file = lines(&["class C {", "\told();", "\t}", "}"]);
        let diff = lines(&["PUT 2-4:", "+\tnewMethod() {", "+\t\treturn 1;", "+\t}"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&["class C {", "\tnewMethod() {", "\t\treturn 1;", "\t}", "}"])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn ignores_non_contiguously_deleted_openers_when_choosing_which_closer_to_keep() {
        let file = lines(&[
            "if (a) {",
            "\told();",
            "\tmore();",
            "}",
            "const obj = {",
            "\ta: 1,",
            "};",
        ]);
        let diff = lines(&["CUT 1", "PUT 3-4:", "+\tfresh();", "PUT 7-7:", "+\tb: 2,"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "\told();",
                "\tfresh();",
                "const obj = {",
                "\ta: 1,",
                "\tb: 2,",
                "};",
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn counts_earlier_kept_closers_in_later_projected_prefixes() {
        let file = lines(&[
            "if (a) {",
            "\told();",
            "}",
            "const NO_REASONING_LABEL_PATTERN = /no/i;",
            "\treturn config.supportsThinking === true;",
            "\t}",
        ]);
        let diff = lines(&[
            "PUT 2-3:",
            "+\tfresh();",
            "PUT 4-6:",
            "+function supportsDevinThinking(config: ClientModelConfig): boolean {",
            "+\treturn config.supportsThinking === true;",
            "+}",
        ]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "if (a) {",
                "\tfresh();",
                "}",
                "function supportsDevinThinking(config: ClientModelConfig): boolean {",
                "\treturn config.supportsThinking === true;",
                "}",
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn does_not_let_an_earlier_kept_closer_cover_a_later_orphan_closer() {
        let file = lines(&["if (a) {", "\told();", "}", "}"]);
        let diff = lines(&["PUT 2-3:", "+\tfresh();", "PUT 4-4:", "+after();"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(text, lines(&["if (a) {", "\tfresh();", "}", "after();"]));
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn does_not_keep_a_deleted_outer_closer_when_one_survives_below_the_range() {
        let file = lines(&["class C {", "\tmethod() {", "\t\told();", "\t}", "}", "}"]);
        let diff = lines(&["PUT 2-5:", "+\tmethod() {", "+\t\tfresh();", "+\t}"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&["class C {", "\tmethod() {", "\t\tfresh();", "\t}", "}"])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 0, "{warnings:?}");
    }

    #[test]
    fn keeps_an_omitted_inner_closer_when_the_outer_closer_survives_below() {
        let file = lines(&["class C {", "\tmethod() {", "\t\told();", "\t}", "}", "}"]);
        let diff = lines(&["PUT 2-5:", "+\tmethod() {", "+\t\tfresh();"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&["class C {", "\tmethod() {", "\t\tfresh();", "\t}", "}"])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn counts_head_insertions_before_replacement_payloads_in_original_coordinates() {
        let file = lines(&["\told();", "}"]);
        let diff = lines(&["PUT <1:", "+if (a) {", "PUT 1-2:", "+\tfresh();"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(text, lines(&["if (a) {", "\tfresh();", "}"]));
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn counts_a_separately_inserted_closer_immediately_below_the_range() {
        let file = lines(&[
            "class C {",
            "\told();",
            "}",
            "after();",
            "const obj = {",
            "\ta: 1,",
            "};",
        ]);
        let diff = lines(&[
            "PUT 2-3:",
            "+\tfresh();",
            "PUT <4:",
            "+}",
            "PUT 7-7:",
            "+\tb: 2,",
        ]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "class C {",
                "\tfresh();",
                "}",
                "after();",
                "const obj = {",
                "\ta: 1,",
                "\tb: 2,",
                "};",
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn keeps_an_omitted_outer_closer_even_when_the_payload_restates_an_inner_closer() {
        let file = lines(&[
            "if (a) {",
            "\tif (b) {",
            "\t\told();",
            "\t}",
            "}",
            "after();",
        ]);
        let diff = lines(&[
            "PUT 1-5:",
            "+if (a) {",
            "+\tif (c) {",
            "+\t\tfresh();",
            "+\t}",
        ]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "if (a) {",
                "\tif (c) {",
                "\t\tfresh();",
                "\t}",
                "}",
                "after();",
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // A dupSuffix repair in hunk A zeroes its contribution; the residual must be recomputed
    // post-repair so hunk B's genuine missing closer still fires.
    #[test]
    fn still_keeps_a_missing_closer_when_another_hunks_dup_suffix_repair_masks_the_raw_delta() {
        let file = lines(&[
            "addEventListener(\"click\", () => {",
            "\tfoo();",
            "\tbar();",
            "});",
            "",
            "const config = {",
            "\ta: 1,",
            "};",
        ]);
        let diff = lines(&[
            "PUT 2-3:",
            "+\tsetup();",
            "+\tfoo();",
            "+\tbar();",
            "+});",
            "PUT 8-8:",
            "+\tb: 2,",
        ]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "addEventListener(\"click\", () => {",
                "\tsetup();",
                "\tfoo();",
                "\tbar();",
                "});",
                "",
                "const config = {",
                "\ta: 1,",
                "\tb: 2,",
                "};",
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 2, "{warnings:?}");
    }

    // Per-slot residual: an unterminated backtick template in one hunk must not bleed
    // across into another hunk's delimiter count and mask its missing closer.
    #[test]
    fn does_not_let_an_unterminated_template_in_one_hunk_mask_a_missing_closer_in_another() {
        let file = lines(&[
            "const log = makeLog(`",
            "prefix",
            "`);",
            "const obj = {",
            "\ta: 1",
            "};",
        ]);
        let diff = lines(&[
            "PUT 1-1:",
            "+const log = createLog(`",
            "PUT 5-6:",
            "+\ta: 2",
        ]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "const log = createLog(`",
                "prefix",
                "`);",
                "const obj = {",
                "\ta: 2",
                "};",
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // The neon.rs incident: the range starts one line early, on the lone `}` closing the
    // `if` above, and the payload (sibling-depth statements) never restates it.
    #[test]
    fn spares_a_leading_closer_the_range_swallowed_when_the_payload_claims_sibling_depth() {
        let file = lines(&[
            "fn f() {",
            "\tif a {",
            "\t\treturn;",
            "\t}",
            "\tlet lead = old1();",
            "\tlet t4 = old2();",
            "\tlet done = old3();",
            "}",
        ]);
        let diff = lines(&[
            "PUT 4-6:",
            "+\tlet mask = new1();",
            "+\tlet lead = new2();",
            "+\tlet t4 = new3();",
        ]);
        let (text, warnings) = apply_rust(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "fn f() {",
                "\tif a {",
                "\t\treturn;",
                "\t}",
                "\tlet mask = new1();",
                "\tlet lead = new2();",
                "\tlet t4 = new3();",
                "\tlet done = old3();",
                "}",
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // A payload indented deeper than the swallowed closer claims the inside of the block
    // the closer just terminated, so the edit is rejected instead of guessed.
    #[test]
    fn rejects_a_swallowed_leading_closer_when_the_payload_claims_the_block_interior() {
        let file = lines(&[
            "fn f() {",
            "\tif a {",
            "\t\treturn;",
            "\t}",
            "\tlet lead = old1();",
            "}",
        ]);
        let diff = lines(&["PUT 4-5:", "+\t\tcompute();", "+\t\tstore();"]);
        let err = apply_err_at(Some("fixture.rs"), &file, &diff);
        assert_err_contains(&err, "selected boundary row is required");
    }

    // Deliberate two-hunk unwrap: another hunk deletes the matching `if` opener.
    #[test]
    fn does_not_spare_a_leading_closer_whose_opener_another_hunk_removes() {
        let file = lines(&[
            "fn f() {",
            "\tif a {",
            "\t\treturn;",
            "\t}",
            "\tlet lead = old1();",
            "}",
        ]);
        let diff = lines(&[
            "PUT 2-2:",
            "+\tguard();",
            "PUT 4-5:",
            "+\tlet lead = new1();",
        ]);
        let (text, warnings) = apply_rust(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "fn f() {",
                "\tguard();",
                "\t\treturn;",
                "\tlet lead = new1();",
                "}",
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 0, "{warnings:?}");
    }

    // The "complete new function over a head-only range" incident: applies as authored but
    // warns.
    #[test]
    fn warns_when_a_balanced_payloads_range_ends_mid_block() {
        let file = lines(&[
            "fn old(a: u32) -> bool {",
            "\tlet x = a + 1;",
            "\tlet y = x * 2;",
            "\tlet z = y - 3;",
            "\tz > 0",
            "}",
        ]);
        let diff = lines(&[
            "PUT 1-3:",
            "+fn new(a: u32) -> bool {",
            "+\tlet x = a + 2;",
            "+\tx > 0",
            "+}",
        ]);
        let (text, warnings) = apply_rust(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "fn new(a: u32) -> bool {",
                "\tlet x = a + 2;",
                "\tx > 0",
                "}",
                "\tlet z = y - 3;",
                "\tz > 0",
                "}",
            ])
        );
        assert_single_warning_containing(&warnings, "introduced a syntax error");
    }

    // The applier is language-agnostic: these braces are literal prose, so the edit must
    // apply verbatim — never be rejected.
    #[test]
    fn applies_a_prose_edit_that_deletes_a_literal_opening_brace_in_markdown() {
        let file = lines(&["Intro {", "body", "}"]);
        let diff = lines(&["PUT 1-2:", "+Revised"]);
        let (text, _warnings) = apply(&file, &diff);
        assert_eq!(text, lines(&["Revised", "}"]));
    }

    // Repairing an already-broken file by appending closers is deliberate net-closing
    // content — never a mid-block mistake.
    #[test]
    fn does_not_warn_for_a_net_closing_payload_that_repairs_a_broken_file() {
        let file = lines(&["fn f() {", "\tif a {", "\t\treturn;", "\tdone();", "}"]);
        let diff = lines(&["PUT 3-3:", "+\t\treturn;", "+\t}"]);
        let (text, warnings) = apply_rust(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "fn f() {",
                "\tif a {",
                "\t\treturn;",
                "\t}",
                "\tdone();",
                "}"
            ])
        );
        assert!(
            !warnings.iter().any(|w| w.contains("mid-block")),
            "{warnings:?}"
        );
    }

    // Symmetric invalid→valid repair: replacing a surplus opener line with a plain
    // statement rebalances the file.
    #[test]
    fn does_not_warn_when_deleting_a_surplus_opener_from_an_already_broken_file() {
        let file = lines(&["fn f() {", "\tif a {", "\t\twork();", "}"]);
        let diff = lines(&["PUT 2-2:", "+\tprepare();"]);
        let (text, warnings) = apply_rust(&file, &diff);
        assert_eq!(
            text,
            lines(&["fn f() {", "\tprepare();", "\t\twork();", "}"])
        );
        assert!(
            !warnings.iter().any(|w| w.contains("mid-block")),
            "{warnings:?}"
        );
    }

    // The balance scanner counts regex-literal braces naively; that miscount may only ever
    // suppress, never trigger the mid-block warning.
    #[test]
    fn does_not_warn_when_replacing_a_regex_literal_whose_braces_fooled_the_balance_scanner() {
        let file = lines(&["const open = /{/;", "const close = /}/;"]);
        let diff = lines(&["PUT 1-1:", "+const open = /x/;"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(text, lines(&["const open = /x/;", "const close = /}/;"]));
        assert!(
            !warnings.iter().any(|w| w.contains("mid-block")),
            "{warnings:?}"
        );
    }

    // Same regex pair embedded in a real function: the opener-shape witness must still
    // suppress the warning.
    #[test]
    fn does_not_warn_for_a_regex_literal_replacement_inside_a_real_block() {
        let file = lines(&[
            "function setup() {",
            "\tconst open = /{/;",
            "\tconst close = /}/;",
            "}",
        ]);
        let diff = lines(&["PUT 2-2:", "+\tconst open = /x/;"]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "function setup() {",
                "\tconst open = /x/;",
                "\tconst close = /}/;",
                "}",
            ])
        );
        assert!(
            !warnings.iter().any(|w| w.contains("mid-block")),
            "{warnings:?}"
        );
    }

    // The parser's veto in prose: Markdown parses with or without the literal `}`, so the
    // leading-closer spare must not fire and must not even warn.
    #[test]
    fn applies_a_prose_edit_verbatim_when_the_range_deletes_a_literal_leading_brace() {
        let file = lines(&["Intro {", "}", "old"]);
        let diff = lines(&["PUT 2-3:", "+Revised"]);
        let (text, warnings) = apply_prose(&file, &diff);
        assert_eq!(text, lines(&["Intro {", "Revised"]));
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    // Mirror for the trailing edge: the suffix spare is vetoed by the same parse.
    #[test]
    fn applies_a_prose_edit_verbatim_when_the_range_deletes_a_literal_trailing_brace() {
        let file = lines(&["old", "}", "Outro"]);
        let diff = lines(&["PUT 1-2:", "+Revised"]);
        let (text, warnings) = apply_prose(&file, &diff);
        assert_eq!(text, lines(&["Revised", "Outro"]));
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    // Same leading-closer shape in real code: no veto is available, so the spare fires and
    // the file stays valid.
    #[test]
    fn spares_the_swallowed_leading_closer_when_the_authored_edit_does_not_parse() {
        let file = lines(&[
            "fn f() {",
            "\tif a {",
            "\t\treturn;",
            "\t}",
            "\tlet lead = old1();",
            "}",
        ]);
        let diff = lines(&["PUT 4-5:", "+\tlet lead = new1();"]);
        let (text, warnings) = apply_rust(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "fn f() {",
                "\tif a {",
                "\t\treturn;",
                "\t}",
                "\tlet lead = new1();",
                "}",
            ])
        );
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // No proof, no mutation: without a path the closer-spare must not fire.
    #[test]
    fn applies_as_authored_when_no_path_is_supplied_since_no_repair_can_be_proven() {
        let file = lines(&[
            "fn f() {",
            "\tif a {",
            "\t\treturn;",
            "\t}",
            "\tlet lead = old1();",
            "}",
        ]);
        let result = try_apply_at(
            None,
            &file,
            &lines(&["PUT 4-5:", "+\tlet lead = fresh1();"]),
        )
        .expect("patch applies");
        assert_eq!(
            result.text,
            lines(&[
                "fn f() {",
                "\tif a {",
                "\t\treturn;",
                "\tlet lead = fresh1();",
                "}",
            ])
        );
    }

    // Same for a language tree-sitter does not know: nothing is rewritten and no advisory
    // is invented.
    #[test]
    fn applies_as_authored_for_a_language_the_parser_does_not_know() {
        let file = lines(&[
            "fn f() {",
            "\tif a {",
            "\t\treturn;",
            "\t}",
            "\tlet lead = old1();",
            "}",
        ]);
        let result = try_apply_at(
            Some("fixture.unknownlang"),
            &file,
            &lines(&["PUT 4-5:", "+\tlet lead = fresh1();"]),
        )
        .expect("patch applies");
        assert_eq!(
            result.text,
            lines(&[
                "fn f() {",
                "\tif a {",
                "\t\treturn;",
                "\tlet lead = fresh1();",
                "}",
            ])
        );
        assert!(result.warnings.is_empty(), "{:?}", result.warnings);
    }

    // The one-sided boundary echo is proven by exact line equality, so it must reject even
    // on a language the probe cannot read.
    #[test]
    fn still_rejects_a_too_short_one_sided_echo_on_a_language_the_parser_cannot_read() {
        let file = lines(&["alpha", "beta", "gamma", "delta", "eps"]);
        let diff = lines(&["PUT 2-4:", "+alpha", "+fresh1"]);
        for path in [None, Some("fixture.unknownlang"), Some("fixture.ts")] {
            let err = apply_err_at(path, &file, &diff);
            assert_err_contains(&err, "too short to be the full final content");
        }
    }
}

mod boundary_balance_repair_through_stale_snapshot_recovery {
    use super::*;
    use crate::edit::hashline::recovery::{Recovery, RecoveryArgs};
    use crate::edit::hashline::snapshots::InMemorySnapshotStore;

    const PATH: &str = "/tmp/__hashline-boundary-recovery__.ts";

    // Recovery composes `apply_edits` to compute the intended change, so the boundary
    // repair runs there too.
    #[test]
    fn de_duplicates_a_closer_while_recovering_from_a_drifted_file() {
        let snapshot_lines = [
            "import { x } from \"y\";",
            "",
            "it('a', () => {",
            "\tsetup();",
            "\trun();",
            "});",
            "",
            "function filler1() { return 1; }",
            "function filler2() { return 2; }",
            "function filler3() { return 3; }",
            "function filler4() { return 4; }",
            "function filler5() { return 5; }",
            "const tail = 0;",
            "export { tail };",
        ];
        let snapshot_text = format!("{}\n", snapshot_lines.join("\n"));
        // Live file drifted only at the tail (line 13) — far outside the edit region.
        let current_text = snapshot_text.replacen("const tail = 0;", "const tail = 99;", 1);

        let store = InMemorySnapshotStore::default();
        let file_hash = store.record(PATH, &snapshot_text, None);

        let edits = parse_patch(&lines(&["PUT 4-5:", "+\tsetup2();", "+\trun2();", "+});"]))
            .expect("patch parses")
            .edits;
        let recovered = Recovery::new(&store)
            .try_recover(RecoveryArgs {
                path: PATH,
                current_text: &current_text,
                file_hash: &file_hash,
                edits: &edits,
                clipboard: None,
            })
            .expect("recovery succeeds");

        // Exactly one `});` — the duplicate was absorbed during recovery.
        assert_eq!(
            count_lines(&recovered.text, |l| l == "});"),
            1,
            "{}",
            recovered.text
        );
        assert!(recovered.text.contains("setup2();"));
        assert!(recovered.text.contains("run2();"));
        // The unrelated drift on the live file survives the merge.
        assert!(recovered.text.contains("const tail = 99;"));
        // The repair warning propagates out through the recovery result.
        assert_eq!(
            boundary_repair_warnings(&recovered.warnings).len(),
            1,
            "{:?}",
            recovered.warnings
        );
    }
}

// Regressions from a live omp-ar refactor session: two hashline edits broke a Rust file
// with zero feedback.
mod rust_lifetime_delimiter_counting_the_extension_incident {
    use super::*;

    fn file() -> String {
        lines(&[
            "/// Archive container format.",
            "#[derive(Debug, Clone, Copy, PartialEq, Eq)]",
            "pub enum Format {",
            "   Zip,",
            "   Tar,",
            "   TarGz,",
            "}",
            "",
            "impl Format {",
            "   /// Returns the canonical filename extension for this format.",
            "   pub const fn extension(self) -> &'static str {",
            "      match self {",
            "         Self::Zip => \"zip\",",
            "         Self::Tar => \"tar\",",
            "         Self::TarGz => \"tar.gz\",",
            "      }",
            "   }",
            "}",
        ])
    }

    #[test]
    fn flags_a_range_that_swallows_a_lifetime_carrying_signature_line() {
        let (text, warnings) = apply_rust(&file(), "PUT 11.=16:\n+\t\tself.into()");
        // Applied as authored — advisory, not repair.
        assert!(text.contains("\t\tself.into()"), "{text}");
        assert!(!text.contains("pub const fn extension"), "{text}");
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("introduced a syntax error")),
            "{warnings:?}"
        );
    }

    #[test]
    fn does_not_resurrect_a_swallowed_signature_when_body_indentation_matches() {
        let (text, warnings) = apply_rust(&file(), "PUT 11.=16:\n+      self.into()");

        assert!(text.contains("      self.into()"), "{text}");
        assert!(!text.contains("pub const fn extension"), "{text}");
        assert_eq!(boundary_repair_warnings(&warnings).len(), 0, "{warnings:?}");
        assert_single_warning_containing(&warnings, "introduced a syntax error");
    }

    #[test]
    fn stays_silent_for_the_correct_whole_construct_replacement() {
        let diff = lines(&[
            "PUT 11.=17:",
            "+   pub const fn extension(self) -> &'static str {",
            "+      self.into()",
            "+   }",
        ]);
        let (_text, warnings) = apply_rust(&file(), &diff);
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn stays_silent_editing_below_a_multi_lifetime_signature() {
        // Pairing apostrophes across lifetimes would swallow the `(` and fabricate a paren
        // delta.
        let multi = lines(&[
            "fn join<'a>(left: &'a str, right: &'a str) -> String {",
            "   let out = format!(\"{left}{right}\");",
            "   out",
            "}",
        ]);
        let (_text, warnings) = apply_rust(
            &multi,
            "PUT 2.=2:\n+   let out = format!(\"{left}-{right}\");",
        );
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn still_lexes_rust_char_literals_as_literals() {
        // `'{'` / `'}'` in match arms are content, not delimiters.
        let arms = lines(&[
            "fn depth(c: char, mut n: i32) -> i32 {",
            "   match c {",
            "      '{' => n += 1,",
            "      '}' => n -= 1,",
            "      _ => {},",
            "   }",
            "   n",
            "}",
        ]);
        let (_text, warnings) = apply_rust(&arms, "PUT 7.=7:\n+   n + 1");
        assert!(warnings.is_empty(), "{warnings:?}");
    }
}

mod post_apply_parse_advisory_the_resolve_alias_path_incident {
    use super::*;

    fn file() -> String {
        lines(&[
            "impl A {",
            "   fn write_all(&self) -> Result<()> {",
            "      let paths: Vec<_> = self",
            "         .entries",
            "         .iter()",
            "         .filter(|entry| !entry.is_directory())",
            "         .map(|entry| entry.path.clone())",
            "         .collect();",
            "      Ok(())",
            "   }",
            "",
            "   fn resolve_path(&self, path: Str) -> Result<Str> {",
            "      if matches!(self.format, Format::Tar | Format::TarGz) {",
            "         return tar::resolve_alias_path(&self.entries, path);",
            "      }",
            "      Ok(path)",
            "   }",
            "}",
        ])
    }

    const MISPLACED: &str =
        "PUT 7.=7:\n+\t\t\treturn tar::resolve_alias_path(&self.entries, path, self.limits);";

    #[test]
    fn warns_when_a_balance_neutral_edit_stops_the_file_parsing() {
        let (text, warnings) = apply_rust(&file(), MISPLACED);
        // Applied as authored; the warning names the landing line.
        assert!(
            text.contains("return tar::resolve_alias_path(&self.entries, path, self.limits);"),
            "{text}"
        );
        assert_single_warning_containing(&warnings, "introduced a syntax error near line 7");
    }

    #[test]
    fn stays_silent_when_the_same_statement_lands_on_the_intended_line() {
        let (_text, warnings) = apply_rust(
            &file(),
            "PUT 14.=14:\n+         return tar::resolve_alias_path(&self.entries, path, self.limits);",
        );
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn casts_no_advisory_when_the_baseline_was_already_broken() {
        // Mid-refactor file that never parsed: the edit did not cause the damage.
        let broken = lines(&["impl A {", "   fn half(", "   let x = 1;"]);
        let (_text, warnings) = apply_rust(&broken, "PUT 3.=3:\n+   let x = 2;");
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn casts_no_advisory_for_languages_the_probe_cannot_parse() {
        // Markdown braces are prose; `parses_cleanly` never vouches for the baseline.
        let prose = lines(&["# Title", "", "Uses { braces } freely.", "Done."]);
        let (_text, warnings) = apply_prose(&prose, "PUT 4.=4:\n+Still { unbalanced");
        assert!(warnings.is_empty(), "{warnings:?}");
    }
}

// The doc-restoration incident: a `PUT N.=N` meant to prepend doc lines above `#[napi]`
// landed one line high, and each body ended by restating the surviving `#[napi]`.
mod single_line_annotation_echoes_the_napi_doc_restoration_incident {
    use super::*;

    #[test]
    fn drops_a_trailing_attribute_echo_in_a_single_line_replacement() {
        let file = lines(&[
            "/// Unified-diff hunks with jsdiff",
            "/// `structuredPatch(_, _, oldText, newText, _, _, { context }).hunks`",
            "#[napi]",
            "pub fn structured_patch_hunks() {}",
        ]);
        let diff = lines(&[
            "PUT 2.=2:",
            "+/// semantics. `context` defaults to 4 like jsdiff.",
            "+#[napi]",
        ]);
        let (text, warnings) = apply_rust(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "/// Unified-diff hunks with jsdiff",
                "/// semantics. `context` defaults to 4 like jsdiff.",
                "#[napi]",
                "pub fn structured_patch_hunks() {}",
            ])
        );
        assert_eq!(count_lines(&text, |l| l == "#[napi]"), 1);
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    #[test]
    fn drops_the_echo_when_the_body_carries_several_new_doc_rows() {
        let file = lines(&[
            "/// Wrap text to a visible width, preserving ANSI escape codes across line",
            "/// breaks.",
            "#[napi]",
            "pub fn wrap_text_with_ansi() {}",
        ]);
        let diff = lines(&[
            "PUT 2.=2:",
            "+///",
            "+/// Returns UTF-16 lines with active SGR codes carried across line boundaries.",
            "+#[napi]",
        ]);
        let (text, warnings) = apply_rust(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "/// Wrap text to a visible width, preserving ANSI escape codes across line",
                "///",
                "/// Returns UTF-16 lines with active SGR codes carried across line boundaries.",
                "#[napi]",
                "pub fn wrap_text_with_ansi() {}",
            ])
        );
        assert_eq!(count_lines(&text, |l| l == "#[napi]"), 1);
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // Mirror direction: the range landed one line low and the body opens by restating the
    // attribute that survives just above it.
    #[test]
    fn drops_a_leading_attribute_echo_in_a_single_line_replacement() {
        let file = lines(&["#[napi]", "/// Old summary.", "pub fn f() {}"]);
        let diff = lines(&["PUT 2.=2:", "+#[napi]", "+/// New summary."]);
        let (text, warnings) = apply_rust(&file, &diff);
        assert_eq!(
            text,
            lines(&["#[napi]", "/// New summary.", "pub fn f() {}"])
        );
        assert_eq!(count_lines(&text, |l| l == "#[napi]"), 1);
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // Under-filled: the body is nothing but the echo. Reject rather than guess.
    #[test]
    fn rejects_a_single_line_annotation_echo_whose_body_cannot_fill_the_range() {
        let file = lines(&["/// Old doc.", "#[napi]", "pub fn f() {}"]);
        let err = apply_err_at(Some("fixture.rs"), &file, "PUT 1.=1:\n+#[napi]");
        assert_err_contains(&err, "ends by restating");
    }

    // Same shape in TypeScript: duplicate adjacent decorators parse, so the annotation-row
    // evidence is what fires, not the syntax probe.
    #[test]
    fn drops_a_trailing_decorator_echo_in_a_single_line_replacement() {
        let file = lines(&["/** Old summary. */", "@Injectable()", "class Service {}"]);
        let diff = lines(&[
            "PUT 1.=1:",
            "+/** Creates request-scoped services. */",
            "+@Injectable()",
        ]);
        let (text, warnings) = apply(&file, &diff);
        assert_eq!(
            text,
            lines(&[
                "/** Creates request-scoped services. */",
                "@Injectable()",
                "class Service {}",
            ])
        );
        assert_eq!(count_lines(&text, |l| l == "@Injectable()"), 1);
        assert_eq!(boundary_repair_warnings(&warnings).len(), 1, "{warnings:?}");
    }

    // Statement echoes on single-line ranges stay literal: the annotation gate must not
    // widen to them.
    #[test]
    fn keeps_a_trailing_statement_echo_literal_on_a_single_line_range() {
        let file = lines(&["foo();", "old();", "bar();"]);
        let (text, warnings) = apply(&file, "PUT 2.=2:\n+fresh();\n+bar();");
        assert_eq!(text, lines(&["foo();", "fresh();", "bar();", "bar();"]));
        assert!(warnings.is_empty(), "{warnings:?}");
    }
}
