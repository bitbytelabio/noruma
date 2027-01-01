//! Port of omp hashline `leniency` tests.

use regex::Regex;

use crate::edit::hashline::apply::{ApplyEditsOptions, apply_edits};
use crate::edit::hashline::input::{Patch, PatchSection};
use crate::edit::hashline::parser::{ParseOutput, parse_patch};
use crate::edit::hashline::types::{Edit, SplitOptions};

const FILE: &str = "a\nb\nc\nd\ne";

fn apply(text: &str, edits: &[Edit]) -> String {
    apply_edits(text, edits, ApplyEditsOptions::default())
        .expect("edits apply")
        .text
}

fn apply_patch(text: &str, diff: &str) -> String {
    apply(text, &parse_patch(diff).expect("diff parses").edits)
}

fn parsed(diff: &str) -> ParseOutput {
    parse_patch(diff).expect("diff parses")
}

fn is_match(re: &str, text: &str) -> bool {
    Regex::new(re).expect("valid regex").is_match(text)
}

fn any_warning(out: &ParseOutput, re: &str) -> bool {
    out.warnings.iter().any(|w| is_match(re, w))
}

fn assert_parse_err(diff: &str, re: &str) {
    let err = parse_patch(diff).expect_err("diff rejects");
    assert!(is_match(re, &err.to_string()), "{err}");
}

fn assert_split_err(input: &str, re: &str) {
    let err = Patch::parse(input, &SplitOptions::default()).expect_err("header rejects");
    assert!(is_match(re, &err.to_string()), "{err}");
}

fn single(input: &str) -> PatchSection {
    Patch::parse_single(input, &SplitOptions::default()).expect("section parses")
}

// describe("hashline section headers")

#[test]
fn section_headers_accept_paths_with_spaces() {
    let section = single("[dir with spaces/file.ts#1a2b]\nPUT 1-1:\n+after");

    assert_eq!(section.path, "dir with spaces/file.ts");
    assert_eq!(section.file_hash.as_deref(), Some("1A2B"));
    assert_eq!(
        section
            .apply_to("before", None, None)
            .expect("applies")
            .text,
        "after"
    );
}

#[test]
fn section_headers_recover_apply_patch_contaminated_paths_with_spaces() {
    let section = single("[*** Update File: dir with spaces/file.ts#1A2B]\nPUT 1-1:\n+after");

    assert_eq!(section.path, "dir with spaces/file.ts");
    assert_eq!(section.file_hash.as_deref(), Some("1A2B"));
    assert_eq!(
        section
            .apply_to("before", None, None)
            .expect("applies")
            .text,
        "after"
    );
}

#[test]
fn section_headers_reject_trailing_junk_after_tag() {
    assert_split_err(
        "[src/a.ts#1A2B copied from read]\nPUT 1-1:\n+after",
        "Input header must be",
    );
    assert_split_err(
        "[src/a.ts#1A2B:812]\nPUT 1-1:\n+after",
        "Input header must be",
    );
}

#[test]
fn section_headers_reject_trailing_junk_after_tag_with_apply_patch_noise() {
    assert_split_err(
        "[Update File: src/a.ts#1A2B copied from read]\nPUT 1-1:\n+after",
        "Input header must be",
    );
    assert_split_err(
        "[Update File: src/a.ts#1A2B:812]\nPUT 1-1:\n+after",
        "Input header must be",
    );
}

#[test]
fn section_headers_reject_malformed_tags() {
    assert_split_err("[src/a.ts#1A2]\nPUT 1-1:\n+after", "Input header must be");
    assert_split_err("[src/a.ts#1A2G]\nPUT 1-1:\n+after", "Input header must be");
    assert_split_err("[src/a.ts#1A2B5]\nPUT 1-1:\n+after", "Input header must be");
}

#[test]
fn section_headers_reject_malformed_tags_with_apply_patch_noise() {
    assert_split_err(
        "[Update File: src/a.ts#1A2G]\nPUT 1-1:\n+after",
        "Input header must be",
    );
}

#[test]
fn section_headers_report_bracket_syntax_with_4_hex_example_when_missing() {
    let message = Patch::parse("CUT 38-40", &SplitOptions::default())
        .expect_err("expected missing-header error")
        .to_string();
    assert!(
        message.starts_with("input must begin with \"[PATH#HASH]\""),
        "{message}"
    );
    assert!(
        message.contains("Example: \"[src/foo.ts#1A2B]\""),
        "{message}"
    );
    assert!(!message.contains("#0A3"), "{message}");
}

// describe("hashline core — verb header forms")

#[test]
fn verb_headers_reject_bare_single_number_hunk_header() {
    assert_parse_err("2\n+B", "hunk headers need a verb");
}

#[test]
fn verb_headers_reject_bare_numeric_range() {
    assert_parse_err("2 3\n+X", "Hunk headers need a verb");
}

#[test]
fn verb_headers_accept_canonical_dot_equals_and_gap_forms() {
    assert_eq!(apply_patch(FILE, "PUT 2.=3:\n+X"), "a\nX\nd\ne");
    assert_eq!(apply_patch(FILE, "CUT 2.=2"), "a\nc\nd\ne");
    assert_eq!(apply_patch(FILE, "CUT 2.=3"), "a\nd\ne");
    assert_eq!(apply_patch(FILE, "PUT <2:\n+X"), "a\nX\nb\nc\nd\ne");
    assert_eq!(apply_patch(FILE, "PUT >2:\n+X"), "a\nb\nX\nc\nd\ne");
    assert_eq!(apply_patch(FILE, "PUT <1:\n+X"), "X\na\nb\nc\nd\ne");
    assert_eq!(apply_patch(FILE, "PUT >$:\n+X"), "a\nb\nc\nd\ne\nX");
}

#[test]
fn verb_headers_leniently_accept_single_number_shorthand() {
    assert_eq!(apply_patch(FILE, "PUT 2:\n+X"), "a\nX\nc\nd\ne");
    assert_eq!(apply_patch(FILE, "CUT 2"), "a\nc\nd\ne");
}

#[test]
fn verb_headers_recover_dangling_range_separator_as_single_line() {
    assert_eq!(apply_patch(FILE, "PUT 2.=:\n+X"), "a\nX\nc\nd\ne");
    assert_eq!(apply_patch(FILE, "PUT 2-:\n+X"), "a\nX\nc\nd\ne");
    assert_eq!(apply_patch(FILE, "CUT 2.="), "a\nc\nd\ne");
}

#[test]
fn verb_headers_still_reject_dangling_separator_followed_by_junk() {
    assert!(parse_patch("PUT 2.= junk:\n+X").is_err());
}

#[test]
fn verb_headers_recover_top_level_numbered_snapshot_rows() {
    for separator in [":", "|"] {
        let result = parsed(&format!("2{separator}B\n4{separator}D"));
        assert_eq!(apply(FILE, &result.edits), "a\nB\nc\nD\ne");
        assert!(
            any_warning(&result, r"(?i)snapshot row.*single-line `PUT N\.=N:`"),
            "{:?}",
            result.warnings
        );
    }
}

#[test]
fn verb_headers_reject_repeated_snapshot_row_line_numbers() {
    assert_parse_err("2:B\n4:first\n4:second", "name line 4");
    assert_parse_err("2:B\n4:first\n4:second", "keep only the last row");
}

#[test]
fn verb_headers_warn_when_body_row_is_prefixed_hunk_header() {
    let result = parsed("PUT >1:\n+inserted();\n+CUT 1266.=1277");
    assert_eq!(
        apply(FILE, &result.edits),
        "a\ninserted();\nCUT 1266.=1277\nb\nc\nd\ne"
    );
    assert!(
        any_warning(&result, "is itself a valid hunk header"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn verb_headers_recover_bare_range_header_as_implicit_put() {
    let result = parsed("2.=3:\n+X");
    assert_eq!(apply(FILE, &result.edits), "a\nX\nd\ne");
    assert!(
        any_warning(&result, r"bare `N\.=M:` header"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn verb_headers_ignore_copied_read_elisions() {
    let result = parsed(
        &[
            "1:a",
            "2-3:  omitted() { … }",
            "4:d",
            "[…2ln elided; re-read needed ranges with a.ts:2-3]",
        ]
        .join("\n"),
    );
    assert_eq!(apply(FILE, &result.edits), FILE);
    assert!(
        any_warning(&result, "Ignored copied read-output elision"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn verb_headers_accept_trailing_colon_on_bodyless_cut() {
    let result = parsed("CUT 2-3:");
    assert_eq!(apply(FILE, &result.edits), "a\nd\ne");
    assert!(
        any_warning(&result, "Ignored a trailing `:`"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn verb_headers_keep_final_hunk_when_numbered_context_targets_same_line() {
    let result = parsed("2:b\nPUT 2:\n+B");
    assert_eq!(apply(FILE, &result.edits), "a\nB\nc\nd\ne");
    assert!(
        any_warning(&result, "kept only the last"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn verb_headers_let_cut_supersede_placeholder_put_over_same_range() {
    let result = parsed("PUT 2-3:\n+// moved block removed\nCUT 2-3 @block");
    assert!(!result.edits.iter().any(|e| e.line_num() == 1));
    assert!(
        result
            .edits
            .iter()
            .any(|e| matches!(e, Edit::Cut(c) if c.register.as_deref() == Some("block")))
    );
}

#[test]
fn verb_headers_reject_missing_colon_on_body_bearing_insert() {
    assert_parse_err("PUT < 2\n+X", "`PUT` without `:` is clipboard-backed");
    assert_parse_err("PUT <1\n+X", "`PUT` without `:` is clipboard-backed");
}

// describe("hashline body contracts")

#[test]
fn body_auto_pipes_bare_row_with_warning() {
    let result = parsed("PUT 2-2:\n  hello");
    assert_eq!(apply(FILE, &result.edits), "a\n  hello\nc\nd\ne");
    assert!(
        any_warning(&result, "Auto-prefixed bare body row"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn body_strips_read_output_prefixes_from_auto_piped_rows() {
    for separator in [":", "|"] {
        let result = parsed(&format!("PUT 2-2:\n2{separator}hello"));
        assert_eq!(apply(FILE, &result.edits), "a\nhello\nc\nd\ne");
        assert!(
            any_warning(&result, "Auto-prefixed bare body row"),
            "{:?}",
            result.warnings
        );
    }
}

#[test]
fn body_preserves_plus_n_colon_literal_payloads() {
    let result = parsed("PUT 2-2:\n+3:keep");
    assert_eq!(apply(FILE, &result.edits), "a\n3:keep\nc\nd\ne");
    assert!(
        !any_warning(&result, "Auto-prefixed"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn body_strips_only_one_n_colon_prefix_from_bare_rows() {
    // "2:42:hello" → should yield "42:hello", NOT "hello" (recursive would over-strip).
    let result = parsed("PUT 2-2:\n2:42:hello");
    assert_eq!(apply(FILE, &result.edits), "a\n42:hello\nc\nd\ne");
}

#[test]
fn body_strips_n_colon_prefixes_only_when_every_bare_row_has_one() {
    let result = parsed("PUT 2-3:\n2:foo\n3:bar");
    assert_eq!(apply(FILE, &result.edits), "a\nfoo\nbar\nd\ne");
}

#[test]
fn body_leaves_bare_rows_untouched_when_only_some_have_n_colon_prefix() {
    // "3:keep" looks like a snapshot prefix but "plain" does not, so the body is genuine
    // content (not a pasted snapshot) — strip nothing.
    let result = parsed("PUT 2-3:\n3:keep\nplain");
    assert_eq!(apply(FILE, &result.edits), "a\n3:keep\nplain\nd\ne");
}

#[test]
fn body_keeps_interior_blank_rows_in_bare_replace_body() {
    let result = parsed("PUT 2-3:\nfoo\n\nbar");
    assert_eq!(apply(FILE, &result.edits), "a\nfoo\n\nbar\nd\ne");
}

#[test]
fn body_drops_trailing_blank_rows_before_next_hunk() {
    let result = parsed("PUT 2-2:\nfoo\n\nPUT 4-4:\nbaz");
    assert_eq!(apply(FILE, &result.edits), "a\nfoo\nc\nbaz\ne");
}

#[test]
fn body_skips_blank_rows_when_checking_n_colon_uniformity() {
    let result = parsed("PUT 2-3:\n2:foo\n\n3:bar");
    assert_eq!(apply(FILE, &result.edits), "a\nfoo\n\nbar\nd\ne");
}

#[test]
fn body_leaves_numeric_keyed_literal_bodies_untouched() {
    let result = parsed("PUT 2-3:\n1: \"one\",\n2: \"two\",");
    assert_eq!(
        apply(FILE, &result.edits),
        "a\n1: \"one\",\n2: \"two\",\nd\ne"
    );
}

#[test]
fn body_rejects_ambiguous_standalone_dash_rows_with_bullet_guidance() {
    assert_parse_err(
        "PUT 2-2:\n-old",
        r"`-` rows are not valid.*Markdown bullets or other literal `-` lines.*`\+- item`",
    );
}

#[test]
fn body_auto_pipes_fully_bare_markdown_bullet_body() {
    let result = parsed("PUT 2-2:\n- item\n  - nested");
    assert_eq!(apply(FILE, &result.edits), "a\n- item\n  - nested\nc\nd\ne");
    assert!(any_warning(&result, "bullet row"), "{:?}", result.warnings);
}

#[test]
fn body_auto_pipes_bare_bullet_next_to_explicit_plus_bullets() {
    let result = parsed("PUT 2-2:\n+### Fixed\n+- one\n- two");
    assert_eq!(
        apply(FILE, &result.edits),
        "a\n### Fixed\n- one\n- two\nc\nd\ne"
    );
    assert!(any_warning(&result, "bullet row"), "{:?}", result.warnings);
}

#[test]
fn body_still_rejects_bullet_dash_rows_beside_plus_row() {
    assert_parse_err("PUT 2-2:\n- x\n+new()", "`-` rows are not valid");
}

#[test]
fn body_allows_literal_bullets_and_plus_text_when_plus_prefixed() {
    assert_eq!(
        apply_patch(FILE, "PUT 2-2:\n+- item\n+  - nested\n++plus"),
        "a\n- item\n  - nested\n+plus\nc\nd\ne"
    );
}

#[test]
fn body_rejects_cut_with_body() {
    assert_parse_err("CUT 2\n+X", "`CUT` deletes.*takes no body rows");
}

// describe("hashline — apply_patch / unified-diff contamination")

#[test]
fn contamination_rejects_apply_patch_sentinels() {
    assert_parse_err(
        "*** Update File: a.ts\nPUT 2-2:\n+X",
        "apply_patch sentinel",
    );
    assert_parse_err("*** Add File: a.ts\nPUT 2-2:\n+X", "apply_patch sentinel");
}

#[test]
fn contamination_rejects_unified_diff_hunk_headers() {
    assert_parse_err("@@ -1,3 +1,3 @@\nPUT 2-2:\n+X", "unified-diff hunk header");
}

#[test]
fn contamination_discards_unified_diff_old_rows_when_new_rows_follow() {
    let result = parsed("PUT 2:\n-b\n+B");
    assert_eq!(apply(FILE, &result.edits), "a\nB\nc\nd\ne");
    assert!(
        any_warning(&result, "Ignored unified-diff `-old`"),
        "{:?}",
        result.warnings
    );
}

#[test]
fn contamination_treats_top_level_plus_text_as_orphan_payload() {
    assert_parse_err(
        "+const X = 1;\nPUT 2-2:",
        "payload line has no preceding hunk header",
    );
}

// describe("hashline apply — duplicate boundary payloads")

#[test]
fn duplicate_boundary_keeps_replacement_echoes_literal() {
    let text = ["// one", "// two", "old();"].join("\n");
    let diff = "PUT 3-3:\n+// one\n+// two\n+new();";
    assert_eq!(
        apply_patch(&text, diff),
        ["// one", "// two", "// one", "// two", "new();"].join("\n")
    );
}

#[test]
fn duplicate_boundary_keeps_pure_insert_context_echoes_literal() {
    let text = ["aaa", "bbb", "ccc"].join("\n");
    let diff = "PUT >$:\n+bbb\n+ccc\n+NEW";
    let result = apply_edits(
        &text,
        &parsed(diff).edits,
        ApplyEditsOptions {
            path: Some("a.ts"),
            ..Default::default()
        },
    )
    .expect("edits apply");
    assert_eq!(result.text, "aaa\nbbb\nccc\nbbb\nccc\nNEW");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
}
