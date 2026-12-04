//! Port of omp hashline `format_v2` tests.

use regex::Regex;

use crate::edit::hashline::apply::{ApplyEditsOptions, apply_edits};
use crate::edit::hashline::format::{format_numbered_lines, split_addressable_file_lines};
use crate::edit::hashline::parser::{parse_patch, parse_patch_streaming};
use crate::edit::hashline::tokenizer::{Tokenizer, parse_lid};
use crate::edit::hashline::types::{Anchor, CutEdit, DeleteEdit, Edit, HlResult, ParsedRange};

/// `Number.MAX_SAFE_INTEGER`.
const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

fn apply(text: &str, edits: &[Edit]) -> HlResult<String> {
    apply_edits(text, edits, ApplyEditsOptions::default()).map(|r| r.text)
}

fn edits_of(diff: &str) -> Vec<Edit> {
    parse_patch(diff).expect("diff parses").edits
}

fn apply_patch(text: &str, diff: &str) -> String {
    apply(text, &edits_of(diff)).expect("edits apply")
}

fn is_match(re: &str, text: &str) -> bool {
    Regex::new(re).expect("valid regex").is_match(text)
}

fn assert_parse_err(diff: &str, re: &str) {
    let err = parse_patch(diff).expect_err("diff rejects");
    assert!(is_match(re, &err.to_string()), "{err}");
}

#[test]
fn v4_replaces_concrete_range_with_body_rows_in_order() {
    let text = "a\nb\nc";
    let diff = ["PUT 2.=2:", "+before", "+after"].join("\n");

    assert_eq!(apply_patch(text, &diff), "a\nbefore\nafter\nc");
}

#[test]
fn v4_deletes_single_source_line() {
    assert_eq!(apply_patch("a\nb\nc", "CUT 2.=2"), "a\nc");
}

#[test]
fn v4_deletes_concrete_range() {
    assert_eq!(apply_patch("a\nb\nc\nd", "CUT 2.=3"), "a\nd");
}

#[test]
fn v4_leniently_accepts_common_range_separator_variants() {
    let text = "a\nb\nc\nd";
    for separator in ["-", ".", "=", "..", "…", " "] {
        assert_eq!(apply_patch(text, &format!("CUT 2{separator}3")), "a\nd");
        assert_eq!(
            apply_patch(text, &format!("PUT 2{separator}3:\n+middle")),
            "a\nmiddle\nd"
        );
    }
}

#[test]
fn v4_inserts_before_and_after_concrete_anchors() {
    let diff = ["PUT <2:", "+before", "PUT >2:", "+after"].join("\n");
    assert_eq!(apply_patch("a\nb\nc", &diff), "a\nbefore\nb\nafter\nc");
}

#[test]
fn v4_inserts_at_head_and_tail() {
    let text = "a\nb";
    assert_eq!(apply_patch(text, "PUT <1:\n+HEAD"), "HEAD\na\nb");
    assert_eq!(apply_patch(text, "PUT >$:\n+TAIL"), "a\nb\nTAIL");
}

#[test]
fn v4_treats_empty_replace_as_deletion_and_rejects_empty_insert() {
    let result = parse_patch("PUT 2-3:").expect("diff parses");
    assert_eq!(
        apply("a\nb\nc\nd", &result.edits).expect("edits apply"),
        "a\nd"
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| is_match("empty `PUT` body as deletion", w)),
        "{:?}",
        result.warnings
    );
    assert_parse_err("PUT <1:", "promises body rows");
}

#[test]
fn v4_rejects_body_rows_under_cut() {
    assert_parse_err("CUT 2\n+replacement", "takes no body rows");
}

#[test]
fn v4_does_not_recognize_removed_del_or_copy_headers() {
    for header in ["DEL 2", "DEL.BLK 2", "COPY 2", "COPY.BLK 2"] {
        assert_parse_err(header, "payload line has no preceding hunk header");
    }
}

#[test]
fn v4_auto_pipes_bare_body_rows_as_literal_text() {
    assert_eq!(apply_patch("a\nb\nc", "PUT 2-2:\nraw"), "a\nraw\nc");
    let warnings = parse_patch("PUT 2-2:\nraw").expect("diff parses").warnings;
    assert!(
        warnings
            .iter()
            .any(|w| is_match("Auto-prefixed bare body row", w)),
        "{warnings:?}"
    );
}

#[test]
fn v4_strips_read_output_line_number_prefix_from_auto_piped_rows() {
    // Without the fix, "3:text" becomes literal "3:text" in the file; with it, the "3:"
    // prefix is stripped, yielding just "text".
    let out = parse_patch("PUT 2-2:\n3:replaced").expect("diff parses");
    assert_eq!(
        apply("a\nb\nc", &out.edits).expect("edits apply"),
        "a\nreplaced\nc"
    );
    assert!(
        out.warnings
            .iter()
            .any(|w| is_match("Auto-prefixed bare body row", w)),
        "{:?}",
        out.warnings
    );
}

#[test]
fn v4_validates_insert_anchors_against_file_bounds() {
    let edits = edits_of("PUT <4:\n+x");
    let err = apply("a\nb", &edits).expect_err("out-of-range anchor rejects");
    assert!(is_match("Line 4 does not exist", &err.to_string()), "{err}");
}

#[test]
fn v4_rejects_unsafe_line_numbers_before_expanding_ranges() {
    let unsafe_number = (MAX_SAFE_INTEGER + 1).to_string();
    assert_eq!(
        parse_lid(&MAX_SAFE_INTEGER.to_string(), 1).expect("safe integer parses"),
        Anchor {
            line: usize::try_from(MAX_SAFE_INTEGER).expect("fits usize")
        }
    );
    assert!(parse_lid(&unsafe_number, 1).is_err());
    assert!(!Tokenizer::new().is_op(&format!("SWAP {unsafe_number}.={unsafe_number}:")));
}

#[test]
fn v4_rejects_safe_integer_ranges_above_expansion_limit() {
    assert_parse_err(
        "PUT 1-100001:\n+x",
        "replace range spans 100001 lines; the maximum is 100000",
    );
}

#[test]
fn v4_ignores_cutting_trailing_blank_sentinel_of_newline_terminated_file() {
    // "a\nb\n" splits into ["a", "b", ""]; line 3 is the phantom sentinel.
    let edits = edits_of("CUT 3");
    assert_eq!(apply("a\nb\n", &edits).expect("edits apply"), "a\nb\n");
}

#[test]
fn v4_separates_terminal_newline_sentinels_from_addressable_lines() {
    assert_eq!(split_addressable_file_lines("a\nb\n"), ["a", "b"]);
    assert_eq!(split_addressable_file_lines("a\nb\n\n"), ["a", "b", ""]);
}

#[test]
fn v4_keeps_selected_terminal_blank_line_when_formatting() {
    let selected = split_addressable_file_lines("a\n\nb\n")[..2].join("\n");
    assert_eq!(format_numbered_lines(&selected, 1), "1:a\n2:");
}

#[test]
fn v4_treats_cut_range_ending_at_trailing_sentinel_as_last_real_line() {
    let edits = edits_of("CUT 2-3");
    assert_eq!(apply("a\nb\n", &edits).expect("edits apply"), "a\n");
}

#[test]
fn v4_treats_replace_range_ending_at_trailing_sentinel_as_last_real_line() {
    let edits = edits_of("PUT 2-3:\n+B");
    assert_eq!(apply("a\nb\n", &edits).expect("edits apply"), "a\nB\n");
}

#[test]
fn v4_still_allows_inserts_anchored_on_trailing_blank_sentinel() {
    let edits = edits_of("PUT >3:\n+tail");
    assert_eq!(
        apply("a\nb\n", &edits).expect("edits apply"),
        "a\nb\n\ntail"
    );
}

#[test]
fn v4_still_cuts_genuine_last_line_of_non_newline_terminated_file() {
    // "a\nb" has no sentinel; line 2 is real content.
    let edits = edits_of("CUT 2");
    assert_eq!(apply("a\nb", &edits).expect("edits apply"), "a");
}

#[test]
fn v4_does_not_flush_trailing_streaming_pending_empty_replace() {
    let result = parse_patch_streaming("PUT 5-5:\n").expect("diff parses");
    assert_eq!(result.edits, Vec::<Edit>::new());
}

#[test]
fn v4_flushes_streaming_cut_hunk_when_another_hunk_starts() {
    let result = parse_patch_streaming("CUT 2\nPUT >$:\n").expect("diff parses");
    assert_eq!(
        result.edits,
        vec![
            Edit::Cut(CutEdit {
                range: ParsedRange::new(2, 2),
                register: None,
                line_num: 1,
                index: 0,
            }),
            Edit::Delete(DeleteEdit {
                anchor: Anchor { line: 2 },
                line_num: 1,
                index: 1,
            }),
        ]
    );
}
