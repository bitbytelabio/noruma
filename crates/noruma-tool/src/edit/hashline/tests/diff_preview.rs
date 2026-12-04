//! Port of omp hashline `diff_preview` tests.

use crate::edit::hashline::diff_preview::build_compact_diff_preview;
use crate::edit::hashline::types::{CompactDiffOptions, CompactDiffPreview};

fn preview_of(diff: &str) -> CompactDiffPreview {
    build_compact_diff_preview(diff, CompactDiffOptions::default())
}

#[test]
fn compact_preview_renders_current_lines_and_omits_removed_content() {
    let preview =
        preview_of(&[" 1|alpha", "-2|beta", "+2|DELTA", "+3|EPSILON", " 3|gamma"].join("\n"));

    assert_eq!(
        preview,
        CompactDiffPreview {
            preview: ["1:alpha", "2:DELTA", "3:EPSILON", "4:gamma"].join("\n"),
            added_lines: 2,
            removed_lines: 1,
        }
    );
}

#[test]
fn compact_preview_renumbers_context_against_post_edit_file() {
    let diff = [
        " 1|a1", " 2|a2", "-3|a3", "-4|a4", "+3|X", "+4|Y", "+5|Z", " 5|a5", " 6|a6", " 7|a7",
    ]
    .join("\n");

    let preview = preview_of(&diff);

    assert_eq!(
        preview.preview.split('\n').collect::<Vec<_>>(),
        ["1:a1", "2:a2", "3:X", "4:Y", "5:Z", "6:a5", "7:a6", "8:a7"]
    );
}

#[test]
fn compact_preview_collapses_long_added_runs() {
    let diff = (0..7)
        .map(|index| format!("+{}|line {}", 10 + index, index + 1))
        .collect::<Vec<_>>()
        .join("\n");

    let preview = preview_of(&diff);

    assert_eq!(
        preview.preview,
        ["10:line 1", "11:line 2", "…", "15:line 6", "16:line 7"].join("\n")
    );
    assert_eq!(preview.added_lines, 7);
    assert_eq!(preview.removed_lines, 0);
}

#[test]
fn compact_preview_normalizes_adjacent_elision_markers() {
    let preview = preview_of(&[" 1|alpha", "...", "...", "…", " 20|omega"].join("\n"));

    assert_eq!(preview.preview, ["1:alpha", "…", "20:omega"].join("\n"));
}

#[test]
fn compact_preview_dedupes_blank_gap_rows_and_trims_edge_separators() {
    let diff = [
        "",
        " 1|alpha",
        "",
        "-5|beta",
        "",
        " 9|gamma",
        "",
        "-12|omitted",
    ]
    .join("\n");

    let preview = preview_of(&diff);

    // `-5|beta` is omitted from the preview, leaving its two surrounding gap rows adjacent;
    // only one survives. The leading separator and the one stranded at the end (after `-12`
    // is dropped) are trimmed.
    assert_eq!(preview.preview, ["1:alpha", "", "8:gamma"].join("\n"));
    assert_eq!(preview.removed_lines, 2);
}
