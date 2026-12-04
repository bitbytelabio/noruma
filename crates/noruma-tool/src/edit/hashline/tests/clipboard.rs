//! Port of omp hashline `clipboard` tests.

use std::assert_matches;

use regex::Regex;

use crate::edit::hashline::apply::{ApplyEditsOptions, apply_edits};
use crate::edit::hashline::block::{ResolveBlockEditsOptions, resolve_block_edits};
use crate::edit::hashline::fs::{Filesystem, InMemoryFilesystem};
use crate::edit::hashline::input::{Patch, PatchSection};
use crate::edit::hashline::parser::{parse_patch, parse_patch_streaming};
use crate::edit::hashline::patcher::{Patcher, PatcherOptions};
use crate::edit::hashline::snapshots::InMemorySnapshotStore;
use crate::edit::hashline::types::{
    Anchor, BlockOp, BlockResolution, BlockResolver, BlockResolverRequest, BlockSpan, Clipboard,
    Cursor, Edit, HlResult, ParsedRange, PasteTarget, SplitOptions,
};

const PATH: &str = "x.ts";

/// Deterministic stub: the block beginning on line N spans [N, N+1].
#[allow(clippy::unnecessary_wraps)]
fn stub_resolver(r: &BlockResolverRequest<'_>) -> Option<BlockSpan> {
    Some(BlockSpan {
        start: r.line,
        end: r.line + 1,
    })
}

const STUB: &BlockResolver = &stub_resolver;

fn edits(diff: &str) -> Vec<Edit> {
    parse_patch(diff).expect("patch parses").edits
}

fn kinds(edits: &[Edit]) -> Vec<&'static str> {
    edits
        .iter()
        .map(|e| match e {
            Edit::Insert(_) => "insert",
            Edit::Delete(_) => "delete",
            Edit::Cut(_) => "cut",
            Edit::Paste(_) => "paste",
            Edit::Block(_) => "block",
        })
        .collect()
}

fn section(body: &str) -> PatchSection {
    Patch::parse_single(&format!("[{PATH}#1A2B]\n{body}"), &SplitOptions::default())
        .expect("section parses")
}

fn apply_err(body: &str, text: &str) -> String {
    section(body)
        .apply_to(text, None, None)
        .expect_err("apply rejects")
        .to_string()
}

fn parse_err(diff: &str) -> String {
    parse_patch(diff).expect_err("parse rejects").to_string()
}

fn assert_match(text: &str, pattern: &str) {
    let re = Regex::new(pattern).expect("valid regex");
    assert!(re.is_match(text), "{text:?} !~ /{pattern}/");
}

fn resolve(
    edits: &[Edit],
    text: &str,
    resolver: &BlockResolver,
    options: ResolveBlockEditsOptions<'_>,
) -> HlResult<Vec<Edit>> {
    resolve_block_edits(edits, text, PATH, Some(resolver), options)
        .map(std::borrow::Cow::into_owned)
}

// ── clipboard parsing ──

#[test]
fn parsing_lowers_cut_range_to_capture_plus_deletes() {
    let cut = edits("CUT 2-3");
    assert_eq!(kinds(&cut), vec!["cut", "delete", "delete"]);
    assert_matches!(&cut[0], Edit::Cut(c) if c.range == ParsedRange::new(2, 3));
}

#[test]
fn parsing_every_put_paste_locator() {
    let cursors: Vec<Cursor> = edits("CUT 1\nPUT <2\nPUT >3\nPUT <1\nPUT >$")
        .iter()
        .filter_map(|e| match e {
            Edit::Paste(p) => match p.at {
                PasteTarget::Gap(cursor) => Some(cursor),
                PasteTarget::Span(_) => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(
        cursors,
        vec![
            Cursor::BeforeAnchor(Anchor { line: 2 }),
            Cursor::AfterAnchor(Anchor { line: 3 }),
            Cursor::Bof,
            Cursor::Eof,
        ]
    );
}

#[test]
fn parsing_rejects_colon_on_register_put() {
    assert_match(&parse_err("PUT >2 @name:"), r"never takes `:`");
}

#[test]
fn parsing_rejects_body_rows_under_cut() {
    assert_match(&parse_err("CUT 1-2\n+x"), r"`CUT` deletes");
}

#[test]
fn parsing_rejects_cut_overlapping_another_hunk() {
    assert_match(
        &parse_err("CUT 2-4\nPUT 3:\n+x"),
        r"already targeted by another hunk",
    );
}

#[test]
fn parsing_reports_inverted_cut_range_with_op_specific_retries() {
    assert_match(&parse_err("CUT 5-2"), r"`CUT 5`.*`CUT 5\.=6`");
}

#[test]
fn parsing_flushes_trailing_bodyless_clipboard_op_in_streaming_mode() {
    let edits = parse_patch_streaming("CUT 1\nPUT >$")
        .expect("patch parses")
        .edits;
    assert_eq!(kinds(&edits), vec!["cut", "delete", "paste"]);
}

// ── clipboard apply semantics ──

#[test]
fn apply_moves_range_within_file() {
    let result = section("CUT 2-3\nPUT >5")
        .apply_to("l1\nl2\nl3\nl4\nl5\n", None, None)
        .expect("applies");
    assert_eq!(result.text, "l1\nl4\nl5\nl2\nl3\n");
}

#[test]
fn apply_repeats_cut_content_without_consuming_clipboard() {
    let result = section("CUT 2\nPUT <1\nPUT >$")
        .apply_to("l1\nl2\nl3\n", None, None)
        .expect("applies");
    assert_eq!(result.text, "l2\nl1\nl3\nl2\n");
}

#[test]
fn apply_swaps_two_regions_with_named_registers() {
    let result = section("CUT 1-2 @a\nCUT 3-4 @b\nPUT <1 @b\nPUT >$ @a")
        .apply_to("a1\na2\nb1\nb2", None, None)
        .expect("applies");
    assert_eq!(result.text, "b1\nb2\na1\na2");
}

#[test]
fn apply_rejects_put_with_empty_register() {
    assert_match(&apply_err("PUT >1", "l1\nl2\n"), r"Nothing to paste");
}

#[test]
fn apply_rejects_span_paste_from_empty_named_register() {
    assert_match(
        &apply_err("PUT 2-3 @gone", "l1\nl2\nl3\nl4\n"),
        r"(?s)`@gone` is empty.*would delete those lines",
    );
}

#[test]
fn apply_gap_paste_from_empty_named_register_warns() {
    let result = section("CUT 1 @kept\nPUT >2 @gone")
        .apply_to("l1\nl2\n", None, None)
        .expect("applies");
    assert_eq!(result.text, "l2\n");
    assert_match(
        &result.warnings.join("\n"),
        r"`@gone` was empty.*Available registers: `@kept`",
    );
}

#[test]
fn apply_drops_empty_register_put_on_streaming_path() {
    let result = section("PUT >1")
        .apply_partial_to("l1\nl2\n", None, None)
        .expect("applies");
    assert_eq!(result.text, "l1\nl2\n");
}

#[test]
fn apply_allows_cut_without_following_put() {
    let result = section("CUT 2")
        .apply_to("l1\nl2\nl3\n", None, None)
        .expect("applies");
    assert_eq!(result.text, "l1\nl3\n");
}

#[test]
fn apply_rejects_multiple_unlabeled_cuts_before_unlabeled_paste() {
    assert_match(
        &apply_err("CUT 1\nCUT 3\nPUT >$", "l1\nl2\nl3\n"),
        r"unlabeled `CUT`s are pending",
    );
}

#[test]
fn apply_allows_consecutive_cuts_into_named_registers() {
    let result = section("CUT 1 @first\nCUT 3 @second\nPUT >$ @second")
        .apply_to("l1\nl2\nl3\n", None, None)
        .expect("applies");
    assert_eq!(result.text, "l2\nl3\n");
}

#[test]
fn apply_rejects_out_of_range_capture() {
    assert_match(&apply_err("CUT 8-9\nPUT <1", "l1\nl2\n"), r"out of range");
}

#[test]
fn apply_threads_host_owned_named_registers_across_calls() {
    let mut clipboard = Clipboard::default();
    let cut = edits("CUT 1 @r");
    let paste = edits("PUT >$ @r");
    let first = apply_edits(
        "a\nb",
        &cut,
        ApplyEditsOptions {
            clipboard: Some(&mut clipboard),
            ..Default::default()
        },
    )
    .expect("cut applies");
    assert_eq!(first.text, "b");
    let second = apply_edits(
        "x\ny",
        &paste,
        ApplyEditsOptions {
            clipboard: Some(&mut clipboard),
            ..Default::default()
        },
    )
    .expect("paste applies");
    assert_eq!(second.text, "x\ny\na");
}

// ── clipboard block ops ──

#[test]
fn block_ops_expand_cut_block_to_span_capture_plus_deletes() {
    let resolved = resolve(
        &edits("CUT 2*\nPUT >$"),
        "l1\nl2\nl3\nl4",
        STUB,
        ResolveBlockEditsOptions::default(),
    )
    .expect("resolves");
    assert_eq!(kinds(&resolved), vec!["cut", "delete", "delete", "paste"]);
    assert_matches!(&resolved[0], Edit::Cut(c) if c.range == ParsedRange::new(2, 3));
}

#[test]
fn block_ops_move_block_after_another_block() {
    // stub blocks: [1,2] and [3,4].
    let result = section("CUT 1*\nPUT >3*")
        .apply_to("a1\na2\nb1\nb2\nrest", Some(STUB), None)
        .expect("applies");
    assert_eq!(result.text, "b1\nb2\na1\na2\nrest");
}

#[test]
fn block_ops_echo_clipboard_resolutions_with_op() {
    let mut seen: Vec<BlockResolution> = Vec::new();
    resolve(
        &edits("CUT 2*\nPUT >$"),
        "l1\nl2\nl3",
        STUB,
        ResolveBlockEditsOptions {
            resolutions: Some(&mut seen),
            ..Default::default()
        },
    )
    .expect("resolves");
    let ops: Vec<_> = seen.iter().map(|r| r.op).collect();
    assert_eq!(ops, vec![BlockOp::Cut]);
}

#[test]
fn block_ops_reject_single_line_cut_block_with_plain_retry() {
    let single: &BlockResolver = &|r: &BlockResolverRequest<'_>| {
        Some(BlockSpan {
            start: r.line,
            end: r.line,
        })
    };
    let err = resolve(
        &edits("CUT 2*\nPUT >$"),
        "a\nb\nc",
        single,
        ResolveBlockEditsOptions::default(),
    )
    .expect_err("rejects")
    .to_string();
    assert_match(&err, r"use `CUT 2`");
}

#[test]
fn block_ops_lower_unresolvable_paste_after_block_with_warning() {
    let mut warnings: Vec<String> = Vec::new();
    let null: &BlockResolver = &|_: &BlockResolverRequest<'_>| None;
    let resolved = resolve(
        &edits("CUT 1\nPUT >2*"),
        "a\nb\nc",
        null,
        ResolveBlockEditsOptions {
            warnings: Some(&mut warnings),
            ..Default::default()
        },
    )
    .expect("resolves");
    assert_eq!(kinds(&resolved), vec!["cut", "delete", "paste"]);
    assert!(
        warnings.iter().any(|w| w.contains("`PUT >2*`")),
        "{warnings:?}"
    );
}

// ── clipboard across sections and batches ──

#[test]
fn across_sections_moves_lines_between_files() {
    let a = "keep\nmove1\nmove2\n";
    let b = "b1\n";
    let fs = InMemoryFilesystem::new([("a.ts", a), ("b.ts", b)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag_a = snapshots.record("a.ts", a, None);
    let tag_b = snapshots.record("b.ts", b, None);
    let mut patcher = Patcher::new(PatcherOptions {
        fs: &fs,
        snapshots: &snapshots,
        block_resolver: None,
        enforce_seen_lines: true,
        clipboard: None,
    });

    let input = [
        format!("[a.ts#{tag_a}]"),
        "CUT 2-3".to_owned(),
        format!("[b.ts#{tag_b}]"),
        "PUT >$".to_owned(),
    ]
    .join("\n");
    let patch = Patch::parse(&input, &SplitOptions::default()).expect("patch parses");
    patcher.apply(&patch).expect("patch applies");

    assert_eq!(fs.read_text("a.ts").expect("a.ts exists"), "keep\n");
    assert_eq!(
        fs.read_text("b.ts").expect("b.ts exists"),
        "b1\nmove1\nmove2\n"
    );
}
