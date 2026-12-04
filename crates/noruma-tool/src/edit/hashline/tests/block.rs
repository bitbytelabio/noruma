//! Port of omp hashline `block` tests.

use std::assert_matches;
use std::borrow::Cow;
use std::ptr;

use regex::Regex;

use crate::edit::hashline::block::{OnUnresolved, ResolveBlockEditsOptions, resolve_block_edits};
use crate::edit::hashline::format::compute_file_hash;
use crate::edit::hashline::fs::InMemoryFilesystem;
use crate::edit::hashline::input::{Patch, PatchSection};
use crate::edit::hashline::parser::{ParseOutput, parse_patch};
use crate::edit::hashline::patcher::{Patcher, PatcherOptions, SectionOp};
use crate::edit::hashline::snapshots::InMemorySnapshotStore;
use crate::edit::hashline::types::{
    Anchor, BlockEdit, BlockMode, BlockOp, BlockResolution, BlockResolver, BlockResolverRequest,
    BlockSpan, Cursor, Edit, HashlineError, HlResult, SplitOptions,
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

fn null_resolver(_: &BlockResolverRequest<'_>) -> Option<BlockSpan> {
    None
}

/// A single-line resolution: the anchor was a bare statement, not a multi-line opener.
#[allow(clippy::unnecessary_wraps)]
fn single_line_resolver(r: &BlockResolverRequest<'_>) -> Option<BlockSpan> {
    Some(BlockSpan {
        start: r.line,
        end: r.line,
    })
}

const STUB: &BlockResolver = &stub_resolver;
const NULL: &BlockResolver = &null_resolver;
const SINGLE: &BlockResolver = &single_line_resolver;

/// Edit with the parser/transform bookkeeping `apply_edits` re-derives anyway stripped.
#[derive(Debug, PartialEq)]
enum Normalized {
    Insert {
        cursor: Cursor,
        text: String,
        replacement: bool,
    },
    Delete(Anchor),
    Other(Edit),
}

fn normalize_edits(edits: &[Edit]) -> Vec<Normalized> {
    edits
        .iter()
        .map(|edit| match edit {
            Edit::Insert(e) => Normalized::Insert {
                cursor: e.cursor,
                text: e.text.clone(),
                replacement: e.replacement,
            },
            Edit::Delete(e) => Normalized::Delete(e.anchor),
            other => Normalized::Other(other.clone()),
        })
        .collect()
}

fn parse(diff: &str) -> ParseOutput {
    parse_patch(diff).expect("patch parses")
}

fn edits(diff: &str) -> Vec<Edit> {
    parse(diff).edits
}

fn section(input: &str) -> PatchSection {
    Patch::parse_single(input, &SplitOptions::default()).expect("section parses")
}

fn patch(input: &str) -> Patch {
    Patch::parse(input, &SplitOptions::default()).expect("patch parses")
}

fn resolve(edits: &[Edit], text: &str, resolver: Option<&BlockResolver>) -> HlResult<Vec<Edit>> {
    resolve_block_edits(
        edits,
        text,
        PATH,
        resolver,
        ResolveBlockEditsOptions::default(),
    )
    .map(Cow::into_owned)
}

fn resolve_err(edits: &[Edit], text: &str, resolver: Option<&BlockResolver>) -> String {
    resolve(edits, text, resolver)
        .expect_err("resolution rejects")
        .to_string()
}

fn has_kind(edits: &[Edit], pred: impl Fn(&Edit) -> bool) -> bool {
    edits.iter().any(pred)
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

fn expect_block(edits: &[Edit]) -> &BlockEdit {
    assert_eq!(edits.len(), 1);
    match &edits[0] {
        Edit::Block(b) => b,
        other => panic!("expected a block edit, got {other:?}"),
    }
}

fn patcher<'a>(
    fs: &'a InMemoryFilesystem,
    snapshots: &'a InMemorySnapshotStore,
    resolver: &'a BlockResolver,
) -> Patcher<'a> {
    Patcher::new(PatcherOptions {
        fs,
        snapshots,
        block_resolver: Some(resolver),
        enforce_seen_lines: true,
        clipboard: None,
    })
}

const FN_TEXT: &str = "function x() {\n  if (y) {\n  }\n}\n";

// ── PUT N*: parsing ──

#[test]
fn put_block_parsing_parses_into_single_deferred_block_edit() {
    let edits = edits("PUT 2*:\n+A\n+B");
    let edit = expect_block(&edits);
    assert_eq!(edit.anchor.line, 2);
    assert_eq!(edit.payloads, vec!["A".to_owned(), "B".to_owned()]);
}

#[test]
fn put_block_parsing_still_parses_literal_range() {
    let edits = edits("PUT 2-3:\n+A");
    assert!(!has_kind(&edits, |e| matches!(e, Edit::Block(_))));
    assert!(has_kind(&edits, |e| matches!(e, Edit::Delete(_))));
}

#[test]
fn put_block_parsing_no_body_row_is_delete_only_block_edit() {
    let result = parse("PUT 2*:");
    assert_eq!(
        result.edits,
        vec![Edit::Block(BlockEdit {
            anchor: Anchor { line: 2 },
            payloads: vec![],
            mode: None,
            register: None,
            line_num: 1,
            index: 0,
        })]
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("empty `PUT` body as deletion")),
        "{:?}",
        result.warnings
    );
}

// ── resolveBlockEdits ──

#[test]
fn resolve_block_edits_expands_like_equivalent_range() {
    let block_edits = edits("PUT 2*:\n+A\n+B");
    let resolved = resolve(&block_edits, "ignored", Some(STUB)).expect("resolves");
    let replace_edits = edits("PUT 2-3:\n+A\n+B");

    assert!(!has_kind(&resolved, |e| matches!(e, Edit::Block(_))));
    assert_eq!(normalize_edits(&resolved), normalize_edits(&replace_edits));
}

#[test]
fn resolve_block_edits_fast_path_returns_input_untouched() {
    let edits = edits("PUT 1-1:\n+X");
    let resolved = resolve_block_edits(
        &edits,
        "ignored",
        PATH,
        Some(STUB),
        ResolveBlockEditsOptions::default(),
    )
    .expect("resolves");
    assert_matches!(resolved, Cow::Borrowed(b) if ptr::eq(b, edits.as_slice()));
}

#[test]
fn resolve_block_edits_throws_when_no_resolver_wired() {
    let edits = edits("PUT 2*:\n+X");
    let err = resolve_err(&edits, "ignored", None);
    assert!(err.contains("not available here"), "{err}");
}

#[test]
fn resolve_block_edits_drops_unresolvable_in_drop_mode() {
    let edits = edits("PUT 2*:\n+X");
    let resolved = resolve_block_edits(
        &edits,
        "ignored",
        PATH,
        Some(NULL),
        ResolveBlockEditsOptions {
            on_unresolved: OnUnresolved::Drop,
            ..Default::default()
        },
    )
    .expect("resolves");
    assert_eq!(resolved.len(), 0);
}

#[test]
fn resolve_block_edits_throws_unresolved_when_resolver_returns_null() {
    let edits = edits("PUT 7*:\n+X");
    let err = resolve_err(&edits, "ignored", Some(NULL));
    assert!(
        err.contains("could not resolve a syntactic block beginning on line 7"),
        "{err}"
    );
}

#[test]
fn resolve_block_edits_unresolved_error_includes_context_preview() {
    let edits = edits("PUT 3*:\n+X");
    let text = "alpha\nbravo\ncharlie\ndelta\necho\nfoxtrot";
    let err = resolve_err(&edits, text, Some(NULL));
    assert!(
        err.contains("could not resolve a syntactic block beginning on line 3"),
        "{err}"
    );
    // ±2 lines of context around the anchor, anchor `*`-marked.
    assert!(err.contains(" 1:alpha"), "{err}");
    assert!(err.contains("*3:charlie"), "{err}");
    assert!(err.contains(" 5:echo"), "{err}");
    assert!(!err.contains("foxtrot"), "{err}");
}

#[test]
fn resolve_block_edits_suggests_next_opener_for_blank_anchor() {
    let text = "alpha\n\nfunction x() {\n  return 1;\n}";
    let resolver: &BlockResolver =
        &|r: &BlockResolverRequest<'_>| (r.line == 3).then_some(BlockSpan { start: 3, end: 5 });
    let edits = edits("PUT 2*:\n+function y() {}");
    let err = resolve_err(&edits, text, Some(resolver));
    assert!(
        err.contains(
            "Line 2 is blank; no syntactic block can begin there. The next multi-line block begins at line 3 and ends at line 5. Retry `PUT 3*:`."
        ),
        "{err}"
    );
}

#[test]
fn resolve_block_edits_suggests_statement_range_and_enclosing_block() {
    let text = "function x() {\n  run();\n}";
    let resolver: &BlockResolver = &|r: &BlockResolverRequest<'_>| match r.line {
        2 => Some(BlockSpan { start: 2, end: 2 }),
        1 => Some(BlockSpan { start: 1, end: 3 }),
        _ => None,
    };
    let edits = edits("PUT 2*:\n+  stop();");
    let err = resolve_err(&edits, text, Some(resolver));
    assert!(
        err.contains(
            "For only this statement use `PUT 2:`. The nearest enclosing multi-line block begins at line 1 and ends at line 3; use `PUT 1*:` to target it."
        ),
        "{err}"
    );
}

#[test]
fn resolve_block_edits_omits_preview_when_anchor_out_of_range() {
    let edits = edits("PUT 9*:\n+X");
    let err = resolve_err(&edits, "only\ntwo", Some(NULL));
    assert!(
        err.contains("could not resolve a syntactic block beginning on line 9"),
        "{err}"
    );
    assert!(!err.contains("\n\n"), "{err}");
}

#[test]
fn resolve_block_edits_reports_resolved_span_for_replace_and_cut() {
    let mut seen: Vec<BlockResolution> = Vec::new();
    for diff in ["PUT 2*:\n+A\n+B", "CUT 5*"] {
        resolve_block_edits(
            &edits(diff),
            "ignored",
            PATH,
            Some(STUB),
            ResolveBlockEditsOptions {
                resolutions: Some(&mut seen),
                ..Default::default()
            },
        )
        .expect("resolves");
    }
    assert_eq!(
        seen,
        vec![
            BlockResolution {
                anchor_line: 2,
                start: 2,
                end: 3,
                op: BlockOp::Replace
            },
            BlockResolution {
                anchor_line: 5,
                start: 5,
                end: 6,
                op: BlockOp::Cut
            },
        ]
    );
}

#[test]
fn resolve_block_edits_no_resolution_for_dropped_block() {
    let mut seen: Vec<BlockResolution> = Vec::new();
    resolve_block_edits(
        &edits("PUT 2*:\n+X"),
        "ignored",
        PATH,
        Some(NULL),
        ResolveBlockEditsOptions {
            on_unresolved: OnUnresolved::Drop,
            resolutions: Some(&mut seen),
            ..Default::default()
        },
    )
    .expect("resolves");
    assert_eq!(seen.len(), 0);
}

#[test]
fn resolve_block_edits_rejects_put_resolving_to_single_line() {
    let edits = edits("PUT 2*:\n+X");
    let err = resolve_err(&edits, "a\nb\nc", Some(SINGLE));
    assert!(
        err.contains("For only this statement use `PUT 2:`."),
        "{err}"
    );
}

#[test]
fn resolve_block_edits_rejects_put_after_resolving_to_single_line() {
    let edits = edits("PUT >2*:\n+X");
    let err = resolve_err(&edits, "a\nb\nc", Some(SINGLE));
    assert!(err.contains("single-line block"), "{err}");
}

#[test]
fn resolve_block_edits_drops_single_line_resolution_on_lenient_path() {
    let edits = edits("PUT 2*:\n+X");
    let resolved = resolve_block_edits(
        &edits,
        "a\nb\nc",
        PATH,
        Some(SINGLE),
        ResolveBlockEditsOptions {
            on_unresolved: OnUnresolved::Drop,
            ..Default::default()
        },
    )
    .expect("resolves");
    assert_eq!(resolved.len(), 0);
}

// ── PatchSection.applyTo / applyPartialTo with block edits ──

#[test]
fn section_apply_to_resolves_block_like_equivalent_replace() {
    let block_section = section(&format!("[{PATH}#1A2B]\nPUT 2*:\n+  if (y || z) {{\n+  }}"));
    let replace_section = section(&format!(
        "[{PATH}#1A2B]\nPUT 2-3:\n+  if (y || z) {{\n+  }}"
    ));

    let block_result = block_section
        .apply_to(FN_TEXT, Some(STUB), None)
        .expect("block applies");
    let replace_result = replace_section
        .apply_to(FN_TEXT, None, None)
        .expect("replace applies");

    assert_eq!(
        block_result.text,
        "function x() {\n  if (y || z) {\n  }\n}\n"
    );
    assert_eq!(block_result.text, replace_result.text);
}

#[test]
fn section_apply_to_throws_without_resolver() {
    let section = section(&format!("[{PATH}#1A2B]\nPUT 2*:\n+X"));
    let err = section
        .apply_to(FN_TEXT, None, None)
        .expect_err("rejects")
        .to_string();
    assert!(err.contains("no block resolver configured"), "{err}");
}

#[test]
fn section_apply_partial_to_drops_unresolvable_block() {
    let section = section(&format!("[{PATH}#1A2B]\nPUT 2*:\n+X"));
    // No resolver → drop. The lone block edit vanishes, so the text is unchanged.
    let result = section
        .apply_partial_to(FN_TEXT, None, None)
        .expect("applies");
    assert_eq!(result.text, FN_TEXT);
}

// ── Patcher with a block resolver ──

#[test]
fn patcher_applies_block_edit_on_hash_match_path() {
    let fs = InMemoryFilesystem::new([(PATH, FN_TEXT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, FN_TEXT, None);
    let mut patcher = patcher(&fs, &snapshots, STUB);

    let result = patcher
        .apply(&patch(&format!(
            "[{PATH}#{tag}]\nPUT 2*:\n+  if (y || z) {{\n+  }}"
        )))
        .expect("applies");

    assert_eq!(result.sections[0].op, SectionOp::Update);
    assert_eq!(
        fs.get(PATH).as_deref(),
        Some("function x() {\n  if (y || z) {\n  }\n}\n")
    );
}

#[test]
fn patcher_surfaces_resolved_span_on_hash_match_path() {
    let fs = InMemoryFilesystem::new([(PATH, FN_TEXT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, FN_TEXT, None);
    let mut patcher = patcher(&fs, &snapshots, STUB);

    let result = patcher
        .apply(&patch(&format!(
            "[{PATH}#{tag}]\nPUT 2*:\n+  if (y || z) {{\n+  }}"
        )))
        .expect("applies");

    assert_eq!(
        result.sections[0].block_resolutions,
        vec![BlockResolution {
            anchor_line: 2,
            start: 2,
            end: 3,
            op: BlockOp::Replace
        }]
    );
}

#[test]
fn patcher_enriches_reversed_absolute_range_with_block_endpoint() {
    let source = (1..=255)
        .map(|i| format!("line {i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let fs = InMemoryFilesystem::new([(PATH, source.as_str())]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, &source, None);
    let resolver: &BlockResolver = &|r: &BlockResolverRequest<'_>| {
        (r.line == 195).then_some(BlockSpan {
            start: 195,
            end: 255,
        })
    };
    let mut patcher = patcher(&fs, &snapshots, resolver);

    let err = patcher
        .apply(&patch(&format!(
            "[{PATH}#{tag}]\nPUT 195-61:\n+replacement"
        )))
        .expect_err("rejects")
        .to_string();
    assert!(
        err.contains(
            "Invalid absolute range: start 195, end 61. The value after `.=` is an absolute source line, not a line count or replacement length. For one line use `PUT 195:`. For 61 lines starting at 195, use `PUT 195.=255:`. The syntactic block beginning at 195 ends at 255, so `PUT 195*:` is also valid."
        ),
        "{err}"
    );
    assert_eq!(fs.get(PATH).as_deref(), Some(source.as_str()));
}

#[test]
fn patcher_resolves_against_tagged_snapshot_and_recovers_onto_drift() {
    let snapshot_text = "line0\nline1\nline2\nline3\nline4\n";
    // The live file gained a trailing line after the read minted the tag.
    let live_text = "line0\nline1\nline2\nline3\nline4\nline5\n";
    let fs = InMemoryFilesystem::new([(PATH, live_text)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, snapshot_text, None);
    let mut patcher = patcher(&fs, &snapshots, STUB);

    let result = patcher
        .apply(&patch(&format!("[{PATH}#{tag}]\nPUT 2*:\n+NEW")))
        .expect("applies");

    let section = &result.sections[0];
    assert_eq!(section.op, SectionOp::Update);
    assert_eq!(
        fs.get(PATH).as_deref(),
        Some("line0\nNEW\nline3\nline4\nline5\n")
    );
    assert!(
        section.warnings.iter().any(|w| w.contains("Recovered")),
        "{:?}",
        section.warnings
    );
    // Drift routed the resolution through recovery, so the span is not surfaced.
    assert!(section.block_resolutions.is_empty());
}

#[test]
fn patcher_rejects_block_edit_with_unrecorded_tag() {
    let live_text = "line0\nline1\nline2\n";
    let fs = InMemoryFilesystem::new([(PATH, live_text)]);
    let snapshots = InMemorySnapshotStore::default();
    let live = compute_file_hash(live_text);
    let bogus = if live == "FFFF" { "0000" } else { "FFFF" };
    let mut patcher = patcher(&fs, &snapshots, STUB);

    let err = patcher
        .apply(&patch(&format!("[{PATH}#{bogus}]\nPUT 2*:\n+NEW")))
        .expect_err("rejects");
    assert_matches!(err, HashlineError::Mismatch(_));
    assert_eq!(fs.get(PATH).as_deref(), Some(live_text));
}

#[test]
fn patcher_throws_block_unresolved_when_resolver_returns_null() {
    let fs = InMemoryFilesystem::new([(PATH, FN_TEXT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, FN_TEXT, None);
    let mut patcher = patcher(&fs, &snapshots, NULL);

    let err = patcher
        .apply(&patch(&format!("[{PATH}#{tag}]\nPUT 2*:\n+X")))
        .expect_err("rejects")
        .to_string();
    assert!(err.contains("could not resolve a syntactic block"), "{err}");
    assert_eq!(fs.get(PATH).as_deref(), Some(FN_TEXT));
}

// ── CUT N* ──

#[test]
fn cut_block_parses_into_cut_block_edit() {
    let edits = edits("CUT 2*");
    let edit = expect_block(&edits);
    assert_eq!(edit.anchor.line, 2);
    assert!(edit.payloads.is_empty());
    assert_eq!(edit.mode, Some(BlockMode::Cut));
}

#[test]
fn cut_block_rejects_body_rows() {
    let err = parse_patch("CUT 2*\n+X").expect_err("rejects").to_string();
    assert!(
        err.contains("`CUT` deletes (and captures) the named lines"),
        "{err}"
    );
}

#[test]
fn cut_block_resolve_expands_into_capture_and_deletes() {
    let resolved = resolve(&edits("CUT 2*"), "ignored", Some(STUB)).expect("resolves");

    assert_eq!(kinds(&resolved), vec!["cut", "delete", "delete"]);
    let deleted: Vec<usize> = resolved
        .iter()
        .filter_map(|e| match e {
            Edit::Delete(d) => Some(d.anchor.line),
            _ => None,
        })
        .collect();
    assert_eq!(deleted, vec![2, 3]);
}

#[test]
fn cut_block_apply_to_deletes_resolved_span() {
    let section = section(&format!("[{PATH}#1A2B]\nCUT 2*"));
    // stub span [2,3] → drop "  if (y) {" and "  }".
    let result = section
        .apply_to(FN_TEXT, Some(STUB), None)
        .expect("applies");
    assert_eq!(result.text, "function x() {\n}\n");
}

#[test]
fn cut_block_apply_partial_to_drops_unresolvable() {
    let section = section(&format!("[{PATH}#1A2B]\nCUT 2*"));
    let result = section
        .apply_partial_to(FN_TEXT, None, None)
        .expect("applies");
    assert_eq!(result.text, FN_TEXT);
}

#[test]
fn cut_block_patcher_applies_on_hash_match_path() {
    let fs = InMemoryFilesystem::new([(PATH, FN_TEXT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, FN_TEXT, None);
    let mut patcher = patcher(&fs, &snapshots, STUB);

    let result = patcher
        .apply(&patch(&format!("[{PATH}#{tag}]\nCUT 2*")))
        .expect("applies");

    assert_eq!(result.sections[0].op, SectionOp::Update);
    assert_eq!(fs.get(PATH).as_deref(), Some("function x() {\n}\n"));
}

// ── PUT >N*: ──

#[test]
fn put_after_block_parses_into_insert_mode_block_edit() {
    let edits = edits("PUT >2*:\n+A\n+B");
    let edit = expect_block(&edits);
    assert_eq!(edit.anchor.line, 2);
    assert_eq!(edit.payloads, vec!["A".to_owned(), "B".to_owned()]);
    assert_eq!(edit.mode, Some(BlockMode::InsertAfter));
}

#[test]
fn put_after_block_still_parses_literal_after_anchor() {
    let edits = edits("PUT >2:\n+A");
    assert!(!has_kind(&edits, |e| matches!(e, Edit::Block(_))));
}

#[test]
fn put_after_block_rejects_hunk_without_body_row() {
    let err = parse_patch("PUT >2*:").expect_err("rejects").to_string();
    assert!(err.contains("promises body rows"), "{err}");
}

#[test]
fn put_after_block_resolve_expands_to_insert_after_end() {
    let block_edits = edits("PUT >2*:\n+A\n+B");
    // stub span [2,3] → after_anchor inserts at line 3.
    let resolved = resolve(&block_edits, "ignored", Some(STUB)).expect("resolves");
    let insert_edits = edits("PUT >3:\n+A\n+B");

    assert!(!has_kind(&resolved, |e| matches!(e, Edit::Block(_))));
    assert_eq!(normalize_edits(&resolved), normalize_edits(&insert_edits));
}

#[test]
fn put_after_block_reports_resolution_with_insert_after_op() {
    let mut seen: Vec<BlockResolution> = Vec::new();
    resolve_block_edits(
        &edits("PUT >2*:\n+A"),
        "ignored",
        PATH,
        Some(STUB),
        ResolveBlockEditsOptions {
            resolutions: Some(&mut seen),
            ..Default::default()
        },
    )
    .expect("resolves");
    assert_eq!(
        seen,
        vec![BlockResolution {
            anchor_line: 2,
            start: 2,
            end: 3,
            op: BlockOp::InsertAfter
        }]
    );
}

#[test]
fn put_after_block_lowers_unresolvable_anchor_with_warning() {
    let edits = edits("PUT >7*:\n+X");
    let mut warnings: Vec<String> = Vec::new();

    let resolved = resolve_block_edits(
        &edits,
        "ignored",
        PATH,
        Some(NULL),
        ResolveBlockEditsOptions {
            warnings: Some(&mut warnings),
            ..Default::default()
        },
    )
    .expect("resolves");

    assert_eq!(
        normalize_edits(&resolved),
        normalize_edits(&self::edits("PUT >7:\n+X"))
    );
    assert_eq!(warnings.len(), 1);
    assert!(
        warnings[0].contains("applied as plain `PUT >7:`"),
        "{}",
        warnings[0]
    );
}

#[test]
fn put_after_block_lowers_even_without_resolver() {
    let edits = edits("PUT >2*:\n+X");
    let mut warnings: Vec<String> = Vec::new();

    let resolved = resolve_block_edits(
        &edits,
        "ignored",
        PATH,
        None,
        ResolveBlockEditsOptions {
            warnings: Some(&mut warnings),
            ..Default::default()
        },
    )
    .expect("resolves");

    assert_eq!(
        normalize_edits(&resolved),
        normalize_edits(&self::edits("PUT >2:\n+X"))
    );
    assert_eq!(warnings.len(), 1);
}

#[test]
fn put_after_block_lowers_closing_delimiter_anchor_with_warning() {
    let section = section(&format!("[{PATH}#1A2B]\nPUT >3*:\n+  done();"));
    let resolver: &BlockResolver =
        &|r: &BlockResolverRequest<'_>| (r.line == 2).then_some(BlockSpan { start: 2, end: 3 });

    let result = section
        .apply_to(FN_TEXT, Some(resolver), None)
        .expect("applies");

    // line 3 is `  }` — no block begins there, but it ends one; the body lands after it.
    assert_eq!(
        result.text,
        "function x() {\n  if (y) {\n  }\n  done();\n}\n"
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("applied as plain `PUT >3:`")),
        "{:?}",
        result.warnings
    );
}

#[test]
fn put_after_block_lowers_unresolvable_blank_line_anchor() {
    let blank_anchored = section("[notes.md#1A2B]\nPUT >2*:\n+- new entry");

    let result = blank_anchored
        .apply_to("### Changed\n\n- old entry\n", Some(NULL), None)
        .expect("applies");

    assert_eq!(result.text, "### Changed\n\n- new entry\n- old entry\n");
    let re = Regex::new(r"could not resolve a syntactic block.*applied as plain `PUT >2:`")
        .expect("valid regex");
    assert!(
        result.warnings.iter().any(|w| re.is_match(w)),
        "{:?}",
        result.warnings
    );
}

#[test]
fn put_after_block_patcher_surfaces_closer_lowering_warning() {
    let fs = InMemoryFilesystem::new([(PATH, FN_TEXT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, FN_TEXT, None);
    let resolver: &BlockResolver =
        &|r: &BlockResolverRequest<'_>| (r.line == 2).then_some(BlockSpan { start: 2, end: 3 });
    let mut patcher = patcher(&fs, &snapshots, resolver);

    let result = patcher
        .apply(&patch(&format!("[{PATH}#{tag}]\nPUT >3*:\n+  done();")))
        .expect("applies");

    assert_eq!(
        fs.get(PATH).as_deref(),
        Some("function x() {\n  if (y) {\n  }\n  done();\n}\n")
    );
    assert!(
        result.sections[0]
            .warnings
            .iter()
            .any(|w| w.contains("applied as plain `PUT >3:`")),
        "{:?}",
        result.sections[0].warnings
    );
}

#[test]
fn put_after_block_apply_to_inserts_after_resolved_last_line() {
    let section = section(&format!("[{PATH}#1A2B]\nPUT >2*:\n+  done();"));
    // stub span [2,3] → body lands after "  }" (line 3), before the final "}".
    let result = section
        .apply_to(FN_TEXT, Some(STUB), None)
        .expect("applies");
    assert_eq!(
        result.text,
        "function x() {\n  if (y) {\n  }\n  done();\n}\n"
    );
}

#[test]
fn put_after_block_patcher_applies_and_surfaces_resolution() {
    let fs = InMemoryFilesystem::new([(PATH, FN_TEXT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, FN_TEXT, None);
    let mut patcher = patcher(&fs, &snapshots, STUB);

    let result = patcher
        .apply(&patch(&format!("[{PATH}#{tag}]\nPUT >2*:\n+  done();")))
        .expect("applies");

    assert_eq!(result.sections[0].op, SectionOp::Update);
    assert_eq!(
        fs.get(PATH).as_deref(),
        Some("function x() {\n  if (y) {\n  }\n  done();\n}\n")
    );
    assert_eq!(
        result.sections[0].block_resolutions,
        vec![BlockResolution {
            anchor_line: 2,
            start: 2,
            end: 3,
            op: BlockOp::InsertAfter
        }]
    );
}
