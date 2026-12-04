//! Port of omp hashline `core_contracts` tests.

use std::collections::HashSet;

use regex::Regex;

use crate::edit::hashline::apply::{ApplyEditsOptions, apply_edits};
use crate::edit::hashline::format::format_hashline_header;
use crate::edit::hashline::fs::{Filesystem, InMemoryFilesystem, WriteResult};
use crate::edit::hashline::input::{Patch, PatchSection};
use crate::edit::hashline::normalize::detect_line_ending;
use crate::edit::hashline::parser::parse_patch;
use crate::edit::hashline::patcher::{Patcher, PatcherOptions};
use crate::edit::hashline::recovery::{Recovery, RecoveryArgs, RecoveryResult};
use crate::edit::hashline::snapshots::InMemorySnapshotStore;
use crate::edit::hashline::types::{Edit, FileOp, HashlineError, HlResult, SplitOptions};

fn repl(text: &str) -> String {
    format!("+{text}")
}

fn tag(line: usize) -> String {
    line.to_string()
}

fn same_line_range(anchor: &str) -> String {
    format!("PUT {anchor}:")
}

fn apply_diff(content: &str, diff: &str) -> String {
    let edits = parse_patch(diff).expect("diff parses").edits;
    apply_edits(content, &edits, ApplyEditsOptions::default())
        .expect("edits apply")
        .text
}

fn is_match(re: &str, text: &str) -> bool {
    Regex::new(re).expect("valid regex").is_match(text)
}

#[derive(Debug, PartialEq, Eq)]
struct SectionView {
    path: String,
    file_hash: Option<String>,
    diff: String,
}

fn view(path: &str, file_hash: Option<&str>, diff: &str) -> SectionView {
    SectionView {
        path: path.to_owned(),
        file_hash: file_hash.map(str::to_owned),
        diff: diff.to_owned(),
    }
}

fn to_section_view(section: &PatchSection) -> SectionView {
    SectionView {
        path: section.path.clone(),
        file_hash: section.file_hash.clone(),
        diff: section.diff.clone(),
    }
}

fn split_hashline_input(input: &str, options: &SplitOptions) -> HlResult<SectionView> {
    Patch::parse_single(input, options).map(|s| to_section_view(&s))
}

fn split_hashline_inputs(input: &str, options: &SplitOptions) -> HlResult<Vec<SectionView>> {
    Patch::parse(input, options).map(|p| p.sections.iter().map(to_section_view).collect())
}

fn try_recover_hashline(
    cache: &InMemorySnapshotStore,
    path: &str,
    current_text: &str,
    tag: &str,
    edits: &[Edit],
) -> Option<RecoveryResult> {
    Recovery::new(cache).try_recover(RecoveryArgs {
        path,
        current_text,
        file_hash: tag,
        edits,
        clipboard: None,
    })
}

/// `InMemoryFilesystem` whose `preflight_write` rejects the blocked paths.
struct BlockingFilesystem {
    inner: InMemoryFilesystem,
    blocked: HashSet<String>,
}

impl BlockingFilesystem {
    fn new(initial: &[(&str, &str)], blocked: &[&str]) -> Self {
        BlockingFilesystem {
            inner: InMemoryFilesystem::new(initial.iter().copied()),
            blocked: blocked.iter().map(|p| (*p).to_owned()).collect(),
        }
    }
}

impl Filesystem for BlockingFilesystem {
    fn read_text(&self, path: &str) -> HlResult<String> {
        self.inner.read_text(path)
    }

    fn preflight_write(&self, path: &str, _file_op: Option<&FileOp>) -> HlResult<()> {
        if self.blocked.contains(path) {
            return Err(HashlineError::msg(format!("blocked write: {path}")));
        }
        Ok(())
    }

    fn write_text(&self, path: &str, content: &str) -> HlResult<WriteResult> {
        self.inner.write_text(path, content)
    }

    fn delete(&self, path: &str) -> HlResult<()> {
        self.inner.delete(path)
    }

    fn move_to(&self, from: &str, to: &str, content: Option<&str>) -> HlResult<()> {
        self.inner.move_to(from, to, content)
    }

    fn exists(&self, path: &str) -> HlResult<bool> {
        self.inner.exists(path)
    }
}

const CONTENT: &str = "aaa\nbbb\nccc";

// describe("hashline normalization")

#[test]
fn normalization_preserves_first_newline_style_for_mixed_endings() {
    assert_eq!(detect_line_ending("a\r\nb\nc"), "\r\n");
    assert_eq!(detect_line_ending("a\nb\r\nc"), "\n");
}

// describe("hashline parser — range-anchor contracts")

#[test]
fn range_anchor_keeps_parsed_sections_reusable_across_snapshots() {
    let input = [
        "[a.ts]".to_owned(),
        format!("PUT >{}:", tag(2)),
        repl("tail"),
    ]
    .join("\n");
    let section = Patch::parse_single(&input, &SplitOptions::default()).expect("section parses");

    assert_eq!(
        section
            .apply_to("aaa\nbbb", None, None)
            .expect("applies")
            .text,
        "aaa\nbbb\ntail"
    );
    assert_eq!(
        section
            .apply_to("aaa\nbbb\nccc", None, None)
            .expect("applies")
            .text,
        "aaa\nbbb\ntail\nccc"
    );
}

#[test]
fn range_anchor_applies_canonical_put_cut_operations() {
    let diff = [
        format!("PUT <{}:", tag(2)),
        repl("before b"),
        format!("PUT >{}:", tag(2)),
        repl("after b"),
        "PUT <1:".to_owned(),
        repl("top"),
        "PUT >$:".to_owned(),
        repl("tail"),
    ]
    .join("\n");
    assert_eq!(
        apply_diff(CONTENT, &diff),
        "top\naaa\nbefore b\nbbb\nafter b\nccc\ntail"
    );
    assert_eq!(apply_diff(CONTENT, &format!("CUT {}", tag(2))), "aaa\nccc");
    assert_eq!(
        apply_diff(CONTENT, &format!("CUT {}-{}", tag(2), tag(3))),
        "aaa"
    );
    assert_eq!(
        apply_diff(
            CONTENT,
            &format!("{}\n{}", same_line_range(&tag(2)), repl("BBB"))
        ),
        "aaa\nBBB\nccc"
    );
}

#[test]
fn range_anchor_inserts_after_final_line() {
    assert_eq!(
        apply_diff(CONTENT, &format!("PUT >{}:\n{}", tag(3), repl("tail"))),
        "aaa\nbbb\nccc\ntail"
    );
}

#[test]
fn range_anchor_preserves_whitespace_and_sigil_leading_payload() {
    let payload = "\tconst streamKeepaliveMs = opts.streamKeepaliveMs;";
    assert_eq!(
        apply_diff(CONTENT, &format!("PUT >{}:\n{}", tag(2), repl(payload))),
        format!("aaa\nbbb\n{payload}\nccc")
    );
    assert_eq!(
        apply_diff(
            CONTENT,
            &format!(
                "{}\n{}\n{}\n{}",
                same_line_range(&tag(2)),
                repl("|literal"),
                repl("^literal"),
                repl("↓literal")
            )
        ),
        "aaa\n|literal\n^literal\n↓literal\nccc"
    );
}

#[test]
fn range_anchor_strips_read_output_prefixes_only_inside_pasted_bare_rows() {
    let diff = format!(
        "PUT {}-{}:\n{}\n{}:line two",
        tag(2),
        tag(4),
        repl("line one"),
        tag(3)
    );
    let out = parse_patch(&diff).expect("diff parses");
    assert_eq!(
        apply_edits(
            "aaa\nbbb\nccc\nddd\neee",
            &out.edits,
            ApplyEditsOptions::default()
        )
        .expect("edits apply")
        .text,
        "aaa\nline one\nline two\neee"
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
fn range_anchor_rejects_overlapping_replacement_ranges() {
    let diff = format!(
        "PUT {}-{}:\n{}\nPUT {}-{}:\n{}",
        tag(2),
        tag(4),
        repl("NEW1"),
        tag(3),
        tag(5),
        repl("NEW2")
    );
    let err = parse_patch(&diff).expect_err("overlap rejects");
    assert!(
        is_match(
            "anchor line 3 is already targeted by another hunk on line 1",
            &err.to_string()
        ),
        "{err}"
    );
}

#[test]
fn range_anchor_rejects_obsolete_line_hash_anchors() {
    let err = parse_patch(&format!("2ab:\n{}", repl("BBB"))).expect_err("line-hash anchor rejects");
    assert!(
        is_match("payload line has no preceding", &err.to_string()),
        "{err}"
    );
    assert_eq!(
        apply_diff(
            CONTENT,
            &format!("{}\n{}", same_line_range(&tag(2)), repl("BBB"))
        ),
        "aaa\nBBB\nccc"
    );
}

// describe("hashline input splitter")

#[test]
fn splitter_extracts_path_tag_and_diff_from_bracket_headers() {
    let input = [
        "[src/foo.ts#1A2B]".to_owned(),
        same_line_range(&tag(2)),
        repl("BBB"),
    ]
    .join("\n");
    assert_eq!(
        split_hashline_input(&input, &SplitOptions::default()).expect("splits"),
        view(
            "src/foo.ts",
            Some("1A2B"),
            &format!("{}\n{}", same_line_range(&tag(2)), repl("BBB"))
        )
    );
}

#[test]
fn splitter_normalizes_leading_blanks_cwd_paths_and_fallback_paths() {
    assert_eq!(
        split_hashline_input(
            &format!("\n[foo.ts]\nPUT <1:\n{}", repl("x")),
            &SplitOptions::default()
        )
        .expect("splits"),
        view("foo.ts", None, &format!("PUT <1:\n{}", repl("x")))
    );

    let cwd = std::env::current_dir()
        .expect("cwd")
        .to_string_lossy()
        .into_owned();
    let absolute = format!("{cwd}/src/foo.ts");
    assert_eq!(
        split_hashline_input(
            &format!("[{absolute}]\nPUT <1:\n{}", repl("x")),
            &SplitOptions {
                cwd: Some(cwd.clone()),
                path: None
            }
        )
        .expect("splits")
        .path,
        "src/foo.ts"
    );
    let with_path = SplitOptions {
        cwd: None,
        path: Some("a.ts".to_owned()),
    };
    assert_eq!(
        split_hashline_input(&format!("PUT <1:\n{}", repl("x")), &with_path).expect("splits"),
        view("a.ts", None, &format!("PUT <1:\n{}", repl("x")))
    );
    let err = split_hashline_input("plain text", &with_path).expect_err("plain text rejects");
    assert!(is_match("must begin with", &err.to_string()), "{err}");
}

#[test]
fn splitter_splits_sections_and_drops_trailing_header_without_ops() {
    let input = [
        "[a.ts]".to_owned(),
        "PUT <1:".to_owned(),
        repl("a"),
        "[b.ts]".to_owned(),
        "PUT >$:".to_owned(),
        repl("b"),
    ]
    .join("\n");
    assert_eq!(
        split_hashline_inputs(&input, &SplitOptions::default()).expect("splits"),
        vec![
            view("a.ts", None, &format!("PUT <1:\n{}", repl("a"))),
            view("b.ts", None, &format!("PUT >$:\n{}", repl("b"))),
        ]
    );
    let trailing = [
        "[a.ts]".to_owned(),
        "PUT <1:".to_owned(),
        repl("a"),
        "[b.ts]".to_owned(),
    ]
    .join("\n");
    assert_eq!(
        split_hashline_inputs(&trailing, &SplitOptions::default()).expect("splits"),
        vec![view("a.ts", None, &format!("PUT <1:\n{}", repl("a")))]
    );
}

#[test]
fn splitter_rejects_unified_diff_hunk_header_on_first_line() {
    let input = [
        "@@ -1,3 +1,3 @@".to_owned(),
        "PUT <1:".to_owned(),
        repl("x"),
    ]
    .join("\n");
    let err =
        split_hashline_inputs(&input, &SplitOptions::default()).expect_err("hunk header rejects");
    assert!(
        is_match("unified-diff hunk header", &err.to_string()),
        "{err}"
    );
}

// describe("Patcher preflight")

#[test]
fn patcher_preflights_write_policy_for_every_section_before_committing() {
    let fixture = BlockingFilesystem::new(&[("a.ts", "aaa\n"), ("b.ts", "bbb\n")], &["b.ts"]);
    let snapshots = InMemorySnapshotStore::default();
    let a_tag = snapshots.record("a.ts", "aaa\n", None);
    let b_tag = snapshots.record("b.ts", "bbb\n", None);
    let input = [
        format_hashline_header("a.ts", &a_tag),
        same_line_range(&tag(1)),
        repl("AAA"),
        format_hashline_header("b.ts", &b_tag),
        same_line_range(&tag(1)),
        repl("BBB"),
    ]
    .join("\n");

    let patch = Patch::parse(&input, &SplitOptions::default()).expect("patch parses");
    let err = Patcher::new(PatcherOptions {
        fs: &fixture,
        snapshots: &snapshots,
        block_resolver: None,
        enforce_seen_lines: true,
        clipboard: None,
    })
    .apply(&patch)
    .expect_err("expected blocked write");
    assert!(is_match(r"blocked write: b\.ts", &err.to_string()), "{err}");
    assert_eq!(fixture.inner.get("a.ts").as_deref(), Some("aaa\n"));
    assert_eq!(fixture.inner.get("b.ts").as_deref(), Some("bbb\n"));
}

// describe("Recovery")

#[test]
fn recovery_returns_none_when_neither_patch_recovery_nor_replay_lands() {
    let cache = InMemorySnapshotStore::default();
    let file_path = "/tmp/__hashline-recovery-applypatch__.ts";
    let snapshot_text = "alpha\nbeta\ngamma\ndelta\nepsilon";
    let snapshot_tag = cache.record(file_path, snapshot_text, None);

    let edits = parse_patch(&format!(
        "{}\n{}",
        same_line_range(&tag(2)),
        repl("BETA-MODEL")
    ))
    .expect("diff parses")
    .edits;
    let recovered = try_recover_hashline(
        &cache,
        file_path,
        "totally\nunrelated\ncontent\nhere\nnow\n",
        &snapshot_tag,
        &edits,
    );
    assert_eq!(recovered, None);
}

#[test]
fn recovery_recovers_from_older_in_session_snapshot_after_file_advanced() {
    let cache = InMemorySnapshotStore::default();
    let file_path = "/tmp/__hashline-cache-ring-recovery__.ts";
    let v0_text = "L1\nL2\nL3\nL4\nL5\nL6\nL7\nL8\nL9\nL10\n";
    let v1_text = "L1\nL2-EDITED\nL3\nL4\nL5\nL6\nL7\nL8\nL9\nL10\n";
    let current_text = "L1\nL2-EDITED\nL3\nL4\nL5\nL6\nL7\nL8\nL9\nL10\nTRAILER\n";

    let v0_tag = cache.record(file_path, v0_text, None);
    cache.record(file_path, v1_text, None);
    let edits = parse_patch(&format!("PUT 10-10:\n{}", repl("L10-EDITED")))
        .expect("diff parses")
        .edits;
    let recovered = try_recover_hashline(&cache, file_path, current_text, &v0_tag, &edits)
        .expect("recovery lands");
    assert!(recovered.text.contains("L10-EDITED"), "{}", recovered.text);
}

// describe("hashline abort sentinel")

const SENTINEL: &str = "*** Abort";

#[test]
fn abort_sentinel_terminates_parsing_without_warning() {
    let diff = [
        format!("PUT >{}:", tag(1)),
        repl("HELLO"),
        SENTINEL.to_owned(),
        format!("PUT >{}:", tag(99)),
        repl("never"),
    ]
    .join("\n");
    let out = parse_patch(&diff).expect("diff parses");
    assert_eq!(out.edits.len(), 1);
    assert!(
        matches!(&out.edits[0], Edit::Insert(e) if e.text == "HELLO"),
        "{:?}",
        out.edits[0]
    );
    assert_eq!(out.warnings, Vec::<String>::new());
}

#[test]
fn abort_sentinel_stops_input_splitter_before_later_sections() {
    let input = [
        "[a.ts]".to_owned(),
        format!("PUT >{}:", tag(1)),
        repl("a-payload"),
        SENTINEL.to_owned(),
        "[b.ts]".to_owned(),
        format!("PUT >{}:", tag(1)),
        repl("never"),
    ]
    .join("\n");
    let sections = split_hashline_inputs(&input, &SplitOptions::default()).expect("splits");
    assert_eq!(sections.len(), 1);
    assert_eq!(sections[0].path, "a.ts");
    assert!(!sections[0].diff.contains("never"), "{}", sections[0].diff);
}

// describe("hashline parser — cut and blank payload semantics")

fn diff_of(input: &str) -> String {
    split_hashline_input(input, &SplitOptions::default())
        .expect("splits")
        .diff
}

#[test]
fn cut_semantics_applies_inline_cut_operations() {
    assert_eq!(
        apply_diff("line1\nline2\nline3\n", &diff_of("[a.ts]\nCUT 2\n")),
        "line1\nline3\n"
    );
    assert_eq!(
        apply_diff(
            "line1\nline2\nline3\nline4\n",
            &diff_of("[a.ts]\nCUT 2-3\n")
        ),
        "line1\nline4\n"
    );
}

#[test]
fn cut_semantics_treats_old_inline_replacement_syntax_as_orphan_body() {
    let diff = diff_of("[a.ts]\n2.=2=replacement\n");
    let err = parse_patch(&diff).expect_err("orphan body rejects");
    assert!(
        is_match(
            "payload line has no preceding hunk header",
            &err.to_string()
        ),
        "{err}"
    );
}

#[test]
fn cut_semantics_preserves_explicit_blank_replacement_rows() {
    let text = "a\nb\nc\nd\ne\n";
    let ops = format!(
        "[a.ts]\nPUT 2-2:\n{}\n{}\nPUT 4-4:\n{}\n",
        repl(""),
        repl(""),
        repl("D")
    );
    assert_eq!(apply_diff(text, &diff_of(&ops)), "a\n\n\nc\nD\ne\n");

    let embedded = format!(
        "[a.ts]\nPUT 2-2:\n{}\n{}\n{}\n",
        repl("first"),
        repl(""),
        repl("second")
    );
    assert_eq!(
        apply_diff("a\nb\nc\n", &diff_of(&embedded)),
        "a\nfirst\n\nsecond\nc\n"
    );
}
