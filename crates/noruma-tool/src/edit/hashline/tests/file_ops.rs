//! Port of omp hashline `file_ops` tests.

use std::collections::BTreeSet;

use regex::Regex;

use crate::edit::hashline::format::compute_file_hash;
use crate::edit::hashline::fs::InMemoryFilesystem;
use crate::edit::hashline::input::Patch;
use crate::edit::hashline::parser::parse_patch;
use crate::edit::hashline::patcher::{Patcher, PatcherOptions, SectionOp};
use crate::edit::hashline::snapshots::InMemorySnapshotStore;
use crate::edit::hashline::types::{FileOp, SplitOptions};

const PATH: &str = "src/old.ts";
const DEST: &str = "src/new.ts";
const CONTENT: &str = "one\ntwo\nthree\n";

fn parse(input: &str) -> Patch {
    Patch::parse(input, &SplitOptions::default()).expect("patch parses")
}

fn patcher<'a>(fs: &'a InMemoryFilesystem, snapshots: &'a InMemorySnapshotStore) -> Patcher<'a> {
    Patcher::new(PatcherOptions {
        fs,
        snapshots,
        block_resolver: None,
        enforce_seen_lines: true,
        clipboard: None,
    })
}

#[test]
fn parses_rem_and_rejects_line_ops_in_same_section() {
    assert_eq!(
        parse_patch("REM").expect("REM parses").file_op,
        Some(FileOp::Rem)
    );
    let err = parse_patch("PUT 1-1:\n+one\nREM").expect_err("REM with line ops is rejected");
    assert!(
        Regex::new("REM.*line ops")
            .expect("valid regex")
            .is_match(&err.to_string()),
        "{err}"
    );
}

#[test]
fn parses_mv_with_normalized_destination_path() {
    let section = Patch::parse_single(
        &format!("[{PATH}#AB12]\nMV {DEST}"),
        &SplitOptions::default(),
    )
    .expect("section parses");
    assert_eq!(
        section.file_op().expect("section parses"),
        Some(FileOp::Move {
            dest: DEST.to_owned()
        })
    );
}

#[test]
fn deletes_tagged_file_with_rem() {
    let fs = InMemoryFilesystem::new([(PATH, CONTENT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, CONTENT, None);
    let mut patcher = patcher(&fs, &snapshots);

    let result = patcher
        .apply(&parse(&format!("[{PATH}#{tag}]\nREM")))
        .expect("REM applies");

    assert_eq!(result.sections[0].op, SectionOp::Delete);
    assert!(fs.get(PATH).is_none());
    assert!(snapshots.by_hash(PATH, &tag).is_none());
}

#[test]
fn moves_file_without_content_edits() {
    let fs = InMemoryFilesystem::new([(PATH, CONTENT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, CONTENT, Some(&mut [1usize, 2].into_iter()));
    let mut patcher = patcher(&fs, &snapshots);

    let result = patcher
        .apply(&parse(&format!("[{PATH}#{tag}]\nMV {DEST}")))
        .expect("MV applies");

    assert_eq!(result.sections[0].op, SectionOp::Update);
    assert_eq!(result.sections[0].move_dest.as_deref(), Some(DEST));
    assert!(fs.get(PATH).is_none());
    assert_eq!(fs.get(DEST).as_deref(), Some(CONTENT));
    let moved = snapshots.by_hash(DEST, &tag).expect("snapshot relocated");
    assert_eq!(moved.text, CONTENT);
    assert_eq!(moved.seen_lines, Some(BTreeSet::from([1, 2])));
    assert!(snapshots.by_hash(PATH, &tag).is_none());
}

#[test]
fn applies_line_edits_then_moves_updated_content() {
    let fs = InMemoryFilesystem::new([(PATH, CONTENT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, CONTENT, None);
    let mut patcher = patcher(&fs, &snapshots);

    let result = patcher
        .apply(&parse(&format!(
            "[{PATH}#{tag}]\nPUT 2-2:\n+TWO\nMV {DEST}"
        )))
        .expect("edit + MV applies");

    let section = &result.sections[0];
    assert_eq!(section.move_dest.as_deref(), Some(DEST));
    assert!(fs.get(PATH).is_none());
    assert_eq!(fs.get(DEST).as_deref(), Some("one\nTWO\nthree\n"));
    assert_eq!(section.file_hash, compute_file_hash("one\nTWO\nthree\n"));
    assert_eq!(
        snapshots.head(DEST).map(|s| s.hash).as_ref(),
        Some(&section.file_hash)
    );
}
