//! Port of omp hashline `snapshots` tests.

use std::collections::BTreeSet;

use regex::Regex;

use crate::edit::hashline::format::compute_file_hash;
use crate::edit::hashline::snapshots::InMemorySnapshotStore;

const PATH: &str = "/tmp/__hashline-snapshots__.ts";
const OTHER: &str = "/tmp/__hashline-other__.ts";
const TAG_RE: &str = "^[0-9A-F]{4}$";
/// TS defaults: `maxPaths` 256, `maxVersionsPerPath` 4, `maxTotalBytes` 64 MiB.
const DEFAULT_MAX_PATHS: usize = 256;
const DEFAULT_MAX_VERSIONS_PER_PATH: usize = 4;
const DEFAULT_MAX_TOTAL_BYTES: usize = 64 * 1024 * 1024;

fn record_seen(store: &InMemorySnapshotStore, path: &str, text: &str, seen: &[usize]) -> String {
    store.record(path, text, Some(&mut seen.iter().copied()))
}

#[test]
fn derives_tag_from_whole_file_content() {
    let store = InMemorySnapshotStore::default();
    let text = "L1\nL2\nL3\n";
    let tag = store.record(PATH, text, None);
    assert!(
        Regex::new(TAG_RE).expect("valid regex").is_match(&tag),
        "{tag}"
    );
    assert_eq!(tag, compute_file_hash(text));
}

#[test]
fn fuses_repeated_reads_of_identical_content_onto_one_tag() {
    let store = InMemorySnapshotStore::default();
    let text = "alpha\nbeta\ngamma\n";
    let first = store.record(PATH, text, None);
    let second = store.record(PATH, text, None);
    assert_eq!(second, first);
    assert_eq!(store.head(PATH).map(|s| s.hash), Some(first.clone()));
    assert_eq!(
        store.by_hash(PATH, &first).map(|s| s.text).as_deref(),
        Some(text)
    );
}

#[test]
fn mints_new_tag_on_change_and_retains_prior_version() {
    let store = InMemorySnapshotStore::default();
    let v1 = "one\ntwo\n";
    let v2 = "one\ntwo\nthree\n";
    let tag1 = store.record(PATH, v1, None);
    let tag2 = store.record(PATH, v2, None);
    assert_ne!(tag2, tag1);
    assert_eq!(store.head(PATH).map(|s| s.hash), Some(tag2.clone()));
    assert_eq!(
        store.by_hash(PATH, &tag1).map(|s| s.text).as_deref(),
        Some(v1)
    );
    assert_eq!(
        store.by_hash(PATH, &tag2).map(|s| s.text).as_deref(),
        Some(v2)
    );
}

#[test]
fn promotes_reobserved_older_version_back_to_head() {
    let store = InMemorySnapshotStore::default();
    let v1 = "x\n";
    let v2 = "y\n";
    let tag1 = store.record(PATH, v1, None);
    store.record(PATH, v2, None);
    assert_eq!(store.record(PATH, v1, None), tag1);
    assert_eq!(store.head(PATH).map(|s| s.hash), Some(tag1));
}

#[test]
fn bounds_per_path_history_to_max_versions_per_path() {
    let store = InMemorySnapshotStore::new(DEFAULT_MAX_PATHS, 2, DEFAULT_MAX_TOTAL_BYTES);
    let tag_a = store.record(PATH, "A\n", None);
    let tag_b = store.record(PATH, "B\n", None);
    let tag_c = store.record(PATH, "C\n", None);
    assert_eq!(
        store.by_hash(PATH, &tag_c).map(|s| s.text).as_deref(),
        Some("C\n")
    );
    assert_eq!(
        store.by_hash(PATH, &tag_b).map(|s| s.text).as_deref(),
        Some("B\n")
    );
    assert!(store.by_hash(PATH, &tag_a).is_none());
}

#[test]
fn bounds_tracked_paths_to_max_paths() {
    let store =
        InMemorySnapshotStore::new(1, DEFAULT_MAX_VERSIONS_PER_PATH, DEFAULT_MAX_TOTAL_BYTES);
    let tag = store.record(PATH, "first\n", None);
    store.record(OTHER, "second\n", None);
    assert!(store.by_hash(PATH, &tag).is_none());
    assert!(store.head(PATH).is_none());
}

#[test]
fn keeps_early_tag_resolvable_across_wide_session_at_default_capacity() {
    let store = InMemorySnapshotStore::default();
    let tag = store.record(PATH, "first\n", None);
    for i in 0..100 {
        store.record(&format!("/w/other-{i}.ts"), &format!("content {i}\n"), None);
    }
    assert_eq!(
        store.by_hash(PATH, &tag).map(|s| s.text).as_deref(),
        Some("first\n")
    );
}

#[test]
fn rejects_cross_path_lookups() {
    let store = InMemorySnapshotStore::default();
    let tag = store.record(PATH, "shared\n", None);
    assert!(store.by_hash(OTHER, &tag).is_none());
}

#[test]
fn invalidate_drops_one_path_and_clear_drops_everything() {
    let store = InMemorySnapshotStore::default();
    let tag_a = store.record(PATH, "A\n", None);
    let tag_b = store.record(OTHER, "B\n", None);
    store.invalidate(PATH);
    assert!(store.by_hash(PATH, &tag_a).is_none());
    assert_eq!(
        store.by_hash(OTHER, &tag_b).map(|s| s.text).as_deref(),
        Some("B\n")
    );
    store.clear();
    assert!(store.by_hash(OTHER, &tag_b).is_none());
}

#[test]
fn relocate_moves_version_history_and_read_provenance() {
    let store = InMemorySnapshotStore::default();
    let dest = "/tmp/__hashline-dest__.ts";
    let tag = record_seen(&store, PATH, "A\n", &[1]);
    store.relocate(PATH, dest);
    assert!(store.by_hash(PATH, &tag).is_none());
    let moved = store.by_hash(dest, &tag).expect("relocated version");
    assert_eq!(moved.text, "A\n");
    assert_eq!(moved.seen_lines, Some(BTreeSet::from([1])));
    assert_eq!(store.head(dest).map(|s| s.hash), Some(tag));
}

#[test]
fn find_by_hash_returns_every_retained_version_across_paths() {
    let store = InMemorySnapshotStore::default();
    let text = "shared\n";
    let tag = store.record(PATH, text, None);
    store.record(OTHER, text, None);

    let matches = store.find_by_hash(&tag);
    let mut paths: Vec<&str> = matches.iter().map(|s| s.path.as_str()).collect();
    paths.sort_unstable();
    let mut expected = vec![OTHER, PATH];
    expected.sort_unstable();
    assert_eq!(paths, expected);
    assert!(matches.iter().all(|s| s.hash == tag), "{matches:?}");
    let absent = if tag == "0000" { "FFFF" } else { "0000" };
    assert!(store.find_by_hash(absent).is_empty());
}

// ---- hash collisions ----

/// Both hash to `1D84` under `compute_file_hash`.
pub(super) const COLLIDE_A: &str = "line one 263\nline two 4471\n";
pub(super) const COLLIDE_B: &str = "line one 410\nline two 6970\n";

#[test]
fn hash_collisions_keep_colliding_texts_as_separate_versions() {
    assert_eq!(compute_file_hash(COLLIDE_A), compute_file_hash(COLLIDE_B));

    let store = InMemorySnapshotStore::default();
    let tag_a = record_seen(&store, PATH, COLLIDE_A, &[1]);
    let tag_b = record_seen(&store, PATH, COLLIDE_B, &[2]);
    assert_eq!(tag_a, tag_b);

    let a = store.by_content(PATH, COLLIDE_A).expect("A retained");
    let b = store.by_content(PATH, COLLIDE_B).expect("B retained");
    assert_eq!(a.text, COLLIDE_A);
    assert_eq!(b.text, COLLIDE_B);
    assert_eq!(a.seen_lines, Some(BTreeSet::from([1])));
    assert_eq!(b.seen_lines, Some(BTreeSet::from([2])));
    assert_eq!(
        store.by_hash(PATH, &tag_a).map(|s| s.text).as_deref(),
        Some(COLLIDE_B)
    );
    assert_eq!(store.head(PATH).map(|s| s.text).as_deref(), Some(COLLIDE_B));
}

#[test]
fn hash_collisions_still_fuse_identical_reads_of_one_colliding_text() {
    let store = InMemorySnapshotStore::default();
    let first = record_seen(&store, PATH, COLLIDE_A, &[1]);
    let again = record_seen(&store, PATH, COLLIDE_A, &[2]);
    assert_eq!(again, first);
    assert_eq!(
        store.by_content(PATH, COLLIDE_A).and_then(|s| s.seen_lines),
        Some(BTreeSet::from([1, 2]))
    );
    assert!(store.by_content(PATH, COLLIDE_B).is_none());
}
