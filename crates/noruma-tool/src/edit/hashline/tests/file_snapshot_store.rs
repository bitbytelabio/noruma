//! Port of omp coding-agent `test/edit/file-snapshot-store.test.ts`.
//!
//! omp's `canonicalSnapshotKey` maps onto noruma's `snap_key`; the session store is the
//! hashline package's `InMemorySnapshotStore`.
//!
//! Skipped (no noruma counterpart):
//! - `canonicalSnapshotKey › collapses symlink-equivalent forms (macOS /tmp ↔ /private/tmp)
//!   onto one key`, `› falls back to parent realpath + basename for non-existent paths`,
//!   `› returns the input unchanged when nothing in the chain exists`: noruma's `snap_key` is
//!   the resolved path string with no realpath step, so there is no symlink collapsing or
//!   realpath fallback chain to test.
//! - `parseSeenLinesFromHashlineBody` (4 cases): omp-host parser of its Read/Grep hashline
//!   bodies; noruma's Read/Grep emit no hashline body and have no such parser.

use crate::edit::hashline::snapshots::InMemorySnapshotStore;
use crate::edit::test_support::TestDir;
use crate::edit::write::snap_key;

/// The `/tmp` ↔ `/private/tmp` spelling branch is not ported: it relies on the realpath
/// canonicalization noruma's `snap_key` does not perform.
#[test]
fn snapshot_store_records_and_looks_up_the_same_snapshot_by_its_key() {
    let dir = TestDir::new("snap-fuse");
    let file_path = dir.path("a.txt");
    dir.write("a.txt", "x\n");

    let store = InMemorySnapshotStore::default();
    let hash = store.record(&snap_key(&file_path), "x\n", None);

    // The hash MUST be retrievable via the key the patcher looks it up under.
    assert_eq!(
        store.by_hash(&snap_key(&file_path), &hash).map(|s| s.text),
        Some("x\n".to_owned())
    );
}
