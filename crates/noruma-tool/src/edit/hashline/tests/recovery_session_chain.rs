//! Port of omp hashline `recovery_session_chain` tests.
//!
//! Pins the session-chain replay fast-path against an anchor-content corruption window:
//! replaying a stale-hash edit onto a line a prior in-session edit rewrote must refuse, while
//! unchanged anchors replay and anchors shifted by prior insertions/deletions remap.

use std::collections::HashMap;

use crate::edit::hashline::format::compute_file_hash;
use crate::edit::hashline::messages::{
    RECOVERY_LINE_REMAP_WARNING, RECOVERY_SESSION_CHAIN_WARNING,
};
use crate::edit::hashline::parser::parse_patch;
use crate::edit::hashline::recovery::{Recovery, RecoveryArgs, RecoveryResult};
use crate::edit::hashline::snapshots::InMemorySnapshotStore;
use crate::edit::hashline::types::Edit;

const PATH: &str = "/tmp/__hashline-recovery-session-chain__.ts";

fn lines(rows: &[&str]) -> String {
    format!("{}\n", rows.join("\n"))
}

fn edits(diff: &str) -> Vec<Edit> {
    parse_patch(diff).expect("patch parses").edits
}

fn recover(
    store: &InMemorySnapshotStore,
    current_text: &str,
    file_hash: &str,
    diff: &str,
) -> Option<RecoveryResult> {
    Recovery::new(store).try_recover(RecoveryArgs {
        path: PATH,
        current_text,
        file_hash,
        edits: &edits(diff),
        clipboard: None,
    })
}

struct Seeded {
    store: InMemorySnapshotStore,
    v1_text: String,
    h0: String,
}

fn seed_two_snapshots() -> Seeded {
    let store = InMemorySnapshotStore::default();
    let v0_lines = ["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "L10"];
    let mut v1_lines = v0_lines;
    v1_lines[4] = "L5-CHANGED";
    let v0_text = lines(&v0_lines);
    let v1_text = lines(&v1_lines);
    let h0 = store.record(PATH, &v0_text, None);
    store.record(PATH, &v1_text, None);
    Seeded { store, v1_text, h0 }
}

fn has_warning(result: &RecoveryResult, warning: &str) -> bool {
    result.warnings.iter().any(|w| w == warning)
}

// ---- Recovery — session-chain replay anchor-content gate ----

#[test]
fn session_chain_refuses_replay_when_anchor_line_content_diverges() {
    let Seeded { store, v1_text, h0 } = seed_two_snapshots();
    let recovered = recover(&store, &v1_text, &h0, "PUT 5-5:\n|L5-MODEL");
    assert_eq!(recovered, None);
}

#[test]
fn session_chain_replays_onto_current_when_anchor_content_unchanged() {
    let Seeded { store, v1_text, h0 } = seed_two_snapshots();
    let recovered = recover(&store, &v1_text, &h0, "PUT 3-3:\n|L3-MODEL").expect("recovers");
    assert!(recovered.text.contains("L3-MODEL"), "{}", recovered.text);
    assert!(recovered.text.contains("L5-CHANGED"), "{}", recovered.text);
    assert!(
        has_warning(&recovered, RECOVERY_SESSION_CHAIN_WARNING),
        "{:?}",
        recovered.warnings
    );
}

#[test]
fn session_chain_recovers_anchors_shifted_by_prior_insertion() {
    let store = InMemorySnapshotStore::default();
    let v0_text = lines(&["L1", "L2", "L3", "L4", "L5", "L6"]);
    let h0 = store.record(PATH, &v0_text, None);
    let v1_text = lines(&["L1", "L2", "INSERTED", "L3", "L4", "L5", "L6"]);
    store.record(PATH, &v1_text, None);

    let recovered = recover(&store, &v1_text, &h0, "PUT 5-5:\n+L5-MODEL").expect("recovers");
    assert_eq!(
        recovered.text,
        lines(&["L1", "L2", "INSERTED", "L3", "L4", "L5-MODEL", "L6"])
    );
    assert!(
        has_warning(&recovered, RECOVERY_LINE_REMAP_WARNING),
        "{:?}",
        recovered.warnings
    );
}

#[test]
fn session_chain_recovers_anchors_shifted_by_prior_deletion() {
    let store = InMemorySnapshotStore::default();
    let v0_text = lines(&["L1", "L2", "L3", "L4", "L5", "L6"]);
    let h0 = store.record(PATH, &v0_text, None);
    let v1_text = lines(&["L1", "L3", "L4", "L5", "L6"]);
    store.record(PATH, &v1_text, None);

    let recovered = recover(&store, &v1_text, &h0, "PUT 5-5:\n+L5-MODEL").expect("recovers");
    assert_eq!(recovered.text, lines(&["L1", "L3", "L4", "L5-MODEL", "L6"]));
    assert!(
        has_warning(&recovered, RECOVERY_LINE_REMAP_WARNING),
        "{:?}",
        recovered.warnings
    );
}

#[test]
fn session_chain_refuses_duplicate_line_remap_when_context_differs() {
    let store = InMemorySnapshotStore::default();
    let v0_text = lines(&["start", "DUP", "mid", "DUP", "tail"]);
    let h0 = store.record(PATH, &v0_text, None);
    let v1_text = lines(&["start", "mid", "DUP", "CHANGED", "tail"]);
    store.record(PATH, &v1_text, None);

    assert_eq!(recover(&store, &v1_text, &h0, "PUT 4-4:\n+MODEL"), None);
}

#[test]
fn session_chain_refuses_relocating_stale_replacement_onto_duplicated_context() {
    let store = InMemorySnapshotStore::default();
    let block = ["head", "TARGET_A", "TARGET_B", "ctx1", "ctx2", "ctx3"];
    let v0_rows: Vec<&str> = block
        .iter()
        .copied()
        .chain(["middle"])
        .chain(block.iter().copied())
        .chain(["tail"])
        .collect();
    let hash = store.record(PATH, &lines(&v0_rows), None);
    let current_rows: Vec<&str> = [
        "head",
        "CHANGED_A",
        "CHANGED_B",
        "ctx1",
        "ctx2",
        "ctx3",
        "middle",
    ]
    .into_iter()
    .chain(block.iter().copied())
    .chain(["tail"])
    .collect();
    let current_text = lines(&current_rows);

    let recovered = recover(&store, &current_text, &hash, "PUT 2-3:\n+MODEL_A\n+MODEL_B");
    assert_eq!(recovered, None);
    assert!(
        current_text.contains("TARGET_A\nTARGET_B"),
        "{current_text}"
    );
}

#[test]
fn session_chain_refuses_isolated_unique_line_remap_without_neighbor_support() {
    let store = InMemorySnapshotStore::default();
    let v0_text = lines(&["L1", "L2", "L3", "L4", "T", "L6"]);
    let h0 = store.record(PATH, &v0_text, None);
    let v1_text = lines(&["X", "L1", "L2", "L3", "L4", "BEFORE", "T", "AFTER", "L6"]);
    store.record(PATH, &v1_text, None);

    assert_eq!(recover(&store, &v1_text, &h0, "PUT 5-5:\n+MODEL"), None);
}

#[test]
fn session_chain_recovers_duplicate_line_anchors_shifted_when_context_matches() {
    let store = InMemorySnapshotStore::default();
    let v0_text = lines(&["alpha", "DUP", "beta", "DUP", "omega"]);
    let h0 = store.record(PATH, &v0_text, None);
    let v1_text = lines(&["alpha", "INSERTED", "DUP", "beta", "DUP", "omega"]);
    store.record(PATH, &v1_text, None);

    let recovered = recover(&store, &v1_text, &h0, "PUT 3-4:\n+B-MODEL\n+MODEL").expect("recovers");
    assert_eq!(
        recovered.text,
        lines(&["alpha", "INSERTED", "DUP", "B-MODEL", "MODEL", "omega"])
    );
    assert!(
        has_warning(&recovered, RECOVERY_LINE_REMAP_WARNING),
        "{:?}",
        recovered.warnings
    );
}

// ---- Recovery — colliding snapshot tags ----

/// Brute-forces two distinct texts sharing one 4-hex tag (birthday bound: a few hundred
/// candidates). The varying middle line makes anchors against one collider plausible but
/// wrong against the other.
fn find_colliding_texts() -> (String, String) {
    let text_for =
        |n: usize| lines(&["shared head", &format!("unique payload {n}"), "shared tail"]);
    let mut by_tag: HashMap<String, usize> = HashMap::new();
    let mut n = 0;
    loop {
        let text = text_for(n);
        let tag = compute_file_hash(&text);
        if let Some(&prior) = by_tag.get(&tag) {
            return (text_for(prior), text);
        }
        by_tag.insert(tag, n);
        n += 1;
    }
}

#[test]
fn colliding_tags_recover_against_most_recently_retained_text() {
    let (older, newer) = find_colliding_texts();
    let tag = compute_file_hash(&older);
    assert_eq!(compute_file_hash(&newer), tag);
    assert_ne!(newer, older);

    let store = InMemorySnapshotStore::default();
    store.record(PATH, &older, None);
    store.record(PATH, &newer, None);

    let current_text = format!("{newer}drifted trailer\n");
    let recovered = recover(&store, &current_text, &tag, "PUT 2-2:\n+model payload");

    assert_eq!(
        recovered.map(|r| r.text),
        Some(lines(&[
            "shared head",
            "model payload",
            "shared tail",
            "drifted trailer"
        ]))
    );
}

#[test]
fn colliding_tags_still_recover_with_one_retained_text() {
    let (older, _) = find_colliding_texts();
    let store = InMemorySnapshotStore::default();
    let tag = store.record(PATH, &older, None);

    let current_text = format!("{older}drifted trailer\n");
    let recovered =
        recover(&store, &current_text, &tag, "PUT 2-2:\n+model payload").expect("recovers");

    assert_eq!(
        recovered.text,
        lines(&[
            "shared head",
            "model payload",
            "shared tail",
            "drifted trailer"
        ])
    );
}

// ---- Recovery — ill-formed UTF-16 content ----

/// TS seeds a lone surrogate (`\ud800`), which a Rust `str` cannot hold; U+FFFD is what a
/// lossy decode of such a file yields, so it stands in for the ill-formed code unit.
#[test]
fn ill_formed_content_remaps_line_anchors_with_replacement_character() {
    let store = InMemorySnapshotStore::default();
    let snapshot_text = lines(&["head", "lone \u{FFFD} surrogate", "target line", "tail"]);
    let hash = store.record(PATH, &snapshot_text, None);
    let current_text = lines(&[
        "inserted above",
        "head",
        "lone \u{FFFD} surrogate",
        "target line",
        "tail",
    ]);

    let recovered =
        recover(&store, &current_text, &hash, "PUT 3-3:\n+model payload").expect("recovers");
    assert_eq!(
        recovered.text,
        lines(&[
            "inserted above",
            "head",
            "lone \u{FFFD} surrogate",
            "model payload",
            "tail"
        ])
    );
}
