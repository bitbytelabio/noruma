//! Port of omp coding-agent `test/edit/seen-line-guard.test.ts`.
//!
//! noruma's Read/Grep mint no hashline snapshot, so each omp `ReadTool`/`GrepTool` call is
//! replaced by what it records in the session store: the full file text plus the lines it
//! displayed (`recordFileSnapshot(session, path, seenLines)`). The edit side runs through
//! noruma's hashline `Edit` tool, so the guard, its rejection text, and the seen-set merge
//! are the hashline package's. Assertions on Read/Grep output text are omp-host only and
//! are not ported.
//!
//! Skipped (no noruma counterpart):
//! - `read → edit seen-line guard › records the displayed range as seen and excludes far
//!   lines`: asserts only what omp's `ReadTool` records; noruma's Read records nothing.

use std::path::Path;
use std::sync::Arc;

use regex::Regex;
use serde_json::json;

use crate::edit::env::EditEnv;
use crate::edit::hashline::tool::hashline_edit_tool;
use crate::edit::settings::EditSettings;
use crate::edit::test_support::{TestDir, call};
use crate::edit::write::snap_key;
use crate::tool::ToolResult;

/// `Settings.isolated({ "edit.enforceSeenLines": … })`.
fn make_env(enforce_seen_lines: bool) -> Arc<EditEnv> {
    EditEnv::new(
        EditSettings {
            enforce_seen_lines,
            ..EditSettings::default()
        },
        None,
    )
}

/// What an omp read/search records for `path`: the full text, with `lines` displayed.
fn record_seen(
    env: &EditEnv,
    path: &Path,
    text: &str,
    lines: impl IntoIterator<Item = usize>,
) -> String {
    env.snapshots
        .record(&snap_key(path), text, Some(&mut lines.into_iter()))
}

fn seen_lines(env: &EditEnv, path: &Path, tag: &str) -> Vec<usize> {
    env.snapshots
        .by_hash(&snap_key(path), tag)
        .and_then(|s| s.seen_lines)
        .map(|s| s.into_iter().collect())
        .unwrap_or_default()
}

async fn exec(env: &Arc<EditEnv>, dir: &TestDir, input: &str) -> ToolResult {
    call(&hashline_edit_tool(env), dir, json!({ "input": input })).await
}

fn assert_never_displayed(r: &ToolResult) {
    let text = r.flatten();
    assert!(r.is_error, "the guard rejects the edit: {text}");
    assert!(
        Regex::new(r"never displayed \(it showed")
            .expect("regex")
            .is_match(&text),
        "{text}"
    );
}

/// Flat plain-text lines so bracket-context never pulls a distant boundary line into the
/// displayed window — the seen set stays exactly the read range.
fn content() -> String {
    let lines: Vec<String> = (1..=12).map(|i| format!("line {i}")).collect();
    format!("{}\n", lines.join("\n"))
}

// ─── read → edit seen-line guard ─────────────────────────────────────

#[tokio::test]
async fn read_guard_rejects_an_edit_on_a_line_the_partial_read_never_displayed() {
    let dir = TestDir::new("seen-reject");
    let file = dir.path("notes.txt");
    dir.write("notes.txt", content());
    let env = make_env(true);

    // read notes.txt:1-3
    let tag = record_seen(&env, &file, &content(), 1..=3);

    let r = exec(
        &env,
        &dir,
        &format!("[notes.txt#{tag}]\nPUT 12-12:\n+EDITED"),
    )
    .await;
    assert_never_displayed(&r);
    // The reject left the file untouched.
    assert_eq!(dir.read("notes.txt"), content());
}

#[tokio::test]
async fn read_guard_applies_an_edit_on_a_displayed_line() {
    let dir = TestDir::new("seen-apply");
    let file = dir.path("notes.txt");
    // The displayed line counts as seen even if the reader clips its columns.
    let content = format!("head\n{}\nfoot\n", "a".repeat(4096));
    dir.write("notes.txt", &content);
    let env = make_env(true);

    let tag = record_seen(&env, &file, &content, [2]);
    assert!(seen_lines(&env, &file, &tag).contains(&2));

    let r = exec(&env, &dir, &format!("[notes.txt#{tag}]\nPUT 2-2:\n+EDITED")).await;
    assert!(!r.is_error, "{}", r.flatten());
    assert_eq!(dir.read("notes.txt"), "head\nEDITED\nfoot\n");
}

#[tokio::test]
async fn read_guard_records_raw_single_range_reads_as_seen() {
    let dir = TestDir::new("seen-raw-single");
    let file = dir.path("notes.txt");
    dir.write("notes.txt", content());
    let env = make_env(true);
    let tag = record_seen(&env, &file, &content(), [1]);

    // read notes.txt:raw:4-6 — same content, so it merges into the existing tag.
    assert_eq!(record_seen(&env, &file, &content(), 4..=6), tag);

    let seen = seen_lines(&env, &file, &tag);
    assert!(seen.contains(&4), "{seen:?}");
    assert!(seen.contains(&5), "{seen:?}");
    assert!(seen.contains(&6), "{seen:?}");
    assert!(!seen.contains(&10), "{seen:?}");

    let r = exec(
        &env,
        &dir,
        &format!("[notes.txt#{tag}]\nPUT 5-5:\n+RAW EDITED"),
    )
    .await;
    assert!(!r.is_error, "{}", r.flatten());
    let edited = dir.read("notes.txt");
    assert!(edited.contains("line 4\nRAW EDITED\nline 6"), "{edited}");
    assert!(!edited.contains("line 5"), "{edited}");
}

#[tokio::test]
async fn read_guard_records_every_raw_multi_range_line_and_rejects_anchors_outside() {
    let dir = TestDir::new("seen-raw-multi");
    let file = dir.path("notes.txt");
    dir.write("notes.txt", content());
    let env = make_env(true);
    let tag = record_seen(&env, &file, &content(), [12]);

    // read notes.txt:raw:2-3,7-8
    assert_eq!(record_seen(&env, &file, &content(), [2, 3, 7, 8]), tag);

    let seen = seen_lines(&env, &file, &tag);
    assert!(seen.contains(&2), "{seen:?}");
    assert!(seen.contains(&3), "{seen:?}");
    assert!(seen.contains(&7), "{seen:?}");
    assert!(seen.contains(&8), "{seen:?}");
    assert!(seen.contains(&12), "{seen:?}");
    assert!(!seen.contains(&5), "{seen:?}");

    let r = exec(
        &env,
        &dir,
        &format!("[notes.txt#{tag}]\nPUT 5-5:\n+OUTSIDE"),
    )
    .await;
    assert_never_displayed(&r);
    assert_eq!(dir.read("notes.txt"), content());

    let r = exec(
        &env,
        &dir,
        &format!("[notes.txt#{tag}]\nPUT 7-7:\n+RAW RANGE EDITED"),
    )
    .await;
    assert!(!r.is_error, "{}", r.flatten());
    let edited = dir.read("notes.txt");
    assert!(
        edited.contains("line 6\nRAW RANGE EDITED\nline 8"),
        "{edited}"
    );
    assert!(!edited.contains("line 7"), "{edited}");
}

#[tokio::test]
async fn read_guard_marks_raw_bridge_blank_line_reads_as_seen() {
    let dir = TestDir::new("seen-bridge-blank");
    let file = dir.path("notes.txt");
    let content = "";
    dir.write("notes.txt", content);
    let env = make_env(true);
    let tag = record_seen(&env, &file, content, [2]);

    // ACP bridge read notes.txt:raw:1-1
    assert_eq!(record_seen(&env, &file, content, [1]), tag);

    let seen = seen_lines(&env, &file, &tag);
    assert!(seen.contains(&1), "{seen:?}");
    assert!(seen.contains(&2), "{seen:?}");

    let r = exec(
        &env,
        &dir,
        &format!("[notes.txt#{tag}]\nPUT 1-1:\n+RAW BLANK EDITED"),
    )
    .await;
    assert!(!r.is_error, "{}", r.flatten());
    assert_eq!(dir.read("notes.txt"), "RAW BLANK EDITED");
}

#[tokio::test]
async fn read_guard_merges_bridge_multi_range_reads_into_existing_provenance() {
    let dir = TestDir::new("seen-bridge-multi");
    let file = dir.path("src/main.c");
    let mut lines: Vec<String> = (1..=1300).map(|i| format!("\tline_{i}();")).collect();
    lines[1121] = "\tconfigure_gpio();".into();
    lines[1287] = "\tbeep_3k8hz_on();".into();
    lines[1289] = "\tk_sleep(K_MSEC(300));".into();
    lines[1290] = "\tbeep_3k8hz_off();".into();
    let content = format!("{}\n", lines.join("\n"));
    dir.write("src/main.c", &content);
    let env = make_env(true);
    let tag = record_seen(&env, &file, &content, [1288, 1289, 1290, 1291]);

    // ACP bridge read src/main.c:1118-1126,1284-1292
    assert_eq!(
        record_seen(&env, &file, &content, (1118..=1126).chain(1284..=1292)),
        tag
    );

    let seen = seen_lines(&env, &file, &tag);
    assert!(seen.contains(&1122), "{seen:?}");
    let r = exec(
        &env,
        &dir,
        &format!(
            "[src/main.c#{tag}]\nPUT >1122:\n+\tbeep_3k8hz_on();\n+\tk_sleep(K_MSEC(300));\n+\tbeep_3k8hz_off();\nCUT 1288-1291"
        ),
    )
    .await;
    assert!(!r.is_error, "{}", r.flatten());
    let edited = dir.read("src/main.c");
    assert!(edited.contains(
        "\tconfigure_gpio();\n\tbeep_3k8hz_on();\n\tk_sleep(K_MSEC(300));\n\tbeep_3k8hz_off();"
    ));
    assert!(!edited.contains("\tbeep_3k8hz_on();\n\tline_1289();\n\tk_sleep(K_MSEC(300));"));
}

#[tokio::test]
async fn read_guard_reveals_the_actual_line_content_and_unblocks_a_same_tag_retry() {
    let dir = TestDir::new("seen-reveal");
    let file = dir.path("notes.txt");
    dir.write("notes.txt", content());
    let env = make_env(true);

    // read notes.txt:1-3
    let tag = record_seen(&env, &file, &content(), 1..=3);

    let input = format!("[notes.txt#{tag}]\nPUT 10-12:\n+X10\n+X11\n+X12");
    let r = exec(&env, &dir, &input).await;
    let message = r.flatten();
    // Rejection surfaces the ACTUAL file content at the unseen anchor lines.
    assert_never_displayed(&r);
    assert!(
        message.contains("Actual file content at those lines:"),
        "{message}"
    );
    assert!(message.contains("10:line 10"), "{message}");
    assert!(message.contains("11:line 11"), "{message}");
    assert!(message.contains("12:line 12"), "{message}");
    // Snapshot text preserved verbatim — the reject is still a no-op on disk.
    assert_eq!(dir.read("notes.txt"), content());

    // The revealed lines are now in the snapshot's seen set, so a straight retry with the
    // same `[path#tag]` header succeeds without a re-read.
    let r = exec(&env, &dir, &input).await;
    assert!(!r.is_error, "{}", r.flatten());
    let after = dir.read("notes.txt");
    assert!(after.contains("X10\nX11\nX12"), "{after}");
    assert!(!after.contains("line 10"), "{after}");
}

// ─── seen-line guard disabled ────────────────────────────────────────
// omp's default leaves `edit.enforceSeenLines` off; noruma's default turns it on, so the
// setting is cleared explicitly.

#[tokio::test]
async fn guard_disabled_applies_an_edit_on_an_unseen_line() {
    let dir = TestDir::new("seen-off");
    let file = dir.path("notes.txt");
    dir.write("notes.txt", content());
    let env = make_env(false);

    // read notes.txt:1-3
    let tag = record_seen(&env, &file, &content(), 1..=3);

    // Line 12 was never displayed, but the guard is disabled, so it applies.
    let r = exec(
        &env,
        &dir,
        &format!("[notes.txt#{tag}]\nPUT 12-12:\n+EDITED"),
    )
    .await;
    assert!(!r.is_error, "{}", r.flatten());
    assert!(dir.read("notes.txt").contains("EDITED"));
}
