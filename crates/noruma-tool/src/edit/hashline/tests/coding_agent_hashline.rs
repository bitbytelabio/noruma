//! Port of omp coding-agent `test/core/hashline.test.ts`.
//!
//! omp's `executeHashlineSingle` maps onto noruma's hashline `Edit` tool; the session snapshot
//! store is `env.snapshots`, keyed by `snap_key` of the absolute path.
//!
//! Skipped (no noruma counterpart):
//! - `edits BOM-prefixed notebooks through the virtual cell text`: notebook virtual cell
//!   text is an omp `HashlineFilesystem` adapter; noruma edits `.ipynb` as plain text.
//! - `refuses redirects that escalate privilege or leave the working tree`: omp
//!   `HashlineFilesystem.allowTagPathRecovery` policy (internal URLs, working-tree
//!   confinement); noruma's `OsFilesystem` keeps the trait default and has no internal URLs.
//! - `recovers a bare plan-file name onto the local:// sandbox in plan mode`: plan mode and
//!   `local://` artifacts are omp session plumbing.
//! - `still rejects an existing working-tree edit in plan mode after the recovery reorder`:
//!   omp plan-mode write gate.

use std::path::Path;
use std::sync::Arc;

use regex::Regex;
use serde_json::json;

use crate::edit::env::EditEnv;
use crate::edit::hashline::format::format_hashline_header;
use crate::edit::hashline::snapshots::Snapshot;
use crate::edit::hashline::tool::new_hashline_edit;
use crate::edit::settings::EditSettings;
use crate::edit::test_support::{TestDir, call};
use crate::edit::write::snap_key;
use crate::schema::validate_input;
use crate::tool::ToolResult;

fn repl(text: &str) -> String {
    format!("+{text}")
}

fn tag(line: usize, _content: &str) -> String {
    line.to_string()
}

/// Mirrors the Read/Write recorders: the snapshot is keyed by the store's path key.
fn record_full_snapshot(env: &EditEnv, file_path: &Path, full_text: &str) -> String {
    env.snapshots.record(&snap_key(file_path), full_text, None)
}

fn snapshot_head(env: &EditEnv, file_path: &Path) -> Option<Snapshot> {
    env.snapshots.head(&snap_key(file_path))
}

fn header(file_path: &str, tag: &str) -> String {
    format_hashline_header(file_path, tag)
}

fn same_line_range(anchor: &str) -> String {
    format!("PUT {anchor}.={anchor}:")
}

/// omp's `Settings.isolated()`: `edit.enforceSeenLines` is off by default there.
fn make_env() -> Arc<EditEnv> {
    EditEnv::new(
        EditSettings {
            enforce_seen_lines: false,
            ..EditSettings::default()
        },
        None,
    )
}

async fn exec(env: &Arc<EditEnv>, dir: &TestDir, input: &str) -> ToolResult {
    call(&new_hashline_edit(env), dir, json!({ "input": input })).await
}

fn final_lines(dir: &TestDir, rel: &str) -> Vec<String> {
    let text = dir.read(rel);
    let text = text.strip_suffix('\n').unwrap_or(&text);
    text.split('\n').map(str::to_owned).collect()
}

fn has(lines: &[String], want: &str) -> bool {
    lines.iter().any(|l| l == want)
}

// ─── hashline executor ───────────────────────────────────────────────

#[tokio::test]
async fn hashline_executor_rejects_file_creation_and_directs_to_the_write_tool() {
    let dir = TestDir::new("hl-exec-create");
    let env = make_env();
    let input = format!("[new.ts]\nPUT <1:\n{}\n", repl("export const x = 1;"));
    let r = exec(&env, &dir, &input).await;
    assert!(r.is_error, "{}", r.flatten());
    assert!(
        Regex::new("Write tool")
            .expect("regex")
            .is_match(&r.flatten()),
        "{}",
        r.flatten()
    );
    assert!(!dir.exists("new.ts"));
}

#[tokio::test]
async fn hashline_executor_applies_duplicate_pure_insert_payload_literally() {
    let dir = TestDir::new("hl-exec-dup-insert");
    let file_path = dir.path("a.ts");
    let source = ["aaa", "bbb", "ccc"].join("\n");
    let env = make_env();

    dir.write("a.ts", &source);
    let source_tag = record_full_snapshot(&env, &file_path, &source);
    let input = format!(
        "{}\nPUT >$:\n{}\n{}\n{}\n",
        header("a.ts", &source_tag),
        repl("bbb"),
        repl("ccc"),
        repl("NEW")
    );
    let r = exec(&env, &dir, &input).await;
    let text = r.flatten();

    assert!(!r.is_error, "{text}");
    assert_eq!(dir.read("a.ts"), "aaa\nbbb\nccc\nbbb\nccc\nNEW");
    assert!(!text.contains("Auto-dropped"), "{text}");
    assert!(!text.contains("Auto-absorbed"), "{text}");
}

#[tokio::test]
async fn hashline_executor_preserves_utf8_bom_bytes_when_editing_decoded_text() {
    let dir = TestDir::new("hl-exec-bom");
    let file_path = dir.path("Program.cs");
    let source = "using A;\n";
    let mut bytes = vec![0xef, 0xbb, 0xbf];
    bytes.extend_from_slice(source.as_bytes());
    dir.write("Program.cs", &bytes);
    let env = make_env();
    let source_tag = record_full_snapshot(&env, &file_path, source);
    let input = format!(
        "{}\n{}\n{}\n",
        header("Program.cs", &source_tag),
        same_line_range(&tag(1, source)),
        repl("using B;")
    );

    let r = exec(&env, &dir, &input).await;
    assert!(!r.is_error, "{}", r.flatten());

    let bytes = std::fs::read(&file_path).expect("read Program.cs");
    assert_eq!(&bytes[..3], &[0xef, 0xbb, 0xbf]);
    assert_eq!(
        std::str::from_utf8(&bytes[3..]).expect("utf8"),
        "using B;\n"
    );
}

/// omp renders its own no-op diagnostic ("parsed and applied cleanly, but produced no
/// change …"); noruma's host surfaces the package's no-op message instead.
#[tokio::test]
async fn hashline_executor_emits_a_no_op_diagnostic_when_the_payload_matches_the_file() {
    let dir = TestDir::new("hl-exec-noop");
    let file_path = dir.path("a.ts");
    let source = "aaa\nbbb\nccc\n";
    dir.write("a.ts", source);
    let env = make_env();
    let source_tag = record_full_snapshot(&env, &file_path, source);
    // Replace line 2 with `bbb` — identical to the file content. The patch applies but
    // produces no change.
    let input = format!(
        "{}\n{}\n{}\n",
        header("a.ts", &source_tag),
        same_line_range(&tag(2, "bbb")),
        repl("bbb")
    );
    let r = exec(&env, &dir, &input).await;
    let text = r.flatten();
    assert!(
        text.contains("Edits to a.ts resulted in no changes being made."),
        "{text}"
    );
    // The file is untouched.
    assert_eq!(dir.read("a.ts"), source);
}

#[tokio::test]
async fn hashline_executor_preflights_every_section_before_writing_multi_file_edits() {
    let dir = TestDir::new("hl-exec-preflight");
    let a_path = dir.path("a.ts");
    dir.write("a.ts", "aaa\n");
    dir.write("b.ts", "bbb\n");
    let env = make_env();
    let a_tag = record_full_snapshot(&env, &a_path, "aaa\n");
    let b_header = "[b.ts#FFFF]";
    let input = [
        header("a.ts", &a_tag),
        same_line_range(&tag(1, "aaa")),
        repl("AAA"),
        b_header.to_owned(),
        same_line_range(&tag(1, "bbb")),
        repl("BBB"),
    ]
    .join("\n");

    let r = exec(&env, &dir, &input).await;
    assert!(r.is_error, "{}", r.flatten());
    assert!(
        Regex::new("file changed between read and edit|file hashes to|section is bound to")
            .expect("regex")
            .is_match(&r.flatten()),
        "{}",
        r.flatten()
    );
    assert_eq!(dir.read("a.ts"), "aaa\n");
    assert_eq!(dir.read("b.ts"), "bbb\n");
}

#[tokio::test]
async fn hashline_executor_rejects_duplicate_canonical_targets_before_writing() {
    let dir = TestDir::new("hl-exec-dup-target");
    let file_path = dir.path("a.ts");
    let source = "one\ntwo\n";
    dir.write("a.ts", source);
    let env = make_env();
    let source_tag = record_full_snapshot(&env, &file_path, source);
    let input = [
        header("a.ts", &source_tag),
        same_line_range(&tag(1, "one")),
        repl("ONE"),
        header("./a.ts", &source_tag),
        same_line_range(&tag(2, "two")),
        repl("TWO"),
    ]
    .join("\n");

    let r = exec(&env, &dir, &input).await;
    assert!(r.is_error, "{}", r.flatten());
    assert!(
        r.flatten().contains("resolve to the same file"),
        "{}",
        r.flatten()
    );
    assert_eq!(dir.read("a.ts"), source);
}

#[tokio::test]
async fn hashline_executor_applies_multiple_same_file_sections_against_the_original_snapshot() {
    let dir = TestDir::new("hl-exec-same-file");
    let file_path = dir.path("a.ts");
    let original = ["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "L10"].join("\n");
    dir.write("a.ts", format!("{original}\n"));
    let env = make_env();
    let original_tag = record_full_snapshot(&env, &file_path, &format!("{original}\n"));

    // Two sections, both anchored against the ORIGINAL file. Section 1 expands line 2 into 9
    // lines (net +8 shift). Section 2's anchor points at line 8 of the original; after
    // section 1 applies, that content moves to line 16. A naive sequential apply reads the
    // modified disk and fails anchor validation outright.
    let input = [
        header("a.ts", &original_tag),
        same_line_range(&tag(2, "L2")),
        repl("L2a"),
        repl("L2b"),
        repl("L2c"),
        repl("L2d"),
        repl("L2e"),
        repl("L2f"),
        repl("L2g"),
        repl("L2h"),
        repl("L2i"),
        header("a.ts", &original_tag),
        format!("PUT >{}:", tag(8, "L8")),
        repl("INSERTED"),
    ]
    .join("\n");

    let r = exec(&env, &dir, &input).await;
    assert!(!r.is_error, "{}", r.flatten());

    assert_eq!(
        dir.read("a.ts"),
        [
            "L1", "L2a", "L2b", "L2c", "L2d", "L2e", "L2f", "L2g", "L2h", "L2i", "L3", "L4", "L5",
            "L6", "L7", "L8", "INSERTED", "L9", "L10", "",
        ]
        .join("\n")
    );
}

// ─── hashlineEditParamsSchema — payload shape ────────────────────────
// omp validates with arktype; noruma's host validates tool input against the tool's JSON
// schema with `schema::validate_input` before calling it.

#[test]
fn edit_params_schema_declares_only_input_as_the_model_facing_field() {
    let env = make_env();
    let tool = new_hashline_edit(&env);
    let schema = tool.input_schema().expect("Edit declares a schema");

    let props: Vec<&String> = schema
        .get("properties")
        .and_then(|p| p.as_object())
        .map(|p| p.keys().collect())
        .unwrap_or_default();
    assert_eq!(props, ["input"]);
    assert_eq!(schema.get("required"), Some(&json!(["input"])));
}

#[test]
fn edit_params_schema_tolerates_provider_extra_fields_without_declaring_path() {
    let env = make_env();
    let tool = new_hashline_edit(&env);
    let data = json!({ "path": "x.ts", "input": format!("[x.ts]\nPUT <1:\n{}", repl("x")) });
    assert_eq!(
        validate_input(tool.input_schema(), &data.to_string()),
        Ok(())
    );
}

#[test]
fn edit_params_schema_rejects_underscore_input_as_an_alias_for_input() {
    let env = make_env();
    let tool = new_hashline_edit(&env);
    let data = json!({ "_input": format!("[x.ts]\nPUT <1:\n{}", repl("x")) });
    assert!(validate_input(tool.input_schema(), &data.to_string()).is_err());
}

#[test]
fn edit_params_schema_still_requires_input() {
    let env = make_env();
    let tool = new_hashline_edit(&env);
    let data = json!({ "path": "x.ts" });
    assert!(validate_input(tool.input_schema(), &data.to_string()).is_err());
}

// ─── anchor-stale recovery via read snapshot cache ───────────────────

#[tokio::test]
async fn stale_recovery_recovers_when_the_file_was_modified_out_of_band_after_a_read() {
    let dir = TestDir::new("hl-recover-oob");
    let file_path = dir.path("a.ts");
    let v0_lines = ["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8"];
    let v0_text = format!("{}\n", v0_lines.join("\n"));
    dir.write("a.ts", &v0_text);

    let env = make_env();
    // Simulate the read tool having shown V0 to the model in this session.
    let v0_tag = record_full_snapshot(&env, &file_path, &v0_text);

    // External actor (linter, subagent, user) inserts 7 head lines. Anchors authored against
    // V0 no longer match V1, so the model's edit cannot land without consulting the cached
    // snapshot.
    let header_lines = ["H1", "H2", "H3", "H4", "H5", "H6", "H7"];
    let v1_lines: Vec<&str> = header_lines
        .iter()
        .chain(v0_lines.iter())
        .copied()
        .collect();
    dir.write("a.ts", format!("{}\n", v1_lines.join("\n")));

    // Model authors anchor against V0 — line 2 is "L2" in V0.
    let input = format!(
        "{}\n{}\n{}\n",
        header("a.ts", &v0_tag),
        same_line_range(&tag(2, "L2")),
        repl("L2-MODEL")
    );
    let r = exec(&env, &dir, &input).await;

    let final_lines = final_lines(&dir, "a.ts");
    // The external head insert AND the model's edit must both be present.
    assert_eq!(final_lines[..7], header_lines);
    assert!(has(&final_lines, "L2-MODEL"), "{final_lines:?}");
    assert!(!has(&final_lines, "L2"), "{final_lines:?}");
    // Other unchanged lines preserved.
    assert!(has(&final_lines, "L7"), "{final_lines:?}");
    assert!(has(&final_lines, "L8"), "{final_lines:?}");

    let text = r.flatten();
    assert!(
        Regex::new("Recovered by remapping stale line anchors to unchanged current lines")
            .expect("regex")
            .is_match(&text),
        "{text}"
    );
}

#[tokio::test]
async fn stale_recovery_falls_back_to_mismatch_error_when_the_cache_does_not_cover_the_anchor() {
    let dir = TestDir::new("hl-recover-miss");
    let file_path = dir.path("a.ts");
    let v0_lines: Vec<String> = (1..=10).map(|i| format!("L{i}")).collect();
    let v0_text = format!("{}\n", v0_lines.join("\n"));
    dir.write("a.ts", &v0_text);

    let env = make_env();
    // Record the full V0 snapshot. The external change below rewrites the exact line the
    // model anchors against, so neither the 3-way merge nor session replay can land —
    // recovery must decline.
    let v0_tag = record_full_snapshot(&env, &file_path, &v0_text);

    let mut v1_lines = v0_lines.clone();
    v1_lines[5] = "L6-CHANGED".into();
    dir.write("a.ts", format!("{}\n", v1_lines.join("\n")));

    let input = format!(
        "{}\n{}\n{}\n",
        header("a.ts", &v0_tag),
        same_line_range(&tag(6, "L6")),
        repl("L6-MODEL")
    );
    let r = exec(&env, &dir, &input).await;
    // `MismatchError`: a recognized tag whose file drifted.
    assert!(r.is_error, "{}", r.flatten());
    assert!(
        r.flatten()
            .starts_with("Edit rejected for a.ts: file changed between read and edit."),
        "{}",
        r.flatten()
    );
    // Disk content unchanged.
    assert_eq!(dir.read("a.ts"), format!("{}\n", v1_lines.join("\n")));
}

#[tokio::test]
async fn stale_recovery_captures_the_post_edit_result_for_the_next_edit() {
    let dir = TestDir::new("hl-recover-chain");
    let file_path = dir.path("a.ts");
    let v0_lines = ["alpha", "beta", "gamma", "delta", "epsilon"];
    let v0_text = format!("{}\n", v0_lines.join("\n"));
    dir.write("a.ts", &v0_text);

    let env = make_env();
    // Initial read populates the cache with V0.
    let v0_tag = record_full_snapshot(&env, &file_path, &v0_text);

    // First edit: change line 2 → BETA. After the write, the cache should reflect V1
    // (post-edit), not V0.
    let first_input = format!(
        "{}\n{}\n{}\n",
        header("a.ts", &v0_tag),
        same_line_range(&tag(2, "beta")),
        repl("BETA")
    );
    let first = exec(&env, &dir, &first_input).await;
    assert!(!first.is_error, "{}", first.flatten());
    let v1_lines = ["alpha", "BETA", "gamma", "delta", "epsilon"];
    let v1_text = format!("{}\n", v1_lines.join("\n"));
    assert_eq!(dir.read("a.ts"), v1_text);
    let v1_tag = record_full_snapshot(&env, &file_path, &v1_text);
    let snap = snapshot_head(&env, &file_path);
    assert_eq!(snap.map(|s| s.text), Some(v1_text));

    // External actor inserts 7 head lines after the edit. Anchors authored against V1 (the
    // post-edit state the model just observed) no longer match V2 — recovery must consult
    // the cached V1 snapshot to land the second edit.
    let v2_lines: Vec<&str> = ["H1", "H2", "H3", "H4", "H5", "H6", "H7"]
        .iter()
        .chain(v1_lines.iter())
        .copied()
        .collect();
    dir.write("a.ts", format!("{}\n", v2_lines.join("\n")));

    let second_input = format!(
        "{}\n{}\n{}\n",
        header("a.ts", &v1_tag),
        same_line_range(&tag(3, "gamma")),
        repl("GAMMA")
    );
    let r = exec(&env, &dir, &second_input).await;

    let final_lines = final_lines(&dir, "a.ts");
    assert_eq!(final_lines[..7], ["H1", "H2", "H3", "H4", "H5", "H6", "H7"]);
    assert!(has(&final_lines, "BETA"), "{final_lines:?}");
    assert!(has(&final_lines, "GAMMA"), "{final_lines:?}");
    assert!(!has(&final_lines, "gamma"), "{final_lines:?}");
    let text = r.flatten();
    assert!(
        Regex::new("Recovered by remapping stale line anchors to unchanged current lines")
            .expect("regex")
            .is_match(&text),
        "{text}"
    );
}

#[tokio::test]
async fn stale_recovery_rejects_replay_when_a_prior_edit_rewrote_the_retargeted_line() {
    let dir = TestDir::new("hl-recover-replay");
    let file_path = dir.path("a.ts");
    let v0_lines = ["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "L10"];
    let v0_text = format!("{}\n", v0_lines.join("\n"));
    dir.write("a.ts", &v0_text);

    let env = make_env();
    let v0_tag = record_full_snapshot(&env, &file_path, &v0_text);

    // First edit lands cleanly against v0: line 5 becomes L5-FIRST.
    let first_input = format!(
        "{}\n{}\n{}\n",
        header("a.ts", &v0_tag),
        same_line_range(&tag(5, "L5")),
        repl("L5-FIRST")
    );
    let first = exec(&env, &dir, &first_input).await;
    assert!(!first.is_error, "{}", first.flatten());

    let mut v1_lines = v0_lines.to_vec();
    v1_lines[4] = "L5-FIRST";
    assert_eq!(dir.read("a.ts"), format!("{}\n", v1_lines.join("\n")));

    // Second edit: model is still anchored against v0 (stale hash) and again targets line 5
    // — the very line the first edit rewrote. Recovery must refuse so the model re-reads
    // instead of silently overwriting L5-FIRST with payload authored against L5.
    let second_input = format!(
        "{}\n{}\n{}\n",
        header("a.ts", &v0_tag),
        same_line_range(&tag(5, "L5")),
        repl("L5-SECOND")
    );
    let r = exec(&env, &dir, &second_input).await;
    // `MismatchError`: a recognized tag whose file drifted.
    assert!(r.is_error, "{}", r.flatten());
    assert!(
        r.flatten()
            .starts_with("Edit rejected for a.ts: file changed between read and edit."),
        "{}",
        r.flatten()
    );
    assert_eq!(dir.read("a.ts"), format!("{}\n", v1_lines.join("\n")));
}

// ─── filename+tag path recovery ──────────────────────────────────────

#[tokio::test]
async fn path_recovery_redirects_a_bare_filename_to_the_full_path_its_tag_names() {
    let dir = TestDir::new("hl-path-recover");
    let rel = "pkg/test/autoresearch-tools.test.ts";
    let file_path = dir.path(rel);
    let source = "alpha\nbeta\ngamma\n";
    dir.write(rel, source);
    let env = make_env();
    let source_tag = record_full_snapshot(&env, &file_path, source);

    // The model issues the edit with only the basename — the wrong path.
    let input = format!(
        "{}\n{}\n{}\n",
        header("autoresearch-tools.test.ts", &source_tag),
        same_line_range(&tag(2, "beta")),
        repl("BETA")
    );
    let r = exec(&env, &dir, &input).await;
    let text = r.flatten();

    // The real nested file was edited despite the bare-filename header.
    assert_eq!(dir.read(rel), "alpha\nBETA\ngamma\n");
    // The resolved full path is surfaced so the next turn anchors on it.
    assert!(text.contains("does not exist"), "{text}");
    assert!(
        text.contains(
            &Path::new("pkg")
                .join("test")
                .join("autoresearch-tools.test.ts")
                .to_string_lossy()
                .into_owned()
        ),
        "{text}"
    );
    // The stray cwd-relative file was never created.
    assert!(!dir.exists("autoresearch-tools.test.ts"));
}
