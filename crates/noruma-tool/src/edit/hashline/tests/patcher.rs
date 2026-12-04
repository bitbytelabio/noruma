//! Port of omp hashline `patcher` tests.
//!
//! Skipped: "requires a snapshot store at construction" — `PatcherOptions::snapshots` is a
//! required reference, so a store-less `Patcher` does not type-check.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use regex::Regex;

use crate::edit::hashline::format::{compute_file_hash, format_hashline_header};
use crate::edit::hashline::fs::{Filesystem, InMemoryFilesystem, OsFilesystem, WriteResult};
use crate::edit::hashline::input::Patch;
use crate::edit::hashline::messages::HEADTAIL_DRIFT_WARNING;
use crate::edit::hashline::patcher::{Patcher, PatcherApplyResult, PatcherOptions, SectionOp};
use crate::edit::hashline::snapshots::InMemorySnapshotStore;
use crate::edit::hashline::types::{FileOp, HashlineError, HlResult, SplitOptions};

const PATH: &str = "a.ts";

fn parse(input: &str) -> Patch {
    Patch::parse(input, &SplitOptions::default()).expect("patch parses")
}

fn patcher<'a>(fs: &'a dyn Filesystem, snapshots: &'a InMemorySnapshotStore) -> Patcher<'a> {
    Patcher::new(PatcherOptions {
        fs,
        snapshots,
        block_resolver: None,
        enforce_seen_lines: true,
        clipboard: None,
    })
}

fn record_seen(store: &InMemorySnapshotStore, path: &str, text: &str, seen: &[usize]) -> String {
    store.record(path, text, Some(&mut seen.iter().copied()))
}

fn apply(patcher: &mut Patcher<'_>, input: &str) -> PatcherApplyResult {
    patcher.apply(&parse(input)).expect("patch applies")
}

fn apply_err(patcher: &mut Patcher<'_>, input: &str) -> HashlineError {
    patcher.apply(&parse(input)).expect_err("patch is rejected")
}

fn assert_matches(pattern: &str, message: &str) {
    let re = Regex::new(pattern).expect("valid regex");
    assert!(re.is_match(message), "{pattern:?} !~ {message}");
}

fn bogus_tag(live: &str, collision: &str, fallback: &str) -> String {
    if live == collision {
        fallback.to_owned()
    } else {
        collision.to_owned()
    }
}

/// Unique temp directory removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> TempDir {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "{prefix}{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---- Patcher snapshot tag integrity ----

#[test]
fn snapshot_tag_integrity_applies_when_section_tag_is_live_content_hash() {
    let fs = InMemoryFilesystem::new([(PATH, "before\n")]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, "before\n", None);
    let mut patcher = patcher(&fs, &snapshots);

    let result = apply(&mut patcher, &format!("[{PATH}#{tag}]\nPUT 1-1:\n+after"));

    assert_eq!(result.sections[0].op, SectionOp::Update);
    assert_matches("^[0-9A-F]{4}$", &result.sections[0].file_hash);
    assert_ne!(result.sections[0].file_hash, tag);
    assert_eq!(fs.get(PATH).as_deref(), Some("after\n"));
}

#[test]
fn snapshot_tag_integrity_restores_utf8_bom_hidden_by_text_decoding() {
    let temp = TempDir::new("hashline-bom-");
    let file_path = temp.0.join("Program.cs").to_string_lossy().into_owned();
    let source = "using A;\n";
    let mut bytes = vec![0xef, 0xbb, 0xbf];
    bytes.extend_from_slice(source.as_bytes());
    std::fs::write(&file_path, &bytes).expect("write fixture");
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(&file_path, source, None);
    let patch = parse(
        &[
            format_hashline_header(&file_path, &tag),
            "PUT 1-1:".to_owned(),
            "+using B;".to_owned(),
        ]
        .join("\n"),
    );

    let fs = OsFilesystem::new("");
    patcher(&fs, &snapshots)
        .apply(&patch)
        .expect("patch applies");

    let bytes = std::fs::read(&file_path).expect("read back");
    assert_eq!(bytes[..3], [0xef, 0xbb, 0xbf]);
    assert_eq!(
        std::str::from_utf8(&bytes[3..]).expect("utf-8"),
        "using B;\n"
    );
}

#[test]
fn snapshot_tag_integrity_validates_any_anchor_from_content_hash_without_snapshot() {
    let content = "l1\nl2\nl3\nl4\nl5\n";
    let fs = InMemoryFilesystem::new([(PATH, content)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = compute_file_hash(content);
    assert!(snapshots.by_hash(PATH, &tag).is_none());
    let mut patcher = patcher(&fs, &snapshots);

    let result = apply(&mut patcher, &format!("[{PATH}#{tag}]\nPUT 3-3:\n+L3"));

    assert_eq!(result.sections[0].op, SectionOp::Update);
    assert_eq!(fs.get(PATH).as_deref(), Some("l1\nl2\nL3\nl4\nl5\n"));
}

#[test]
fn snapshot_tag_integrity_normalizes_lowercase_section_tags() {
    let section = Patch::parse_single(
        &format!("[{PATH}#1a2b]\nPUT 1-1:\n+after"),
        &SplitOptions::default(),
    )
    .expect("section parses");

    assert_eq!(section.file_hash.as_deref(), Some("1A2B"));
}

#[test]
fn snapshot_tag_integrity_refuses_mismatch_when_recorded_version_drifted() {
    let fs = InMemoryFilesystem::new([(PATH, "drifted\n")]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, "before\n", None);
    let mut patcher = patcher(&fs, &snapshots);

    let err = apply_err(&mut patcher, &format!("[{PATH}#{tag}]\nPUT 1-1:\n+after"));
    let HashlineError::Mismatch(details) = err else {
        panic!("expected MismatchError, got {err}");
    };
    let message = details.display_message();
    assert_matches("file changed between read and edit", &message);
    assert_matches("Section is bound to #", &message);
    assert_eq!(fs.get(PATH).as_deref(), Some("drifted\n"));
}

#[test]
fn snapshot_tag_integrity_refuses_not_from_this_session_for_unrecorded_tag() {
    let fs = InMemoryFilesystem::new([(PATH, "current\n")]);
    let snapshots = InMemorySnapshotStore::default();
    let mut patcher = patcher(&fs, &snapshots);
    let live = compute_file_hash("current\n");
    let bogus = bogus_tag(&live, "FFFF", "0000");

    let err = apply_err(&mut patcher, &format!("[{PATH}#{bogus}]\nPUT 1-1:\n+after"));
    let HashlineError::Mismatch(details) = err else {
        panic!("expected MismatchError, got {err}");
    };
    let message = details.display_message();
    assert_matches(&format!("hash #{bogus} is not from this session"), &message);
    assert_matches("never invent the tag", &message);
    assert_matches("current file hashes to #[0-9A-F]{4}", &message);
    assert_eq!(fs.get(PATH).as_deref(), Some("current\n"));
}

#[test]
fn snapshot_tag_integrity_applies_onto_live_content_despite_colliding_snapshot() {
    const SNAPSHOT_TEXT: &str = "line one 263\nline two 4471\n";
    const LIVE_TEXT: &str = "line one 410\nline two 6970\n";
    assert_eq!(
        compute_file_hash(SNAPSHOT_TEXT),
        compute_file_hash(LIVE_TEXT)
    );

    let fs = InMemoryFilesystem::new([(PATH, LIVE_TEXT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = record_seen(&snapshots, PATH, SNAPSHOT_TEXT, &[1, 2]);

    let mut patcher = patcher(&fs, &snapshots);
    apply(
        &mut patcher,
        &format!("[{PATH}#{tag}]\nPUT 2-2:\n+edited live"),
    );
    assert_eq!(fs.get(PATH).as_deref(), Some("line one 410\nedited live\n"));
}

// ---- Patcher snapshot tag stays honest across a write-time content transform ----

/// Persists a reformatted copy (leading 4 spaces → tab) and echoes it back, like an
/// editor's format-on-save.
struct DriftingFilesystem {
    inner: InMemoryFilesystem,
    indent: Regex,
}

impl DriftingFilesystem {
    fn new(initial: [(&str, &str); 1]) -> DriftingFilesystem {
        DriftingFilesystem {
            inner: InMemoryFilesystem::new(initial),
            indent: Regex::new("(?m)^ {4}").expect("valid regex"),
        }
    }
}

impl Filesystem for DriftingFilesystem {
    fn read_text(&self, path: &str) -> HlResult<String> {
        self.inner.read_text(path)
    }

    fn write_text(&self, path: &str, content: &str) -> HlResult<WriteResult> {
        let drifted = self.indent.replace_all(content, "\t").into_owned();
        self.inner.write_text(path, &drifted)?;
        Ok(WriteResult { text: drifted })
    }
}

#[test]
fn write_transform_keys_returned_tag_on_persisted_content() {
    let original = "function f() {\n    return 1;\n}\n";
    let fs = DriftingFilesystem::new([(PATH, original)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, original, None);
    let mut patcher = patcher(&fs, &snapshots);

    let result = apply(
        &mut patcher,
        &format!("[{PATH}#{tag}]\nPUT 2-2:\n+    return 2;"),
    );
    let section = result
        .sections
        .first()
        .expect("expected one section result");

    let on_disk = fs.inner.get(PATH).unwrap_or_default();
    assert_eq!(on_disk, "function f() {\n\treturn 2;\n}\n");

    assert_eq!(section.file_hash, compute_file_hash(&on_disk));
    assert_eq!(
        section.header,
        format_hashline_header(PATH, &compute_file_hash(&on_disk))
    );

    let reformatted = Regex::new("reformatted it on save").expect("valid regex");
    assert!(
        section
            .warnings
            .iter()
            .any(|w| w.contains(PATH) && reformatted.is_match(w)),
        "{:?}",
        section.warnings
    );

    apply(
        &mut patcher,
        &format!("[{PATH}#{}]\nPUT 1-1:\n+function g() {{", section.file_hash),
    );
    assert_eq!(
        fs.inner.get(PATH).as_deref(),
        Some("function g() {\n\treturn 2;\n}\n")
    );
}

// ---- Patcher mandatory snapshot tag policy ----

#[test]
fn mandatory_tag_rejects_hashless_head_tail_insert() {
    let fs = InMemoryFilesystem::new([(PATH, "a\nb\n")]);
    let snapshots = InMemorySnapshotStore::default();
    let mut patcher = patcher(&fs, &snapshots);

    let err = apply_err(&mut patcher, &format!("[{PATH}]\nPUT >$:\n+c"));
    assert_matches(
        "(?s)Missing hashline snapshot tag.*use the Write tool",
        &err.to_string(),
    );
    assert_eq!(fs.get(PATH).as_deref(), Some("a\nb\n"));
}

#[test]
fn mandatory_tag_hard_rejects_anchored_edit_without_tag() {
    let fs = InMemoryFilesystem::new([(PATH, "a\nb\n")]);
    let snapshots = InMemorySnapshotStore::default();
    let mut patcher = patcher(&fs, &snapshots);

    let err = apply_err(&mut patcher, &format!("[{PATH}]\nPUT 1-1:\n+X"));
    assert_matches("Missing hashline snapshot tag", &err.to_string());
}

#[test]
fn mandatory_tag_rejects_tagged_edit_on_missing_file() {
    let fs = InMemoryFilesystem::default();
    let snapshots = InMemorySnapshotStore::default();
    let mut patcher = patcher(&fs, &snapshots);

    let err = apply_err(&mut patcher, "[ghost.ts#1A2B]\nPUT >$:\n+c");
    assert_matches("(?is)File not found.*use the write tool", &err.to_string());
}

#[test]
fn mandatory_tag_applies_head_tail_insert_with_stale_tag_and_warns() {
    let content = "a\nb\n";
    let fs = InMemoryFilesystem::new([(PATH, content)]);
    let snapshots = InMemorySnapshotStore::default();
    let live = compute_file_hash(content);
    let stale = bogus_tag(&live, "0000", "FFFF");
    let mut patcher = patcher(&fs, &snapshots);

    let result = apply(&mut patcher, &format!("[{PATH}#{stale}]\nPUT >$:\n+c"));

    let section = &result.sections[0];
    assert_eq!(section.op, SectionOp::Update);
    assert_eq!(fs.get(PATH).as_deref(), Some("a\nb\nc\n"));
    assert!(
        section.warnings.iter().any(|w| w == HEADTAIL_DRIFT_WARNING),
        "{:?}",
        section.warnings
    );
}

#[test]
fn mandatory_tag_no_warning_when_head_tail_insert_carries_live_tag() {
    let content = "a\nb\n";
    let fs = InMemoryFilesystem::new([(PATH, content)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, content, None);
    let mut patcher = patcher(&fs, &snapshots);

    let result = apply(&mut patcher, &format!("[{PATH}#{tag}]\nPUT >$:\n+c"));

    let section = &result.sections[0];
    assert_eq!(section.op, SectionOp::Update);
    assert!(
        !section.warnings.iter().any(|w| w == HEADTAIL_DRIFT_WARNING),
        "{:?}",
        section.warnings
    );
}

// ---- Patcher seen-line provenance ----

const SEEN_CONTENT: &str = "l1\nl2\nl3\nl4\nl5\n";

#[test]
fn seen_lines_rejects_edit_anchored_on_undisplayed_line() {
    let fs = InMemoryFilesystem::new([(PATH, SEEN_CONTENT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = record_seen(&snapshots, PATH, SEEN_CONTENT, &[1, 2]);
    let mut patcher = patcher(&fs, &snapshots);

    let err = apply_err(&mut patcher, &format!("[{PATH}#{tag}]\nPUT 4-4:\n+L4"));
    assert_matches(r"never displayed \(it showed", &err.to_string());
    assert_eq!(fs.get(PATH).as_deref(), Some(SEEN_CONTENT));
}

#[test]
fn seen_lines_applies_edit_anchored_on_displayed_line() {
    let fs = InMemoryFilesystem::new([(PATH, SEEN_CONTENT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = record_seen(&snapshots, PATH, SEEN_CONTENT, &[1, 2]);
    let mut patcher = patcher(&fs, &snapshots);

    let result = apply(&mut patcher, &format!("[{PATH}#{tag}]\nPUT 2-2:\n+L2"));

    assert_eq!(result.sections[0].op, SectionOp::Update);
    assert_eq!(fs.get(PATH).as_deref(), Some("l1\nL2\nl3\nl4\nl5\n"));
}

#[test]
fn seen_lines_widen_when_same_content_is_reread() {
    let fs = InMemoryFilesystem::new([(PATH, SEEN_CONTENT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = record_seen(&snapshots, PATH, SEEN_CONTENT, &[1, 2]);
    record_seen(&snapshots, PATH, SEEN_CONTENT, &[4, 5]);
    let mut patcher = patcher(&fs, &snapshots);

    let result = apply(&mut patcher, &format!("[{PATH}#{tag}]\nPUT 4-4:\n+L4"));

    assert_eq!(result.sections[0].op, SectionOp::Update);
    assert_eq!(fs.get(PATH).as_deref(), Some("l1\nl2\nl3\nL4\nl5\n"));
}

#[test]
fn seen_lines_reveal_actual_content_and_unblock_same_tag_retry() {
    let fs = InMemoryFilesystem::new([(PATH, SEEN_CONTENT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = record_seen(&snapshots, PATH, SEEN_CONTENT, &[1, 2]);
    let mut patcher = patcher(&fs, &snapshots);

    let message = apply_err(&mut patcher, &format!("[{PATH}#{tag}]\nPUT 4-4:\n+L4")).to_string();
    assert_matches(r"never displayed \(it showed", &message);
    assert!(
        message.contains("Actual file content at those lines:"),
        "{message}"
    );
    assert!(message.contains("4:l4"), "{message}");
    assert_eq!(fs.get(PATH).as_deref(), Some(SEEN_CONTENT));

    let result = apply(&mut patcher, &format!("[{PATH}#{tag}]\nPUT 4-4:\n+L4"));
    assert_eq!(result.sections[0].op, SectionOp::Update);
    assert_eq!(fs.get(PATH).as_deref(), Some("l1\nl2\nl3\nL4\nl5\n"));
}

#[test]
fn seen_lines_truncate_reveal_at_cap_and_direct_tail_to_range_reread() {
    let big_content: String = (1..=200).map(|i| format!("l{i}\n")).collect();
    let fs = InMemoryFilesystem::new([(PATH, big_content.as_str())]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = record_seen(&snapshots, PATH, &big_content, &[1]);
    let mut patcher = patcher(&fs, &snapshots);

    let dels = (0..60)
        .map(|i| format!("CUT {}", 100 + i))
        .collect::<Vec<_>>()
        .join("\n");
    let input = format!("[{PATH}#{tag}]\n{dels}");
    let message = apply_err(&mut patcher, &input).to_string();
    assert!(
        message.contains("Preview of the actual file content at the first 40 unseen line(s)"),
        "{message}"
    );
    assert!(message.contains("100:l100"), "{message}");
    assert!(message.contains("139:l139"), "{message}");
    assert!(!message.contains("140:l140"), "{message}");
    assert_matches(&format!("{PATH}:100-159"), &message);
    assert_eq!(fs.get(PATH), Some(big_content.clone()));

    let retry_message = apply_err(&mut patcher, &input).to_string();
    assert!(
        retry_message.contains("Preview of the actual file content at the first 40 unseen line(s)"),
        "{retry_message}"
    );
    assert!(retry_message.contains("100:l100"), "{retry_message}");
    assert!(retry_message.contains("139:l139"), "{retry_message}");
    assert!(!retry_message.contains("140:l140"), "{retry_message}");
    assert_eq!(fs.get(PATH), Some(big_content));
}

#[test]
fn seen_lines_column_clip_wide_reveals_and_keep_merge_gate_closed() {
    let wide = "a".repeat(4096);
    let wide_content = format!("l1\n{wide}\nl3\nl4\n");
    let fs = InMemoryFilesystem::new([(PATH, wide_content.as_str())]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = record_seen(&snapshots, PATH, &wide_content, &[1]);
    let mut patcher = patcher(&fs, &snapshots);
    let input = format!("[{PATH}#{tag}]\nPUT 2-3:\n+X\n+Y");
    let over_cap = "a".repeat(513);

    let message = apply_err(&mut patcher, &input).to_string();
    assert!(
        message.contains("Preview of the actual file content at the first 2 unseen line(s)"),
        "{message}"
    );
    assert_matches("2:a{512}…", &message);
    assert!(!message.contains(&over_cap), "{message}");
    assert!(message.contains("3:l3"), "{message}");
    assert_matches(&format!("{PATH}:2-3"), &message);
    assert_eq!(fs.get(PATH), Some(wide_content.clone()));

    let retry_message = apply_err(&mut patcher, &input).to_string();
    assert!(
        retry_message.contains("Preview of the actual file content at the first 2 unseen line(s)"),
        "{retry_message}"
    );
    assert_matches("2:a{512}…", &retry_message);
    assert!(!retry_message.contains(&over_cap), "{retry_message}");
    assert_eq!(fs.get(PATH), Some(wide_content));
}

#[test]
fn seen_lines_skip_check_when_none_recorded() {
    let fs = InMemoryFilesystem::new([(PATH, SEEN_CONTENT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(PATH, SEEN_CONTENT, None);
    let mut patcher = patcher(&fs, &snapshots);

    let result = apply(&mut patcher, &format!("[{PATH}#{tag}]\nPUT 4-4:\n+L4"));

    assert_eq!(result.sections[0].op, SectionOp::Update);
}

// ---- Patcher tag-based path recovery ----

const NESTED: &str = "pkg/test/file.ts";
const RECOVERY_CONTENT: &str = "one\ntwo\nthree\n";

/// Refuses tag-based path recovery.
struct NoRecoveryFs(InMemoryFilesystem);

impl Filesystem for NoRecoveryFs {
    fn read_text(&self, path: &str) -> HlResult<String> {
        self.0.read_text(path)
    }

    fn write_text(&self, path: &str, content: &str) -> HlResult<WriteResult> {
        self.0.write_text(path, content)
    }

    fn allow_tag_path_recovery(&self, _authored: &str, _resolved: &str) -> bool {
        false
    }
}

/// Write gate rejecting `blocked` (every path when `None`).
struct GatedFs {
    inner: InMemoryFilesystem,
    blocked: Option<&'static str>,
}

impl Filesystem for GatedFs {
    fn read_text(&self, path: &str) -> HlResult<String> {
        self.inner.read_text(path)
    }

    fn preflight_write(&self, path: &str, _file_op: Option<&FileOp>) -> HlResult<()> {
        match self.blocked {
            Some(blocked) if blocked != path => Ok(()),
            _ => Err(HashlineError::msg("write gate: read-only")),
        }
    }

    fn write_text(&self, path: &str, content: &str) -> HlResult<WriteResult> {
        self.inner.write_text(path, content)
    }
}

#[test]
fn path_recovery_redirects_bare_filename_to_tagged_full_path() {
    let fs = InMemoryFilesystem::new([(NESTED, RECOVERY_CONTENT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(NESTED, RECOVERY_CONTENT, None);
    let mut patcher = patcher(&fs, &snapshots);

    let result = apply(&mut patcher, &format!("[file.ts#{tag}]\nPUT 2-2:\n+TWO"));

    let section = &result.sections[0];
    assert_eq!(section.op, SectionOp::Update);
    assert_eq!(section.path, NESTED);
    assert_eq!(fs.get(NESTED).as_deref(), Some("one\nTWO\nthree\n"));
    assert!(
        section
            .warnings
            .iter()
            .any(|w| w.contains("does not exist") && w.contains(NESTED)),
        "{:?}",
        section.warnings
    );
}

#[test]
fn path_recovery_declines_when_filename_differs() {
    let fs = InMemoryFilesystem::new([(NESTED, RECOVERY_CONTENT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(NESTED, RECOVERY_CONTENT, None);
    let mut patcher = patcher(&fs, &snapshots);

    let err = apply_err(&mut patcher, &format!("[other.ts#{tag}]\nPUT 2-2:\n+TWO"));
    assert_matches("File not found", &err.to_string());
    assert_eq!(fs.get(NESTED).as_deref(), Some(RECOVERY_CONTENT));
}

#[test]
fn path_recovery_declines_when_tag_matches_no_snapshot() {
    let fs = InMemoryFilesystem::new([(NESTED, RECOVERY_CONTENT)]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(NESTED, RECOVERY_CONTENT, None);
    let bogus = bogus_tag(&tag, "FFFF", "0000");
    let mut patcher = patcher(&fs, &snapshots);

    let err = apply_err(&mut patcher, &format!("[file.ts#{bogus}]\nPUT 2-2:\n+TWO"));
    assert_matches("File not found", &err.to_string());
}

#[test]
fn path_recovery_declines_when_two_files_share_filename_and_tag() {
    let fs = InMemoryFilesystem::new([
        ("a/file.ts", RECOVERY_CONTENT),
        ("b/file.ts", RECOVERY_CONTENT),
    ]);
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record("a/file.ts", RECOVERY_CONTENT, None);
    snapshots.record("b/file.ts", RECOVERY_CONTENT, None);
    let mut patcher = patcher(&fs, &snapshots);

    let err = apply_err(&mut patcher, &format!("[file.ts#{tag}]\nPUT 2-2:\n+TWO"));
    assert_matches("File not found", &err.to_string());
    assert_eq!(fs.get("a/file.ts").as_deref(), Some(RECOVERY_CONTENT));
    assert_eq!(fs.get("b/file.ts").as_deref(), Some(RECOVERY_CONTENT));
}

#[test]
fn path_recovery_respects_filesystem_refusing_recovery() {
    let fs = NoRecoveryFs(InMemoryFilesystem::new([(NESTED, RECOVERY_CONTENT)]));
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(NESTED, RECOVERY_CONTENT, None);
    let mut patcher = patcher(&fs, &snapshots);

    let err = apply_err(&mut patcher, &format!("[file.ts#{tag}]\nPUT 2-2:\n+TWO"));
    assert_matches("File not found", &err.to_string());
    assert_eq!(fs.0.get(NESTED).as_deref(), Some(RECOVERY_CONTENT));
}

#[test]
fn path_recovery_runs_write_gate_on_recovered_path() {
    let fs = GatedFs {
        inner: InMemoryFilesystem::new([(NESTED, RECOVERY_CONTENT)]),
        blocked: Some("file.ts"),
    };
    let snapshots = InMemorySnapshotStore::default();
    let tag = snapshots.record(NESTED, RECOVERY_CONTENT, None);
    let mut patcher = patcher(&fs, &snapshots);

    let result = apply(&mut patcher, &format!("[file.ts#{tag}]\nPUT 2-2:\n+TWO"));
    assert_eq!(result.sections[0].path, NESTED);
    assert_eq!(fs.inner.get(NESTED).as_deref(), Some("one\nTWO\nthree\n"));
}

#[test]
fn path_recovery_write_gate_wins_over_not_found_on_unrecoverable_path() {
    let fs = GatedFs {
        inner: InMemoryFilesystem::new([(NESTED, RECOVERY_CONTENT)]),
        blocked: None,
    };
    let snapshots = InMemorySnapshotStore::default();
    let mut patcher = patcher(&fs, &snapshots);

    let err = apply_err(&mut patcher, "[file.ts#ABCD]\nPUT 1-1:\n+X");
    assert_matches("write gate", &err.to_string());
}
