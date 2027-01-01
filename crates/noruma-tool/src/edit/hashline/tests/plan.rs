//! Acceptance cases from the port plan: the `prompt.md` examples, recovery, the seen-line
//! guard, and the tool end to end.

use crate::edit::env::EditEnv;
use crate::edit::hashline::format::{compute_file_hash, split_addressable_file_lines};
use crate::edit::hashline::fs::InMemoryFilesystem;
use crate::edit::hashline::input::Patch;
use crate::edit::hashline::messages::{
    EMPTY_PUT_AUTO_CUT_WARNING, RECOVERY_EXTERNAL_WARNING, RECOVERY_LINE_REMAP_WARNING,
};
use crate::edit::hashline::patcher::{Patcher, PatcherApplyResult, PatcherOptions, SectionOp};
use crate::edit::hashline::snapshots::InMemorySnapshotStore;
use crate::edit::hashline::syntax::resolve_block;
use crate::edit::hashline::types::{
    BlockOp, BlockResolution, BlockResolver, Clipboard, HashlineError, HlResult, SplitOptions,
};
use crate::edit::settings::EditSettings;
use crate::edit::test_support::{TestDir, call};
use crate::edit::write::snap_key;
use crate::tool::ToolResult;

const GREET: &str =
    "def greet(name):\n    msg = \"Hello, \" + name\n    print(msg)\ngreet(\"world\")\n";

/// Records `text` for `path` with every line displayed, like a full `Read`.
fn read_all(store: &InMemorySnapshotStore, path: &str, text: &str) -> String {
    let n = split_addressable_file_lines(text).len();
    store.record(path, text, Some(&mut (1..=n)))
}

fn apply(
    fs: &InMemoryFilesystem,
    store: &InMemorySnapshotStore,
    clipboard: &mut Clipboard,
    input: &str,
) -> HlResult<PatcherApplyResult> {
    let patch = Patch::parse(input, &SplitOptions::default())?;
    let resolver: &BlockResolver = &resolve_block;
    Patcher::new(PatcherOptions {
        fs,
        snapshots: store,
        block_resolver: Some(resolver),
        enforce_seen_lines: true,
        clipboard: Some(clipboard),
    })
    .apply(&patch)
}

fn setup(files: &[(&str, &str)]) -> (InMemoryFilesystem, InMemorySnapshotStore, Vec<String>) {
    let fs = InMemoryFilesystem::new(files.iter().copied());
    let store = InMemorySnapshotStore::default();
    let tags = files.iter().map(|(p, t)| read_all(&store, p, t)).collect();
    (fs, store, tags)
}

#[test]
fn prompt_example_edit_then_move() {
    let (fs, store, tags) = setup(&[("greet.py", GREET)]);
    let input = format!(
        "[greet.py#{}]\nPUT 1.=3:\n+def greet(name):\n+    print(f\"Hi, {{name}}\")\nMV lib/greet.py\n",
        tags[0]
    );
    let out = apply(&fs, &store, &mut Clipboard::default(), &input).expect("applies");
    let expected = "def greet(name):\n    print(f\"Hi, {name}\")\ngreet(\"world\")\n";
    assert_eq!(fs.get("greet.py"), None);
    assert_eq!(fs.get("lib/greet.py").as_deref(), Some(expected));
    let section = &out.sections[0];
    assert_eq!(section.op, SectionOp::Update);
    assert_eq!(section.move_dest.as_deref(), Some("lib/greet.py"));
    assert_eq!(
        section.header,
        format!("[lib/greet.py#{}]", compute_file_hash(expected))
    );
    assert!(
        store.head("greet.py").is_none(),
        "history relocated to the destination"
    );
}

#[test]
fn prompt_example_markdown_bullets_insert_after_line_2() {
    let plan = "# Plan\n\nintro\n";
    let (fs, store, tags) = setup(&[("PLAN.md", plan)]);
    let input = format!(
        "[PLAN.md#{}]\nPUT >2:\n+- task\n+  - nested task\n",
        tags[0]
    );
    let out = apply(&fs, &store, &mut Clipboard::default(), &input).expect("applies");
    assert_eq!(
        fs.get("PLAN.md").as_deref(),
        Some("# Plan\n\n- task\n  - nested task\nintro\n")
    );
    assert!(
        out.sections[0].warnings.is_empty(),
        "{:?}",
        out.sections[0].warnings
    );
}

#[test]
fn prompt_example_cross_file_move_via_named_register() {
    let (fs, store, tags) = setup(&[("greet.py", GREET), ("other.py", "x = 1\n")]);
    let input = format!(
        "[greet.py#{}]\nCUT 1* @fn\n[other.py#{}]\nPUT <1 @fn\n",
        tags[0], tags[1]
    );
    let mut clipboard = Clipboard::default();
    let out = apply(&fs, &store, &mut clipboard, &input).expect("applies");
    assert_eq!(fs.get("greet.py").as_deref(), Some("greet(\"world\")\n"));
    assert_eq!(
        fs.get("other.py").as_deref(),
        Some("def greet(name):\n    msg = \"Hello, \" + name\n    print(msg)\nx = 1\n")
    );
    assert_eq!(out.sections[0].op, SectionOp::Update);
    assert_eq!(
        out.sections[0].block_resolutions,
        [BlockResolution {
            anchor_line: 1,
            start: 1,
            end: 3,
            op: BlockOp::Cut
        }]
    );
    assert_eq!(
        clipboard.named["fn"].len(),
        3,
        "named register persists to the host"
    );
}

#[test]
fn prompt_example_decorated_block_replace() {
    let svc = "@cache\ndef load(key):\n    return db[key]\n\nload(1)\n";
    let (fs, store, tags) = setup(&[("svc.py", svc)]);
    let input = format!(
        "[svc.py#{}]\nPUT 1*:\n+@cache\n+def load(key):\n+    return store[key]\n",
        tags[0]
    );
    let out = apply(&fs, &store, &mut Clipboard::default(), &input).expect("applies");
    assert_eq!(
        fs.get("svc.py").as_deref(),
        Some("@cache\ndef load(key):\n    return store[key]\n\nload(1)\n")
    );
    assert_eq!(out.sections[0].block_resolutions[0].end, 3);
}

#[test]
fn stale_tag_recovers_through_snapshot_or_rejects() {
    let original = "a\nb\nc\nd\ne\n";
    let (fs, store, tags) = setup(&[("f.txt", original)]);
    let edit = format!("[f.txt#{}]\nPUT 2.=2:\n+B\n", tags[0]);

    // Unrelated external change below the anchor: same line numbers, external banner.
    fs.set("f.txt", "a\nb\nc\nd\nE\n");
    let out = apply(&fs, &store, &mut Clipboard::default(), &edit).expect("recovers");
    assert_eq!(fs.get("f.txt").as_deref(), Some("a\nB\nc\nd\nE\n"));
    assert_eq!(out.sections[0].warnings, [RECOVERY_EXTERNAL_WARNING]);

    // A line inserted above the anchor: anchors remap by one.
    let (fs, store, tags) = setup(&[("f.txt", original)]);
    let edit = format!("[f.txt#{}]\nPUT 2.=2:\n+B\n", tags[0]);
    fs.set("f.txt", "NEW\na\nb\nc\nd\ne\n");
    let out = apply(&fs, &store, &mut Clipboard::default(), &edit).expect("recovers");
    assert_eq!(fs.get("f.txt").as_deref(), Some("NEW\na\nB\nc\nd\ne\n"));
    assert_eq!(out.sections[0].warnings, [RECOVERY_LINE_REMAP_WARNING]);

    // The anchored line itself changed: recovery declines and the mismatch names it.
    let changed = "a\nX\nc\nd\ne\n";
    fs.set("f.txt", changed);
    let err = apply(&fs, &store, &mut Clipboard::default(), &edit).expect_err("mismatch");
    assert!(matches!(err, HashlineError::Mismatch(ref d) if d.hash_recognized));
    assert_eq!(
        err.to_string(),
        format!(
            "Edit rejected for f.txt: file changed between read and edit.\nSection is bound to #{}, but the current file hashes to #{}. If a prior edit in this session modified this file, copy the [path#newhash] header from that edit's response; otherwise re-read the file with `Read` to refresh the tag before retrying.\n\n 1:a\n*2:X\n 3:c\n 4:d",
            tags[0],
            compute_file_hash(changed)
        )
    );
    assert_eq!(fs.get("f.txt").as_deref(), Some(changed));
}

#[test]
fn unseen_lines_are_rejected_with_their_content() {
    let text: String = (1..=60).map(|i| format!("line{i}\n")).collect();
    let fs = InMemoryFilesystem::new([("big.txt", text.as_str())]);
    let store = InMemorySnapshotStore::default();
    let tag = store.record("big.txt", &text, Some(&mut (1..=10)));
    let edit = format!("[big.txt#{tag}]\nPUT 50.=50:\n+X\n");
    let err = apply(&fs, &store, &mut Clipboard::default(), &edit).expect_err("unseen");
    assert_eq!(
        err.to_string(),
        format!(
            "This edit anchors to lines 50 of big.txt that [big.txt#{tag}] never displayed (it showed a partial range, a search hit, or a folded summary). Actual file content at those lines:\n  50:line50\nVerify the content matches what you intend to touch, then re-issue the edit with the same [path#tag] header — a straight retry now succeeds without a re-read. If the content does NOT match, fix your line numbers."
        )
    );
    assert_eq!(fs.get("big.txt").as_deref(), Some(text.as_str()));
    // The revealed line joined the seen set, so the same patch now applies.
    apply(&fs, &store, &mut Clipboard::default(), &edit).expect("retry applies");
    assert!(
        fs.get("big.txt")
            .expect("exists")
            .contains("line49\nX\nline51\n")
    );
}

#[test]
fn empty_put_body_is_a_cut() {
    let (fs, store, tags) = setup(&[("w.txt", "a\nb\nc\nd\ne\nf\n")]);
    let edit = format!("[w.txt#{}]\nPUT 4.=4:\n", tags[0]);
    let out = apply(&fs, &store, &mut Clipboard::default(), &edit).expect("applies");
    assert_eq!(fs.get("w.txt").as_deref(), Some("a\nb\nc\ne\nf\n"));
    assert_eq!(out.sections[0].warnings, [EMPTY_PUT_AUTO_CUT_WARNING]);
}

#[test]
fn markdown_fence_requires_empty_suffix() {
    let (fs, store, tags) = setup(&[("doc.md", "## A\n~~~text\n~~~js\n~~~\n## B\nkeep\n")]);
    let edit = format!("[doc.md#{}]\nPUT 1*:\n+## A\n+new", tags[0]);
    apply(&fs, &store, &mut Clipboard::default(), &edit).unwrap();
    assert_eq!(fs.get("doc.md").as_deref(), Some("## A\nnew\n## B\nkeep\n"));
}
#[test]
fn markdown_heading_block_replaces_whole_section() {
    let doc = "# T\n\n## A\n\ntext a\n\n### A1\n\nmore\n\n## B\n\ntext b\n";
    let (fs, store, tags) = setup(&[("doc.md", doc)]);
    let edit = format!("[doc.md#{}]\nPUT 3*:\n+## A\n+\n+replaced\n", tags[0]);
    let out = apply(&fs, &store, &mut Clipboard::default(), &edit).expect("applies");
    assert_eq!(
        fs.get("doc.md").as_deref(),
        Some("# T\n\n## A\n\nreplaced\n\n## B\n\ntext b\n")
    );
    assert_eq!(out.sections[0].op, SectionOp::Update);
    assert_eq!(
        out.sections[0].block_resolutions,
        [BlockResolution {
            anchor_line: 3,
            start: 3,
            end: 9,
            op: BlockOp::Replace
        }]
    );
}

fn output(r: &ToolResult) -> String {
    r.flatten()
}

#[tokio::test]
async fn edit_tool_end_to_end_chains_and_moves() {
    let dir = TestDir::new("hashline-edit");
    let before = "fn main() {\n    let x = 1;\n}\n";
    dir.write("a.rs", before);
    let env = EditEnv::new(EditSettings::default(), None);
    let tool = crate::edit::hashline::tool::hashline_edit_tool(&env);
    let key = snap_key(&dir.path("a.rs"));
    let tag = env.snapshots.record(&key, before, Some(&mut (1..=3)));

    let res = call(
        &tool,
        &dir,
        serde_json::json!({ "input": format!("[a.rs#{tag}]\nPUT 2.=2:\n+    let x = 2;\n") }),
    )
    .await;
    let after = "fn main() {\n    let x = 2;\n}\n";
    let new_tag = compute_file_hash(after);
    assert!(!res.is_error, "{}", output(&res));
    assert_eq!(dir.read("a.rs"), after);
    assert_eq!(
        output(&res),
        format!("[a.rs#{new_tag}]\n1:fn main() {{\n2:    let x = 2;\n3:}}")
    );

    // The response tag chains straight into the next edit, which also moves the file.
    let res = call(
        &tool,
        &dir,
        serde_json::json!({ "input": format!("[a.rs#{new_tag}]\nPUT >3:\n+// end\nMV src/b.rs\n") }),
    )
    .await;
    assert!(!res.is_error, "{}", output(&res));
    assert!(!dir.exists("a.rs"));
    assert_eq!(dir.read("src/b.rs"), format!("{after}// end\n"));
    assert!(output(&res).starts_with("[src/b.rs#"), "{}", output(&res));

    // A stale tag is an error and leaves the file untouched.
    let res = call(
        &tool,
        &dir,
        serde_json::json!({ "input": "[src/b.rs#1A2B]\nPUT 1.=1:\n+x\n" }),
    )
    .await;
    assert!(res.is_error);
    assert!(
        output(&res)
            .starts_with("Edit rejected for src/b.rs: hash #1A2B is not from this session.")
    );
    assert_eq!(dir.read("src/b.rs"), format!("{after}// end\n"));
}
