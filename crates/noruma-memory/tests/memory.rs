//! Memory store and tools integration tests.

use std::sync::Arc;

use futures::executor::block_on;
use noruma_llm::context::Ctx;
use noruma_memory::memory::{Memory, MemoryKind, Store};
use noruma_memory::tools::{recall_tool, record_tool};
use noruma_tool::tool::ToolContext;
use serde_json::value::RawValue;

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("noruma-memory-test-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).expect("create temp dir");
    p
}

#[test]
fn save_scan_read_relevant() {
    let dir = temp_dir("ssrr");
    let s = Store::new(&dir);
    let mk = |n: &str, d: &str, k: MemoryKind, c: &str| Memory {
        name: n.into(),
        description: d.into(),
        kind: Some(k),
        content: c.into(),
        ..Memory::default()
    };
    s.save(&mk(
        "User Role",
        "the user's job",
        MemoryKind::User,
        "The user is a Rust backend engineer.",
    ))
    .expect("save");
    s.save(&mk(
        "Test Policy",
        "how to test",
        MemoryKind::Feedback,
        "Always run cargo test before claiming done.",
    ))
    .expect("save");
    assert_eq!(s.scan().expect("scan").len(), 2);
    let m = s.read("User Role").expect("read");
    assert_eq!(m.kind, Some(MemoryKind::User));
    assert!(m.content.contains("backend engineer"));
    let idx = s.index();
    assert!(idx.contains("[User Role](user-role.md)") && idx.contains("Test Policy"));
    let rel = s.relevant("what is the user's role and job", 5);
    assert_eq!(rel.first().map(|m| m.name.as_str()), Some("User Role"));
    let data = std::fs::read_to_string(dir.join("user-role.md")).expect("file");
    assert!(data.starts_with("---\nname: User Role"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn memory_tools_share_the_store() {
    let dir = temp_dir("tools");
    let s = Arc::new(Store::new(&dir));
    let (rec, recall) = (record_tool(Arc::clone(&s)), recall_tool(Arc::clone(&s)));
    let ctx = Ctx::background();
    let tc = ToolContext::default();
    let input = RawValue::from_string(
        r#"{"name":"Deploy","description":"how to deploy","type":"project","content":"Deploy via make release."}"#.to_owned(),
    )
    .unwrap();
    let res = block_on(rec.call(&ctx, &input, Some(&tc))).expect("record");
    assert!(!res.is_error, "record: {}", res.flatten());
    let q = RawValue::from_string(r#"{"query":"how do I deploy"}"#.to_owned()).unwrap();
    let res = block_on(recall.call(&ctx, &q, None)).expect("recall");
    assert!(res.flatten().contains("make release"));
    let _ = std::fs::remove_dir_all(&dir);
}
