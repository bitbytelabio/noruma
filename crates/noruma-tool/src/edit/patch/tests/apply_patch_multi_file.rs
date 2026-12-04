//! Port of `test/core/apply-patch-multi-file.test.ts`, run through noruma's `apply_patch`
//! tool. The tool commits atomically, so a failing section leaves every file untouched where
//! omp keeps the sections before it.

use crate::edit::env::EditEnv;
use crate::edit::settings::EditSettings;
use crate::edit::test_support::{TestDir, call};
use crate::tool::ToolResult;

async fn run(dir: &TestDir, patch: &str) -> ToolResult {
    let env = EditEnv::new(EditSettings::default(), None);
    let tool = &crate::edit::tools::apply_patch_tools(&env)[0];
    call(tool, dir, serde_json::json!({ "input": patch })).await
}

#[tokio::test]
async fn stops_at_first_per_file_failure_marks_error_and_skips_remaining_files() {
    let d = TestDir::new("omp-apply-patch-multi");
    d.write("a.txt", "a\n");
    let patch = "*** Begin Patch\n*** Update File: a.txt\n@@\n-a\n+A\n*** Update File: missing.txt\n@@\n-x\n+y\n*** Add File: c.txt\n+new content\n*** End Patch\n";
    let result = run(&d, patch).await;

    // Atomic: the section before the failure is not applied either.
    assert_eq!(d.read("a.txt"), "a\n");
    assert!(
        !d.exists("c.txt"),
        "sections after the failure must not apply"
    );
    assert!(result.is_error);
    let text = result.flatten();
    assert!(text.contains("missing.txt"), "{text}");
    assert!(text.contains("c.txt"), "{text}");
    assert!(text.contains("NOT applied"), "{text}");
}

#[tokio::test]
async fn all_success_multi_file_apply_patch_does_not_set_is_error() {
    let d = TestDir::new("omp-apply-patch-multi");
    d.write("a.txt", "a\n");
    d.write("b.txt", "b\n");
    let patch = "*** Begin Patch\n*** Update File: a.txt\n@@\n-a\n+A\n*** Update File: b.txt\n@@\n-b\n+B\n*** End Patch\n";
    let result = run(&d, patch).await;

    assert!(!result.is_error, "{}", result.flatten());
    assert_eq!(d.read("a.txt"), "A\n");
    assert_eq!(d.read("b.txt"), "B\n");
    assert_eq!(
        result.flatten(),
        "Success. Updated the following files:\nM a.txt\nM b.txt"
    );
}
