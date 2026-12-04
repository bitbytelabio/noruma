//! Ports of omp's apply-patch suites (`test/core/apply-patch*.test.ts`), one file per suite.

mod apply_patch;
mod apply_patch_adversarial;
mod apply_patch_multi_file;
mod apply_patch_regression;

use std::path::PathBuf;

use super::{ApplyPatchOptions, ApplyPatchResult, Operation, OsFileSystem, PatchError, PatchInput};
use crate::edit::test_support::TestDir;

/// A scratch working directory the engine applies into through the real filesystem.
pub(super) struct Sandbox {
    pub dir: TestDir,
}

impl Sandbox {
    pub fn new(name: &str) -> Self {
        Sandbox {
            dir: TestDir::new(name),
        }
    }

    pub fn path(&self, rel: &str) -> PathBuf {
        self.dir.path(rel)
    }

    pub fn write(&self, rel: &str, body: &str) {
        self.dir.write(rel, body);
    }

    pub fn read(&self, rel: &str) -> String {
        self.dir.read(rel)
    }

    pub fn exists(&self, rel: &str) -> bool {
        self.dir.exists(rel)
    }

    pub fn options(&self) -> ApplyPatchOptions {
        ApplyPatchOptions::new(&self.dir.root)
    }

    pub fn apply(&self, input: &PatchInput) -> Result<ApplyPatchResult, PatchError> {
        self.apply_with(input, &self.options())
    }

    pub fn apply_with(
        &self,
        input: &PatchInput,
        options: &ApplyPatchOptions,
    ) -> Result<ApplyPatchResult, PatchError> {
        super::apply_patch(input, options, &mut OsFileSystem)
    }

    /// Applies an update of `path` with `diff`.
    pub fn update(&self, path: &str, diff: &str) -> Result<ApplyPatchResult, PatchError> {
        self.apply(&update(path, diff))
    }
}

pub(super) fn update(path: &str, diff: &str) -> PatchInput {
    PatchInput {
        path: path.into(),
        op: Operation::Update,
        rename: None,
        diff: Some(diff.into()),
    }
}

pub(super) fn update_rename(path: &str, rename: &str, diff: &str) -> PatchInput {
    PatchInput {
        rename: Some(rename.into()),
        ..update(path, diff)
    }
}

pub(super) fn create(path: &str, diff: &str) -> PatchInput {
    PatchInput {
        path: path.into(),
        op: Operation::Create,
        rename: None,
        diff: Some(diff.into()),
    }
}

pub(super) fn delete(path: &str) -> PatchInput {
    PatchInput {
        path: path.into(),
        op: Operation::Delete,
        rename: None,
        diff: None,
    }
}
