//! Shared state behind the edit tools and the Read/Grep/Write hashline integration.

use std::path::Path;
use std::sync::{Arc, Mutex, RwLock};

use noruma_llm::provider::Provider;

use super::hashline::snapshots::InMemorySnapshotStore;
use super::hashline::types::Clipboard;
use super::settings::{EditMode, EditSettings};

/// Names of every tool an [`EditEnv`] can install; the session swaps these on model change.
pub const EDIT_FAMILY: [&str; 3] = ["Edit", "MultiEdit", "apply_patch"];

/// Callback notified with `(cleaned_path, pre_mutation_raw_bytes, unix_mode)` after a built-in
/// file mutation succeeds, carrying the exact bytes captured before disk writes began.
pub type PreWriteFn = Arc<dyn Fn(&Path, Option<&[u8]>, Option<u32>) + Send + Sync>;

/// Edit settings, the active mode, and per-session hashline state.
pub struct EditEnv {
    settings: EditSettings,
    mode: RwLock<EditMode>,
    pub(crate) snapshots: InMemorySnapshotStore,
    /// Named clipboard registers persist across hashline calls.
    pub(crate) clipboard: Mutex<Clipboard>,
    /// Provider for syntax auto-repair; `None` downgrades repair to a warning.
    repair: RwLock<Option<Arc<dyn Provider>>>,
    /// Optional pre-mutation file-snapshot observer (used by session checkpoints).
    pre_write: RwLock<Option<PreWriteFn>>,
}

impl EditEnv {
    /// Builds an env whose mode is resolved from `settings.selector`.
    pub fn new(settings: EditSettings, repair: Option<Arc<dyn Provider>>) -> Arc<EditEnv> {
        let mode = settings.resolve(&settings.selector);
        Arc::new(EditEnv {
            settings,
            mode: RwLock::new(mode),
            snapshots: InMemorySnapshotStore::default(),
            clipboard: Mutex::new(Clipboard::default()),
            repair: RwLock::new(repair),
            pre_write: RwLock::new(None),
        })
    }

    /// Installs or clears the pre-mutation file-snapshot observer.
    pub fn set_pre_write(&self, hook: Option<PreWriteFn>) {
        *self
            .pre_write
            .write()
            .expect("no code panics while holding the pre_write lock") = hook;
    }

    /// Returns `true` when a pre-mutation observer is installed.
    #[must_use]
    pub fn has_pre_write(&self) -> bool {
        self.pre_write
            .read()
            .expect("no code panics while holding the pre_write lock")
            .is_some()
    }

    /// Notifies the installed pre-mutation observer, if any.
    pub(crate) fn notify_pre_write(&self, path: &Path, before: Option<&[u8]>, mode: Option<u32>) {
        let hook = self
            .pre_write
            .read()
            .expect("no code panics while holding the pre_write lock")
            .clone();
        if let Some(f) = hook {
            f(path, before, mode);
        }
    }

    /// Clears only the hashline file-snapshot cache (e.g. after a workspace file rewind).
    pub fn clear_snapshots(&self) {
        self.snapshots.clear();
    }

    pub fn settings(&self) -> &EditSettings {
        &self.settings
    }

    /// Provider currently bound for syntax auto-repair.
    pub fn repair_provider(&self) -> Option<Arc<dyn Provider>> {
        self.repair
            .read()
            .expect("no code panics while holding the repair provider lock")
            .clone()
    }

    /// Rebinds the provider used for syntax auto-repair (e.g., on `Session::set_model`).
    pub fn set_repair_provider(&self, repair: Option<Arc<dyn Provider>>) {
        *self
            .repair
            .write()
            .expect("no code panics while holding the repair provider lock") = repair;
    }

    /// Clears per-session hashline snapshots and clipboard registers.
    pub fn reset(&self) {
        self.snapshots.clear();
        *self
            .clipboard
            .lock()
            .expect("no code panics while holding the clipboard lock") = Clipboard::default();
    }

    /// The edit variant currently installed.
    pub fn mode(&self) -> EditMode {
        *self
            .mode
            .read()
            .expect("no code panics while holding the mode lock")
    }

    /// Re-resolves the mode for `selector` (empty falls back to the settings selector).
    pub fn select(&self, selector: &str) -> EditMode {
        let sel = if selector.is_empty() {
            self.settings.selector.as_str()
        } else {
            selector
        };
        let mode = self.settings.resolve(sel);
        *self
            .mode
            .write()
            .expect("no code panics while holding the mode lock") = mode;
        mode
    }

    /// Whether Read/Grep/Write emit hashline tags.
    pub fn hashline(&self) -> bool {
        self.mode() == EditMode::Hashline
    }
}
