//! Configuration and live-mutable settings for `noruma-autolearn`.

use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use noruma_skill::default_managed_skills_dir;
use serde::{Deserialize, Serialize};

/// Default minimum completed tool calls in a single primary turn before automatic capture triggers.
pub const DEFAULT_MIN_TOOL_CALLS: usize = 5;
/// Default maximum turns allowed for a detached background capture run.
pub const DEFAULT_MAX_CAPTURE_TURNS: usize = 4;

/// Configuration mirroring OMP's `autolearn.*` settings (`enabled`, `autoContinue`, `minToolCalls`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoLearnSettings {
    /// Master toggle. Enables standing guidance, `manage_skill`, and `learn` (when a memory backend
    /// is active). Does NOT gate discovery of existing managed skills.
    pub enabled: bool,
    /// When `true`, runs a detached private background capture turn after eligible primary stops.
    /// When `false` (passive mode), relies only on standing system guidance so prompt caches stay intact.
    pub auto_continue: bool,
    /// Minimum completed tool calls in a single primary turn before capture becomes eligible.
    pub min_tool_calls: usize,
    /// Turn cap for a detached background capture run (default 4).
    pub max_capture_turns: usize,
    /// Isolated managed-skills directory (defaults to `$NORUMA_HOME/managed-skills`).
    pub managed_skills_dir: Option<PathBuf>,
}

impl Default for AutoLearnSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            auto_continue: false,
            min_tool_calls: DEFAULT_MIN_TOOL_CALLS,
            max_capture_turns: DEFAULT_MAX_CAPTURE_TURNS,
            managed_skills_dir: None,
        }
    }
}

impl AutoLearnSettings {
    #[must_use]
    pub fn resolved_managed_dir(&self) -> PathBuf {
        self.managed_skills_dir
            .clone()
            .unwrap_or_else(|| default_managed_skills_dir(None))
    }
}

/// Thread-safe live settings handle read dynamically by [`crate::controller::AutoLearnController`]
/// at every turn end so hosts can toggle autolearn mid-session.
#[derive(Clone, Debug, Default)]
pub struct LiveAutoLearnSettings {
    inner: Arc<RwLock<AutoLearnSettings>>,
}

impl LiveAutoLearnSettings {
    #[must_use]
    pub fn new(settings: AutoLearnSettings) -> Self {
        Self {
            inner: Arc::new(RwLock::new(settings)),
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> AutoLearnSettings {
        self.inner.read().expect("autolearn settings lock").clone()
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.inner.write().expect("autolearn settings lock").enabled = enabled;
    }

    pub fn set_auto_continue(&self, auto_continue: bool) {
        self.inner
            .write()
            .expect("autolearn settings lock")
            .auto_continue = auto_continue;
    }

    pub fn set_min_tool_calls(&self, min_tool_calls: usize) {
        self.inner
            .write()
            .expect("autolearn settings lock")
            .min_tool_calls = min_tool_calls;
    }

    pub fn update(&self, f: impl FnOnce(&mut AutoLearnSettings)) {
        let mut g = self.inner.write().expect("autolearn settings lock");
        f(&mut g);
    }
}

impl From<AutoLearnSettings> for LiveAutoLearnSettings {
    fn from(value: AutoLearnSettings) -> Self {
        Self::new(value)
    }
}
