//! Autolearn controller, prompt-cache-preserving detached capture, isolated managed-skills store,
//! and `manage_skill` / `learn` tools for `noruma`.

pub mod capture;
pub mod config;
pub mod controller;
pub mod error;
pub mod managed_skills;
pub mod prompts;
pub mod tools;

pub use capture::{
    CaptureSnapshot, RefusedCaptureTool, build_capture_registry, is_capture_tool, run_capture_turn,
};
pub use config::{
    AutoLearnSettings, DEFAULT_MAX_CAPTURE_TURNS, DEFAULT_MIN_TOOL_CALLS, LiveAutoLearnSettings,
};
pub use controller::{AutoLearnController, CaptureExecutor, TurnEndSignal};
pub use error::{AutoLearnError, Result};
pub use managed_skills::{
    MAX_MANAGED_SKILL_BYTES, ManagedSkillStore, normalize_skill_name, render_managed_skill_file,
    sanitize_managed_description, to_skill_frontmatter,
};
pub use prompts::{
    AUTOLEARN_CAPTURE_REFUSED, AUTOLEARN_NUDGE_AUTOCONTINUE, render_autolearn_guidance,
    render_learn_prompt, render_manage_skill_prompt,
};
pub use tools::{RefreshSkillsFn, learn_tool, manage_skill_tool};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
