# noruma-autolearn

Autolearn controller, prompt-cache-preserving detached capture, isolated managed-skills store, and `manage_skill`/`learn` tools for `noruma`. Use it when a session should record durable lessons or reusable procedures into memory and managed skills without disturbing the main conversation's prompt cache.

## Main Types and Functions

- `AutoLearnSettings`, `LiveAutoLearnSettings` — configuration (`enabled`, `auto_continue`, `min_tool_calls`, `max_capture_turns`, `managed_skills_dir`) and thread-safe live handle
- `AutoLearnController`, `TurnEndSignal`, `CaptureExecutor` — per-turn tool counter, 6-step gating, and single-flight background capture coalescing
- `CaptureSnapshot`, `RefusedCaptureTool`, `build_capture_registry`, `run_capture_turn`, `is_capture_tool` — detached capture runner that preserves tool schemas byte-for-byte
- `ManagedSkillStore`, `normalize_skill_name`, `render_managed_skill_file`, `MAX_MANAGED_SKILL_BYTES` — isolated `$NORUMA_HOME/managed-skills/<name>/SKILL.md` store
- `manage_skill_tool`, `learn_tool`, `RefreshSkillsFn` — agent tools integrating with `noruma-memory::MemoryBackend` and `noruma-skill::Registry`

## Usage

```rust,no_run
use std::sync::Arc;
use noruma_autolearn::{
    AutoLearnController, AutoLearnSettings, LiveAutoLearnSettings, ManagedSkillStore,
    manage_skill_tool,
};

let settings = AutoLearnSettings {
    enabled: true,
    auto_continue: false,
    ..AutoLearnSettings::default()
};
let dir = settings.resolved_managed_dir();
let _controller = AutoLearnController::new(LiveAutoLearnSettings::new(settings));
let store = Arc::new(ManagedSkillStore::new(dir));
let _tool = manage_skill_tool(store, None, None);
```

## Limits and Rules

- Both `enabled` and `auto_continue` default to `false`. `DEFAULT_MIN_TOOL_CALLS = 5`; `DEFAULT_MAX_CAPTURE_TURNS = 4`.
- The 6-step gate in `AutoLearnController::on_turn_end` skips capture when: (1) the turn was aborted, (2) `enabled` is `false`, (3) completed tool calls are below `min_tool_calls`, (4) plan mode is active, (5) the turn started or ended in goal mode, or (6) `auto_continue` is `false` (passive mode).
- Only one background capture runs at a time; newer eligible stops coalesce into a single pending rerun. Per-turn counters reset on every `on_turn_end` regardless of gating outcome.
- During detached capture, `RefusedCaptureTool` wraps every tool except `learn` and `manage_skill`, preserving schemas for prompt-cache hits while refusing execution immediately with `AUTOLEARN_CAPTURE_REFUSED`.
- `learn` persists the memory lesson strictly before mutating any managed skill and does not call `refresh_skills`, keeping the active session's prompt-cache prefix intact. `manage_skill` calls `refresh_skills` after a successful write and refuses to shadow an authored skill on `create`.
- Managed skill names must match `^[a-z0-9][a-z0-9-]{0,63}$` after trim and ASCII lowercasing. Secrets are redacted from descriptions and bodies, and rendered `SKILL.md` files are capped at `MAX_MANAGED_SKILL_BYTES` (`64_000` bytes).
- `ManagedSkillStore` rejects symlinked roots, directories, and files, and on Unix `update` rejects non-regular files and hard-linked files (`nlink > 1`). Writes are serialized per normalized skill name.
