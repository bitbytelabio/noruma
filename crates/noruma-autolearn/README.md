# noruma-autolearn

Autolearn & Managed Skills subsystem for `noruma` (ported from `oh-my-pi`):
- `AutoLearnController` with 6-stage significance & safety gating and single-flight coalescing.
- Prompt-cache-preserving detached `CaptureRunner` (`RefusedCaptureTool` keeps identical tool schemas while refusing every tool except `learn` and `manage_skill`).
- Isolated `ManagedSkillStore` (`$NORUMA_HOME/managed-skills`) with path/symlink/hardlink/64KB guardrails and per-name serialization.
- `manage_skill` and `learn` tools integrated with `noruma-memory::MemoryBackend` and `noruma-skill::Registry`.
