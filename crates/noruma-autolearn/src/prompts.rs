//! System, capture, and tool prompt templates aligned with `can1357/oh-my-pi`.

use std::path::Path;

/// Exact tool refusal reply returned for every tool other than `learn` / `manage_skill` during a
/// detached auto-learn capture turn (preserving prompt-cache prefix compatibility).
pub const AUTOLEARN_CAPTURE_REFUSED: &str = "This tool is not available during an auto-learn capture turn, and nothing was run. Use `learn` or `manage_skill` to capture something reusable, or stop.";

/// Terminal prompt appended to the detached capture turn snapshot.
pub const AUTOLEARN_NUDGE_AUTOCONTINUE: &str = r#"This is an automated background auto-learn capture turn — NOT a user reply, approval, or continuation request. Do not answer the user or run repository commands.

Review the turn that just completed:
- If you uncovered a durable, reusable lesson (a non-obvious fix, project convention, constraint, or pitfall), capture it sparingly with `learn`.
- If you discovered a repeatable multi-step procedure worth codifying as a managed skill, capture or enhance it with `manage_skill` (or via `learn.skill`).
- Capture only genuinely reusable signal — prefer enhancing an existing managed skill over creating near-duplicates.
- If nothing is worth capturing, stop immediately without calling any tools."#;

/// Renders the standing system-prompt guidance appended when `autolearn.enabled` is true.
#[must_use]
pub fn render_autolearn_guidance(managed_dir: &Path) -> String {
    let dir = managed_dir.display();
    format!(
        "`manage_skill`: build reusable managed-skill library.\n\
Managed skills: `SKILL.md` in isolated `{dir}`; surfaced in future sessions like other skills.\n\n\
For repeatable procedures worth codifying—setup sequences, debugging recipes, project-specific workflows—use `manage_skill` to `create` | `update` | `delete`.\n\
Isolation: managed skills ONLY writable skills. NEVER edit user-authored skills in `~/.noruma/skills`, `~/.omp/agent/skills`, or `.noruma/skills`.\n\
Capture sparingly, specifically: skill requires reuse; prefer enhancing existing managed skill to creating near-duplicate."
    )
}

/// Renders the model-facing prompt for `manage_skill`.
#[must_use]
pub fn render_manage_skill_prompt(managed_dir: &Path) -> String {
    let dir = managed_dir.display();
    format!(
        "Managed skill: `SKILL.md` in isolated `{dir}`; surfaced as a normal skill in future sessions.\n\n\
Use: repeatable procedures worth codifying — setup sequence, debugging recipe, project-specific workflow.\n\
User-authored skills separate; tool NEVER edits them.\n\n\
- `action: \"create\"` — fails if skill exists.\n\
- `action: \"update\"` — overwrites body; fails if skill absent.\n\
- `action: \"delete\"` — fails if skill absent.\n\n\
`name`: kebab-case (lowercase letters, digits, hyphens).\n\
`description`: specific; drives discovery.\n\
No frontmatter in `body`; generated from `name` and `description`."
    )
}

/// Renders the model-facing prompt for `learn`.
#[must_use]
pub fn render_learn_prompt(managed_dir: &Path, global_scope: bool) -> String {
    let dir = managed_dir.display();
    let global_clause = if global_scope {
        "`scope: global` stores a lesson in the shared bank every project recalls; reserve it for cross-project lessons.\n"
    } else {
        ""
    };
    format!(
        "Capture reusable lessons in long-term memory; optionally mint/enhance a managed skill in the same call.\n\n\
Use after solving insight likely to pay off again: a non-obvious fix, discovered project convention, or workflow that worked.\n\n\
{global_clause}`skill` optional; provide only for a repeatable procedure worth codifying as `SKILL.md`, not a fact. \
Managed skills: isolated `{dir}`; surfaced as normal skills next session; NEVER touch user-authored skills. \
Frontmatter: generated from `name` and `description`.\n\n\
Capture sparingly, specifically: one strong reusable lesson > several vague ones."
    )
}
