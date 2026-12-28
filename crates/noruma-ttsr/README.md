# noruma-ttsr

Pure-Rust **Time-Traveling Stream Rules (TTSR)** engine and **3-bucket rule pipeline** (`TTSR` / `alwaysApply` / `rulebook`) for `noruma`, modeled after `oh-my-pi` (`omp`).

## Capabilities

- **YAML frontmatter rule parsing** (`condition`, `promptCondition`, legacy `ttsr_trigger`/`ttsrTrigger`, `scope`, `globs`, `alwaysApply`, `agents`, `interruptMode`, `repeatMode`, `enabled`, `applyTo`).
- **Multi-source discovery** with deterministic name-based precedence: `.noruma/rules`, `.omp/rules`, `.agent(s)/rules`, `.cursor/rules`, `.windsurf/rules`, `.clinerules`, `.github/instructions`, and sticky `RULES.md` files.
- **3-bucket routing & `rule://` resolution**: `bucket_rules` routes rules into TTSR, `alwaysApply`, and `rulebook`, builds `ActiveRules`, and exposes a read-only `ReadRule` tool.
- **Linear-time streaming & finalized matching**: pure-Rust `regex` engine with partial-JSON tool argument extraction, per-file edit isolation (`Write`, `Edit`, `MultiEdit`, `Bash`), `discard`/`keep` context modes, `always`/`prose-only`/`tool-only`/`never` interrupt modes, and `once`/`after-gap`/`always` repeat policies.
- **Wrapped calls**: a rule for a tool also holds when the model calls that tool through `ExecuteExtraTool`.
- **Skill loading**: a rule with `skills: [name]` puts the instructions of those skills into the conversation when it fires, unless they are there already. With `scope: prompt` it is matched against the prompt of the run (or `TtsrOptions::prompt_text`) and loads them before the first request, for at most four rules: those whose `condition` matches, then those whose `promptCondition` does, in the order of the text. `promptCondition` holds patterns for the prompt only, whatever the scope: wording that suggests the subject of a run but occurs in passing in what an agent writes. A final answer is never reopened to load a skill.
