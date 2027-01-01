# noruma-subagent

Subagent definitions, file discovery, the `Agent`, `SendMessage`, and `SubmitResult` tools, background execution, and git-worktree isolation. Use it when a host session needs to delegate work to named child sessions; the host supplies child creation through `ChildFactory` and `ChildSession`.

## Main Types and Functions

- `AgentDefinition`, `Spawns`, `parse_agent`, `normalize_tool_name` — role definitions parsed from Markdown with YAML frontmatter
- `AgentDiscoveryOptions`, `AgentDiscoveryResult`, `AgentSources`, `discover_agents` — file discovery across noruma, omp, and Claude Code layouts
- `SubagentOptions`, `IsolationOptions`, `ChildCompactorFn` — runtime limits, artifacts path, and worktree isolation settings
- `AgentTree`, `Subagents`, `AgentRegistry`, `AgentInfo`, `AgentStatus`, `Resume` — shared per-root state and per-session tool handle
- `ChildFactory`, `ChildSession`, `ChildSpec`, `ChildOutcome`, `ToolObserver` — host integration contract
- `SubmitSlot`, `Submitted` — structured output slot backing `SubmitResult`
- `agent_tool`, `send_message_tool` — tool builders bound to an `Arc<Subagents>`

## Usage

```rust,no_run
use std::path::Path;
use noruma_subagent::{AgentTree, SubagentOptions, parse_agent};

# fn demo() -> noruma_subagent::Result<()> {
let text = "---\nname: scout\ndescription: Read-only search\n---\nSearch the repo.";
let def = parse_agent(text, "scout", Path::new("scout.md"))?;
let (tree, _warnings) = AgentTree::new(
    SubagentOptions {
        agents: vec![def],
        ..SubagentOptions::default()
    },
    vec!["claude-sonnet-4-6".into()],
    Path::new("."),
    "session-1",
);
let _ = tree;
# Ok(()) }
```

## Limits and Rules

- Defaults in `SubagentOptions`: `max_depth = 2` (main session is depth `0`), `max_concurrency = 8`, `max_result_chars = 20_000`, `max_idle_agents = 16`.
- `artifacts_dir` defaults to `$TMPDIR/norma/<root session id>-agents`. Worktree isolation defaults to `<noruma home>/wt` with `apply = true`.
- Discovery precedence (first definition of a name wins; host `SubagentOptions::agents` win over files): ancestors of `cwd` nearest-first checking `.noruma/agents`, `.omp/agents`, `.claude/agents`; then `$NORUMA_HOME/agents`, `~/.omp/agent/agents`, `~/.claude/agents`.
- `SubmitSlot` rejects schema-invalid `data` submissions up to 3 failed attempts, then accepts the payload with `schema_overridden = true`.
- `AgentDefinition::name` must match `[a-z0-9][a-z0-9_-]*` (lowercased); empty `tools` inherits every tool of the spawning session.
