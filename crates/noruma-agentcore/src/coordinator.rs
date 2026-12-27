//! Coordinator mode: a top-level agent that decomposes work and delegates each unit to
//! `worker` subagents. [`CoordinatorConfig::apply`] is the LLM-driven path (the model spawns
//! workers through the `Agent` tool); [`run_parallel`] is the programmatic one.

use std::sync::Arc;

use futures::future::join_all;
use noruma_llm::context::Ctx;
use noruma_permission::PermissionMode;
use noruma_subagent::{AgentDefinition, Spawns, SubagentOptions};
use noruma_tool::deferred::UnlockSet;
use noruma_tool::registry::default_tools;
use noruma_tool::todo::TodoStore;
use tokio::sync::Semaphore;

use crate::agentcore::{Options, run};
use crate::error::AgentError;

/// Name of the worker agent definition.
pub const WORKER_AGENT: &str = "worker";

/// Default system prompt of worker subagents.
pub const DEFAULT_WORKER_PROMPT: &str = "You are a worker agent spawned by a coordinator. Complete the task described in the prompt thoroughly and report back a concise summary of what you did and found.

Guidelines:
- Complete the task fully — don't leave it half-done, but don't gold-plate either.
- Use tools proactively: read files, search code, run commands, edit files.
- Be thorough in research: check multiple locations and naming conventions.
- For implementation: make targeted changes and run tests to verify.
- Report back with actionable findings — the coordinator will synthesize your results.
- If you hit errors, investigate and try to fix them before reporting failure.";

/// Coordinator mode configuration.
#[derive(Clone, Debug, Default)]
pub struct CoordinatorConfig {
    /// Worker system prompt segments (empty = [`DEFAULT_WORKER_PROMPT`]).
    pub worker_prompt: Vec<String>,
    /// Worker tool allowlist (empty = every tool of the coordinator session).
    pub worker_tools: Vec<String>,
    /// Workers' permission mode (`None` = the subagent policy, `BypassPermissions`).
    pub permission_mode: Option<PermissionMode>,
    /// Per-worker tool-turn cap (`None` = inherit).
    pub max_turns: Option<usize>,
    /// Concurrent workers in [`run_parallel`] (`None` or `Some(0)` = 4).
    pub max_parallel: Option<usize>,
}

impl CoordinatorConfig {
    fn worker_prompt(&self) -> Vec<String> {
        if self.worker_prompt.is_empty() {
            vec![DEFAULT_WORKER_PROMPT.to_owned()]
        } else {
            self.worker_prompt.clone()
        }
    }

    /// The `worker` agent definition.
    #[must_use]
    pub fn worker_definition(&self) -> AgentDefinition {
        AgentDefinition {
            name: WORKER_AGENT.into(),
            description: "Executes a research, implementation, or verification task autonomously and reports back.".into(),
            system_prompt: self.worker_prompt().join("\n\n"),
            tools: self.worker_tools.clone(),
            spawns: Spawns::None,
            permission_mode: self.permission_mode,
            max_turns: self.max_turns,
            ..AgentDefinition::default()
        }
    }

    /// Coordinator guidance for the system prompt; `tool_names` are the workers' tools.
    #[must_use]
    pub fn system_segment(&self, tool_names: &[String]) -> String {
        format!(
            "# Coordinator mode\nYou orchestrate work by delegating to worker subagents — you do NOT implement directly. Break the request into independent units and spawn a worker for each via the Agent tool (agent \"worker\" in each tasks[] item), then synthesize their reports into a final answer. Prefer parallel, independent units. Workers have these tools: {}.",
            tool_names.join(", ")
        )
    }

    /// Turns `opts` into a coordinator session: adds the `worker` definition as the default
    /// agent and appends the coordinator guidance to the system prompt.
    pub fn apply(&self, opts: &mut Options) {
        let names: Vec<String> = if self.worker_tools.is_empty() {
            let mut ts = opts.tools.clone().unwrap_or_else(default_tools);
            ts.extend(opts.extra_tools.iter().cloned());
            ts.iter().map(|t| t.name().to_owned()).collect()
        } else {
            self.worker_tools.clone()
        };
        let sa = opts.subagents.get_or_insert_with(SubagentOptions::default);
        sa.agents
            .retain(|d| !d.name.eq_ignore_ascii_case(WORKER_AGENT));
        sa.agents.push(self.worker_definition());
        sa.default_agent = Some(WORKER_AGENT.into());
        opts.append_system_prompt.push(self.system_segment(&names));
    }

    const fn resolved_max_parallel(&self) -> usize {
        match self.max_parallel {
            Some(n) if n > 0 => n,
            _ => 4,
        }
    }
}

/// Outcome of one programmatic worker run.
#[derive(Debug)]
pub struct WorkerResult {
    pub task: String,
    pub output: String,
    pub err: Option<AgentError>,
}

/// Runs each task in its own worker session, at most `cfg.max_parallel` at a time, and returns
/// the results in task order.
pub async fn run_parallel(
    ctx: &Ctx,
    opts: &Options,
    cfg: &CoordinatorConfig,
    tasks: Vec<String>,
) -> Vec<WorkerResult> {
    let permits = Arc::new(Semaphore::new(cfg.resolved_max_parallel()));
    let mut base = opts.clone();
    base.system_prompt = cfg.worker_prompt();
    base.append_system_prompt = Vec::new();
    base.permission_mode = cfg
        .permission_mode
        .unwrap_or(PermissionMode::BypassPermissions);
    if let Some(turns) = cfg.max_turns.filter(|&n| n > 0) {
        base.max_turns = Some(turns);
    }
    if !cfg.worker_tools.is_empty() {
        base.tool_allowlist = Some(cfg.worker_tools.clone());
    }
    base.subagents = None;
    base.plan = None;
    base.ask_user = None;
    base.autolearn = None;
    base.token_budget = None;
    base.session_id = None;
    if base.compactor.is_some() {
        base.compactor = None;
        base.compaction = Some(base.compaction.unwrap_or_default());
        base.extra_tools.retain(|t| t.name() != "Compress");
    }
    base.ttsr = opts.ttsr.clone().map(|mut t| {
        if let Some(mgr) = t.manager.take() {
            if t.rules.is_none() {
                t.rules = Some(mgr.rules());
            }
            t.settings = mgr.settings();
        }
        t.prompt_text = None;
        t.agent_name = WORKER_AGENT.into();
        t
    });
    let runs = tasks.into_iter().map(|task| {
        let mut o = base.clone();
        o.todos = base.todos.as_ref().map(|_| TodoStore::new());
        if let Some(u) = &base.unlock_set
            && !base.deferred_tools.is_empty()
        {
            o.unlock_set = Some(UnlockSet::new(&u.list()));
        }
        let permits = Arc::clone(&permits);
        async move {
            let _permit = permits.acquire().await;
            let (output, err) = run(ctx, o, task.as_str()).await;
            WorkerResult { task, output, err }
        }
    });
    join_all(runs).await
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn worker_definition_defaults() {
        let d = CoordinatorConfig::default().worker_definition();
        assert_eq!(d.name, "worker");
        assert_eq!(d.system_prompt, DEFAULT_WORKER_PROMPT);
        assert_eq!(d.spawns, Spawns::None);
        assert!(d.tools.is_empty());
        assert_eq!(d.permission_mode, None);
        assert_eq!(d.max_turns, None);

        let cfg = CoordinatorConfig {
            worker_prompt: vec!["a".into(), "b".into()],
            worker_tools: vec!["Read".into()],
            permission_mode: Some(PermissionMode::Plan),
            max_turns: Some(3),
            max_parallel: None,
        };
        let d = cfg.worker_definition();
        assert_eq!(d.system_prompt, "a\n\nb");
        assert_eq!(d.tools, ["Read"]);
        assert_eq!(d.permission_mode, Some(PermissionMode::Plan));
        assert_eq!(d.max_turns, Some(3));
    }

    #[test]
    fn system_segment_lists_tools() {
        let cfg = CoordinatorConfig::default();
        let seg = cfg.system_segment(&["Read".into(), "Grep".into()]);
        assert!(seg.starts_with("# Coordinator mode\n"), "{seg}");
        assert!(
            seg.ends_with("Workers have these tools: Read, Grep."),
            "{seg}"
        );
        assert!(cfg.system_segment(&[]).ends_with("tools: ."));
    }

    fn agent(name: &str, description: &str) -> AgentDefinition {
        AgentDefinition {
            name: name.into(),
            description: description.into(),
            ..AgentDefinition::default()
        }
    }

    #[test]
    fn apply_replaces_existing_worker_case_insensitively_and_keeps_others() {
        let mut opts = Options {
            subagents: Some(SubagentOptions {
                agents: vec![agent("Worker", "old"), agent("other", "o")],
                ..SubagentOptions::default()
            }),
            tools: Some(Vec::new()),
            ..Options::default()
        };
        CoordinatorConfig::default().apply(&mut opts);
        let sa = opts.subagents.expect("subagents");
        let names: Vec<&str> = sa.agents.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, ["other", "worker"]);
        assert_ne!(sa.agents[1].description, "old");
        assert_eq!(sa.default_agent.as_deref(), Some("worker"));
    }

    #[test]
    fn apply_uses_configured_worker_tools_for_segment_else_session_tools() {
        let mut opts = Options::default();
        CoordinatorConfig {
            worker_tools: vec!["Read".into()],
            ..CoordinatorConfig::default()
        }
        .apply(&mut opts);
        assert!(opts.append_system_prompt[0].ends_with("tools: Read."));

        let mut opts = Options {
            tools: Some(Vec::new()),
            ..Options::default()
        };
        CoordinatorConfig::default().apply(&mut opts);
        assert!(opts.append_system_prompt[0].ends_with("tools: ."));

        let mut opts = Options::default();
        CoordinatorConfig::default().apply(&mut opts);
        let seg = &opts.append_system_prompt[0];
        let list = seg
            .rsplit_once("tools: ")
            .and_then(|(_, l)| l.strip_suffix('.'))
            .expect("tool list");
        let names: Vec<&str> = list.split(", ").collect();
        assert!(!list.is_empty());
        assert_eq!(names.iter().collect::<HashSet<_>>().len(), names.len());
    }

    #[test]
    fn apply_appends_without_clobbering_existing_system_prompt() {
        let mut opts = Options {
            append_system_prompt: vec!["x".into()],
            tools: Some(Vec::new()),
            ..Options::default()
        };
        let cfg = CoordinatorConfig::default();
        cfg.apply(&mut opts);
        assert_eq!(
            opts.append_system_prompt,
            ["x".to_owned(), cfg.system_segment(&[])]
        );
    }

    #[test]
    fn max_parallel_none_or_zero_is_four() {
        assert_eq!(CoordinatorConfig::default().resolved_max_parallel(), 4);
        let cfg = CoordinatorConfig {
            max_parallel: Some(7),
            ..CoordinatorConfig::default()
        };
        assert_eq!(cfg.resolved_max_parallel(), 7);
    }

    #[tokio::test]
    async fn run_parallel_empty_tasks_returns_empty() {
        let out = run_parallel(
            &Ctx::background(),
            &Options::default(),
            &CoordinatorConfig::default(),
            Vec::new(),
        )
        .await;
        assert!(out.is_empty());
    }
}
