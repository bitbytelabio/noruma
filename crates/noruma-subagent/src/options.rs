//! [`SubagentOptions`]: host configuration of the subagent runtime.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use noruma_harness::Compactor;
use noruma_llm::Provider;

use super::definition::AgentDefinition;
use super::discovery::AgentDiscoveryOptions;

/// Builds a fresh compactor for a child session from its agent id and depth.
pub type ChildCompactorFn = Arc<dyn Fn(&str, usize) -> Arc<dyn Compactor> + Send + Sync>;

/// Git-worktree isolation for `isolated` tasks.
#[derive(Clone, Debug)]
pub struct IsolationOptions {
    /// Parent of the per-agent worktrees (empty = `<noruma home>/wt`).
    pub worktree_dir: PathBuf,
    /// Apply a successful agent's patch to the spawning working tree; otherwise only save it.
    pub apply: bool,
}

impl Default for IsolationOptions {
    fn default() -> Self {
        IsolationOptions {
            worktree_dir: PathBuf::new(),
            apply: true,
        }
    }
}

/// Subagent runtime configuration. Setting it on a session registers the `Agent`,
/// `SendMessage` and (with background tasks) `Wait` tools.
#[derive(Clone, Default)]
pub struct SubagentOptions {
    /// Host definitions; they win over discovered files with the same name.
    pub agents: Vec<AgentDefinition>,
    /// File discovery of agent definitions (`None` = host definitions only).
    pub discovery: Option<AgentDiscoveryOptions>,
    /// Agent used when a task names none (`""` = the only definition, if exactly one exists).
    pub default_agent: String,
    /// Approved model names a task or definition may select.
    pub models: HashMap<String, Arc<dyn Provider>>,
    /// Maximum nesting depth (0 = 2): the main session is depth 0.
    pub max_depth: usize,
    /// Concurrent agents per spawning session (0 = 8).
    pub max_concurrency: usize,
    /// Tool-turn budget per child run (0 = the spawning session's value).
    pub max_turns: i64,
    /// Wall-clock budget per child run.
    pub max_duration: Option<Duration>,
    /// Characters of each agent's result returned inline (0 = 20,000); the full text stays in
    /// its output file.
    pub max_result_chars: usize,
    /// Agent output files and patches (empty = `$TMPDIR/norma/<root session id>-agents`, which
    /// outlives the session and is swept with stale task folders after a day).
    pub artifacts_dir: PathBuf,
    /// Segments placed before every child's role prompt.
    pub child_system_prompt: Vec<String>,
    /// Completed agents kept resumable (0 = 16); the oldest are evicted first.
    pub max_idle_agents: usize,
    /// Enables `isolated` tasks.
    pub isolation: Option<IsolationOptions>,
    /// Fresh compactor per child (`None` = derive from the spawning session's settings).
    pub child_compactor: Option<ChildCompactorFn>,
}

impl fmt::Debug for SubagentOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut models: Vec<&String> = self.models.keys().collect();
        models.sort();
        f.debug_struct("SubagentOptions")
            .field("agents", &self.agents)
            .field("discovery", &self.discovery)
            .field("default_agent", &self.default_agent)
            .field("models", &models)
            .field("max_depth", &self.max_depth)
            .field("max_concurrency", &self.max_concurrency)
            .field("max_turns", &self.max_turns)
            .field("max_duration", &self.max_duration)
            .field("max_result_chars", &self.max_result_chars)
            .field("artifacts_dir", &self.artifacts_dir)
            .field("max_idle_agents", &self.max_idle_agents)
            .field("isolation", &self.isolation)
            .field("child_compactor", &self.child_compactor.is_some())
            .finish_non_exhaustive()
    }
}

impl SubagentOptions {
    pub(crate) fn max_depth(&self) -> usize {
        if self.max_depth == 0 {
            2
        } else {
            self.max_depth
        }
    }

    pub(crate) fn max_concurrency(&self) -> usize {
        if self.max_concurrency == 0 {
            8
        } else {
            self.max_concurrency
        }
    }

    pub(crate) fn max_result_chars(&self) -> usize {
        if self.max_result_chars == 0 {
            20_000
        } else {
            self.max_result_chars
        }
    }

    pub(crate) fn max_idle_agents(&self) -> usize {
        if self.max_idle_agents == 0 {
            16
        } else {
            self.max_idle_agents
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_zero_values_resolve_to_defaults() {
        let o = SubagentOptions::default();
        assert_eq!(o.max_depth(), 2);
        assert_eq!(o.max_concurrency(), 8);
        assert_eq!(o.max_result_chars(), 20_000);
        assert_eq!(o.max_idle_agents(), 16);

        let o = SubagentOptions {
            max_depth: 5,
            max_concurrency: 3,
            max_result_chars: 100,
            max_idle_agents: 1,
            ..SubagentOptions::default()
        };
        assert_eq!(o.max_depth(), 5);
        assert_eq!(o.max_concurrency(), 3);
        assert_eq!(o.max_result_chars(), 100);
        assert_eq!(o.max_idle_agents(), 1);
    }
}
