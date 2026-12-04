//! [`SubagentOptions`]: host configuration of the subagent runtime.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use noruma_harness::Compactor;

use super::definition::AgentDefinition;
use super::discovery::AgentDiscoveryOptions;

const DEFAULT_MAX_DEPTH: usize = 2;
const DEFAULT_MAX_CONCURRENCY: usize = 8;
const DEFAULT_MAX_RESULT_CHARS: usize = 20_000;
const DEFAULT_MAX_IDLE_AGENTS: usize = 16;

/// Builds a fresh compactor for a child session from its agent id and depth.
pub type ChildCompactorFn = Arc<dyn Fn(&str, usize) -> Arc<dyn Compactor> + Send + Sync>;

/// Git-worktree isolation for `isolated` tasks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsolationOptions {
    /// Parent of the per-agent worktrees (`None` = `<noruma home>/wt`).
    pub worktree_dir: Option<PathBuf>,
    /// Apply a successful agent's patch to the spawning working tree; otherwise only save it.
    pub apply: bool,
}

impl Default for IsolationOptions {
    fn default() -> Self {
        Self {
            worktree_dir: None,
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
    /// Agent used when a task names none (`None` = the only definition, if exactly one exists).
    pub default_agent: Option<String>,
    /// Maximum nesting depth (`None` defaults to 2): the main session is depth 0.
    pub max_depth: Option<usize>,
    /// Concurrent agents per spawning session (`None` defaults to 8).
    pub max_concurrency: Option<usize>,
    /// Tool-turn budget per child run (`None` = the spawning session's value).
    pub max_turns: Option<usize>,
    /// Wall-clock budget per child run.
    pub max_duration: Option<Duration>,
    /// Characters of each agent's result returned inline (`None` defaults to 20,000); the full
    /// text stays in its output file.
    pub max_result_chars: Option<usize>,
    /// Agent output files and patches (`None` = `$TMPDIR/norma/<root session id>-agents`, which
    /// outlives the session and is swept with stale task folders after a day).
    pub artifacts_dir: Option<PathBuf>,
    /// Segments placed before every child's role prompt.
    pub child_system_prompt: Vec<String>,
    /// Completed agents kept resumable (`None` defaults to 16); the oldest are evicted first.
    pub max_idle_agents: Option<usize>,
    /// Enables `isolated` tasks.
    pub isolation: Option<IsolationOptions>,
    /// Fresh compactor per child (`None` = derive from the spawning session's settings).
    pub child_compactor: Option<ChildCompactorFn>,
}

impl fmt::Debug for SubagentOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubagentOptions")
            .field("agents", &self.agents)
            .field("discovery", &self.discovery)
            .field("default_agent", &self.default_agent)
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
    #[must_use]
    pub(crate) const fn max_depth(&self) -> usize {
        match self.max_depth {
            Some(n) if n > 0 => n,
            _ => DEFAULT_MAX_DEPTH,
        }
    }

    #[must_use]
    pub(crate) const fn max_concurrency(&self) -> usize {
        match self.max_concurrency {
            Some(n) if n > 0 => n,
            _ => DEFAULT_MAX_CONCURRENCY,
        }
    }

    #[must_use]
    pub(crate) const fn max_result_chars(&self) -> usize {
        match self.max_result_chars {
            Some(n) if n > 0 => n,
            _ => DEFAULT_MAX_RESULT_CHARS,
        }
    }

    #[must_use]
    pub(crate) const fn max_idle_agents(&self) -> usize {
        match self.max_idle_agents {
            Some(n) if n > 0 => n,
            _ => DEFAULT_MAX_IDLE_AGENTS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_none_and_zero_resolve_to_defaults() {
        let o = SubagentOptions::default();
        assert_eq!(o.max_depth(), 2);
        assert_eq!(o.max_concurrency(), 8);
        assert_eq!(o.max_result_chars(), 20_000);
        assert_eq!(o.max_idle_agents(), 16);

        let zero = SubagentOptions {
            max_depth: Some(0),
            max_concurrency: Some(0),
            max_result_chars: Some(0),
            max_idle_agents: Some(0),
            ..SubagentOptions::default()
        };
        assert_eq!(zero.max_depth(), 2);
        assert_eq!(zero.max_concurrency(), 8);
        assert_eq!(zero.max_result_chars(), 20_000);
        assert_eq!(zero.max_idle_agents(), 16);

        let o = SubagentOptions {
            max_depth: Some(5),
            max_concurrency: Some(3),
            max_result_chars: Some(100),
            max_idle_agents: Some(1),
            ..SubagentOptions::default()
        };
        assert_eq!(o.max_depth(), 5);
        assert_eq!(o.max_concurrency(), 3);
        assert_eq!(o.max_result_chars(), 100);
        assert_eq!(o.max_idle_agents(), 1);
    }
}
