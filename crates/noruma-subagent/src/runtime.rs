//! Runtime contracts implemented by the session crate ([`ChildFactory`], [`ChildSession`]), the
//! per-root [`AgentTree`], and the per-session [`Subagents`] handle the tools use.

use std::collections::HashSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use noruma_harness::query::ModeFn;
use noruma_harness::{Inbox, TerminalReason};
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::thinking::ThinkingLevel;
use noruma_llm::types::Usage;
use noruma_permission::PermissionMode;
use tokio::sync::Semaphore;

use crate::error::Result;

use super::definition::{AgentDefinition, Spawns};
use super::discovery::discover_agents;
use super::options::SubagentOptions;
use super::registry::{AgentInfo, AgentRegistry};
use super::submit::SubmitSlot;

/// Called with each tool name a child invokes.
pub type ToolObserver = Arc<dyn Fn(&str) + Send + Sync>;

/// Result of one child run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChildOutcome {
    /// Final assistant text.
    pub text: String,
    /// Why the child's run terminated.
    pub reason: TerminalReason,
    pub error: Option<String>,
    pub usage: Usage,
    pub turns: usize,
}

/// A child conversation that can run several prompts in turn.
pub trait ChildSession: Send {
    /// Runs one prompt to completion.
    fn run<'a>(
        &'a mut self,
        ctx: &'a Ctx,
        input: String,
        on_tool: ToolObserver,
    ) -> BoxFuture<'a, ChildOutcome>;
    /// Releases the session's resources.
    fn close(&mut self);
}

/// Everything needed to build one child session.
#[derive(Clone)]
pub struct ChildSpec {
    pub agent_id: String,
    pub definition: AgentDefinition,
    /// Complete system prompt (preamble, role, context, coop and completion sections).
    pub system_prompt: Vec<String>,
    /// Model key selected for this child (`None` = the spawning session's current model, without
    /// model prompt).
    pub model: Option<String>,
    /// `None` = inherit/default, or `Some("low" | "medium" | "high")`.
    pub reasoning_effort: Option<String>,
    /// Unified thinking level override (`None` = inherit from parent session).
    pub thinking_level: Option<ThinkingLevel>,
    /// Working directory override (an isolated worktree).
    pub working_dir: Option<PathBuf>,
    pub permission_mode: PermissionMode,
    /// Tool-turn budget (`None` = inherit).
    pub max_turns: Option<usize>,
    pub max_duration: Option<Duration>,
    /// The child's depth (the main session is 0).
    pub depth: usize,
    pub inbox: Arc<Inbox>,
    /// Present when the child must answer through `SubmitResult`.
    pub submit: Option<Arc<SubmitSlot>>,
    /// Transcript session of the tree; the child writes a sidechain under it.
    pub transcript_session_id: String,
}

impl fmt::Debug for ChildSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChildSpec")
            .field("agent_id", &self.agent_id)
            .field("definition", &self.definition.name)
            .field("model", &self.model)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("thinking_level", &self.thinking_level)
            .field("working_dir", &self.working_dir)
            .field("permission_mode", &self.permission_mode)
            .field("max_turns", &self.max_turns)
            .field("depth", &self.depth)
            .finish_non_exhaustive()
    }
}

/// Creates child sessions.
pub trait ChildFactory: Send + Sync {
    fn create<'a>(
        &'a self,
        ctx: &'a Ctx,
        spec: ChildSpec,
    ) -> BoxFuture<'a, Result<Box<dyn ChildSession>>>;
}

/// State shared by every session of one root: definitions, the agent registry, the main
/// session's inbox. Created once per root session.
pub struct AgentTree {
    pub(crate) opts: SubagentOptions,
    /// Model keys a task or definition may select, sorted.
    models: Vec<String>,
    definitions: Vec<AgentDefinition>,
    default_agent: Option<String>,
    pub(crate) registry: AgentRegistry,
    pub(crate) artifacts_dir: PathBuf,
    root_session_id: Mutex<String>,
    root_inbox: Arc<Inbox>,
}

impl fmt::Debug for AgentTree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentTree")
            .field(
                "definitions",
                &self.definitions.iter().map(|d| &d.name).collect::<Vec<_>>(),
            )
            .field("default_agent", &self.default_agent)
            .field("registry", &self.registry)
            .field("artifacts_dir", &self.artifacts_dir)
            .finish_non_exhaustive()
    }
}

impl AgentTree {
    /// Validates host definitions, runs discovery (its `cwd` defaults to `cwd`), merges them
    /// (first name wins, host first) and resolves the default agent. Returns the tree and the
    /// warnings to surface. `models` are the keys a task or definition may select.
    #[must_use]
    pub fn new(
        opts: SubagentOptions,
        models: Vec<String>,
        cwd: &Path,
        root_session_id: &str,
    ) -> (Arc<Self>, Vec<String>) {
        Self::new_with_inbox(opts, models, cwd, root_session_id, Inbox::new())
    }

    /// Like [`AgentTree::new`], but `SendMessage` to the root delivers to the host's
    /// `root_inbox` (e.g. a UI steering queue) instead of a fresh one.
    #[must_use]
    pub fn new_with_inbox(
        opts: SubagentOptions,
        mut models: Vec<String>,
        cwd: &Path,
        root_session_id: &str,
        root_inbox: Arc<Inbox>,
    ) -> (Arc<Self>, Vec<String>) {
        let mut warnings = Vec::new();
        let mut seen = HashSet::new();
        let mut definitions = Vec::new();
        for d in &opts.agents {
            let mut d = d.clone();
            match d.validate() {
                Ok(()) if seen.insert(d.name.clone()) => definitions.push(d),
                Ok(()) => {}
                Err(e) => warnings.push(format!("subagents: skipping host agent: {e}")),
            }
        }
        if let Some(disc) = &opts.discovery {
            let mut disc = disc.clone();
            if disc.cwd.as_deref().is_none_or(|p| p.as_os_str().is_empty())
                && !cwd.as_os_str().is_empty()
            {
                disc.cwd = Some(cwd.to_path_buf());
            }
            let found = discover_agents(&disc);
            warnings.extend(
                found
                    .warnings
                    .into_iter()
                    .map(|w| format!("subagents: {w}")),
            );
            for d in found.agents {
                if seen.insert(d.name.clone()) {
                    definitions.push(d);
                }
            }
        }
        definitions.sort_by(|a, b| a.name.cmp(&b.name));
        let default_agent = match opts
            .default_agent
            .as_deref()
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
        {
            None => (definitions.len() == 1).then(|| definitions[0].name.clone()),
            Some(n) if seen.contains(&n) => Some(n),
            Some(n) => {
                warnings.push(format!("subagents: unknown default agent {n:?}; ignored"));
                None
            }
        };
        let artifacts_dir = match opts
            .artifacts_dir
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
        {
            Some(dir) => dir.to_path_buf(),
            None => {
                let sid = if root_session_id.is_empty() {
                    "default"
                } else {
                    root_session_id
                };
                // Beside the session's task folder, which closing the session deletes.
                std::env::temp_dir()
                    .join("norma")
                    .join(format!("{sid}-agents"))
            }
        };
        let registry = AgentRegistry::new(opts.max_idle_agents());
        models.sort();
        models.dedup();
        let tree = Arc::new(Self {
            opts,
            models,
            definitions,
            default_agent,
            registry,
            artifacts_dir,
            root_session_id: Mutex::new(root_session_id.to_owned()),
            root_inbox,
        });
        (tree, warnings)
    }

    /// Transcript session id of the root session.
    #[must_use]
    pub fn session_id(&self) -> String {
        self.root_session_id
            .lock()
            .expect("no code panics while holding the session id")
            .clone()
    }

    /// Follows the root session to another transcript (e.g. after a resume).
    pub fn set_session_id(&self, session_id: &str) {
        self.root_session_id
            .lock()
            .expect("no code panics while holding the session id")
            .replace_range(.., session_id);
    }

    /// The runtime configuration.
    #[must_use]
    pub const fn options(&self) -> &SubagentOptions {
        &self.opts
    }

    /// Model keys a task or definition may select, sorted.
    #[must_use]
    pub fn models(&self) -> &[String] {
        &self.models
    }

    /// Known definitions, sorted by name.
    #[must_use]
    pub fn definitions(&self) -> &[AgentDefinition] {
        &self.definitions
    }

    /// Definition `name` (case-insensitive).
    #[must_use]
    pub fn definition(&self, name: &str) -> Option<&AgentDefinition> {
        self.definitions
            .iter()
            .find(|d| d.name.eq_ignore_ascii_case(name))
    }

    /// Agent used when a task names none.
    #[must_use]
    pub fn default_agent(&self) -> Option<&str> {
        self.default_agent.as_deref()
    }

    /// Maximum nesting depth.
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        self.opts.max_depth()
    }

    /// Inbox of the main session (`SendMessage{to: "main"}`).
    #[must_use]
    pub fn root_inbox(&self) -> Arc<Inbox> {
        Arc::clone(&self.root_inbox)
    }

    /// Every agent of the tree, in creation order.
    #[must_use]
    pub fn list(&self) -> Vec<AgentInfo> {
        self.registry.list()
    }

    /// The agent registry.
    #[must_use]
    pub const fn registry(&self) -> &AgentRegistry {
        &self.registry
    }

    /// Cancels every running agent and closes every kept session.
    pub fn shutdown(&self) {
        self.registry.shutdown();
    }
}

/// The subagent tools' view of one spawning session.
pub struct Subagents {
    // Weak: kept child sessions own their own `Subagents`, so a strong reference would cycle.
    pub(crate) tree: Weak<AgentTree>,
    pub(crate) factory: Arc<dyn ChildFactory>,
    pub(crate) depth: usize,
    /// `main` or the session's agent id.
    pub(crate) owner: String,
    pub(crate) spawns: Spawns,
    /// The spawning session's live permission mode.
    pub(crate) mode: ModeFn,
    /// Whether the session has background tasks.
    pub(crate) background: bool,
    // Per session, so nested spawns cannot deadlock on a shared pool.
    pub(crate) permits: Arc<Semaphore>,
}

impl fmt::Debug for Subagents {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Subagents")
            .field("depth", &self.depth)
            .field("owner", &self.owner)
            .field("spawns", &self.spawns)
            .field("background", &self.background)
            .finish_non_exhaustive()
    }
}

impl Subagents {
    /// The handle for a session at `depth` owned by `owner` (`main` or its agent id).
    #[must_use]
    pub fn new(
        tree: &Arc<AgentTree>,
        factory: Arc<dyn ChildFactory>,
        depth: usize,
        owner: &str,
        spawns: Spawns,
        mode: ModeFn,
        background: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            tree: Arc::downgrade(tree),
            factory,
            depth,
            owner: owner.to_owned(),
            spawns,
            mode,
            background,
            permits: Arc::new(Semaphore::new(tree.opts.max_concurrency())),
        })
    }

    pub(crate) fn tree(&self) -> Option<Arc<AgentTree>> {
        self.tree.upgrade()
    }
}

/// Error returned by a tool whose tree is gone.
pub(crate) const RUNTIME_CLOSED: &str = "Error: the subagent runtime is closed";

#[cfg(test)]
mod tests {
    use super::*;

    fn def(name: &str, description: &str) -> AgentDefinition {
        AgentDefinition {
            name: name.into(),
            description: description.into(),
            ..AgentDefinition::default()
        }
    }

    fn tree(
        agents: Vec<AgentDefinition>,
        default_agent: Option<&str>,
    ) -> (Arc<AgentTree>, Vec<String>) {
        AgentTree::new(
            SubagentOptions {
                agents,
                default_agent: default_agent.map(str::to_owned),
                ..SubagentOptions::default()
            },
            Vec::new(),
            Path::new(""),
            "s",
        )
    }

    fn names(t: &AgentTree) -> Vec<&str> {
        t.definitions().iter().map(|d| d.name.as_str()).collect()
    }

    #[test]
    fn host_defs_win_and_invalid_are_skipped_with_warnings() {
        let (t, warnings) = tree(vec![def("A", "d"), def("main", "d")], None);
        assert_eq!(names(&t), ["a"]);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0].starts_with("subagents: skipping host agent:")
                && warnings[0].contains("reserved"),
            "{warnings:?}"
        );
    }

    #[test]
    fn duplicate_host_name_first_wins_silently() {
        let (t, warnings) = tree(vec![def("x", "first"), def("X", "second")], None);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(t.definitions().len(), 1);
        assert_eq!(t.definitions()[0].description, "first");
    }

    #[test]
    fn definitions_sorted_by_name_and_lookup_case_insensitive() {
        let (t, _) = tree(vec![def("b", "d"), def("a", "d")], None);
        assert_eq!(names(&t), ["a", "b"]);
        assert_eq!(t.definition("B").map(|d| d.name.as_str()), Some("b"));
        assert!(t.definition("zz").is_none());
    }

    #[test]
    fn default_agent_resolution() {
        assert_eq!(
            tree(vec![def("only", "d")], None).0.default_agent(),
            Some("only")
        );
        let two = || vec![def("a", "d"), def("b", "d")];
        assert_eq!(tree(two(), None).0.default_agent(), None);
        let (t, warnings) = tree(two(), Some(" B "));
        assert_eq!(t.default_agent(), Some("b"));
        assert!(warnings.is_empty());
        let (t, warnings) = tree(two(), Some("ghost"));
        assert_eq!(t.default_agent(), None);
        assert_eq!(
            warnings,
            ["subagents: unknown default agent \"ghost\"; ignored"]
        );
    }

    #[test]
    fn artifacts_dir_default_uses_session_id() {
        let with_sid = |sid: &str, dir: Option<PathBuf>| {
            AgentTree::new(
                SubagentOptions {
                    artifacts_dir: dir,
                    ..SubagentOptions::default()
                },
                Vec::new(),
                Path::new(""),
                sid,
            )
            .0
            .artifacts_dir
            .clone()
        };
        assert!(with_sid("sid", None).ends_with(Path::new("norma").join("sid-agents")));
        assert!(with_sid("", None).ends_with(Path::new("norma").join("default-agents")));
        assert_eq!(
            with_sid("sid", Some(PathBuf::from("/x/y"))),
            PathBuf::from("/x/y")
        );
    }

    #[test]
    fn set_session_id_round_trip() {
        let (t, _) = tree(Vec::new(), None);
        assert_eq!(t.session_id(), "s");
        t.set_session_id("other");
        assert_eq!(t.session_id(), "other");
    }
}
