//! Child sessions for `noruma-subagent`: [`SessionFactory`] builds each child as a real
//! [`Session`] derived from its spawning session's [`Options`].

use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

use futures::StreamExt as _;
use noruma_compaction::compaction::Config;
use noruma_harness::{Event, Inbox};
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::ContentBlock;
use noruma_skill::skill::Registry as Skills;
use noruma_subagent::{
    AgentTree, ChildFactory, ChildOutcome, ChildSession, ChildSpec, Spawns, SubagentError,
    SubmitSlot, ToolObserver, normalize_tool_name,
};
use noruma_tool::deferred::UnlockSet;
use noruma_tool::sys::OsSys;
use noruma_tool::todo::TodoStore;
use noruma_tool::tool::Tool;

use crate::agentcore::{LiveModel, McpRuntime, Options, Session, lock_model, model_compaction};

/// What a [`SubagentToolsFn`] knows about the child it builds a toolset for.
pub struct SubagentToolRequest<'a> {
    /// The definition's name (`scout`, `task`, ...).
    pub name: &'a str,
    /// The child's agent id.
    pub agent_id: &'a str,
    /// The child's depth in the agent tree.
    pub depth: usize,
    /// Tool names the definition declares (empty = none declared).
    pub declared: &'a [String],
    /// The child's working directory, when known.
    pub working_dir: Option<&'a Path>,
}

/// A child's own toolset, replacing the spawning session's tools.
pub struct SubagentToolset {
    /// Built-in tools registered for the child (`Options::tools`).
    pub tools: Vec<Tool>,
    /// Deferred tool names (`Options::deferred_tools`).
    pub deferred: Vec<String>,
    /// Unlock gate for `deferred` (`Options::unlock_set`).
    pub unlock: Option<Arc<UnlockSet>>,
}

/// Builds a subagent's own toolset; `None` inherits the spawning session's tools.
pub type SubagentToolsFn =
    Arc<dyn Fn(&SubagentToolRequest<'_>) -> Option<SubagentToolset> + Send + Sync>;

/// Context extension set on a subagent's run: its agent id. Hooks shared with the parent use it
/// to keep per-agent state apart, since a child's session id is its parent's transcript id.
#[derive(Debug, Clone)]
pub struct SubagentId(pub String);

/// What a child session knows about its place in the tree.
pub(crate) struct ChildLink {
    pub tree: Weak<AgentTree>,
    pub depth: usize,
    pub agent_id: String,
    pub inbox: Arc<Inbox>,
    pub submit: Option<Arc<SubmitSlot>>,
    pub transcript_session_id: String,
    pub spawns: Spawns,
}

/// Builds children of one spawning session.
pub(crate) struct SessionFactory {
    /// The spawning session's options.
    pub base: Options,
    pub skills: Option<Arc<Skills>>,
    pub tree: Weak<AgentTree>,
    /// Whether the spawning session has background tasks; children never get them otherwise.
    pub background: bool,
    /// The spawning session's current model; an inheriting child follows a runtime switch.
    pub model: Arc<Mutex<LiveModel>>,
    /// Connected MCP runtime shared with the parent (subagents reuse parent tools without
    /// spawning duplicate servers or closing parent clients).
    pub mcp_runtime: Option<Arc<McpRuntime>>,
}

impl ChildFactory for SessionFactory {
    fn create<'a>(
        &'a self,
        ctx: &'a Ctx,
        mut spec: ChildSpec,
    ) -> BoxFuture<'a, noruma_subagent::Result<Box<dyn ChildSession>>> {
        Box::pin(async move {
            let tree = self.tree.upgrade().ok_or(SubagentError::RuntimeClosed)?;
            if let Some(starter) = self
                .base
                .hooks
                .as_ref()
                .and_then(|h| h.as_subagent_starter())
            {
                starter
                    .fire_subagent_start(ctx, &spec.definition.name)
                    .await;
            }
            if let Some(sid) = ctx.session_id()
                && !sid.is_empty()
            {
                spec.transcript_session_id = sid.to_owned();
            }
            let mut opts = child_options(self, &spec, &tree);
            // A child never outlives its parent's deadline: a helper left running in the
            // background must not hold the run past the time the parent has left.
            if let Some(left) = ctx
                .deadline()
                .map(|d| d.saturating_duration_since(tokio::time::Instant::now()))
            {
                opts.max_duration = Some(opts.max_duration.map_or(left, |m| m.min(left)));
            }
            let link = ChildLink {
                tree: Arc::downgrade(&tree),
                depth: spec.depth,
                agent_id: spec.agent_id,
                inbox: spec.inbox,
                submit: spec.submit,
                transcript_session_id: spec.transcript_session_id,
                spawns: spec.definition.spawns,
            };
            let session = Session::build(opts, &OsSys, Some(link));
            Ok(Box::new(SessionChild(session)) as Box<dyn ChildSession>)
        })
    }
}

/// The child's options: the spawning session's, minus host-interactive features, with the
/// definition's role, tools, model and limits applied.
fn child_options(f: &SessionFactory, spec: &ChildSpec, tree: &AgentTree) -> Options {
    let base = &f.base;
    let def = &spec.definition;
    let mut o = base.clone();
    let (inherited, switched, default_provider) = {
        let live = lock_model(&f.model);
        (
            live.key.clone(),
            live.switched,
            live.default_provider.clone(),
        )
    };
    let spec_model = spec.model.as_deref().filter(|s| !s.is_empty());
    let key = spec_model.unwrap_or(inherited.as_str());
    let base_model = base.model.as_deref().unwrap_or("");
    // `base` is the build-time snapshot: after a switch its provider and call_model are stale.
    if (key != base_model || switched)
        && let Some(provider) = if key.is_empty() {
            default_provider
        } else {
            base.models.get(key).map(|e| e.provider.clone())
        }
    {
        o.provider = Some(provider);
        // An injected call_model would bypass the selected provider.
        o.deps.call_model = None;
        o.deps.call_model_sync = None;
    }
    // The edit variant follows the child's effective model; preserve an inherited selector
    // when nested subagents inherit without a model key of their own.
    if !key.is_empty() {
        key.clone_into(&mut o.edit.selector);
    }
    // Only an explicit selection brings the model's prompt; `None` keeps `o.provider`.
    o.model = if !def.disable_model_prompt {
        spec_model.map(str::to_owned)
    } else {
        None
    };
    o.system_prompt.clone_from(&spec.system_prompt);
    o.append_system_prompt = Vec::new();
    o.dynamic_boundary = None;
    let own_tools = base.subagent_tools.as_ref().and_then(|make| {
        make(&SubagentToolRequest {
            name: &def.name,
            agent_id: &spec.agent_id,
            depth: spec.depth,
            declared: &def.tools,
            working_dir: spec.working_dir.as_deref().or(base.working_dir.as_deref()),
        })
    });
    let has_own_tools = own_tools.is_some();
    if let Some(ts) = own_tools {
        // The host built this child's toolset: it replaces (and may widen) the parent's.
        o.tools = Some(ts.tools);
        o.extra_tools.clear();
        o.deferred_tools = ts.deferred;
        o.unlock_set = ts.unlock;
        o.tool_allowlist = (!def.tools.is_empty()).then(|| def.tools.clone());
    } else if !def.tools.is_empty() {
        // A definition narrows the spawning session's allowlist; it never widens it.
        let tools = match &base.tool_allowlist {
            Some(allowed) => {
                let allowed: HashSet<String> =
                    allowed.iter().map(|t| normalize_tool_name(t)).collect();
                def.tools
                    .iter()
                    .filter(|t| allowed.contains(&normalize_tool_name(t)))
                    .cloned()
                    .collect()
            }
            None => def.tools.clone(),
        };
        o.tool_allowlist = Some(tools);
    }
    o.permission_mode = spec.permission_mode;
    o.plan = None;
    o.goal = None;
    o.checkpoints = None;
    o.mcp = None;
    if let Some(rt) = &f.mcp_runtime {
        o.extra_tools.extend(rt.tools());
    }
    o.ask_user = None;
    o.memory = None;
    o.autolearn = None;
    o.skills.clone_from(&f.skills);
    o.skills_discovery = None;
    o.todos = base.todos.as_ref().map(|_| TodoStore::new());
    o.ttsr = base.ttsr.clone().map(|mut t| {
        if let Some(mgr) = t.manager.take() {
            if t.rules.is_none() {
                t.rules = Some(mgr.rules());
            }
            t.settings = mgr.settings();
        }
        t.prompt_text = None;
        t.agent_name.clone_from(&def.name);
        t
    });
    // Preserve deferred-tool gating: when the parent had both deferred tools and an explicit
    // unlock set, give the child an isolated empty UnlockSet instead of `None` (which would
    // auto-unlock every deferred tool in `Session::build`).
    if !has_own_tools {
        o.unlock_set = if !base.deferred_tools.is_empty() && base.unlock_set.is_some() {
            Some(UnlockSet::new(&[] as &[&str]))
        } else {
            None
        };
    }
    o.subagent_tools = None;
    o.token_budget = None;
    if let Some(turns) = spec.max_turns.filter(|&n| n > 0) {
        o.max_turns = Some(turns);
    }
    o.max_duration = spec.max_duration.or(base.max_duration);
    if let Some(wd) = &spec.working_dir {
        o.working_dir = Some(wd.clone());
    }
    if let Some(effort) = spec.reasoning_effort.as_deref().filter(|s| !s.is_empty()) {
        o.reasoning_effort = Some(effort.to_owned());
    }
    if let Some(level) = spec.thinking_level {
        o.thinking_level = Some(level);
    }
    o.session_id = Some(format!("{}.{}", spec.transcript_session_id, spec.agent_id));
    o.disable_background_tasks = base.disable_background_tasks || !f.background;
    if let Some(make) = &tree.options().child_compactor {
        o.compactor = Some(make(&spec.agent_id, spec.depth));
        o.compaction = None;
        o.extra_tools.retain(|t| t.name() != "Compress");
    } else if base.compactor.is_some() {
        // A host compactor holds per-conversation state; the child gets the built-in one, sized
        // by the host's `compaction`, else the child's model window, else the defaults.
        o.compactor = None;
        o.compaction = base
            .compaction
            .or_else(|| {
                o.provider
                    .as_deref()
                    .and_then(|p| model_compaction(p, base.extended_context))
            })
            .or_else(|| Some(Config::default()));
        o.extra_tools.retain(|t| t.name() != "Compress");
    }
    o
}

/// A [`Session`] driven as a child.
struct SessionChild(Session);

impl ChildSession for SessionChild {
    fn run<'a>(
        &'a mut self,
        ctx: &'a Ctx,
        input: String,
        on_tool: ToolObserver,
    ) -> BoxFuture<'a, ChildOutcome> {
        Box::pin(async move {
            let mut out = ChildOutcome::default();
            let mut events = self.0.prompt(ctx, input).await;
            while let Some(ev) = events.next().await {
                match ev {
                    Event::ToolUse(ContentBlock::ToolUse { name, .. }) => {
                        on_tool(&name);
                    }
                    Event::Result(t) => {
                        out.text = t.text;
                        out.reason = t.reason;
                        out.error = t.err.map(|e| e.to_string());
                        out.usage = t.usage;
                        out.turns = t.turns;
                    }
                    _ => {}
                }
            }
            out
        })
    }

    fn close(&mut self) {
        self.0.close();
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use noruma_harness::Compactor;
    use noruma_llm::context::BoxStream;
    use noruma_llm::error::LlmError;
    use noruma_llm::provider::Completion;
    use noruma_llm::types::{CompletionRequest, Message, StreamEvent};
    use noruma_llm::{ModelEntry, Provider};
    use noruma_permission::PermissionMode;
    use noruma_subagent::{AgentDefinition, SubagentOptions};
    use noruma_tool::deferred::UnlockSet;
    use noruma_tool::tool::{Spec, build, run_fn, text};
    use noruma_ttsr::{Settings as TtsrSettings, TtsrManager};

    use super::*;
    use crate::agentcore::{AutoLearnOptions, MemoryOptions, PlanOptions, TtsrOptions};

    struct NoopCompactor;

    impl Compactor for NoopCompactor {
        fn pre<'a>(
            &'a self,
            _: &'a Ctx,
            msgs: Vec<Message>,
            _: u64,
        ) -> BoxFuture<'a, Vec<Message>> {
            Box::pin(async move { msgs })
        }

        fn reactive<'a>(
            &'a self,
            _: &'a Ctx,
            _: &'a [Message],
        ) -> BoxFuture<'a, Option<Vec<Message>>> {
            Box::pin(async { None })
        }

        fn is_overflow(&self, _: &(dyn std::error::Error + 'static)) -> bool {
            false
        }
    }

    fn factory(base: Options, background: bool) -> SessionFactory {
        SessionFactory {
            model: Arc::new(Mutex::new(LiveModel {
                key: base.model.clone().unwrap_or_default(),
                default_provider: base.provider.clone(),
                switched: false,
            })),
            base,
            skills: None,
            tree: Weak::new(),
            background,
            mcp_runtime: None,
        }
    }

    fn tree(opts: SubagentOptions) -> Arc<AgentTree> {
        AgentTree::new(opts, Vec::new(), Path::new(""), "s").0
    }

    fn spec(def: AgentDefinition) -> ChildSpec {
        ChildSpec {
            agent_id: "scout-1".into(),
            definition: def,
            system_prompt: vec!["role".into()],
            model: None,
            reasoning_effort: None,
            thinking_level: None,
            working_dir: None,
            permission_mode: PermissionMode::BypassPermissions,
            max_turns: None,
            max_duration: None,
            depth: 1,
            inbox: Inbox::new(),
            submit: None,
            transcript_session_id: "root".into(),
        }
    }

    fn def(name: &str, tools: &[&str]) -> AgentDefinition {
        AgentDefinition {
            name: name.into(),
            tools: tools.iter().map(|t| (*t).to_owned()).collect(),
            ..AgentDefinition::default()
        }
    }

    #[test]
    fn child_options_strips_host_interactive_features() {
        let base = Options {
            system_prompt: vec!["host".into()],
            append_system_prompt: vec!["extra".into()],
            dynamic_boundary: Some(2),
            plan: Some(PlanOptions::default()),
            ask_user: Some(Arc::new(|_, _| Box::pin(async { Default::default() }))),
            memory: Some(MemoryOptions::default()),
            autolearn: Some(AutoLearnOptions::default()),
            skills_discovery: Some(Default::default()),
            unlock_set: Some(UnlockSet::new(&["x"])),
            token_budget: Some(9),
            permission_mode: PermissionMode::Plan,
            ..Options::default()
        };
        let o = child_options(
            &factory(base, true),
            &spec(def("scout", &[])),
            &tree(SubagentOptions::default()),
        );
        assert!(o.plan.is_none());
        assert!(o.ask_user.is_none());
        assert!(o.memory.is_none());
        assert!(o.autolearn.is_none());
        assert!(o.skills_discovery.is_none());
        assert!(o.unlock_set.is_none());
        assert!(o.skills.is_none());
        assert_eq!(o.token_budget, None);
        assert!(o.append_system_prompt.is_empty());
        assert_eq!(o.dynamic_boundary, None);
        assert_eq!(o.system_prompt, ["role"]);
        assert_eq!(o.permission_mode, PermissionMode::BypassPermissions);
    }

    #[test]
    fn child_options_session_id_and_working_dir() {
        let base = Options {
            working_dir: Some(PathBuf::from("/base")),
            reasoning_effort: Some("low".into()),
            ..Options::default()
        };
        let f = factory(base, true);
        let t = tree(SubagentOptions::default());
        let mut s = spec(def("scout", &[]));
        let o = child_options(&f, &s, &t);
        assert_eq!(o.session_id.as_deref(), Some("root.scout-1"));
        assert_eq!(o.working_dir.as_deref(), Some(Path::new("/base")));
        assert_eq!(
            o.reasoning_effort.as_deref(),
            Some("low"),
            "empty spec effort keeps the base"
        );

        s.working_dir = Some(PathBuf::from("/wt"));
        s.reasoning_effort = Some("high".into());
        s.thinking_level = Some(noruma_llm::ThinkingLevel::XHigh);
        let o = child_options(&f, &s, &t);
        assert_eq!(o.working_dir.as_deref(), Some(Path::new("/wt")));
        assert_eq!(o.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(o.thinking_level, Some(noruma_llm::ThinkingLevel::XHigh));
    }

    #[test]
    fn child_options_limits() {
        let base = Options {
            max_turns: Some(10),
            max_duration: Some(Duration::from_secs(5)),
            ..Options::default()
        };
        let f = factory(base, true);
        let t = tree(SubagentOptions::default());
        let mut s = spec(def("scout", &[]));
        let o = child_options(&f, &s, &t);
        assert_eq!(o.max_turns, Some(10));
        assert_eq!(o.max_duration, Some(Duration::from_secs(5)));

        s.max_turns = Some(3);
        s.max_duration = Some(Duration::from_secs(1));
        let o = child_options(&f, &s, &t);
        assert_eq!(o.max_turns, Some(3));
        assert_eq!(o.max_duration, Some(Duration::from_secs(1)));
    }

    #[test]
    fn child_options_background_flag() {
        let t = tree(SubagentOptions::default());
        let s = spec(def("scout", &[]));
        for (disabled, background, want) in [
            (false, true, false),
            (false, false, true),
            (true, true, true),
            (true, false, true),
        ] {
            let base = Options {
                disable_background_tasks: disabled,
                ..Options::default()
            };
            let o = child_options(&factory(base, background), &s, &t);
            assert_eq!(
                o.disable_background_tasks, want,
                "disabled={disabled} background={background}"
            );
        }
    }

    #[test]
    fn child_options_allowlist_intersection_uses_normalized_names() {
        let t = tree(SubagentOptions::default());
        let narrowing = Options {
            tool_allowlist: Some(vec!["read".into(), "web_fetch".into()]),
            ..Options::default()
        };
        let f = factory(narrowing, true);
        let o = child_options(&f, &spec(def("d", &["Read", "WebFetch", "Bash"])), &t);
        assert_eq!(
            o.tool_allowlist,
            Some(vec!["Read".to_owned(), "WebFetch".to_owned()])
        );
        let o = child_options(&f, &spec(def("d", &["Bash"])), &t);
        assert_eq!(o.tool_allowlist, Some(Vec::new()));
        let o = child_options(&f, &spec(def("d", &[])), &t);
        assert_eq!(
            o.tool_allowlist,
            Some(vec!["read".to_owned(), "web_fetch".to_owned()]),
            "a definition without tools keeps the base allowlist"
        );

        let open = factory(Options::default(), true);
        assert_eq!(
            child_options(&open, &spec(def("d", &[])), &t).tool_allowlist,
            None
        );
        assert_eq!(
            child_options(&open, &spec(def("d", &["Bash"])), &t).tool_allowlist,
            Some(vec!["Bash".to_owned()])
        );
    }

    #[test]
    fn child_options_todos_and_ttsr() {
        let t = tree(SubagentOptions::default());
        let s = spec(def("scout", &[]));
        let todos = TodoStore::new();
        let base = Options {
            todos: Some(Arc::clone(&todos)),
            ttsr: Some(TtsrOptions {
                manager: Some(Arc::new(TtsrManager::new(TtsrSettings::default()))),
                agent_name: "main".into(),
                ..TtsrOptions::default()
            }),
            ..Options::default()
        };
        let o = child_options(&factory(base, true), &s, &t);
        let child_todos = o.todos.expect("fresh todo store");
        assert!(!Arc::ptr_eq(&child_todos, &todos));
        let ttsr = o.ttsr.expect("ttsr options kept");
        assert!(ttsr.manager.is_none());
        assert_eq!(ttsr.agent_name, "scout");

        // Pre-populated parent TtsrManager rules & settings carry over to the isolated child,
        // and gated deferred tools stay locked (empty UnlockSet) instead of unlocking all.
        let mgr = Arc::new(TtsrManager::new(TtsrSettings::default()));
        assert!(mgr.add_rule(noruma_ttsr::Rule::ttsr("r1", "BAD", "No BAD")));
        let gated = Options {
            deferred_tools: vec!["mcp__a__op".into()],
            unlock_set: Some(UnlockSet::new(&["mcp__a__op"])),
            edit: noruma_tool::edit::EditSettings {
                selector: "gpt-5.3-codex".into(),
                ..Default::default()
            },
            ttsr: Some(TtsrOptions {
                manager: Some(mgr),
                ..TtsrOptions::default()
            }),
            ..Options::default()
        };
        let o = child_options(&factory(gated, true), &s, &t);
        assert_eq!(
            o.edit.selector, "gpt-5.3-codex",
            "nested inheriting child preserves parent edit selector"
        );
        let child_unlock = o.unlock_set.expect("gated deferred tools keep UnlockSet");
        assert!(child_unlock.list().is_empty());
        let child_rules = o.ttsr.expect("ttsr").rules.expect("rules preserved");
        assert_eq!(child_rules.len(), 1);
        assert_eq!(child_rules[0].name, "r1");

        let o = child_options(&factory(Options::default(), true), &s, &t);
        assert!(o.todos.is_none());
        assert!(o.ttsr.is_none());
    }

    #[test]
    fn child_options_compactor_selection() {
        let s = spec(def("scout", &[]));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_c = Arc::clone(&seen);
        let with_child = tree(SubagentOptions {
            child_compactor: Some(Arc::new(move |id: &str, depth: usize| {
                seen_c.lock().unwrap().push((id.to_owned(), depth));
                Arc::new(NoopCompactor) as Arc<dyn Compactor>
            })),
            ..SubagentOptions::default()
        });
        let host = Options {
            compactor: Some(Arc::new(NoopCompactor)),
            compaction: Some(Config::default()),
            ..Options::default()
        };
        let o = child_options(&factory(host.clone(), true), &s, &with_child);
        assert!(o.compactor.is_some());
        assert!(o.compaction.is_none());
        assert_eq!(*seen.lock().unwrap(), [("scout-1".to_owned(), 1)]);

        let plain = tree(SubagentOptions::default());
        let host_no_cfg = Options {
            compaction: None,
            ..host
        };
        let o = child_options(&factory(host_no_cfg, true), &s, &plain);
        assert!(o.compactor.is_none());
        assert_eq!(o.compaction, Some(Config::default()));

        let o = child_options(&factory(Options::default(), true), &s, &plain);
        assert!(o.compactor.is_none());
        assert!(o.compaction.is_none());
    }

    fn named_tool(name: &str) -> Tool {
        build(Spec {
            name: name.into(),
            description: String::new(),
            prompt: String::new(),
            schema: None,
            read_only: None,
            concurrent: None,
            permissions: None,
            run: run_fn(|_, _, _| Box::pin(async { Ok(text("ok")) })),
            raw_input: false,
        })
    }

    #[test]
    fn subagent_tools_factory_widens_beyond_parent() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_c = Arc::clone(&seen);
        let make: SubagentToolsFn = Arc::new(move |r: &SubagentToolRequest<'_>| {
            seen_c
                .lock()
                .unwrap()
                .push((r.name.to_owned(), r.declared.to_vec()));
            (r.name == "scout").then(|| SubagentToolset {
                tools: vec![named_tool("Read")],
                deferred: Vec::new(),
                unlock: None,
            })
        });
        let base = Options {
            tools: Some(vec![]),
            extra_tools: vec![named_tool("ParentOnly")],
            deferred_tools: vec!["mcp__a__op".into()],
            unlock_set: Some(UnlockSet::new(&["mcp__a__op"])),
            subagent_tools: Some(make),
            ..Options::default()
        };
        let t = tree(SubagentOptions::default());
        let f = factory(base, true);
        let o = child_options(&f, &spec(def("scout", &["Read"])), &t);
        let names: Vec<String> = o
            .tools
            .as_ref()
            .expect("own tools")
            .iter()
            .map(|t| t.name().to_owned())
            .collect();
        assert_eq!(
            names,
            ["Read"],
            "the factory widens the parent's empty toolset"
        );
        assert!(o.extra_tools.is_empty(), "parent extras are not inherited");
        assert!(o.deferred_tools.is_empty() && o.unlock_set.is_none());
        assert_eq!(o.tool_allowlist, Some(vec!["Read".to_owned()]));
        assert!(
            o.subagent_tools.is_none(),
            "the child never builds grandchildren's tools"
        );
        assert_eq!(
            *seen.lock().unwrap(),
            [("scout".to_owned(), vec!["Read".to_owned()])]
        );

        let o = child_options(&f, &spec(def("other", &[])), &t);
        assert!(
            o.tools.as_ref().is_some_and(Vec::is_empty),
            "a `None` answer inherits the parent's tools"
        );
        assert_eq!(o.extra_tools.len(), 1);
        assert!(
            o.unlock_set.as_ref().is_some_and(|u| u.list().is_empty()),
            "inherited deferred tools stay gated"
        );
    }

    #[test]
    fn host_compaction_sizes_the_child_builtin_compactor() {
        let base = Options {
            compactor: Some(Arc::new(NoopCompactor)),
            compaction: Some(Config {
                context_window: 64_000,
                ..Config::default()
            }),
            extra_tools: vec![named_tool("Compress")],
            ..Options::default()
        };
        let o = child_options(
            &factory(base, true),
            &spec(def("scout", &[])),
            &tree(SubagentOptions::default()),
        );
        assert!(o.compactor.is_none());
        assert_eq!(
            o.compaction.expect("built-in fallback").context_window,
            64_000
        );
        assert!(
            o.extra_tools.iter().all(|t| t.name() != "Compress"),
            "the host's Compress tool drives the host compactor only"
        );
    }

    struct Stub;

    impl Provider for Stub {
        fn stream(&self, _: &Ctx, _: CompletionRequest) -> BoxStream<StreamEvent> {
            futures::stream::empty().boxed()
        }

        fn complete<'a>(
            &'a self,
            _: &'a Ctx,
            _: CompletionRequest,
        ) -> BoxFuture<'a, Result<Completion, LlmError>> {
            Box::pin(async { Err(LlmError::message("unused")) })
        }
    }

    #[test]
    fn inheriting_child_follows_the_parent_live_model() {
        let (a, b): (Arc<dyn Provider>, Arc<dyn Provider>) = (Arc::new(Stub), Arc::new(Stub));
        let entry = |p: &Arc<dyn Provider>| ModelEntry {
            provider: Arc::clone(p),
            prompt: vec!["P".into()],
        };
        let mut base = Options {
            provider: Some(Arc::clone(&a)),
            models: HashMap::from([("a".to_owned(), entry(&a)), ("b".to_owned(), entry(&b))]),
            model: Some("a".into()),
            ..Options::default()
        };
        base.deps.call_model = Some(Arc::new(|_, _| futures::stream::empty().boxed()));
        let f = factory(base, true);
        *f.model.lock().unwrap() = LiveModel {
            key: "b".into(),
            default_provider: None,
            switched: true,
        };
        let t = tree(SubagentOptions::default());
        let mut s = spec(def("scout", &[]));
        let o = child_options(&f, &s, &t);
        assert!(Arc::ptr_eq(o.provider.as_ref().expect("provider"), &b));
        assert_eq!(o.model, None, "inheriting brings no model prompt");

        assert!(
            o.deps.call_model.is_none(),
            "the parent dropped it on switch"
        );

        s.model = Some("a".into());
        let o = child_options(&f, &s, &t);
        assert!(Arc::ptr_eq(o.provider.as_ref().expect("provider"), &a));
        assert_eq!(o.model.as_deref(), Some("a"));
        assert!(
            o.deps.call_model.is_none(),
            "a switch back to the start model drops the injected call_model too"
        );

        let unswitched = factory(f.base.clone(), true);
        let o = child_options(&unswitched, &s, &t);
        assert!(
            o.deps.call_model.is_some(),
            "without a switch the host's call_model stays"
        );
    }
}
