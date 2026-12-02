//! Child sessions for `noruma-subagent`: [`SessionFactory`] builds each child as a real
//! [`Session`] derived from its spawning session's [`Options`].

use std::collections::HashSet;
use std::sync::{Arc, Weak};

use futures::StreamExt as _;
use noruma_harness::Inbox;
use noruma_harness::event::{KIND_RESULT, KIND_TOOL_USE};
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_skill::skill::Registry as Skills;
use noruma_subagent::{
    AgentTree, ChildFactory, ChildOutcome, ChildSession, ChildSpec, Spawns, SubmitSlot,
    ToolObserver, normalize_tool_name,
};
use noruma_tool::sys::OsSys;
use noruma_tool::todo::TodoStore;
use noruma_transcript::transcript::session_id_from;

use super::agentcore::{Options, Session};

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
}

impl ChildFactory for SessionFactory {
    fn create<'a>(
        &'a self,
        ctx: &'a Ctx,
        mut spec: ChildSpec,
    ) -> BoxFuture<'a, Result<Box<dyn ChildSession>, String>> {
        Box::pin(async move {
            let tree = self
                .tree
                .upgrade()
                .ok_or_else(|| "subagent runtime closed".to_owned())?;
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
            let sid = session_id_from(ctx);
            if !sid.is_empty() {
                spec.transcript_session_id = sid;
            }
            let opts = child_options(self, &spec, &tree);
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
    if let Some(p) = &spec.provider {
        o.provider = Some(Arc::clone(p));
        o.deps.call_model = None;
        o.deps.call_model_sync = None;
    }
    o.system_prompt.clone_from(&spec.system_prompt);
    o.append_system_prompt = Vec::new();
    o.dynamic_boundary = 0;
    if !def.tools.is_empty() {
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
    o.permission_mode.clone_from(&spec.permission_mode);
    o.plan = None;
    o.ask_user = None;
    o.memory = None;
    o.autolearn = None;
    o.skills.clone_from(&f.skills);
    o.skills_discovery = None;
    o.todos = base.todos.as_ref().map(|_| TodoStore::new());
    o.ttsr = base.ttsr.clone().map(|mut t| {
        t.manager = None;
        t.agent_name.clone_from(&def.name);
        t
    });
    o.unlock_set = None;
    o.token_budget = 0;
    if spec.max_turns > 0 {
        o.max_turns = spec.max_turns;
    }
    o.max_duration = spec.max_duration.or(base.max_duration);
    if let Some(wd) = &spec.working_dir {
        o.working_dir.clone_from(wd);
    }
    if !spec.reasoning_effort.is_empty() {
        o.reasoning_effort.clone_from(&spec.reasoning_effort);
    }
    o.session_id = format!("{}.{}", spec.transcript_session_id, spec.agent_id);
    o.disable_background_tasks = base.disable_background_tasks || !f.background;
    if let Some(make) = &tree.options().child_compactor {
        o.compactor = Some(make(&spec.agent_id, spec.depth));
        o.compaction = None;
    } else if base.compactor.is_some() {
        // A host compactor holds per-conversation state; the child gets the built-in one.
        o.compactor = None;
        o.compaction = Some(base.compaction.unwrap_or_default());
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
            while let Some(item) = events.next().await {
                match item {
                    Err(e) => {
                        out.error = Some(e.to_string());
                        out.reason = "error".into();
                        break;
                    }
                    Ok(ev) if ev.kind == KIND_TOOL_USE => {
                        if let Some(b) = &ev.tool_use {
                            on_tool(&b.name);
                        }
                    }
                    Ok(ev) if ev.kind == KIND_RESULT => {
                        if let Some(t) = ev.terminal {
                            out.text = t.text;
                            out.reason = t.reason.to_string();
                            out.error = t.err.map(|e| e.to_string());
                            out.usage = t.usage;
                            out.turns = t.turns;
                        }
                    }
                    Ok(_) => {}
                }
            }
            out
        })
    }

    fn close(&mut self) {
        let _ = self.0.close();
    }
}
