//! Lifecycle hooks fired at eight points of the agent loop. [`Registry`] implements
//! [`HookRunner`], [`HookFirer`], and [`SubagentStarter`].

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use noruma_harness::{HookFirer, HookRunner, PreToolUse, StopOutcome, SubagentStarter};
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::{Message, RawJson};
use noruma_tool::deferred::EXECUTE_EXTRA_TOOL_NAME;
use serde_json::Value;
use serde_json::value::RawValue;

use crate::command::{CommandHookConfig, command_hook};
use crate::error::Result;

/// Lifecycle point of the agent loop at which a hook can fire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HookEventKind {
    PreToolUse,
    PostToolUse,
    PostToolUseFailure,
    UserPromptSubmit,
    SessionStart,
    SessionEnd,
    Stop,
    SubagentStart,
}

impl HookEventKind {
    /// Canonical PascalCase hook event name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PreToolUse => "PreToolUse",
            Self::PostToolUse => "PostToolUse",
            Self::PostToolUseFailure => "PostToolUseFailure",
            Self::UserPromptSubmit => "UserPromptSubmit",
            Self::SessionStart => "SessionStart",
            Self::SessionEnd => "SessionEnd",
            Self::Stop => "Stop",
            Self::SubagentStart => "SubagentStart",
        }
    }
}

impl fmt::Display for HookEventKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Payload passed to a hook callback.
#[derive(Clone, Debug)]
pub struct Event {
    pub kind: HookEventKind,
    pub tool_name: String,
    pub input: Option<RawJson>,
    pub result: String,
    pub is_error: bool,
    pub prompt: String,
    pub agent_type: String,
    pub messages: Vec<Message>,
}

impl Event {
    /// Creates an empty event payload for `kind`.
    #[must_use]
    pub fn new(kind: HookEventKind) -> Self {
        Self {
            kind,
            tool_name: String::new(),
            input: None,
            result: String::new(),
            is_error: false,
            prompt: String::new(),
            agent_type: String::new(),
            messages: Vec::new(),
        }
    }
}

impl PartialEq for Event {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.tool_name == other.tool_name
            && self.input.as_deref().map(RawValue::get) == other.input.as_deref().map(RawValue::get)
            && self.result == other.result
            && self.is_error == other.is_error
            && self.prompt == other.prompt
            && self.agent_type == other.agent_type
            && self.messages == other.messages
    }
}

/// Decision returned by a hook callback inside [`HookResult`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HookDecision {
    /// Proceed with the lifecycle action.
    #[default]
    Continue,
    /// Halt/block the lifecycle action (`PreToolUse` denial or `Stop` continuation block).
    Block,
}

/// Hook callback response.
#[derive(Clone, Debug, Default)]
pub struct HookResult {
    /// Whether the hook allows the action to continue or blocks it.
    pub decision: HookDecision,
    pub message: String,
    /// Optional rewritten tool input JSON (`PreToolUse`).
    pub updated_input: Option<RawJson>,
    pub additional_context: String,
    /// On `Stop`, hard-terminates the loop (`stop_hook_prevented`); on `PreToolUse`, blocks the
    /// call.
    pub prevent_continuation: bool,
}

impl PartialEq for HookResult {
    fn eq(&self, other: &Self) -> bool {
        self.decision == other.decision
            && self.message == other.message
            && self.updated_input.as_deref().map(RawValue::get)
                == other.updated_input.as_deref().map(RawValue::get)
            && self.additional_context == other.additional_context
            && self.prevent_continuation == other.prevent_continuation
    }
}

impl Eq for HookResult {}

impl HookResult {
    /// Returns a continuing ([`HookDecision::Continue`]) hook result.
    #[must_use]
    pub fn allow() -> Self {
        Self::default()
    }

    /// Returns a blocking ([`HookDecision::Block`]) hook result with `message`.
    #[must_use]
    pub fn block(message: impl Into<String>) -> Self {
        Self {
            decision: HookDecision::Block,
            message: message.into(),
            ..Self::default()
        }
    }

    /// Returns `true` when this result blocks the action.
    #[must_use]
    pub const fn is_blocked(&self) -> bool {
        matches!(self.decision, HookDecision::Block)
    }
}

/// Async hook callback.
pub type Func = Arc<dyn for<'a> Fn(&'a Ctx, Event) -> BoxFuture<'a, HookResult> + Send + Sync>;

/// Wraps a closure as a [`Func`].
pub fn func<F>(f: F) -> Func
where
    F: for<'a> Fn(&'a Ctx, Event) -> BoxFuture<'a, HookResult> + Send + Sync + 'static,
{
    Arc::new(f)
}

/// A tool event of `ExecuteExtraTool`, seen as the event of the tool it runs.
pub(crate) struct DeferredCall {
    pub(crate) event: Event,
    outer: serde_json::Map<String, Value>,
}

impl DeferredCall {
    /// `None` when `ev` is no `ExecuteExtraTool` call that names a tool.
    pub(crate) fn of(ev: &Event) -> Option<Self> {
        if ev.tool_name != EXECUTE_EXTRA_TOOL_NAME {
            return None;
        }
        let outer: serde_json::Map<String, Value> =
            serde_json::from_str(ev.input.as_deref()?.get()).ok()?;
        let tool_name = outer
            .get("tool_name")?
            .as_str()
            .filter(|n| !n.is_empty())?
            .to_owned();
        let params = match outer.get("params") {
            None | Some(Value::Null) => serde_json::value::to_raw_value(&serde_json::Map::new()),
            Some(p) => serde_json::value::to_raw_value(p),
        };
        let event = Event {
            tool_name,
            input: Some(params.ok()?),
            ..ev.clone()
        };
        Some(Self { event, outer })
    }

    /// The `ExecuteExtraTool` input running the same tool with `params`.
    pub(crate) fn rewrap(mut self, params: &RawValue) -> Option<RawJson> {
        self.outer.insert(
            "params".to_owned(),
            serde_json::from_str(params.get()).ok()?,
        );
        serde_json::value::to_raw_value(&self.outer).ok()
    }
}

/// `PreToolUse` hook that links calls to MCP server `server` to the active transcript: it sets
/// `_meta.<agent>_session_path` in the tool input to the transcript file path from `ctx`
/// (see [`Ctx::with_transcript_path`]) and drops any other `*_session_path` key already in
/// `_meta`. A deferred call through `ExecuteExtraTool` gets it in its `params`. Other tools, inputs that are not JSON objects, and contexts without a transcript
/// path pass through unchanged.
#[must_use]
pub fn mcp_session_meta(server: &str, agent: &str) -> Func {
    let prefix = format!("mcp__{server}__");
    let key = format!("{agent}_session_path");
    func(move |ctx, ev| {
        let out = match DeferredCall::of(&ev) {
            Some(call) => session_meta_input(ctx, &call.event, &prefix, &key)
                .and_then(|params| call.rewrap(&params)),
            None => session_meta_input(ctx, &ev, &prefix, &key),
        };
        Box::pin(async move {
            HookResult {
                updated_input: out,
                ..HookResult::default()
            }
        })
    })
}

fn session_meta_input(ctx: &Ctx, ev: &Event, prefix: &str, key: &str) -> Option<RawJson> {
    if !ev.tool_name.starts_with(prefix) {
        return None;
    }
    let path = ctx.transcript_path()?;
    let mut input = match ev.input.as_deref().map(RawValue::get) {
        None | Some("") => serde_json::Map::new(),
        Some(s) => match serde_json::from_str::<Value>(s).ok()? {
            Value::Object(m) => m,
            _ => return None,
        },
    };
    let mut meta = match input.remove("_meta") {
        Some(Value::Object(m)) => m,
        _ => serde_json::Map::new(),
    };
    meta.retain(|k, _| !k.ends_with("_session_path"));
    meta.insert(
        key.to_owned(),
        Value::String(path.to_string_lossy().into_owned()),
    );
    input.insert("_meta".to_owned(), Value::Object(meta));
    serde_json::value::to_raw_value(&input).ok()
}

/// Hook registry keyed by [`HookEventKind`].
#[derive(Clone, Default)]
pub struct Registry {
    by_kind: HashMap<HookEventKind, Vec<Func>>,
}

impl fmt::Debug for Registry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut m = f.debug_map();
        for (kind, fs) in &self.by_kind {
            m.entry(kind, &fs.len());
        }
        m.finish()
    }
}

impl Registry {
    /// Creates an empty hook registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `f` to run whenever `kind` fires.
    pub fn on(&mut self, kind: HookEventKind, f: Func) -> &mut Self {
        self.by_kind.entry(kind).or_default().push(f);
        self
    }

    /// Registers a shell command hook to run whenever `kind` fires.
    pub fn on_command(&mut self, kind: HookEventKind, cfg: CommandHookConfig) -> Result<&mut Self> {
        let f = command_hook(cfg)?;
        self.on(kind, f);
        Ok(self)
    }

    async fn run(&self, ctx: &Ctx, kind: HookEventKind, mut ev: Event) -> Vec<HookResult> {
        ev.kind = kind;
        let mut out = Vec::new();
        for f in self.by_kind.get(&kind).into_iter().flatten() {
            out.push(f(ctx, ev.clone()).await);
        }
        out
    }

    /// Runs every `PreToolUse` hook in registration order, each on the input the hooks before it
    /// left; the first block wins.
    pub async fn pre_tool_use(&self, ctx: &Ctx, name: &str, input: &RawValue) -> PreToolUse {
        let mut ev = Event {
            tool_name: name.to_owned(),
            input: Some(input.to_owned()),
            ..Event::new(HookEventKind::PreToolUse)
        };
        let mut rewritten = false;
        let mut blocked = None;
        for f in self
            .by_kind
            .get(&HookEventKind::PreToolUse)
            .into_iter()
            .flatten()
        {
            let res = f(ctx, ev.clone()).await;
            if res.is_blocked() || res.prevent_continuation {
                blocked.get_or_insert(res.message);
            } else if let Some(u) = res.updated_input
                && !u.get().is_empty()
            {
                ev.input = Some(u);
                rewritten = true;
            }
        }
        match blocked {
            Some(message) => PreToolUse {
                block: true,
                message,
                updated: None,
            },
            None => PreToolUse {
                block: false,
                message: String::new(),
                updated: ev.input.filter(|_| rewritten),
            },
        }
    }

    pub async fn post_tool_use(
        &self,
        ctx: &Ctx,
        name: &str,
        input: &RawValue,
        result: &str,
        is_err: bool,
    ) {
        let _ = self
            .post_tool_use_context(ctx, name, input, result, is_err)
            .await;
    }

    /// Runs `PostToolUse` (and `PostToolUseFailure` when `is_err`) hooks, concatenating the
    /// non-empty block messages and `additional_context` strings returned by hooks.
    pub async fn post_tool_use_context(
        &self,
        ctx: &Ctx,
        name: &str,
        input: &RawValue,
        result: &str,
        is_err: bool,
    ) -> String {
        let ev = Event {
            tool_name: name.to_owned(),
            input: Some(input.to_owned()),
            result: result.to_owned(),
            is_error: is_err,
            ..Event::new(HookEventKind::PostToolUse)
        };
        let mut results = self.run(ctx, HookEventKind::PostToolUse, ev.clone()).await;
        if is_err {
            results.extend(self.run(ctx, HookEventKind::PostToolUseFailure, ev).await);
        }
        let mut ctx_add = String::new();
        for res in results {
            let blocked = res.is_blocked().then_some(res.message);
            for part in blocked.into_iter().chain([res.additional_context]) {
                if part.is_empty() {
                    continue;
                }
                if !ctx_add.is_empty() {
                    ctx_add.push('\n');
                }
                ctx_add.push_str(&part);
            }
        }
        ctx_add
    }

    pub async fn stop(&self, ctx: &Ctx, messages: &[Message]) -> StopOutcome {
        let ev = Event {
            messages: messages.to_vec(),
            ..Event::new(HookEventKind::Stop)
        };
        let mut blocking_errors = Vec::new();
        for res in self.run(ctx, HookEventKind::Stop, ev).await {
            if res.prevent_continuation {
                return StopOutcome {
                    prevent: true,
                    blocking_errors: Vec::new(),
                    message: res.message,
                };
            }
            if res.is_blocked() {
                let msg = if res.additional_context.is_empty() {
                    res.message
                } else {
                    res.additional_context
                };
                blocking_errors.push(msg);
            }
        }
        StopOutcome {
            prevent: false,
            blocking_errors,
            message: String::new(),
        }
    }

    pub async fn fire_user_prompt_submit(&self, ctx: &Ctx, prompt: &str) -> String {
        let ev = Event {
            prompt: prompt.to_owned(),
            ..Event::new(HookEventKind::UserPromptSubmit)
        };
        let mut ctx_add = String::new();
        for res in self.run(ctx, HookEventKind::UserPromptSubmit, ev).await {
            if !res.additional_context.is_empty() {
                ctx_add.push_str(&res.additional_context);
                ctx_add.push('\n');
            }
        }
        ctx_add
    }

    pub async fn fire_session_start(&self, ctx: &Ctx) {
        self.run(
            ctx,
            HookEventKind::SessionStart,
            Event::new(HookEventKind::SessionStart),
        )
        .await;
    }

    pub async fn fire_session_end(&self, ctx: &Ctx) {
        self.run(
            ctx,
            HookEventKind::SessionEnd,
            Event::new(HookEventKind::SessionEnd),
        )
        .await;
    }

    pub async fn fire_subagent_start(&self, ctx: &Ctx, agent_type: &str) {
        let ev = Event {
            agent_type: agent_type.to_owned(),
            ..Event::new(HookEventKind::SubagentStart)
        };
        self.run(ctx, HookEventKind::SubagentStart, ev).await;
    }
}

impl HookRunner for Registry {
    fn pre_tool_use<'a>(
        &'a self,
        ctx: &'a Ctx,
        name: &'a str,
        input: &'a RawValue,
    ) -> BoxFuture<'a, PreToolUse> {
        Box::pin(Self::pre_tool_use(self, ctx, name, input))
    }

    fn post_tool_use<'a>(
        &'a self,
        ctx: &'a Ctx,
        name: &'a str,
        input: &'a RawValue,
        result: &'a str,
        is_err: bool,
    ) -> BoxFuture<'a, ()> {
        Box::pin(Self::post_tool_use(self, ctx, name, input, result, is_err))
    }

    fn post_tool_use_context<'a>(
        &'a self,
        ctx: &'a Ctx,
        name: &'a str,
        input: &'a RawValue,
        result: &'a str,
        is_err: bool,
    ) -> BoxFuture<'a, String> {
        Box::pin(Self::post_tool_use_context(
            self, ctx, name, input, result, is_err,
        ))
    }

    fn stop<'a>(&'a self, ctx: &'a Ctx, messages: &'a [Message]) -> BoxFuture<'a, StopOutcome> {
        Box::pin(Self::stop(self, ctx, messages))
    }

    fn as_hook_firer(&self) -> Option<&dyn HookFirer> {
        Some(self)
    }

    fn as_subagent_starter(&self) -> Option<&dyn SubagentStarter> {
        Some(self)
    }
}

impl HookFirer for Registry {
    fn fire_session_start<'a>(&'a self, ctx: &'a Ctx) -> BoxFuture<'a, ()> {
        Box::pin(Self::fire_session_start(self, ctx))
    }

    fn fire_user_prompt_submit<'a>(
        &'a self,
        ctx: &'a Ctx,
        prompt: &'a str,
    ) -> BoxFuture<'a, String> {
        Box::pin(Self::fire_user_prompt_submit(self, ctx, prompt))
    }

    fn fire_session_end<'a>(&'a self, ctx: &'a Ctx) -> BoxFuture<'a, ()> {
        Box::pin(Self::fire_session_end(self, ctx))
    }
}

impl SubagentStarter for Registry {
    fn fire_subagent_start<'a>(&'a self, ctx: &'a Ctx, agent_type: &'a str) -> BoxFuture<'a, ()> {
        Box::pin(Self::fire_subagent_start(self, ctx, agent_type))
    }
}
