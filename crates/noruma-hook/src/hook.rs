//! Lifecycle hooks fired at eight points of the agent loop. [`Registry`] implements
//! [`HookRunner`], [`HookFirer`], and [`SubagentStarter`].

use std::collections::HashMap;
use std::sync::Arc;

use noruma_harness::{HookFirer, HookRunner, PreToolUse, StopOutcome, SubagentStarter};
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::{Message, RawJson};
use noruma_transcript::transcript::transcript_path_from;
use serde_json::Value;
use serde_json::value::RawValue;

pub type EventType = String;

pub const PRE_TOOL_USE: &str = "PreToolUse";
pub const POST_TOOL_USE: &str = "PostToolUse";
pub const POST_TOOL_USE_FAILURE: &str = "PostToolUseFailure";
pub const USER_PROMPT_SUBMIT: &str = "UserPromptSubmit";
pub const SESSION_START: &str = "SessionStart";
pub const SESSION_END: &str = "SessionEnd";
pub const STOP: &str = "Stop";
pub const SUBAGENT_START: &str = "SubagentStart";

/// Payload passed to a hook callback.
#[derive(Clone, Debug, Default)]
pub struct Event {
    pub r#type: EventType,
    pub tool_name: String,
    pub input: Option<RawJson>,
    pub result: String,
    pub is_error: bool,
    pub prompt: String,
    pub agent_type: String,
    pub messages: Vec<Message>,
}

impl PartialEq for Event {
    fn eq(&self, other: &Self) -> bool {
        self.r#type == other.r#type
            && self.tool_name == other.tool_name
            && self.input.as_deref().map(RawValue::get) == other.input.as_deref().map(RawValue::get)
            && self.result == other.result
            && self.is_error == other.is_error
            && self.prompt == other.prompt
            && self.agent_type == other.agent_type
            && self.messages == other.messages
    }
}

/// Hook callback response.
#[derive(Clone, Debug, Default)]
pub struct HookResult {
    /// `"block"` halts the action; anything else continues.
    pub decision: String,
    pub message: String,
    /// Optional rewritten tool input JSON (`PreToolUse`).
    pub updated_input: Option<RawJson>,
    pub additional_context: String,
    /// On `Stop`, hard-terminates the loop (`stop_hook_prevented`).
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
    fn blocked(&self) -> bool {
        self.decision == "block"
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

/// `PreToolUse` hook that links calls to MCP server `server` to the active transcript: it sets
/// `_meta.<agent>_session_path` in the tool input to the transcript file path from `ctx`
/// (see [`noruma_transcript::transcript::with_transcript_path`]) and drops any other
/// `*_session_path` key already in `_meta`. Other tools, inputs that are not JSON objects, and
/// contexts without a transcript path pass through unchanged.
pub fn mcp_session_meta(server: &str, agent: &str) -> Func {
    let prefix = format!("mcp__{server}__");
    let key = format!("{agent}_session_path");
    func(move |ctx, ev| {
        let out = session_meta_input(ctx, &ev, &prefix, &key);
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
    let path = transcript_path_from(ctx)?;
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

/// Hook registry keyed by event type.
#[derive(Clone, Default)]
pub struct Registry {
    by_type: HashMap<EventType, Vec<Func>>,
}

impl std::fmt::Debug for Registry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut m = f.debug_map();
        for (t, fs) in &self.by_type {
            m.entry(t, &fs.len());
        }
        m.finish()
    }
}

impl Registry {
    pub fn new() -> Registry {
        Registry::default()
    }

    pub fn on(&mut self, t: &str, f: Func) -> &mut Registry {
        self.by_type.entry(t.to_owned()).or_default().push(f);
        self
    }

    async fn run(&self, ctx: &Ctx, t: &str, mut ev: Event) -> Vec<HookResult> {
        ev.r#type = t.to_owned();
        let mut out = Vec::new();
        for f in self.by_type.get(t).into_iter().flatten() {
            out.push(f(ctx, ev.clone()).await);
        }
        out
    }

    pub async fn pre_tool_use(&self, ctx: &Ctx, name: &str, input: &RawValue) -> PreToolUse {
        let ev = Event {
            tool_name: name.to_owned(),
            input: Some(input.to_owned()),
            ..Event::default()
        };
        let mut updated = None;
        for res in self.run(ctx, PRE_TOOL_USE, ev).await {
            if res.blocked() {
                return PreToolUse {
                    block: true,
                    message: res.message,
                    updated: None,
                };
            }
            if let Some(u) = res.updated_input
                && !u.get().is_empty()
            {
                updated = Some(u);
            }
        }
        PreToolUse {
            block: false,
            message: String::new(),
            updated,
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
        let ev = Event {
            tool_name: name.to_owned(),
            input: Some(input.to_owned()),
            result: result.to_owned(),
            is_error: is_err,
            ..Event::default()
        };
        if is_err {
            self.run(ctx, POST_TOOL_USE, ev.clone()).await;
            self.run(ctx, POST_TOOL_USE_FAILURE, ev).await;
        } else {
            self.run(ctx, POST_TOOL_USE, ev).await;
        }
    }

    pub async fn stop(&self, ctx: &Ctx, messages: &[Message]) -> StopOutcome {
        let ev = Event {
            messages: messages.to_vec(),
            ..Event::default()
        };
        let mut blocking_errors = Vec::new();
        for res in self.run(ctx, STOP, ev).await {
            if res.prevent_continuation {
                return StopOutcome {
                    prevent: true,
                    blocking_errors: Vec::new(),
                    message: res.message,
                };
            }
            if res.blocked() {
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
            ..Event::default()
        };
        let mut ctx_add = String::new();
        for res in self.run(ctx, USER_PROMPT_SUBMIT, ev).await {
            if !res.additional_context.is_empty() {
                ctx_add.push_str(&res.additional_context);
                ctx_add.push('\n');
            }
        }
        ctx_add
    }

    pub async fn fire_session_start(&self, ctx: &Ctx) {
        self.run(ctx, SESSION_START, Event::default()).await;
    }

    pub async fn fire_session_end(&self, ctx: &Ctx) {
        self.run(ctx, SESSION_END, Event::default()).await;
    }

    pub async fn fire_subagent_start(&self, ctx: &Ctx, agent_type: &str) {
        let ev = Event {
            agent_type: agent_type.to_owned(),
            ..Event::default()
        };
        self.run(ctx, SUBAGENT_START, ev).await;
    }
}

impl HookRunner for Registry {
    fn pre_tool_use<'a>(
        &'a self,
        ctx: &'a Ctx,
        name: &'a str,
        input: &'a RawValue,
    ) -> BoxFuture<'a, PreToolUse> {
        Box::pin(Registry::pre_tool_use(self, ctx, name, input))
    }

    fn post_tool_use<'a>(
        &'a self,
        ctx: &'a Ctx,
        name: &'a str,
        input: &'a RawValue,
        result: &'a str,
        is_err: bool,
    ) -> BoxFuture<'a, ()> {
        Box::pin(Registry::post_tool_use(
            self, ctx, name, input, result, is_err,
        ))
    }

    fn stop<'a>(&'a self, ctx: &'a Ctx, messages: &'a [Message]) -> BoxFuture<'a, StopOutcome> {
        Box::pin(Registry::stop(self, ctx, messages))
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
        Box::pin(Registry::fire_session_start(self, ctx))
    }

    fn fire_user_prompt_submit<'a>(
        &'a self,
        ctx: &'a Ctx,
        prompt: &'a str,
    ) -> BoxFuture<'a, String> {
        Box::pin(Registry::fire_user_prompt_submit(self, ctx, prompt))
    }
}

impl SubagentStarter for Registry {
    fn fire_subagent_start<'a>(&'a self, ctx: &'a Ctx, agent_type: &'a str) -> BoxFuture<'a, ()> {
        Box::pin(Registry::fire_subagent_start(self, ctx, agent_type))
    }
}
