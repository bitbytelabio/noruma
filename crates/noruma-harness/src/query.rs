//! Agent execution loop. [`query`] streams a completion, surfaces text, thinking, and tool
//! events, runs tool calls through the streaming executor, recovers from max-output-tokens and
//! prompt-too-long, gates the stop transition with hooks, task notifications, and a token budget,
//! enforces turn and wall-clock budgets (with an optional wrap-up phase), and repeats.

use std::collections::{HashMap, HashSet};
use std::error::Error as StdError;
use std::future::Future;
use std::mem;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::task::{Context, Poll};
use std::time::Duration;

use futures::{Stream, StreamExt as _};
use noruma_llm::accumulate::Accumulator;
use noruma_llm::boundary::{
    BoundaryMeta, is_boundary_marker, last_boundary_index, messages_for_api, parse_boundary_meta,
};
use noruma_llm::context::{BoxFuture, BoxStream, CancelFn, Ctx};
use noruma_llm::error::LlmError;
use noruma_llm::provider::{Completion, Provider};
use noruma_llm::skillmsg::{is_todo_reminder, loaded_skills, todo_reminder_message};
use noruma_llm::thinking::{ThinkingBudgets, ThinkingLevel};
use noruma_llm::types::{
    CacheRetention, CompletionRequest, ContentBlock, Message, RawJson, Role, StreamEvent,
    ToolSchema, Usage, empty_raw_json,
};
use noruma_permission::PermissionMode;
use noruma_permission::pipeline::CanUseTool;
use noruma_tool::deferred::{EXECUTE_EXTRA_TOOL_NAME, ToolList, called_tool};
use noruma_tool::registry::Registry;
use noruma_tool::sandbox::SandboxConfig;
use noruma_tool::script::{ScriptScope, ScriptTools};
use noruma_tool::sys::{OsSys, Sys};
use noruma_tool::task::{Manager, WaitOutcome};
use noruma_tool::todo::{TodoStore, render_todo_reminder};
use serde_json::value::RawValue;
use tokio::sync::Semaphore;
use tokio::time::Instant;

use crate::error::HarnessError;
use crate::event::{
    ContinueReason, Event, GoalEvent, GoalEventKind, Terminal, TerminalReason, TtsrAction,
    TtsrEvent, TtsrRuleInfo,
};
use crate::inbox::Inbox;
use crate::streaming::StreamExec;
use crate::untrusted::{frame_untrusted, with_untrusted_note};

/// Event stream returned by [`query`]. Errors are delivered inside the final [`Event::Result`].
pub type EventStream = futures::stream::BoxStream<'static, Event>;

/// Live permission mode provider read on every tool call.
pub type ModeFn = Arc<dyn Fn() -> PermissionMode + Send + Sync>;

/// Fully resolved request to run the agent loop.
#[derive(Clone, Default)]
pub struct QueryInput {
    /// Answers model calls unless [`QueryDeps`] overrides them.
    pub provider: Option<Arc<dyn Provider>>,
    /// System prompt segments.
    pub system: Vec<String>,
    /// Index separating cacheable prefix from dynamic system segments.
    pub dynamic_boundary: Option<usize>,
    /// Conversation history, latest user turn included.
    pub messages: Vec<Message>,
    /// Prepended as the first message of every model call, never stored.
    pub system_reminder: String,
    /// Tool registry; `None` exposes no schemas (tool calls panic if the model emits one).
    pub tools: Option<Arc<Registry>>,
    /// Tools whose schemas are withheld from the model but stay callable.
    pub deferred_tools: Vec<String>,
    /// Which of `deferred_tools` the definition of `ExecuteExtraTool` lists, and when to use them.
    pub tool_list: Arc<ToolList>,
    /// Output token limit (`None` defaults to 32768).
    pub max_tokens: Option<u32>,
    /// Optional sampling temperature.
    pub temperature: Option<f64>,
    /// Maximum tool turns (`None` disables turn limit).
    pub max_turns: Option<usize>,
    /// Wall-clock budget (`None` or zero disables), checked at turn boundaries and enforced on
    /// tools through their context.
    pub max_duration: Option<Duration>,
    /// Maximum concurrent tool calls (`None` defaults to 10).
    pub max_concurrency: Option<usize>,
    /// Use one non-streaming request per model call.
    pub non_streaming: bool,
    /// Working directory for relative tool paths.
    pub working_dir: Option<PathBuf>,
    /// Subagent identifier; non-empty disables the token budget.
    pub agent_id: String,
    /// Directory where oversized tool outputs spill.
    pub tool_output_dir: Option<PathBuf>,
    /// Per-tool output budget in bytes (`None` defaults to 30000).
    pub max_tool_output_chars: Option<usize>,
    /// Frames tool text as untrusted data.
    pub untrusted_output_boundary: bool,
    /// Background task manager whose notifications drain into the conversation.
    pub tasks: Option<Arc<Manager>>,
    /// Enables todo reminders.
    pub todos: Option<Arc<TodoStore>>,
    /// Assistant turns without `TodoWrite` before nudging (`None` defaults to 10).
    pub todo_reminder_turns_since_write: Option<usize>,
    /// Assistant turns between todo reminders (`None` defaults to 10).
    pub todo_reminder_turns_between_reminder: Option<usize>,
    /// Extra `KEY=VALUE` entries for Bash subprocesses.
    pub bash_env: Vec<String>,
    /// Static permission mode when `permission_mode_func` is `None`.
    pub permission_mode: PermissionMode,
    /// Dynamic permission mode override read on every tool call.
    pub permission_mode_func: Option<ModeFn>,
    /// Allow rules.
    pub allowed: Vec<String>,
    /// Deny rules.
    pub disallowed: Vec<String>,
    /// Interactive approval callback.
    pub can_use_tool: Option<CanUseTool>,
    /// Lifecycle hook runner.
    pub hooks: Option<Arc<dyn HookRunner>>,
    /// Time-Traveling Stream Rules evaluator.
    pub ttsr: Option<Arc<dyn TtsrRunner>>,
    /// Context-window compactor.
    pub compactor: Option<Arc<dyn Compactor>>,
    /// Transcript recorder.
    pub recorder: Option<Arc<dyn Recorder>>,
    /// Budget-driven continuation threshold in output tokens (`None` = off).
    pub token_budget: Option<u64>,
    /// Retry a `max_tokens` truncation with a 64000 cap first.
    pub escalate_max_tokens: bool,
    /// Wrap-up phase run when a turn or duration budget is hit.
    pub settlement: Option<Settlement>,
    /// Messages from other agents, injected at turn boundaries.
    pub inbox: Option<Arc<Inbox>>,
    /// Per-request reasoning effort override (`None` = provider default).
    pub reasoning_effort: Option<String>,
    /// Unified cross-provider thinking level (`None` = provider default / legacy fields).
    pub thinking_level: Option<ThinkingLevel>,
    /// Optional per-level thinking token budgets.
    pub thinking_budgets: Option<ThinkingBudgets>,
    /// Suppresses visible thinking summaries where the provider supports it.
    pub hide_thinking_summary: bool,
    /// Per-request Anthropic prompt-cache retention override (`None` = provider default).
    pub cache_retention: Option<CacheRetention>,
    /// Optional OS sandbox forwarded to `ToolContext` for `Bash`, `Monitor`, and PTY `shell_open`.
    pub sandbox: Option<SandboxConfig>,
    /// Autonomous goal-mode gate intercepting premature stops until criteria are verified.
    pub goal: Option<Arc<dyn GoalGate>>,
    /// Starts calls that change something while the model still streams, before the turn is
    /// recorded, unless rules are active ([`Self::ttsr`]). Only for a run that nobody resumes: a
    /// resumed one would not know of them and make the same change again.
    pub eager_calls: bool,
    /// How the scripts of `Bash` and `Eval` reach the tools (`None`: as
    /// [`ScriptTools::install`] set it for the process).
    pub script_tools: Option<Arc<ScriptTools>>,
}

/// Wrap-up phase run when `max_turns` or `max_duration` is hit, or a hook ends the run
/// ([`HookRunner::settle_after_tools`]).
#[derive(Clone, Debug, Default)]
pub struct Settlement {
    /// Wrap-up instruction (empty = off).
    pub prompt: String,
    /// Wrap-up phase's own turn budget (`None` defaults to 2).
    pub max_turns: Option<usize>,
    /// Tools refused during wrap-up; their schemas stay in the request.
    pub disabled_tools: Vec<String>,
    /// Per-reason wrap-up prompt override (non-empty replaces `prompt`).
    pub prompt_by_reason: HashMap<TerminalReason, String>,
}

impl Settlement {
    fn prompt_for(&self, reason: TerminalReason) -> &str {
        match self.prompt_by_reason.get(&reason) {
            Some(p) if !p.is_empty() => p,
            _ => &self.prompt,
        }
    }
}

/// Outcome of [`GoalGate::on_stop_attempt`] when the model tries to end the loop without tool calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GoalStopDecision {
    /// Goal is inactive or already satisfied; allow the run to complete normally.
    AllowStop,
    /// Goal is still unsatisfied; inject `nudge` as a user message and continue the loop.
    Continue { nudge: String, iteration: usize },
    /// Goal ended without completion (e.g. blocked or continuation budget exhausted).
    Terminate {
        reason: TerminalReason,
        message: Option<String>,
        iteration: usize,
    },
}

/// Autonomous goal-mode loop gate (implemented by `noruma-plan::goal::GoalController`).
pub trait GoalGate: Send + Sync {
    fn begin_prompt(&self) {}
    fn take_completion(&self) -> Option<(usize, String)> {
        None
    }
    /// Returns `true` while a goal is actively driving the loop.
    fn is_active(&self) -> bool;

    /// Optional dynamic system prompt segment appended after `dynamic_boundary` while active.
    fn system_prompt(&self) -> Option<String> {
        None
    }

    /// Notifies the gate that the model executed at least one tool call on this turn.
    fn on_tool_turn(&self) {}

    /// Consulted when `tool_uses == 0` and the model attempts to stop.
    fn on_stop_attempt<'a>(
        &'a self,
        ctx: &'a Ctx,
        assistant_text: &'a str,
        messages: &'a [Message],
    ) -> BoxFuture<'a, GoalStopDecision>;
}

/// Context-window management (implemented by `noruma-compaction` and `noruma-noa-adapter`).
/// Compaction is non-destructive; the model only sees `messages_for_api(messages)` unless
/// [`Compactor::view`] answers.
pub trait Compactor: Send + Sync {
    /// Opt in only when no operation reads the prefix before the last boundary.
    fn active_suffix_only(&self) -> bool {
        false
    }
    fn reset(&self) {}
    fn bound_session(&self) -> Option<&str> {
        None
    }
    /// `live` is the next request without its history; its `messages` hold only what the loop
    /// inserts before history. A handoff replays it to read the provider prompt cache.
    fn prepare<'a>(
        &'a self,
        ctx: &'a Ctx,
        msgs: Vec<Message>,
        measured: u64,
        _extent: usize,
        _overhead: u64,
        _live: &'a CompletionRequest,
    ) -> BoxFuture<'a, Vec<Message>> {
        self.pre(ctx, msgs, measured)
    }
    /// Conditions history before a model request; `last_input_tokens` is the size the previous
    /// response reported (`0` before the first).
    fn pre<'a>(
        &'a self,
        ctx: &'a Ctx,
        msgs: Vec<Message>,
        last_input_tokens: u64,
    ) -> BoxFuture<'a, Vec<Message>>;
    /// One forced compaction after a prompt-too-long error; `Some(compacted)` retries.
    fn reactive<'a>(
        &'a self,
        ctx: &'a Ctx,
        msgs: &'a [Message],
    ) -> BoxFuture<'a, Option<Vec<Message>>>;
    /// Whether a model error indicates context-window overflow.
    fn is_overflow(&self, err: &(dyn StdError + 'static)) -> bool;
    /// Optional non-destructive view replacing the request's messages.
    fn view(&self, _ctx: &Ctx, _msgs: &[Message]) -> Option<Vec<Message>> {
        None
    }
}

/// Prompt-scoped usage sink for compaction requests. Record before a retry
/// can suspend, even when the caller later drops the prompt stream.
#[derive(Default)]
pub struct AuxiliaryUsage {
    total: Mutex<Usage>,
    recorder: Option<Arc<dyn Recorder>>,
}
impl AuxiliaryUsage {
    pub fn record(ctx: &Ctx, usage: Usage) {
        if usage != Usage::default()
            && let Some(meter) = ctx.extension::<Self>()
        {
            *meter.total.lock().expect("summary usage") += usage;
            if let Some(r) = &meter.recorder {
                r.record_discarded_usage(usage);
            }
        }
    }
}

/// The request a turn is about to send, without its history: the model settings, system prompt,
/// tools and host reminder. [`Compactor::prepare`] and [`Compactor::reactive`] find it on their
/// context, so that a summary request can start like the conversation's own requests and read
/// the conversation from the provider's prompt cache.
#[derive(Clone)]
pub struct RequestPrefix(Arc<CompletionRequest>);

impl RequestPrefix {
    /// The prefix on `ctx`; its `messages` hold only what precedes the history.
    #[must_use]
    pub fn of(ctx: &Ctx) -> Option<Arc<CompletionRequest>> {
        ctx.extension::<Self>().map(|p| Arc::clone(&p.0))
    }
}

/// The last compaction of the history that a model call continues. Requests do not show where it
/// was, so every call of the loop has it on its context: whoever records the call can tell the
/// summary, the first message of the history then, from a message that only reads like one.
pub struct LastCompaction(BoundaryMeta);

impl LastCompaction {
    /// `ctx` for a model call that continues `history`.
    #[must_use]
    pub fn note(ctx: &Ctx, history: &[Message]) -> Ctx {
        match last_boundary_index(history).and_then(|i| parse_boundary_meta(&history[i])) {
            Some(meta) => ctx.with_extension(Self(meta)),
            None => ctx.clone(),
        }
    }

    /// The compaction noted on `ctx`; `None` for a history that was never compacted.
    #[must_use]
    pub fn of(ctx: &Ctx) -> Option<&BoundaryMeta> {
        ctx.extension::<Self>().map(|c| &c.0)
    }
}

/// Transcript persistence (implemented by `noruma-transcript`).
pub trait Recorder: Send + Sync {
    /// Records one new message in birth order; `usage` is the turn's token delta for assistant
    /// messages, zero otherwise.
    fn record_message(&self, m: &Message, usage: Usage);
    /// Records a boundary compaction snapshot (marker, summary, re-injections, kept tail).
    fn record_compaction(&self, meta: &BoundaryMeta, snapshot: &[Message]);
    /// Accounts for discarded attempts without persisting their content.
    fn record_discarded_usage(&self, _usage: Usage) {}
    /// Records injected rule names.
    fn record_ttsr_injection(&self, _rule_names: &[String]) {}
}

/// Stream source evaluated by [`TtsrRunner`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TtsrSource {
    #[default]
    Text,
    Thinking,
    Tool,
    /// What the run was asked to do, checked before its first request.
    Prompt,
}

/// Context passed into [`TtsrRunner::check_delta`] and [`TtsrRunner::check_final`].
#[derive(Clone, Debug, Default)]
pub struct TtsrCheckContext<'a> {
    pub source: TtsrSource,
    /// Stable stream key within an attempt (`"text"`, `"thinking"`, or tool call id).
    pub stream_key: &'a str,
    /// Tool name when `source == TtsrSource::Tool`.
    pub tool_name: &'a str,
    /// True when the block/stream finished (`*_end` or finalized non-streaming block).
    pub is_final: bool,
    /// True during end-of-message sweep for deferred non-interrupting rules.
    pub deferred_only: bool,
}

/// Decision produced by [`TtsrRunner`] when one or more rules match.
#[derive(Clone, Debug, Default)]
pub struct TtsrMatchOutcome {
    /// True when at least one matched rule requires immediate mid-stream abort + retry.
    pub interrupt: bool,
    /// True for `discard` context mode, false for `keep`.
    pub discard_context: bool,
    /// Matched rule metadata (deduplicated).
    pub rules: Vec<TtsrRuleInfo>,
    /// Pre-rendered `<system-interrupt>` or `<system-reminder>` text for immediate use.
    pub rendered: String,
    /// Matched rule names to persist and mark injected.
    pub rule_names: Vec<String>,
}

/// Runtime Time-Traveling Stream Rules evaluator (implemented by `noruma-ttsr::TtsrManager`).
pub trait TtsrRunner: Send + Sync {
    /// Fast gate: false when disabled or no rules are registered.
    fn is_active(&self) -> bool;

    /// Resets per-attempt stream buffers at the start of every model request attempt.
    fn reset_attempt(&self);

    /// Evaluates an incremental stream delta (`text`, `thinking`, or tool-input JSON chunk).
    fn check_delta(&self, delta: &str, ctx: &TtsrCheckContext<'_>) -> Option<TtsrMatchOutcome>;

    /// Evaluates a finalized block (full `text`, full `thinking`, or finalized tool-input JSON).
    fn check_final(&self, content: &str, ctx: &TtsrCheckContext<'_>) -> Option<TtsrMatchOutcome>;

    /// Marks `rule_names` as injected in memory for repeat/cooldown tracking.
    fn mark_injected(&self, rule_names: &[String], is_interrupt_retry: bool);

    /// Advances the completed-turn counter (`repeat_gap` / `always` cooldowns).
    fn on_turn_end(&self);

    /// Restores previously injected rule names (called on `Session::resume`).
    fn restore_injected(&self, rule_names: &[String]);

    /// Clears session-local injection history and turn counter (called on `Session::reset`).
    fn reset_session(&self);

    /// Renders a combined `<system-interrupt>` / `<system-reminder>` prompt body.
    fn render_message(&self, action: TtsrAction, rules: &[TtsrRuleInfo]) -> String;

    /// Guidance messages for the skills `rules` load, appended right after the rendered rule
    /// message; the skills in `loaded` are in the conversation already and are left out.
    /// Default: none.
    fn skill_messages(&self, _rules: &[TtsrRuleInfo], _loaded: &[String]) -> Vec<Message> {
        Vec::new()
    }
}

/// Outcome of a `PreToolUse` hook.
#[derive(Clone, Debug, Default)]
pub struct PreToolUse {
    pub block: bool,
    pub message: String,
    pub updated: Option<RawJson>,
}

impl PartialEq for PreToolUse {
    fn eq(&self, other: &Self) -> bool {
        self.block == other.block
            && self.message == other.message
            && self.updated.as_deref().map(RawValue::get)
                == other.updated.as_deref().map(RawValue::get)
    }
}

impl Eq for PreToolUse {}

/// Outcome of a `Stop` hook.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StopOutcome {
    pub prevent: bool,
    pub blocking_errors: Vec<String>,
    pub message: String,
}

/// Lifecycle hooks (implemented by `noruma-hook`).
pub trait HookRunner: Send + Sync {
    fn pre_tool_use<'a>(
        &'a self,
        ctx: &'a Ctx,
        name: &'a str,
        input: &'a RawValue,
    ) -> BoxFuture<'a, PreToolUse>;
    fn post_tool_use<'a>(
        &'a self,
        ctx: &'a Ctx,
        name: &'a str,
        input: &'a RawValue,
        result: &'a str,
        is_err: bool,
    ) -> BoxFuture<'a, ()>;
    /// Runs `PostToolUse` (and `PostToolUseFailure` on error) hooks and returns any optional
    /// `additional_context` to feed back into the loop.
    fn post_tool_use_context<'a>(
        &'a self,
        ctx: &'a Ctx,
        name: &'a str,
        input: &'a RawValue,
        result: &'a str,
        is_err: bool,
    ) -> BoxFuture<'a, String> {
        Box::pin(async move {
            self.post_tool_use(ctx, name, input, result, is_err).await;
            String::new()
        })
    }
    fn stop<'a>(&'a self, ctx: &'a Ctx, messages: &'a [Message]) -> BoxFuture<'a, StopOutcome>;
    /// Returns `true` to end the loop cleanly right after tool results are recorded (for
    /// terminal structured-output tools such as `final_output`).
    fn stop_after_tools(&self, _messages: &[Message]) -> bool {
        false
    }
    /// Asked after each batch of tool results until the wrap-up starts. A text ends the run with
    /// [`TerminalReason::HookStopped`], after the wrap-up of its [`Settlement`] if it has one:
    /// the text is told to the model in front of the wrap-up prompt and says why the run ends.
    fn settle_after_tools(&self, _ctx: &Ctx) -> Option<String> {
        None
    }
    fn as_hook_firer(&self) -> Option<&dyn HookFirer> {
        None
    }
    fn as_subagent_starter(&self) -> Option<&dyn SubagentStarter> {
        None
    }
}

/// Optional host-fired lifecycle hooks.
pub trait HookFirer: Send + Sync {
    fn fire_session_start<'a>(&'a self, ctx: &'a Ctx) -> BoxFuture<'a, ()>;
    fn fire_user_prompt_submit<'a>(
        &'a self,
        ctx: &'a Ctx,
        prompt: &'a str,
    ) -> BoxFuture<'a, String>;
    /// Fires `SessionEnd` hooks when a session closes asynchronously.
    fn fire_session_end<'a>(&'a self, _ctx: &'a Ctx) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }
}

/// Optional subagent-start hook capability accessed through [`HookRunner::as_subagent_starter`].
pub trait SubagentStarter: Send + Sync {
    fn fire_subagent_start<'a>(&'a self, ctx: &'a Ctx, agent_type: &'a str) -> BoxFuture<'a, ()>;
}

/// Streaming model call seam.
pub type CallModelFn =
    Arc<dyn Fn(&Ctx, CompletionRequest) -> BoxStream<StreamEvent, LlmError> + Send + Sync>;

/// Non-streaming model call seam.
pub type CallModelSyncFn = Arc<
    dyn for<'a> Fn(&'a Ctx, CompletionRequest) -> BoxFuture<'a, Result<Completion, LlmError>>
        + Send
        + Sync,
>;

/// Identifier generator seam.
pub type NewIdFn = Arc<dyn Fn() -> String + Send + Sync>;

/// Wraps a closure as a [`CallModelSyncFn`].
pub fn call_model_sync_fn<F>(f: F) -> CallModelSyncFn
where
    F: for<'a> Fn(&'a Ctx, CompletionRequest) -> BoxFuture<'a, Result<Completion, LlmError>>
        + Send
        + Sync
        + 'static,
{
    Arc::new(f)
}

/// Injectable side-effect boundaries for [`query`].
#[derive(Clone, Default)]
pub struct QueryDeps {
    pub call_model: Option<CallModelFn>,
    pub call_model_sync: Option<CallModelSyncFn>,
    pub new_id: Option<NewIdFn>,
    pub sys: Option<Arc<dyn Sys>>,
}

impl QueryDeps {
    /// Installs provider defaults and a monotonic `id_<n>` generator where unset.
    pub fn with_defaults(&mut self, input: &QueryInput) {
        if self.call_model.is_none()
            && let Some(p) = &input.provider
        {
            let p = Arc::clone(p);
            self.call_model = Some(Arc::new(move |ctx, req| p.stream(ctx, req)));
        }
        if self.call_model_sync.is_none()
            && let Some(p) = &input.provider
        {
            let p = Arc::clone(p);
            self.call_model_sync = Some(call_model_sync_fn(move |ctx, req| {
                let p = Arc::clone(&p);
                Box::pin(async move { p.complete(ctx, req).await })
            }));
        }
        if self.new_id.is_none() {
            let n = AtomicU64::new(0);
            self.new_id = Some(Arc::new(move || {
                format!("id_{}", n.fetch_add(1, Ordering::Relaxed).wrapping_add(1))
            }));
        }
    }
}

/// Runs the agent loop and returns its event stream. The last event is always [`Event::Result`]
/// carrying a [`Terminal`], unless the consumer drops the stream early.
///
/// # Panics
///
/// Panics when the model calls a tool and `input.tools` is `None`, or on a model call with
/// neither `input.provider` nor the matching [`QueryDeps`] function.
pub fn query(ctx: &Ctx, input: QueryInput, deps: QueryDeps) -> EventStream {
    query_with_limit(ctx, input, deps, MAX_LOOP_ITERATIONS)
}

fn query_with_limit(
    ctx: &Ctx,
    mut input: QueryInput,
    mut deps: QueryDeps,
    max_iterations: usize,
) -> EventStream {
    deps.with_defaults(&input);
    if input.untrusted_output_boundary {
        input.system = with_untrusted_note(mem::take(&mut input.system));
    }
    let conc = input.max_concurrency.filter(|&c| c > 0).unwrap_or(10);
    let messages = mem::take(&mut input.messages);
    let sys = deps.sys.clone().unwrap_or_else(|| Arc::new(OsSys));
    let ctx = if ctx.working_dir().is_none()
        && let Some(wd) = input
            .working_dir
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
    {
        ctx.with_working_dir(wd)
    } else {
        ctx.clone()
    };
    let scripts = input.tools.as_ref().map(|registry| {
        let tools = input.script_tools.clone();
        Arc::new(ScriptScope::new(
            tools.or_else(ScriptTools::installed).unwrap_or_default(),
            Arc::clone(registry),
            input.deferred_tools.iter().cloned().collect(),
        ))
    });
    let shared = Arc::new(Shared {
        scripts,
        ctx: ctx.clone(),
        tool_ctx: RwLock::new(ctx.clone()),
        settling: AtomicBool::new(false),
        sem: Semaphore::new(conc.min(Semaphore::MAX_PERMITS)),
        sys,
        input,
    });
    let slot = Arc::new(Mutex::new(None));
    let l = Loop {
        ctx,
        sh: shared,
        deps,
        co: Co {
            slot: Arc::clone(&slot),
        },
        messages,
        usage: Usage::default(),
        last_input_tokens: 0,
        auxiliary: Usage::default(),
        turn_count: 0,
        boundary_count: 0,
        start_time: Instant::now(),
        settling: false,
        settle_reason: TerminalReason::Completed,
        settle_turn: 0,
        max_output_tokens_override: None,
        max_output_tokens_recovery_count: 0,
        has_attempted_reactive_compact: false,
        content_policy_retries: 0,
        stream_retries: 0,
        empty_answers: 0,
        stop_hook_blocks: 0,
        ttsr_retries_this_turn: 0,
        budget: BudgetTracker::default(),
        last_continue: ContinueReason::NextTurn,
    };
    Box::pin(Gen {
        fut: Some(Box::pin(l.run(max_iterations))),
        slot,
    })
}

// ---------------------------------------------------------------- the generator

pub(crate) struct Co {
    slot: Arc<Mutex<Option<Event>>>,
}

fn take_slot(slot: &Mutex<Option<Event>>) -> Option<Event> {
    lock_slot(slot).take()
}

fn lock_slot(slot: &Mutex<Option<Event>>) -> MutexGuard<'_, Option<Event>> {
    slot.lock()
        .expect("no code panics while holding the event slot")
}

impl Co {
    pub(crate) async fn emit(&self, ev: Event) {
        *lock_slot(&self.slot) = Some(ev);
        YieldOnce(false).await;
    }
}

struct YieldOnce(bool);

impl Future for YieldOnce {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            Poll::Ready(())
        } else {
            self.0 = true;
            Poll::Pending
        }
    }
}

struct Gen {
    fut: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
    slot: Arc<Mutex<Option<Event>>>,
}

impl Stream for Gen {
    type Item = Event;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let Some(fut) = self.fut.as_mut() else {
            return Poll::Ready(None);
        };
        let done = fut.as_mut().poll(cx).is_ready();
        if done {
            self.fut = None;
        }
        match take_slot(&self.slot) {
            Some(ev) => Poll::Ready(Some(ev)),
            None if done => Poll::Ready(None),
            None => Poll::Pending,
        }
    }
}

// ---------------------------------------------------------------- the loop

pub(crate) struct Shared {
    /// What scripts may call; `None` without tools.
    pub(crate) scripts: Option<Arc<ScriptScope>>,
    pub(crate) ctx: Ctx,
    tool_ctx: RwLock<Ctx>,
    /// Set once the wrap-up starts: calls to `Settlement::disabled_tools` are refused from then.
    settling: AtomicBool,
    pub(crate) input: QueryInput,
    pub(crate) sem: Semaphore,
    pub(crate) sys: Arc<dyn Sys>,
}

impl Shared {
    /// Whether the wrap-up refuses calls to `tool`.
    pub(crate) fn settlement_refuses(&self, tool: &str) -> bool {
        if !self.settling.load(Ordering::Relaxed) {
            return false;
        }
        let Some(s) = &self.input.settlement else {
            return false;
        };
        s.disabled_tools.iter().any(|disabled| disabled == tool)
    }

    fn set_tool_ctx(&self, ctx: Ctx) {
        let mut g = self
            .tool_ctx
            .write()
            .expect("no code panics while holding the tool context");
        *g = ctx;
    }

    pub(crate) fn tool_ctx(&self) -> Ctx {
        self.tool_ctx
            .read()
            .expect("no code panics while holding the tool context")
            .clone()
    }
}

pub(crate) fn registry(sh: &Shared) -> &Registry {
    match &sh.input.tools {
        Some(r) => r,
        None => panic!("harness: the model called a tool but QueryInput.tools is None"),
    }
}

/// Rewrites `name` to the registered spelling when the model got only its case or its word
/// separators wrong.
fn canonicalize_tool_name(sh: &Shared, name: &mut String) {
    // Not `registry()`: with no registry the call must still fail later, at dispatch.
    if let Some(r) = &sh.input.tools
        && let Some(c) = r.respelled(name)
    {
        *name = c;
    }
}

#[derive(Default)]
struct BudgetTracker {
    continuation_count: usize,
    last_global_turn_tokens: u64,
    last_delta_tokens: u64,
}

const BUDGET_COMPLETION_THRESHOLD_NUM: u128 = 9;
const BUDGET_COMPLETION_THRESHOLD_DEN: u128 = 10;
const BUDGET_DIMINISHING_THRESHOLD: u64 = 500;
const ESCALATED_MAX_TOKENS: u32 = 64_000;
const DEFAULT_MAX_TOKENS: u32 = 32_768;
const MAX_OUTPUT_TOKENS_RECOVERY_LIMIT: usize = 3;
const MAX_LOOP_ITERATIONS: usize = 10_000;
const MAX_TTSR_RETRIES_PER_TURN: usize = 8;
const MAX_STREAM_RETRIES: u32 = 3;
const STREAM_RETRY_BACKOFF: Duration = Duration::from_millis(250);
/// Stop attempts in a row the stop hooks may hold back, so that a hook which always blocks
/// cannot keep the run going forever.
const MAX_STOP_HOOK_BLOCKS: usize = 8;
const DEFAULT_TODO_TURNS: usize = 10;
/// Stop reason of an answer that ended because the context window was full.
const WINDOW_EXCEEDED: &str = "model_context_window_exceeded";
const RESUME_CUT_ANSWER: &str = "Output token limit hit. Resume directly — no apology, no recap of what you already wrote. Continue exactly where you left off.";
const EMPTY_ANSWER_NUDGE: &str = "Your last answer was empty: no text and no tool call. If work remains, go on with the next tool call. If the task is done, say so in one sentence.";

struct Turn {
    asst: Message,
    exec: StreamExec,
    stop_reason: String,
    err: Option<HarnessError>,
    /// The provider delivered at least one event of the answer.
    begun: bool,
    ttsr_interrupt: Option<TtsrMatchOutcome>,
    ttsr_prose_rules: Vec<TtsrRuleInfo>,
    ttsr_tool_reminders: Vec<TtsrRuleInfo>,
}

enum Held {
    Free,
    Injected,
    Interrupted,
}

struct Loop {
    ctx: Ctx,
    sh: Arc<Shared>,
    deps: QueryDeps,
    co: Co,
    messages: Vec<Message>,
    usage: Usage,
    last_input_tokens: u64,
    auxiliary: Usage,
    turn_count: usize,
    boundary_count: usize,
    start_time: Instant,
    settling: bool,
    settle_reason: TerminalReason,
    settle_turn: usize,
    max_output_tokens_override: Option<u32>,
    max_output_tokens_recovery_count: usize,
    has_attempted_reactive_compact: bool,
    content_policy_retries: u32,
    /// Broken streams asked for again since the last whole answer.
    stream_retries: u32,
    /// Answers with neither text nor a call since the last one that had some.
    empty_answers: u32,
    /// Stop attempts in a row a stop hook held back.
    stop_hook_blocks: usize,
    ttsr_retries_this_turn: usize,
    budget: BudgetTracker,
    last_continue: ContinueReason,
}

struct StopTool(CancelFn);

impl Drop for StopTool {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

impl Loop {
    async fn emit(&self, ev: Event) {
        self.co.emit(ev).await;
    }

    fn record(&self, m: &Message, u: Usage) {
        if let Some(r) = &self.sh.input.recorder {
            r.record_message(m, u);
        }
    }

    fn push(&mut self, m: Message, u: Usage) {
        self.record(&m, u);
        self.messages.push(m);
    }

    fn active_ttsr(&self) -> Option<&Arc<dyn TtsrRunner>> {
        self.sh.input.ttsr.as_ref().filter(|t| t.is_active())
    }

    fn record_ttsr_injection(&self, names: &[String]) {
        if !names.is_empty()
            && let Some(r) = &self.sh.input.recorder
        {
            r.record_ttsr_injection(names);
        }
    }

    fn notify_ttsr_turn_end(&self) {
        if let Some(t) = &self.sh.input.ttsr {
            t.on_turn_end();
        }
    }

    fn inject_task_notifications(&mut self) -> bool {
        let Some(tasks) = &self.sh.input.tasks else {
            return false;
        };
        let notes = tasks.drain_notifications();
        if notes.is_empty() {
            return false;
        }
        let joined: Vec<String> = notes
            .iter()
            .map(noruma_tool::task::Notification::render)
            .collect();
        let mut report = joined.join("\n");
        if self.sh.input.untrusted_output_boundary {
            report = frame_untrusted(&report);
        }
        self.push(Message::user_text(report), Usage::default());
        true
    }

    fn inject_inbox(&mut self) -> bool {
        let Some(inbox) = &self.sh.input.inbox else {
            return false;
        };
        let msgs = inbox.drain();
        if msgs.is_empty() {
            return false;
        }
        let mut text = msgs.join("\n\n");
        // Only its subagents write to the main session; a subagent is steered by its spawner.
        if self.sh.input.untrusted_output_boundary && self.sh.input.agent_id.is_empty() {
            text = frame_untrusted(&text);
        }
        self.push(Message::user_text(text), Usage::default());
        true
    }

    async fn await_background(&mut self) -> Held {
        let sh = Arc::clone(&self.sh);
        let Some(tasks) = &sh.input.tasks else {
            return Held::Free;
        };
        if !tasks.has_running_holders() {
            return Held::Free;
        }
        let ctx = sh.tool_ctx();
        let inbox = async {
            match &sh.input.inbox {
                Some(i) => i.wait_nonempty().await,
                None => std::future::pending().await,
            }
        };
        let outcome = tokio::select! {
            o = tasks.wait_for_activity(&ctx, None, true) => o,
            () = inbox => WaitOutcome::Notified,
        };
        if self.inject_inbox() | self.inject_task_notifications() {
            Held::Injected
        } else if outcome == WaitOutcome::Cancelled {
            Held::Interrupted
        } else {
            Held::Free
        }
    }

    fn record_new_boundary(&mut self) {
        let Some(rec) = &self.sh.input.recorder else {
            return;
        };
        let c = count_boundaries(&self.messages);
        if c <= self.boundary_count {
            return;
        }
        if let Some(i) = last_boundary_index(&self.messages) {
            let meta = parse_boundary_meta(&self.messages[i]).unwrap_or_default();
            rec.record_compaction(&meta, &self.messages[i..]);
        }
        self.boundary_count = c;
    }

    /// Records the working history anew after tool output in it was withheld: a resume from the
    /// original records would bring the rejected output back.
    fn record_withheld(&self) {
        let Some(rec) = &self.sh.input.recorder else {
            return;
        };
        let start = last_boundary_index(&self.messages).unwrap_or(0);
        let meta = parse_boundary_meta(&self.messages[start]).unwrap_or_else(|| BoundaryMeta {
            trigger: "content_policy".to_owned(),
            ..BoundaryMeta::default()
        });
        rec.record_compaction(&meta, &self.messages[start..]);
    }

    fn collect_auxiliary(&mut self, ctx: &Ctx) {
        if let Some(meter) = ctx.extension::<AuxiliaryUsage>() {
            self.auxiliary = *meter.total.lock().expect("summary usage");
        }
    }

    async fn emit_completion(&self) {
        if let Some((iteration, message)) = self
            .sh
            .input
            .goal
            .as_ref()
            .and_then(|g| g.take_completion())
        {
            self.emit(Event::Goal(GoalEvent {
                kind: GoalEventKind::Completed,
                iteration,
                message,
            }))
            .await;
        }
    }

    async fn finish(&mut self, reason: TerminalReason, err: Option<HarnessError>, text: String) {
        self.emit_completion().await;
        let terminal = Terminal {
            reason,
            err,
            usage: self.usage + self.auxiliary,
            turns: self.turn_count,
            messages: Arc::new(mem::take(&mut self.messages)),
            text,
        };
        self.emit(Event::Result(Box::new(terminal))).await;
    }

    fn max_tokens(&self) -> u32 {
        self.max_output_tokens_override
            .or_else(|| self.sh.input.max_tokens.filter(|&n| n > 0))
            .unwrap_or(DEFAULT_MAX_TOKENS)
    }

    fn ctx_err(&self) -> Option<HarnessError> {
        self.ctx.err().map(HarnessError::Ctx)
    }

    async fn run(mut self, max_iterations: usize) {
        let sh = Arc::clone(&self.sh);
        let i = &sh.input;
        let mut schemas: Vec<ToolSchema> = Vec::new();
        if let Some(tools) = &i.tools {
            schemas = tools.schemas();
            if !i.deferred_tools.is_empty() {
                schemas = filter_tool_schemas(schemas, &i.deferred_tools);
            }
            if let Some(scope) = sh.scripts.as_ref().filter(|scope| scope.has_commands())
                && let Some(bash) = schemas.iter_mut().find(|s| s.name == "Bash")
            {
                bash.description.push_str(&scope.note());
            }
            if let Some(scope) = &sh.scripts
                && let Some(runner) = schemas
                    .iter_mut()
                    .find(|s| s.name == EXECUTE_EXTRA_TOOL_NAME)
            {
                runner.description.push_str(&scope.list_note(&i.tool_list));
            }
        }
        self.turn_count = 1;
        self.boundary_count = count_boundaries(&self.messages);
        self.start_time = Instant::now();
        sh.set_tool_ctx(self.ctx.clone());
        let max_duration = i.max_duration.filter(|d| !d.is_zero());
        let _stop_tool = if let Some(dur) = max_duration {
            let deadline = self
                .start_time
                .checked_add(dur)
                .unwrap_or_else(|| self.start_time + Duration::from_secs(86400 * 365 * 30));
            let (tool_ctx, stop) = self.ctx.with_deadline(deadline);
            sh.set_tool_ctx(tool_ctx);
            Some(StopTool(stop))
        } else {
            None
        };
        let mut continuation = String::new();
        let mut served = HashSet::new();
        let mut measured_extent = 0;
        let mut prior_overhead = 0;
        let compact_ctx = if i.compactor.is_some() {
            self.ctx.with_extension(AuxiliaryUsage {
                total: Mutex::default(),
                recorder: i.recorder.clone(),
            })
        } else {
            self.ctx.clone()
        };
        if let Some(g) = &i.goal {
            g.begin_prompt();
        }
        let schema_bytes = |schemas: &[ToolSchema]| {
            schemas
                .iter()
                .map(|s| {
                    s.name.len()
                        + s.description.len()
                        + serde_json::to_vec(&s.input_schema).map_or(0, |v| v.len())
                })
                .sum::<usize>()
        };
        let mut schema_size = None;
        let mut iterations: usize = 0;
        loop {
            if let Some(err) = self.ctx_err() {
                return self
                    .finish(TerminalReason::AbortedStreaming, Some(err), String::new())
                    .await;
            }
            if self.last_continue != ContinueReason::NextTurn {
                self.emit(Event::Continue(self.last_continue)).await;
            }
            if iterations > 0
                && !self.settling
                && max_duration.is_some_and(|d| self.start_time.elapsed() >= d)
            {
                if self.begin_settlement(TerminalReason::Timeout) {
                    sh.set_tool_ctx(self.ctx.clone());
                    self.last_continue = ContinueReason::NextTurn;
                } else {
                    return self
                        .finish(TerminalReason::Timeout, None, String::new())
                        .await;
                }
            }
            iterations += 1;
            if iterations > max_iterations {
                return self
                    .finish(TerminalReason::MaxTurns, None, String::new())
                    .await;
            }

            self.maybe_inject_todo_reminder();
            let mut request = Arc::new(self.request_prefix(&schemas));
            if let Some(c) = &i.compactor {
                let bytes = match schema_size {
                    Some((n, bytes)) if n == schemas.len() => bytes,
                    _ => {
                        let bytes = schema_bytes(&schemas);
                        schema_size = Some((schemas.len(), bytes));
                        bytes
                    }
                };
                let overhead = (bytes
                    + i.system_reminder.len()
                    + request.system.iter().map(String::len).sum::<usize>())
                .div_ceil(3) as u64;
                let mut measured = mem::take(&mut self.last_input_tokens);
                if measured != 0 {
                    measured = measured
                        .saturating_sub(prior_overhead)
                        .saturating_add(overhead);
                }
                prior_overhead = overhead;
                let msgs = mem::take(&mut self.messages);
                let ctx = compact_ctx.with_extension(RequestPrefix(Arc::clone(&request)));
                self.messages = c
                    .prepare(&ctx, msgs, measured, measured_extent, overhead, &request)
                    .await;
                self.collect_auxiliary(&ctx);
                self.record_new_boundary();
            }

            let usage_before = self.usage;
            Arc::make_mut(&mut request)
                .messages
                .extend(self.request_messages());
            let mut turn = self.stream_and_execute(Arc::unwrap_or_clone(request)).await;
            if let Some(outcome) = turn.ttsr_interrupt {
                if let Some(cerr) = self.ctx_err() {
                    if let Some(r) = &i.recorder {
                        r.record_discarded_usage(usage_delta(usage_before, self.usage));
                    }
                    return self
                        .finish(TerminalReason::AbortedStreaming, Some(cerr), String::new())
                        .await;
                }
                let turn_usage = usage_delta(usage_before, self.usage);
                let skill_msgs = i
                    .ttsr
                    .as_ref()
                    .map(|t| t.skill_messages(&outcome.rules, &loaded_skills(&self.messages)))
                    .unwrap_or_default();
                self.emit(Event::Ttsr(TtsrEvent {
                    action: TtsrAction::Interrupt,
                    rules: outcome.rules,
                    discarded: outcome.discard_context,
                }))
                .await;
                let mut recorded = false;
                if !outcome.discard_context {
                    let emitted = turn.exec.emitted_tool_ids();
                    let kept: Vec<ContentBlock> = turn
                        .asst
                        .content
                        .into_iter()
                        .filter(|b| match b {
                            ContentBlock::ToolUse { id, .. } => emitted.contains(id),
                            ContentBlock::Thinking { signature, .. } => {
                                !signature.trim().is_empty()
                            }
                            _ => true,
                        })
                        .collect();
                    if !kept.is_empty() {
                        self.push(Message::new(Role::Assistant, kept), turn_usage);
                        recorded = true;
                        if turn.exec.has_tools() {
                            const SIBLING_MSG: &str = "TTSR interrupt on another tool call";
                            turn.exec.drain_synthetic_with(&self.co, SIBLING_MSG).await;
                            let results =
                                Message::new(Role::User, turn.exec.results_with(SIBLING_MSG));
                            self.push(results, Usage::default());
                        }
                    }
                }
                if !recorded && let Some(r) = &i.recorder {
                    r.record_discarded_usage(turn_usage);
                }
                if !outcome.rendered.is_empty() {
                    self.push(Message::user_text(outcome.rendered), Usage::default());
                }
                for m in skill_msgs {
                    self.push(m, Usage::default());
                }
                if let Some(ttsr) = &i.ttsr {
                    ttsr.mark_injected(&outcome.rule_names, true);
                }
                self.record_ttsr_injection(&outcome.rule_names);
                self.ttsr_retries_this_turn += 1;
                self.last_continue = ContinueReason::TtsrRetry;
                continue;
            }
            if let Some(err) = turn.err {
                let usage = usage_delta(usage_before, self.usage);
                if let Some(r) = &i.recorder {
                    r.record_discarded_usage(usage);
                }
                let dispatched = turn.exec.has_tools();
                if dispatched {
                    turn.exec.drain_broken(&self.co).await;
                    let ids = turn.exec.emitted_tool_ids();
                    turn.asst.content.retain(|b| match b {
                        ContentBlock::ToolUse { id, .. } => ids.contains(id),
                        ContentBlock::Thinking { signature, .. } => !signature.is_empty(),
                        _ => true,
                    });
                    self.push(turn.asst, Usage::default());
                    self.push(
                        Message::new(Role::User, turn.exec.results()),
                        Usage::default(),
                    );
                    for m in turn.exec.extra_messages() {
                        self.push(m, Usage::default());
                    }
                }
                if let Some(cerr) = self.ctx_err() {
                    return self
                        .finish(TerminalReason::AbortedStreaming, Some(cerr), String::new())
                        .await;
                }
                // Reactive recovery from prompt-too-long: one forced compaction, then retry.
                if let Some(c) = &i.compactor
                    && c.is_overflow(&err)
                {
                    if !dispatched
                        && !mem::replace(&mut self.has_attempted_reactive_compact, true)
                        && self.compact_now(c.as_ref(), &compact_ctx, &schemas).await
                    {
                        self.last_continue = ContinueReason::ReactiveCompactRetry;
                        continue;
                    }
                    return self
                        .finish(TerminalReason::PromptTooLong, Some(err), String::new())
                        .await;
                }
                // A content-policy rejection is caused by the context, typically planted tool
                // output: withhold the newest results (saved to disk) and retry, rather than
                // letting target data end the session.
                if !dispatched
                    && self.content_policy_retries
                        < crate::content_policy::MAX_CONTENT_POLICY_RETRIES
                    && crate::content_policy::is_content_policy_error(&err)
                    && crate::content_policy::withhold_for_retry(
                        &mut self.messages,
                        self.content_policy_retries,
                        i.tool_output_dir.as_deref(),
                    ) > 0
                {
                    self.record_withheld();
                    self.content_policy_retries += 1;
                    self.last_continue = ContinueReason::ContentPolicyRetry;
                    continue;
                }
                // The stream broke after its first event, visible or not, and the provider does not
                // retry it from there. Calls that ran are in the history with their results; a half
                // without any is dropped.
                if turn.begun
                    && self.stream_retries < MAX_STREAM_RETRIES
                    && matches!(&err, HarnessError::Llm(e) if e.as_http_status().is_none())
                    && !crate::content_policy::is_content_policy_error(&err)
                    && !is_request_refusal(&err)
                {
                    let backoff = STREAM_RETRY_BACKOFF * 2u32.pow(self.stream_retries);
                    self.stream_retries += 1;
                    let mut reason = err.to_string();
                    reason.truncate(reason.floor_char_boundary(300));
                    tracing::warn!(
                        wait_ms = backoff.as_millis() as u64,
                        attempt = self.stream_retries,
                        max_retries = MAX_STREAM_RETRIES,
                        reason,
                        "[llm] waiting before a retry"
                    );
                    tokio::select! {
                        () = tokio::time::sleep(backoff) => {}
                        () = self.ctx.done() => {}
                    }
                    self.last_continue = ContinueReason::StreamRetry;
                    continue;
                }
                return self
                    .finish(TerminalReason::ModelError, Some(err), String::new())
                    .await;
            }
            self.has_attempted_reactive_compact = false;
            self.content_policy_retries = 0;
            self.stream_retries = 0;
            self.ttsr_retries_this_turn = 0;
            let asst = turn.asst;
            let turn_usage = usage_delta(usage_before, self.usage);
            self.last_input_tokens = if turn_usage.input_tokens == 0 {
                0
            } else {
                turn_usage
                    .input_tokens
                    .saturating_add(turn_usage.output_tokens)
            };
            let tool_uses = asst.tool_uses().count();
            let final_text = if tool_uses == 0 {
                let text = asst.text();
                if continuation.is_empty() {
                    text
                } else {
                    continuation.push_str(&text);
                    mem::take(&mut continuation)
                }
            } else {
                continuation.clear();
                String::new()
            };
            self.push(asst, turn_usage);
            measured_extent = self.messages.len();
            // The turn is recorded: when the process ends while a call runs, the transcript shows it.
            turn.exec.release_mutating();
            let aborted = turn.exec.finish(&self.co).await;
            if self.usage != Usage::default() {
                self.emit(Event::Usage(self.usage + self.auxiliary)).await;
            }

            if tool_uses == 0
                && let Some(err) = self.ctx_err()
            {
                return self
                    .finish(TerminalReason::AbortedStreaming, Some(err), final_text)
                    .await;
            }
            if tool_uses == 0 && turn.stop_reason == WINDOW_EXCEEDED {
                // The answer filled the context window; only a smaller history lets it go on.
                if self.max_output_tokens_recovery_count < MAX_OUTPUT_TOKENS_RECOVERY_LIMIT
                    && let Some(c) = &i.compactor
                    && self.compact_now(c.as_ref(), &compact_ctx, &schemas).await
                {
                    self.max_output_tokens_recovery_count += 1;
                    self.push(Message::user_text(RESUME_CUT_ANSWER), Usage::default());
                    self.last_continue = ContinueReason::ReactiveCompactRetry;
                    continuation = final_text;
                    continue;
                }
                return self
                    .finish(TerminalReason::PromptTooLong, None, final_text)
                    .await;
            }
            if turn.stop_reason == "max_tokens" && tool_uses == 0 {
                if self.handle_max_output_tokens() {
                    continuation = final_text;
                    continue;
                }
            } else {
                self.max_output_tokens_override = None;
                self.max_output_tokens_recovery_count = 0;
            }
            if tool_uses > 0 || !final_text.trim().is_empty() {
                self.empty_answers = 0;
            }

            if tool_uses == 0 {
                if self.settling {
                    self.notify_ttsr_turn_end();
                    let reason = self.settle_reason;
                    return self.finish(reason, None, final_text).await;
                }
                // A skill is for work that goes on: it does not reopen a finished answer.
                turn.ttsr_prose_rules
                    .retain(|r| r.skills.is_empty() && served.insert(r.name.clone()));
                if !turn.ttsr_prose_rules.is_empty()
                    && let Some(ttsr) = &i.ttsr
                {
                    let (rules, names) = dedup_rules(turn.ttsr_prose_rules);
                    let rendered = ttsr.render_message(TtsrAction::DeferProse, &rules);
                    let skill_msgs = ttsr.skill_messages(&rules, &loaded_skills(&self.messages));
                    self.notify_ttsr_turn_end();
                    ttsr.mark_injected(&names, false);
                    if !rendered.is_empty() {
                        self.push(Message::user_text(rendered), Usage::default());
                    }
                    for m in skill_msgs {
                        self.push(m, Usage::default());
                    }
                    self.record_ttsr_injection(&names);
                    self.emit(Event::Ttsr(TtsrEvent {
                        action: TtsrAction::DeferProse,
                        rules,
                        discarded: false,
                    }))
                    .await;
                    self.last_continue = ContinueReason::TtsrProse;
                    continue;
                }
                if let Some(hooks) = &i.hooks
                    && self.stop_hook_blocks < MAX_STOP_HOOK_BLOCKS
                {
                    let out = hooks.stop(&self.ctx, &self.messages).await;
                    if out.prevent {
                        self.notify_ttsr_turn_end();
                        return self
                            .finish(TerminalReason::StopHookPrevented, None, out.message)
                            .await;
                    }
                    if !out.blocking_errors.is_empty() {
                        for b in out.blocking_errors {
                            self.push(Message::user_text(b), Usage::default());
                        }
                        self.stop_hook_blocks += 1;
                        self.last_continue = ContinueReason::StopHookBlocking;
                        continue;
                    }
                }
                self.stop_hook_blocks = 0;
                if self.inject_inbox() {
                    self.notify_ttsr_turn_end();
                    self.last_continue = ContinueReason::InboxMessage;
                    continue;
                }
                if self.inject_task_notifications() {
                    self.notify_ttsr_turn_end();
                    self.last_continue = ContinueReason::TaskNotification;
                    continue;
                }
                match self.await_background().await {
                    Held::Free => {}
                    Held::Injected => {
                        self.notify_ttsr_turn_end();
                        self.last_continue = ContinueReason::TaskNotification;
                        continue;
                    }
                    Held::Interrupted => {
                        self.notify_ttsr_turn_end();
                        if let Some(err) = self.ctx_err() {
                            return self
                                .finish(TerminalReason::AbortedStreaming, Some(err), final_text)
                                .await;
                        }
                        if self.begin_settlement(TerminalReason::Timeout) {
                            sh.set_tool_ctx(self.ctx.clone());
                            self.last_continue = ContinueReason::NextTurn;
                            continue;
                        }
                        return self.finish(TerminalReason::Timeout, None, final_text).await;
                    }
                }
                if let Some(goal) = &i.goal {
                    let decision = tokio::select! {
                        biased;
                        () = self.ctx.done() => None,
                        d = goal.on_stop_attempt(&self.ctx, &final_text, &self.messages) => Some(d),
                    };
                    let Some(decision) = decision.filter(|_| self.ctx.err().is_none()) else {
                        return self
                            .finish(TerminalReason::AbortedStreaming, self.ctx_err(), final_text)
                            .await;
                    };
                    self.emit_completion().await;
                    match decision {
                        GoalStopDecision::AllowStop => {}
                        GoalStopDecision::Continue { nudge, iteration } => {
                            if max_duration.is_some_and(|dur| self.start_time.elapsed() >= dur) {
                                self.notify_ttsr_turn_end();
                                if self.begin_settlement(TerminalReason::Timeout) {
                                    sh.set_tool_ctx(self.ctx.clone());
                                    self.last_continue = ContinueReason::NextTurn;
                                    continue;
                                }
                                return self
                                    .finish(TerminalReason::Timeout, None, final_text)
                                    .await;
                            }
                            self.notify_ttsr_turn_end();
                            self.push(Message::user_text(&nudge), Usage::default());
                            self.emit(Event::Goal(GoalEvent {
                                kind: GoalEventKind::Nudge,
                                iteration,
                                message: nudge,
                            }))
                            .await;
                            self.last_continue = ContinueReason::GoalNotMet;
                            continue;
                        }
                        GoalStopDecision::Terminate {
                            reason,
                            message,
                            iteration,
                        } => {
                            self.notify_ttsr_turn_end();
                            let kind = match reason {
                                TerminalReason::GoalBlocked => GoalEventKind::Blocked,
                                TerminalReason::GoalBudgetExhausted => {
                                    GoalEventKind::BudgetExhausted
                                }
                                _ => GoalEventKind::Completed,
                            };
                            let text_out = message.unwrap_or(final_text);
                            self.emit(Event::Goal(GoalEvent {
                                kind,
                                iteration,
                                message: text_out.clone(),
                            }))
                            .await;
                            if reason == TerminalReason::GoalBudgetExhausted
                                && self.begin_settlement(reason)
                            {
                                sh.set_tool_ctx(self.ctx.clone());
                                self.last_continue = ContinueReason::NextTurn;
                                continue;
                            }
                            return self.finish(reason, None, text_out).await;
                        }
                    }
                }
                if let Some(nudge) = self.budget_continuation() {
                    self.notify_ttsr_turn_end();
                    if aborted || max_duration.is_some_and(|d| self.start_time.elapsed() >= d) {
                        if self.begin_settlement(TerminalReason::Timeout) {
                            sh.set_tool_ctx(self.ctx.clone());
                            self.last_continue = ContinueReason::NextTurn;
                            continue;
                        }
                        return self.finish(TerminalReason::Timeout, None, final_text).await;
                    }
                    self.push(Message::user_text(nudge), Usage::default());
                    self.last_continue = ContinueReason::TokenBudget;
                    continue;
                }
                self.notify_ttsr_turn_end();
                // Nothing said and nothing done is no end of a task. A refusal is one.
                if final_text.trim().is_empty()
                    && self.empty_answers == 0
                    && matches!(
                        turn.stop_reason.as_str(),
                        "end_turn" | "stop" | "tool_use" | "tool_calls" | ""
                    )
                {
                    self.empty_answers += 1;
                    self.push(Message::user_text(EMPTY_ANSWER_NUDGE), Usage::default());
                    self.last_continue = ContinueReason::EmptyAnswer;
                    continue;
                }
                return self
                    .finish(TerminalReason::Completed, None, final_text)
                    .await;
            }

            // Tools ran during streaming; record their results and any extra messages.
            served.clear();
            self.emit_completion().await;
            let results = Message::new(Role::User, turn.exec.results());
            self.push(results, Usage::default());
            for em in turn.exec.extra_messages() {
                self.push(em, Usage::default());
            }
            if self.ctx_err().is_none()
                && !aborted
                && let Some(hooks) = &i.hooks
                && hooks.stop_after_tools(&self.messages)
            {
                self.notify_ttsr_turn_end();
                return self
                    .finish(TerminalReason::Completed, None, String::new())
                    .await;
            }
            self.inject_inbox();
            let mut deferred_prose_names = Vec::new();
            if self.ctx_err().is_none()
                && !aborted
                && let Some(ttsr) = &i.ttsr
            {
                turn.ttsr_tool_reminders
                    .extend(turn.exec.ttsr_tool_reminders());
                if !turn.ttsr_tool_reminders.is_empty() {
                    let (rules, names) = dedup_rules(turn.ttsr_tool_reminders);
                    let rendered = ttsr.render_message(TtsrAction::ToolReminder, &rules);
                    if !rendered.is_empty() {
                        self.push(Message::user_text(rendered), Usage::default());
                    }
                    for m in ttsr.skill_messages(&rules, &loaded_skills(&self.messages)) {
                        self.push(m, Usage::default());
                    }
                    ttsr.mark_injected(&names, false);
                    self.record_ttsr_injection(&names);
                    self.emit(Event::Ttsr(TtsrEvent {
                        action: TtsrAction::ToolReminder,
                        rules,
                        discarded: false,
                    }))
                    .await;
                }
                if !turn.ttsr_prose_rules.is_empty() {
                    let (rules, names) = dedup_rules(turn.ttsr_prose_rules);
                    let rendered = ttsr.render_message(TtsrAction::DeferProse, &rules);
                    if !rendered.is_empty() {
                        self.push(Message::user_text(rendered), Usage::default());
                    }
                    for m in ttsr.skill_messages(&rules, &loaded_skills(&self.messages)) {
                        self.push(m, Usage::default());
                    }
                    self.record_ttsr_injection(&names);
                    self.emit(Event::Ttsr(TtsrEvent {
                        action: TtsrAction::DeferProse,
                        rules,
                        discarded: false,
                    }))
                    .await;
                    deferred_prose_names = names;
                }
            }
            self.inject_task_notifications();
            if let Some(err) = self.ctx_err() {
                return self
                    .finish(TerminalReason::AbortedTools, Some(err), String::new())
                    .await;
            }
            if aborted {
                if self.settling {
                    self.notify_ttsr_turn_end();
                    let reason = self.settle_reason;
                    return self.finish(reason, None, String::new()).await;
                }
                if self.begin_settlement(TerminalReason::Timeout) {
                    self.notify_ttsr_turn_end();
                    sh.set_tool_ctx(self.ctx.clone());
                    self.last_continue = ContinueReason::NextTurn;
                    continue;
                }
                self.notify_ttsr_turn_end();
                return self
                    .finish(TerminalReason::Timeout, None, String::new())
                    .await;
            }

            self.notify_ttsr_turn_end();
            if !deferred_prose_names.is_empty()
                && let Some(ttsr) = &i.ttsr
            {
                ttsr.mark_injected(&deferred_prose_names, false);
            }

            // Only tool turns advance turn_count.
            if let Some(goal) = &i.goal {
                goal.on_tool_turn();
            }
            self.stop_hook_blocks = 0;
            if self.settling {
                self.settle_turn = self.settle_turn.saturating_add(1);
                if self.settle_turn >= self.settle_max_turns() {
                    let reason = self.settle_reason;
                    return self.finish(reason, None, String::new()).await;
                }
                self.last_continue = ContinueReason::NextTurn;
                continue;
            }
            let ended_by = i
                .hooks
                .as_ref()
                .and_then(|h| h.settle_after_tools(&self.ctx));
            if let Some(why) = ended_by {
                let reason = TerminalReason::HookStopped;
                if self.begin_settlement_because(reason, &why) {
                    sh.set_tool_ctx(self.ctx.clone());
                    self.last_continue = ContinueReason::NextTurn;
                    continue;
                }
                return self.finish(reason, None, String::new()).await;
            }
            let next_turn = self.turn_count.saturating_add(1);
            let hit_turns = i.max_turns.is_some_and(|max| max > 0 && next_turn > max);
            let hit_time = max_duration.is_some_and(|dur| self.start_time.elapsed() >= dur);
            if hit_turns || hit_time {
                let reason = if hit_time && !hit_turns {
                    TerminalReason::Timeout
                } else {
                    TerminalReason::MaxTurns
                };
                if self.begin_settlement(reason) {
                    sh.set_tool_ctx(self.ctx.clone());
                    self.last_continue = ContinueReason::NextTurn;
                    continue;
                }
                return self.finish(reason, None, String::new()).await;
            }
            self.turn_count = next_turn;
            self.last_continue = ContinueReason::NextTurn;
        }
    }

    fn settle_max_turns(&self) -> usize {
        self.sh
            .input
            .settlement
            .as_ref()
            .and_then(|s| s.max_turns)
            .filter(|&n| n > 0)
            .unwrap_or(2)
    }

    fn begin_settlement(&mut self, reason: TerminalReason) -> bool {
        self.begin_settlement_because(reason, "")
    }

    /// Starts the wrap-up, telling the model `why` first. False when the run has none.
    fn begin_settlement_because(&mut self, reason: TerminalReason, why: &str) -> bool {
        let sh = Arc::clone(&self.sh);
        let Some(s) = &sh.input.settlement else {
            return false;
        };
        let prompt = s.prompt_for(reason);
        if prompt.is_empty() {
            return false;
        }
        let told = if why.is_empty() {
            Message::user_text(prompt)
        } else {
            Message::user_text(format!("{why}\n\n{prompt}"))
        };
        self.push(told, Usage::default());
        self.settling = true;
        self.settle_reason = reason;
        self.settle_turn = 0;
        // The tool schemas stay as they are: they open the request, so dropping any would
        // discard the provider's whole prompt-cache prefix on the largest turn of the run.
        // Disabled tools are refused when called instead.
        sh.settling.store(true, Ordering::Relaxed);
        true
    }

    /// Forces a compaction; false when it could not make the history smaller.
    async fn compact_now(
        &mut self,
        c: &dyn Compactor,
        compact_ctx: &Ctx,
        schemas: &[ToolSchema],
    ) -> bool {
        let prefix = RequestPrefix(Arc::new(self.request_prefix(schemas)));
        let ctx = compact_ctx.with_extension(prefix);
        let compacted = c.reactive(&ctx, &self.messages).await;
        self.collect_auxiliary(&ctx);
        let Some(msgs) = compacted else {
            return false;
        };
        self.messages = msgs;
        self.record_new_boundary();
        true
    }

    fn handle_max_output_tokens(&mut self) -> bool {
        let escalate =
            self.sh.input.escalate_max_tokens && self.max_tokens() < ESCALATED_MAX_TOKENS;
        if escalate || self.max_output_tokens_recovery_count < MAX_OUTPUT_TOKENS_RECOVERY_LIMIT {
            self.push(Message::user_text(RESUME_CUT_ANSWER), Usage::default());
        }
        if escalate {
            self.max_output_tokens_override = Some(ESCALATED_MAX_TOKENS);
            self.last_continue = ContinueReason::MaxOutputTokensEscalate;
            return true;
        }
        if self.max_output_tokens_recovery_count < MAX_OUTPUT_TOKENS_RECOVERY_LIMIT {
            self.max_output_tokens_recovery_count += 1;
            self.last_continue = ContinueReason::MaxOutputTokensRecovery;
            return true;
        }
        false
    }

    fn budget_continuation(&mut self) -> Option<String> {
        let budget = self.sh.input.token_budget.filter(|&b| b > 0)?;
        if !self.sh.input.agent_id.is_empty() {
            return None;
        }
        let turn_tokens = self.usage.output_tokens;
        let delta = turn_tokens.saturating_sub(self.budget.last_global_turn_tokens);
        let diminishing = self.budget.continuation_count >= 3
            && delta < BUDGET_DIMINISHING_THRESHOLD
            && self.budget.last_delta_tokens < BUDGET_DIMINISHING_THRESHOLD;
        let threshold =
            u128::from(budget) * BUDGET_COMPLETION_THRESHOLD_NUM / BUDGET_COMPLETION_THRESHOLD_DEN;
        if !diminishing && u128::from(turn_tokens) < threshold {
            self.budget.continuation_count = self.budget.continuation_count.saturating_add(1);
            self.budget.last_delta_tokens = delta;
            self.budget.last_global_turn_tokens = turn_tokens;
            let pct = u128::from(turn_tokens) * 100 / u128::from(budget);
            let nudge = format!(
                "You have used {pct}% of your token budget for this task ({turn_tokens}/{budget} output tokens). Keep going and finish the task; wrap up before the budget is exhausted."
            );
            return Some(nudge);
        }
        None
    }

    fn todo_turns_since_write(&self) -> usize {
        self.sh
            .input
            .todo_reminder_turns_since_write
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_TODO_TURNS)
    }

    fn todo_turns_between(&self) -> usize {
        self.sh
            .input
            .todo_reminder_turns_between_reminder
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_TODO_TURNS)
    }

    fn maybe_inject_todo_reminder(&mut self) {
        let Some(todos) = &self.sh.input.todos else {
            return;
        };
        let list = todos.list();
        if list.is_empty() {
            return;
        }
        let (since_write, since_reminder) =
            todo_reminder_turn_counts(&noruma_llm::boundary::api_view(&self.messages));
        if since_write < self.todo_turns_since_write() || since_reminder < self.todo_turns_between()
        {
            return;
        }
        let body = render_todo_reminder(&list);
        if body.is_empty() {
            return;
        }
        self.push(todo_reminder_message(&body), Usage::default());
    }

    fn request_messages(&self) -> Vec<Message> {
        if let Some(c) = &self.sh.input.compactor
            && let Some(v) = c.view(&self.ctx, &self.messages)
        {
            return v;
        }
        messages_for_api(&self.messages)
    }

    /// The next request up to its history ([`RequestPrefix`]).
    fn request_prefix(&self, schemas: &[ToolSchema]) -> CompletionRequest {
        let i = &self.sh.input;
        let mut system = i.system.clone();
        system.extend(
            i.goal
                .as_ref()
                .and_then(|g| g.system_prompt())
                .filter(|s| !s.is_empty()),
        );
        let reminder =
            (!i.system_reminder.is_empty()).then(|| Message::user_text(i.system_reminder.as_str()));
        CompletionRequest {
            system,
            dynamic_boundary: i.dynamic_boundary,
            messages: reminder.into_iter().collect(),
            tools: schemas.to_vec(),
            max_tokens: Some(self.max_tokens()),
            temperature: i.temperature,
            reasoning_effort: i.reasoning_effort.clone(),
            thinking_level: i.thinking_level,
            thinking_budgets: i.thinking_budgets,
            hide_thinking_summary: i.hide_thinking_summary,
            cache_retention: i.cache_retention,
            session_id: self.ctx.session_id().map(str::to_owned),
            ..CompletionRequest::default()
        }
    }

    async fn stream_and_execute(&mut self, req: CompletionRequest) -> Turn {
        if self.sh.input.non_streaming {
            return self.complete_and_execute(req).await;
        }
        let ttsr_active = self.active_ttsr().is_some();
        let can_interrupt = ttsr_active && self.ttsr_retries_this_turn < MAX_TTSR_RETRIES_PER_TURN;
        if let Some(ttsr) = self.active_ttsr() {
            ttsr.reset_attempt();
        }
        let (attempt_ctx, cancel_attempt) = self.ctx.with_cancel();
        let (attempt_tool_ctx, cancel_attempt_tools) = self.sh.tool_ctx().with_cancel();
        let exec = StreamExec::new(
            Arc::clone(&self.sh),
            attempt_tool_ctx,
            cancel_attempt_tools.clone(),
            ttsr_active || !self.sh.input.eager_calls,
        );
        let mut acc = Accumulator::new();
        let mut pending = std::collections::VecDeque::<ToolBlock>::new();
        let mut open_text = String::new();
        let mut open_thinking = String::new();
        let mut prose_rules = Vec::new();
        let mut tool_reminders = Vec::new();
        let mut ttsr_interrupt: Option<TtsrMatchOutcome> = None;
        let call = match &self.deps.call_model {
            Some(f) => Arc::clone(f),
            None => panic!("harness: no QueryDeps.call_model and no QueryInput.provider"),
        };
        let mut stream = call(&LastCompaction::note(&attempt_ctx, &self.messages), req);
        let mut err = None;
        let mut begun = false;
        let cancelled = self.ctx.done();
        tokio::pin!(cancelled);
        loop {
            let item = tokio::select! {biased;()=&mut cancelled=>{err=self.ctx_err();break;},item=stream.next()=>item,};
            let Some(item) = item else {
                break;
            };
            let mut ev = match item {
                Ok(ev) => ev,
                Err(e) => {
                    err = Some(HarnessError::Llm(e));
                    break;
                }
            };
            begun = true;
            if let StreamEvent::ToolUseStart { name, .. } = &mut ev {
                canonicalize_tool_name(&self.sh, name);
            }
            // Events inside a tool_use block must not finalize it: a signature may arrive before
            // the arguments, and an argument delta after finalizing would be lost.
            if matches!(
                ev,
                StreamEvent::ToolInputJson { .. } | StreamEvent::ToolUseSignature { .. }
            ) {
                if let StreamEvent::ToolInputJson {
                    index,
                    ref partial_json,
                } = ev
                    && let Some(slot) = pending
                        .iter()
                        .rposition(|b| b.index == index)
                        .or_else(|| pending.len().checked_sub(1))
                    && let Some(cur) = pending.get_mut(slot)
                {
                    cur.input.push_str(partial_json);
                    if can_interrupt
                        && !partial_json.is_empty()
                        && let Some(ttsr) = self.active_ttsr()
                        && let Some(out) = ttsr.check_delta(
                            partial_json,
                            &TtsrCheckContext {
                                source: TtsrSource::Tool,
                                stream_key: &cur.id,
                                tool_name: &cur.name,
                                is_final: false,
                                deferred_only: false,
                            },
                        )
                        && out.interrupt
                    {
                        ttsr_interrupt = Some(out);
                        break;
                    }
                }
                acc.add_owned(ev);
                continue;
            }
            while pending
                .front()
                .is_some_and(|b| !b.input.is_empty() && json_valid(&b.input))
            {
                let cur = pending.pop_front().unwrap();
                if let Some(out) = self
                    .finalize_tool(cur, false, &exec, can_interrupt, &mut tool_reminders)
                    .await
                {
                    ttsr_interrupt = Some(out);
                    break;
                }
            }
            if ttsr_interrupt.is_some() {
                break;
            }
            match &ev {
                StreamEvent::TextDelta(text) if !text.is_empty() => {
                    if let Some(out) = self.flush_prose_ttsr(
                        &mut open_thinking,
                        TtsrSource::Thinking,
                        "thinking",
                        can_interrupt,
                        &mut prose_rules,
                    ) {
                        ttsr_interrupt = Some(out);
                        break;
                    }
                    open_text.push_str(text);
                    if can_interrupt
                        && let Some(ttsr) = self.active_ttsr()
                        && let Some(out) = ttsr.check_delta(
                            text,
                            &TtsrCheckContext {
                                source: TtsrSource::Text,
                                stream_key: "text",
                                tool_name: "",
                                is_final: false,
                                deferred_only: false,
                            },
                        )
                        && out.interrupt
                    {
                        ttsr_interrupt = Some(out);
                        break;
                    }
                    self.emit(Event::Text(text.clone())).await;
                }
                StreamEvent::ThinkingDelta(thinking) if !thinking.is_empty() => {
                    if let Some(out) = self.flush_prose_ttsr(
                        &mut open_text,
                        TtsrSource::Text,
                        "text",
                        can_interrupt,
                        &mut prose_rules,
                    ) {
                        ttsr_interrupt = Some(out);
                        break;
                    }
                    open_thinking.push_str(thinking);
                    if can_interrupt
                        && let Some(ttsr) = self.active_ttsr()
                        && let Some(out) = ttsr.check_delta(
                            thinking,
                            &TtsrCheckContext {
                                source: TtsrSource::Thinking,
                                stream_key: "thinking",
                                tool_name: "",
                                is_final: false,
                                deferred_only: false,
                            },
                        )
                        && out.interrupt
                    {
                        ttsr_interrupt = Some(out);
                        break;
                    }
                    self.emit(Event::Thinking(thinking.clone())).await;
                }
                StreamEvent::ToolUseStart { index, id, name } => {
                    if let Some(out) = self
                        .flush_prose_ttsr(
                            &mut open_text,
                            TtsrSource::Text,
                            "text",
                            can_interrupt,
                            &mut prose_rules,
                        )
                        .or_else(|| {
                            self.flush_prose_ttsr(
                                &mut open_thinking,
                                TtsrSource::Thinking,
                                "thinking",
                                can_interrupt,
                                &mut prose_rules,
                            )
                        })
                    {
                        ttsr_interrupt = Some(out);
                        break;
                    }
                    pending.push_back(ToolBlock {
                        index: *index,
                        id: id.clone(),
                        name: name.clone(),
                        input: String::new(),
                    });
                }
                _ => {}
            }
            acc.add_owned(ev);
        }
        if ttsr_interrupt.is_some() {
            exec.close();
            cancel_attempt.cancel();
            cancel_attempt_tools.cancel();
            drop(stream);
            let (asst, stop_reason, usage) = acc.finish();
            self.usage += usage;
            return Turn {
                asst,
                exec,
                stop_reason,
                err: None,
                begun: true,
                ttsr_interrupt,
                ttsr_prose_rules: Vec::new(),
                ttsr_tool_reminders: Vec::new(),
            };
        }
        drop(stream);
        if err.is_some() {
            exec.close();
            cancel_attempt_tools.cancel();
            let (asst, stop_reason, usage) = acc.finish();
            self.usage += usage;
            return Turn {
                asst,
                exec,
                stop_reason,
                err,
                begun,
                ttsr_interrupt: None,
                ttsr_prose_rules: Vec::new(),
                ttsr_tool_reminders: Vec::new(),
            };
        }
        let last = pending.len().saturating_sub(1);
        let hit_limit = cut_short(&acc.stop_reason);
        for (k, cur) in pending.into_iter().enumerate() {
            let cut = hit_limit && k == last;
            if let Some(out) = self
                .finalize_tool(cur, cut, &exec, can_interrupt, &mut tool_reminders)
                .await
            {
                ttsr_interrupt = Some(out);
                break;
            }
        }
        if let Some(out) = ttsr_interrupt
            .or_else(|| {
                self.flush_prose_ttsr(
                    &mut open_text,
                    TtsrSource::Text,
                    "text",
                    can_interrupt,
                    &mut prose_rules,
                )
            })
            .or_else(|| {
                self.flush_prose_ttsr(
                    &mut open_thinking,
                    TtsrSource::Thinking,
                    "thinking",
                    can_interrupt,
                    &mut prose_rules,
                )
            })
        {
            cancel_attempt.cancel();
            cancel_attempt_tools.cancel();
            let (asst, stop_reason, usage) = acc.finish();
            self.usage += usage;
            return Turn {
                asst,
                exec,
                stop_reason,
                err: None,
                begun: true,
                ttsr_interrupt: Some(out),
                ttsr_prose_rules: Vec::new(),
                ttsr_tool_reminders: Vec::new(),
            };
        }
        let (asst, stop_reason, usage) = acc.finish();
        self.usage += usage;
        Turn {
            asst,
            exec,
            stop_reason,
            err: None,
            begun: true,
            ttsr_interrupt: None,
            ttsr_prose_rules: prose_rules,
            ttsr_tool_reminders: tool_reminders,
        }
    }

    fn flush_prose_ttsr(
        &self,
        buf: &mut String,
        source: TtsrSource,
        stream_key: &str,
        can_interrupt: bool,
        prose_rules: &mut Vec<TtsrRuleInfo>,
    ) -> Option<TtsrMatchOutcome> {
        if buf.is_empty() {
            return None;
        }
        let content = mem::take(buf);
        let ttsr = self.active_ttsr()?;
        let out = ttsr.check_final(
            &content,
            &TtsrCheckContext {
                source,
                stream_key,
                tool_name: "",
                is_final: true,
                deferred_only: false,
            },
        )?;
        if out.interrupt && can_interrupt {
            return Some(out);
        }
        prose_rules.extend(out.rules);
        None
    }

    /// Dispatches a complete call. `cut` says that the output limit ended the answer inside it.
    async fn finalize_tool(
        &self,
        cur: ToolBlock,
        cut: bool,
        exec: &StreamExec,
        can_interrupt: bool,
        tool_reminders: &mut Vec<TtsrRuleInfo>,
    ) -> Option<TtsrMatchOutcome> {
        let len = cur.input.len();
        let (raw, refusal) = match parse_arguments(&cur.input) {
            Ok(_) if cut && cur.input.trim().is_empty() => {
                (empty_raw_json(), Some(cut_arguments(len)))
            }
            Ok(raw) => (raw, None),
            Err(_) if cut => (empty_raw_json(), Some(cut_arguments(len))),
            Err(why) => (empty_raw_json(), Some(broken_arguments(len, &why))),
        };
        let block = ContentBlock::ToolUse {
            id: cur.id,
            name: cur.name,
            input: Some(raw),
            thought_signature: String::new(),
        };
        if refusal.is_none()
            && let Some(ttsr) = self.active_ttsr()
            && let ContentBlock::ToolUse {
                id, name, input, ..
            } = &block
        {
            let raw_str = input.as_deref().map_or("{}", RawValue::get);
            if let Some(out) = ttsr.check_final(
                raw_str,
                &TtsrCheckContext {
                    source: TtsrSource::Tool,
                    stream_key: id,
                    tool_name: name,
                    is_final: true,
                    deferred_only: false,
                },
            ) {
                if out.interrupt && can_interrupt {
                    return Some(out);
                }
                tool_reminders.extend(out.rules);
            }
        }
        self.emit(Event::ToolUse(block.clone())).await;
        exec.add(block, refusal);
        exec.drain(&self.co).await;
        None
    }

    async fn complete_and_execute(&mut self, req: CompletionRequest) -> Turn {
        let ttsr_active = self.active_ttsr().is_some();
        let can_interrupt = ttsr_active && self.ttsr_retries_this_turn < MAX_TTSR_RETRIES_PER_TURN;
        if let Some(ttsr) = self.active_ttsr() {
            ttsr.reset_attempt();
        }
        let (attempt_tool_ctx, cancel_attempt_tools) = self.sh.tool_ctx().with_cancel();
        let exec = StreamExec::new(
            Arc::clone(&self.sh),
            attempt_tool_ctx,
            cancel_attempt_tools.clone(),
            ttsr_active || !self.sh.input.eager_calls,
        );
        let call = match &self.deps.call_model_sync {
            Some(f) => Arc::clone(f),
            None => panic!("harness: no QueryDeps.call_model_sync and no QueryInput.provider"),
        };
        let call_ctx = LastCompaction::note(&self.ctx, &self.messages);
        let mut c = match call(&call_ctx, req).await {
            Ok(c) => c,
            Err(e) => {
                return Turn {
                    asst: Message::default(),
                    exec,
                    stop_reason: String::new(),
                    err: Some(HarnessError::Llm(e)),
                    begun: false,
                    ttsr_interrupt: None,
                    ttsr_prose_rules: Vec::new(),
                    ttsr_tool_reminders: Vec::new(),
                };
            }
        };
        for b in &mut c.message.content {
            if let ContentBlock::ToolUse { name, .. } = b {
                canonicalize_tool_name(&self.sh, name);
            }
        }
        self.usage += c.usage;
        let mut prose_rules = Vec::new();
        let mut tool_reminders = Vec::new();
        let mut kept_blocks = Vec::new();
        let last = c.message.content.len().saturating_sub(1);
        for (k, b) in c.message.content.iter().enumerate() {
            match b {
                ContentBlock::Thinking { thinking, .. } if !thinking.is_empty() => {
                    if let Some(ttsr) = self.active_ttsr()
                        && let Some(out) = ttsr.check_final(
                            thinking,
                            &TtsrCheckContext {
                                source: TtsrSource::Thinking,
                                stream_key: "thinking",
                                tool_name: "",
                                is_final: true,
                                deferred_only: false,
                            },
                        )
                    {
                        if out.interrupt && can_interrupt {
                            cancel_attempt_tools.cancel();
                            return Turn {
                                asst: Message::new(Role::Assistant, kept_blocks),
                                exec,
                                stop_reason: c.stop_reason,
                                err: None,
                                begun: true,
                                ttsr_interrupt: Some(out),
                                ttsr_prose_rules: Vec::new(),
                                ttsr_tool_reminders: Vec::new(),
                            };
                        }
                        prose_rules.extend(out.rules);
                    }
                    kept_blocks.push(b.clone());
                    self.emit(Event::Thinking(thinking.clone())).await;
                }
                ContentBlock::Text { text } if !text.is_empty() => {
                    if let Some(ttsr) = self.active_ttsr()
                        && let Some(out) = ttsr.check_final(
                            text,
                            &TtsrCheckContext {
                                source: TtsrSource::Text,
                                stream_key: "text",
                                tool_name: "",
                                is_final: true,
                                deferred_only: false,
                            },
                        )
                    {
                        if out.interrupt && can_interrupt {
                            cancel_attempt_tools.cancel();
                            return Turn {
                                asst: Message::new(Role::Assistant, kept_blocks),
                                exec,
                                stop_reason: c.stop_reason,
                                err: None,
                                begun: true,
                                ttsr_interrupt: Some(out),
                                ttsr_prose_rules: Vec::new(),
                                ttsr_tool_reminders: Vec::new(),
                            };
                        }
                        prose_rules.extend(out.rules);
                    }
                    kept_blocks.push(b.clone());
                    self.emit(Event::Text(text.clone())).await;
                }
                ContentBlock::ToolUse {
                    id, name, input, ..
                } => {
                    if let Some(ttsr) = self.active_ttsr() {
                        let raw_str = input.as_deref().map_or("{}", RawValue::get);
                        if let Some(out) = ttsr.check_final(
                            raw_str,
                            &TtsrCheckContext {
                                source: TtsrSource::Tool,
                                stream_key: id,
                                tool_name: name,
                                is_final: true,
                                deferred_only: false,
                            },
                        ) {
                            if out.interrupt && can_interrupt {
                                cancel_attempt_tools.cancel();
                                return Turn {
                                    asst: Message::new(Role::Assistant, kept_blocks),
                                    exec,
                                    stop_reason: c.stop_reason,
                                    err: None,
                                    begun: true,
                                    ttsr_interrupt: Some(out),
                                    ttsr_prose_rules: Vec::new(),
                                    ttsr_tool_reminders: Vec::new(),
                                };
                            }
                            tool_reminders.extend(out.rules);
                        }
                    }
                    // The provider already replaced arguments cut in the middle with none.
                    let cut = cut_short(&c.stop_reason)
                        && k == last
                        && input.as_deref().is_none_or(|raw| raw.get().trim() == "{}");
                    let refusal = cut.then(|| cut_arguments(0));
                    kept_blocks.push(b.clone());
                    self.emit(Event::ToolUse(b.clone())).await;
                    exec.add(b.clone(), refusal);
                    exec.drain(&self.co).await;
                }
                _ => kept_blocks.push(b.clone()),
            }
        }
        Turn {
            asst: c.message,
            exec,
            stop_reason: c.stop_reason,
            err: None,
            begun: true,
            ttsr_interrupt: None,
            ttsr_prose_rules: prose_rules,
            ttsr_tool_reminders: tool_reminders,
        }
    }
}

/// Whether an error sent inside the stream refuses the request itself, so that the same request
/// fails again. Overflow is among them: without a compactor nothing makes the request smaller.
fn is_request_refusal(err: &HarnessError) -> bool {
    const MARKERS: [&str; 6] = [
        "invalid_request_error",
        "context_length_exceeded",
        "context_window_exceeded",
        "exceeds the context window",
        "exceeds context window",
        "prompt is too long",
    ];
    let text = err.to_string().to_ascii_lowercase();
    MARKERS.iter().any(|m| text.contains(m))
}

/// Whether a limit ended the answer, not the model.
fn cut_short(stop_reason: &str) -> bool {
    matches!(stop_reason, "max_tokens" | WINDOW_EXCEEDED)
}

/// The arguments object of a call; empty input is a call without arguments. When the text is
/// anything else, the error says why and where.
///
/// Models forget to escape line breaks and backslashes in long strings, so text that is no JSON is
/// read once more with those escaped.
fn parse_arguments(input: &str) -> Result<RawJson, String> {
    let s = input.trim();
    if s.is_empty() || s == "null" {
        return Ok(empty_raw_json());
    }
    if !s.starts_with('{') {
        return Err(failure_at(s, 0, "expected `{`"));
    }
    if let Ok(raw) = RawValue::from_string(s.to_owned()) {
        return Ok(raw);
    }
    let Escaped { text, added } = escape_strings(s);
    // The error counts lines and columns of the escaped text.
    let err = match serde_json::from_str::<&RawValue>(&text) {
        Ok(raw) => return Ok(raw.to_owned()),
        Err(err) => err,
    };
    let lines = text
        .split_inclusive('\n')
        .take(err.line().saturating_sub(1));
    let at = lines.map(str::len).sum::<usize>() + err.column().saturating_sub(1);
    let at = at - added.partition_point(|own| *own < at);
    let why = err.to_string();
    let why = why.split(" at line ").next().unwrap_or_default();
    Err(failure_at(s, at, why))
}

/// Says that `text` fails at the byte `at` because of `why`, with what stands around there.
fn failure_at(text: &str, at: usize, why: &str) -> String {
    const BEFORE: usize = 60;
    const AFTER: usize = 20;
    let at = text.floor_char_boundary(at);
    let start = text.ceil_char_boundary(at.saturating_sub(BEFORE));
    let end = text.floor_char_boundary(at + AFTER);
    let line = text[..at].rfind('\n').map_or(0, |end| end + 1);
    let excerpt = text[start..end].replace(char::is_control, " ");
    format!(
        "{why} at line {}, column {}, near `{excerpt}`",
        text[..line].matches('\n').count() + 1,
        text[line..at].chars().count() + 1,
    )
}

/// JSON text with its strings escaped.
struct Escaped {
    text: String,
    /// Where bytes were added to it, in order.
    added: Vec<usize>,
}

/// `json` with the control characters in its strings escaped, and every backslash there that
/// begins no escape doubled: `\d` and `\'` stand for what the model wrote, backslash included.
fn escape_strings(json: &str) -> Escaped {
    let mut text = String::with_capacity(json.len() + 16);
    let mut added = Vec::new();
    let mut in_string = false;
    let mut rest = json.chars();
    while let Some(c) = rest.next() {
        let whole = text.len();
        match c {
            '\\' if in_string => {
                let is_escape = match rest.as_str().as_bytes() {
                    [b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't', ..] => true,
                    [b'u', a, b, c, d, ..] => [a, b, c, d].iter().all(|b| b.is_ascii_hexdigit()),
                    _ => false,
                };
                text.push('\\');
                if is_escape {
                    text.extend(rest.next());
                } else {
                    text.push('\\');
                    added.push(whole + 1);
                }
            }
            '\0'..='\u{1f}' if in_string => {
                match c {
                    '\n' => text.push_str("\\n"),
                    '\r' => text.push_str("\\r"),
                    '\t' => text.push_str("\\t"),
                    _ => text.push_str(&format!("\\u{:04x}", u32::from(c))),
                }
                added.extend(whole + 1..text.len());
            }
            _ => {
                in_string ^= c == '"';
                text.push(c);
            }
        }
    }
    Escaped { text, added }
}

/// The answer to a call whose arguments the output limit cut off after `len` bytes. Running it with
/// none instead would act on the tool's defaults, or complain about fields the model did write.
fn cut_arguments(len: usize) -> String {
    format!(
        "Error: this call did not run: your answer hit the output token limit inside its arguments (after {len} bytes). Send it again with shorter arguments; write a long file in several parts."
    )
}

/// [`cut_arguments`] for arguments of `len` bytes that are no JSON object, and `why`.
fn broken_arguments(len: usize, why: &str) -> String {
    format!(
        "Error: this call did not run: its arguments ({len} bytes) are not a valid JSON object: {why}. Send it again with valid JSON; escape quotes, backslashes and newlines inside strings."
    )
}

fn dedup_rules(rules: Vec<TtsrRuleInfo>) -> (Vec<TtsrRuleInfo>, Vec<String>) {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(rules.len());
    let mut names = Vec::with_capacity(rules.len());
    for r in rules {
        if seen.insert(r.name.clone()) {
            names.push(r.name.clone());
            out.push(r);
        }
    }
    (out, names)
}

#[derive(Default)]
struct ToolBlock {
    index: usize,
    id: String,
    name: String,
    input: String,
}

fn usage_delta(before: Usage, after: Usage) -> Usage {
    Usage {
        input_tokens: after.input_tokens.saturating_sub(before.input_tokens),
        output_tokens: after.output_tokens.saturating_sub(before.output_tokens),
        cache_read_tokens: after
            .cache_read_tokens
            .saturating_sub(before.cache_read_tokens),
        cache_write_tokens: after
            .cache_write_tokens
            .saturating_sub(before.cache_write_tokens),
    }
}

fn count_boundaries(msgs: &[Message]) -> usize {
    msgs.iter().filter(|m| is_boundary_marker(m)).count()
}

fn filter_tool_schemas(schemas: Vec<ToolSchema>, disabled: &[String]) -> Vec<ToolSchema> {
    schemas
        .into_iter()
        .filter(|s| !disabled.contains(&s.name))
        .collect()
}

pub(crate) fn todo_reminder_turn_counts(msgs: &[Message]) -> (usize, usize) {
    let (mut since_write, mut since_reminder) = (0, 0);
    let (mut found_write, mut found_reminder) = (false, false);
    for m in msgs.iter().rev() {
        if !found_reminder && is_todo_reminder(m) {
            found_reminder = true;
            continue;
        }
        if !m.role.is_assistant() {
            continue;
        }
        if !found_write {
            if message_has_tool_use(m, "TodoWrite") {
                found_write = true;
            } else {
                since_write += 1;
            }
        }
        if !found_reminder {
            since_reminder += 1;
        }
    }
    (since_write, since_reminder)
}

fn message_has_tool_use(m: &Message, name: &str) -> bool {
    m.content.iter().any(|b| {
        matches!(b, ContentBlock::ToolUse { name: tool, input, .. }
                if called_tool(tool, input.as_deref().map_or("", RawValue::get)) == name)
    })
}

pub(crate) fn json_valid(s: &str) -> bool {
    let s = s.trim();
    if s.is_empty() {
        return false;
    }
    let mut depth: i64 = 0;
    let (mut in_str, mut esc) = (false, false);
    for b in s.bytes() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth -= 1,
            _ => {}
        }
    }
    depth == 0 && !in_str
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use futures::StreamExt as _;

    use super::*;

    #[tokio::test]
    async fn iteration_backstop_ends_with_max_turns() {
        const LIMIT: usize = 10;
        let calls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        let model: CallModelFn = Arc::new(move |_, _| {
            assert!(count.fetch_add(1, Ordering::Relaxed) < LIMIT);
            futures::stream::iter([
                Ok(StreamEvent::TextDelta("x".into())),
                Ok(StreamEvent::MessageDelta {
                    stop_reason: Some("end_turn".into()),
                    usage: Usage {
                        output_tokens: 1000,
                        ..Usage::default()
                    },
                }),
            ])
            .boxed()
        });
        let input = QueryInput {
            token_budget: Some(u64::MAX),
            ..QueryInput::default()
        };
        let deps = QueryDeps {
            call_model: Some(model),
            ..QueryDeps::default()
        };
        let mut stream = query_with_limit(&Ctx::background(), input, deps, LIMIT);
        let mut last = None;
        while let Some(ev) = stream.next().await {
            last = Some(ev);
        }
        let t = last.and_then(Event::into_terminal).expect("terminal event");
        assert_eq!(t.reason, TerminalReason::MaxTurns);
        assert_eq!(calls.load(Ordering::Relaxed), LIMIT);
        assert_eq!(t.turns, 1);
        assert_eq!(t.messages.len(), LIMIT * 2);
    }

    #[test]
    fn json_valid_is_a_balance_check() {
        for ok in [
            r#"{"a":"}"}"#,
            "[1,2]",
            r#""str""#,
            "}{",
            "{}ignored?",
            "x",
            " \u{a0}{}\u{3000}",
        ] {
            assert!(json_valid(ok), "{ok:?} balances");
        }
        for bad in [r#"{"a":"#, "   ", "[", "]", r#"{"a":"\"}"#, "{{}", r#""\"#] {
            assert!(!json_valid(bad), "{bad:?} does not balance");
        }
        assert!(json_valid("{\"a\":\"\\é\"}"));
    }

    /// Regression: long notes were refused for one line break or `\'` in them.
    #[test]
    fn strings_that_are_not_escaped_are_repaired() {
        let field = |json: &str| {
            let raw = parse_arguments(json).unwrap_or_else(|why| panic!("{json}: {why}"));
            let args: HashMap<String, String> =
                serde_json::from_str(raw.get()).expect("an object of strings");
            args["a"].clone()
        };
        for (json, want) in [
            (
                "{\"a\":\"one\ntwo\r\n\tthree\u{1}\"}",
                "one\ntwo\r\n\tthree\u{1}",
            ),
            (r#"{"a":"it\'s"}"#, r"it\'s"),
            (
                r#"{"a":"\d+\.\w \u12 \x41 \\d \"q\" \u00e9"}"#,
                "\\d+\\.\\w \\u12 \\x41 \\d \"q\" é",
            ),
            ("{\"a\":\"curl \\\n  -d x\"}", "curl \\\n  -d x"),
            ("{\n \"b\": \"é\n\", \"a\": \"x\"\n}", "x"),
        ] {
            assert_eq!(field(json), want, "{json}");
        }
        let valid = r#"{ "a" : "\u000a\/" }"#;
        let raw = parse_arguments(valid).expect("valid JSON");
        assert_eq!(raw.get(), valid, "what is valid stays as it is");
    }

    #[test]
    fn arguments_that_stay_broken_say_where() {
        for (json, want) in [
            (
                r#"{"path":"a","body":"xxx"#,
                r#"EOF while parsing a string at line 1, column 23, near `{"path":"a","body":"xxx`"#,
            ),
            (
                r#"{"a":"say "hi" now"}"#,
                r#"expected `,` or `}` at line 1, column 12, near `{"a":"say "hi" now"}`"#,
            ),
            // Counted in what the model wrote, not in what was made of it.
            (
                "{\"a\":\"é\n\n\\'\", nope}",
                "key must be a string at line 3, column 6, near `{\"a\":\"é  \\'\", nope}`",
            ),
            ("[1]", "expected `{` at line 1, column 1, near `[1]`"),
        ] {
            assert_eq!(parse_arguments(json).unwrap_err(), want, "{json}");
        }
        let long = format!(r#"{{"a":"{}" x}}"#, "é".repeat(400));
        let why = parse_arguments(&long).unwrap_err();
        assert!(why.len() < 200, "only an excerpt: {why}");
    }

    fn asst(text: &str) -> Message {
        Message::assistant_text(text)
    }

    #[test]
    fn todo_reminder_turn_counts_scan_back() {
        let write = Message::new(
            Role::Assistant,
            vec![ContentBlock::ToolUse {
                id: "t1".into(),
                name: "TodoWrite".into(),
                input: Some(empty_raw_json()),
                thought_signature: String::new(),
            }],
        );
        let msgs = vec![
            Message::user_text("go"),
            write,
            Message::new(
                Role::User,
                vec![ContentBlock::tool_result_text("t1", "ok", false)],
            ),
            asst("thinking about it"),
            Message::user_text("more"),
            asst("still working"),
        ];
        assert_eq!(todo_reminder_turn_counts(&msgs), (2, 3));
        let mut deferred = msgs.clone();
        let call = r#"{"tool_name":"TodoWrite","params":{"todos":[]}}"#;
        let call = RawValue::from_string(call.to_owned()).ok();
        let call = ContentBlock::tool_use("t1", EXECUTE_EXTRA_TOOL_NAME, call);
        deferred[1] = Message::new(Role::Assistant, vec![call]);
        assert_eq!(todo_reminder_turn_counts(&deferred), (2, 3));
        let mut with_reminder = msgs.clone();
        with_reminder.push(todo_reminder_message("1. [pending] x"));
        with_reminder.push(asst("after reminder"));
        assert_eq!(todo_reminder_turn_counts(&with_reminder).1, 1);
        assert_eq!(todo_reminder_turn_counts(&[]), (0, 0));
    }

    #[test]
    fn settlement_prompt_by_reason() {
        let mut s = Settlement {
            prompt: "base".into(),
            ..Settlement::default()
        };
        assert_eq!(s.prompt_for(TerminalReason::Timeout), "base");
        s.prompt_by_reason = HashMap::from([
            (TerminalReason::Timeout, "time".to_owned()),
            (TerminalReason::MaxTurns, String::new()),
        ]);
        assert_eq!(s.prompt_for(TerminalReason::Timeout), "time");
        assert_eq!(
            s.prompt_for(TerminalReason::MaxTurns),
            "base",
            "an empty override falls back"
        );
    }

    #[test]
    fn filters_and_counts() {
        let schemas = ["a", "b", "c"]
            .map(|n| ToolSchema {
                name: n.into(),
                ..ToolSchema::default()
            })
            .to_vec();
        let kept = filter_tool_schemas(schemas, &["b".into(), "z".into()]);
        assert_eq!(
            kept.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
            ["a", "c"]
        );
        let u = |i, o| Usage {
            input_tokens: i,
            output_tokens: o,
            ..Usage::default()
        };
        assert_eq!(usage_delta(u(10, 5), u(25, 2)), u(15, 0));
    }
}
