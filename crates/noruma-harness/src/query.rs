//! Port of `harness/query.go`: the agent loop. [`query`] streams a completion, surfaces text,
//! thinking and tool events, runs tool calls through the streaming executor, recovers from
//! max-output-tokens and prompt-too-long, gates the stop transition with hooks, task
//! notifications and a token budget, enforces the turn and wall-clock budgets (with an optional
//! wrap-up phase), and repeats.
//!
//! Go's `iter.Seq2[Event, error]` becomes a [`BoxStream`] whose loop runs inside the consumer's
//! `poll_next`: an event is handed over at a suspension point and the loop resumes only when the
//! consumer asks for the next one, exactly like Go's `yield`. A consumer that stops early drops
//! the stream; tool calls already started keep running, as Go's goroutines do.

use std::collections::HashMap;
use std::error::Error as StdError;
use std::future::Future;
use std::mem;
use std::pin::Pin;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::task::{Context, Poll};
use std::time::Duration;

use futures::{Stream, StreamExt as _};
use noruma_llm::accumulate::Accumulator;
use noruma_llm::boundary::{
    BoundaryMeta, is_boundary_marker, last_boundary_index, messages_for_api, parse_boundary_meta,
};
use noruma_llm::context::{BoxFuture, BoxStream, CancelFn, Ctx, Error};
use noruma_llm::provider::{Completion, Provider};
use noruma_llm::skillmsg::{is_todo_reminder, todo_reminder_message};
use noruma_llm::types::{
    BLOCK_TEXT, BLOCK_THINKING, BLOCK_TOOL_USE, CompletionRequest, ContentBlock, Message,
    ROLE_ASSISTANT, ROLE_USER, RawJson, StreamEvent, ToolSchema, Usage, empty_raw_json,
    raw_json_or_empty, se, user_text,
};
use noruma_permission::pipeline::CanUseTool;
use noruma_tool::registry::Registry;
use noruma_tool::sys::{OsSys, Sys};
use noruma_tool::task::{Manager, WaitOutcome};
use noruma_tool::todo::{TodoStore, render_todo_reminder};
use serde_json::value::RawValue;
use tokio::sync::Semaphore;
use tokio::time::Instant;

use super::event::{
    CONTINUE_INBOX_MESSAGE, CONTINUE_MAX_OUTPUT_TOKENS_ESCALATE,
    CONTINUE_MAX_OUTPUT_TOKENS_RECOVERY, CONTINUE_NEXT_TURN, CONTINUE_REACTIVE_COMPACT_RETRY,
    CONTINUE_STOP_HOOK_BLOCKING, CONTINUE_TASK_NOTIFICATION, CONTINUE_TOKEN_BUDGET,
    CONTINUE_TTSR_PROSE, CONTINUE_TTSR_RETRY, ContinueReason, Event, KIND_RESULT, KIND_TEXT,
    KIND_THINKING, KIND_TOOL_USE, KIND_TTSR, KIND_USAGE, REASON_ABORTED_STREAMING,
    REASON_ABORTED_TOOLS, REASON_COMPLETED, REASON_MAX_TURNS, REASON_MODEL_ERROR,
    REASON_PROMPT_TOO_LONG, REASON_STOP_HOOK_PREVENTED, REASON_TIMEOUT, Terminal, TerminalReason,
    TtsrAction, TtsrEvent, TtsrRuleInfo,
};
use super::inbox::Inbox;
use super::streaming::StreamExec;
use super::untrusted::with_untrusted_note;

/// `QueryInput.PermissionModeFunc`: the permission mode in effect, read on every tool call.
pub type ModeFn = Arc<dyn Fn() -> String + Send + Sync>;

/// A fully resolved request to run the loop (`QueryInput`).
#[derive(Clone, Default)]
pub struct QueryInput {
    /// `Provider`: answers model calls unless [`QueryDeps`] overrides them.
    pub provider: Option<Arc<dyn Provider>>,
    /// `System`: system prompt segments.
    pub system: Vec<String>,
    /// `DynamicBoundary`.
    pub dynamic_boundary: i64,
    /// `Messages`: the conversation, latest user turn included.
    pub messages: Vec<Message>,
    /// `SystemReminder`: prepended as the first message of every model call, never stored.
    pub system_reminder: String,
    /// `Tools`. `None` is Go's nil registry: no tool schemas, and a tool call panics as Go's
    /// nil pointer dereference does.
    pub tools: Option<Arc<Registry>>,
    /// `DeferredTools`: tools whose schemas are withheld from the model but stay callable.
    pub deferred_tools: Vec<String>,
    /// `MaxTokens`: 0 or less is 32768.
    pub max_tokens: i64,
    /// `Temperature`.
    pub temperature: Option<f64>,
    /// `MaxTurns`: bounds tool turns (0 = off).
    pub max_turns: i64,
    /// Wall-clock budget (`None` or zero disables), checked at turn boundaries and enforced on
    /// tools through their context.
    pub max_duration: Option<Duration>,
    /// `MaxConcurrency`: concurrent tool calls (0 or less = 10).
    pub max_concurrency: i64,
    /// `NonStreaming`: one non-streaming request per model call.
    pub non_streaming: bool,
    /// `WorkingDir`.
    pub working_dir: String,
    /// `AgentID`: a subagent has no token budget.
    pub agent_id: String,
    /// `ToolOutputDir`: oversized tool output spills there.
    pub tool_output_dir: String,
    /// `MaxToolOutputChars`: the per-tool output budget (0 = 30000).
    pub max_tool_output_chars: i64,
    /// `UntrustedOutputBoundary`: frames tool text as untrusted data.
    pub untrusted_output_boundary: bool,
    /// `Tasks`: background tasks, whose notifications are drained into the conversation.
    pub tasks: Option<Arc<Manager>>,
    /// `Todos`: enables todo reminders.
    pub todos: Option<Arc<TodoStore>>,
    /// `TodoReminderTurnsSinceWrite` (0 or less = 10).
    pub todo_reminder_turns_since_write: i64,
    /// `TodoReminderTurnsBetweenReminder` (0 or less = 10).
    pub todo_reminder_turns_between_reminder: i64,
    /// `BashEnv`: extra `KEY=VALUE` entries for Bash subprocesses.
    pub bash_env: Vec<String>,
    /// `PermissionMode`.
    pub permission_mode: String,
    /// `PermissionModeFunc`: overrides `permission_mode` on every tool call.
    pub permission_mode_func: Option<ModeFn>,
    /// `Allowed`: allow rules.
    pub allowed: Vec<String>,
    /// `Disallowed`: deny rules.
    pub disallowed: Vec<String>,
    /// `CanUseTool`: the interactive approval callback.
    pub can_use_tool: Option<CanUseTool>,
    /// `Hooks`.
    pub hooks: Option<Arc<dyn HookRunner>>,
    /// `Ttsr`: Time-Traveling Stream Rules evaluator.
    pub ttsr: Option<Arc<dyn TtsrRunner>>,
    /// `Compactor`.
    pub compactor: Option<Arc<dyn Compactor>>,
    /// `Recorder`.
    pub recorder: Option<Arc<dyn Recorder>>,
    /// `TokenBudget`: budget-driven continuation after tool-less turns (0 = off).
    pub token_budget: i64,
    /// `EscalateMaxTokens`: retry a max_tokens truncation with a 64000 cap first.
    pub escalate_max_tokens: bool,
    /// `Settlement`: the wrap-up phase run when a budget is hit.
    pub settlement: Option<Settlement>,
    /// Messages from other agents, injected at turn boundaries.
    pub inbox: Option<Arc<Inbox>>,
    /// Per-request reasoning effort (`""` = provider default).
    pub reasoning_effort: String,
}

/// `Settlement`: the wrap-up phase run when `MaxTurns` or `MaxDuration` is hit.
#[derive(Clone, Debug, Default)]
pub struct Settlement {
    /// `Prompt`: the wrap-up instruction (empty = off).
    pub prompt: String,
    /// `MaxTurns`: the wrap-up phase's own turn budget (0 or less = 2).
    pub max_turns: i64,
    /// `DisabledTools`: tools hidden from the model during wrap-up.
    pub disabled_tools: Vec<String>,
    /// `PromptByReason`: a non-empty entry for the settling reason replaces `prompt`.
    pub prompt_by_reason: Option<HashMap<TerminalReason, String>>,
}

impl Settlement {
    /// `promptFor`.
    fn prompt_for(&self, reason: &str) -> &str {
        match self.prompt_by_reason.as_ref().and_then(|m| m.get(reason)) {
            Some(p) if !p.is_empty() => p,
            _ => &self.prompt,
        }
    }
}

/// `Compactor`: context-window management (implemented by `compaction`). Compaction is
/// non-destructive; the model only sees `llm.MessagesForAPI(messages)` unless [`Compactor::view`]
/// answers.
pub trait Compactor: Send + Sync {
    /// `Pre`: conditions the history before a model request; `last_input_tokens` is the size the
    /// previous response reported (0 before the first).
    fn pre<'a>(
        &'a self,
        ctx: &'a Ctx,
        msgs: Vec<Message>,
        last_input_tokens: i64,
    ) -> BoxFuture<'a, Vec<Message>>;
    /// `Reactive`: one forced compaction after a prompt-too-long error; `true` to retry.
    fn reactive<'a>(
        &'a self,
        ctx: &'a Ctx,
        msgs: Vec<Message>,
    ) -> BoxFuture<'a, (Vec<Message>, bool)>;
    /// `IsOverflow`: whether a model error is a prompt-too-long.
    fn is_overflow(&self, err: &(dyn StdError + 'static)) -> bool;
    /// `ContextView.View`, Go's optional interface: `Some` replaces the request's messages
    /// (and must not change `msgs`); a compactor that does not implement it answers `None`.
    fn view(&self, _ctx: &Ctx, _msgs: &[Message]) -> Option<Vec<Message>> {
        None
    }
}

/// `Recorder`: transcript persistence (implemented by `transcript`).
pub trait Recorder: Send + Sync {
    /// `RecordMessage`: once per new message in birth order; `usage` is the turn's token delta
    /// for assistant messages, zero otherwise.
    fn record_message(&self, m: &Message, usage: Usage);
    /// A boundary compaction happened. `snapshot` is the working history from the new marker on
    /// (marker, summary, re-injections, kept tail); it is persisted as one unit so a resume can
    /// start from it.
    fn record_compaction(&self, meta: &BoundaryMeta, snapshot: &[Message]);
    /// Records injected TTSR rule names so suppression survives compaction and resume.
    fn record_ttsr_injection(&self, _rule_names: &[String]) {}
}

/// Stream source evaluated by [`TtsrRunner`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TtsrSource {
    #[default]
    Text,
    Thinking,
    Tool,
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
    /// message. Default: none.
    fn skill_messages(&self, _rules: &[TtsrRuleInfo]) -> Vec<Message> {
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
    fn stop<'a>(&'a self, ctx: &'a Ctx, messages: &'a [Message]) -> BoxFuture<'a, StopOutcome>;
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
}

/// The optional `FireSubagentStart` interface `subagent/subagent.go:120` asserts on a
/// [`HookRunner`], found through [`HookRunner::as_subagent_starter`].
pub trait SubagentStarter: Send + Sync {
    /// `FireSubagentStart`.
    fn fire_subagent_start<'a>(&'a self, ctx: &'a Ctx, agent_type: &'a str) -> BoxFuture<'a, ()>;
}

/// `QueryDeps.CallModel`.
pub type CallModelFn = Arc<dyn Fn(&Ctx, CompletionRequest) -> BoxStream<StreamEvent> + Send + Sync>;
/// `QueryDeps.CallModelSync`.
pub type CallModelSyncFn = Arc<
    dyn for<'a> Fn(&'a Ctx, CompletionRequest) -> BoxFuture<'a, Result<Completion, Error>>
        + Send
        + Sync,
>;
/// `QueryDeps.NewID`.
pub type NewIdFn = Arc<dyn Fn() -> String + Send + Sync>;

/// A [`CallModelSyncFn`] from a closure (pins down the higher-ranked signature closures need).
pub fn call_model_sync_fn<F>(f: F) -> CallModelSyncFn
where
    F: for<'a> Fn(&'a Ctx, CompletionRequest) -> BoxFuture<'a, Result<Completion, Error>>
        + Send
        + Sync
        + 'static,
{
    Arc::new(f)
}

/// `QueryDeps`: injectable side-effect boundaries. `sys` is the Rust port's addition: the
/// process (working directory) a relative `tool_output_dir` resolves against, [`OsSys`] when
/// `None`.
#[derive(Clone, Default)]
pub struct QueryDeps {
    /// `CallModel`.
    pub call_model: Option<CallModelFn>,
    /// `CallModelSync`.
    pub call_model_sync: Option<CallModelSyncFn>,
    /// `NewID`.
    pub new_id: Option<NewIdFn>,
    /// The process environment the loop reads.
    pub sys: Option<Arc<dyn Sys>>,
}

impl QueryDeps {
    /// `withDefaults`: the provider's methods, and an `id_<n>` counter.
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
            let n = AtomicI64::new(0);
            self.new_id = Some(Arc::new(move || {
                format!("id_{}", n.fetch_add(1, Ordering::SeqCst).wrapping_add(1))
            }));
        }
    }
}

/// `Query`: runs the agent loop and returns its event stream. The last event is always
/// [`KIND_RESULT`] carrying a [`Terminal`], unless the consumer stops early. The stream must be
/// polled inside a Tokio runtime (tool calls run on spawned tasks); it never yields an `Err`.
///
/// # Panics
///
/// As Go's nil dereferences do: when the model calls a tool and `input.tools` is `None`, and on
/// a model call with neither `input.provider` nor the matching [`QueryDeps`] function.
pub fn query(ctx: &Ctx, mut input: QueryInput, mut deps: QueryDeps) -> BoxStream<Event> {
    deps.with_defaults(&input);
    if input.untrusted_output_boundary {
        input.system = with_untrusted_note(mem::take(&mut input.system));
    }
    let conc = if input.max_concurrency <= 0 {
        10
    } else {
        input.max_concurrency
    };
    let messages = mem::take(&mut input.messages);
    let sys = deps.sys.clone().unwrap_or_else(|| Arc::new(OsSys));
    let shared = Arc::new(Shared {
        ctx: ctx.clone(),
        tool_ctx: RwLock::new(ctx.clone()),
        sem: Semaphore::new(
            usize::try_from(conc).map_or(Semaphore::MAX_PERMITS, |c| c.min(Semaphore::MAX_PERMITS)),
        ),
        sys,
        input,
    });
    let slot = Arc::new(Mutex::new(None));
    let l = Loop {
        ctx: ctx.clone(),
        sh: shared,
        deps,
        co: Co {
            slot: Arc::clone(&slot),
        },
        messages,
        usage: Usage::default(),
        last_input_tokens: 0,
        turn_count: 0,
        boundary_count: 0,
        start_time: Instant::now(),
        settling: false,
        settle_reason: TerminalReason::default(),
        settle_turn: 0,
        max_output_tokens_override: 0,
        max_output_tokens_recovery_count: 0,
        has_attempted_reactive_compact: false,
        stop_hook_active: false,
        ttsr_retries_this_turn: 0,
        budget: BudgetTracker::default(),
        last_continue: ContinueReason::default(),
    };
    Box::pin(Gen {
        fut: Some(Box::pin(l.run())),
        slot,
    })
}

// ---------------------------------------------------------------- the generator

/// The loop's side of the event hand-over: `emit` parks the event and suspends once, so the
/// consumer receives it before the loop goes on (Go's `yield`).
pub(crate) struct Co {
    slot: Arc<Mutex<Option<Event>>>,
}

fn take_slot(slot: &Mutex<Option<Event>>) -> Option<Event> {
    lock_slot(slot).take()
}

fn lock_slot(slot: &Mutex<Option<Event>>) -> MutexGuard<'_, Option<Event>> {
    slot.lock()
        // INFALLIBLE: the slot lock is only held to move an event in or out.
        .expect("no code panics while holding the event slot")
}

impl Co {
    pub(crate) async fn emit(&self, ev: Event) {
        *lock_slot(&self.slot) = Some(ev);
        YieldOnce(false).await;
    }
}

/// Pending once, without a wake-up: [`Gen::poll_next`] hands the parked event over instead.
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

/// The stream [`query`] returns: polling it runs the loop up to its next event.
struct Gen {
    fut: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
    slot: Arc<Mutex<Option<Event>>>,
}

impl Stream for Gen {
    type Item = Result<Event, Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let Some(fut) = self.fut.as_mut() else {
            return Poll::Ready(None);
        };
        let done = fut.as_mut().poll(cx).is_ready();
        if done {
            self.fut = None;
        }
        match take_slot(&self.slot) {
            Some(ev) => Poll::Ready(Some(Ok(ev))),
            None if done => Poll::Ready(None),
            None => Poll::Pending,
        }
    }
}

// ---------------------------------------------------------------- the loop

/// What tool calls read concurrently with the loop: the input and the tool context.
pub(crate) struct Shared {
    pub(crate) ctx: Ctx,
    /// `toolCtx`: the parent context bounded by the MaxDuration deadline; the live parent once
    /// the wrap-up phase starts after an interrupt.
    tool_ctx: RwLock<Ctx>,
    pub(crate) input: QueryInput,
    /// Bounds concurrent tool execution.
    pub(crate) sem: Semaphore,
    pub(crate) sys: Arc<dyn Sys>,
}

impl Shared {
    fn set_tool_ctx(&self, ctx: Ctx) {
        let mut g = self
            .tool_ctx
            .write()
            // INFALLIBLE: Go's sync.RWMutex cannot poison and no code panics while holding it.
            .expect("no code panics while holding the tool context");
        *g = ctx;
    }

    /// `getToolCtx`.
    pub(crate) fn tool_ctx(&self) -> Ctx {
        self.tool_ctx
            .read()
            // INFALLIBLE: Go's sync.RWMutex cannot poison and no code panics while holding it.
            .expect("no code panics while holding the tool context")
            .clone()
    }
}

/// The tool registry; `None` is Go's nil `*tool.Registry`, which a tool call dereferences.
pub(crate) fn registry(sh: &Shared) -> &Registry {
    match &sh.input.tools {
        Some(r) => r,
        // A nil QueryInput.Tools with a tool call is a host bug Go crashes on (nil pointer
        // dereference).
        // INFALLIBLE: the shim never builds one.
        None => panic!("harness: the model called a tool but QueryInput.tools is None"),
    }
}

/// `budgetTracker`.
#[derive(Default)]
struct BudgetTracker {
    continuation_count: i64,
    last_global_turn_tokens: i64,
    last_delta_tokens: i64,
}

/// `budgetCompletionThresholdNum` / `Den`: 0.9.
const BUDGET_COMPLETION_THRESHOLD_NUM: i64 = 9;
const BUDGET_COMPLETION_THRESHOLD_DEN: i64 = 10;
/// `budgetDiminishingThreshold`.
const BUDGET_DIMINISHING_THRESHOLD: i64 = 500;
/// `escalatedMaxTokens`.
const ESCALATED_MAX_TOKENS: i64 = 64000;
/// `maxOutputTokensRecoveryLimit`.
const MAX_OUTPUT_TOKENS_RECOVERY_LIMIT: i64 = 3;
/// `maxLoopIterations`: a backstop against a pathological recovery/continuation loop.
const MAX_LOOP_ITERATIONS: i64 = 10000;
/// Maximum consecutive TTSR mid-stream interrupt retries allowed for a single turn.
const MAX_TTSR_RETRIES_PER_TURN: i64 = 8;
/// `defaultTodoTurnsSinceWrite` / `defaultTodoTurnsBetween`.
const DEFAULT_TODO_TURNS: i64 = 10;

/// One model turn's outcome (`streamAndExecute`'s results).
struct Turn {
    asst: Message,
    exec: StreamExec,
    stop_reason: String,
    err: Option<Error>,
    aborted: bool,
    ttsr_interrupt: Option<TtsrMatchOutcome>,
    ttsr_prose_rules: Vec<TtsrRuleInfo>,
    ttsr_tool_reminders: Vec<TtsrRuleInfo>,
}

/// What holding a tool-less stop for background tasks produced.
enum Held {
    /// Nothing holds the stop (or the holders ended without a notification).
    Free,
    /// A notification or inbox message was injected; run another turn.
    Injected,
    /// The tool context ended (abort or wall-clock budget) while waiting.
    Interrupted,
}

/// `loop`.
struct Loop {
    ctx: Ctx,
    sh: Arc<Shared>,
    deps: QueryDeps,
    co: Co,
    messages: Vec<Message>,
    usage: Usage,
    /// The total size the previous model response reported (the compaction gate).
    last_input_tokens: i64,
    turn_count: i64,
    /// Boundary markers already seen, so the Recorder hears of each once.
    boundary_count: i64,
    start_time: Instant,
    settling: bool,
    /// The budget reason to finish with after wrap-up.
    settle_reason: TerminalReason,
    settle_turn: i64,
    max_output_tokens_override: i64,
    max_output_tokens_recovery_count: i64,
    has_attempted_reactive_compact: bool,
    stop_hook_active: bool,
    ttsr_retries_this_turn: i64,
    budget: BudgetTracker,
    last_continue: ContinueReason,
}

/// Cancels the MaxDuration context when the loop ends (Go's `defer stopTool()`), including
/// when the consumer drops the stream.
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
        let joined: Vec<String> = notes.iter().map(|n| n.render()).collect();
        self.push(user_text(joined.join("\n")), Usage::default());
        true
    }

    /// Pushes queued inbox messages as one user message; `true` when there were any.
    fn inject_inbox(&mut self) -> bool {
        let Some(inbox) = &self.sh.input.inbox else {
            return false;
        };
        let msgs = inbox.drain();
        if msgs.is_empty() {
            return false;
        }
        self.push(user_text(msgs.join("\n\n")), Usage::default());
        true
    }

    /// Holds a tool-less stop while stop-holding background tasks (subagents) run: waits for a
    /// completion notification or an inbox message and injects it.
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
        if let Ok(i) = usize::try_from(last_boundary_index(&self.messages)) {
            let (meta, _) = parse_boundary_meta(&self.messages[i]);
            rec.record_compaction(&meta, &self.messages[i..]);
        }
        self.boundary_count = c;
    }

    async fn finish(&mut self, reason: TerminalReason, err: Option<Error>, text: String) {
        let terminal = Terminal {
            reason,
            err,
            usage: self.usage,
            turns: self.turn_count,
            messages: mem::take(&mut self.messages),
            text,
        };
        self.emit(Event {
            terminal: Some(Box::new(terminal)),
            ..Event::of(KIND_RESULT)
        })
        .await;
    }

    /// `maxTokens`.
    fn max_tokens(&self) -> i64 {
        if self.max_output_tokens_override > 0 {
            self.max_output_tokens_override
        } else if self.sh.input.max_tokens > 0 {
            self.sh.input.max_tokens
        } else {
            32768
        }
    }

    fn ctx_err(&self) -> Option<Error> {
        self.ctx.err().map(|e| Box::new(e) as Error)
    }

    /// `run`.
    async fn run(mut self) {
        let sh = Arc::clone(&self.sh);
        let i = &sh.input;
        let mut schemas: Vec<ToolSchema> = Vec::new();
        if let Some(tools) = &i.tools {
            schemas = tools.schemas();
            // Deferred tools stay callable; only their schemas are withheld.
            if !i.deferred_tools.is_empty() {
                schemas = filter_tool_schemas(schemas, &i.deferred_tools);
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
        let mut iterations: i64 = 0;
        loop {
            if let Some(err) = self.ctx_err() {
                return self
                    .finish(REASON_ABORTED_STREAMING.into(), Some(err), String::new())
                    .await;
            }
            iterations += 1;
            if iterations > MAX_LOOP_ITERATIONS {
                return self
                    .finish(REASON_MAX_TURNS.into(), None, String::new())
                    .await;
            }

            // Non-destructive proactive compaction.
            if let Some(c) = &i.compactor {
                let msgs = mem::take(&mut self.messages);
                self.messages = c.pre(&self.ctx, msgs, self.last_input_tokens).await;
                self.record_new_boundary();
            }

            let usage_before = self.usage;
            let turn = self.stream_and_execute(&schemas).await;
            if let Some(outcome) = turn.ttsr_interrupt {
                if let Some(cerr) = self.ctx_err() {
                    return self
                        .finish(REASON_ABORTED_STREAMING.into(), Some(cerr), String::new())
                        .await;
                }
                let turn_usage = usage_delta(usage_before, self.usage);
                let skill_msgs = i
                    .ttsr
                    .as_ref()
                    .map(|t| t.skill_messages(&outcome.rules))
                    .unwrap_or_default();
                self.emit(Event {
                    ttsr: Some(TtsrEvent {
                        action: TtsrAction::Interrupt,
                        rules: outcome.rules,
                        discarded: outcome.discard_context,
                    }),
                    ..Event::of(KIND_TTSR)
                })
                .await;
                if !outcome.discard_context {
                    let emitted = turn.exec.emitted_tool_ids();
                    let kept: Vec<ContentBlock> = turn
                        .asst
                        .blocks()
                        .iter()
                        .filter(|b| {
                            (b.r#type != BLOCK_TOOL_USE || emitted.contains(&b.id))
                                && !(b.r#type == BLOCK_THINKING && b.signature.trim().is_empty())
                        })
                        .cloned()
                        .collect();
                    if !kept.is_empty() {
                        self.push(Message::new(ROLE_ASSISTANT, kept), turn_usage);
                        if turn.exec.has_tools() {
                            const SIBLING_MSG: &str = "TTSR interrupt on another tool call";
                            turn.exec.drain_synthetic_with(&self.co, SIBLING_MSG).await;
                            let results =
                                Message::new(ROLE_USER, turn.exec.results_with(SIBLING_MSG));
                            self.push(results, Usage::default());
                        }
                    }
                }
                if !outcome.rendered.is_empty() {
                    self.push(user_text(outcome.rendered), Usage::default());
                }
                for m in skill_msgs {
                    self.push(m, Usage::default());
                }
                if let Some(ttsr) = &i.ttsr {
                    ttsr.mark_injected(&outcome.rule_names, true);
                }
                self.record_ttsr_injection(&outcome.rule_names);
                self.ttsr_retries_this_turn += 1;
                self.last_continue = CONTINUE_TTSR_RETRY.into();
                continue;
            }
            if let Some(err) = turn.err {
                if let Some(cerr) = self.ctx_err() {
                    return self
                        .finish(REASON_ABORTED_STREAMING.into(), Some(cerr), String::new())
                        .await;
                }
                // Reactive recovery from prompt-too-long: one forced compaction, then retry.
                if let Some(c) = &i.compactor
                    && c.is_overflow(err.as_ref())
                    && !self.has_attempted_reactive_compact
                {
                    self.has_attempted_reactive_compact = true;
                    let (msgs, ok) = c.reactive(&self.ctx, self.messages.clone()).await;
                    if ok {
                        self.messages = msgs;
                        self.record_new_boundary();
                        self.last_continue = CONTINUE_REACTIVE_COMPACT_RETRY.into();
                        continue;
                    }
                    return self
                        .finish(REASON_PROMPT_TOO_LONG.into(), Some(err), String::new())
                        .await;
                }
                return self
                    .finish(REASON_MODEL_ERROR.into(), Some(err), String::new())
                    .await;
            }
            self.has_attempted_reactive_compact = false;
            self.ttsr_retries_this_turn = 0;
            let asst = turn.asst;
            let turn_usage = usage_delta(usage_before, self.usage);
            // The size the model just reported, preferred by the compactor's next gate check.
            self.last_input_tokens = turn_usage
                .input_tokens
                .wrapping_add(turn_usage.output_tokens);
            self.push(asst.clone(), turn_usage);
            if self.usage != Usage::default() {
                self.emit(Event {
                    usage: Some(self.usage),
                    ..Event::of(KIND_USAGE)
                })
                .await;
            }
            let tool_uses = asst.tool_uses().map_or(0, |t| t.len());

            // A max_tokens truncation without tool calls: escalate, then resume-recovery (retries
            // of the same turn, which do not advance turnCount).
            if turn.stop_reason == "max_tokens" && tool_uses == 0 {
                if self.handle_max_output_tokens() {
                    continue;
                }
            } else {
                self.max_output_tokens_override = 0;
            }

            if tool_uses == 0 {
                // A natural stop during wrap-up ends with the budget's reason.
                if self.settling {
                    self.notify_ttsr_turn_end();
                    let reason = self.settle_reason.clone();
                    return self.finish(reason, None, asst.text()).await;
                }
                if !turn.ttsr_prose_rules.is_empty()
                    && let Some(ttsr) = &i.ttsr
                {
                    let (rules, names) = dedup_rules(turn.ttsr_prose_rules);
                    let rendered = ttsr.render_message(TtsrAction::DeferProse, &rules);
                    let skill_msgs = ttsr.skill_messages(&rules);
                    self.notify_ttsr_turn_end();
                    ttsr.mark_injected(&names, false);
                    if !rendered.is_empty() {
                        self.push(user_text(rendered), Usage::default());
                    }
                    for m in skill_msgs {
                        self.push(m, Usage::default());
                    }
                    self.record_ttsr_injection(&names);
                    self.emit(Event {
                        ttsr: Some(TtsrEvent {
                            action: TtsrAction::DeferProse,
                            rules,
                            discarded: false,
                        }),
                        ..Event::of(KIND_TTSR)
                    })
                    .await;
                    self.last_continue = CONTINUE_TTSR_PROSE.into();
                    continue;
                }
                if let Some(hooks) = &i.hooks
                    && !self.stop_hook_active
                {
                    let out = hooks.stop(&self.ctx, &self.messages).await;
                    if out.prevent {
                        self.notify_ttsr_turn_end();
                        return self
                            .finish(REASON_STOP_HOOK_PREVENTED.into(), None, out.message)
                            .await;
                    }
                    if !out.blocking_errors.is_empty() {
                        for b in out.blocking_errors {
                            self.push(user_text(b), Usage::default());
                        }
                        self.stop_hook_active = true;
                        self.last_continue = CONTINUE_STOP_HOOK_BLOCKING.into();
                        continue;
                    }
                }
                self.stop_hook_active = false;
                if self.inject_inbox() {
                    self.notify_ttsr_turn_end();
                    self.last_continue = CONTINUE_INBOX_MESSAGE.into();
                    continue;
                }
                if self.inject_task_notifications() {
                    self.notify_ttsr_turn_end();
                    self.last_continue = CONTINUE_TASK_NOTIFICATION.into();
                    continue;
                }
                match self.await_background().await {
                    Held::Free => {}
                    Held::Injected => {
                        self.notify_ttsr_turn_end();
                        self.last_continue = CONTINUE_TASK_NOTIFICATION.into();
                        continue;
                    }
                    // The wait was cut by an abort or the wall-clock budget.
                    Held::Interrupted => {
                        self.notify_ttsr_turn_end();
                        if let Some(err) = self.ctx_err() {
                            return self
                                .finish(REASON_ABORTED_STREAMING.into(), Some(err), asst.text())
                                .await;
                        }
                        if self.begin_settlement(REASON_TIMEOUT, &mut schemas) {
                            sh.set_tool_ctx(self.ctx.clone());
                            self.last_continue = CONTINUE_NEXT_TURN.into();
                            continue;
                        }
                        return self.finish(REASON_TIMEOUT.into(), None, asst.text()).await;
                    }
                }
                if i.token_budget > 0 && self.check_budget_continue() {
                    self.notify_ttsr_turn_end();
                    self.last_continue = CONTINUE_TOKEN_BUDGET.into();
                    continue;
                }
                self.notify_ttsr_turn_end();
                return self
                    .finish(REASON_COMPLETED.into(), None, asst.text())
                    .await;
            }

            // The tools ran during streaming; record their results and what they injected.
            let results = Message::new(ROLE_USER, turn.exec.results());
            self.push(results, Usage::default());
            for em in turn.exec.extra_messages() {
                self.push(em, Usage::default());
            }
            self.inject_inbox();
            let mut deferred_prose_names = Vec::new();
            if self.ctx_err().is_none()
                && !turn.aborted
                && let Some(ttsr) = &i.ttsr
            {
                if !turn.ttsr_tool_reminders.is_empty() {
                    let (rules, names) = dedup_rules(turn.ttsr_tool_reminders);
                    let rendered = ttsr.render_message(TtsrAction::ToolReminder, &rules);
                    if !rendered.is_empty() {
                        self.push(user_text(rendered), Usage::default());
                    }
                    for m in ttsr.skill_messages(&rules) {
                        self.push(m, Usage::default());
                    }
                    self.record_ttsr_injection(&names);
                }
                if !turn.ttsr_prose_rules.is_empty() {
                    let (rules, names) = dedup_rules(turn.ttsr_prose_rules);
                    let rendered = ttsr.render_message(TtsrAction::DeferProse, &rules);
                    if !rendered.is_empty() {
                        self.push(user_text(rendered), Usage::default());
                    }
                    for m in ttsr.skill_messages(&rules) {
                        self.push(m, Usage::default());
                    }
                    self.record_ttsr_injection(&names);
                    self.emit(Event {
                        ttsr: Some(TtsrEvent {
                            action: TtsrAction::DeferProse,
                            rules,
                            discarded: false,
                        }),
                        ..Event::of(KIND_TTSR)
                    })
                    .await;
                    deferred_prose_names = names;
                }
            }
            self.inject_task_notifications();
            if let Some(err) = self.ctx_err() {
                return self
                    .finish(REASON_ABORTED_TOOLS.into(), Some(err), String::new())
                    .await;
            }
            if turn.aborted {
                if self.settling {
                    self.notify_ttsr_turn_end();
                    let reason = self.settle_reason.clone();
                    return self.finish(reason, None, String::new()).await;
                }
                if self.begin_settlement(REASON_TIMEOUT, &mut schemas) {
                    self.notify_ttsr_turn_end();
                    sh.set_tool_ctx(self.ctx.clone());
                    self.last_continue = CONTINUE_NEXT_TURN.into();
                    continue;
                }
                self.notify_ttsr_turn_end();
                return self
                    .finish(REASON_TIMEOUT.into(), None, String::new())
                    .await;
            }

            self.notify_ttsr_turn_end();
            if !deferred_prose_names.is_empty()
                && let Some(ttsr) = &i.ttsr
            {
                ttsr.mark_injected(&deferred_prose_names, false);
            }

            // next_turn: only tool turns advance turnCount.
            self.stop_hook_active = false;
            if self.settling {
                self.settle_turn = self.settle_turn.wrapping_add(1);
                if self.settle_turn >= self.settle_max_turns() {
                    let reason = self.settle_reason.clone();
                    return self.finish(reason, None, String::new()).await;
                }
                self.last_continue = CONTINUE_NEXT_TURN.into();
                continue;
            }
            let next_turn = self.turn_count.wrapping_add(1);
            let hit_turns = i.max_turns > 0 && next_turn > i.max_turns;
            let hit_time = max_duration.is_some_and(|dur| self.start_time.elapsed() >= dur);
            if hit_turns || hit_time {
                let reason = if hit_time && !hit_turns {
                    REASON_TIMEOUT
                } else {
                    REASON_MAX_TURNS
                };
                if self.begin_settlement(reason, &mut schemas) {
                    sh.set_tool_ctx(self.ctx.clone());
                    self.last_continue = CONTINUE_NEXT_TURN.into();
                    continue;
                }
                return self.finish(reason.into(), None, String::new()).await;
            }
            self.turn_count = next_turn;
            self.last_continue = CONTINUE_NEXT_TURN.into();
        }
    }

    /// `settleMaxTurns`.
    fn settle_max_turns(&self) -> i64 {
        match &self.sh.input.settlement {
            Some(s) if s.max_turns > 0 => s.max_turns,
            _ => 2,
        }
    }

    /// `beginSettlement`: injects the wrap-up prompt and hides the disabled tools; `false` when
    /// no settlement (or no prompt for `reason`) is configured.
    fn begin_settlement(&mut self, reason: &'static str, schemas: &mut Vec<ToolSchema>) -> bool {
        let sh = Arc::clone(&self.sh);
        let Some(s) = &sh.input.settlement else {
            return false;
        };
        let prompt = s.prompt_for(reason);
        if prompt.is_empty() {
            return false;
        }
        self.push(user_text(prompt), Usage::default());
        self.settling = true;
        self.settle_reason = reason.into();
        self.settle_turn = 0;
        if !s.disabled_tools.is_empty() {
            *schemas = filter_tool_schemas(mem::take(schemas), &s.disabled_tools);
        }
        true
    }

    /// `handleMaxOutputTokens`: escalate once, then up to three resume nudges.
    fn handle_max_output_tokens(&mut self) -> bool {
        if self.sh.input.escalate_max_tokens && self.max_output_tokens_override == 0 {
            self.max_output_tokens_override = ESCALATED_MAX_TOKENS;
            self.last_continue = CONTINUE_MAX_OUTPUT_TOKENS_ESCALATE.into();
            return true;
        }
        if self.max_output_tokens_recovery_count < MAX_OUTPUT_TOKENS_RECOVERY_LIMIT {
            self.push(
                user_text(
                    "Output token limit hit. Resume directly — no apology, no recap of what you already wrote. Continue exactly where you left off.",
                ),
                Usage::default(),
            );
            self.max_output_tokens_recovery_count += 1;
            self.max_output_tokens_override = 0;
            self.last_continue = CONTINUE_MAX_OUTPUT_TOKENS_RECOVERY.into();
            return true;
        }
        false
    }

    /// `checkBudgetContinue`: nudges while under 90% of the budget and not in diminishing
    /// returns; a subagent has no budget.
    fn check_budget_continue(&mut self) -> bool {
        let budget = self.sh.input.token_budget;
        if budget <= 0 || !self.sh.input.agent_id.is_empty() {
            return false;
        }
        let turn_tokens = self.usage.output_tokens;
        let delta = turn_tokens.wrapping_sub(self.budget.last_global_turn_tokens);
        let diminishing = self.budget.continuation_count >= 3
            && delta < BUDGET_DIMINISHING_THRESHOLD
            && self.budget.last_delta_tokens < BUDGET_DIMINISHING_THRESHOLD;
        if !diminishing
            && turn_tokens
                < budget.wrapping_mul(BUDGET_COMPLETION_THRESHOLD_NUM)
                    / BUDGET_COMPLETION_THRESHOLD_DEN
        {
            self.budget.continuation_count = self.budget.continuation_count.wrapping_add(1);
            self.budget.last_delta_tokens = delta;
            self.budget.last_global_turn_tokens = turn_tokens;
            let pct = turn_tokens.wrapping_mul(100) / budget;
            let nudge = format!(
                "You have used {pct}% of your token budget for this task ({turn_tokens}/{budget} output tokens). Keep going and finish the task; wrap up before the budget is exhausted."
            );
            self.push(user_text(nudge), Usage::default());
            return true;
        }
        false
    }

    fn todo_turns_since_write(&self) -> i64 {
        match self.sh.input.todo_reminder_turns_since_write {
            n if n > 0 => n,
            _ => DEFAULT_TODO_TURNS,
        }
    }

    fn todo_turns_between(&self) -> i64 {
        match self.sh.input.todo_reminder_turns_between_reminder {
            n if n > 0 => n,
            _ => DEFAULT_TODO_TURNS,
        }
    }

    /// `maybeInjectTodoReminder`: re-surfaces the todo list when the model has gone long enough
    /// without TodoWrite and without a reminder (counted on the API view, so a reminder dropped
    /// by compaction comes back).
    fn maybe_inject_todo_reminder(&mut self) {
        let Some(todos) = &self.sh.input.todos else {
            return;
        };
        let list = todos.list();
        if list.is_empty() {
            return;
        }
        let (since_write, since_reminder) =
            todo_reminder_turn_counts(&messages_for_api(&self.messages));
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

    /// `requestMessages`: a compactor's view, else the default working set.
    fn request_messages(&self) -> Vec<Message> {
        if let Some(c) = &self.sh.input.compactor
            && let Some(v) = c.view(&self.ctx, &self.messages)
        {
            return v;
        }
        messages_for_api(&self.messages)
    }

    /// `streamAndExecute`: one model completion; tool_use blocks are handed to the executor as
    /// soon as they finish, while the rest of the message is still arriving.
    async fn stream_and_execute(&mut self, schemas: &[ToolSchema]) -> Turn {
        self.maybe_inject_todo_reminder();
        let mut msgs = self.request_messages();
        let i = &self.sh.input;
        if !i.system_reminder.is_empty() {
            msgs.insert(0, user_text(i.system_reminder.as_str()));
        }
        let req = CompletionRequest {
            system: i.system.clone(),
            dynamic_boundary: i.dynamic_boundary,
            messages: msgs,
            tools: schemas.to_vec(),
            max_tokens: self.max_tokens(),
            temperature: i.temperature,
            reasoning_effort: i.reasoning_effort.clone(),
            ..CompletionRequest::default()
        };
        if i.non_streaming {
            return self.complete_and_execute(req).await;
        }
        let ttsr_active = self.active_ttsr().is_some();
        let can_interrupt = ttsr_active && self.ttsr_retries_this_turn < MAX_TTSR_RETRIES_PER_TURN;
        if let Some(ttsr) = self.active_ttsr() {
            ttsr.reset_attempt();
        }
        let (attempt_ctx, cancel_attempt) = self.ctx.with_cancel();
        let (attempt_tool_ctx, cancel_attempt_tools) = self.sh.tool_ctx().with_cancel();
        let exec = StreamExec::new(Arc::clone(&self.sh), attempt_tool_ctx, can_interrupt);
        let mut acc = Accumulator::new();
        let mut cur = ToolBlock::default();
        let mut open_text = String::new();
        let mut open_thinking = String::new();
        let mut prose_rules = Vec::new();
        let mut tool_reminders = Vec::new();
        let mut ttsr_interrupt: Option<TtsrMatchOutcome> = None;
        let call = match &self.deps.call_model {
            Some(f) => Arc::clone(f),
            // Neither a provider nor CallModel is a host bug Go crashes on (a nil func call).
            // INFALLIBLE: the shim always installs its model.
            None => panic!("harness: no QueryDeps.call_model and no QueryInput.provider"),
        };
        let mut stream = call(&attempt_ctx, req);
        let mut err = None;
        while let Some(item) = stream.next().await {
            let ev = match item {
                Ok(ev) => ev,
                Err(e) => {
                    err = Some(e);
                    break;
                }
            };
            // Events inside a tool_use block must not finalize it: a signature may arrive before
            // the arguments, and an argument delta after finalizing would be lost.
            if ev.r#type == se::TOOL_INPUT_JSON || ev.r#type == se::TOOL_USE_SIGNATURE {
                if cur.building && ev.r#type == se::TOOL_INPUT_JSON {
                    cur.input.push_str(&ev.text);
                    if can_interrupt
                        && !ev.text.is_empty()
                        && let Some(ttsr) = self.active_ttsr()
                        && let Some(out) = ttsr.check_delta(
                            &ev.text,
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
                acc.add(&ev);
                continue;
            }
            if let Some(out) = self
                .finalize_tool(&mut cur, &exec, can_interrupt, &mut tool_reminders)
                .await
            {
                ttsr_interrupt = Some(out);
                break;
            }
            match ev.r#type.as_ref() {
                se::TEXT_DELTA if !ev.text.is_empty() => {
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
                    open_text.push_str(&ev.text);
                    if can_interrupt
                        && let Some(ttsr) = self.active_ttsr()
                        && let Some(out) = ttsr.check_delta(
                            &ev.text,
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
                    self.emit(Event::text(KIND_TEXT, ev.text.clone())).await;
                }
                se::THINKING_DELTA if !ev.text.is_empty() => {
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
                    open_thinking.push_str(&ev.text);
                    if can_interrupt
                        && let Some(ttsr) = self.active_ttsr()
                        && let Some(out) = ttsr.check_delta(
                            &ev.text,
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
                    self.emit(Event::text(KIND_THINKING, ev.text.clone())).await;
                }
                se::TOOL_USE_START => {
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
                    cur.id.clone_from(&ev.tool_id);
                    cur.name.clone_from(&ev.tool_name);
                    cur.building = true;
                }
                _ => {}
            }
            acc.add(&ev);
        }
        if ttsr_interrupt.is_some() {
            cancel_attempt.cancel();
            cancel_attempt_tools.cancel();
            drop(stream);
            self.usage.add(acc.usage);
            return Turn {
                asst: acc.message(),
                exec,
                stop_reason: acc.stop_reason.clone(),
                err: None,
                aborted: false,
                ttsr_interrupt,
                ttsr_prose_rules: Vec::new(),
                ttsr_tool_reminders: Vec::new(),
            };
        }
        drop(stream);
        if err.is_some() {
            let _ = self
                .finalize_tool(&mut cur, &exec, false, &mut tool_reminders)
                .await;
            self.usage.add(acc.usage);
            return Turn {
                asst: acc.message(),
                exec,
                stop_reason: acc.stop_reason.clone(),
                err,
                aborted: false,
                ttsr_interrupt: None,
                ttsr_prose_rules: Vec::new(),
                ttsr_tool_reminders: Vec::new(),
            };
        }
        if let Some(out) = self
            .finalize_tool(&mut cur, &exec, can_interrupt, &mut tool_reminders)
            .await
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
            self.usage.add(acc.usage);
            return Turn {
                asst: acc.message(),
                exec,
                stop_reason: acc.stop_reason.clone(),
                err: None,
                aborted: false,
                ttsr_interrupt: Some(out),
                ttsr_prose_rules: Vec::new(),
                ttsr_tool_reminders: Vec::new(),
            };
        }
        self.usage.add(acc.usage);
        let asst = acc.message();
        let stop_reason = acc.stop_reason.clone();
        exec.release_mutating();
        // Drain the tools to completion (or synthesize on an interrupt).
        let aborted = exec.finish(&self.co).await;
        Turn {
            asst,
            exec,
            stop_reason,
            err: None,
            aborted,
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

    /// `finalizeTool`: evaluates finalized tool arguments against TTSR, then dispatches the
    /// tool_use block if not interrupted.
    async fn finalize_tool(
        &self,
        cur: &mut ToolBlock,
        exec: &StreamExec,
        can_interrupt: bool,
        tool_reminders: &mut Vec<TtsrRuleInfo>,
    ) -> Option<TtsrMatchOutcome> {
        if !cur.building {
            return None;
        }
        cur.building = false;
        let input = mem::take(&mut cur.input);
        let raw = if json_valid(&input) {
            raw_json_or_empty(&input)
        } else {
            empty_raw_json()
        };
        let block = ContentBlock {
            r#type: BLOCK_TOOL_USE.into(),
            id: cur.id.clone(),
            name: cur.name.clone(),
            input: Some(raw),
            ..ContentBlock::default()
        };
        if let Some(ttsr) = self.active_ttsr() {
            let raw_str = block.input.as_deref().map_or("{}", RawValue::get);
            if let Some(out) = ttsr.check_final(
                raw_str,
                &TtsrCheckContext {
                    source: TtsrSource::Tool,
                    stream_key: &block.id,
                    tool_name: &block.name,
                    is_final: true,
                    deferred_only: false,
                },
            ) {
                if out.interrupt && can_interrupt {
                    return Some(out);
                }
                ttsr.mark_injected(&out.rule_names, false);
                self.emit(Event {
                    ttsr: Some(TtsrEvent {
                        action: TtsrAction::ToolReminder,
                        rules: out.rules.clone(),
                        discarded: false,
                    }),
                    ..Event::of(KIND_TTSR)
                })
                .await;
                tool_reminders.extend(out.rules);
            }
        }
        self.emit(Event {
            tool_use: Some(block.clone()),
            ..Event::of(KIND_TOOL_USE)
        })
        .await;
        exec.add(block);
        exec.drain(&self.co).await;
        None
    }

    /// `completeAndExecute`: the non-streaming counterpart: one call, then the assembled message
    /// replayed as events (thinking, text, each tool_use) and the same executor.
    async fn complete_and_execute(&mut self, req: CompletionRequest) -> Turn {
        let ttsr_active = self.active_ttsr().is_some();
        let can_interrupt = ttsr_active && self.ttsr_retries_this_turn < MAX_TTSR_RETRIES_PER_TURN;
        if let Some(ttsr) = self.active_ttsr() {
            ttsr.reset_attempt();
        }
        let (attempt_tool_ctx, cancel_attempt_tools) = self.sh.tool_ctx().with_cancel();
        let exec = StreamExec::new(Arc::clone(&self.sh), attempt_tool_ctx, can_interrupt);
        let call = match &self.deps.call_model_sync {
            Some(f) => Arc::clone(f),
            // Neither a provider nor CallModelSync is a host bug Go crashes on (a nil func call).
            // INFALLIBLE: the shim always installs its model.
            None => panic!("harness: no QueryDeps.call_model_sync and no QueryInput.provider"),
        };
        let c = match call(&self.ctx, req).await {
            Ok(c) => c,
            Err(e) => {
                return Turn {
                    asst: Message::default(),
                    exec,
                    stop_reason: String::new(),
                    err: Some(e),
                    aborted: false,
                    ttsr_interrupt: None,
                    ttsr_prose_rules: Vec::new(),
                    ttsr_tool_reminders: Vec::new(),
                };
            }
        };
        self.usage.add(c.usage);
        let mut prose_rules = Vec::new();
        let mut tool_reminders = Vec::new();
        let mut kept_blocks = Vec::new();
        for b in c.message.blocks() {
            match b.r#type.as_str() {
                BLOCK_THINKING if !b.thinking.is_empty() => {
                    if let Some(ttsr) = self.active_ttsr()
                        && let Some(out) = ttsr.check_final(
                            &b.thinking,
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
                                asst: Message::new(ROLE_ASSISTANT, kept_blocks),
                                exec,
                                stop_reason: c.stop_reason,
                                err: None,
                                aborted: false,
                                ttsr_interrupt: Some(out),
                                ttsr_prose_rules: Vec::new(),
                                ttsr_tool_reminders: Vec::new(),
                            };
                        }
                        prose_rules.extend(out.rules);
                    }
                    kept_blocks.push(b.clone());
                    self.emit(Event::text(KIND_THINKING, b.thinking.clone()))
                        .await;
                }
                BLOCK_TEXT if !b.text.is_empty() => {
                    if let Some(ttsr) = self.active_ttsr()
                        && let Some(out) = ttsr.check_final(
                            &b.text,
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
                                asst: Message::new(ROLE_ASSISTANT, kept_blocks),
                                exec,
                                stop_reason: c.stop_reason,
                                err: None,
                                aborted: false,
                                ttsr_interrupt: Some(out),
                                ttsr_prose_rules: Vec::new(),
                                ttsr_tool_reminders: Vec::new(),
                            };
                        }
                        prose_rules.extend(out.rules);
                    }
                    kept_blocks.push(b.clone());
                    self.emit(Event::text(KIND_TEXT, b.text.clone())).await;
                }
                BLOCK_TOOL_USE => {
                    if let Some(ttsr) = self.active_ttsr() {
                        let raw_str = b.input.as_deref().map_or("{}", RawValue::get);
                        if let Some(out) = ttsr.check_final(
                            raw_str,
                            &TtsrCheckContext {
                                source: TtsrSource::Tool,
                                stream_key: &b.id,
                                tool_name: &b.name,
                                is_final: true,
                                deferred_only: false,
                            },
                        ) {
                            if out.interrupt && can_interrupt {
                                cancel_attempt_tools.cancel();
                                return Turn {
                                    asst: Message::new(ROLE_ASSISTANT, kept_blocks),
                                    exec,
                                    stop_reason: c.stop_reason,
                                    err: None,
                                    aborted: false,
                                    ttsr_interrupt: Some(out),
                                    ttsr_prose_rules: Vec::new(),
                                    ttsr_tool_reminders: Vec::new(),
                                };
                            }
                            ttsr.mark_injected(&out.rule_names, false);
                            self.emit(Event {
                                ttsr: Some(TtsrEvent {
                                    action: TtsrAction::ToolReminder,
                                    rules: out.rules.clone(),
                                    discarded: false,
                                }),
                                ..Event::of(KIND_TTSR)
                            })
                            .await;
                            tool_reminders.extend(out.rules);
                        }
                    }
                    kept_blocks.push(b.clone());
                    self.emit(Event {
                        tool_use: Some(b.clone()),
                        ..Event::of(KIND_TOOL_USE)
                    })
                    .await;
                    exec.add(b.clone());
                    exec.drain(&self.co).await;
                }
                _ => kept_blocks.push(b.clone()),
            }
        }
        exec.release_mutating();
        let aborted = exec.finish(&self.co).await;
        Turn {
            asst: c.message,
            exec,
            stop_reason: c.stop_reason,
            err: None,
            aborted,
            ttsr_interrupt: None,
            ttsr_prose_rules: prose_rules,
            ttsr_tool_reminders: tool_reminders,
        }
    }
}

fn dedup_rules(rules: Vec<TtsrRuleInfo>) -> (Vec<TtsrRuleInfo>, Vec<String>) {
    let mut seen = std::collections::HashSet::new();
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

/// The tool_use block being assembled from stream events.
#[derive(Default)]
struct ToolBlock {
    building: bool,
    id: String,
    name: String,
    input: String,
}

/// `usageDelta`.
fn usage_delta(before: Usage, after: Usage) -> Usage {
    Usage {
        input_tokens: after.input_tokens.wrapping_sub(before.input_tokens),
        output_tokens: after.output_tokens.wrapping_sub(before.output_tokens),
        cache_read_tokens: after
            .cache_read_tokens
            .wrapping_sub(before.cache_read_tokens),
        cache_write_tokens: after
            .cache_write_tokens
            .wrapping_sub(before.cache_write_tokens),
    }
}

/// `countBoundaries`.
fn count_boundaries(msgs: &[Message]) -> i64 {
    msgs.iter().filter(|m| is_boundary_marker(m)).count() as i64
}

/// `filterToolSchemas`: `schemas` without the named tools.
fn filter_tool_schemas(schemas: Vec<ToolSchema>, disabled: &[String]) -> Vec<ToolSchema> {
    schemas
        .into_iter()
        .filter(|s| !disabled.contains(&s.name))
        .collect()
}

/// `todoReminderTurnCounts`: assistant turns since the last TodoWrite call (its own turn not
/// counted) and since the last todo reminder, scanning back; an event never seen yields the
/// total.
pub(crate) fn todo_reminder_turn_counts(msgs: &[Message]) -> (i64, i64) {
    let (mut since_write, mut since_reminder) = (0, 0);
    let (mut found_write, mut found_reminder) = (false, false);
    for m in msgs.iter().rev() {
        if !found_reminder && is_todo_reminder(m) {
            found_reminder = true;
            continue;
        }
        if m.role != ROLE_ASSISTANT {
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

/// `messageHasToolUse`.
fn message_has_tool_use(m: &Message, name: &str) -> bool {
    m.blocks()
        .iter()
        .any(|b| b.r#type == BLOCK_TOOL_USE && b.name == name)
}

/// `jsonValid`: the minimal bracket/string balance check guarding streamed tool input. Byte
/// iteration equals Go's rune iteration here: only ASCII is compared, an escape skips one
/// rune whose continuation bytes are never ASCII, and an invalid byte is one rune in Go.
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
    use super::*;
    use noruma_llm::types::{text_block, tool_result_text};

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

    fn asst(text: &str) -> Message {
        Message::new(ROLE_ASSISTANT, vec![text_block(text)])
    }

    #[test]
    fn todo_reminder_turn_counts_scan_back() {
        let write = Message::new(
            ROLE_ASSISTANT,
            vec![ContentBlock {
                r#type: BLOCK_TOOL_USE.into(),
                id: "t1".into(),
                name: "TodoWrite".into(),
                input: Some(empty_raw_json()),
                ..ContentBlock::default()
            }],
        );
        let msgs = vec![
            user_text("go"),
            write,
            Message::new(ROLE_USER, vec![tool_result_text("t1", "ok", false)]),
            asst("thinking about it"),
            user_text("more"),
            asst("still working"),
        ];
        assert_eq!(todo_reminder_turn_counts(&msgs), (2, 3));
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
        assert_eq!(s.prompt_for(REASON_TIMEOUT), "base");
        s.prompt_by_reason = Some(HashMap::from([
            (REASON_TIMEOUT.into(), "time".to_owned()),
            (REASON_MAX_TURNS.into(), String::new()),
        ]));
        assert_eq!(s.prompt_for(REASON_TIMEOUT), "time");
        assert_eq!(
            s.prompt_for(REASON_MAX_TURNS),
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
        assert_eq!(usage_delta(u(i64::MIN, 5), u(i64::MAX, 2)), u(-1, -3));
    }
}
