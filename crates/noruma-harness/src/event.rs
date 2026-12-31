//! Events yielded by the agent loop and the terminal state that ends a run.

use std::fmt;

use noruma_llm::types::{ContentBlock, Message, Usage};
use serde::{Deserialize, Serialize};

use crate::error::HarnessError;

/// Action taken by TTSR when one or more rules matched.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TtsrAction {
    /// Stream was aborted mid-turn and will retry with injected rule guidance.
    #[default]
    Interrupt,
    /// Non-interrupting prose/thinking match; reminder queued after turn completion.
    DeferProse,
    /// Non-interrupting tool match; reminder appended after tool results settle.
    ToolReminder,
    /// The prompt of the run matched; the rule was put ahead of it.
    Prompt,
}

/// Metadata about one triggered TTSR rule surfaced in [`TtsrEvent`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TtsrRuleInfo {
    pub name: String,
    pub path: String,
    pub content: String,
    pub source: String,
    pub tool_name: String,
    pub excerpt: String,
    /// Byte offset of the earliest match in the checked text.
    pub offset: usize,
    /// Only a `promptCondition` matched: wording that suggests what the prompt is about and names
    /// nothing outright.
    pub prompt_only: bool,
    pub is_builtin: bool,
    /// Skills the rule loads when it triggers (`skills` frontmatter).
    pub skills: Vec<String>,
}

/// Payload carried by [`Event::Ttsr`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TtsrEvent {
    pub action: TtsrAction,
    pub rules: Vec<TtsrRuleInfo>,
    /// True when partial assistant output was discarded (rewound) before retry.
    pub discarded: bool,
}

/// Kind of goal-loop lifecycle event surfaced by [`Event::Goal`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GoalEventKind {
    /// Harness intercepted a premature stop and injected a continuation nudge.
    #[default]
    Nudge,
    /// Goal completed and verified.
    Completed,
    /// Goal declared blocked / unachievable.
    Blocked,
    /// Goal continuation budget (consecutive or total nudges) exhausted.
    BudgetExhausted,
}

/// Payload carried by [`Event::Goal`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GoalEvent {
    pub kind: GoalEventKind,
    /// 1-based nudge/check count within the active goal.
    pub iteration: usize,
    pub message: String,
}

/// One item of the agent loop's output stream.
#[derive(Debug)]
#[non_exhaustive]
pub enum Event {
    /// Assistant text delta.
    Text(String),
    /// Assistant thinking delta.
    Thinking(String),
    /// Dispatched tool call block (`ContentBlock::ToolUse`).
    ToolUse(ContentBlock),
    /// Completed or synthesized tool result block (`ContentBlock::ToolResult`).
    ToolResult(ContentBlock),
    /// A script of the call `parent` (`Bash`, `Eval`) called a tool (`ContentBlock::ToolUse`). Its
    /// id is that of `parent` with a number behind a dot.
    ScriptToolUse { parent: String, call: ContentBlock },
    /// The result of such a call (`ContentBlock::ToolResult`), as short as the model would see it.
    ScriptToolResult {
        parent: String,
        result: ContentBlock,
    },
    /// Incremental progress update from a running tool.
    Progress(String),
    /// Cumulative token usage snapshot for the run.
    Usage(Usage),
    /// Time-Traveling Stream Rules trigger event.
    Ttsr(TtsrEvent),
    /// Autonomous goal-mode loop transition event.
    Goal(GoalEvent),
    /// The loop began an iteration for a reason other than an ordinary next turn (a retry,
    /// recovery or continuation), so observers can count them.
    Continue(ContinueReason),
    /// Final terminal event ending the run.
    Result(Box<Terminal>),
}

impl Event {
    /// Canonical lowercase kind string for logging and display.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Text(_) => "text",
            Self::Thinking(_) => "thinking",
            Self::ToolUse(_) => "tool_use",
            Self::ToolResult(_) => "tool_result",
            Self::ScriptToolUse { .. } => "script_tool_use",
            Self::ScriptToolResult { .. } => "script_tool_result",
            Self::Progress(_) => "progress",
            Self::Usage(_) => "usage",
            Self::Ttsr(_) => "ttsr",
            Self::Goal(_) => "goal",
            Self::Continue(_) => "continue",
            Self::Result(_) => "result",
        }
    }

    /// Borrows the [`Terminal`] payload if this is [`Event::Result`].
    #[must_use]
    pub fn as_terminal(&self) -> Option<&Terminal> {
        match self {
            Self::Result(t) => Some(t.as_ref()),
            _ => None,
        }
    }

    /// Extracts the [`Terminal`] payload if this is [`Event::Result`].
    #[must_use]
    pub fn into_terminal(self) -> Option<Box<Terminal>> {
        match self {
            Self::Result(t) => Some(t),
            _ => None,
        }
    }
}

/// Why an agent loop run ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TerminalReason {
    #[default]
    Completed,
    BlockingLimit,
    ImageError,
    ModelError,
    AbortedStreaming,
    AbortedTools,
    PromptTooLong,
    StopHookPrevented,
    HookStopped,
    MaxTurns,
    Timeout,
    GoalBlocked,
    GoalBudgetExhausted,
}

impl TerminalReason {
    /// Canonical snake_case identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::BlockingLimit => "blocking_limit",
            Self::ImageError => "image_error",
            Self::ModelError => "model_error",
            Self::AbortedStreaming => "aborted_streaming",
            Self::AbortedTools => "aborted_tools",
            Self::PromptTooLong => "prompt_too_long",
            Self::StopHookPrevented => "stop_hook_prevented",
            Self::HookStopped => "hook_stopped",
            Self::MaxTurns => "max_turns",
            Self::Timeout => "timeout",
            Self::GoalBlocked => "goal_blocked",
            Self::GoalBudgetExhausted => "goal_budget_exhausted",
        }
    }

    /// Returns `true` when the run was aborted by cancellation during streaming or tool execution.
    #[must_use]
    pub const fn is_aborted(self) -> bool {
        matches!(self, Self::AbortedStreaming | Self::AbortedTools)
    }
}

impl fmt::Display for TerminalReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Internal reason the loop continued into another iteration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ContinueReason {
    #[default]
    NextTurn,
    ReactiveCompactRetry,
    /// Retried after withholding tool output the provider's content policy rejected.
    ContentPolicyRetry,
    /// Asked again after the provider's stream broke in the middle of an answer.
    StreamRetry,
    /// Asked to go on after an answer with neither text nor a tool call.
    EmptyAnswer,
    MaxOutputTokensEscalate,
    MaxOutputTokensRecovery,
    StopHookBlocking,
    TokenBudget,
    TaskNotification,
    InboxMessage,
    TtsrRetry,
    TtsrProse,
    GoalNotMet,
}

impl ContinueReason {
    /// Canonical snake_case identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NextTurn => "next_turn",
            Self::ReactiveCompactRetry => "reactive_compact_retry",
            Self::ContentPolicyRetry => "content_policy_retry",
            Self::StreamRetry => "stream_retry",
            Self::EmptyAnswer => "empty_answer",
            Self::MaxOutputTokensEscalate => "max_output_tokens_escalate",
            Self::MaxOutputTokensRecovery => "max_output_tokens_recovery",
            Self::StopHookBlocking => "stop_hook_blocking",
            Self::TokenBudget => "token_budget_continuation",
            Self::TaskNotification => "task_notification",
            Self::InboxMessage => "inbox_message",
            Self::TtsrRetry => "ttsr_retry",
            Self::TtsrProse => "ttsr_prose_notice",
            Self::GoalNotMet => "goal_not_met",
        }
    }
}

impl fmt::Display for ContinueReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Final state of a run, carried by [`Event::Result`].
#[derive(Debug, Default)]
pub struct Terminal {
    pub reason: TerminalReason,
    pub err: Option<HarnessError>,
    pub usage: Usage,
    pub turns: usize,
    pub messages: std::sync::Arc<Vec<Message>>,
    pub text: String,
}
