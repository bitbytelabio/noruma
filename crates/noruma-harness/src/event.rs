//! Events yielded by the agent loop and the terminal state that ends a run.

use std::borrow::Cow;

use noruma_llm::context::Error;
use noruma_llm::types::{ContentBlock, Message, Usage};

pub type EventKind = Cow<'static, str>;
pub const KIND_TEXT: &str = "text";
pub const KIND_THINKING: &str = "thinking";
pub const KIND_TOOL_USE: &str = "tool_use";
pub const KIND_TOOL_RESULT: &str = "tool_result";
pub const KIND_PROGRESS: &str = "progress";
pub const KIND_USAGE: &str = "usage";
pub const KIND_RESULT: &str = "result";

/// One item of the agent loop's output stream.
#[derive(Debug, Default)]
pub struct Event {
    pub kind: EventKind,
    pub text: String,
    pub tool_use: Option<ContentBlock>,
    pub tool_result: Option<ContentBlock>,
    pub terminal: Option<Box<Terminal>>,
    pub usage: Option<Usage>,
}

impl Event {
    pub(crate) fn of(kind: &'static str) -> Event {
        Event {
            kind: Cow::Borrowed(kind),
            ..Event::default()
        }
    }

    pub(crate) fn text(kind: &'static str, text: impl Into<String>) -> Event {
        Event {
            text: text.into(),
            ..Event::of(kind)
        }
    }
}

pub type TerminalReason = Cow<'static, str>;
pub const REASON_COMPLETED: &str = "completed";
pub const REASON_BLOCKING_LIMIT: &str = "blocking_limit";
pub const REASON_IMAGE_ERROR: &str = "image_error";
pub const REASON_MODEL_ERROR: &str = "model_error";
pub const REASON_ABORTED_STREAMING: &str = "aborted_streaming";
pub const REASON_ABORTED_TOOLS: &str = "aborted_tools";
pub const REASON_PROMPT_TOO_LONG: &str = "prompt_too_long";
pub const REASON_STOP_HOOK_PREVENTED: &str = "stop_hook_prevented";
pub const REASON_HOOK_STOPPED: &str = "hook_stopped";
pub const REASON_MAX_TURNS: &str = "max_turns";
pub const REASON_TIMEOUT: &str = "timeout";

pub type ContinueReason = Cow<'static, str>;
pub const CONTINUE_NEXT_TURN: &str = "next_turn";
pub const CONTINUE_REACTIVE_COMPACT_RETRY: &str = "reactive_compact_retry";
pub const CONTINUE_MAX_OUTPUT_TOKENS_ESCALATE: &str = "max_output_tokens_escalate";
pub const CONTINUE_MAX_OUTPUT_TOKENS_RECOVERY: &str = "max_output_tokens_recovery";
pub const CONTINUE_STOP_HOOK_BLOCKING: &str = "stop_hook_blocking";
pub const CONTINUE_TOKEN_BUDGET: &str = "token_budget_continuation";
pub const CONTINUE_TASK_NOTIFICATION: &str = "task_notification";

/// Final state of a run, carried by the [`KIND_RESULT`] event.
#[derive(Debug, Default)]
pub struct Terminal {
    pub reason: TerminalReason,
    pub err: Option<Error>,
    pub usage: Usage,
    pub turns: i64,
    pub messages: Vec<Message>,
    pub text: String,
}
