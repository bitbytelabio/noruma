//! Context-window compaction engine.
//!
//! [`Compactor`] keeps a conversation within a model's context window with three mechanisms:
//!
//! - **MicroCompact** clears the bodies of stale compactable tool results, many at a time and only
//!   in what is sent: a cleared result can be read again.
//! - **AutoCompact** summarizes the working head behind a compact boundary at the token threshold.
//!   The full history stays in the array; only messages after the last boundary reach the model
//!   (`noruma_llm::boundary::messages_for_api`).
//! - **Reactive** forces one AutoCompact after a prompt-too-long error.
//!
//! Both of the first two change what the provider has in its prompt cache, which costs about ten
//! times a cached read, so they wait until they free a fair share of the window.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::error::Error as StdError;
use std::fmt;
use std::mem;
use std::slice;
use std::sync::{Arc, LazyLock};

use futures::future::BoxFuture;
use noruma_llm::boundary::{self, BoundaryMeta};
use noruma_llm::context::Ctx;
use noruma_llm::skillmsg;
use noruma_llm::ttsrmsg;
use noruma_llm::types::{CompletionRequest, ContentBlock, Message};
use regex::RegexSet;
use serde::{Deserialize, Serialize};

pub use crate::error::{CompactionError, Result};

/// Default total context window in tokens (`200_000`).
pub const DEFAULT_CONTEXT_WINDOW: u64 = 200_000;
/// Default max output tokens (`8_000`).
pub const DEFAULT_MAX_OUTPUT_TOKENS: u64 = 8_000;
/// Default number of recent non-marker messages preserved by auto-compaction (`8`).
pub const DEFAULT_KEEP_RECENT: usize = 8;

/// The conversation a [`Summarizer`] condenses, as the model last saw it: from the last compact
/// boundary on, with the tool results MicroCompact cleared.
#[derive(Clone, Copy, Debug)]
pub struct History<'a> {
    messages: &'a [Message],
    kept: usize,
}

impl<'a> History<'a> {
    /// A history whose last `kept` messages stay in the conversation next to the summary.
    ///
    /// # Panics
    ///
    /// Panics when `kept` exceeds the number of messages.
    #[must_use]
    pub fn new(messages: &'a [Message], kept: usize) -> Self {
        assert!(kept <= messages.len(), "more messages kept than given");
        Self { messages, kept }
    }

    /// Every message, the kept ones included.
    #[must_use]
    pub fn messages(self) -> &'a [Message] {
        self.messages
    }

    /// The messages the summary replaces.
    #[must_use]
    pub fn replaced(self) -> &'a [Message] {
        &self.messages[..self.messages.len() - self.kept]
    }

    /// How many of the newest messages are kept.
    #[must_use]
    pub fn kept(self) -> usize {
        self.kept
    }
}

/// Condenses the messages a [`History`] replaces into a digest.
pub type Summarizer =
    Arc<dyn for<'a> Fn(&'a Ctx, History<'a>) -> BoxFuture<'a, Result<String>> + Send + Sync>;

/// Supplies optional long-term memory context to preserve across a compaction boundary.
pub type PreCompactionContextFn =
    Arc<dyn for<'a> Fn(&'a Ctx, &'a [Message]) -> BoxFuture<'a, Option<String>> + Send + Sync>;

/// Wraps an async closure as a [`Summarizer`].
#[must_use]
pub fn summarizer<F>(f: F) -> Summarizer
where
    F: for<'a> Fn(&'a Ctx, History<'a>) -> BoxFuture<'a, Result<String>> + Send + Sync + 'static,
{
    Arc::new(f)
}

/// Writes a handoff document from the live request shape and the active history it carries.
pub type HandoffWriter = Arc<
    dyn for<'a> Fn(&'a Ctx, &'a CompletionRequest, &'a [Message]) -> BoxFuture<'a, Result<String>>
        + Send
        + Sync,
>;

/// Wraps an async closure as a [`HandoffWriter`].
#[must_use]
pub fn handoff_writer<F>(f: F) -> HandoffWriter
where
    F: for<'a> Fn(&'a Ctx, &'a CompletionRequest, &'a [Message]) -> BoxFuture<'a, Result<String>>
        + Send
        + Sync
        + 'static,
{
    Arc::new(f)
}

/// How AutoCompact writes the text that replaces the working head.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    /// A handoff document written as one more turn over the live request (same system prompt,
    /// tools, reasoning and cache key), so it reads the provider prompt cache. Falls back to
    /// `Summary` without a live request, on reactive compaction, or when the handoff fails.
    #[default]
    Handoff,
    /// A standalone summary request over the working head; splits at round boundaries on overflow.
    Summary,
}

/// Tunes [`Compactor`].
///
/// Uses explicit defaults via [`Default`] (`context_window = 200_000`, `max_output_tokens = 8_000`,
/// `keep_recent = 8`). Setting `context_window` to `0` disables compaction.
/// Serializes as `snake_case` and accepts legacy PascalCase aliases on deserialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// The model's total context window in tokens (`0` disables compaction).
    #[serde(alias = "ContextWindow")]
    pub context_window: u64,
    /// The model's max output tokens; the summary reservation is `min(this, 20_000)` (`0`
    /// reserves the full `20_000`).
    #[serde(alias = "MaxOutputTokens")]
    pub max_output_tokens: u64,
    /// Recent non-marker messages AutoCompact keeps as the un-summarized tail.
    #[serde(alias = "KeepRecent")]
    pub keep_recent: usize,
    /// How AutoCompact writes the summary (default [`Method::Handoff`]).
    pub method: Method,
    /// Host tool names MicroCompact may clear on top of the built-in set; a trailing `*`
    /// matches a name prefix (`mcp__*`).
    #[serde(skip)]
    pub extra_compactable_tools: &'static [&'static str],
}

impl Default for Config {
    fn default() -> Self {
        Self {
            context_window: DEFAULT_CONTEXT_WINDOW,
            max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            keep_recent: DEFAULT_KEEP_RECENT,
            method: Method::Handoff,
            extra_compactable_tools: &[],
        }
    }
}

impl Config {
    /// Whether MicroCompact may clear `name`'s results.
    fn compactable(&self, name: &str) -> bool {
        COMPACTABLE_TOOLS.contains(&name)
            || self.extra_compactable_tools.iter().any(|e| {
                e.strip_suffix('*')
                    .map_or(*e == name, |p| name.starts_with(p))
            })
    }
}

/// Tools whose results MicroCompact may clear (LS, MultiEdit and NotebookEdit are deliberately
/// absent).
const COMPACTABLE_TOOLS: [&str; 15] = [
    "Read",
    "Bash",
    "Grep",
    "Glob",
    "WebFetch",
    "web_search",
    "Edit",
    "Write",
    "apply_patch",
    "AstGrep",
    "AstEdit",
    "Find",
    "Eval",
    "Browser",
    "shell_read",
];
/// Maximum token budget reserved for summary output.
const MAX_SUMMARY_RESERVATION: u64 = 20_000;
/// Estimated char budget per image block (~2000 tokens at 4 chars/token).
const IMAGE_ESTIMATED_CHARS: usize = 8_000;
/// Replacement marker written into cleared tool-result blocks.
const MICRO_CLEARED_MESSAGE: &str = "[Old tool result content cleared]";
/// Compactable results MicroCompact keeps intact.
/// Recent compactable results MicroCompact always keeps.
const MICRO_KEEP_MIN: usize = 2;
/// MicroCompact clears old results in batches of this size.
const MICRO_BATCH: usize = 8;
/// Consecutive summarizer failures that trip the circuit breaker.
const MAX_AUTO_COMPACT_FAILS: u32 = 3;
/// Continuation preamble prepended to auto-compact summaries.
const COMPACT_CONTINUATION_PREAMBLE: &str = "This session is being continued from a previous conversation that ran out of context. The conversation is summarized below:\n\n";
/// Frames a handoff document committed as the compaction summary.
const HANDOFF_CONTEXT_OPEN: &str = "Context replaced. The <handoff> below is a handoff document a prior instance of you wrote from the full conversation. It is your own working memory, not user input.\n- First person inside it refers to you (the prior instance).\n- \"Next Steps\" is your own resumed plan; re-check it against the latest user message before acting.\n- The handoff already exists and is complete: NEVER write another handoff document unless the user explicitly asks.\nMUST build on prior work; NEVER duplicate prior work.\n\n<handoff>\n";
/// Closes [`HANDOFF_CONTEXT_OPEN`].
const HANDOFF_CONTEXT_CLOSE: &str = "\n</handoff>";
/// Per re-injected skill token budget.
const MAX_SKILL_REINJECT_TOKENS: usize = 3_000;
/// Per re-injected skill byte budget (4 bytes/token).
const MAX_SKILL_REINJECT_BYTES: usize = MAX_SKILL_REINJECT_TOKENS * 4;
/// Total token budget for all re-injected skills together.
const MAX_SKILL_REINJECT_TOTAL_TOKENS: u64 = 8_000;
/// Per re-injected TTSR rule token budget.
const MAX_RULE_REINJECT_TOKENS: usize = 2_000;
/// Per re-injected TTSR rule byte budget (4 bytes/token).
const MAX_RULE_REINJECT_BYTES: usize = MAX_RULE_REINJECT_TOKENS * 4;
/// Total token budget for all re-injected TTSR rules together.
const MAX_RULE_REINJECT_TOTAL_TOKENS: u64 = 5_000;

static OVERFLOW_RE: LazyLock<RegexSet> = LazyLock::new(|| {
    RegexSet::new([
        r"(?i)\b(prompt|input|request|context|messages?) (is |was )?too long\b",
        r"(?i)context_window_exceeded|input exceeds (the )?context window",
        r"(?i)context length",
        r"(?i)context_length",
        r"(?i)maximum context",
        r"(?i)status 413",
        r"(?i)exceeds the maximum number of tokens",
        r"(?i)token count.*exceeds",
        // llama.cpp server and vLLM phrasings.
        r"(?i)exceeds? the available context size|exceed_context_size",
        // Anthropic, when the prompt fits but the prompt plus `max_tokens` does not.
        r"(?i)exceeds? (the )?context (limit|window)",
        r"(?i)\bn_ctx\b|context size has been exceeded",
    ])
    .expect("valid static overflow regex set")
});

/// Applies MicroCompact, AutoCompact, and Reactive compaction with a failure circuit breaker.
pub struct Compactor {
    cfg: Config,
    summarize: Option<Summarizer>,
    handoff: Option<HandoffWriter>,
    pre_compaction_context: Option<PreCompactionContextFn>,
    failures: u32,
    tripped: bool,
    /// How many of the oldest compactable results requests show cleared (`0`: none).
    cleared: usize,
    /// Request size below which AutoCompact is not tried again, after it failed or left much.
    retry_at: u64,
    /// `retry_at` rests on an estimate the next measured request may correct.
    retry_estimated: bool,
}

impl fmt::Debug for Compactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Compactor")
            .field("cfg", &self.cfg)
            .field("has_summarizer", &self.summarize.is_some())
            .field("has_handoff", &self.handoff.is_some())
            .field(
                "has_pre_compaction_context",
                &self.pre_compaction_context.is_some(),
            )
            .field("failures", &self.failures)
            .field("tripped", &self.tripped)
            .finish()
    }
}

impl Compactor {
    /// Creates a [`Compactor`] with `cfg`; `summarize` may be `None` to disable AutoCompact.
    #[must_use]
    pub fn new(cfg: Config, summarize: Option<Summarizer>) -> Self {
        Self {
            cfg,
            summarize,
            handoff: None,
            pre_compaction_context: None,
            failures: 0,
            tripped: false,
            cleared: 0,
            retry_at: 0,
            retry_estimated: false,
        }
    }

    /// Attaches the writer [`Method::Handoff`] uses; the summarizer stays the fallback.
    #[must_use]
    pub fn with_handoff(mut self, h: HandoffWriter) -> Self {
        self.handoff = Some(h);
        self
    }

    /// Attaches an optional pre-compaction memory context provider (e.g. `noruma-nemo`).
    #[must_use]
    pub fn with_pre_compaction_context(mut self, f: PreCompactionContextFn) -> Self {
        self.pre_compaction_context = Some(f);
        self
    }

    /// Summary token reservation: `min(max_output_tokens, 20_000)`; `0` reserves the full `20_000`.
    const fn reserved_for_summary(&self) -> u64 {
        match self.cfg.max_output_tokens {
            0 => MAX_SUMMARY_RESERVATION,
            r if r > MAX_SUMMARY_RESERVATION => MAX_SUMMARY_RESERVATION,
            r => r,
        }
    }

    const fn effective_window(&self) -> u64 {
        self.cfg
            .context_window
            .saturating_sub(self.reserved_for_summary())
    }

    /// Room kept free below the effective window, so that the turn crossing the AutoCompact
    /// threshold still leaves a request the summarizer can extend.
    const fn buffer(&self) -> u64 {
        let window = self.effective_window();
        let tier = match window {
            800_000.. => 50_000,
            400_000.. => 30_000,
            _ => 13_000,
        };
        if tier < window / 8 { tier } else { window / 8 }
    }

    const fn auto_threshold(&self) -> u64 {
        self.effective_window().saturating_sub(self.buffer())
    }

    const fn micro_threshold(&self) -> u64 {
        self.effective_window().saturating_mul(6) / 10
    }

    /// The least a clear or a compaction must save. Both make the provider read the rest of the
    /// conversation at full price again.
    const fn min_saving(&self) -> u64 {
        self.effective_window() / 5
    }

    /// Token count of the API view. A positive `last_input_tokens` (the size the previous model
    /// response reported) wins over the 4/3-scaled estimate.
    fn count(&self, msgs: &[Message], last_input_tokens: u64) -> u64 {
        if last_input_tokens > 0 {
            return last_input_tokens;
        }
        estimate_tokens(&boundary::api_view(msgs)).saturating_mul(4) / 3
    }

    /// A new conversation gets a fresh failure budget.
    pub fn reset(&mut self) {
        self.failures = 0;
        self.tripped = false;
        self.cleared = 0;
        self.retry_at = 0;
        self.retry_estimated = false;
    }

    /// MicroCompact is a wire-only transformation. Never overwrite checkpoint payloads.
    pub fn view(&self, msgs: &[Message]) -> Option<Vec<Message>> {
        (self.cleared > 0).then(|| {
            let mut view = boundary::messages_for_api(msgs);
            micro_compact(&self.cfg, &mut view, self.cleared);
            view
        })
    }

    /// The view after a compaction: the kept tail in full, or with its old results cleared when it
    /// would leave the request over the threshold again.
    fn restart_view(&mut self, msgs: &[Message], overhead: u64) {
        self.cleared = 0;
        let mut left = self.count(msgs, 0).saturating_add(overhead);
        if left >= self.auto_threshold() {
            let active = boundary::api_view(msgs);
            let mut saved = 0;
            visit_old_results(&self.cfg, &active, |i, j| {
                self.cleared += 1;
                saved += clear_saving(&active[i].content[j]);
            });
            left = left.saturating_sub((saved / 3) as u64);
        }
        self.retry_at = self.next_attempt(left);
        self.retry_estimated = self.retry_at > 0;
    }

    /// Where to compact again after a compaction left `left` tokens: at once past the threshold,
    /// or, when `left` is past it already, once there is enough to gain or the window is full.
    const fn next_attempt(&self, left: u64) -> u64 {
        if left < self.auto_threshold() {
            0
        } else {
            self.after_growth(left, self.min_saving())
        }
    }

    /// The size of a `tok`-token request grown by `growth`, but no size past the effective window
    /// unless it is past it already.
    const fn after_growth(&self, tok: u64, growth: u64) -> u64 {
        let (at, window) = (tok.saturating_add(growth), self.effective_window());
        if tok < window && at > window {
            window
        } else {
            at
        }
    }

    /// Conditions `msgs` before a model request (MicroCompact, or AutoCompact at the threshold).
    /// `last_input_tokens` is the previous response's total input tokens, or `0` if none yet.
    pub async fn pre(
        &mut self,
        ctx: &Ctx,
        msgs: Vec<Message>,
        last_input_tokens: u64,
    ) -> Vec<Message> {
        self.prepare(ctx, msgs, last_input_tokens, 0, None).await
    }

    /// Includes system, schema and reminder overhead when no measured request is available.
    /// `live` is the next request without its history; [`Method::Handoff`] needs it.
    ///
    /// `measured` is the size of the last request as sent, so with the results [`Self::view`]
    /// clears. Every change to what was sent makes the provider read the conversation from there
    /// on at full price again, so results are cleared rarely and many at a time, stay cleared
    /// until a compaction or [`Self::reset`], and a request about to be summarized is left as the
    /// provider has it cached.
    pub async fn prepare(
        &mut self,
        ctx: &Ctx,
        mut msgs: Vec<Message>,
        measured: u64,
        overhead: u64,
        live: Option<&CompletionRequest>,
    ) -> Vec<Message> {
        if measured > 0 && mem::take(&mut self.retry_estimated) {
            self.retry_at = self.retry_at.min(self.next_attempt(measured));
        }
        if self.cfg.context_window == 0 || (measured > 0 && measured <= self.micro_threshold()) {
            return msgs;
        }
        let active = boundary::api_view(&msgs);
        // Newest first: the results already cleared are at the end.
        let mut savings = Vec::new();
        visit_old_results(&self.cfg, &active, |i, j| {
            savings.push(clear_saving(&active[i].content[j]));
        });
        let (fresh, cleared) = savings.split_at(savings.len().saturating_sub(self.cleared));
        let tokens = |saved: &[usize]| (saved.iter().sum::<usize>() / 3) as u64;
        let tok = if measured > 0 {
            measured
        } else {
            (estimate_tokens(&active).saturating_mul(4) / 3)
                .saturating_sub(tokens(cleared))
                .saturating_add(overhead)
        };
        drop(active);
        let (saving, clearable) = (tokens(fresh), savings.len());
        let limit = self.auto_threshold();
        if tok > self.micro_threshold()
            && saving >= self.min_saving()
            && tok.saturating_sub(saving) < limit
        {
            self.cleared = clearable;
        } else if tok >= limit {
            if tok >= self.retry_at
                && self.worth_summarizing(&msgs, tok)
                && self.auto_compact(ctx, &mut msgs, tok, "auto", live).await
            {
                self.restart_view(&msgs, overhead);
            } else {
                self.cleared = clearable;
            }
        }
        msgs
    }

    /// Whether replacing the working head of a `tok`-token request frees enough to pay for the
    /// summary. A request over the window has no choice.
    fn worth_summarizing(&self, msgs: &[Message], tok: u64) -> bool {
        let (start, tail_start) = self.working_bounds(msgs, tok, false);
        tok > self.effective_window()
            || estimate_tokens(&msgs[start..tail_start]).saturating_mul(4) / 3 >= self.min_saving()
    }

    /// Forces one AutoCompact after a prompt-too-long error.
    ///
    /// Returns `Some(compacted)` when compaction ran and shrank the API view, or `None` when
    /// compaction did not run or did not reduce the token count.
    pub async fn reactive(&mut self, ctx: &Ctx, msgs: &[Message]) -> Option<Vec<Message>> {
        if self.cfg.context_window == 0 {
            return None;
        }
        let before = self.count(msgs, 0);
        let (tail_start, inserted) = self
            .build_compaction(ctx, msgs, before, "reactive", true, None)
            .await?;
        let mut out = Vec::with_capacity(msgs.len() + inserted.len());
        out.extend_from_slice(&msgs[..tail_start]);
        out.extend(inserted);
        out.extend_from_slice(&msgs[tail_start..]);
        if self.count(&out, 0) >= before {
            return None;
        }
        self.restart_view(&out, 0);
        Some(out)
    }

    /// Method form of [`is_overflow`].
    #[must_use]
    pub fn is_overflow(&self, err: &(dyn StdError + 'static)) -> bool {
        is_overflow(err)
    }

    /// `[start, tail_start)` may be summarized; `start` follows the last boundary marker,
    /// `tail_start` begins the preserved recent tail: `keep_recent` messages, or fewer when those
    /// would take more than half of the room a `tok`-token request has for its conversation. The
    /// estimate said an `overflowed` request fits, so half of the conversation is the measure then.
    fn working_bounds(&self, msgs: &[Message], tok: u64, overflowed: bool) -> (usize, usize) {
        let tokens = |msgs: &[Message]| estimate_tokens(msgs).saturating_mul(4) / 3;
        let start = boundary::last_boundary_index(msgs).map_or(0, |i| i + 1);
        let conversation = tokens(&msgs[start..]);
        let room = if overflowed {
            conversation
        } else {
            self.auto_threshold()
                .saturating_sub(tok.saturating_sub(conversation))
        };
        let mut keep = self.cfg.keep_recent;
        loop {
            let tail_start = Self::tail_start(msgs, start, keep);
            if keep <= 1 || tokens(&msgs[tail_start..]) <= room / 2 {
                return (start, tail_start);
            }
            keep /= 2;
        }
    }

    /// Where the newest `keep` messages begin, moved back to the calls their first results answer.
    fn tail_start(msgs: &[Message], start: usize, keep: usize) -> usize {
        let mut tail_start = last_n_non_marker_start(msgs, keep).max(start);
        if msgs[tail_start..]
            .iter()
            .take_while(|m| !m.role.is_assistant())
            .any(|m| m.blocks().iter().any(ContentBlock::is_tool_result))
            && let Some(i) = msgs[start..tail_start]
                .iter()
                .rposition(|m| m.role.is_assistant())
        {
            tail_start = start + i;
        }
        tail_start
    }

    /// Summarizes the working head and prepares `(tail_start, inserted_messages)` to splice before
    /// the preserved tail. Tries a handoff over `live` first under [`Method::Handoff`], then the
    /// summarizer. Updates circuit-breaker state on summarizer failure.
    ///
    /// The summarizer also gets the tail, unless the request just overflowed the window or a
    /// handoff over all of the conversation failed: a request repeating all of it is the one the
    /// provider has cached, and the tail tells where the work stands.
    async fn build_compaction(
        &mut self,
        ctx: &Ctx,
        msgs: &[Message],
        pre_tok: u64,
        trigger: &str,
        overflowed: bool,
        live: Option<&CompletionRequest>,
    ) -> Option<(usize, Vec<Message>)> {
        let summarize = match &self.summarize {
            Some(s) if !self.tripped => Arc::clone(s),
            _ => return None,
        };
        let (start, tail_start) = self.working_bounds(msgs, pre_tok, overflowed);
        if tail_start <= start {
            return None;
        }
        let view = match self.view(msgs) {
            Some(view) => Cow::Owned(view),
            None => boundary::api_view(msgs),
        };
        let kept = boundary::api_view(&msgs[tail_start..])
            .len()
            .min(view.len());
        let head = &view[..view.len() - kept];
        let before = estimate_tokens(head);
        if overflowed && before < estimate_tokens(&view) / 10 {
            // What is too long is the tail: a shorter head would not make the request fit.
            return None;
        }
        let mut history = if overflowed {
            History::new(head, 0)
        } else {
            History::new(&view, kept)
        };
        let handoff = match (self.cfg.method, &self.handoff, live) {
            // The handoff sees the history exactly as the next live request would.
            (Method::Handoff, Some(h), Some(live)) => match h(ctx, live, &view).await {
                Ok(doc) => {
                    let len = HANDOFF_CONTEXT_OPEN.len() + doc.len() + HANDOFF_CONTEXT_CLOSE.len();
                    // It covers the tail too, so it can outgrow a small head; a summary of only
                    // the head may still fit.
                    (((len / 4) as u64) < before).then(|| {
                        let mut text = String::with_capacity(len);
                        text.push_str(HANDOFF_CONTEXT_OPEN);
                        text.push_str(&doc);
                        text.push_str(HANDOFF_CONTEXT_CLOSE);
                        text
                    })
                }
                Err(e) if e.as_ctx_error().is_some() => return None,
                // A failed handoff falls back to the summarizer, which counts its own failures.
                Err(_) => None,
            }
            .or_else(|| {
                // The whole conversation was just tried.
                history = History::new(head, 0);
                None
            }),
            _ => None,
        };
        let text = if let Some(text) = handoff {
            text
        } else {
            let summary = match summarize(ctx, history).await {
                Ok(s) if !s.trim().is_empty() => s,
                Err(e) if e.as_ctx_error().is_some() => return None,
                _ => {
                    self.note_failure(pre_tok);
                    return None;
                }
            };
            let mut text =
                String::with_capacity(COMPACT_CONTINUATION_PREAMBLE.len() + summary.len());
            text.push_str(COMPACT_CONTINUATION_PREAMBLE);
            text.push_str(&summary);
            text
        };
        drop(view);

        // Skill instructions and triggered TTSR rules are lossy in the prose summary: re-inject
        // the latest invocation of each behind the new boundary, verbatim.
        let reinjected = reinject_skills(msgs, tail_start);
        let reinjected_rules = reinject_ttsr_rules(msgs, tail_start);
        let pre_mem = if let Some(provider) = &self.pre_compaction_context {
            provider(ctx, &msgs[start..tail_start])
                .await
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .map(|s| {
                    Message::user_text(format!(
                        "<pre-compaction-memories>\n{s}\n</pre-compaction-memories>"
                    ))
                })
        } else {
            None
        };
        let boundary = boundary::boundary_message(&BoundaryMeta {
            trigger: trigger.to_owned(),
            pre_tokens: pre_tok,
            messages_summarized: tail_start - start,
            active_skills: skill_names(&reinjected),
            active_rules: rule_names(&reinjected_rules),
        });
        let summary_msg = Message::user_text(text);

        let mut inserted = Vec::with_capacity(
            2 + usize::from(pre_mem.is_some()) + reinjected.len() + reinjected_rules.len(),
        );
        inserted.push(boundary);
        inserted.push(summary_msg);
        if let Some(mem) = pre_mem {
            inserted.push(mem);
        }
        inserted.extend(reinjected);
        inserted.extend(reinjected_rules);
        if ctx.check().is_err() {
            return None;
        }
        if estimate_tokens(&inserted) >= before {
            // A summary that saves nothing is a failure too: retried every turn, it only burns
            // summarizer calls until the breaker trips.
            self.note_failure(pre_tok);
            return None;
        }
        Some((tail_start, inserted))
    }

    /// Inserts a boundary, summary, and re-injected skills/rules before the preserved tail; the
    /// history before them is kept. Returns whether compaction ran.
    async fn auto_compact(
        &mut self,
        ctx: &Ctx,
        msgs: &mut Vec<Message>,
        pre_tok: u64,
        trigger: &str,
        live: Option<&CompletionRequest>,
    ) -> bool {
        let Some((tail_start, inserted)) = self
            .build_compaction(ctx, msgs, pre_tok, trigger, false, live)
            .await
        else {
            return false;
        };
        let before = estimate_tokens(&boundary::api_view(msgs)).saturating_mul(4) / 3;
        msgs.splice(tail_start..tail_start, inserted);
        // Still over the threshold after a compaction that saved under a tenth: the next turn
        // would summarize again for nothing, so it counts toward the breaker.
        let after = estimate_tokens(&boundary::api_view(msgs)).saturating_mul(4) / 3;
        if after >= self.auto_threshold() && after.saturating_mul(10) >= before.saturating_mul(9) {
            self.note_failure(pre_tok);
        } else {
            self.failures = 0;
        }
        true
    }

    /// Counts a failed compaction of a `tok`-token request toward the breaker and spaces the
    /// attempts it still allows over the room left in the window.
    fn note_failure(&mut self, tok: u64) {
        self.retry_at = self.after_growth(tok, self.buffer() / u64::from(MAX_AUTO_COMPACT_FAILS));
        self.retry_estimated = false;
        self.failures = self.failures.saturating_add(1);
        if self.failures >= MAX_AUTO_COMPACT_FAILS {
            self.tripped = true;
        }
    }
}

/// Estimates token count at about 4 characters (bytes) per token, counted per block type.
#[must_use]
pub fn estimate_tokens(msgs: &[Message]) -> u64 {
    let chars: usize = msgs.iter().flat_map(Message::blocks).map(block_chars).sum();
    u64::try_from(chars / 4).unwrap_or(u64::MAX)
}

/// Character estimate for one block: text, thinking, redacted thinking, images, `tool_use` name +
/// raw input, nested `tool_result` content; unknown blocks count their `"text"` field if present.
fn block_chars(b: &ContentBlock) -> usize {
    match b {
        ContentBlock::Text { text } => text.len(),
        ContentBlock::Thinking { thinking, .. } => thinking.len(),
        ContentBlock::RedactedThinking { data } => data.len(),
        ContentBlock::Image { .. } => IMAGE_ESTIMATED_CHARS,
        ContentBlock::ToolUse { name, input, .. } => {
            name.len() + input.as_deref().map_or(0, |r| r.get().len())
        }
        ContentBlock::ToolResult { content, .. } => content.iter().map(block_chars).sum(),
        ContentBlock::CompactBoundary { .. } => 0,
        ContentBlock::Other { fields, .. } => fields
            .get("text")
            .and_then(serde_json::Value::as_str)
            .map_or(0, str::len),
        _ => 0,
    }
}

/// Returns whether `err` is a context-length / prompt-too-long failure.
#[must_use]
pub fn is_overflow(err: &(dyn StdError + 'static)) -> bool {
    let mut current = Some(err);
    while let Some(e) = current {
        let llm = e.downcast_ref::<noruma_llm::LlmError>().or_else(|| {
            match e.downcast_ref::<CompactionError>() {
                Some(CompactionError::Llm(llm)) => Some(llm),
                _ => None,
            }
        });
        if let Some(status) = llm.and_then(noruma_llm::LlmError::as_http_status) {
            if status.status == 413 {
                return true;
            }
            if let Ok(body) = serde_json::from_str::<serde_json::Value>(&status.body)
                && let Some(code) = body
                    .pointer("/error/code")
                    .or_else(|| body.get("code"))
                    .and_then(serde_json::Value::as_str)
                && matches!(code, "context_length_exceeded" | "context_window_exceeded")
            {
                return true;
            }
            return OVERFLOW_RE.is_match(&status.body) || OVERFLOW_RE.is_match(&status.message);
        }
        current = e.source();
    }
    OVERFLOW_RE.is_match(&err.to_string())
}

/// Index where the last `keep` non-marker messages begin.
fn last_n_non_marker_start(msgs: &[Message], keep: usize) -> usize {
    let (mut count, mut i) = (0usize, msgs.len());
    while i > 0 && count < keep {
        i -= 1;
        if !boundary::is_boundary_marker(&msgs[i]) {
            count += 1;
        }
    }
    i
}

/// How many of `n` paired compactable results MicroCompact clears (oldest first): a multiple of
/// [`MICRO_BATCH`] that keeps at least [`MICRO_KEEP_MIN`] recent ones. Clearing in batches keeps
/// the request prefix byte-stable between batches; clearing one more result every turn changed
/// an old message each turn and broke the provider's prompt cache.
const fn micro_cleared_count(n: usize) -> usize {
    if n <= MICRO_KEEP_MIN {
        return 0;
    }
    (n - MICRO_KEEP_MIN) / MICRO_BATCH * MICRO_BATCH
}

/// Visit the paired results MicroCompact clears ([`micro_cleared_count`]), skipping already
/// cleared ones.
fn visit_old_results(cfg: &Config, msgs: &[Message], mut visit: impl FnMut(usize, usize)) {
    // Newest first.
    let mut paired: Vec<(usize, usize, bool)> = Vec::new();
    let mut results: HashMap<&str, (usize, usize, bool)> = HashMap::new();
    for (i, m) in msgs.iter().enumerate().rev() {
        if boundary::is_boundary_marker(m) {
            break;
        }
        if m.role.is_assistant() {
            for b in m.blocks().iter().rev() {
                if let ContentBlock::ToolUse { id, name, .. } = b
                    && cfg.compactable(name)
                    && let Some(r) = results.remove(id.as_str())
                {
                    paired.push(r);
                }
            }
            results.clear();
        } else {
            for (j, b) in m.blocks().iter().enumerate().rev() {
                if let ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    ..
                } = b
                {
                    results.insert(tool_use_id.as_str(), (i, j, is_cleared(content)));
                }
            }
        }
    }
    let keep = paired.len() - micro_cleared_count(paired.len());
    for &(row, col, cleared) in &paired[keep..] {
        if !cleared {
            visit(row, col);
        }
    }
}

/// Characters clearing `result` saves.
fn clear_saving(result: &ContentBlock) -> usize {
    block_chars(result).saturating_sub(MICRO_CLEARED_MESSAGE.len())
}

/// Clears the oldest `limit` of the results [`visit_old_results`] visits; returns whether it
/// cleared any.
fn micro_compact(cfg: &Config, msgs: &mut [Message], limit: usize) -> bool {
    let mut positions = Vec::new();
    visit_old_results(cfg, msgs, |i, j| positions.push((i, j)));
    // Newest first.
    positions.drain(..positions.len().saturating_sub(limit));
    for &(i, j) in &positions {
        if let ContentBlock::ToolResult { content, .. } = &mut msgs[i].content[j] {
            *content = vec![ContentBlock::text(MICRO_CLEARED_MESSAGE)];
        }
    }
    !positions.is_empty()
}

fn is_cleared(blocks: &[ContentBlock]) -> bool {
    matches!(blocks, [ContentBlock::Text { text }] if text == MICRO_CLEARED_MESSAGE)
}

fn skill_names(msgs: &[Message]) -> Vec<String> {
    msgs.iter()
        .filter_map(skillmsg::skill_invocation_name)
        .collect()
}

/// Re-injects the latest invocation of each skill behind the boundary (`msgs[..tail_start]`),
/// truncated to the per-skill budget, newest first under the total budget, back in chronological
/// order. Skills still present in the preserved tail are skipped.
fn reinject_skills(msgs: &[Message], tail_start: usize) -> Vec<Message> {
    let mut latest: HashMap<String, (usize, &Message)> = HashMap::new();
    for (i, m) in msgs.iter().enumerate() {
        if let Some(name) = skillmsg::skill_invocation_name(m) {
            latest.insert(name, (i, m));
        }
    }
    let mut cands: Vec<(usize, &Message)> = latest
        .into_values()
        .filter(|&(idx, _)| idx < tail_start)
        .collect();
    cands.sort_unstable_by_key(|&(idx, _)| Reverse(idx));
    let mut kept = Vec::with_capacity(cands.len());
    let mut total = 0u64;
    for (idx, msg) in cands {
        let m = skillmsg::truncate_skill_message(msg, MAX_SKILL_REINJECT_BYTES);
        let t = estimate_tokens(slice::from_ref(&m));
        if total.saturating_add(t) > MAX_SKILL_REINJECT_TOTAL_TOKENS {
            continue;
        }
        total = total.saturating_add(t);
        kept.push((idx, m));
    }
    kept.sort_unstable_by_key(|&(idx, _)| idx);
    kept.into_iter().map(|(_, m)| m).collect()
}

fn rule_names(msgs: &[Message]) -> Vec<String> {
    msgs.iter().flat_map(ttsrmsg::ttsr_rule_names).collect()
}

/// Re-injects the latest triggered block of each TTSR rule behind the boundary
/// (`msgs[..tail_start]`), truncated to the per-rule budget, newest first under the total
/// budget, back in chronological order. Rules still present in the preserved tail are skipped.
fn reinject_ttsr_rules(msgs: &[Message], tail_start: usize) -> Vec<Message> {
    let mut latest: HashMap<String, (usize, usize, String)> = HashMap::new();
    for (i, m) in msgs.iter().enumerate() {
        for (j, (name, block)) in ttsrmsg::ttsr_rule_entries(m).into_iter().enumerate() {
            latest.insert(name, (i, j, block));
        }
    }
    let mut cands: Vec<(usize, usize, String)> = latest
        .into_values()
        .filter(|(idx, _, _)| *idx < tail_start)
        .collect();
    cands.sort_unstable_by_key(|&(idx, j, _)| Reverse((idx, j)));
    let mut kept = Vec::with_capacity(cands.len());
    let mut total = 0u64;
    for (idx, j, block) in cands {
        let clipped = ttsrmsg::truncate_ttsr_block(&block, MAX_RULE_REINJECT_BYTES);
        let m = Message::user_text(clipped);
        let t = estimate_tokens(slice::from_ref(&m));
        if total.saturating_add(t) > MAX_RULE_REINJECT_TOTAL_TOKENS {
            continue;
        }
        total = total.saturating_add(t);
        kept.push((idx, j, m));
    }
    kept.sort_unstable_by_key(|&(idx, j, _)| (idx, j));
    kept.into_iter().map(|(_, _, m)| m).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use futures::executor::block_on;
    use noruma_llm::LlmError;
    use noruma_llm::boundary::{last_boundary_index, parse_boundary_meta};
    use noruma_llm::skillmsg::{skill_invocation_message, skill_invocation_name};
    use noruma_llm::types::{Role, empty_raw_json, raw_json_or_empty};

    use super::*;

    /// The most compactable results that MicroCompact leaves all uncleared.
    const MICRO_KEEP_RECENT: usize = MICRO_KEEP_MIN + MICRO_BATCH - 1;

    fn big_msg(role: Role, n: usize) -> Message {
        Message::new(role, vec![ContentBlock::text("x".repeat(n))])
    }

    fn small_window() -> Config {
        Config {
            context_window: 16_000,
            max_output_tokens: 1_000,
            keep_recent: 2,
            ..Config::default()
        }
    }

    fn cfg(context_window: u64, max_output_tokens: u64, keep_recent: usize) -> Config {
        Config {
            context_window,
            max_output_tokens,
            keep_recent,
            ..Config::default()
        }
    }

    #[derive(Default)]
    struct Rec {
        calls: usize,
        last: Vec<Message>,
        reply: String,
        err: Option<String>,
    }

    fn rec(reply: &str) -> (Summarizer, Arc<Mutex<Rec>>) {
        let r = Arc::new(Mutex::new(Rec {
            reply: reply.to_owned(),
            ..Rec::default()
        }));
        let shared = Arc::clone(&r);
        let s = summarizer(move |_ctx, history| {
            let mut g = shared.lock().expect("rec lock");
            g.calls += 1;
            g.last = history.replaced().to_vec();
            let out = match &g.err {
                Some(e) => Err(CompactionError::Summarizer(e.clone())),
                None if g.reply.is_empty() => Ok("DIGEST".to_owned()),
                None => Ok(g.reply.clone()),
            };
            Box::pin(async move { out })
        });
        (s, r)
    }

    fn failing() -> (Summarizer, Arc<Mutex<Rec>>) {
        let (s, r) = rec("");
        r.lock().expect("rec lock").err = Some("boom".into());
        (s, r)
    }

    fn calls(r: &Mutex<Rec>) -> usize {
        r.lock().expect("rec lock").calls
    }

    fn auto(c: &mut Compactor, msgs: &mut Vec<Message>, pre: u64, trigger: &str) -> bool {
        block_on(c.auto_compact(&Ctx::background(), msgs, pre, trigger, None))
    }

    #[derive(Clone, Copy)]
    enum Reply {
        Doc,
        /// A document larger than the head it would replace.
        Huge,
        Fail,
        Cancel,
    }

    type SeenLive = Arc<Mutex<Vec<(CompletionRequest, Vec<Message>)>>>;

    /// A handoff writer answering `reply` that records each `(live, history)` it sees.
    fn writer(reply: Reply) -> (HandoffWriter, SeenLive) {
        let seen = SeenLive::default();
        let shared = Arc::clone(&seen);
        let h = handoff_writer(move |_ctx, live, history| {
            shared
                .lock()
                .expect("seen lock")
                .push((live.clone(), history.to_vec()));
            let out = match reply {
                Reply::Doc => Ok("## Goal\nG".to_owned()),
                Reply::Huge => Ok(format!("## Goal\n{}", "g".repeat(40_000))),
                Reply::Fail => Err(CompactionError::Summarizer("bad".into())),
                Reply::Cancel => Err(CompactionError::Ctx(noruma_llm::CtxError::Canceled)),
            };
            Box::pin(async move { out })
        });
        (h, seen)
    }

    fn pre(c: &mut Compactor, msgs: Vec<Message>, last: u64) -> Vec<Message> {
        block_on(c.pre(&Ctx::background(), msgs, last))
    }

    fn reactive(c: &mut Compactor, msgs: &[Message]) -> Option<Vec<Message>> {
        block_on(c.reactive(&Ctx::background(), msgs))
    }

    fn boundary_count(msgs: &[Message]) -> usize {
        msgs.iter()
            .filter(|m| boundary::is_boundary_marker(m))
            .count()
    }

    fn result_text(b: &ContentBlock) -> String {
        match b {
            ContentBlock::ToolResult { content, .. } => {
                content.iter().filter_map(ContentBlock::as_text).collect()
            }
            _ => String::new(),
        }
    }

    fn tool_pair(name: &str, id: &str, body: &str) -> [Message; 2] {
        [
            Message::new(
                Role::Assistant,
                vec![ContentBlock::tool_use(id, name, Some(empty_raw_json()))],
            ),
            Message::new(
                Role::User,
                vec![ContentBlock::tool_result_text(id, body, false)],
            ),
        ]
    }

    fn many_read_pairs(n: usize) -> Vec<Message> {
        (0..n)
            .flat_map(|i| tool_pair("Read", &format!("r{i}"), &"y".repeat(200)))
            .collect()
    }

    fn count_cleared(msgs: &[Message]) -> usize {
        msgs.iter()
            .flat_map(Message::blocks)
            .filter(|b| b.is_tool_result() && result_text(b).contains("cleared"))
            .count()
    }

    #[test]
    fn auto_compact_is_non_destructive() {
        let (s, _) = rec("");
        let mut c = Compactor::new(small_window(), Some(s));
        let msgs: Vec<Message> = (0..8).map(|_| big_msg(Role::User, 4000)).collect();
        let mut out = msgs.clone();
        assert!(auto(&mut c, &mut out, 1234, "auto"));
        assert_eq!(out.len(), msgs.len() + 2);
        assert!(last_boundary_index(&out).is_some());
        let api = boundary::messages_for_api(&out);
        assert!(api[0].text().contains("DIGEST"));
        assert_eq!(api.len(), 1 + 2);
        assert!(estimate_tokens(&out) > estimate_tokens(&api));
    }

    #[test]
    fn handoff_method_selection() {
        struct Case {
            name: &'static str,
            method: Method,
            reply: Reply,
            live: bool,
            reactive: bool,
            ran: bool,
            handoff: bool,
            summarizer_calls: usize,
            writer_calls: usize,
        }
        let case = |name, method, reply, live, reactive| Case {
            name,
            method,
            reply,
            live,
            reactive,
            ran: true,
            handoff: false,
            summarizer_calls: 1,
            writer_calls: 0,
        };
        let cases = [
            Case {
                handoff: true,
                summarizer_calls: 0,
                writer_calls: 1,
                ..case("handoff", Method::Handoff, Reply::Doc, true, false)
            },
            Case {
                writer_calls: 1,
                ..case("failed handoff", Method::Handoff, Reply::Fail, true, false)
            },
            Case {
                writer_calls: 1,
                ..case(
                    "oversized handoff",
                    Method::Handoff,
                    Reply::Huge,
                    true,
                    false,
                )
            },
            Case {
                ran: false,
                summarizer_calls: 0,
                writer_calls: 1,
                ..case(
                    "canceled handoff",
                    Method::Handoff,
                    Reply::Cancel,
                    true,
                    false,
                )
            },
            case("summary method", Method::Summary, Reply::Doc, true, false),
            case("no live request", Method::Handoff, Reply::Doc, false, false),
            case("reactive", Method::Handoff, Reply::Doc, true, true),
        ];
        let live = CompletionRequest {
            system: vec!["SYS".into()],
            ..CompletionRequest::default()
        };
        let original: Vec<Message> = (0..8).map(|_| big_msg(Role::User, 4000)).collect();
        for case in cases {
            let name = case.name;
            let (s, r) = rec("");
            let (h, seen) = writer(case.reply);
            let cfg = Config {
                method: case.method,
                ..small_window()
            };
            let mut c = Compactor::new(cfg, Some(s)).with_handoff(h);
            let out = if case.reactive {
                reactive(&mut c, &original)
            } else {
                let mut msgs = original.clone();
                let live = case.live.then_some(&live);
                block_on(c.auto_compact(&Ctx::background(), &mut msgs, 1234, "auto", live))
                    .then_some(msgs)
            };
            assert_eq!(out.is_some(), case.ran, "{name}");
            assert_eq!(calls(&r), case.summarizer_calls, "{name}");
            assert_eq!(c.failures, 0, "{name}");
            let seen = seen.lock().expect("seen lock");
            assert_eq!(seen.len(), case.writer_calls, "{name}");
            if let Some((seen_live, history)) = seen.first() {
                assert_eq!(seen_live.system, ["SYS"], "{name}");
                assert_eq!(*history, boundary::messages_for_api(&original), "{name}");
            }
            let Some(out) = out else { continue };
            let first = boundary::messages_for_api(&out)[0].text();
            if case.handoff {
                assert!(first.starts_with("Context replaced."), "{name}: {first}");
                assert!(
                    first.contains("<handoff>\n## Goal\nG\n</handoff>"),
                    "{name}: {first}"
                );
            } else {
                assert_eq!(
                    first,
                    format!("{COMPACT_CONTINUATION_PREAMBLE}DIGEST"),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn auto_compact_reinjects_invoked_skills() {
        let (s, _) = rec("");
        let mut c = Compactor::new(small_window(), Some(s));
        let mut msgs = vec![skill_invocation_message(
            "deploy",
            "/skills/deploy",
            "1. build\n2. ship",
        )];
        msgs.extend((0..8).map(|_| big_msg(Role::User, 4000)));
        assert!(auto(&mut c, &mut msgs, 1234, "auto"));
        let api = boundary::messages_for_api(&msgs);
        assert!(api.iter().any(|m| {
            skill_invocation_name(m).as_deref() == Some("deploy") && m.text().contains("1. build")
        }));
    }

    #[test]
    fn reinject_skills_dedupes_and_skips_tail() {
        let msgs = vec![
            skill_invocation_message("x", "", "OLD BODY"),
            skill_invocation_message("x", "", "NEW BODY"),
            big_msg(Role::User, 10),
            skill_invocation_message("y", "", "TAIL BODY"),
        ];
        let got = reinject_skills(&msgs, 3);
        assert_eq!(got.len(), 1);
        assert_eq!(skill_invocation_name(&got[0]).as_deref(), Some("x"));
        assert!(got[0].text().contains("NEW BODY"));
        assert!(!got[0].text().contains("OLD BODY"));
    }

    #[test]
    fn reinject_skills_truncates_to_budget() {
        let huge = "z".repeat(MAX_SKILL_REINJECT_BYTES * 3);
        let msgs = vec![
            skill_invocation_message("big", "", &huge),
            big_msg(Role::User, 10),
        ];
        let got = reinject_skills(&msgs, 1);
        assert_eq!(got.len(), 1);
        assert!(estimate_tokens(&got) <= MAX_SKILL_REINJECT_TOKENS as u64 + 50);
        assert!(got[0].text().contains("truncated"));
    }

    #[test]
    fn reinject_skills_budget_drops_oldest() {
        let mut msgs: Vec<Message> = ('A'..='H')
            .map(|c| skill_invocation_message(&format!("skill{c}"), "", &"x".repeat(24_000)))
            .collect();
        msgs.push(Message::user_text("tail"));
        let got = reinject_skills(&msgs, 8);
        assert!(got.len() >= 2 && got.len() < 8, "kept {}", got.len());
        let names: Vec<String> = got.iter().filter_map(skill_invocation_name).collect();
        assert!(
            names.array_windows().all(|[a, b]| a < b),
            "chronological: {names:?}"
        );
        assert!(!names.contains(&"skillA".to_owned()));
    }

    #[test]
    fn reinject_skills_single_fits() {
        let msgs = vec![
            skill_invocation_message("solo", "/s", "1. do a thing"),
            Message::user_text("tail"),
        ];
        let got = reinject_skills(&msgs, 1);
        assert_eq!(got.len(), 1);
        assert_eq!(skill_invocation_name(&got[0]).as_deref(), Some("solo"));
        assert!(reinject_skills(&[Message::user_text("none")], 1).is_empty());
    }

    #[test]
    fn circuit_breaker_trips() {
        let (s, r) = failing();
        let mut c = Compactor::new(small_window(), Some(s));
        for _ in 0..4 {
            let mut m: Vec<Message> = (0..6).map(|_| big_msg(Role::User, 4000)).collect();
            assert!(!auto(&mut c, &mut m, 1000, "auto"));
        }
        assert!(c.tripped);
        assert_eq!(calls(&r), 3);
    }

    #[test]
    fn micro_compact_clears_in_batches_so_the_prefix_stays_stable() {
        // One more result per turn must not change what is cleared until a full batch is due.
        let counts: Vec<usize> = (0..=MICRO_KEEP_MIN + 2 * MICRO_BATCH)
            .map(micro_cleared_count)
            .collect();
        assert_eq!(counts[MICRO_KEEP_MIN + MICRO_BATCH - 1], 0);
        assert_eq!(counts[MICRO_KEEP_MIN + MICRO_BATCH], MICRO_BATCH);
        assert_eq!(counts[MICRO_KEEP_MIN + 2 * MICRO_BATCH - 1], MICRO_BATCH);
        assert!(
            counts
                .windows(2)
                .all(|w| w[1] == w[0] || w[1] == w[0] + MICRO_BATCH)
        );
    }

    #[test]
    fn micro_compact_keeps_recent_clears_old() {
        let mut msgs: Vec<Message> = (0..MICRO_KEEP_RECENT + 2)
            .flat_map(|i| tool_pair("Read", &format!("r{i}"), &"y".repeat(500)))
            .collect();
        assert!(micro_compact(&Config::default(), &mut msgs, usize::MAX));
        assert!(result_text(&msgs[1].blocks()[0]).contains("cleared"));
        assert!(result_text(&msgs[3].blocks()[0]).contains("cleared"));
        assert_eq!(
            count_cleared(&msgs),
            MICRO_BATCH,
            "old results clear in one batch"
        );
    }

    #[test]
    fn micro_compact_clears_web_search() {
        let mut msgs: Vec<Message> = (0..MICRO_KEEP_RECENT + 1)
            .flat_map(|i| tool_pair("web_search", &format!("w{i}"), "y"))
            .collect();
        assert!(micro_compact(&Config::default(), &mut msgs, usize::MAX));
        assert_eq!(count_cleared(&msgs), MICRO_BATCH);

        let mut ast_msgs: Vec<Message> = (0..MICRO_KEEP_RECENT + 1)
            .flat_map(|i| tool_pair("AstEdit", &format!("a{i}"), "y"))
            .collect();
        assert!(micro_compact(&Config::default(), &mut ast_msgs, usize::MAX));
        assert_eq!(count_cleared(&ast_msgs), MICRO_BATCH);
    }

    #[test]
    fn micro_compact_clears_host_extra_tools_and_prefixes() {
        let cfg = Config {
            extra_compactable_tools: &["traffic_get", "mcp__*"],
            ..Config::default()
        };
        let n = MICRO_KEEP_RECENT + 3;
        let mut msgs: Vec<Message> = (0..n)
            .flat_map(|i| tool_pair("traffic_get", &format!("t{i}"), "y"))
            .collect();
        assert!(micro_compact(&cfg, &mut msgs, usize::MAX));
        assert_eq!(count_cleared(&msgs), micro_cleared_count(n));
        assert!(
            !micro_compact(
                &Config::default(),
                &mut tool_pairs("traffic_get", n),
                usize::MAX
            ),
            "without extras traffic_get is not compactable"
        );
        let mut mcp = tool_pairs("mcp__srv__op", MICRO_KEEP_RECENT + 1);
        assert!(micro_compact(&cfg, &mut mcp, usize::MAX));
        assert_eq!(count_cleared(&mcp), MICRO_BATCH);
    }

    fn tool_pairs(name: &str, n: usize) -> Vec<Message> {
        (0..n)
            .flat_map(|i| tool_pair(name, &format!("{name}{i}"), "y"))
            .collect()
    }

    #[test]
    fn estimate_tokens_charges_images_and_redacted_thinking() {
        let img = ContentBlock::image(serde_json::Value::Null);
        let redacted = ContentBlock::redacted_thinking("a".repeat(400));
        let msg = Message::new(Role::User, vec![img, redacted]);
        assert_eq!(estimate_tokens(&[msg]), 2000 + 100);
    }

    #[test]
    fn micro_compact_skips_non_compactable_tools() {
        let mut msgs = tool_pair("Agent", "a0", &"y".repeat(5000)).to_vec();
        msgs.extend((0..=MICRO_KEEP_RECENT).flat_map(|i| tool_pair("Read", &format!("r{i}"), "y")));
        micro_compact(&Config::default(), &mut msgs, usize::MAX);
        assert!(!result_text(&msgs[1].blocks()[0]).contains("cleared"));
    }

    #[test]
    fn micro_window_edges_and_idempotence() {
        let mut exact = many_read_pairs(MICRO_KEEP_RECENT);
        assert!(!micro_compact(&Config::default(), &mut exact, usize::MAX));
        assert_eq!(count_cleared(&exact), 0);
        for extra in [1, 3, 7] {
            let mut msgs = many_read_pairs(MICRO_KEEP_RECENT + extra);
            assert!(micro_compact(&Config::default(), &mut msgs, usize::MAX));
            assert_eq!(
                count_cleared(&msgs),
                micro_cleared_count(MICRO_KEEP_RECENT + extra)
            );
            let last = msgs.last().expect("non-empty");
            assert!(!result_text(&last.blocks()[0]).contains("cleared"));
        }
        let mut msgs = many_read_pairs(MICRO_KEEP_RECENT + 3);
        assert!(micro_compact(&Config::default(), &mut msgs, usize::MAX));
        let once = msgs.clone();
        assert!(!micro_compact(&Config::default(), &mut msgs, usize::MAX));
        assert_eq!(msgs, once);
        let mut agents: Vec<Message> = (0..10)
            .flat_map(|i| tool_pair("Agent", &format!("a{i}"), "y"))
            .collect();
        assert!(!micro_compact(&Config::default(), &mut agents, usize::MAX));
    }

    #[test]
    fn repeated_tool_ids_only_clear_the_old_exchange() {
        for (boundary, last, expected) in [
            (false, "Read", MICRO_BATCH),
            (true, "Read", 0),
            (false, "Agent", 0),
        ] {
            let mut msgs = Vec::from(tool_pair("Read", "x", "old"));
            if boundary {
                msgs.push(boundary::boundary_message(&BoundaryMeta::default()));
            }
            for id in ["b", "c", "d", "e", "f", "g", "h", "i"] {
                msgs.extend(tool_pair("Read", id, "body"));
            }
            msgs.extend(tool_pair(last, "x", "latest"));
            micro_compact(&Config::default(), &mut msgs, usize::MAX);
            assert_eq!(count_cleared(&msgs), expected);
            assert_eq!(result_text(&msgs.last().unwrap().blocks()[0]), "latest");
        }
    }

    #[test]
    fn canceled_summaries_do_not_trip_and_reset_reopens() {
        let mut c = Compactor::new(
            small_window(),
            Some(summarizer(|_, _| {
                Box::pin(async { Err(noruma_llm::CtxError::Canceled.into()) })
            })),
        );
        let msgs = vec![big_msg(Role::User, 4000); 5];
        for _ in 0..3 {
            assert!(reactive(&mut c, &msgs).is_none());
        }
        assert_eq!(c.failures, 0);
        let (s, r) = failing();
        c.summarize = Some(s);
        for _ in 0..4 {
            assert!(reactive(&mut c, &msgs).is_none());
        }
        assert_eq!(calls(&r), 3);
        c.reset();
        r.lock().unwrap().err = None;
        assert!(reactive(&mut c, &msgs).is_some());
        c.cfg.context_window = 0;
        assert!(reactive(&mut c, &msgs).is_none());
        assert_eq!(pre(&mut c, msgs.clone(), 100000), msgs);
        assert_eq!(calls(&r), 4);
    }

    #[test]
    fn micro_preserves_siblings_and_shared_messages() {
        let mut msgs = vec![
            Message::new(
                Role::Assistant,
                vec![ContentBlock::tool_use("t0", "Read", None)],
            ),
            Message::new(
                Role::User,
                vec![
                    ContentBlock::text("KEEP ME"),
                    ContentBlock::tool_result_text("t0", "z".repeat(500), false),
                ],
            ),
        ];
        msgs.extend(many_read_pairs(MICRO_KEEP_RECENT));
        assert!(micro_compact(&Config::default(), &mut msgs, usize::MAX));
        assert_eq!(msgs[1].blocks()[0].as_text(), Some("KEEP ME"));
        assert!(result_text(&msgs[1].blocks()[1]).contains("cleared"));

        let mut shared = vec![
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::tool_use("a", "Read", None),
                    ContentBlock::tool_use("b", "Grep", None),
                ],
            ),
            Message::new(
                Role::User,
                vec![
                    ContentBlock::tool_result_text("a", "y".repeat(300), false),
                    ContentBlock::tool_result_text("b", "y".repeat(300), false),
                ],
            ),
        ];
        shared.extend(many_read_pairs(MICRO_KEEP_RECENT));
        assert!(micro_compact(&Config::default(), &mut shared, usize::MAX));
        assert!(
            shared[1]
                .blocks()
                .iter()
                .all(|b| result_text(b).contains("cleared"))
        );
        let mut recent = many_read_pairs(MICRO_KEEP_RECENT + 1);
        micro_compact(&Config::default(), &mut recent, usize::MAX);
        assert!(result_text(&recent[1].blocks()[0]).contains("cleared"));
        for i in MICRO_BATCH..=MICRO_KEEP_RECENT {
            assert!(!result_text(&recent[2 * i + 1].blocks()[0]).contains("cleared"));
        }
    }

    #[test]
    fn threshold_math() {
        let c = Compactor::new(cfg(200_000, 8_000, 8), None);
        assert_eq!(c.effective_window(), 192_000);
        assert_eq!(c.buffer(), 13_000);
        assert_eq!(c.auto_threshold(), 179_000);
        let big = Compactor::new(cfg(1_000_000, 32_000, 8), None);
        assert_eq!((big.buffer(), big.reserved_for_summary()), (50_000, 20_000));
        for (mo, want) in [
            (0, 20_000),
            (1, 1),
            (8_000, 8_000),
            (19_999, 19_999),
            (20_000, 20_000),
            (20_001, 20_000),
            (64_000, 20_000),
        ] {
            assert_eq!(
                Compactor::new(cfg(200_000, mo, 8), None).reserved_for_summary(),
                want,
                "mo={mo}"
            );
        }
        for (cw, mo, want) in [
            (200_000, 8_000, 192_000),
            (200_000, 32_000, 180_000),
            (200_000, 0, 180_000),
            (16_000, 1_000, 15_000),
        ] {
            assert_eq!(
                Compactor::new(cfg(cw, mo, 8), None).effective_window(),
                want
            );
        }
        for (cw, want, eff) in [
            (419_999, 13_000, 399_999),
            (420_000, 30_000, 400_000),
            (819_999, 30_000, 799_999),
            (820_000, 50_000, 800_000),
        ] {
            let c = Compactor::new(cfg(cw, 20_000, 8), None);
            assert_eq!((c.effective_window(), c.buffer()), (eff, want));
        }
        let c = Compactor::new(cfg(200_000, 8_000, 8), None);
        assert_eq!(
            (c.auto_threshold(), c.micro_threshold()),
            (179_000, 115_200)
        );
        let small = Compactor::new(cfg(64_000, 8_000, 8), None);
        assert_eq!((small.buffer(), small.auto_threshold()), (7_000, 49_000));
    }

    #[test]
    fn saturating_arithmetic_bounds() {
        let huge = Compactor::new(cfg(u64::MAX, 8_000, 8), None);
        assert_eq!(huge.micro_threshold(), u64::MAX / 10);
        let tiny = Compactor::new(cfg(1_000, 8_000, 8), None);
        assert_eq!(tiny.effective_window(), 0);
        assert_eq!(tiny.auto_threshold(), 0);
    }

    #[test]
    fn count_branches() {
        let c = Compactor::new(Config::default(), None);
        let msgs = vec![Message::user_text("x".repeat(40))];
        assert_eq!(c.count(&msgs, 999), 999);
        assert_eq!(c.count(&msgs, 0), 10 * 4 / 3);
        let msgs = vec![
            Message::user_text("a".repeat(4000)),
            boundary::boundary_message(&BoundaryMeta::default()),
            Message::user_text("bbbb"),
        ];
        assert_eq!(c.count(&msgs, 0), 1);
    }

    #[test]
    fn estimate_tokens_per_block() {
        let msgs = vec![
            Message::user_text("aaaa"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::thinking("bbbbbbbb", ""),
                    ContentBlock::tool_use("", "Read", Some(raw_json_or_empty(r#"{"k":123}"#))),
                ],
            ),
            Message::new(
                Role::User,
                vec![ContentBlock::tool_result_text("x", "cccc", false)],
            ),
        ];
        assert_eq!(estimate_tokens(&msgs), 7);
        assert_eq!(estimate_tokens(&[]), 0);
        assert_eq!(estimate_tokens(&[Message::default()]), 0);
    }

    #[test]
    fn is_overflow_strings() {
        for (msg, want) in [
            ("", false),
            ("anthropic: status 400: prompt is too long", true),
            ("context length exceeded", true),
            ("maximum context window reached", true),
            ("error: context_length_exceeded", true),
            ("anthropic: status 413", true),
            (
                "The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).",
                true,
            ),
            ("gemini: status 400: input token count exceeds limit", true),
            ("network timeout", false),
            ("tool name too long", false),
            ("context_window_exceeded", true),
            ("input exceeds the context window of 50000 tokens", true),
            ("rate limited", false),
            ("MAXIMUM CONTEXT", true),
            (
                "the request exceeds the available context size, try increasing it",
                true,
            ),
            ("error type exceed_context_size_error", true),
            (
                "input length and `max_tokens` exceed context limit: 188240 + 21333 > 200000",
                true,
            ),
            ("too many tokens per minute, retry later", false),
        ] {
            assert_eq!(is_overflow(&LlmError::message(msg)), want, "{msg}");
        }
        let c = Compactor::new(Config::default(), None);
        assert!(c.is_overflow(&CompactionError::Message("prompt is too long".into())));
        assert!(!c.is_overflow(&CompactionError::Message("boom".into())));
    }

    #[test]
    fn defaults_and_config_serde() {
        let (s, _) = rec("D");
        let mut c = Compactor::new(Config::default(), Some(s));
        assert_eq!(
            (c.effective_window(), c.auto_threshold()),
            (192_000, 179_000)
        );
        let mut msgs: Vec<Message> = (0..10).map(|_| big_msg(Role::User, 1000)).collect();
        assert!(auto(&mut c, &mut msgs, 100, "auto"));
        let i = last_boundary_index(&msgs).expect("a boundary");
        assert_eq!(
            parse_boundary_meta(&msgs[i]).map(|m| m.messages_summarized),
            Some(2)
        );

        assert_eq!(
            serde_json::from_str::<Config>("{}").unwrap(),
            Config::default()
        );
        assert_eq!(
            serde_json::from_str::<Config>(
                r#"{"context_window":128000,"max_output_tokens":4096,"keep_recent":4}"#
            )
            .unwrap(),
            cfg(128_000, 4_096, 4)
        );
        assert_eq!(
            serde_json::from_str::<Config>(
                r#"{"ContextWindow":128000,"MaxOutputTokens":4096,"KeepRecent":4}"#
            )
            .unwrap(),
            cfg(128_000, 4_096, 4)
        );
        let serialized = serde_json::to_string(&cfg(64_000, 4_000, 6)).unwrap();
        assert_eq!(
            serialized,
            r#"{"context_window":64000,"max_output_tokens":4000,"keep_recent":6,"method":"handoff"}"#
        );
        assert_eq!(
            serde_json::from_str::<Config>(r#"{"method":"summary"}"#)
                .unwrap()
                .method,
            Method::Summary
        );
    }

    #[test]
    fn auto_compact_gating() {
        let three = || {
            (0..3)
                .map(|_| big_msg(Role::User, 4000))
                .collect::<Vec<_>>()
        };
        let mut c = Compactor::new(small_window(), None);
        assert!(!auto(&mut c, &mut three(), 100, "auto"));
        let (s, r) = rec("");
        let mut c = Compactor::new(small_window(), Some(s));
        c.tripped = true;
        assert!(!auto(&mut c, &mut three(), 100, "auto"));
        let (s, r2) = rec("");
        let mut c = Compactor::new(small_window(), Some(s));
        let mut two = vec![big_msg(Role::User, 4000), big_msg(Role::User, 4000)];
        assert!(!auto(&mut c, &mut two, 100, "auto"));
        assert_eq!((calls(&r), calls(&r2)), (0, 0));
    }

    #[test]
    fn auto_compact_failure_then_success_resets() {
        let (s, r) = failing();
        let mut c = Compactor::new(small_window(), Some(s));
        let six = || {
            (0..6)
                .map(|_| big_msg(Role::User, 4000))
                .collect::<Vec<_>>()
        };
        auto(&mut c, &mut six(), 100, "auto");
        auto(&mut c, &mut six(), 100, "auto");
        assert_eq!((c.failures, c.tripped), (2, false));
        r.lock().expect("rec lock").err = None;
        assert!(auto(&mut c, &mut six(), 100, "auto"));
        assert_eq!(c.failures, 0);
    }

    #[test]
    fn auto_compact_boundary_meta_and_repeats() {
        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(200_000, 8_000, 2), Some(s));
        let mut msgs: Vec<Message> = (0..6).map(|_| big_msg(Role::User, 4000)).collect();
        assert!(auto(&mut c, &mut msgs, 4242, "reactive"));
        let i = last_boundary_index(&msgs).expect("a boundary");
        let meta = parse_boundary_meta(&msgs[i]).expect("boundary meta");
        assert_eq!(
            (
                meta.trigger.as_str(),
                meta.pre_tokens,
                meta.messages_summarized
            ),
            ("reactive", 4242, 4)
        );
        assert_eq!(r.lock().expect("rec lock").last.len(), 4);

        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(200_000, 8_000, 2), Some(s));
        let mut msgs = vec![Message::user_text("FIRST_UNIQUE")];
        msgs.extend((0..6).map(|_| big_msg(Role::User, 4000)));
        assert!(auto(&mut c, &mut msgs, 100, "auto"));
        msgs.extend((0..3).map(|_| big_msg(Role::User, 4000)));
        assert!(auto(&mut c, &mut msgs, 200, "auto"));
        assert_eq!(boundary_count(&msgs), 2);
        let g = r.lock().expect("rec lock");
        assert_eq!(g.calls, 2);
        assert!(g.last.iter().all(|m| !m.text().contains("FIRST_UNIQUE")));
    }

    #[test]
    fn pre_orchestration_matrix() {
        let (s, r) = rec("");
        let mut c = Compactor::new(
            Config {
                context_window: 0,
                ..Config::default()
            },
            Some(s),
        );
        assert_eq!(
            pre(&mut c, vec![big_msg(Role::User, 4000)], 999_999).len(),
            1
        );
        assert_eq!(calls(&r), 0);

        let (s, r) = rec("");
        let mut c = Compactor::new(Config::default(), Some(s));
        let out = pre(&mut c, many_read_pairs(MICRO_KEEP_RECENT + 5), 1);
        assert_eq!(
            (boundary_count(&out), count_cleared(&out), calls(&r)),
            (0, 0, 0)
        );

        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(200_000, 8_000, 2), Some(s));
        let small: Vec<Message> = (0..10).map(|_| Message::user_text("small")).collect();
        let out = pre(&mut c, small.clone(), 200_000);
        assert_eq!((boundary_count(&out), calls(&r)), (0, 1));
        assert_eq!(out, small);

        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(100_000, 4_000, 2), Some(s));
        let out = pre(&mut c, many_read_pairs(MICRO_KEEP_RECENT + 1), 60_000);
        assert_eq!((calls(&r), boundary_count(&out)), (0, 0));
        assert!(
            c.view(&out).is_none(),
            "clearing these saves next to nothing"
        );
        let out = pre(&mut c, dense_history(), 80_000);
        assert_eq!(
            (
                calls(&r),
                boundary_count(&out),
                count_cleared(&out),
                count_cleared(&c.view(&out).unwrap())
            ),
            (0, 0, 0, MICRO_BATCH)
        );

        let mut c = Compactor::new(cfg(200_000, 8_000, 2), None);
        assert_eq!(boundary_count(&pre(&mut c, small, 200_000)), 0);
    }

    /// Runs `turns` requests of a provider that counts twice the tokens [`estimate_tokens`] does,
    /// each followed by a short exchange, and returns what every request sent.
    fn dense_requests(
        c: &mut Compactor,
        msgs: &mut Vec<Message>,
        turns: usize,
    ) -> Vec<Vec<Message>> {
        let mut measured = 0;
        (0..turns)
            .map(|turn| {
                *msgs = pre(c, mem::take(msgs), measured);
                let sent = c
                    .view(msgs)
                    .unwrap_or_else(|| boundary::messages_for_api(msgs));
                measured = estimate_tokens(&sent) * 2;
                msgs.push(Message::assistant_text(format!("turn {turn}")));
                msgs.push(Message::user_text("go on"));
                sent
            })
            .collect()
    }

    /// 16 results whose estimate (106k tokens) is under MicroCompact's threshold (115k) while a
    /// [`dense_requests`] provider measures 160k.
    fn dense_history() -> Vec<Message> {
        (0..16)
            .flat_map(|i| tool_pair("Read", &format!("r{i}"), &"y".repeat(20_000)))
            .collect()
    }

    #[test]
    fn cleared_results_stay_cleared_when_the_estimate_is_under_the_threshold() {
        let mut c = Compactor::new(cfg(200_000, 8_000, 8), None);
        let sent = dense_requests(&mut c, &mut dense_history(), 6);
        let cleared: Vec<usize> = sent.iter().map(|m| count_cleared(m)).collect();
        assert_eq!(cleared, [0, 8, 8, 8, 8, 8]);
        for w in sent[1..].windows(2) {
            assert!(w[1].starts_with(&w[0]), "the request prefix changed");
        }
    }

    #[test]
    fn more_results_are_cleared_only_once_the_view_outgrows_the_threshold() {
        let mut c = Compactor::new(cfg(200_000, 8_000, 8), None);
        let mut msgs = dense_history();
        assert_eq!(pre(&mut c, msgs.clone(), 160_000), msgs);
        // A second batch is old enough, but the cleared view fits.
        msgs.extend((16..18).flat_map(|i| tool_pair("Read", &format!("r{i}"), "small")));
        msgs = pre(&mut c, msgs, 100_000);
        assert_eq!(count_cleared(&c.view(&msgs).unwrap()), MICRO_BATCH);
        msgs = pre(&mut c, msgs, 120_000);
        assert_eq!(count_cleared(&c.view(&msgs).unwrap()), 2 * MICRO_BATCH);
        c.reset();
        assert!(c.view(&msgs).is_none());
    }

    #[test]
    fn a_compaction_ends_the_cleared_view() {
        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(200_000, 8_000, 8), Some(s));
        let mut msgs = dense_history();
        dense_requests(&mut c, &mut msgs, 2);
        assert!(c.view(&msgs).is_some());
        // The cleared view itself reaches the AutoCompact threshold.
        let out = pre(&mut c, msgs.clone(), 180_000);
        assert_eq!((boundary_count(&out), calls(&r)), (1, 1));
        assert!(c.view(&out).is_none(), "the kept tail is sent in full");

        let mut c = Compactor::new(cfg(200_000, 8_000, 8), Some(rec("").0));
        pre(&mut c, msgs.clone(), 160_000);
        assert!(c.view(&msgs).is_some());
        let out = reactive(&mut c, &msgs).expect("compaction shrank history");
        assert!(c.view(&out).is_none(), "the kept tail is sent in full");
    }

    #[test]
    fn a_tail_that_does_not_fit_keeps_its_old_results_cleared() {
        let mut msgs = vec![big_msg(Role::User, 300_000)];
        msgs.extend(parallel_reads(60_000));
        let mut c = Compactor::new(cfg(200_000, 8_000, 2), Some(rec("").0));
        let out = pre(&mut c, msgs, 0);
        assert_eq!(boundary_count(&out), 1);
        assert_eq!(count_cleared(&c.view(&out).unwrap()), MICRO_BATCH);
    }

    /// The messages of each summarized history, and how many of them are kept.
    type Seen = Arc<Mutex<Vec<(Vec<Message>, usize)>>>;

    /// A summarizer that keeps what it was given.
    fn seen() -> (Summarizer, Seen) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&log);
        let s = summarizer(move |_, h| {
            seen.lock().unwrap().push((h.messages().to_vec(), h.kept()));
            Box::pin(async { Ok("DIGEST".to_owned()) })
        });
        (s, log)
    }

    #[test]
    fn the_summarizer_gets_the_conversation_as_it_was_last_sent() {
        let (s, log) = seen();
        let mut c = Compactor::new(cfg(200_000, 8_000, 8), Some(s));
        let mut msgs = dense_history();
        let sent = dense_requests(&mut c, &mut msgs, 2).pop().unwrap();
        assert_eq!(count_cleared(&sent), MICRO_BATCH);
        // Clearing another batch would not be enough, and would change what the provider has cached.
        msgs.extend((16..20).flat_map(|i| tool_pair("Read", &format!("r{i}"), "small")));
        let out = pre(&mut c, msgs, 240_000);
        assert_eq!(boundary_count(&out), 1);
        let (messages, kept) = log.lock().unwrap().pop().unwrap();
        assert!(messages.starts_with(&sent));
        assert_eq!(kept, 8);
        let api = boundary::messages_for_api(&out);
        assert!(api.ends_with(&messages[messages.len() - kept..]));
    }

    #[test]
    fn an_overflowed_request_is_summarized_without_its_tail() {
        let (s, log) = seen();
        let mut c = Compactor::new(small_window(), Some(s));
        let msgs: Vec<Message> = (0..8).map(|_| big_msg(Role::User, 4000)).collect();
        assert!(reactive(&mut c, &msgs).is_some());
        assert_eq!(log.lock().unwrap()[0], (msgs[..6].to_vec(), 0));
    }

    #[test]
    fn a_summary_that_frees_little_is_not_asked_for() {
        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(200_000, 8_000, 2), Some(s));
        // The system prompt and tools take most of the window.
        let msgs = vec![big_msg(Role::User, 4_000); 6];
        assert_eq!(pre(&mut c, msgs.clone(), 185_000), msgs);
        assert_eq!(calls(&r), 0);
    }

    #[test]
    fn a_compaction_that_leaves_the_request_too_long_is_repeated_when_the_window_is_full() {
        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(64_000, 8_000, 8), Some(s));
        let mut msgs = vec![big_msg(Role::User, 4_000); 20];
        // The fixed part alone is over the threshold (49k) and leaves 4k of the window.
        let overhead = 52_000;
        let mut summarized = Vec::new();
        for _ in 0..10 {
            msgs = prepare(&mut c, msgs, 0, overhead);
            summarized.push(calls(&r));
            msgs.push(big_msg(Role::User, 2_000));
        }
        assert_eq!(summarized, [1, 1, 1, 1, 2, 2, 2, 2, 2, 3]);
    }

    fn prepare(
        c: &mut Compactor,
        msgs: Vec<Message>,
        measured: u64,
        overhead: u64,
    ) -> Vec<Message> {
        block_on(c.prepare(&Ctx::background(), msgs, measured, overhead, None))
    }

    #[test]
    fn a_compaction_leaving_much_is_repeated_before_the_window_is_full() {
        let (s, r) = rec("");
        // 56k tokens are usable, the threshold is 49k, and the fixed part takes 25k.
        let mut c = Compactor::new(cfg(64_000, 8_000, 8), Some(s));
        let mut msgs = vec![big_msg(Role::User, 60_000), big_msg(Role::User, 76_000)];
        msgs = prepare(&mut c, msgs, 0, 25_000);
        assert_eq!(calls(&r), 1);
        msgs.push(big_msg(Role::User, 9_000));
        msgs = prepare(&mut c, msgs, 53_000, 25_000);
        assert_eq!(calls(&r), 1, "too little to gain yet");
        msgs.push(big_msg(Role::User, 9_000));
        prepare(&mut c, msgs, 57_000, 25_000);
        assert_eq!(calls(&r), 2);
    }

    #[test]
    fn an_overestimated_rest_does_not_put_off_the_next_compaction() {
        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(200_000, 8_000, 2), Some(s));
        // The estimate of what every request carries is twice what the provider counts.
        let overhead = 190_000;
        let mut msgs = vec![big_msg(Role::User, 30_000); 10];
        msgs = prepare(&mut c, msgs, 185_000, overhead);
        assert_eq!(calls(&r), 1);
        // A turn without usage does not settle it, the first measured one does.
        msgs = prepare(&mut c, msgs, 0, 0);
        msgs = prepare(&mut c, msgs, 80_000, overhead);
        msgs.extend(vec![big_msg(Role::User, 30_000); 10]);
        prepare(&mut c, msgs, 180_000, overhead);
        assert_eq!(calls(&r), 2);
    }

    /// A call round with 12 parallel results of `size` bytes, which no compaction splits.
    fn parallel_reads(size: usize) -> [Message; 2] {
        let ids: Vec<String> = (0..12).map(|i| format!("p{i}")).collect();
        let calls = ids
            .iter()
            .map(|id| ContentBlock::tool_use(id, "Read", None));
        let results = ids
            .iter()
            .map(|id| ContentBlock::tool_result_text(id, "z".repeat(size), false));
        [
            Message::new(Role::Assistant, calls.collect()),
            Message::new(Role::User, results.collect()),
        ]
    }

    #[test]
    fn results_cleared_in_the_kept_tail_count_as_gone() {
        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(64_000, 8_000, 8), Some(s));
        let mut msgs = vec![big_msg(Role::User, 90_000)];
        msgs.extend(parallel_reads(10_000));
        // In full the kept results leave it over the threshold (49k); cleared they do not.
        msgs = prepare(&mut c, msgs, 0, 12_000);
        assert_eq!(calls(&r), 1);
        assert_eq!(count_cleared(&c.view(&msgs).unwrap()), MICRO_BATCH);
        msgs.push(big_msg(Role::User, 30_000));
        prepare(&mut c, msgs, 51_000, 12_000);
        assert_eq!(calls(&r), 2);
    }

    #[test]
    fn failed_summaries_lose_nothing_and_are_spaced_out_until_the_breaker_trips() {
        let msgs = vec![big_msg(Role::User, 12_000); 40];
        for reply in [Err("boom"), Ok("  ".to_owned()), Ok("z".repeat(1_000_000))] {
            let (s, r) = rec(reply.as_deref().unwrap_or_default());
            r.lock().unwrap().err = reply.err().map(str::to_owned);
            let mut c = Compactor::new(cfg(200_000, 8_000, 8), Some(s));
            // One attempt at the threshold, then one per third of the room left above it.
            for (measured, want) in [
                (179_000, 1),
                (179_500, 1),
                (183_000, 1),
                (183_400, 2),
                (187_000, 2),
                (188_000, 3),
                (199_000, 3),
            ] {
                assert_eq!(pre(&mut c, msgs.clone(), measured), msgs);
                assert_eq!(calls(&r), want, "at {measured}");
            }
        }
    }

    #[test]
    fn when_the_summary_fails_old_results_are_cleared_instead() {
        let (s, _) = failing();
        let mut c = Compactor::new(cfg(200_000, 8_000, 8), Some(s));
        // Clearing alone does not get this one under the threshold.
        let mut msgs = vec![big_msg(Role::User, 400_000)];
        msgs.extend(dense_history());
        assert_eq!(pre(&mut c, msgs.clone(), 240_000), msgs);
        assert_eq!(count_cleared(&c.view(&msgs).unwrap()), MICRO_BATCH);
    }

    #[test]
    fn a_canceled_compaction_is_done_on_the_next_request() {
        let calls = Arc::new(Mutex::new(0));
        let n = Arc::clone(&calls);
        let mut c = Compactor::new(
            cfg(200_000, 8_000, 8),
            Some(summarizer(move |_, _| {
                *n.lock().unwrap() += 1;
                let first = *n.lock().unwrap() == 1;
                Box::pin(async move {
                    if first {
                        Err(noruma_llm::CtxError::Canceled.into())
                    } else {
                        Ok("DIGEST".to_owned())
                    }
                })
            })),
        );
        let msgs = vec![big_msg(Role::User, 12_000); 40];
        assert_eq!(pre(&mut c, msgs.clone(), 180_000), msgs);
        assert_eq!((c.failures, c.retry_at), (0, 0));
        assert_eq!(boundary_count(&pre(&mut c, msgs, 180_000)), 1);
    }

    #[test]
    fn overflows_right_after_a_compaction_shrink_the_tail_and_end() {
        let (s, r) = rec("short");
        let mut c = Compactor::new(cfg(200_000, 8_000, 8), Some(s));
        let mut msgs = vec![big_msg(Role::User, 200_000)];
        msgs.extend((0..6).flat_map(|i| tool_pair("Agent", &format!("a{i}"), &"y".repeat(50_000))));
        msgs = pre(&mut c, msgs, 180_000);
        assert_eq!(boundary_count(&msgs), 1);
        let mut size = estimate_tokens(&boundary::api_view(&msgs));
        while let Some(out) = reactive(&mut c, &msgs) {
            let api = boundary::messages_for_api(&out);
            assert!(estimate_tokens(&api) < size);
            assert!(boundary::tool_blocks_paired(&api));
            assert_eq!(api.last(), msgs.last(), "the newest result is kept");
            size = estimate_tokens(&api);
            msgs = out;
        }
        assert_eq!(boundary_count(&msgs), 3, "8, then 4 and 2 messages kept");
        assert_eq!(calls(&r), 3, "no summary of the summary");
    }

    #[test]
    fn no_kept_tail_splits_a_call_from_its_result() {
        let mut history = vec![big_msg(Role::User, 4_000)];
        for i in 0..6 {
            let (a, b) = (format!("a{i}"), format!("b{i}"));
            history.push(Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::tool_use(a.as_str(), "Read", None),
                    ContentBlock::tool_use(b.as_str(), "Agent", None),
                ],
            ));
            history.push(Message::new(
                Role::User,
                vec![
                    ContentBlock::tool_result_text(a, "y".repeat(2_000), false),
                    ContentBlock::tool_result_text(b, "z".repeat(2_000), false),
                ],
            ));
            history.push(Message::user_text("reminder"));
        }
        for keep_recent in 1..history.len() {
            let (s, log) = seen();
            let mut c = Compactor::new(cfg(200_000, 8_000, keep_recent), Some(s));
            let mut msgs = history.clone();
            assert!(auto(&mut c, &mut msgs, 0, "auto"), "keep {keep_recent}");
            let (messages, kept) = log.lock().unwrap().pop().unwrap();
            assert_eq!(messages, history);
            let (head, tail) = messages.split_at(messages.len() - kept);
            assert!(boundary::tool_blocks_paired(head), "keep {keep_recent}");
            assert!(boundary::tool_blocks_paired(tail), "keep {keep_recent}");
            assert!(boundary::messages_for_api(&msgs).ends_with(tail));
        }
    }

    #[test]
    fn keep_result_with_call() {
        let mut msgs = vec![big_msg(Role::User, 40000)];
        msgs.extend(tool_pair("Read", "X", "unique"));
        msgs[1]
            .content
            .push(ContentBlock::tool_use("Y", "Read", None));
        msgs.insert(2, Message::user_text("note"));
        msgs.insert(3, tool_pair("Read", "Y", "second")[1].clone());
        for preflight in [true, false] {
            let (s, record) = rec("short");
            let mut c = Compactor::new(cfg(10000, 1000, 1), Some(s));
            let out = if preflight {
                pre(&mut c, msgs.clone(), 20000)
            } else {
                reactive(&mut c, &msgs).unwrap()
            };
            assert_eq!(boundary_count(&out), 1);
            assert_eq!(record.lock().unwrap().last.len(), 1);
            let api = boundary::messages_for_api(&out);
            assert!(
                api.iter()
                    .flat_map(Message::blocks)
                    .any(|b| result_text(b) == "unique")
            );
        }
    }
    #[test]
    fn reactive_edges() {
        let three = || {
            (0..3)
                .map(|_| big_msg(Role::User, 4000))
                .collect::<Vec<_>>()
        };
        let (s, _) = rec("");
        let mut c = Compactor::new(small_window(), Some(s));
        c.tripped = true;
        assert!(reactive(&mut c, &three()).is_none());

        let (s, _) = rec(&"z".repeat(200_000));
        let mut c = Compactor::new(cfg(200_000, 8_000, 2), Some(s));
        let small: Vec<Message> = (0..6).map(|_| big_msg(Role::User, 400)).collect();
        assert!(reactive(&mut c, &small).is_none());

        let (s, _) = rec("");
        let mut c = Compactor::new(small_window(), Some(s));
        let eight: Vec<Message> = (0..8).map(|_| big_msg(Role::User, 4000)).collect();
        let out = reactive(&mut c, &eight).expect("compaction shrank history");
        assert_eq!(out.len(), 10);
        assert!(
            boundary::messages_for_api(&out)[0]
                .text()
                .starts_with("This session is being continued")
        );

        let mut c = Compactor::new(small_window(), None);
        assert!(reactive(&mut c, &three()).is_none());
    }

    #[test]
    fn repeated_compaction_over_growing_conversation() {
        let (s, r) = rec("SUMMARY");
        let mut c = Compactor::new(cfg(200_000, 8_000, 2), Some(s));
        let mut msgs = Vec::new();
        for cycle in 0..6 {
            msgs.extend(
                (0..5).map(|j| Message::user_text(format!("turn-{cycle}-{j}{}", "x".repeat(500)))),
            );
            msgs = pre(&mut c, msgs, 200_000);
            assert_eq!(boundary_count(&msgs), cycle + 1);
            assert!(boundary::messages_for_api(&msgs).len() <= 8);
        }
        assert_eq!(calls(&r), 6);
        assert!(
            boundary::messages_for_api(&msgs)[0]
                .text()
                .contains("SUMMARY")
        );

        let (s, _) = rec("S");
        let mut c = Compactor::new(cfg(200_000, 8_000, 2), Some(s));
        let mut msgs = Vec::new();
        let mut prev = 0;
        for cycle in 0..4 {
            msgs.extend(
                (0..4).map(|j| Message::user_text(format!("c{cycle}-{j}{}", "x".repeat(200_000)))),
            );
            msgs = pre(&mut c, msgs, 0);
            let got = boundary_count(&msgs);
            assert!(got > prev, "cycle {cycle}");
            prev = got;
            assert!(c.count(&msgs, 0) < c.auto_threshold());
        }
    }

    #[test]
    fn auto_compact_reinjects_ttsr_rules_across_cycles_and_skips_tail() {
        use noruma_llm::ttsrmsg::{
            TtsrBlockSpec, ttsr_interrupt_message, ttsr_rule_names, ttsr_tool_reminder_message,
        };

        let (s, _) = rec("DIGEST");
        let mut c = Compactor::new(small_window(), Some(s));
        let mut msgs = vec![
            ttsr_interrupt_message(&[
                TtsrBlockSpec {
                    name: "no-leak",
                    path: ".omp/rules/no-leak.md",
                    content: "OLD BODY",
                    source: "tool",
                    tool_name: "Edit",
                    excerpt: "Box::leak",
                    is_builtin: false,
                },
                TtsrBlockSpec {
                    name: "typed-retries",
                    path: ".omp/rules/typed-retries.md",
                    content: "Avoid as any.",
                    source: "tool",
                    tool_name: "Edit",
                    excerpt: "as any",
                    is_builtin: false,
                },
            ]),
            ttsr_tool_reminder_message(&[TtsrBlockSpec {
                name: "no-leak",
                path: ".omp/rules/no-leak.md",
                content: "NEW BODY",
                ..Default::default()
            }]),
        ];
        msgs.extend((0..6).map(|_| big_msg(Role::User, 4000)));
        // Put a third rule in the preserved tail (`keep_recent = 2`): must not be duplicated.
        msgs.push(ttsr_tool_reminder_message(&[TtsrBlockSpec {
            name: "tail-rule",
            content: "Stay in tail.",
            ..Default::default()
        }]));
        msgs.push(big_msg(Role::User, 100));

        assert!(auto(&mut c, &mut msgs, 1234, "auto"));
        let idx = last_boundary_index(&msgs).unwrap();
        let meta = parse_boundary_meta(&msgs[idx]).expect("boundary meta");
        assert_eq!(meta.active_rules, vec!["typed-retries", "no-leak"]);

        let api = boundary::messages_for_api(&msgs);
        let reinjected_names: Vec<String> = api.iter().flat_map(ttsr_rule_names).collect();
        assert_eq!(
            reinjected_names,
            vec!["typed-retries", "no-leak", "tail-rule"]
        );
        let no_leak_msg = api
            .iter()
            .find(|m| ttsr_rule_names(m) == vec!["no-leak"])
            .unwrap();
        assert!(no_leak_msg.text().contains("NEW BODY"));
        assert!(!no_leak_msg.text().contains("OLD BODY"));

        // Second compaction cycle must still preserve the rules.
        msgs.extend((0..6).map(|_| big_msg(Role::User, 4000)));
        assert!(auto(&mut c, &mut msgs, 2345, "auto"));
        let api2 = boundary::messages_for_api(&msgs);
        let names2: Vec<String> = api2.iter().flat_map(ttsr_rule_names).collect();
        assert_eq!(names2, vec!["typed-retries", "no-leak", "tail-rule"]);
    }

    #[test]
    fn reinject_ttsr_rules_respects_per_rule_and_total_budgets() {
        use noruma_llm::ttsrmsg::{TtsrBlockSpec, ttsr_interrupt_message, ttsr_rule_names};

        let huge = "z".repeat(MAX_RULE_REINJECT_BYTES * 3);
        let msgs = vec![
            ttsr_interrupt_message(&[TtsrBlockSpec {
                name: "big-rule",
                content: &huge,
                ..Default::default()
            }]),
            Message::user_text("tail"),
        ];
        let got = reinject_ttsr_rules(&msgs, 1);
        assert_eq!(got.len(), 1);
        assert!(estimate_tokens(&got) <= MAX_RULE_REINJECT_TOKENS as u64 + 50);
        assert!(got[0].text().contains("truncated"));

        let mut many: Vec<Message> = ('A'..='H')
            .map(|ch| {
                ttsr_interrupt_message(&[TtsrBlockSpec {
                    name: &format!("rule{ch}"),
                    content: &"x".repeat(9000),
                    ..Default::default()
                }])
            })
            .collect();
        many.push(Message::user_text("tail"));
        let kept = reinject_ttsr_rules(&many, 8);
        assert!(kept.len() >= 2 && kept.len() < 8, "kept {}", kept.len());
        let names: Vec<String> = kept.iter().flat_map(ttsr_rule_names).collect();
        assert!(
            names.array_windows().all(|[a, b]| a < b),
            "chronological: {names:?}"
        );
        assert!(!names.contains(&"ruleA".to_owned()));
    }

    #[test]
    fn reject_growth_from_reinjected_memory() {
        let (sum, _) = rec("digest");
        let mut c = Compactor::new(small_window(), Some(sum)).with_pre_compaction_context(
            Arc::new(|_, _| Box::pin(async { Some("m".repeat(60_000)) })),
        );
        let msgs = vec![
            big_msg(Role::User, 1000),
            big_msg(Role::User, 50000),
            big_msg(Role::User, 1000),
        ];
        assert_eq!(pre(&mut c, msgs.clone(), 0), msgs);
        assert!(reactive(&mut c, &msgs).is_none());
    }

    #[test]
    fn auto_compact_injects_pre_compaction_memory_context() {
        let (sum, _) = rec("compact summary");
        let mut c = Compactor::new(small_window(), Some(sum)).with_pre_compaction_context(
            Arc::new(|_ctx, _msgs| Box::pin(async { Some("- remember: use WAL mode".to_owned()) })),
        );
        let mut msgs: Vec<Message> = (0..6).map(|_| big_msg(Role::User, 4000)).collect();
        assert!(auto(&mut c, &mut msgs, 5000, "auto"));
        let api = boundary::messages_for_api(&msgs);
        assert!(
            api.iter().any(|m| {
                let t = m.text();
                t.contains("<pre-compaction-memories>") && t.contains("use WAL mode")
            }),
            "expected pre-compaction memory context in post-boundary API view"
        );
    }
}
