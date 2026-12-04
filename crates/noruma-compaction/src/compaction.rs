//! Port of `compaction/compaction.go`: the [`Compactor`] keeps a conversation within a model's
//! context window with three mechanisms aligned with claude-code:
//!
//! - MicroCompact clears the bodies of stale compactable tool results (all but the most recent
//!   five), non-destructively: a cleared result can be read again.
//! - AutoCompact summarizes the working head behind a compact boundary at the token threshold
//!   (or predictively). The full history stays in the array; only messages after the last
//!   boundary reach the model (`llm::boundary::messages_for_api`).
//! - Reactive forces one AutoCompact after a prompt-too-long error.
//!
//! Go `int` arithmetic wraps, so the threshold math uses `wrapping_*` on `i64`.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::error::Error as StdError;
use std::slice;
use std::sync::Arc;

use futures::future::BoxFuture;
use noruma_llm::boundary::{self, BoundaryMeta};
use noruma_llm::context::{Ctx, Error};
use noruma_llm::skillmsg;
use noruma_llm::ttsrmsg;
use noruma_llm::types::{
    BLOCK_IMAGE, BLOCK_REDACTED_THINKING, BLOCK_TEXT, BLOCK_THINKING, BLOCK_TOOL_RESULT,
    BLOCK_TOOL_USE, ContentBlock, Message, ROLE_USER, text_block,
};
use serde::Deserialize;

/// Condenses messages into a digest.
pub type Summarizer = Arc<
    dyn for<'a> Fn(&'a Ctx, &'a [Message]) -> BoxFuture<'a, Result<String, Error>> + Send + Sync,
>;

/// Supplies optional long-term memory context to preserve across a compaction boundary.
pub type PreCompactionContextFn =
    Arc<dyn for<'a> Fn(&'a Ctx, &'a [Message]) -> BoxFuture<'a, Option<String>> + Send + Sync>;

/// Wraps a closure as a [`Summarizer`].
pub fn new_summarizer<F>(f: F) -> Summarizer
where
    F: for<'a> Fn(&'a Ctx, &'a [Message]) -> BoxFuture<'a, Result<String, Error>>
        + Send
        + Sync
        + 'static,
{
    Arc::new(f)
}

/// Tunes the compactor (`compaction.Config`); [`Compactor::new`] fills zero fields with the
/// defaults. Decodes from Go's tagless JSON (field names as keys).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default, rename = "Config", rename_all = "PascalCase")]
pub struct Config {
    /// The model's total context window in tokens (default 200000).
    pub context_window: i64,
    /// The model's max output; the summary reservation is min(this, 20000) (default 8000).
    pub max_output_tokens: i64,
    /// Recent messages AutoCompact keeps as the un-summarized tail (default 8).
    pub keep_recent: i64,
}

impl Config {
    /// `Config.defaults`.
    fn defaults(&mut self) {
        if self.context_window == 0 {
            self.context_window = 200_000;
        }
        if self.max_output_tokens == 0 {
            self.max_output_tokens = 8000;
        }
        if self.keep_recent == 0 {
            self.keep_recent = 8;
        }
    }
}

/// `compactableTools`: tools whose results MicroCompact may clear (claude-code
/// COMPACTABLE_TOOLS; LS, MultiEdit and NotebookEdit are deliberately absent).
const COMPACTABLE_TOOLS: [&str; 13] = [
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
];
/// Estimated char budget per image block (~2000 tokens at 4 chars/token).
const IMAGE_ESTIMATED_CHARS: usize = 8000;
/// `microClearedMessage` (claude-code TIME_BASED_MC_CLEARED_MESSAGE).
const MICRO_CLEARED_MESSAGE: &str = "[Old tool result content cleared]";
/// `microKeepRecent`: compactable results MicroCompact keeps.
const MICRO_KEEP_RECENT: usize = 5;
/// `toolResultGrowthGuess` (claude-code TOOL_RESULT_GROWTH_ESTIMATE).
const TOOL_RESULT_GROWTH_GUESS: i64 = 15_000;
/// `maxAutoCompactFails`: consecutive summarizer failures that trip the breaker.
const MAX_AUTO_COMPACT_FAILS: i64 = 3;
/// `compactContinuationPreamble` (claude-code getCompactUserSummaryMessage).
const COMPACT_CONTINUATION_PREAMBLE: &str = "This session is being continued from a previous conversation that ran out of context. The conversation is summarized below:\n\n";
/// `maxSkillReinjectTokens`: per re-injected skill.
const MAX_SKILL_REINJECT_TOKENS: i64 = 5000;
/// `maxSkillReinjectTotalTokens`: all re-injected skills together.
const MAX_SKILL_REINJECT_TOTAL_TOKENS: i64 = 25_000;
/// Per re-injected TTSR rule token budget.
const MAX_RULE_REINJECT_TOKENS: i64 = 2_000;
/// Total token budget for all re-injected TTSR rules together.
const MAX_RULE_REINJECT_TOTAL_TOKENS: i64 = 10_000;

/// Applies the strategy (`compaction.Compactor`). Like Go's, it is not safe for concurrent use:
/// the breaker state changes under `&mut self`.
pub struct Compactor {
    cfg: Config,
    summarize: Option<Summarizer>,
    pre_compaction_context: Option<PreCompactionContextFn>,
    failures: i64,
    tripped: bool,
}

impl Compactor {
    /// `compaction.New`: `summarize` may be `None` to disable AutoCompact.
    pub fn new(mut cfg: Config, summarize: Option<Summarizer>) -> Compactor {
        cfg.defaults();
        Compactor {
            cfg,
            summarize,
            pre_compaction_context: None,
            failures: 0,
            tripped: false,
        }
    }

    /// Attaches an optional pre-compaction memory context provider (e.g. `noruma-nemo`).
    pub fn with_pre_compaction_context(mut self, f: PreCompactionContextFn) -> Self {
        self.pre_compaction_context = Some(f);
        self
    }

    /// `reservedForSummary`: min(max output, 20000); 0 reserves the full 20000.
    fn reserved_for_summary(&self) -> i64 {
        match self.cfg.max_output_tokens {
            r if r > 20_000 || r == 0 => 20_000,
            r => r,
        }
    }

    fn effective_window(&self) -> i64 {
        self.cfg
            .context_window
            .wrapping_sub(self.reserved_for_summary())
    }

    /// `buffer`: tiers off the effective window (claude-code getAutocompactBufferTokens).
    fn buffer(&self) -> i64 {
        match self.effective_window() {
            ew if ew >= 800_000 => 50_000,
            ew if ew >= 400_000 => 30_000,
            _ => 13_000,
        }
    }

    fn auto_threshold(&self) -> i64 {
        self.effective_window().wrapping_sub(self.buffer())
    }

    fn micro_threshold(&self) -> i64 {
        self.effective_window().wrapping_mul(6) / 10
    }

    /// `maxTurnGrowth` (claude-code estimateMaxTurnGrowth).
    fn max_turn_growth(&self) -> i64 {
        self.reserved_for_summary()
            .wrapping_add(TOOL_RESULT_GROWTH_GUESS)
    }

    fn predictive_over(&self, tok: i64) -> bool {
        tok.wrapping_add(self.max_turn_growth()) > self.effective_window()
    }

    /// `count`: the token count of the API view. A positive `last_input_tokens` (the size the
    /// previous model response reported) wins over the 4/3-scaled estimate.
    fn count(&self, msgs: &[Message], last_input_tokens: i64) -> i64 {
        if last_input_tokens > 0 {
            return last_input_tokens;
        }
        estimate_tokens(&boundary::messages_for_api(msgs)).wrapping_mul(4) / 3
    }

    /// `Compactor.Pre`: conditions the history before a model request (MicroCompact, then
    /// AutoCompact at the threshold or predictively). `last_input_tokens` is the previous
    /// response's total token size, 0 if none yet.
    ///
    /// The result is `msgs` itself when nothing changed, else a new non-empty history: an
    /// empty result is always the input (Go's nil stays nil).
    pub async fn pre(
        &mut self,
        ctx: &Ctx,
        mut msgs: Vec<Message>,
        last_input_tokens: i64,
    ) -> Vec<Message> {
        if self.cfg.context_window <= 0 {
            return msgs;
        }
        let mut tok = self.count(&msgs, last_input_tokens);
        if tok <= self.micro_threshold() {
            return msgs;
        }
        // Re-estimate only when MicroCompact changed the array; otherwise the gate count
        // (which prefers the accurate last-response size) still holds.
        if micro_compact(&mut msgs) {
            tok = self.count(&msgs, 0);
        }
        if tok >= self.auto_threshold() || self.predictive_over(tok) {
            self.auto_compact(ctx, &mut msgs, tok, "auto").await;
        }
        msgs
    }

    /// `Compactor.Reactive`: one AutoCompact after a prompt-too-long error; reports whether the
    /// API view shrank.
    pub async fn reactive(&mut self, ctx: &Ctx, mut msgs: Vec<Message>) -> (Vec<Message>, bool) {
        let before = self.count(&msgs, 0);
        if self.auto_compact(ctx, &mut msgs, before, "reactive").await {
            let shrank = self.count(&msgs, 0) < before;
            return (msgs, shrank);
        }
        (msgs, false)
    }

    /// `Compactor.IsOverflow`: the method form of [`is_overflow`].
    pub fn is_overflow(&self, err: Option<&(dyn StdError + 'static)>) -> bool {
        is_overflow(err)
    }

    /// `workingBounds`: `[start, tail_start)` may be summarized; `start` follows the last
    /// boundary marker, `tail_start` begins the preserved recent tail.
    fn working_bounds(&self, msgs: &[Message]) -> (usize, usize) {
        let start = msgs
            .iter()
            .rposition(boundary::is_boundary_marker)
            .map_or(0, |i| i + 1);
        let tail_start = last_n_non_marker_start(msgs, self.cfg.keep_recent).max(start);
        (start, tail_start)
    }

    /// `autoCompact`: inserts a boundary, the summary and the re-injected skills before the
    /// preserved tail; the history before them is kept. Returns whether it ran.
    async fn auto_compact(
        &mut self,
        ctx: &Ctx,
        msgs: &mut Vec<Message>,
        pre_tok: i64,
        trigger: &str,
    ) -> bool {
        let summarize = match &self.summarize {
            Some(s) if !self.tripped => Arc::clone(s),
            _ => return false,
        };
        let (start, tail_start) = self.working_bounds(msgs);
        if tail_start <= start {
            return false;
        }
        // `contentOnly(msgs[start:tailStart])`: no marker follows the last boundary, so the
        // working head is already marker-free (and non-empty).
        let summary = match summarize(ctx, &msgs[start..tail_start]).await {
            Ok(s) => s,
            Err(_) => {
                self.failures += 1;
                if self.failures >= MAX_AUTO_COMPACT_FAILS {
                    self.tripped = true;
                }
                return false;
            }
        };
        self.failures = 0;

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
                    Message::new(
                        ROLE_USER,
                        vec![text_block(format!(
                            "<pre-compaction-memories>\n{s}\n</pre-compaction-memories>"
                        ))],
                    )
                })
        } else {
            None
        };
        let boundary = boundary::boundary_message(&BoundaryMeta {
            trigger: trigger.to_owned(),
            pre_tokens: pre_tok,
            messages_summarized: i64::try_from(tail_start - start).unwrap_or(i64::MAX),
            active_skills: skill_names(&reinjected),
            active_rules: rule_names(&reinjected_rules),
        });
        let mut text = String::with_capacity(COMPACT_CONTINUATION_PREAMBLE.len() + summary.len());
        text.push_str(COMPACT_CONTINUATION_PREAMBLE);
        text.push_str(&summary);
        let summary_msg = Message::new(ROLE_USER, vec![text_block(text)]);
        msgs.splice(
            tail_start..tail_start,
            [boundary, summary_msg]
                .into_iter()
                .chain(pre_mem)
                .chain(reinjected)
                .chain(reinjected_rules),
        );
        true
    }
}

/// `EstimateTokens`: about 4 characters (bytes) per token, counted per block type.
pub fn estimate_tokens(msgs: &[Message]) -> i64 {
    let chars: usize = msgs.iter().flat_map(Message::blocks).map(block_chars).sum();
    i64::try_from(chars / 4).unwrap_or(i64::MAX)
}

/// `blockChars`: text, thinking, redacted thinking, images, tool_use name + raw input, nested
/// tool_result content; any other type counts its text.
fn block_chars(b: &ContentBlock) -> usize {
    match b.r#type.as_str() {
        BLOCK_TEXT => b.text.len(),
        BLOCK_THINKING => b.thinking.len(),
        BLOCK_REDACTED_THINKING => b.data.len(),
        BLOCK_IMAGE => IMAGE_ESTIMATED_CHARS,
        BLOCK_TOOL_USE => b.name.len() + b.input.as_deref().map_or(0, |r| r.get().len()),
        BLOCK_TOOL_RESULT => b.content.iter().map(block_chars).sum(),
        _ => b.text.len(),
    }
}

/// Returns whether `err` is a context-length / prompt-too-long failure.
pub fn is_overflow(err: Option<&(dyn StdError + 'static)>) -> bool {
    let Some(err) = err else {
        return false;
    };
    let s = err.to_string().to_lowercase();
    [
        "too long",
        "context length",
        "context_length",
        "maximum context",
        "status 413",
    ]
    .iter()
    .any(|n| s.contains(n))
}

/// `lastNNonMarkerStart`: the index where the last `keep` non-marker messages begin.
fn last_n_non_marker_start(msgs: &[Message], keep: i64) -> usize {
    let (mut count, mut i) = (0, msgs.len());
    while i > 0 && count < keep {
        i -= 1;
        if !boundary::is_boundary_marker(&msgs[i]) {
            count += 1;
        }
    }
    i
}

/// `microCompact`: clears every compactable tool result but the most recent five, in place;
/// reports whether anything changed.
fn micro_compact(msgs: &mut [Message]) -> bool {
    let ids: Vec<&str> = msgs
        .iter()
        .flat_map(Message::blocks)
        .filter(|b| b.r#type == BLOCK_TOOL_USE && COMPACTABLE_TOOLS.contains(&b.name.as_str()))
        .map(|b| b.id.as_str())
        .collect();
    if ids.len() <= MICRO_KEEP_RECENT {
        return false;
    }
    let clear: HashSet<String> = ids[..ids.len() - MICRO_KEEP_RECENT]
        .iter()
        .map(|&id| id.to_owned())
        .collect();
    let mut changed = false;
    let blocks = msgs.iter_mut().filter_map(|m| m.content.as_mut()).flatten();
    for b in blocks {
        if b.r#type == BLOCK_TOOL_RESULT
            && clear.contains(&b.tool_use_id)
            && !is_cleared(&b.content)
        {
            b.content = vec![text_block(MICRO_CLEARED_MESSAGE)];
            changed = true;
        }
    }
    changed
}

fn is_cleared(blocks: &[ContentBlock]) -> bool {
    matches!(blocks, [b] if b.r#type == BLOCK_TEXT && b.text == MICRO_CLEARED_MESSAGE)
}

/// `skillNames`: the invoked-skill names of the re-injected messages.
fn skill_names(msgs: &[Message]) -> Vec<String> {
    msgs.iter()
        .filter_map(skillmsg::skill_invocation_name)
        .collect()
}

/// `reinjectSkills`: the latest invocation of each skill behind the boundary
/// (`msgs[..tail_start]`), truncated to the per-skill budget, newest first under the total
/// budget, back in chronological order. A skill whose latest invocation is in the preserved
/// tail is still in the model's view and is skipped.
fn reinject_skills(msgs: &[Message], tail_start: usize) -> Vec<Message> {
    // Latest invocation per skill name: (index, message).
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
    // Indexes are unique (one name per message), so the order is total.
    cands.sort_unstable_by_key(|&(idx, _)| Reverse(idx));
    let mut kept = Vec::with_capacity(cands.len());
    let mut total = 0;
    for (idx, msg) in cands {
        let m = skillmsg::truncate_skill_message(msg, MAX_SKILL_REINJECT_TOKENS * 4);
        let t = estimate_tokens(slice::from_ref(&m));
        if total + t > MAX_SKILL_REINJECT_TOTAL_TOKENS {
            continue; // a smaller, older skill may still fit
        }
        total += t;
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
    let mut total = 0;
    for (idx, j, block) in cands {
        let clipped = ttsrmsg::truncate_ttsr_block(&block, MAX_RULE_REINJECT_TOKENS * 4);
        let m = Message::new(ROLE_USER, vec![text_block(clipped)]);
        let t = estimate_tokens(slice::from_ref(&m));
        if total + t > MAX_RULE_REINJECT_TOTAL_TOKENS {
            continue;
        }
        total += t;
        kept.push((idx, j, m));
    }
    kept.sort_unstable_by_key(|&(idx, j, _)| (idx, j));
    kept.into_iter().map(|(_, _, m)| m).collect()
}

/// Ports of Norma's `compaction_test.go`, `autocompact_test.go`, `micro_test.go`,
/// `misc_test.go`, `repeated_test.go`, `skills_reinject_test.go`, `threshold_test.go` and the
/// Compactor half of `spec3_test.go`.
#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use futures::executor::block_on;
    use noruma_llm::boundary::{last_boundary_index, parse_boundary_meta};
    use noruma_llm::context::{MessageError, errorf};
    use noruma_llm::skillmsg::{skill_invocation_message, skill_invocation_name};
    use noruma_llm::types::{
        ROLE_ASSISTANT, empty_raw_json, raw_json_or_empty, tool_result_text, user_text,
    };

    use super::*;

    fn big_msg(role: &str, n: usize) -> Message {
        Message::new(role, vec![text_block("x".repeat(n))])
    }

    fn small_window() -> Config {
        Config {
            context_window: 16_000,
            max_output_tokens: 1000,
            keep_recent: 2,
        }
    }

    fn cfg(context_window: i64, max_output_tokens: i64, keep_recent: i64) -> Config {
        Config {
            context_window,
            max_output_tokens,
            keep_recent,
        }
    }

    /// `recSummarizer`: records the calls and the messages of the last one.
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
        let s = new_summarizer(move |_ctx, msgs| {
            let mut g = shared.lock().expect("rec lock");
            g.calls += 1;
            g.last = msgs.to_vec();
            let out = match &g.err {
                Some(e) => Err(errorf(e.clone())),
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

    fn auto(c: &mut Compactor, msgs: &mut Vec<Message>, pre: i64, trigger: &str) -> bool {
        block_on(c.auto_compact(&Ctx::background(), msgs, pre, trigger))
    }

    fn pre(c: &mut Compactor, msgs: Vec<Message>, last: i64) -> Vec<Message> {
        block_on(c.pre(&Ctx::background(), msgs, last))
    }

    fn reactive(c: &mut Compactor, msgs: Vec<Message>) -> (Vec<Message>, bool) {
        block_on(c.reactive(&Ctx::background(), msgs))
    }

    fn boundary_count(msgs: &[Message]) -> usize {
        msgs.iter()
            .filter(|m| boundary::is_boundary_marker(m))
            .count()
    }

    fn text_of(m: &Message) -> String {
        m.text()
    }

    fn result_text(b: &ContentBlock) -> String {
        b.content.iter().map(|cb| cb.text.clone()).collect()
    }

    fn tool_pair(name: &str, id: &str, body: &str) -> [Message; 2] {
        let mut u = ContentBlock {
            r#type: BLOCK_TOOL_USE.into(),
            id: id.into(),
            name: name.into(),
            ..ContentBlock::default()
        };
        u.input = Some(empty_raw_json());
        [
            Message::new(ROLE_ASSISTANT, vec![u]),
            Message::new(ROLE_USER, vec![tool_result_text(id, body, false)]),
        ]
    }

    fn tool_use(id: &str, name: &str) -> ContentBlock {
        ContentBlock {
            r#type: BLOCK_TOOL_USE.into(),
            id: id.into(),
            name: name.into(),
            ..ContentBlock::default()
        }
    }

    fn many_read_pairs(n: usize) -> Vec<Message> {
        (0..n)
            .flat_map(|i| tool_pair("Read", &format!("r{i}"), &"y".repeat(200)))
            .collect()
    }

    fn count_cleared(msgs: &[Message]) -> usize {
        msgs.iter()
            .flat_map(Message::blocks)
            .filter(|b| b.r#type == BLOCK_TOOL_RESULT && result_text(b).contains("cleared"))
            .count()
    }

    /// `raw`: a Compactor without `New`'s defaulting.
    fn raw(cw: i64, mo: i64) -> Compactor {
        Compactor {
            cfg: cfg(cw, mo, 0),
            summarize: None,
            pre_compaction_context: None,
            failures: 0,
            tripped: false,
        }
    }

    #[test]
    fn auto_compact_is_non_destructive() {
        let (s, _) = rec("");
        let mut c = Compactor::new(small_window(), Some(s));
        let msgs: Vec<Message> = (0..8).map(|_| big_msg(ROLE_USER, 4000)).collect();
        let mut out = msgs.clone();
        assert!(auto(&mut c, &mut out, 1234, "auto"));
        assert_eq!(out.len(), msgs.len() + 2);
        assert!(last_boundary_index(&out) >= 0);
        let api = boundary::messages_for_api(&out);
        assert!(text_of(&api[0]).contains("DIGEST"));
        assert_eq!(api.len(), 1 + 2);
        assert!(estimate_tokens(&out) > estimate_tokens(&api));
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
        msgs.extend((0..8).map(|_| big_msg(ROLE_USER, 4000)));
        assert!(auto(&mut c, &mut msgs, 1234, "auto"));
        let api = boundary::messages_for_api(&msgs);
        assert!(api.iter().any(|m| {
            skill_invocation_name(m).as_deref() == Some("deploy") && text_of(m).contains("1. build")
        }));
    }

    #[test]
    fn reinject_skills_dedupes_and_skips_tail() {
        let msgs = vec![
            skill_invocation_message("x", "", "OLD BODY"),
            skill_invocation_message("x", "", "NEW BODY"),
            big_msg(ROLE_USER, 10),
            skill_invocation_message("y", "", "TAIL BODY"),
        ];
        let got = reinject_skills(&msgs, 3);
        assert_eq!(got.len(), 1);
        assert_eq!(skill_invocation_name(&got[0]).as_deref(), Some("x"));
        assert!(text_of(&got[0]).contains("NEW BODY"));
        assert!(!text_of(&got[0]).contains("OLD BODY"));
    }

    #[test]
    fn reinject_skills_truncates_to_budget() {
        let huge = "z".repeat(usize::try_from(MAX_SKILL_REINJECT_TOKENS * 12).expect("small"));
        let msgs = vec![
            skill_invocation_message("big", "", &huge),
            big_msg(ROLE_USER, 10),
        ];
        let got = reinject_skills(&msgs, 1);
        assert_eq!(got.len(), 1);
        assert!(estimate_tokens(&got) <= MAX_SKILL_REINJECT_TOKENS + 50);
        assert!(text_of(&got[0]).contains("truncated"));
    }

    #[test]
    fn reinject_skills_budget_drops_oldest() {
        let mut msgs: Vec<Message> = ('A'..='H')
            .map(|c| skill_invocation_message(&format!("skill{c}"), "", &"x".repeat(24_000)))
            .collect();
        msgs.push(user_text("tail"));
        let got = reinject_skills(&msgs, 8);
        assert!(got.len() >= 2 && got.len() < 8, "kept {}", got.len());
        let names: Vec<String> = got.iter().filter_map(skill_invocation_name).collect();
        assert!(
            names.windows(2).all(|w| w[0] < w[1]),
            "chronological: {names:?}"
        );
        assert!(!names.contains(&"skillA".to_owned()));
    }

    #[test]
    fn reinject_skills_single_fits() {
        let msgs = vec![
            skill_invocation_message("solo", "/s", "1. do a thing"),
            user_text("tail"),
        ];
        let got = reinject_skills(&msgs, 1);
        assert_eq!(got.len(), 1);
        assert_eq!(skill_invocation_name(&got[0]).as_deref(), Some("solo"));
        assert!(reinject_skills(&[user_text("none")], 1).is_empty());
    }

    #[test]
    fn circuit_breaker_trips() {
        let (s, r) = failing();
        let mut c = Compactor::new(small_window(), Some(s));
        for _ in 0..4 {
            let mut m: Vec<Message> = (0..6).map(|_| big_msg(ROLE_USER, 4000)).collect();
            assert!(!auto(&mut c, &mut m, 1000, "auto"));
        }
        assert!(c.tripped);
        assert_eq!(calls(&r), 3);
    }

    #[test]
    fn micro_compact_keeps_recent_clears_old() {
        let mut msgs: Vec<Message> = (0..MICRO_KEEP_RECENT + 2)
            .flat_map(|i| tool_pair("Read", &format!("r{i}"), &"y".repeat(500)))
            .collect();
        assert!(micro_compact(&mut msgs));
        assert!(result_text(&msgs[1].blocks()[0]).contains("cleared"));
        assert!(result_text(&msgs[3].blocks()[0]).contains("cleared"));
        assert_eq!(count_cleared(&msgs), 2);
    }

    #[test]
    fn micro_compact_clears_web_search() {
        let mut msgs: Vec<Message> = (0..MICRO_KEEP_RECENT + 1)
            .flat_map(|i| tool_pair("web_search", &format!("w{i}"), "y"))
            .collect();
        assert!(micro_compact(&mut msgs));
        assert_eq!(count_cleared(&msgs), 1);

        let mut ast_msgs: Vec<Message> = (0..MICRO_KEEP_RECENT + 1)
            .flat_map(|i| tool_pair("AstEdit", &format!("a{i}"), "y"))
            .collect();
        assert!(micro_compact(&mut ast_msgs));
        assert_eq!(count_cleared(&ast_msgs), 1);
    }

    #[test]
    fn estimate_tokens_charges_images_and_redacted_thinking() {
        let img = ContentBlock {
            r#type: BLOCK_IMAGE.into(),
            ..ContentBlock::default()
        };
        let redacted = ContentBlock {
            r#type: BLOCK_REDACTED_THINKING.into(),
            data: "a".repeat(400),
            ..ContentBlock::default()
        };
        let msg = Message::new(ROLE_USER, vec![img, redacted]);
        assert_eq!(estimate_tokens(&[msg]), 2000 + 100);
    }

    #[test]
    fn micro_compact_skips_non_compactable_tools() {
        let mut msgs = tool_pair("Agent", "a0", &"y".repeat(5000)).to_vec();
        msgs.extend((0..=MICRO_KEEP_RECENT).flat_map(|i| tool_pair("Read", &format!("r{i}"), "y")));
        micro_compact(&mut msgs);
        assert!(!result_text(&msgs[1].blocks()[0]).contains("cleared"));
    }

    #[test]
    fn micro_window_edges_and_idempotence() {
        let mut exact = many_read_pairs(MICRO_KEEP_RECENT);
        assert!(!micro_compact(&mut exact));
        assert_eq!(count_cleared(&exact), 0);
        for extra in [1, 3, 7] {
            let mut msgs = many_read_pairs(MICRO_KEEP_RECENT + extra);
            assert!(micro_compact(&mut msgs));
            assert_eq!(count_cleared(&msgs), extra);
            let last = msgs.last().expect("non-empty");
            assert!(!result_text(&last.blocks()[0]).contains("cleared"));
        }
        let mut msgs = many_read_pairs(MICRO_KEEP_RECENT + 3);
        assert!(micro_compact(&mut msgs));
        let once = msgs.clone();
        assert!(!micro_compact(&mut msgs));
        assert_eq!(msgs, once);
        let mut agents: Vec<Message> = (0..10)
            .flat_map(|i| tool_pair("Agent", &format!("a{i}"), "y"))
            .collect();
        assert!(!micro_compact(&mut agents));
    }

    #[test]
    fn micro_preserves_siblings_and_shared_messages() {
        let mut msgs = vec![
            Message::new(ROLE_ASSISTANT, vec![tool_use("t0", "Read")]),
            Message::new(
                ROLE_USER,
                vec![
                    text_block("KEEP ME"),
                    tool_result_text("t0", "z".repeat(500), false),
                ],
            ),
        ];
        msgs.extend(many_read_pairs(MICRO_KEEP_RECENT));
        assert!(micro_compact(&mut msgs));
        assert_eq!(msgs[1].blocks()[0].text, "KEEP ME");
        assert!(result_text(&msgs[1].blocks()[1]).contains("cleared"));

        let mut shared = vec![
            Message::new(
                ROLE_ASSISTANT,
                vec![tool_use("a", "Read"), tool_use("b", "Grep")],
            ),
            Message::new(
                ROLE_USER,
                vec![
                    tool_result_text("a", "y".repeat(300), false),
                    tool_result_text("b", "y".repeat(300), false),
                ],
            ),
        ];
        shared.extend(many_read_pairs(MICRO_KEEP_RECENT));
        assert!(micro_compact(&mut shared));
        assert!(
            shared[1]
                .blocks()
                .iter()
                .all(|b| result_text(b).contains("cleared"))
        );
        let mut recent = many_read_pairs(MICRO_KEEP_RECENT + 1);
        micro_compact(&mut recent);
        assert!(result_text(&recent[1].blocks()[0]).contains("cleared"));
        for i in 1..=MICRO_KEEP_RECENT {
            assert!(!result_text(&recent[2 * i + 1].blocks()[0]).contains("cleared"));
        }
    }

    #[test]
    fn threshold_math() {
        let c = Compactor::new(cfg(200_000, 8000, 0), None);
        assert_eq!(c.effective_window(), 192_000);
        assert_eq!(c.buffer(), 13_000);
        assert_eq!(c.auto_threshold(), 179_000);
        let big = Compactor::new(cfg(1_000_000, 32_000, 0), None);
        assert_eq!((big.buffer(), big.reserved_for_summary()), (50_000, 20_000));
        for (mo, want) in [
            (0, 20_000),
            (1, 1),
            (8000, 8000),
            (19_999, 19_999),
            (20_000, 20_000),
            (20_001, 20_000),
            (64_000, 20_000),
        ] {
            assert_eq!(raw(200_000, mo).reserved_for_summary(), want, "mo={mo}");
        }
        for (cw, mo, want) in [
            (200_000, 8000, 192_000),
            (200_000, 32_000, 180_000),
            (200_000, 0, 180_000),
            (16_000, 1000, 15_000),
        ] {
            assert_eq!(raw(cw, mo).effective_window(), want);
        }
        for (cw, want, eff) in [
            (419_999, 13_000, 399_999),
            (420_000, 30_000, 400_000),
            (819_999, 30_000, 799_999),
            (820_000, 50_000, 800_000),
        ] {
            let c = raw(cw, 20_000);
            assert_eq!((c.effective_window(), c.buffer()), (eff, want));
        }
        let c = raw(200_000, 8000);
        assert_eq!(
            (c.auto_threshold(), c.micro_threshold()),
            (179_000, 115_200)
        );
        for (mo, want) in [
            (8000, 23_000),
            (20_000, 35_000),
            (64_000, 35_000),
            (0, 35_000),
            (19_999, 34_999),
        ] {
            assert_eq!(raw(200_000, mo).max_turn_growth(), want);
        }
        for (tok, want) in [
            (168_999, false),
            (169_000, false),
            (169_001, true),
            (500_000, true),
            (0, false),
        ] {
            assert_eq!(c.predictive_over(tok), want, "tok={tok}");
        }
        let c = Compactor::new(cfg(410_000, 20_000, 0), None);
        assert_eq!(c.buffer(), 13_000);
        let c = Compactor::new(cfg(200_000, 64_000, 0), None);
        assert_eq!(c.max_turn_growth(), 35_000);
    }

    #[test]
    fn go_int_arithmetic_wraps() {
        let c = raw(i64::MAX, 8000);
        assert_eq!(c.micro_threshold(), (i64::MAX - 8000).wrapping_mul(6) / 10);
        assert!(!c.predictive_over(i64::MAX));
        assert_eq!(raw(i64::MIN, 8000).effective_window(), i64::MAX - 7999);
    }

    #[test]
    fn count_branches() {
        let c = Compactor::new(cfg(200_000, 0, 0), None);
        let msgs = vec![user_text("x".repeat(40))];
        assert_eq!(c.count(&msgs, 999), 999);
        assert_eq!(c.count(&msgs, 0), 10 * 4 / 3);
        assert_eq!(c.count(&msgs, -5), 10 * 4 / 3);
        let msgs = vec![
            user_text("a".repeat(4000)),
            boundary::boundary_message(&BoundaryMeta::default()),
            user_text("bbbb"),
        ];
        assert_eq!(c.count(&msgs, 0), 1);
    }

    #[test]
    fn estimate_tokens_per_block() {
        let msgs = vec![
            user_text("aaaa"),
            Message::new(
                ROLE_ASSISTANT,
                vec![
                    ContentBlock {
                        r#type: BLOCK_THINKING.into(),
                        thinking: "bbbbbbbb".into(),
                        ..ContentBlock::default()
                    },
                    ContentBlock {
                        r#type: BLOCK_TOOL_USE.into(),
                        name: "Read".into(),
                        input: Some(raw_json_or_empty(r#"{"k":123}"#)),
                        ..ContentBlock::default()
                    },
                ],
            ),
            Message::new(ROLE_USER, vec![tool_result_text("x", "cccc", false)]),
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
            ("network timeout", false),
            ("rate limited", false),
            ("MAXIMUM CONTEXT", true),
        ] {
            assert_eq!(is_overflow(Some(&MessageError(msg.into()))), want, "{msg}");
        }
        assert!(!is_overflow(None));
        let c = Compactor::new(cfg(200_000, 0, 0), None);
        assert!(c.is_overflow(Some(&MessageError("prompt is too long".into()))));
        assert!(!c.is_overflow(Some(&MessageError("boom".into()))));
    }

    #[test]
    fn defaults_applied() {
        let (s, _) = rec("D");
        let mut c = Compactor::new(Config::default(), Some(s));
        assert_eq!(
            (c.effective_window(), c.auto_threshold()),
            (192_000, 179_000)
        );
        let mut msgs: Vec<Message> = (0..10).map(|_| big_msg(ROLE_USER, 10)).collect();
        assert!(auto(&mut c, &mut msgs, 100, "auto"));
        let i = usize::try_from(last_boundary_index(&msgs)).expect("a boundary");
        assert_eq!(parse_boundary_meta(&msgs[i]).0.messages_summarized, 2);
    }

    #[test]
    fn auto_compact_gating() {
        let three = || (0..3).map(|_| big_msg(ROLE_USER, 4000)).collect::<Vec<_>>();
        let mut c = Compactor::new(small_window(), None);
        assert!(!auto(&mut c, &mut three(), 100, "auto"));
        let (s, r) = rec("");
        let mut c = Compactor::new(small_window(), Some(s));
        c.tripped = true;
        assert!(!auto(&mut c, &mut three(), 100, "auto"));
        let (s, r2) = rec("");
        let mut c = Compactor::new(small_window(), Some(s));
        let mut two = vec![big_msg(ROLE_USER, 4000), big_msg(ROLE_USER, 4000)];
        assert!(!auto(&mut c, &mut two, 100, "auto"));
        assert_eq!((calls(&r), calls(&r2)), (0, 0));
    }

    #[test]
    fn auto_compact_failure_then_success_resets() {
        let (s, r) = failing();
        let mut c = Compactor::new(small_window(), Some(s));
        let six = || (0..6).map(|_| big_msg(ROLE_USER, 4000)).collect::<Vec<_>>();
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
        let mut c = Compactor::new(cfg(200_000, 8000, 2), Some(s));
        let mut msgs: Vec<Message> = (0..6).map(|_| big_msg(ROLE_USER, 4000)).collect();
        assert!(auto(&mut c, &mut msgs, 4242, "reactive"));
        let i = usize::try_from(last_boundary_index(&msgs)).expect("a boundary");
        let (meta, _) = parse_boundary_meta(&msgs[i]);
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
        let mut c = Compactor::new(cfg(200_000, 8000, 2), Some(s));
        let mut msgs = vec![user_text("FIRST_UNIQUE")];
        msgs.extend((0..6).map(|_| big_msg(ROLE_USER, 4000)));
        assert!(auto(&mut c, &mut msgs, 100, "auto"));
        msgs.extend((0..3).map(|_| big_msg(ROLE_USER, 4000)));
        assert!(auto(&mut c, &mut msgs, 200, "auto"));
        assert_eq!(boundary_count(&msgs), 2);
        let g = r.lock().expect("rec lock");
        assert_eq!(g.calls, 2);
        assert!(g.last.iter().all(|m| !text_of(m).contains("FIRST_UNIQUE")));
    }

    #[test]
    fn pre_orchestration_matrix() {
        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(-1, 0, 0), Some(s));
        assert_eq!(
            pre(&mut c, vec![big_msg(ROLE_USER, 4000)], 999_999).len(),
            1
        );
        assert_eq!(calls(&r), 0);

        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(200_000, 8000, 0), Some(s));
        let out = pre(&mut c, many_read_pairs(MICRO_KEEP_RECENT + 5), 1);
        assert_eq!(
            (boundary_count(&out), count_cleared(&out), calls(&r)),
            (0, 0, 0)
        );

        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(200_000, 8000, 2), Some(s));
        let small: Vec<Message> = (0..10).map(|_| user_text("small")).collect();
        let out = pre(&mut c, small.clone(), 200_000);
        assert_eq!((boundary_count(&out), calls(&r)), (1, 1));
        assert_eq!(out.len(), small.len() + 2);
        assert!(estimate_tokens(&out) > estimate_tokens(&boundary::messages_for_api(&out)));

        let (s, r) = rec("");
        let mut c = Compactor::new(cfg(100_000, 4000, 2), Some(s));
        let out = pre(&mut c, many_read_pairs(MICRO_KEEP_RECENT + 1), 60_000);
        assert_eq!(
            (calls(&r), boundary_count(&out), count_cleared(&out)),
            (0, 0, 1)
        );

        let mut c = Compactor::new(cfg(200_000, 8000, 2), None);
        assert_eq!(boundary_count(&pre(&mut c, small, 200_000)), 0);
    }

    #[test]
    fn reactive_edges() {
        let three = || (0..3).map(|_| big_msg(ROLE_USER, 4000)).collect::<Vec<_>>();
        let (s, _) = rec("");
        let mut c = Compactor::new(small_window(), Some(s));
        c.tripped = true;
        assert!(!reactive(&mut c, three()).1);

        let (s, _) = rec(&"z".repeat(200_000));
        let mut c = Compactor::new(cfg(200_000, 8000, 2), Some(s));
        let (out, ok) = reactive(&mut c, (0..6).map(|_| big_msg(ROLE_USER, 400)).collect());
        assert!(!ok);
        assert_eq!(boundary_count(&out), 1);

        let (s, _) = rec("");
        let mut c = Compactor::new(small_window(), Some(s));
        let eight: Vec<Message> = (0..8).map(|_| big_msg(ROLE_USER, 4000)).collect();
        let (out, ok) = reactive(&mut c, eight);
        assert!(ok);
        assert_eq!(out.len(), 10);
        assert!(
            text_of(&boundary::messages_for_api(&out)[0])
                .starts_with("This session is being continued")
        );

        let mut c = Compactor::new(small_window(), None);
        assert!(!reactive(&mut c, three()).1);
    }

    #[test]
    fn repeated_compaction_over_growing_conversation() {
        let (s, r) = rec("SUMMARY");
        let mut c = Compactor::new(cfg(200_000, 8000, 2), Some(s));
        let mut msgs = Vec::new();
        for cycle in 0..6 {
            msgs.extend((0..5).map(|j| user_text(format!("turn-{cycle}-{j}"))));
            msgs = pre(&mut c, msgs, 200_000);
            assert_eq!(boundary_count(&msgs), cycle + 1);
            assert!(boundary::messages_for_api(&msgs).len() <= 8);
        }
        assert_eq!(calls(&r), 6);
        assert!(text_of(&boundary::messages_for_api(&msgs)[0]).contains("SUMMARY"));

        let (s, _) = rec("S");
        let mut c = Compactor::new(cfg(200_000, 8000, 2), Some(s));
        let mut msgs = Vec::new();
        let mut prev = 0;
        for cycle in 0..4 {
            msgs.extend((0..4).map(|j| user_text(format!("c{cycle}-{j}{}", "x".repeat(200_000)))));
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
        msgs.extend((0..6).map(|_| big_msg(ROLE_USER, 4000)));
        // Put a third rule in the preserved tail (`keep_recent = 2`): must not be duplicated.
        msgs.push(ttsr_tool_reminder_message(&[TtsrBlockSpec {
            name: "tail-rule",
            content: "Stay in tail.",
            ..Default::default()
        }]));
        msgs.push(big_msg(ROLE_USER, 100));

        assert!(auto(&mut c, &mut msgs, 1234, "auto"));
        let idx = usize::try_from(last_boundary_index(&msgs)).unwrap();
        let (meta, ok) = parse_boundary_meta(&msgs[idx]);
        assert!(ok);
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
        assert!(text_of(no_leak_msg).contains("NEW BODY"));
        assert!(!text_of(no_leak_msg).contains("OLD BODY"));

        // Second compaction cycle must still preserve the rules.
        msgs.extend((0..6).map(|_| big_msg(ROLE_USER, 4000)));
        assert!(auto(&mut c, &mut msgs, 2345, "auto"));
        let api2 = boundary::messages_for_api(&msgs);
        let names2: Vec<String> = api2.iter().flat_map(ttsr_rule_names).collect();
        assert_eq!(names2, vec!["typed-retries", "no-leak", "tail-rule"]);
    }

    #[test]
    fn reinject_ttsr_rules_respects_per_rule_and_total_budgets() {
        use noruma_llm::ttsrmsg::{TtsrBlockSpec, ttsr_interrupt_message, ttsr_rule_names};

        let huge = "z".repeat(usize::try_from(MAX_RULE_REINJECT_TOKENS * 12).unwrap());
        let msgs = vec![
            ttsr_interrupt_message(&[TtsrBlockSpec {
                name: "big-rule",
                content: &huge,
                ..Default::default()
            }]),
            user_text("tail"),
        ];
        let got = reinject_ttsr_rules(&msgs, 1);
        assert_eq!(got.len(), 1);
        assert!(estimate_tokens(&got) <= MAX_RULE_REINJECT_TOKENS + 50);
        assert!(text_of(&got[0]).contains("truncated"));

        let mut many: Vec<Message> = ('A'..='H')
            .map(|ch| {
                ttsr_interrupt_message(&[TtsrBlockSpec {
                    name: &format!("rule{ch}"),
                    content: &"x".repeat(9000),
                    ..Default::default()
                }])
            })
            .collect();
        many.push(user_text("tail"));
        let kept = reinject_ttsr_rules(&many, 8);
        assert!(kept.len() >= 2 && kept.len() < 8, "kept {}", kept.len());
        let names: Vec<String> = kept.iter().flat_map(ttsr_rule_names).collect();
        assert!(
            names.windows(2).all(|w| w[0] < w[1]),
            "chronological: {names:?}"
        );
        assert!(!names.contains(&"ruleA".to_owned()));
    }

    #[test]
    fn auto_compact_injects_pre_compaction_memory_context() {
        let (sum, _) = rec("compact summary");
        let mut c = Compactor::new(small_window(), Some(sum)).with_pre_compaction_context(
            Arc::new(|_ctx, _msgs| Box::pin(async { Some("- remember: use WAL mode".to_owned()) })),
        );
        let mut msgs: Vec<Message> = (0..6).map(|_| big_msg(ROLE_USER, 4000)).collect();
        assert!(auto(&mut c, &mut msgs, 5000, "auto"));
        let api = boundary::messages_for_api(&msgs);
        assert!(
            api.iter().any(|m| {
                let t = text_of(m);
                t.contains("<pre-compaction-memories>") && t.contains("use WAL mode")
            }),
            "expected pre-compaction memory context in post-boundary API view"
        );
    }
}
