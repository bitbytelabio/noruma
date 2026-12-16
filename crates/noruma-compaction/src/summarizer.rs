//! [`provider_summarizer`], a [`Summarizer`] backed by an LLM [`Provider`].
//!
//! Replays the real conversation (not a rendered transcript) followed by the summary-request
//! message, with thinking disabled and output capped at `min(20_000, max_output_tokens)`; retries
//! transient stream failures and splits overflowing requests at round boundaries.

use std::borrow::Cow;
use std::sync::{Arc, LazyLock};

use futures::StreamExt as _;
use noruma_llm::accumulate::Accumulator;
use noruma_llm::boundary::pair_tool_blocks;
use noruma_llm::context::Ctx;
use noruma_llm::provider::Provider;
use noruma_llm::types::{CompletionRequest, Message, Usage};
use regex::Regex;

use crate::compaction::{HandoffWriter, Summarizer, handoff_writer, is_overflow, summarizer};
use crate::error::{CompactionError, Result};

/// Maximum output tokens for compaction summaries.
const COMPACT_MAX_OUTPUT_TOKENS: u32 = 20_000;
/// Maximum number of round splits across all chunks.
const MAX_PTL_RETRIES: usize = 3;
/// Attempts per summary request on transient failures.
const MAX_STREAMING_RETRIES: usize = 2;
/// System prompt for compaction summary generation.
const SUMMARY_SYSTEM_PROMPT: &str =
    "Prepare a technical handoff for the next agent. Return only the Markdown document.";

static ANALYSIS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<analysis>.*?</analysis>").expect("valid static analysis regex")
});
static SUMMARY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<summary>(.*?)</summary>").expect("valid static summary regex")
});
static BLANK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\n{2,}").expect("valid static blank-line regex"));
static GOAL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^## Goal[ \t]*\r?$").expect("valid static goal regex"));
/// Additional focus for threshold-triggered handoffs (omp `auto-handoff-threshold-focus.md`).
const HANDOFF_FOCUS: &str = "<instruction>\nAdditional focus: Threshold-triggered maintenance: preserve critical implementation state and immediate next actions.\n</instruction>";

/// Builds a [`Summarizer`] backed by `p`, with output capped at `min(20_000, max_output_tokens)`
/// (`None` or `Some(0)` uses `20_000`). Set `non_streaming` to use [`Provider::complete`].
#[must_use]
pub fn provider_summarizer(
    p: Arc<dyn Provider>,
    max_output_tokens: Option<u32>,
    non_streaming: bool,
) -> Summarizer {
    metered_summarizer(p, max_output_tokens, non_streaming, |_, _| {})
}

/// Reports every provider attempt, including failed streams and split requests.
pub fn metered_summarizer(
    p: Arc<dyn Provider>,
    max_output_tokens: Option<u32>,
    non_streaming: bool,
    report: impl Fn(&Ctx, Usage) + Send + Sync + 'static,
) -> Summarizer {
    let report = Arc::new(report);
    let max_out = summary_cap(max_output_tokens);
    summarizer(move |ctx, msgs| {
        let p = Arc::clone(&p);
        let report = Arc::clone(&report);
        Box::pin(async move {
            let work = pair_tool_blocks(msgs);
            let mut pending = vec![work.as_slice()];
            let mut splits = 0;
            let mut summary = String::new();
            while let Some(chunk) = pending.pop() {
                match stream_summary(ctx, p.as_ref(), max_out, chunk, non_streaming, &*report).await
                {
                    Ok(raw) => {
                        let text = format_compact_summary(&raw);
                        if text.is_empty()
                            || text == "Summary:"
                            || text.contains("<analysis>")
                            || text.contains("<summary>")
                        {
                            return Err(CompactionError::Summarizer(
                                "empty or incomplete summary".into(),
                            ));
                        }
                        if !summary.is_empty() {
                            summary.push_str("\n\n");
                        }
                        summary.push_str(&text);
                    }
                    Err(err) if splits < MAX_PTL_RETRIES && is_overflow(&err) => {
                        let groups = group_by_api_round(chunk);
                        if groups.len() < 2 {
                            return Err(err);
                        }
                        let mid = groups[..groups.len() / 2].iter().map(|g| g.len()).sum();
                        let (left, right) = chunk.split_at(mid);
                        pending.extend([right, left]);
                        splits += 1;
                    }
                    Err(err) => return Err(err),
                }
            }
            Ok(summary)
        })
    })
}

/// Builds a [`HandoffWriter`] backed by `p`: the live request plus `history` and the handoff
/// prompt, output capped like [`metered_summarizer`]. Reports every provider attempt.
///
/// System prompt, tools, tool choice, reasoning settings and cache key stay those of the live
/// request so the provider prompt cache covers everything before the handoff prompt. The document
/// must contain a `## Goal` heading; an overflow is returned, not split.
pub fn metered_handoff(
    p: Arc<dyn Provider>,
    max_output_tokens: Option<u32>,
    non_streaming: bool,
    report: impl Fn(&Ctx, Usage) + Send + Sync + 'static,
) -> HandoffWriter {
    let report = Arc::new(report);
    let max_out = summary_cap(max_output_tokens);
    handoff_writer(move |ctx, live, history| {
        let p = Arc::clone(&p);
        let report = Arc::clone(&report);
        Box::pin(async move {
            let mut req = live.clone();
            req.messages.reserve(history.len() + 1);
            req.messages.extend_from_slice(history);
            req.messages.push(Message::user_text(format!(
                "{COMPACT_PROMPT}\n\n{HANDOFF_FOCUS}"
            )));
            req.max_tokens = Some(max_out);
            let raw = request_text(ctx, p.as_ref(), &req, non_streaming, &*report).await?;
            let doc = raw.trim();
            if !GOAL_RE.is_match(doc) {
                return Err(CompactionError::Summarizer(
                    "handoff document has no `## Goal` heading".into(),
                ));
            }
            Ok(doc.to_owned())
        })
    })
}

/// Output cap `min(20_000, max_output_tokens)`; `None` or `Some(0)` uses `20_000`.
fn summary_cap(max_output_tokens: Option<u32>) -> u32 {
    max_output_tokens
        .filter(|&n| n > 0)
        .map_or(COMPACT_MAX_OUTPUT_TOKENS, |n| {
            n.min(COMPACT_MAX_OUTPUT_TOKENS)
        })
}

/// Runs one summary request (head + summary-request message), retrying transient failures. An
/// overflow returns immediately so the caller can split the input.
async fn stream_summary(
    ctx: &Ctx,
    p: &dyn Provider,
    max_out: u32,
    head: &[Message],
    non_streaming: bool,
    report: &(dyn Fn(&Ctx, Usage) + Send + Sync),
) -> Result<String> {
    let mut messages = Vec::with_capacity(head.len() + 1);
    messages.extend_from_slice(head);
    messages.push(Message::user_text(COMPACT_PROMPT));
    let req = CompletionRequest {
        system: vec![SUMMARY_SYSTEM_PROMPT.to_owned()],
        messages,
        max_tokens: Some(max_out),
        thinking: Some("disabled".to_owned()),
        ..CompletionRequest::default()
    };
    request_text(ctx, p, &req, non_streaming, report).await
}

/// Runs `req` to a completed text reply, retrying transient failures. An overflow returns
/// immediately.
async fn request_text(
    ctx: &Ctx,
    p: &dyn Provider,
    req: &CompletionRequest,
    non_streaming: bool,
    report: &(dyn Fn(&Ctx, Usage) + Send + Sync),
) -> Result<String> {
    let mut attempt = 1;
    loop {
        ctx.check()?;
        let result: Result<String> = if non_streaming {
            p.complete(ctx, req.clone())
                .await
                .map_err(CompactionError::Llm)
                .and_then(|c| {
                    report(ctx, c.usage);
                    completed(&c.message, &c.stop_reason)
                })
        } else {
            let mut acc = Accumulator::new();
            let mut events = p.stream(ctx, req.clone());
            let mut failed = None;
            let mut stopped = false;
            while let Some(item) = events.next().await {
                match item {
                    Ok(ev) => {
                        stopped |= ev.is_stop();
                        acc.add_owned(ev);
                    }
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
            let (message, reason, usage) = acc.finish();
            report(ctx, usage);
            match failed {
                Some(e) => Err(CompactionError::Llm(e)),
                None if !stopped => Err(CompactionError::Summarizer(
                    "summary stream ended before stop".into(),
                )),
                None => completed(&message, &reason),
            }
        };
        let err = match result {
            Ok(text) => return Ok(text),
            Err(err) => err,
        };
        // An overflow is the caller's to split: do not burn streaming retries on it.
        if err.as_ctx_error().is_some() || is_overflow(&err) || attempt == MAX_STREAMING_RETRIES {
            return Err(err);
        }
        attempt += 1;
    }
}

fn completed(message: &Message, reason: &str) -> Result<String> {
    if !matches!(reason, "end_turn" | "stop" | "stop_sequence") {
        return Err(CompactionError::Summarizer(format!(
            "summary stopped: {reason}"
        )));
    }
    Ok(message.text())
}

/// One group per API round trip, starting a new group at each assistant message; the first group
/// holds any leading preamble.
fn group_by_api_round(msgs: &[Message]) -> Vec<&[Message]> {
    let mut groups = Vec::new();
    let mut start = 0;
    for (i, m) in msgs.iter().enumerate() {
        if m.role.is_assistant() && i > start {
            groups.push(&msgs[start..i]);
            start = i;
        }
    }
    if start < msgs.len() {
        groups.push(&msgs[start..]);
    }
    groups
}

/// Strips the `<analysis>` scratchpad, unwraps `<summary>` under a `"Summary:"` header, and
/// collapses blank-line runs.
fn format_compact_summary(raw: &str) -> String {
    let stripped = ANALYSIS_RE.replace_all(raw, "");
    let body = if let Some(m) = SUMMARY_RE.captures(&stripped) {
        let inner = m.get(1).map_or("", |g| g.as_str()).trim();
        Cow::Owned(format!("Summary:\n{inner}"))
    } else {
        stripped
    };
    BLANK_RE.replace_all(&body, "\n\n").trim().to_owned()
}

/// Standalone handoff without a scratchpad or XML response envelope.
const COMPACT_PROMPT: &str = r#"<critical>
Write a handoff document for another instance of yourself.
The handoff MUST be sufficient for seamless continuation without access to this conversation.
Do not call tools. Output ONLY the handoff document. No preamble, no commentary, no wrapper text.
</critical>

<instruction>
Capture exact technical state, not abstractions.
- File paths, symbol names, commands run
- Test results, observed failures
- Decisions made
- Partial work affecting the next step
Register: address the successor directly in the imperative ("Fix X", "Run Y") — never first person ("I need to…", "my attempt…").
The handoff mechanism is invisible to the document: NEVER list writing, generating, or delivering a handoff/summary/context document as progress or a next step. Progress and Next Steps cover the user's task only.
</instruction>

<output>
Use exactly this structure:

## Goal
[What the user is trying to accomplish]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned]

## Progress
### Done
- [x] [Completed tasks with specifics]

### In Progress
- [ ] [Current work if any]

### Pending
- [ ] [Tasks mentioned but not started]

## Key Decisions
- **[Decision]**: [Rationale]

## Critical Context
- Code snippets, file paths, function/type names, error messages, data essential to continue
- Repository state if relevant

## Next Steps
1. [What should happen next]
</output>"#;

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use futures::executor::block_on;
    use futures::future::BoxFuture;
    use noruma_llm::context::{BoxStream, CtxError};
    use noruma_llm::error::{LlmError, Result as LlmResult};
    use noruma_llm::provider::Completion;
    use noruma_llm::types::{ContentBlock, Role, StreamEvent};

    use super::*;

    /// Records each request; the first `fail_n` calls fail with `fail_err`, the rest stream
    /// `reply`.
    struct Capture {
        reqs: Mutex<Vec<CompletionRequest>>,
        reply: String,
        fail_n: usize,
        fail_err: &'static str,
        reason: Option<&'static str>,
    }

    fn capture(reply: &str, fail_n: usize, fail_err: &'static str) -> Arc<Capture> {
        Arc::new(Capture {
            reqs: Mutex::new(Vec::new()),
            reply: reply.to_owned(),
            fail_n,
            fail_err,
            reason: Some("end_turn"),
        })
    }

    impl Capture {
        fn reqs(&self) -> Vec<CompletionRequest> {
            self.reqs.lock().expect("capture lock").clone()
        }
    }

    impl Provider for Capture {
        fn stream(&self, _ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
            let mut reqs = self.reqs.lock().expect("capture lock");
            reqs.push(req);
            let items: Vec<LlmResult<StreamEvent>> = if reqs.len() <= self.fail_n {
                vec![Err(LlmError::message(self.fail_err))]
            } else if self.reason.is_none() {
                vec![Ok(StreamEvent::TextDelta(self.reply.clone()))]
            } else {
                vec![
                    Ok(StreamEvent::TextDelta(self.reply.clone())),
                    Ok(StreamEvent::MessageDelta {
                        stop_reason: self.reason.map(str::to_owned),
                        usage: Default::default(),
                    }),
                    Ok(StreamEvent::MessageStop),
                ]
            };
            futures::stream::iter(items).boxed()
        }

        fn complete<'a>(
            &'a self,
            ctx: &'a Ctx,
            req: CompletionRequest,
        ) -> BoxFuture<'a, LlmResult<Completion>> {
            Box::pin(async move {
                let mut acc = Accumulator::new();
                let mut events = self.stream(ctx, req);
                while let Some(ev) = events.next().await {
                    acc.add_owned(ev?);
                }
                let (message, stop_reason, usage) = acc.finish();
                Ok(Completion {
                    message,
                    stop_reason,
                    usage,
                })
            })
        }
    }

    const PTL: &str = "prompt is too long";

    fn rounds() -> Vec<Message> {
        vec![
            Message::user_text("u0"),
            Message::assistant_text("a1"),
            Message::user_text("u1"),
            Message::assistant_text("a2"),
        ]
    }

    fn summarize(p: &Arc<Capture>, max_out: Option<u32>, msgs: &[Message]) -> Result<String> {
        summarize_in(&Ctx::background(), p, max_out, msgs, false)
    }

    fn summarize_in(
        ctx: &Ctx,
        p: &Arc<Capture>,
        max_out: Option<u32>,
        msgs: &[Message],
        non_streaming: bool,
    ) -> Result<String> {
        let s = provider_summarizer(Arc::clone(p) as Arc<dyn Provider>, max_out, non_streaming);
        block_on(s(ctx, msgs))
    }

    #[test]
    fn format_compact_summary_cases() {
        let raw =
            "<analysis>\nscratch thoughts\n</analysis>\n\n<summary>\nThe outcome.\n</summary>";
        assert_eq!(format_compact_summary(raw), "Summary:\nThe outcome.");
        for (name, input, want) in [
            ("plain passthrough", "just text", "just text"),
            (
                "analysis stripped",
                "<analysis>secret</analysis>\nHello",
                "Hello",
            ),
            (
                "summary extracted",
                "before <summary>THE BODY</summary> after",
                "Summary:\nTHE BODY",
            ),
            (
                "multiline analysis then summary",
                "<analysis>l1\nl2</analysis>\n<summary>ok</summary>",
                "Summary:\nok",
            ),
            (
                "blank lines collapsed",
                "<summary>a\n\n\n\nb</summary>",
                "Summary:\na\n\nb",
            ),
            ("unicode space trimmed", "\u{a0}text\u{2028}", "text"),
        ] {
            assert_eq!(format_compact_summary(input), want, "{name}");
        }
    }

    #[test]
    fn group_by_api_round_shapes() {
        let (u, a) = (Message::user_text("u"), Message::assistant_text("a"));
        for (name, input, want) in [
            ("empty", vec![], 0),
            ("one user", vec![u.clone()], 1),
            ("two user", vec![u.clone(), u.clone()], 1),
            ("one assistant", vec![a.clone()], 1),
            ("assistant then user", vec![a.clone(), u.clone()], 1),
            ("user then assistant", vec![u.clone(), a.clone()], 2),
            (
                "alternating",
                vec![u.clone(), a.clone(), u.clone(), a.clone()],
                3,
            ),
            ("consecutive assistants", vec![a.clone(), a.clone()], 2),
        ] {
            assert_eq!(group_by_api_round(&input).len(), want, "{name}");
        }
    }

    #[test]
    fn rejects_unusable_summary_in_both_modes() {
        for sync in [false, true] {
            for reason in [None, Some("max_tokens"), Some("tool_use"), Some("")] {
                let mut p = capture("partial", 0, PTL);
                Arc::get_mut(&mut p).unwrap().reason = reason;
                let mut c = crate::Compactor::new(
                    crate::Config {
                        keep_recent: 1,
                        ..Default::default()
                    },
                    Some(provider_summarizer(p, None, sync)),
                );
                let msgs = vec![
                    Message::user_text("old".repeat(500)),
                    Message::user_text("tail"),
                ];
                let out = block_on(c.pre(&Ctx::background(), msgs.clone(), 200_000));
                assert_eq!(out, msgs, "{sync} {reason:?}");
            }
            for raw in [
                "",
                "<analysis>only</analysis>",
                "<summary>  </summary>",
                "<summary>partial",
            ] {
                assert!(
                    summarize_in(
                        &Ctx::background(),
                        &capture(raw, 0, PTL),
                        None,
                        &rounds(),
                        sync
                    )
                    .is_err()
                );
            }
            assert_eq!(
                summarize_in(
                    &Ctx::background(),
                    &capture("plain", 0, PTL),
                    None,
                    &rounds(),
                    sync
                )
                .unwrap(),
                "plain"
            );
        }
    }

    #[test]
    fn metered_handoff_replays_live_request() {
        const DOC: &str = "## Goal\nShip it\n\n## Next Steps\n1. Run tests";
        let live = CompletionRequest {
            system: vec!["SYS".into()],
            tools: vec![noruma_llm::types::ToolSchema {
                name: "Read".into(),
                ..Default::default()
            }],
            messages: vec![Message::user_text("<system-reminder>r</system-reminder>")],
            thinking_level: Some(noruma_llm::thinking::ThinkingLevel::High),
            session_id: Some("s1".into()),
            max_tokens: Some(64_000),
            ..CompletionRequest::default()
        };
        let history = [Message::user_text("hello"), Message::assistant_text("hi")];
        let run = |p: &Arc<Capture>, sync: bool| {
            let h = metered_handoff(Arc::clone(p) as Arc<dyn Provider>, None, sync, |_, _| {});
            block_on(h(&Ctx::background(), &live, &history))
        };
        for sync in [false, true] {
            let p = capture(&format!("\n{DOC}\n"), 0, PTL);
            assert_eq!(run(&p, sync).unwrap(), DOC, "{sync}");
            let reqs = p.reqs();
            assert_eq!(reqs.len(), 1, "{sync}");
            let req = &reqs[0];
            assert_eq!(req.system, live.system, "{sync}");
            assert_eq!(req.tools, live.tools, "{sync}");
            assert_eq!(req.thinking_level, live.thinking_level, "{sync}");
            assert_eq!(req.session_id, live.session_id, "{sync}");
            assert_eq!(req.thinking, None, "{sync}");
            assert_eq!(req.tool_choice, None, "{sync}");
            assert_eq!(req.max_tokens, Some(COMPACT_MAX_OUTPUT_TOKENS), "{sync}");
            assert_eq!(req.messages.len(), 4, "{sync}");
            assert_eq!(req.messages[0], live.messages[0], "{sync}");
            assert_eq!(req.messages[1..3], history, "{sync}");
            let prompt = req.messages[3].text();
            assert!(prompt.contains("Write a handoff document"), "{sync}");
            assert!(prompt.contains("Additional focus"), "{sync}");

            assert!(run(&capture("Just notes", 0, PTL), sync).is_err(), "{sync}");
            let mut p = capture(DOC, 0, PTL);
            Arc::get_mut(&mut p).unwrap().reason = Some("tool_use");
            assert!(run(&p, sync).is_err(), "{sync}");
        }
    }

    #[test]
    fn pair_for_replay_drops_dangling() {
        let msgs = [
            Message::new(
                Role::Assistant,
                vec![ContentBlock::tool_use("x", "Read", None)],
            ),
            Message::user_text("keep me"),
            Message::new(
                Role::User,
                vec![ContentBlock::tool_result_text("y", "orphan", false)],
            ),
        ];
        let out = pair_tool_blocks(&msgs);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text(), "keep me");

        let paired = [
            Message::user_text("q"),
            Message::new(
                Role::Assistant,
                vec![ContentBlock::tool_use("a", "Read", None)],
            ),
            Message::new(
                Role::User,
                vec![ContentBlock::tool_result_text("a", "body", false)],
            ),
            Message::assistant_text("done"),
        ];
        assert_eq!(pair_tool_blocks(&paired).len(), 4);

        let sibling = [Message::new(
            Role::User,
            vec![
                ContentBlock::text("keep"),
                ContentBlock::tool_result_text("gone", "x", false),
            ],
        )];
        let out = pair_tool_blocks(&sibling);
        assert_eq!((out.len(), out[0].blocks().len()), (1, 1));
        assert_eq!(out[0].blocks()[0].as_text(), Some("keep"));
    }

    #[test]
    fn provider_summarizer_replays_real_messages() {
        let p = capture("<summary>DONE</summary>", 0, PTL);
        let got = summarize(
            &p,
            Some(8000),
            &[Message::user_text("hello"), Message::assistant_text("hi")],
        )
        .expect("summary");
        assert_eq!(got, "Summary:\nDONE");
        let reqs = p.reqs();
        assert_eq!(reqs.len(), 1);
        let req = &reqs[0];
        assert_eq!(req.thinking.as_deref(), Some("disabled"));
        assert_eq!(req.max_tokens, Some(8000));
        assert_eq!(req.system, [SUMMARY_SYSTEM_PROMPT]);
        assert_eq!(req.messages.len(), 3);
        assert_eq!(req.messages[0].text(), "hello");
        assert!(req.messages[2].text().contains("Write a handoff document"));

        // Non-streaming path uses Provider::complete.
        let p2 = capture("<summary>COMPLETE</summary>", 0, PTL);
        let got2 = summarize_in(
            &Ctx::background(),
            &p2,
            Some(4000),
            &[Message::user_text("hi")],
            true,
        )
        .expect("non-streaming summary");
        assert_eq!(got2, "Summary:\nCOMPLETE");
    }

    #[test]
    fn provider_summarizer_max_out_cap() {
        for (mo, want) in [
            (None, 20_000),
            (Some(0), 20_000),
            (Some(8_000), 8_000),
            (Some(20_000), 20_000),
            (Some(25_000), 20_000),
            (Some(19_999), 19_999),
        ] {
            let p = capture("<summary>x</summary>", 0, PTL);
            summarize(&p, mo, &[Message::user_text("hi")]).expect("summary");
            assert_eq!(p.reqs()[0].max_tokens, Some(want), "mo={mo:?}");
        }
    }

    #[test]
    fn provider_summarizer_ptl_retry() {
        let p = capture("<summary>OK</summary>", 1, PTL);
        assert_eq!(
            summarize(&p, None, &rounds()).expect("summary"),
            "Summary:\nOK\n\nSummary:\nOK"
        );
        let reqs = p.reqs();
        assert_eq!(reqs.len(), 3);
        let replay: Vec<_> = reqs[1..]
            .iter()
            .flat_map(|r| &r.messages[..r.messages.len() - 1])
            .cloned()
            .collect();
        assert_eq!(replay, rounds());
    }

    #[test]
    fn provider_summarizer_streaming_retry_and_surfacing() {
        let p = capture("<summary>R</summary>", 1, "network blip");
        assert_eq!(
            summarize(&p, None, &[Message::user_text("hi")]).expect("summary"),
            "Summary:\nR"
        );
        assert_eq!(p.reqs().len(), 2);

        let p = capture("x", 99, "boom");
        let err = summarize(&p, None, &[Message::user_text("hi")]).expect_err("boom surfaces");
        assert_eq!(err.to_string(), "boom");
        assert_eq!(p.reqs().len(), MAX_STREAMING_RETRIES);
    }

    #[test]
    fn provider_summarizer_context_cancelled() {
        let (ctx, cancel) = Ctx::background().with_cancel();
        cancel.cancel();
        let p = capture("x", 0, PTL);
        let err = summarize_in(&ctx, &p, None, &[Message::user_text("hi")], false)
            .expect_err("cancelled");
        assert!(matches!(err, CompactionError::Ctx(CtxError::Canceled)));
        assert_eq!(err.as_ctx_error(), Some(CtxError::Canceled));
        assert!(err.is_canceled());
        assert!(p.reqs().is_empty());
    }

    #[test]
    fn provider_summarizer_ptl_exhausts() {
        let p = capture("", 999, PTL);
        let err = summarize(&p, None, &rounds()).expect_err("overflow surfaces");
        assert!(is_overflow(&err));
        assert!(p.reqs().len() >= 2);
    }
}
