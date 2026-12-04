//! [`provider_summarizer`], a [`Summarizer`] backed by an LLM [`Provider`].
//!
//! Replays the real conversation (not a rendered transcript) followed by the summary-request
//! message, with thinking disabled and output capped at `min(20_000, max_output_tokens)`; retries
//! transient stream failures and, when the summary request itself overflows, drops the oldest API
//! rounds and retries.

use std::borrow::Cow;
use std::sync::{Arc, LazyLock};

use futures::StreamExt as _;
use noruma_llm::accumulate::Accumulator;
use noruma_llm::boundary::pair_tool_blocks;
use noruma_llm::context::Ctx;
use noruma_llm::provider::Provider;
use noruma_llm::types::{CompletionRequest, ContentBlock, Message};
use regex::Regex;

use crate::compaction::{Summarizer, is_overflow, summarizer};
use crate::error::{CompactionError, Result};

/// Maximum output tokens for compaction summaries.
const COMPACT_MAX_OUTPUT_TOKENS: u32 = 20_000;
/// Head truncations after the summary request overflows.
const MAX_PTL_RETRIES: usize = 3;
/// Attempts per summary request on transient failures.
const MAX_STREAMING_RETRIES: usize = 2;
/// Leads a truncated head that would otherwise start with the assistant.
const PTL_RETRY_MARKER: &str = "[earlier conversation truncated for compaction retry]";
/// System prompt for compaction summary generation.
const SUMMARY_SYSTEM_PROMPT: &str =
    "You are a helpful AI assistant tasked with summarizing conversations.";

static ANALYSIS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<analysis>.*?</analysis>").expect("valid static analysis regex")
});
static SUMMARY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<summary>(.*?)</summary>").expect("valid static summary regex")
});
static BLANK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\n{2,}").expect("valid static blank-line regex"));

/// Builds a [`Summarizer`] backed by `p`, with output capped at `min(20_000, max_output_tokens)`
/// (`None` or `Some(0)` uses `20_000`). Set `non_streaming` to use [`Provider::complete`].
#[must_use]
pub fn provider_summarizer(
    p: Arc<dyn Provider>,
    max_output_tokens: Option<u32>,
    non_streaming: bool,
) -> Summarizer {
    let max_out = max_output_tokens
        .filter(|&n| n > 0)
        .map_or(COMPACT_MAX_OUTPUT_TOKENS, |n| {
            n.min(COMPACT_MAX_OUTPUT_TOKENS)
        });
    summarizer(move |ctx, msgs| {
        let p = Arc::clone(&p);
        Box::pin(async move {
            let mut work = pair_tool_blocks(msgs);
            let mut attempt = 0;
            loop {
                let err = match stream_summary(ctx, p.as_ref(), max_out, &work, non_streaming).await
                {
                    Ok(raw) => return Ok(format_compact_summary(&raw)),
                    Err(err) => err,
                };
                if !is_overflow(&err) || attempt == MAX_PTL_RETRIES {
                    return Err(err);
                }
                match truncate_head_for_ptl_retry(&work) {
                    Some(truncated) => work = truncated,
                    None => return Err(err),
                }
                attempt += 1;
            }
        })
    })
}

/// Runs one summary request (head + summary-request message), retrying transient failures. An
/// overflow returns immediately so the caller can truncate.
async fn stream_summary(
    ctx: &Ctx,
    p: &dyn Provider,
    max_out: u32,
    head: &[Message],
    non_streaming: bool,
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
    let mut attempt = 1;
    loop {
        ctx.check()?;
        let result: Result<String> = if non_streaming {
            p.complete(ctx, req.clone())
                .await
                .map(|c| c.message.text())
                .map_err(CompactionError::Llm)
        } else {
            let mut acc = Accumulator::new();
            let mut events = p.stream(ctx, req.clone());
            let mut failed = None;
            while let Some(item) = events.next().await {
                match item {
                    Ok(ev) => acc.add_owned(ev),
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
            match failed {
                Some(e) => Err(CompactionError::Llm(e)),
                None => Ok(acc.into_message().text()),
            }
        };
        let err = match result {
            Ok(text) => return Ok(text),
            Err(err) => err,
        };
        // An overflow is the caller's to truncate: do not burn streaming retries on it.
        if is_overflow(&err) || attempt == MAX_STREAMING_RETRIES {
            return Err(err);
        }
        attempt += 1;
    }
}

/// Strips a leading retry marker, drops `floor(20%)` of the oldest API-round groups (at least one,
/// keeping one), and re-prepends the marker when the remainder would start with the assistant.
/// Returns `None` when there is nothing to drop.
fn truncate_head_for_ptl_retry(msgs: &[Message]) -> Option<Vec<Message>> {
    let input = match msgs.split_first() {
        Some((first, rest)) if is_ptl_marker(first) => rest,
        _ => msgs,
    };
    let groups = group_by_api_round(input);
    if groups.len() < 2 {
        return None;
    }
    let drop = (groups.len() / 5).max(1).min(groups.len() - 1);
    let mut sliced: Vec<Message> = groups[drop..].concat();
    let first = sliced.first()?;
    if first.role.is_assistant() {
        sliced.insert(0, Message::user_text(PTL_RETRY_MARKER));
    }
    Some(sliced)
}

fn is_ptl_marker(m: &Message) -> bool {
    m.role.is_user()
        && matches!(m.blocks(), [ContentBlock::Text { text }] if text == PTL_RETRY_MARKER)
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

/// Summary-request user message (no-tools preamble + base compact prompt + no-tools trailer).
const COMPACT_PROMPT: &str = concat!(
    r#"CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.

- Do NOT use Read, Bash, Grep, Glob, Edit, Write, or ANY other tool.
- You already have all the context you need in the conversation above.
- Tool calls will be REJECTED and will waste your only turn — you will fail the task.
- Your entire response must be plain text: an <analysis> block followed by a <summary> block.

"#,
    r#"Your task is to create a detailed summary of the conversation so far, paying close attention to the user's explicit requests and your previous actions.
This summary should be thorough in capturing technical details, code patterns, and architectural decisions that would be essential for continuing development work without losing context.

Before providing your final summary, wrap your analysis in <analysis> tags to organize your thoughts and ensure you've covered all necessary points. In your analysis process:

1. Chronologically analyze each message and section of the conversation. For each section thoroughly identify:
   - The user's explicit requests and intents
   - Your approach to addressing the user's requests
   - Key decisions, technical concepts and code patterns
   - Specific details like:
     - file names
     - full code snippets
     - function signatures
     - file edits
   - Errors that you ran into and how you fixed them
   - Pay special attention to specific user feedback that you received, especially if the user told you to do something differently.
2. Double-check for technical accuracy and completeness, addressing each required element thoroughly.

Your summary should include the following sections:

1. Primary Request and Intent: Capture all of the user's explicit requests and intents in detail
2. Key Technical Concepts: List all important technical concepts, technologies, and frameworks discussed.
3. Files and Code Sections: Enumerate specific files and code sections examined, modified, or created. Pay special attention to the most recent messages and include full code snippets where applicable and include a summary of why this file read or edit is important.
4. Errors and fixes: List all errors that you ran into, and how you fixed them. Pay special attention to specific user feedback that you received, especially if the user told you to do something differently.
5. Problem Solving: Document problems solved and any ongoing troubleshooting efforts.
6. All user messages: List ALL user messages that are not tool results. These are critical for understanding the users' feedback and changing intent.
7. Pending Tasks: Outline any pending tasks that you have explicitly been asked to work on.
8. Current Work: Describe in detail precisely what was being worked on immediately before this summary request, paying special attention to the most recent messages from both user and assistant. Include file names and code snippets where applicable.
9. Optional Next Step: List the next step that you will take that is related to the most recent work you were doing. IMPORTANT: ensure that this step is DIRECTLY in line with the user's most recent explicit requests, and the task you were working on immediately before this summary request. If your last task was concluded, then only list next steps if they are explicitly in line with the users request. Do not start on tangential requests or really old requests that were already completed without confirming with the user first.
                       If there is a next step, include direct quotes from the most recent conversation showing exactly what task you were working on and where you left off. This should be verbatim to ensure there's no drift in task interpretation.

Here's an example of how your output should be structured:

<example>
<analysis>
[Your thought process, ensuring all points are covered thoroughly and accurately]
</analysis>

<summary>
1. Primary Request and Intent:
   [Detailed description]

2. Key Technical Concepts:
   - [Concept 1]
   - [Concept 2]
   - [...]

3. Files and Code Sections:
   - [File Name 1]
      - [Summary of why this file is important]
      - [Summary of the changes made to this file, if any]
      - [Important Code Snippet]
   - [File Name 2]
      - [Important Code Snippet]
   - [...]

4. Errors and fixes:
    - [Detailed description of error 1]:
      - [How you fixed the error]
      - [User feedback on the error if any]
    - [...]

5. Problem Solving:
   [Description of solved problems and ongoing troubleshooting]

6. All user messages:
    - [Detailed non tool use user message]
    - [...]

7. Pending Tasks:
   - [Task 1]
   - [Task 2]
   - [...]

8. Current Work:
   [Precise description of current work]

9. Optional Next Step:
   [Optional Next step to take]

</summary>
</example>

Please provide your summary based on the conversation so far, following this structure and ensuring precision and thoroughness in your response.

There may be additional summarization instructions provided in the included context. If so, remember to follow these instructions when creating the above summary. Examples of instructions include:
<example>
## Compact Instructions
When summarizing the conversation focus on typescript code changes and also remember the mistakes you made and how you fixed them.
</example>

<example>
# Summary instructions
When you are using compact - please focus on test output and code changes. Include file reads verbatim.
</example>"#,
    r#"

REMINDER: Do NOT call any tools. Respond with plain text only — an <analysis> block followed by a <summary> block. Tool calls will be rejected and you will fail the task."#,
);

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use futures::executor::block_on;
    use futures::future::BoxFuture;
    use noruma_llm::context::{BoxStream, CtxError};
    use noruma_llm::error::{LlmError, Result as LlmResult};
    use noruma_llm::provider::Completion;
    use noruma_llm::types::{Role, StreamEvent};

    use super::*;

    /// Records each request; the first `fail_n` calls fail with `fail_err`, the rest stream
    /// `reply`.
    struct Capture {
        reqs: Mutex<Vec<CompletionRequest>>,
        reply: String,
        fail_n: usize,
        fail_err: &'static str,
    }

    fn capture(reply: &str, fail_n: usize, fail_err: &'static str) -> Arc<Capture> {
        Arc::new(Capture {
            reqs: Mutex::new(Vec::new()),
            reply: reply.to_owned(),
            fail_n,
            fail_err,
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
            } else {
                vec![
                    Ok(StreamEvent::TextDelta(self.reply.clone())),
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
    fn truncate_head_for_ptl_retry_shapes() {
        let out = truncate_head_for_ptl_retry(&rounds()).expect("3 groups truncate");
        assert_eq!(out[0].text(), PTL_RETRY_MARKER);
        assert!(truncate_head_for_ptl_retry(&[Message::user_text("solo")]).is_none());

        let mut ten = vec![Message::user_text("u0")];
        ten.extend((0..9).map(|_| Message::assistant_text("a")));
        let out = truncate_head_for_ptl_retry(&ten).expect("10 groups truncate");
        assert_eq!((out[0].text().as_str(), out.len()), (PTL_RETRY_MARKER, 9));

        let out =
            truncate_head_for_ptl_retry(&[Message::user_text("u"), Message::assistant_text("a")])
                .expect("2 groups");
        assert_eq!((out[0].text().as_str(), out.len()), (PTL_RETRY_MARKER, 2));

        let marked = [
            Message::user_text(PTL_RETRY_MARKER),
            Message::user_text("u"),
            Message::assistant_text("a"),
            Message::user_text("u2"),
            Message::assistant_text("a2"),
        ];
        let out = truncate_head_for_ptl_retry(&marked).expect("truncates");
        assert_eq!(out[0].text(), PTL_RETRY_MARKER);
        assert_ne!(out[1].text(), PTL_RETRY_MARKER);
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
        assert!(
            req.messages[2]
                .text()
                .starts_with("CRITICAL: Respond with TEXT ONLY")
        );
        assert!(COMPACT_PROMPT.ends_with("you will fail the task."));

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
            "Summary:\nOK"
        );
        let reqs = p.reqs();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[1].messages[0].text(), PTL_RETRY_MARKER);
        assert!(reqs[1].messages.iter().all(|m| m.text() != "u0"));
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
