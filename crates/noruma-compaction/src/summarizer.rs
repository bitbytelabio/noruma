//! Port of `compaction/summarizer.go`: [`provider_summarizer`], a [`Summarizer`] backed by a
//! [`Provider`]. It replays the real conversation (not a rendered transcript) followed by the
//! summary-request message, with thinking disabled and output capped at
//! min(20000, max output tokens); it retries transient stream failures and, when the summary
//! request itself overflows, drops the oldest API rounds and retries.

use std::collections::HashSet;
use std::sync::{Arc, LazyLock};

use futures::StreamExt as _;
use noruma_llm::accumulate::Accumulator;
use noruma_llm::context::{Ctx, Error};
use noruma_llm::provider::Provider;
use noruma_llm::types::{
    BLOCK_TEXT, BLOCK_TOOL_RESULT, BLOCK_TOOL_USE, CompletionRequest, ContentBlock, Message,
    ROLE_ASSISTANT, ROLE_USER, user_text,
};
use regex::Regex;

use super::compaction::{Summarizer, is_overflow, new_summarizer};

/// `compactMaxOutputTokens` (claude-code COMPACT_MAX_OUTPUT_TOKENS).
const COMPACT_MAX_OUTPUT_TOKENS: i64 = 20_000;
/// `maxPTLRetries`: head truncations after the summary request overflows.
const MAX_PTL_RETRIES: usize = 3;
/// `maxStreamingRetries`: attempts per summary request on transient failures.
const MAX_STREAMING_RETRIES: usize = 2;
/// `ptlRetryMarker`: leads a truncated head that would otherwise start with the assistant.
const PTL_RETRY_MARKER: &str = "[earlier conversation truncated for compaction retry]";
/// `summarySystemPrompt` (claude-code streamCompactSummary fallback path).
const SUMMARY_SYSTEM_PROMPT: &str =
    "You are a helpful AI assistant tasked with summarizing conversations.";

/// `ProviderSummarizer`: summaries from `p`, output capped at min(20000, `max_output_tokens`)
/// (a non-positive value keeps 20000); `non_streaming` uses `Provider::complete`.
pub fn provider_summarizer(
    p: Arc<dyn Provider>,
    max_output_tokens: i64,
    non_streaming: bool,
) -> Summarizer {
    let max_out = if max_output_tokens > 0 && max_output_tokens < COMPACT_MAX_OUTPUT_TOKENS {
        max_output_tokens
    } else {
        COMPACT_MAX_OUTPUT_TOKENS
    };
    new_summarizer(move |ctx, msgs| {
        let p = Arc::clone(&p);
        Box::pin(async move {
            let mut work = pair_for_replay(msgs);
            let mut attempt = 0;
            loop {
                let err = match stream_summary(ctx, p.as_ref(), max_out, &work, non_streaming).await
                {
                    Ok(raw) => return Ok(format_compact_summary(&raw)),
                    Err(err) => err,
                };
                if !is_overflow(Some(err.as_ref())) || attempt == MAX_PTL_RETRIES {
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

/// `streamSummary`: one summary request (head + summary-request message), retrying
/// transient failures. An overflow returns at once so the caller can truncate.
async fn stream_summary(
    ctx: &Ctx,
    p: &dyn Provider,
    max_out: i64,
    head: &[Message],
    non_streaming: bool,
) -> Result<String, Error> {
    let mut messages = Vec::with_capacity(head.len() + 1);
    messages.extend_from_slice(head);
    messages.push(user_text(COMPACT_PROMPT));
    let req = CompletionRequest {
        system: vec![SUMMARY_SYSTEM_PROMPT.to_owned()],
        messages,
        max_tokens: max_out,
        thinking: "disabled".to_owned(),
        ..CompletionRequest::default()
    };
    let mut attempt = 1;
    loop {
        if let Some(e) = ctx.err() {
            return Err(Box::new(e));
        }
        let result = if non_streaming {
            p.complete(ctx, req.clone()).await.map(|c| c.message.text())
        } else {
            let mut acc = Accumulator::new();
            let mut events = p.stream(ctx, req.clone());
            let mut failed = None;
            while let Some(item) = events.next().await {
                match item {
                    Ok(ev) => acc.add(&ev),
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
            match failed {
                Some(e) => Err(e),
                None => Ok(acc.message().text()),
            }
        };
        let err = match result {
            Ok(text) => return Ok(text),
            Err(err) => err,
        };
        // An overflow is the caller's to truncate: do not burn streaming retries on it.
        if is_overflow(Some(err.as_ref())) || attempt == MAX_STREAMING_RETRIES {
            return Err(err);
        }
        attempt += 1;
    }
}

/// `pairForReplay`: drops dangling tool_use / tool_result blocks (the working-set boundary may
/// split a pair), then messages left empty.
fn pair_for_replay(msgs: &[Message]) -> Vec<Message> {
    let mut use_ids = HashSet::new();
    let mut res_ids = HashSet::new();
    for b in msgs.iter().flat_map(Message::blocks) {
        match b.r#type.as_str() {
            BLOCK_TOOL_USE => {
                use_ids.insert(b.id.as_str());
            }
            BLOCK_TOOL_RESULT => {
                res_ids.insert(b.tool_use_id.as_str());
            }
            _ => {}
        }
    }
    let paired = |b: &&ContentBlock| match b.r#type.as_str() {
        BLOCK_TOOL_USE => res_ids.contains(b.id.as_str()),
        BLOCK_TOOL_RESULT => use_ids.contains(b.tool_use_id.as_str()),
        _ => true,
    };
    msgs.iter()
        .filter_map(|m| {
            let nc: Vec<ContentBlock> = m.blocks().iter().filter(paired).cloned().collect();
            (!nc.is_empty()).then(|| Message::new(m.role.clone(), nc))
        })
        .collect()
}

/// `truncateHeadForPTLRetry`: strips a leading retry marker, drops floor(20%) of the oldest
/// API-round groups (at least one, keeping one) and re-prepends the marker when the rest
/// would start with the assistant. `None` when there is nothing to drop.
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
    if first.role == ROLE_ASSISTANT {
        sliced.insert(0, user_text(PTL_RETRY_MARKER));
    }
    Some(sliced)
}

fn is_ptl_marker(m: &Message) -> bool {
    m.role == ROLE_USER
        && matches!(m.blocks(), [b] if b.r#type == BLOCK_TEXT && b.text == PTL_RETRY_MARKER)
}

/// `groupByAPIRound`: one group per API round trip, a new group at each assistant message;
/// the first group holds any leading preamble.
fn group_by_api_round(msgs: &[Message]) -> Vec<&[Message]> {
    let mut groups = Vec::new();
    let mut start = 0;
    for (i, m) in msgs.iter().enumerate() {
        if m.role == ROLE_ASSISTANT && i > start {
            groups.push(&msgs[start..i]);
            start = i;
        }
    }
    if start < msgs.len() {
        groups.push(&msgs[start..]);
    }
    groups
}

/// Compiles one of this file's fixed patterns.
fn must_compile(pattern: &str) -> Regex {
    // INFALLIBLE: Go's regexp.MustCompile of the same constant patterns succeeds at init.
    Regex::new(pattern).expect("constant pattern compiles")
}

static ANALYSIS_RE: LazyLock<Regex> =
    LazyLock::new(|| must_compile(r"(?s)<analysis>.*?</analysis>"));
static SUMMARY_RE: LazyLock<Regex> =
    LazyLock::new(|| must_compile(r"(?s)<summary>(.*?)</summary>"));
static BLANK_RE: LazyLock<Regex> = LazyLock::new(|| must_compile(r"\n{2,}"));

/// `formatCompactSummary`: strips the `<analysis>` scratchpad, unwraps `<summary>` under a
/// "Summary:" header and collapses blank-line runs (Go string bytes in and out).
fn format_compact_summary(raw: &str) -> String {
    let mut s = ANALYSIS_RE.replace_all(raw, "").into_owned();
    if let Some(m) = SUMMARY_RE.captures(&s) {
        let body = m.get(1).map_or("", |g| g.as_str()).trim();
        s = format!("Summary:\n{body}");
    }
    BLANK_RE.replace_all(&s, "\n\n").trim().to_owned()
}

/// `compactPrompt`: NO_TOOLS_PREAMBLE + BASE_COMPACT_PROMPT + NO_TOOLS_TRAILER, the
/// summary-request user message (claude-code prompt.ts, verbatim).
const COMPACT_PROMPT: &str = concat!(
    // noToolsPreamble (prompt.ts:19-26)
    r#"CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.

- Do NOT use Read, Bash, Grep, Glob, Edit, Write, or ANY other tool.
- You already have all the context you need in the conversation above.
- Tool calls will be REJECTED and will waste your only turn — you will fail the task.
- Your entire response must be plain text: an <analysis> block followed by a <summary> block.

"#,
    // baseCompactPrompt (prompt.ts:61-143)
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
    // noToolsTrailer (prompt.ts:269-272)
    r#"

REMINDER: Do NOT call any tools. Respond with plain text only — an <analysis> block followed by a <summary> block. Tool calls will be rejected and you will fail the task."#,
);

/// Ports of Norma's `summarizer_helpers_test.go` and the summarizer half of `spec3_test.go`.
#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use futures::executor::block_on;
    use futures::future::BoxFuture;
    use noruma_llm::context::{BoxStream, CtxError, errorf};
    use noruma_llm::provider::Completion;
    use noruma_llm::types::{StreamEvent, se, text_block, tool_result_text};

    use super::*;

    /// `captureProvider`: records each request; the first `fail_n` calls fail with `fail_err`
    /// (an overflow by default), the others stream `reply`.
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
            let items: Vec<Result<StreamEvent, Error>> = if reqs.len() <= self.fail_n {
                vec![Err(errorf(self.fail_err))]
            } else {
                let mut delta = StreamEvent::of(se::TEXT_DELTA);
                delta.text.clone_from(&self.reply);
                vec![Ok(delta), Ok(StreamEvent::of(se::MESSAGE_STOP))]
            };
            futures::stream::iter(items).boxed()
        }

        fn complete<'a>(
            &'a self,
            ctx: &'a Ctx,
            req: CompletionRequest,
        ) -> BoxFuture<'a, Result<Completion, Error>> {
            Box::pin(async move {
                let mut acc = Accumulator::new();
                let mut events = self.stream(ctx, req);
                while let Some(ev) = events.next().await {
                    acc.add(&ev?);
                }
                Ok(Completion {
                    message: acc.message(),
                    stop_reason: acc.stop_reason,
                    usage: acc.usage,
                })
            })
        }
    }

    const PTL: &str = "prompt is too long";

    fn asst(s: &str) -> Message {
        Message::new(ROLE_ASSISTANT, vec![text_block(s)])
    }

    fn rounds() -> Vec<Message> {
        vec![user_text("u0"), asst("a1"), user_text("u1"), asst("a2")]
    }

    fn summarize(p: &Arc<Capture>, max_out: i64, msgs: &[Message]) -> Result<String, Error> {
        summarize_in(&Ctx::background(), p, max_out, msgs)
    }

    fn summarize_in(
        ctx: &Ctx,
        p: &Arc<Capture>,
        max_out: i64,
        msgs: &[Message],
    ) -> Result<String, Error> {
        let s = provider_summarizer(Arc::clone(p) as Arc<dyn Provider>, max_out, false);
        block_on(s(ctx, msgs))
    }

    fn text_of(m: &Message) -> String {
        m.text()
    }

    fn format(raw: &str) -> String {
        format_compact_summary(raw)
    }

    #[test]
    fn format_compact_summary_cases() {
        let raw =
            "<analysis>\nscratch thoughts\n</analysis>\n\n<summary>\nThe outcome.\n</summary>";
        assert_eq!(format(raw), "Summary:\nThe outcome.");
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
            assert_eq!(format(input), want, "{name}");
        }
    }

    #[test]
    fn group_by_api_round_shapes() {
        let (u, a) = (user_text("u"), asst("a"));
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
        assert_eq!(text_of(&out[0]), PTL_RETRY_MARKER);
        assert!(truncate_head_for_ptl_retry(&[user_text("solo")]).is_none());

        let mut ten = vec![user_text("u0")];
        ten.extend((0..9).map(|_| asst("a")));
        let out = truncate_head_for_ptl_retry(&ten).expect("10 groups truncate");
        assert_eq!(
            (text_of(&out[0]).as_str(), out.len()),
            (PTL_RETRY_MARKER, 9)
        );

        let out = truncate_head_for_ptl_retry(&[user_text("u"), asst("a")]).expect("2 groups");
        assert_eq!(
            (text_of(&out[0]).as_str(), out.len()),
            (PTL_RETRY_MARKER, 2)
        );

        let marked = [
            user_text(PTL_RETRY_MARKER),
            user_text("u"),
            asst("a"),
            user_text("u2"),
            asst("a2"),
        ];
        let out = truncate_head_for_ptl_retry(&marked).expect("truncates");
        assert_eq!(text_of(&out[0]), PTL_RETRY_MARKER);
        assert_ne!(text_of(&out[1]), PTL_RETRY_MARKER);
    }

    #[test]
    fn pair_for_replay_drops_dangling() {
        let use_block = |id: &str| ContentBlock {
            r#type: BLOCK_TOOL_USE.into(),
            id: id.into(),
            name: "Read".into(),
            ..ContentBlock::default()
        };
        let msgs = [
            Message::new(ROLE_ASSISTANT, vec![use_block("x")]),
            user_text("keep me"),
            Message::new(ROLE_USER, vec![tool_result_text("y", "orphan", false)]),
        ];
        let out = pair_for_replay(&msgs);
        assert_eq!(out.len(), 1);
        assert_eq!(text_of(&out[0]), "keep me");

        let paired = [
            user_text("q"),
            Message::new(ROLE_ASSISTANT, vec![use_block("a")]),
            Message::new(ROLE_USER, vec![tool_result_text("a", "body", false)]),
            asst("done"),
        ];
        assert_eq!(pair_for_replay(&paired).len(), 4);

        let sibling = [Message::new(
            ROLE_USER,
            vec![text_block("keep"), tool_result_text("gone", "x", false)],
        )];
        let out = pair_for_replay(&sibling);
        assert_eq!((out.len(), out[0].blocks().len()), (1, 1));
        assert_eq!(out[0].blocks()[0].text, "keep");
    }

    #[test]
    fn provider_summarizer_replays_real_messages() {
        let p = capture("<summary>DONE</summary>", 0, PTL);
        let got = summarize(&p, 8000, &[user_text("hello"), asst("hi")]).expect("summary");
        assert_eq!(got, "Summary:\nDONE");
        let reqs = p.reqs();
        assert_eq!(reqs.len(), 1);
        let req = &reqs[0];
        assert_eq!(req.thinking, "disabled");
        assert_eq!(req.max_tokens, 8000);
        assert_eq!(req.system, [SUMMARY_SYSTEM_PROMPT]);
        assert_eq!(req.messages.len(), 3);
        assert_eq!(text_of(&req.messages[0]), "hello");
        assert!(text_of(&req.messages[2]).starts_with("CRITICAL: Respond with TEXT ONLY"));
        assert!(COMPACT_PROMPT.ends_with("you will fail the task."));
    }

    #[test]
    fn provider_summarizer_max_out_cap() {
        for (mo, want) in [
            (0, 20_000),
            (8000, 8000),
            (20_000, 20_000),
            (25_000, 20_000),
            (19_999, 19_999),
        ] {
            let p = capture("<summary>x</summary>", 0, PTL);
            summarize(&p, mo, &[user_text("hi")]).expect("summary");
            assert_eq!(p.reqs()[0].max_tokens, want, "mo={mo}");
        }
    }

    #[test]
    fn provider_summarizer_ptl_retry() {
        let p = capture("<summary>OK</summary>", 1, PTL);
        assert_eq!(
            summarize(&p, 0, &rounds()).expect("summary"),
            "Summary:\nOK"
        );
        let reqs = p.reqs();
        assert_eq!(reqs.len(), 2);
        assert_eq!(text_of(&reqs[1].messages[0]), PTL_RETRY_MARKER);
        assert!(reqs[1].messages.iter().all(|m| text_of(m) != "u0"));
    }

    #[test]
    fn provider_summarizer_streaming_retry_and_surfacing() {
        let p = capture("<summary>R</summary>", 1, "network blip");
        assert_eq!(
            summarize(&p, 0, &[user_text("hi")]).expect("summary"),
            "Summary:\nR"
        );
        assert_eq!(p.reqs().len(), 2);

        let p = capture("x", 99, "boom");
        let err = summarize(&p, 0, &[user_text("hi")]).expect_err("boom surfaces");
        assert_eq!(err.to_string(), "boom");
        assert_eq!(p.reqs().len(), MAX_STREAMING_RETRIES);
    }

    #[test]
    fn provider_summarizer_context_cancelled() {
        let (ctx, cancel) = Ctx::background().with_cancel();
        cancel.cancel();
        let p = capture("x", 0, PTL);
        let err = summarize_in(&ctx, &p, 0, &[user_text("hi")]).expect_err("cancelled");
        assert_eq!(err.downcast_ref::<CtxError>(), Some(&CtxError::Canceled));
        assert!(p.reqs().is_empty());
    }

    #[test]
    fn provider_summarizer_ptl_exhausts() {
        let p = capture("", 999, PTL);
        let err = summarize(&p, 0, &rounds()).expect_err("overflow surfaces");
        assert!(is_overflow(Some(err.as_ref())));
        assert!(p.reqs().len() >= 2);
    }
}
