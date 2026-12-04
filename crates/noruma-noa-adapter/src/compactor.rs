//! Harness `Compactor` adapter, `Compress` tool, and `enable` session wiring for NOA.

use std::error::Error as StdError;
use std::sync::{Arc, Mutex, MutexGuard};

use noruma_agentcore::Options as AgentOptions;
use noruma_compaction::compaction::is_overflow;
use noruma_harness::Compactor as HarnessCompactor;
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::{BLOCK_IMAGE, BLOCK_REDACTED_THINKING, ContentBlock, Message, text_block};
use noruma_noa::parse::{
    PARSE_CONTENT_NOT_LIST, PARSE_EMPTY_INPUT, PARSE_MISSING_CONTENT, PARSE_NO_VALID_RANGES,
    PARSE_TRUNCATED,
};
use noruma_noa::prompts::COMPRESS_TOOL_DESCRIPTION;
use noruma_noa::types::COMPRESS_TOOL_NAME;
use noruma_noa::{
    CompressParseDiagnostics, NO_RANGES_MESSAGE, PanelInput, Sections, build_system_prompt,
    compress_tool_schema, format_panel, parse_compress_args,
};
use noruma_permission::pipeline::{ALLOW, Decision};
use noruma_tool::schema::{Schema, Value};
use noruma_tool::tool::{Spec, Tool, ToolContext, ToolResult, build};
use serde_json::value::RawValue;

use super::guards::{OverflowState, parse_overflow_window};
use super::session::{ErrNoArchiveDir, Options, Session, new_session};

/// Wraps a [`Session`] as the harness's `Compactor` and `ContextView`.
pub struct Compactor {
    sess: Arc<Session>,
    overflow: Mutex<OverflowState>,
}

impl Compactor {
    pub fn new(sess: Arc<Session>) -> Compactor {
        Compactor {
            sess,
            overflow: Mutex::new(OverflowState::default()),
        }
    }

    pub fn session(&self) -> &Arc<Session> {
        &self.sess
    }

    fn overflow(&self) -> MutexGuard<'_, OverflowState> {
        self.overflow
            .lock()
            .unwrap_or_else(|e| panic!("noaadapter: overflow lock: {e}"))
    }

    pub fn pre_sync(&self, msgs: Vec<Message>, last_input_tokens: i64) -> Vec<Message> {
        if last_input_tokens > 0 {
            self.sess.note_provider_tokens(last_input_tokens);
        }
        msgs
    }

    pub fn is_overflow_err(&self, err: Option<&(dyn StdError + 'static)>) -> bool {
        let Some(err) = err else { return false };
        if !is_overflow(Some(err)) {
            return false;
        }
        self.overflow()
            .learn(parse_overflow_window(&err.to_string()));
        true
    }

    pub fn reactive_sync(&self, msgs: Vec<Message>) -> (Vec<Message>, bool) {
        let before = self.sess.sent_tokens();
        let floor = {
            let mut o = self.overflow();
            o.arm(self.sess.config().model_context_limit);
            o.armed_floor()
        };
        self.sess.set_emergency_floor(floor);
        let after = estimate_messages(&self.sess.view(&msgs));
        let shrank = before == 0 || after < before;
        let fits = floor == 0 || after <= floor;
        if !shrank || !fits {
            self.sess.set_emergency_floor(0);
            self.overflow().disarm();
            return (msgs, false);
        }
        (msgs, true)
    }
}

impl HarnessCompactor for Compactor {
    fn pre<'a>(
        &'a self,
        _ctx: &'a Ctx,
        msgs: Vec<Message>,
        last_input_tokens: i64,
    ) -> BoxFuture<'a, Vec<Message>> {
        let out = self.pre_sync(msgs, last_input_tokens);
        Box::pin(async move { out })
    }

    fn reactive<'a>(
        &'a self,
        _ctx: &'a Ctx,
        msgs: Vec<Message>,
    ) -> BoxFuture<'a, (Vec<Message>, bool)> {
        let out = self.reactive_sync(msgs);
        Box::pin(async move { out })
    }

    fn is_overflow(&self, err: &(dyn StdError + 'static)) -> bool {
        self.is_overflow_err(Some(err))
    }

    fn view(&self, _ctx: &Ctx, msgs: &[Message]) -> Option<Vec<Message>> {
        Some(self.sess.view(msgs))
    }
}

const IMAGE_ESTIMATED_TOKENS: i64 = 2000;

fn estimate_block(b: &ContentBlock) -> i64 {
    let q = |n: usize| (n / 4) as i64;
    if b.r#type == BLOCK_IMAGE {
        return IMAGE_ESTIMATED_TOKENS;
    }
    let base = q(b.text.len())
        + q(b.thinking.len())
        + if b.r#type == BLOCK_REDACTED_THINKING {
            q(b.data.len())
        } else {
            0
        }
        + q(b.input.as_deref().map_or(0, |r| r.get().len()));
    base + b.content.iter().map(estimate_block).sum::<i64>()
}

/// Estimates tokens of a rebuilt message slice (~4 bytes per token, plus image budget).
pub fn estimate_messages(msgs: &[Message]) -> i64 {
    msgs.iter()
        .flat_map(Message::blocks)
        .map(estimate_block)
        .sum()
}

/// Builds the `Compress` tool over `sess`.
pub fn new_compress_tool(sess: Arc<Session>) -> Tool {
    let schema: Schema = match compress_tool_schema() {
        Value::Object(m) => m,
        _ => Schema::new(),
    };
    build(Spec {
        name: COMPRESS_TOOL_NAME.into(),
        description: COMPRESS_TOOL_DESCRIPTION.into(),
        prompt: String::new(),
        schema: Some(schema),
        read_only: Some(Arc::new(|_: &RawValue| false)),
        concurrent: Some(Arc::new(|_: &RawValue| false)),
        permissions: Some(Arc::new(|_: &Ctx, _: &RawValue, _: &_| Decision {
            behavior: ALLOW.into(),
            ..Decision::default()
        })),
        run: Arc::new(
            move |_ctx: &Ctx, input: &RawValue, tc: Option<&ToolContext>| {
                let res = run_compress(&sess, input.get(), tc);
                Box::pin(async move { Ok(res) })
            },
        ),
        raw_input: true,
    })
}

pub(crate) fn run_compress(sess: &Session, input: &str, tc: Option<&ToolContext>) -> ToolResult {
    let parsed = parse_compress_args(input);
    let ranges = parsed.ranges.unwrap_or_default();
    let d = &parsed.diagnostics;
    if !d.ok && ranges.is_empty() {
        sess.record_parse_failure();
        return result(format_parse_error(d), true);
    }
    if ranges.is_empty() {
        return result(NO_RANGES_MESSAGE.into(), false);
    }
    let refusal = sess.check_dead_range(&ranges);
    if !refusal.is_empty() {
        sess.record_parse_failure();
        return result(refusal, true);
    }
    let call_id = tc.map_or("", |tc| tc.tool_use_id.as_str());
    let before = sess.tokens_before();
    let res = sess.apply_compression(ranges, call_id);
    let after = before.wrapping_sub(res.tokens_compressed);
    let mut panel = format_panel(&PanelInput {
        result: res,
        before_tokens: before,
        after_tokens: after.max(0),
        messages: None,
    });
    if d.salvaged || d.tail_repaired {
        panel.push_str(
            "\n  note: the arguments were malformed and were repaired before parsing; check the call shape if this recurs.",
        );
    }
    result(panel, false)
}

fn result(text: String, is_error: bool) -> ToolResult {
    ToolResult {
        content: vec![text_block(text)],
        is_error,
        extra: Vec::new(),
    }
}

fn format_parse_error(d: &CompressParseDiagnostics) -> String {
    let head = match d.kind.as_str() {
        PARSE_EMPTY_INPUT => "Compress received no arguments.",
        PARSE_MISSING_CONTENT => "Compress arguments have no `content` field.",
        PARSE_CONTENT_NOT_LIST => {
            "Compress `content` is neither an array of ranges nor a JSON-encoded one."
        }
        PARSE_NO_VALID_RANGES => {
            "No usable ranges: every entry was missing startId, endId or summary."
        }
        PARSE_TRUNCATED => "The arguments were cut off mid-object and could not be salvaged.",
        _ => "Compress arguments could not be parsed as JSON.",
    };
    let mut b = format!(
        "{head} Expected shape: {}",
        r#"{ "content": [{ "startId": "m00012", "endId": "m00045", "summary": "..." }] }"#
    );
    if d.invalid_items > 0 {
        let word = if d.invalid_items == 1 {
            "y was"
        } else {
            "ies were"
        };
        let reasons = d.invalid_reasons.as_deref().unwrap_or_default().join("; ");
        b.push_str(&format!(
            "\n{} entr{word} dropped: {reasons}",
            d.invalid_items
        ));
    }
    if !d.raw_prefix.is_empty() {
        b.push_str(&format!(
            "\nReceived (first {} chars): {}",
            d.raw_prefix.len(),
            d.raw_prefix
        ));
    }
    b
}

const DEFAULT_CONTEXT_LIMIT: i64 = 200_000;

/// Wires NOA into `opts` all-or-nothing.
pub fn enable(opts: &mut AgentOptions, o: Options) -> Result<(), ErrNoArchiveDir> {
    enable_with_session(opts, o).map(|_| ())
}

/// [`enable`], also returning the owned [`Session`].
pub fn enable_with_session(
    opts: &mut AgentOptions,
    mut o: Options,
) -> Result<Arc<Session>, ErrNoArchiveDir> {
    if o.model_context_limit == 0 && o.config.is_none() {
        o.model_context_limit = DEFAULT_CONTEXT_LIMIT;
    }
    if o.on_warn.is_none() {
        o.on_warn.clone_from(&opts.on_warn);
    }
    let sess = Arc::new(new_session(o)?);
    opts.compactor = Some(Arc::new(Compactor::new(Arc::clone(&sess))));
    let compress = new_compress_tool(Arc::clone(&sess));
    if let Some(tools) = &mut opts.tools {
        tools.push(compress);
    } else {
        opts.extra_tools.push(compress);
    }
    opts.append_system_prompt
        .push(build_system_prompt(&Sections::default()));
    opts.dynamic_boundary = (opts.system_prompt.len() + opts.append_system_prompt.len()) as i64;
    Ok(sess)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diag(kind: &str) -> CompressParseDiagnostics {
        CompressParseDiagnostics {
            kind: kind.into(),
            ..CompressParseDiagnostics::default()
        }
    }

    #[test]
    fn format_parse_error_heads_per_kind() {
        let shape = r#"Expected shape: { "content": [{ "startId": "m00012", "endId": "m00045", "summary": "..." }] }"#;
        for (kind, head) in [
            (PARSE_EMPTY_INPUT, "Compress received no arguments."),
            (
                PARSE_MISSING_CONTENT,
                "Compress arguments have no `content` field.",
            ),
            (
                PARSE_CONTENT_NOT_LIST,
                "Compress `content` is neither an array of ranges nor a JSON-encoded one.",
            ),
            (
                PARSE_NO_VALID_RANGES,
                "No usable ranges: every entry was missing startId, endId or summary.",
            ),
            (
                PARSE_TRUNCATED,
                "The arguments were cut off mid-object and could not be salvaged.",
            ),
            (
                "malformed-json",
                "Compress arguments could not be parsed as JSON.",
            ),
        ] {
            assert_eq!(format_parse_error(&diag(kind)), format!("{head} {shape}"));
        }
    }

    #[test]
    fn format_parse_error_dropped_entries_and_prefix() {
        let one = CompressParseDiagnostics {
            invalid_items: 1,
            invalid_reasons: Some(vec!["missing endId".into()]),
            ..diag(PARSE_NO_VALID_RANGES)
        };
        assert!(format_parse_error(&one).ends_with("\n1 entry was dropped: missing endId"));
        let two = CompressParseDiagnostics {
            invalid_items: 2,
            invalid_reasons: Some(vec!["a".into(), "b".into()]),
            raw_prefix: "{\"content\"".into(),
            ..diag(PARSE_NO_VALID_RANGES)
        };
        assert!(
            format_parse_error(&two).ends_with(
                "\n2 entries were dropped: a; b\nReceived (first 10 chars): {\"content\""
            )
        );
    }
}
