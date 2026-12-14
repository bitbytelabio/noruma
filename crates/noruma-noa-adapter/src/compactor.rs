//! Harness `Compactor` adapter, `Compress` tool, and `enable` session wiring for NOA.

use std::error::Error as StdError;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, MutexGuard};

use noruma_agentcore::Options as AgentOptions;
use noruma_compaction::compaction::is_overflow;
use noruma_harness::Compactor as HarnessCompactor;
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::{ContentBlock, Message};
use noruma_noa::prompts::COMPRESS_TOOL_DESCRIPTION;
use noruma_noa::types::COMPRESS_TOOL_NAME;
use noruma_noa::{
    CompressParseDiagnostics, CompressParseKind, NO_RANGES_MESSAGE, PanelInput, Sections,
    build_system_prompt, compress_tool_schema, format_panel, parse_compress_args,
};
use noruma_permission::Decision;
use noruma_tool::schema::{Schema, Value};
use noruma_tool::tool::{Spec, Tool, ToolContext, ToolResult, build, constant, error_result, text};
use serde_json::value::RawValue;

use crate::error::Result;
use crate::guards::{OverflowState, parse_overflow_window};
use crate::session::{Options, Session, new_session};

/// Wraps a [`Session`] as the harness's [`HarnessCompactor`].
pub struct Compactor {
    sess: Arc<Session>,
    overflow: Mutex<OverflowState>,
}

impl Compactor {
    #[must_use]
    pub fn new(sess: Arc<Session>) -> Compactor {
        Compactor {
            sess,
            overflow: Mutex::new(OverflowState::default()),
        }
    }

    #[must_use]
    pub fn session(&self) -> &Arc<Session> {
        &self.sess
    }

    fn overflow(&self) -> MutexGuard<'_, OverflowState> {
        self.overflow
            .lock()
            .unwrap_or_else(|e| panic!("noaadapter: overflow lock: {e}"))
    }

    pub fn pre_sync(&self, msgs: Vec<Message>, last_input_tokens: u64) -> Vec<Message> {
        if last_input_tokens > 0 {
            self.sess.note_provider_tokens(last_input_tokens);
        }
        msgs
    }

    pub fn is_overflow_err(&self, err: &(dyn StdError + 'static)) -> bool {
        if !is_overflow(err) {
            return false;
        }
        self.overflow()
            .learn(parse_overflow_window(&err.to_string()));
        true
    }

    pub fn reactive_sync(&self, msgs: &[Message]) -> bool {
        let before = self.sess.sent_tokens();
        let floor = {
            let mut o = self.overflow();
            o.arm(self.sess.config().model_context_limit);
            o.armed_floor()
        };
        self.sess.set_emergency_floor(floor);
        let after = self.sess.preview_tokens(msgs);
        let shrank = before == 0 || after < before;
        let fits = floor == 0 || after <= floor;
        if !shrank || !fits {
            self.sess.set_emergency_floor(0);
            self.overflow().disarm();
            return false;
        }
        true
    }
}

impl HarnessCompactor for Compactor {
    fn bound_session(&self) -> Option<&str> {
        Some(self.sess.session_id())
    }
    fn reset(&self) {
        self.overflow().disarm();
        self.sess.reset();
    }
    fn pre<'a>(
        &'a self,
        _ctx: &'a Ctx,
        msgs: Vec<Message>,
        last_input_tokens: u64,
    ) -> BoxFuture<'a, Vec<Message>> {
        let out = self.pre_sync(msgs, last_input_tokens);
        Box::pin(async move { out })
    }

    fn reactive<'a>(
        &'a self,
        _ctx: &'a Ctx,
        msgs: &'a [Message],
    ) -> BoxFuture<'a, Option<Vec<Message>>> {
        let ok = self.reactive_sync(msgs);
        let out = ok.then(|| msgs.to_vec());
        Box::pin(async move { out })
    }

    fn is_overflow(&self, err: &(dyn StdError + 'static)) -> bool {
        self.is_overflow_err(err)
    }

    fn view(&self, _ctx: &Ctx, msgs: &[Message]) -> Option<Vec<Message>> {
        Some(self.sess.view(msgs))
    }
}

const IMAGE_ESTIMATED_TOKENS: u64 = 2000;

fn estimate_block(b: &ContentBlock) -> u64 {
    let q = |n: usize| (n / 4) as u64;
    match b {
        ContentBlock::Image { .. } => IMAGE_ESTIMATED_TOKENS,
        ContentBlock::Text { text } => q(text.len()),
        ContentBlock::Thinking { thinking, .. } => q(thinking.len()),
        ContentBlock::RedactedThinking { data } => q(data.len()),
        ContentBlock::ToolUse { input, .. } => q(input.as_deref().map_or(0, |r| r.get().len())),
        ContentBlock::ToolResult { content, .. } => content.iter().map(estimate_block).sum(),
        _ => 0,
    }
}

/// Estimates tokens of a rebuilt message slice (~4 bytes per token, plus image budget).
#[must_use]
pub fn estimate_messages(msgs: &[Message]) -> u64 {
    msgs.iter()
        .flat_map(Message::blocks)
        .map(estimate_block)
        .sum()
}

/// Builds the `Compress` tool over `sess`.
#[must_use]
pub fn compress_tool(sess: Arc<Session>) -> Tool {
    let schema: Schema = match compress_tool_schema() {
        Value::Object(m) => m,
        _ => Schema::new(),
    };
    build(Spec {
        name: COMPRESS_TOOL_NAME.into(),
        description: COMPRESS_TOOL_DESCRIPTION.into(),
        prompt: String::new(),
        schema: Some(schema),
        read_only: constant(false),
        concurrent: constant(false),
        permissions: Some(Arc::new(|_: &Ctx, _: &RawValue, _: &_| Decision::allow())),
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
    let ranges = parsed.ranges;
    let d = &parsed.diagnostics;
    if !d.ok && ranges.is_empty() {
        sess.record_parse_failure();
        return error_result(format_parse_error(d));
    }
    if ranges.is_empty() {
        return text(NO_RANGES_MESSAGE);
    }
    if let Some(refusal) = sess.check_dead_range(&ranges) {
        sess.record_parse_failure();
        return error_result(refusal);
    }
    let call_id = tc.map_or("", |tc| tc.tool_use_id.as_str());
    let (res, before, after) = match sess.apply_compression(&ranges, call_id) {
        Ok(out) => out,
        Err(e) => return error_result(format!("state save failed: {e}; no blocks committed")),
    };
    let mut panel = format_panel(&PanelInput {
        result: res,
        before_tokens: before,
        after_tokens: after,
        messages: Vec::new(),
    });
    if d.salvaged || d.tail_repaired {
        panel.push_str(
            "\n  note: the arguments were malformed and were repaired before parsing; check the call shape if this recurs.",
        );
    }
    text(panel)
}

fn format_parse_error(d: &CompressParseDiagnostics) -> String {
    let head = match d.kind {
        CompressParseKind::EmptyInput => "Compress received no arguments.",
        CompressParseKind::MissingContent => "Compress arguments have no `content` field.",
        CompressParseKind::ContentNotArray => {
            "Compress `content` is neither an array of ranges nor a JSON-encoded one."
        }
        CompressParseKind::NoValidRanges => {
            "No usable ranges: every entry was missing startId, endId or summary."
        }
        CompressParseKind::Truncated => {
            "The arguments were cut off mid-object and could not be salvaged."
        }
        CompressParseKind::Ok | CompressParseKind::NotObject | CompressParseKind::MalformedJson => {
            "Compress arguments could not be parsed as JSON."
        }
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
        let reasons = d.invalid_reasons.join("; ");
        let _ = write!(b, "\n{} entr{word} dropped: {reasons}", d.invalid_items);
    }
    if !d.raw_prefix.is_empty() {
        let _ = write!(
            b,
            "\nReceived (first {} chars): {}",
            d.raw_prefix.len(),
            d.raw_prefix
        );
    }
    b
}

const DEFAULT_CONTEXT_LIMIT: u64 = 200_000;

/// Wires NOA into `opts` all-or-nothing.
pub fn enable(opts: &mut AgentOptions, o: Options) -> Result<()> {
    enable_with_session(opts, o).map(|_| ())
}

/// [`enable`], also returning the owned [`Session`].
pub fn enable_with_session(opts: &mut AgentOptions, mut o: Options) -> Result<Arc<Session>> {
    if o.model_context_limit.is_none_or(|n| n == 0) && o.config.is_none() {
        o.model_context_limit = Some(DEFAULT_CONTEXT_LIMIT);
    }
    if o.on_warn.is_none() {
        o.on_warn.clone_from(&opts.on_warn);
    }
    if let Some(id) = opts.session_id.as_deref().filter(|s| !s.is_empty()) {
        if !o.session_id.is_empty() && id != o.session_id {
            return Err(crate::error::NoaAdapterError::Store(
                "NOA and agent session IDs differ".into(),
            ));
        }
        o.session_id = id.to_owned();
    } else if o.session_id.is_empty() {
        o.session_id = noruma_agentcore::generate_session_id();
    }
    let sess = Arc::new(new_session(o)?);
    opts.session_id = Some(sess.session_id().to_owned());
    opts.compactor = Some(Arc::new(Compactor::new(Arc::clone(&sess))));
    // `extra_tools`, never `tools`: subagents strip `Compress` from `extra_tools` only.
    opts.extra_tools.push(compress_tool(Arc::clone(&sess)));
    opts.append_system_prompt
        .push(build_system_prompt(&Sections::default()));
    // A host-set boundary stays: it marks the host's own cacheable prefix.
    let boundary = opts.system_prompt.len() + opts.append_system_prompt.len();
    opts.dynamic_boundary.get_or_insert(boundary);
    Ok(sess)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diag(kind: CompressParseKind) -> CompressParseDiagnostics {
        CompressParseDiagnostics {
            kind,
            ..CompressParseDiagnostics::default()
        }
    }

    #[test]
    fn format_parse_error_heads_per_kind() {
        let shape = r#"Expected shape: { "content": [{ "startId": "m00012", "endId": "m00045", "summary": "..." }] }"#;
        for (kind, head) in [
            (
                CompressParseKind::EmptyInput,
                "Compress received no arguments.",
            ),
            (
                CompressParseKind::MissingContent,
                "Compress arguments have no `content` field.",
            ),
            (
                CompressParseKind::ContentNotArray,
                "Compress `content` is neither an array of ranges nor a JSON-encoded one.",
            ),
            (
                CompressParseKind::NoValidRanges,
                "No usable ranges: every entry was missing startId, endId or summary.",
            ),
            (
                CompressParseKind::Truncated,
                "The arguments were cut off mid-object and could not be salvaged.",
            ),
            (
                CompressParseKind::MalformedJson,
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
            invalid_reasons: vec!["missing endId".into()],
            ..diag(CompressParseKind::NoValidRanges)
        };
        assert!(format_parse_error(&one).ends_with("\n1 entry was dropped: missing endId"));
        let two = CompressParseDiagnostics {
            invalid_items: 2,
            invalid_reasons: vec!["a".into(), "b".into()],
            raw_prefix: "{\"content\"".into(),
            ..diag(CompressParseKind::NoValidRanges)
        };
        assert!(
            format_parse_error(&two).ends_with(
                "\n2 entries were dropped: a; b\nReceived (first 10 chars): {\"content\""
            )
        );
    }
}
