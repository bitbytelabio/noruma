//! Engine-agnostic cell runner: drives one cell to completion while serving its nested tool
//! calls, streaming its stdout as progress, and enforcing timeout/cancel with a state-keeping
//! interrupt.

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use noruma_llm::context::Ctx;
use noruma_llm::types::{ContentBlock, Message};
use serde::Deserialize;
use serde_json::json;
use serde_json::value::RawValue;
use tokio::sync::Semaphore;
use tokio::time::{Instant, sleep_until};

use super::{INTERRUPT_GRACE, MAX_TIMEOUT};
use crate::deferred::{EXECUTE_EXTRA_TOOL_NAME, called_tool, fit_call};
use crate::files::check_image;
use crate::script::calls::Calls;
use crate::script::{MAX_ANSWER, MAX_CALLS, MAX_PARALLEL, ScriptScope, answer_size};
use crate::tool::{self, ToolContext, ToolResult};

/// How long an engine may take to read what it is told.
pub(crate) const REPLY_LIMIT: Duration = Duration::from_secs(60);
/// Reply sent to tool calls cut off by a timeout or cancel.
pub(crate) const INTERRUPTED: &str = "eval cell was interrupted";

#[derive(Deserialize, Default, Clone)]
#[serde(default)]
pub(crate) struct CellImage {
    pub(crate) data: String,
    pub(crate) media_type: String,
}

/// Final report of one cell.
#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct CellReply {
    pub(crate) stdout: String,
    pub(crate) stderr: String,
    pub(crate) value: Option<String>,
    pub(crate) error: Option<String>,
    pub(crate) images: Vec<CellImage>,
}

/// Answer to one nested tool call, as the cell sees it.
pub(crate) struct ToolReply {
    pub(crate) ok: bool,
    pub(crate) text: String,
}

/// Arguments for a tool called with no input or JSON null.
pub(super) fn empty_args() -> Box<RawValue> {
    RawValue::from_string("{}".into()).expect("an empty object is valid JSON")
}

pub(crate) enum PortEvent {
    ToolCall {
        call: u64,
        name: String,
        args: Box<RawValue>,
    },
    Progress(String),
    Finished(CellReply),
}

/// Transport between [`run_cell`] and one engine running one cell.
pub(crate) trait CellPort {
    /// Next event of the running cell; `None` means the engine died.
    async fn next(&mut self) -> Option<PortEvent>;
    /// Answers tool call `call`; `Err` means the engine died.
    async fn reply(&mut self, call: u64, r: ToolReply) -> Result<(), ()>;
    /// Asks the engine to abandon the running cell, keeping its state.
    fn interrupt(&mut self);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CellEnd {
    Completed,
    TimedOut,
    Canceled,
}

pub(crate) enum CellOutcome {
    /// The engine reported the cell; `CellEnd` says whether it was interrupted first.
    Reply(CellReply, CellEnd),
    Died,
    /// The engine ignored the interrupt for [`INTERRUPT_GRACE`]; its state must be dropped.
    Unresponsive(CellEnd),
}

/// Images and extra messages produced by nested tool calls, attached to the Eval result.
#[derive(Default)]
pub(crate) struct Nested {
    pub(crate) images: Vec<ContentBlock>,
    /// Bytes of `images`.
    held: usize,
    pub(crate) extra: Vec<Message>,
}

pub(crate) struct CellRun {
    pub(crate) outcome: CellOutcome,
    pub(crate) nested: Nested,
}

/// Answers every pending call with [`INTERRUPTED`]. The calls themselves, whose context the caller
/// has canceled, keep running until they have cleaned up.
async fn refuse_pending<T: Send + 'static, P: CellPort>(calls: &mut Calls<T>, port: &mut P) {
    for call in calls.take_pending() {
        let _ = port.reply(call, refuse(INTERRUPTED)).await;
    }
}

/// Answers tool call `call`. `Some` is how the cell ends because the engine died or, though it
/// lives, does not read: the end of the cell must not wait for it.
async fn answer<P: CellPort>(
    port: &mut P,
    call: u64,
    reply: ToolReply,
    hard: Instant,
    ctx: &Ctx,
) -> Option<CellOutcome> {
    let is_late = async {
        tokio::select! {
            () = ctx.done() => tokio::time::sleep(INTERRUPT_GRACE).await,
            () = sleep_until(hard + INTERRUPT_GRACE) => {}
            () = tokio::time::sleep(REPLY_LIMIT) => {}
        }
    };
    tokio::select! {
        biased;
        sent = port.reply(call, reply) => sent.is_err().then_some(CellOutcome::Died),
        () = is_late => Some(CellOutcome::Unresponsive(if ctx.err().is_some() {
            CellEnd::Canceled
        } else {
            CellEnd::TimedOut
        })),
    }
}

fn refuse(text: &str) -> ToolReply {
    ToolReply {
        ok: false,
        text: text.to_owned(),
    }
}

/// Whether a nested call runs `Eval`, directly or through `ExecuteExtraTool`: it would wait for
/// the kernel its own cell holds.
fn runs_eval(scope: Option<&ScriptScope>, name: &str, args: &RawValue) -> bool {
    if name != EXECUTE_EXTRA_TOOL_NAME {
        return name == "Eval";
    }
    // Judged as the runner takes it.
    let fitted = scope.and_then(|scope| {
        let runner = scope.registry.get(name)?;
        fit_call(&scope.registry, &runner, args.get()).ok()?
    });
    called_tool(name, fitted.as_deref().unwrap_or(args.get())) == "Eval"
}

/// Runs one cell whose request the caller has already sent. The timeout clock stops while
/// nested tool calls are in flight, bounded by [`MAX_TIMEOUT`] from the start.
pub(crate) async fn run_cell<P: CellPort>(
    port: &mut P,
    timeout: Duration,
    ctx: &Ctx,
    tc: Option<&ToolContext>,
) -> CellRun {
    let (call_ctx, cancel_calls) = ctx.with_cancel();
    let dispatch = tc.and_then(|t| t.dispatch.clone());
    let mut calls = Calls::new();
    let slots = Arc::new(Semaphore::new(MAX_PARALLEL));
    let start = Instant::now();
    let hard = start + MAX_TIMEOUT;
    let mut deadline = (start + timeout).min(hard);
    let mut paused: Option<Instant> = None;
    let mut interrupting: Option<(CellEnd, Instant)> = None;
    let mut nested = Nested::default();

    let outcome = loop {
        let running = interrupting.is_none();
        let until = interrupting.map_or(deadline, |(_, u)| u);
        let mut end = None;
        tokio::select! {
            ev = port.next() => match ev {
                // An engine that gives up on an interrupted cell has lost its state.
                None => {
                    break interrupting
                        .map_or(CellOutcome::Died, |(e, _)| CellOutcome::Unresponsive(e));
                }
                Some(PortEvent::Finished(r)) => {
                    break CellOutcome::Reply(r, interrupting.map_or(CellEnd::Completed, |(e, _)| e));
                }
                Some(PortEvent::Progress(t)) => {
                    if !t.trim().is_empty() {
                        tool::progress(tc, t.trim_end());
                    }
                }
                Some(PortEvent::ToolCall { call, name, args }) => {
                    let refusal = if !running {
                        Some(INTERRUPTED)
                    } else if runs_eval(tc.and_then(|tc| tc.scripts.as_deref()), &name, &args) {
                        Some("Eval cannot be called from inside an Eval cell")
                    } else if dispatch.is_none() {
                        Some("tool calls are unavailable: the host did not provide a tool dispatcher")
                    } else if calls.len() >= MAX_CALLS {
                        Some("too many tool calls of one cell at the same time")
                    } else {
                        None
                    };
                    if let Some(text) = refusal {
                        if let Some(end) = answer(port, call, refuse(text), hard, ctx).await {
                            break end;
                        }
                    } else if let Some(dispatch) = &dispatch {
                        let run = dispatch(call_ctx.clone(), name, args);
                        let slots = Arc::clone(&slots);
                        let scope = tc.and_then(|tc| tc.scripts.clone());
                        calls.start(call, async move {
                            let _slot = slots.acquire_owned().await;
                            let result = run.await;
                            let room = match scope {
                                Some(scope) => scope.room_for(answer_size(&result)).await,
                                None => None,
                            };
                            (result, room)
                        });
                        if calls.len() == 1 {
                            paused = Some(Instant::now());
                        }
                    }
                }
            },
            Some((call, ended)) = calls.next(), if !calls.is_empty() => {
                let (ended, _room) = match ended {
                    Ok((result, room)) => (Ok(result), room),
                    Err(error) => (Err(error), None),
                };
                let reply = match ended {
                    Ok(mut res) => call.map(|call| {
                        let all = answer_size(&res);
                        let (images, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut res.content)
                            .into_iter()
                            .partition(|b| matches!(b, ContentBlock::Image { .. }));
                        res.content = rest;
                        let size = all - answer_size(&res);
                        let moved = images.len();
                        nested.extra.append(&mut res.extra);
                        let mut text = res.flatten();
                        if nested.held + size > MAX_ANSWER {
                            let most = MAX_ANSWER >> 20;
                            let _ = write!(text, "\n[{moved} image(s) left out: one cell shows at most {most} MiB]");
                        } else if moved > 0 {
                            nested.held += size;
                            nested.images.extend(images);
                            let _ = write!(text, "\n[{moved} image(s) attached to the Eval result]");
                        }
                        (call, ToolReply { ok: !res.is_error, text })
                    }),
                    Err(e) if e.is_cancelled() => None,
                    Err(_) => call.map(|call| (call, refuse("tool call panicked"))),
                };
                if let Some((call, r)) = reply
                    && let Some(end) = answer(port, call, r, hard, ctx).await
                {
                    break end;
                }
                if calls.is_empty()
                    && let Some(p) = paused.take()
                {
                    deadline = (deadline + p.elapsed()).min(hard);
                }
            },
            () = sleep_until(deadline), if running && calls.is_empty() => end = Some(CellEnd::TimedOut),
            // The pause never extends past the hard cap, even while calls stay outstanding.
            () = sleep_until(hard), if running => end = Some(CellEnd::TimedOut),
            () = ctx.done(), if running => end = Some(CellEnd::Canceled),
            () = sleep_until(until), if !running => {
                break CellOutcome::Unresponsive(interrupting.map_or(CellEnd::TimedOut, |(e, _)| e));
            }
        }
        if let Some(end) = end {
            cancel_calls.cancel();
            let refused = refuse_pending(&mut calls, port);
            if tokio::time::timeout(INTERRUPT_GRACE, refused)
                .await
                .is_err()
            {
                break CellOutcome::Unresponsive(end);
            }
            port.interrupt();
            interrupting = Some((end, Instant::now() + INTERRUPT_GRACE));
        }
    };
    cancel_calls.cancel();
    for (mut late, _) in calls.settle().await {
        nested.extra.append(&mut late.extra);
    }
    CellRun { outcome, nested }
}

/// Text of an Eval call canceled through its context.
pub(crate) fn canceled(ctx: &Ctx) -> String {
    format!(
        "Eval canceled: {}",
        ctx.err()
            .map_or_else(|| "context canceled".to_owned(), |e| e.to_string())
    )
}

/// The content block of an image the cell shows. Providers refuse a request holding an unusable
/// image, and it would stay in every later request of the session, so `Err` says why it is not
/// one.
fn image_block(image: &CellImage) -> Result<ContentBlock, String> {
    let engine = base64::engine::general_purpose::STANDARD;
    // Base64 from a data URL or a file is often wrapped.
    let compact: String = image.data.split_whitespace().collect();
    let data = engine
        .decode(&compact)
        .map_err(|e| format!("invalid base64: {e}"))?;
    let mime = check_image(&data)?;
    Ok(ContentBlock::image(json!({
        "type": "base64",
        "media_type": mime,
        "data": compact,
    })))
}

/// Builds the Eval result: the text, then the cell's images, then images from nested calls.
pub(crate) fn finish(
    text: String,
    is_error: bool,
    images: Vec<CellImage>,
    nested: Nested,
) -> ToolResult {
    let mut text = text;
    let mut shown = Vec::new();
    for (n, image) in images.into_iter().enumerate() {
        match image_block(&image) {
            Ok(b) => shown.push(b),
            Err(why) => {
                if !text.is_empty() && !text.ends_with('\n') {
                    text.push('\n');
                }
                let _ = write!(text, "[image {} not shown: {why}]", n + 1);
            }
        }
    }
    let mut content = vec![ContentBlock::text(text)];
    content.append(&mut shown);
    content.extend(nested.images);
    ToolResult {
        content,
        is_error,
        extra: nested.extra,
    }
}

/// Assembles the text of a finished cell: `prefix`, stdout, `[stderr]`, `→ value`, then the
/// error, capped through `capture`.
pub(crate) fn render(
    mut out: String,
    stdout: &str,
    stderr: &str,
    value: Option<&str>,
    error: Option<&str>,
    tc: Option<&ToolContext>,
) -> String {
    out.push_str(stdout);
    let sep = |out: &mut String| {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
    };
    if !stderr.is_empty() {
        sep(&mut out);
        out.push_str("[stderr]\n");
        out.push_str(stderr);
    }
    if let Some(v) = value {
        sep(&mut out);
        out.push_str("→ ");
        out.push_str(v);
    }
    if let Some(e) = error.filter(|e| !e.is_empty()) {
        sep(&mut out);
        out.push_str(e);
    }
    crate::helpers::capture(tc, &out)
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::tool::{DispatchFn, Tool, error_result, text};

    /// Dispatcher with `Echo`, `Args` (its input), `Fail`, `Slow` (1.5 s), `Large` (1 MB after 1 s)
    /// and `Hang` (until canceled) tools.
    pub(crate) fn fake_dispatch() -> DispatchFn {
        Arc::new(|ctx: Ctx, name: String, input: Box<RawValue>| {
            Box::pin(async move {
                match name.as_str() {
                    "Echo" => text(format!("echo:{}", input.get())),
                    "Args" => text(input.get()),
                    "Fail" => error_result("nope"),
                    "Slow" => {
                        tokio::time::sleep(Duration::from_millis(1500)).await;
                        text("slow-done")
                    }
                    "Large" => {
                        tokio::time::sleep(Duration::from_secs(1)).await;
                        text("x".repeat(1_000_000))
                    }
                    "Hang" => {
                        ctx.done().await;
                        error_result("hang canceled")
                    }
                    other => error_result(format!("unknown tool {other}")),
                }
            })
        })
    }

    /// Calls `tool` with an explicit tool context and Go-style context.
    #[allow(clippy::needless_pass_by_value)]
    pub(crate) async fn call_tc(
        tool: &Tool,
        tc: &ToolContext,
        ctx: &Ctx,
        input: serde_json::Value,
    ) -> ToolResult {
        let raw = RawValue::from_string(input.to_string()).expect("json input");
        tool.call(ctx, &raw, Some(tc)).await.expect("tool call")
    }
}
