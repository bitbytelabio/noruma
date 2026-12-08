//! Engine-agnostic cell runner: drives one cell to completion while serving its nested tool
//! calls, streaming its stdout as progress, and enforcing timeout/cancel with a state-keeping
//! interrupt.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::Duration;

use noruma_llm::context::Ctx;
use noruma_llm::types::{ContentBlock, Message};
use serde::Deserialize;
use serde_json::json;
use serde_json::value::RawValue;
use tokio::task::{Id, JoinSet};
use tokio::time::{Instant, sleep_until};

use super::{INTERRUPT_GRACE, MAX_TIMEOUT};
use crate::tool::{self, ToolContext, ToolResult};

/// Concurrent nested tool calls one cell may have in flight.
pub(crate) const MAX_NESTED_CALLS: usize = 32;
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
    pub(crate) id: u64,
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
    pub(crate) extra: Vec<Message>,
}

pub(crate) struct CellRun {
    pub(crate) outcome: CellOutcome,
    pub(crate) nested: Nested,
}

struct Calls {
    set: JoinSet<(u64, ToolResult)>,
    ids: HashMap<Id, u64>,
}

impl Calls {
    /// Aborts every call and answers each pending one with [`INTERRUPTED`].
    async fn abort<P: CellPort>(&mut self, port: &mut P) {
        for (_, call) in self.ids.drain() {
            let _ = port
                .reply(
                    call,
                    ToolReply {
                        ok: false,
                        text: INTERRUPTED.to_owned(),
                    },
                )
                .await;
        }
        self.set.abort_all();
    }
}

fn refuse(text: &str) -> ToolReply {
    ToolReply {
        ok: false,
        text: text.to_owned(),
    }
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
    let mut calls = Calls {
        set: JoinSet::new(),
        ids: HashMap::new(),
    };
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
                    } else if name == "Eval" {
                        Some("Eval cannot be called from inside an Eval cell")
                    } else if dispatch.is_none() {
                        Some("tool calls are unavailable: the host did not provide a tool dispatcher")
                    } else if calls.set.len() >= MAX_NESTED_CALLS {
                        Some("too many concurrent tool calls from one cell (max 32)")
                    } else {
                        None
                    };
                    if let Some(text) = refusal {
                        if port.reply(call, refuse(text)).await.is_err() {
                            break CellOutcome::Died;
                        }
                    } else if let Some(dispatch) = &dispatch {
                        let fut = dispatch(call_ctx.clone(), name, args);
                        let handle = calls.set.spawn(async move { (call, fut.await) });
                        calls.ids.insert(handle.id(), call);
                        if calls.set.len() == 1 {
                            paused = Some(Instant::now());
                        }
                    }
                }
            },
            Some(joined) = calls.set.join_next_with_id(), if !calls.set.is_empty() => {
                let reply = match joined {
                    Ok((id, (call, mut res))) => calls.ids.remove(&id).map(|_| {
                        let (images, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut res.content)
                            .into_iter()
                            .partition(|b| matches!(b, ContentBlock::Image { .. }));
                        res.content = rest;
                        let moved = images.len();
                        nested.images.extend(images);
                        nested.extra.append(&mut res.extra);
                        let mut text = res.flatten();
                        if moved > 0 {
                            let _ = write!(text, "\n[{moved} image(s) attached to the Eval result]");
                        }
                        (call, ToolReply { ok: !res.is_error, text })
                    }),
                    Err(e) if e.is_cancelled() => None,
                    Err(e) => calls.ids.remove(&e.id()).map(|call| (call, refuse("tool call panicked"))),
                };
                if let Some((call, r)) = reply
                    && port.reply(call, r).await.is_err()
                {
                    break CellOutcome::Died;
                }
                if calls.set.is_empty()
                    && let Some(p) = paused.take()
                {
                    deadline = (deadline + p.elapsed()).min(hard);
                }
            },
            () = sleep_until(deadline), if running && calls.set.is_empty() => end = Some(CellEnd::TimedOut),
            // The pause never extends past the hard cap, even while calls stay outstanding.
            () = sleep_until(hard), if running => end = Some(CellEnd::TimedOut),
            () = ctx.done(), if running => end = Some(CellEnd::Canceled),
            () = sleep_until(until), if !running => {
                break CellOutcome::Unresponsive(interrupting.map_or(CellEnd::TimedOut, |(e, _)| e));
            }
        }
        if let Some(end) = end {
            cancel_calls.cancel();
            calls.abort(port).await;
            port.interrupt();
            interrupting = Some((end, Instant::now() + INTERRUPT_GRACE));
        }
    };
    cancel_calls.cancel();
    calls.set.abort_all();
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

/// Builds the Eval result: the text, then the cell's images, then images from nested calls.
pub(crate) fn finish(
    text: String,
    is_error: bool,
    images: Vec<CellImage>,
    nested: Nested,
) -> ToolResult {
    let mut content = vec![ContentBlock::text(text)];
    content.extend(images.into_iter().filter(|i| !i.data.is_empty()).map(|i| {
        ContentBlock::image(json!({
            "type": "base64",
            "media_type": if i.media_type.is_empty() { "image/png" } else { &i.media_type },
            "data": i.data,
        }))
    }));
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
    use std::sync::Arc;

    use super::*;
    use crate::tool::{DispatchFn, Tool, error_result, text};

    /// Dispatcher with `Echo`, `Fail`, `Slow` (1.5 s) and `Hang` (until canceled) tools.
    pub(crate) fn fake_dispatch() -> DispatchFn {
        Arc::new(|ctx: Ctx, name: String, input: Box<RawValue>| {
            Box::pin(async move {
                match name.as_str() {
                    "Echo" => text(format!("echo:{}", input.get())),
                    "Fail" => error_result("nope"),
                    "Slow" => {
                        tokio::time::sleep(Duration::from_millis(1500)).await;
                        text("slow-done")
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
