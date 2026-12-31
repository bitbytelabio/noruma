//! Streaming tool executor with FIFO exclusivity for non-concurrency-safe tools.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use noruma_llm::context::{CancelFn, Ctx};
use noruma_llm::types::{ContentBlock, Message, RawJson, empty_raw_json};
use tokio::sync::Notify;

use crate::event::{Event, TtsrRuleInfo};
use crate::query::{Co, Shared, registry};
use crate::tools::{EventSink, exec_one};

static EMPTY_RAW: LazyLock<RawJson> = LazyLock::new(empty_raw_json);
/// The record of a script's call that had no answer when the script ended.
const SCRIPT_ENDED: &str =
    "the script ended before this call did: it was interrupted and may have taken effect";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
    Queued,
    Executing,
    Completed,
    Yielded,
}

struct Tracked {
    block: ContentBlock,
    tool_id: String,
    safe: bool,
    /// May run while the model still streams, when a rule could discard the whole turn and the call
    /// is not recorded yet. Safe next to other calls is not enough: a subagent started then would go
    /// on unknown to anyone.
    early: bool,
    status: Status,
    result: Option<ContentBlock>,
    extra: Vec<Message>,
    /// Rules matched by tool calls inside a script call.
    ttsr_rules: Vec<TtsrRuleInfo>,
    /// What it said while it ran.
    prog: Vec<Event>,
    /// The calls of its scripts without an answer: the call each belongs to, and its own id.
    open: Vec<(String, String)>,
}

impl Tracked {
    fn hear(&mut self, event: Event) {
        // What it still says after its result has no place in the record.
        if matches!(self.status, Status::Completed | Status::Yielded) {
            return;
        }
        match &event {
            Event::ScriptToolUse {
                parent,
                call: ContentBlock::ToolUse { id, .. },
            } => self.open.push((parent.clone(), id.clone())),
            Event::ScriptToolResult {
                result: ContentBlock::ToolResult { tool_use_id, .. },
                ..
            } => self.open.retain(|(_, id)| id != tool_use_id),
            _ => {}
        }
        self.prog.push(event);
    }

    /// Answers the calls of its scripts that have no answer, before its own result.
    fn end_scripts(&mut self) {
        for (parent, id) in self.open.drain(..) {
            self.prog.push(Event::ScriptToolResult {
                parent,
                result: ContentBlock::tool_result_text(id, SCRIPT_ENDED, true),
            });
        }
    }
}

pub(crate) struct StreamExec {
    /// Cancels the tool context.
    cancel: CancelFn,
    inner: Arc<Inner>,
}

struct Inner {
    sh: Arc<Shared>,
    tool_ctx: Ctx,
    mutating_released: AtomicBool,
    closed: AtomicBool,
    tools: Mutex<Vec<Tracked>>,
    notify: Notify,
}

fn lock(m: &Mutex<Vec<Tracked>>) -> MutexGuard<'_, Vec<Tracked>> {
    m.lock()
        .expect("no code panics while holding the executor lock")
}

impl StreamExec {
    /// `defer_mutating`: a call that changes something waits for [`Self::release_mutating`].
    pub(crate) fn new(
        sh: Arc<Shared>,
        tool_ctx: Ctx,
        cancel: CancelFn,
        defer_mutating: bool,
    ) -> Self {
        Self {
            cancel,
            inner: Arc::new(Inner {
                sh,
                tool_ctx,
                mutating_released: AtomicBool::new(!defer_mutating),
                closed: AtomicBool::new(false),
                tools: Mutex::new(Vec::new()),
                notify: Notify::new(),
            }),
        }
    }

    /// Queues `block` for execution, or settles it at once with the error `refusal`.
    pub(crate) fn add(&self, block: ContentBlock, refusal: Option<String>) {
        let (tool_id, safe, early) = match &block {
            ContentBlock::ToolUse {
                id, name, input, ..
            } => {
                let raw = input.as_deref().unwrap_or(EMPTY_RAW.as_ref());
                let tool = registry(&self.inner.sh).get(name);
                let safe = tool.as_ref().is_some_and(|t| t.is_concurrency_safe(raw));
                let early = safe && tool.is_some_and(|t| t.is_read_only(raw));
                (id.clone(), safe, early)
            }
            _ => (String::new(), false, false),
        };
        if let Some(msg) = refusal {
            lock(&self.inner.tools).push(Tracked {
                block,
                result: Some(ContentBlock::tool_result_text(tool_id.clone(), msg, true)),
                tool_id,
                safe,
                early,
                status: Status::Completed,
                extra: Vec::new(),
                ttsr_rules: Vec::new(),
                prog: Vec::new(),
                open: Vec::new(),
            });
            return;
        }
        lock(&self.inner.tools).push(Tracked {
            block,
            tool_id,
            safe,
            early,
            status: Status::Queued,
            result: None,
            extra: Vec::new(),
            ttsr_rules: Vec::new(),
            prog: Vec::new(),
            open: Vec::new(),
        });
        Inner::process_queue(&self.inner);
    }

    /// Releases the deferred tools (all but read-only, concurrency-safe ones) once the model
    /// stream finished cleanly and the turn is recorded.
    pub(crate) fn release_mutating(&self) {
        if !self.inner.mutating_released.swap(true, Ordering::AcqRel) {
            Inner::process_queue(&self.inner);
        }
    }

    pub(crate) fn close(&self) {
        self.inner.closed.store(true, Ordering::Release);
    }

    pub(crate) fn has_tools(&self) -> bool {
        !lock(&self.inner.tools).is_empty()
    }

    pub(crate) fn emitted_tool_ids(&self) -> HashSet<String> {
        lock(&self.inner.tools)
            .iter()
            .map(|t| t.tool_id.clone())
            .collect()
    }

    pub(crate) async fn drain(&self, co: &Co) {
        let evs = {
            let mut ts = lock(&self.inner.tools);
            let mut evs = Vec::new();
            for t in ts.iter_mut() {
                evs.append(&mut t.prog);
                match t.status {
                    Status::Yielded => {}
                    Status::Completed => {
                        t.status = Status::Yielded;
                        if let Some(res) = &t.result {
                            evs.push(Event::ToolResult(res.clone()));
                        }
                    }
                    Status::Queued | Status::Executing => {
                        if !t.safe {
                            break;
                        }
                    }
                }
            }
            evs
        };
        for ev in evs {
            co.emit(ev).await;
        }
    }

    fn pending(&self) -> bool {
        lock(&self.inner.tools)
            .iter()
            .any(|t| matches!(t.status, Status::Queued | Status::Executing))
    }

    pub(crate) async fn finish(&self, co: &Co) -> bool {
        loop {
            self.drain(co).await;
            if self.inner.tool_ctx.err().is_some() {
                self.drain_synthetic_with(co, "tool execution interrupted")
                    .await;
                return true;
            }
            if !self.pending() {
                self.drain(co).await;
                return false;
            }
            tokio::select! {
                () = self.inner.notify.notified() => {}
                () = self.inner.tool_ctx.done() => {}
            }
        }
    }

    /// Settles the calls a broken model stream cut off. The model goes on from these answers, so
    /// they tell a call that was running, whose effects may stand, from one that never started.
    pub(crate) async fn drain_broken(&self, co: &Co) {
        self.settle_pending(
            co,
            "model stream failed: this call did not run",
            "model stream failed: this call was interrupted while it ran and may have taken effect. Check before you repeat it.",
        )
        .await;
    }

    pub(crate) async fn drain_synthetic_with(&self, co: &Co, msg: &str) {
        self.settle_pending(co, msg, msg).await;
    }

    async fn settle_pending(&self, co: &Co, queued: &str, running: &str) {
        let evs = {
            let mut ts = lock(&self.inner.tools);
            let mut evs = Vec::new();
            for t in ts.iter_mut() {
                match t.status {
                    Status::Yielded => continue,
                    Status::Completed => {}
                    Status::Queued | Status::Executing => {
                        t.end_scripts();
                        let msg = if t.status == Status::Queued {
                            queued
                        } else {
                            running
                        };
                        t.result =
                            Some(ContentBlock::tool_result_text(t.tool_id.clone(), msg, true));
                    }
                }
                t.status = Status::Yielded;
                evs.append(&mut t.prog);
                if let Some(res) = &t.result {
                    evs.push(Event::ToolResult(res.clone()));
                }
            }
            evs
        };
        for ev in evs {
            co.emit(ev).await;
        }
    }

    pub(crate) fn results(&self) -> Vec<ContentBlock> {
        self.results_with("tool execution interrupted")
    }

    pub(crate) fn results_with(&self, interrupted_msg: &str) -> Vec<ContentBlock> {
        lock(&self.inner.tools)
            .iter()
            .map(|t| match t.status {
                Status::Completed | Status::Yielded => t.result.clone().unwrap_or_else(|| {
                    ContentBlock::tool_result_text(t.tool_id.clone(), interrupted_msg, true)
                }),
                Status::Queued | Status::Executing => {
                    ContentBlock::tool_result_text(t.tool_id.clone(), interrupted_msg, true)
                }
            })
            .collect()
    }

    pub(crate) fn extra_messages(&self) -> Vec<Message> {
        let ts = lock(&self.inner.tools);
        let mut out = Vec::new();
        for t in ts.iter() {
            if matches!(t.status, Status::Completed | Status::Yielded) {
                out.extend(t.extra.iter().cloned());
            }
        }
        out
    }

    pub(crate) fn ttsr_tool_reminders(&self) -> Vec<TtsrRuleInfo> {
        let ts = lock(&self.inner.tools);
        let mut out = Vec::new();
        for t in ts.iter() {
            if matches!(t.status, Status::Completed | Status::Yielded) {
                out.extend(t.ttsr_rules.iter().cloned());
            }
        }
        out
    }
}

impl Drop for StreamExec {
    /// The run was dropped in the middle of the turn when tools are still pending: end them too.
    fn drop(&mut self) {
        self.close();
        if self.pending() {
            self.cancel.cancel();
        }
    }
}

/// Answers the call of a tool that panics. The panic ends the tool's own task; without an answer
/// the loop would wait for that task forever.
struct SettleOnPanic {
    inner: Arc<Inner>,
    i: usize,
}

impl Drop for SettleOnPanic {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        let (id, name) = match &lock(&self.inner.tools)[self.i].block {
            ContentBlock::ToolUse { id, name, .. } => (id.clone(), name.clone()),
            _ => Default::default(),
        };
        let msg = format!("Error: {name} crashed on this input. Try it another way.");
        let result = ContentBlock::tool_result_text(id, msg, true);
        self.inner.settle(self.i, result, Vec::new(), Vec::new());
    }
}

impl Inner {
    fn process_queue(this: &Arc<Inner>) {
        let mutating_released = this.mutating_released.load(Ordering::Acquire);
        let start = {
            let mut ts = lock(&this.tools);
            if this.closed.load(Ordering::Acquire) || this.tool_ctx.err().is_some() {
                return;
            }
            let mut start = Vec::new();
            for i in 0..ts.len() {
                if ts[i].status != Status::Queued {
                    continue;
                }
                let safe = ts[i].safe;
                if !ts[i].early && !mutating_released {
                    break;
                }
                let can_start = !ts
                    .iter()
                    .any(|t| t.status == Status::Executing && (!safe || !t.safe));
                if can_start {
                    ts[i].status = Status::Executing;
                    start.push(i);
                } else if !safe {
                    break;
                }
            }
            start
        };
        for i in start {
            let me = Arc::clone(this);
            tokio::spawn(async move { me.run(i).await });
        }
    }

    async fn run(self: Arc<Self>, i: usize) {
        let _permit = self.sh.sem.acquire().await;
        if self.closed.load(Ordering::Acquire) || self.tool_ctx.err().is_some() {
            return;
        }
        let block = lock(&self.tools)[i].block.clone();
        let me = Arc::clone(&self);
        let events: EventSink = Arc::new(move |event: Event| {
            lock(&me.tools)[i].hear(event);
            me.notify.notify_one();
        });
        let unsettled = SettleOnPanic {
            inner: Arc::clone(&self),
            i,
        };
        let (result, extra, ttsr_rules) = exec_one(&self.sh, &self.tool_ctx, &block, events).await;
        drop(unsettled);
        self.settle(i, result, extra, ttsr_rules);
    }

    fn settle(
        self: &Arc<Self>,
        i: usize,
        result: ContentBlock,
        extra: Vec<Message>,
        ttsr_rules: Vec<TtsrRuleInfo>,
    ) {
        {
            let mut ts = lock(&self.tools);
            if ts[i].status == Status::Yielded {
                return;
            }
            ts[i].end_scripts();
            ts[i].result = Some(result);
            ts[i].extra = extra;
            ts[i].ttsr_rules = ttsr_rules;
            ts[i].status = Status::Completed;
        }
        self.notify.notify_one();
        Inner::process_queue(self);
    }
}
