//! Streaming tool executor with FIFO exclusivity for non-concurrency-safe tools.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use noruma_llm::context::Ctx;
use noruma_llm::types::{ContentBlock, Message, RawJson, empty_raw_json};
use noruma_tool::tool::{EmitFn, ProgressInfo};
use tokio::sync::Notify;

use crate::event::Event;
use crate::query::{Co, Shared, registry};
use crate::tools::exec_one;

static EMPTY_RAW: LazyLock<RawJson> = LazyLock::new(empty_raw_json);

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
    status: Status,
    result: Option<ContentBlock>,
    extra: Vec<Message>,
    prog: Vec<String>,
}

pub(crate) struct StreamExec {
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
    pub(crate) fn new(sh: Arc<Shared>, tool_ctx: Ctx, defer_mutating: bool) -> Self {
        Self {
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

    pub(crate) fn add(&self, block: ContentBlock) {
        let (tool_id, safe) = match &block {
            ContentBlock::ToolUse {
                id, name, input, ..
            } => {
                let raw = input.as_deref().unwrap_or(EMPTY_RAW.as_ref());
                let safe = registry(&self.inner.sh)
                    .get(name)
                    .is_some_and(|t| t.is_concurrency_safe(raw));
                (id.clone(), safe)
            }
            _ => (String::new(), false),
        };
        lock(&self.inner.tools).push(Tracked {
            block,
            tool_id,
            safe,
            status: Status::Queued,
            result: None,
            extra: Vec::new(),
            prog: Vec::new(),
        });
        Inner::process_queue(&self.inner);
    }

    /// Releases deferred non-concurrency-safe (mutating) tools once the model stream finishes
    /// cleanly without a TTSR mid-stream interrupt.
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
                for p in t.prog.drain(..) {
                    evs.push(Event::Progress(p));
                }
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

    pub(crate) async fn drain_synthetic_with(&self, co: &Co, msg: &str) {
        let evs = {
            let mut ts = lock(&self.inner.tools);
            let mut evs = Vec::new();
            for t in ts.iter_mut() {
                match t.status {
                    Status::Yielded => continue,
                    Status::Completed => {}
                    Status::Queued | Status::Executing => {
                        t.result =
                            Some(ContentBlock::tool_result_text(t.tool_id.clone(), msg, true));
                    }
                }
                t.status = Status::Yielded;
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
}

impl Drop for StreamExec {
    fn drop(&mut self) {
        self.close();
    }
}

struct CrashOnPanic;

impl Drop for CrashOnPanic {
    fn drop(&mut self) {
        if std::thread::panicking() {
            std::process::abort();
        }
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
                if !safe && !mutating_released {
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
        let _crash = CrashOnPanic;
        let _permit = self.sh.sem.acquire().await;
        if self.closed.load(Ordering::Acquire) || self.tool_ctx.err().is_some() {
            return;
        }
        let block = lock(&self.tools)[i].block.clone();
        let me = Arc::clone(&self);
        let emit: EmitFn = Arc::new(move |p: ProgressInfo| {
            lock(&me.tools)[i].prog.push(p.message);
            me.notify.notify_one();
        });
        let (result, extra) = exec_one(&self.sh, &self.tool_ctx, &block, Some(emit)).await;
        {
            let mut ts = lock(&self.tools);
            if ts[i].status == Status::Yielded {
                return;
            }
            ts[i].result = Some(result);
            ts[i].extra = extra;
            ts[i].status = Status::Completed;
        }
        self.notify.notify_one();
        Inner::process_queue(&self);
    }
}
