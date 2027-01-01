//! The recording decorator for [`Provider`].
//!
//! Intercepts every [`Provider::stream`] and [`Provider::complete`] call and hands one
//! [`CallRecord`] per finished call to a [`RecordSink`]: metered usage, optional size-only
//! context metrics, and (when body recording is on) the normalized and raw wire bodies.

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use futures::StreamExt as _;
use serde::Serialize;
use tokio_util::sync::CancellationToken;
use tracing::error;

use super::capture::{Capture, new_capture};
use super::metrics::{ContextMetrics, measure_context};
use crate::LlmError;
use crate::context::{BoxFuture, BoxStream, Ctx};
use crate::provider::{Completion, Provider};
use crate::thinking::ThinkingLevel;
use crate::types::{CompletionRequest, ContentBlock, Message, StreamEvent, Usage};

/// Error text recorded when a stream consumer stops reading before `message_stop` while its
/// context is still live.
pub const ERR_STREAM_ABANDONED: &str = "llmrec: consumer stopped reading before message_stop";

/// Predicate re-evaluated at the start of every call.
pub type EnabledFn = Arc<dyn Fn() -> bool + Send + Sync>;

/// Callback receiving the [`Usage`] of every metered call.
pub type UsageSink = Arc<dyn Fn(Usage) + Send + Sync>;

/// Callback receiving the stop reason of every call that completes normally.
pub type StopSink = Arc<dyn Fn(String) + Send + Sync>;

#[derive(Clone)]
struct UsageSinkKey(UsageSink);

#[derive(Clone)]
struct StopSinkKey(StopSink);

/// Attaches a callback receiving the [`Usage`] of every metered call made under `ctx`,
/// whatever the [`RecordSink`] does with the record.
pub fn with_usage_sink(ctx: &Ctx, sink: UsageSink) -> Ctx {
    ctx.with_extension(UsageSinkKey(sink))
}

/// Attaches a callback receiving the stop reason of every call made under `ctx`
/// that completes normally, once per call, after the provider's last event.
pub fn with_stop_sink(ctx: &Ctx, sink: StopSink) -> Ctx {
    ctx.with_extension(StopSinkKey(sink))
}

fn report_stop(ctx: &Ctx, stop_reason: &str) {
    if let Some(StopSinkKey(sink)) = ctx.extension::<StopSinkKey>() {
        sink(stop_reason.to_owned());
    }
}

fn report_usage(ctx: &Ctx, usage: Usage) {
    if let Some(UsageSinkKey(sink)) = ctx.extension::<UsageSinkKey>() {
        sink(usage);
    }
}

/// One finished call.
#[derive(Clone, Debug, Default)]
pub struct CallRecord {
    /// `ctx.session_id()` at call start, `""` when unset.
    pub session_id: String,
    /// Cumulative usage reported by the provider.
    pub usage: Usage,
    /// Wall time from call start to the last event (or the error).
    pub latency_ms: i64,
    /// `None` when the call completed; otherwise the provider error text, the context error
    /// text, or [`ERR_STREAM_ABANDONED`].
    pub error: Option<String>,
    /// `false` only for a model-less call that reported no tokens at all.
    pub metered: bool,
    /// `Some` iff context collection was on for this call.
    pub context: Option<ContextMetrics>,
    /// `Some` iff body recording was on for this call.
    pub bodies: Option<CallBodies>,
}

/// Recorded request and response bodies of one call.
#[derive(Clone, Debug, Default)]
pub struct CallBodies {
    /// Normalized request JSON with sorted keys.
    pub request: String,
    /// Normalized response JSON (`stop_reason`, `text`, `thinking`, `usage`).
    pub response: String,
    /// Outgoing HTTP body as sent, `""` when the transport captured nothing.
    pub raw_request: String,
    /// HTTP response bytes as received (see [`Capture::raw_response`]).
    pub raw_response: String,
}

/// Destination of every [`CallRecord`].
pub trait RecordSink: Send + Sync {
    /// `ctx` is the call context; extensions the caller attached are visible.
    fn record(&self, ctx: Ctx, rec: CallRecord) -> BoxFuture<'_, ()>;
}

/// Records handed to a sink off the call path. The records of one session are stored one after
/// the other, in the order their calls ended. Recorders given the same handle share it, so that
/// holds across them, and a host can await the records of recorders it no longer holds.
#[derive(Clone, Default)]
pub struct PendingRecords(Arc<Mutex<Queue>>);

impl PendingRecords {
    /// Records the sink has not finished yet.
    pub fn count(&self) -> usize {
        self.queue().records.len()
    }

    /// Awaits every record pending now, but none that is added meanwhile.
    pub async fn flush(&self) {
        let pending: Vec<CancellationToken> = self
            .queue()
            .records
            .iter()
            .map(|r| r.stored.clone())
            .collect();
        for stored in pending {
            stored.cancelled().await;
        }
    }

    /// Awaits every pending record until there is none.
    pub async fn drain(&self) {
        while self.count() > 0 {
            self.flush().await;
        }
    }

    /// Adds a record of `session`. Returns the end of the one to store before it, if any.
    fn enqueue(&self, session: &str) -> (Option<CancellationToken>, PendingRecord) {
        let stored = CancellationToken::new();
        let mut queue = self.queue();
        let id = queue.next;
        queue.next += 1;
        let before = queue
            .records
            .iter()
            .rfind(|r| !session.is_empty() && r.session == session)
            .map(|r| r.stored.clone());
        queue.records.push(QueuedRecord {
            id,
            session: session.to_owned(),
            stored: stored.clone(),
        });
        let record = PendingRecord {
            pending: self.clone(),
            id,
            stored,
        };
        (before, record)
    }

    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.0
            .lock()
            .expect("no code panics while holding the record queue")
    }
}

#[derive(Default)]
struct Queue {
    next: u64,
    /// Oldest first.
    records: Vec<QueuedRecord>,
}

struct QueuedRecord {
    id: u64,
    session: String,
    /// Canceled once the record is stored or given up.
    stored: CancellationToken,
}

/// Keeps one record in the queue until dropped.
struct PendingRecord {
    pending: PendingRecords,
    id: u64,
    stored: CancellationToken,
}

impl Drop for PendingRecord {
    fn drop(&mut self) {
        self.pending.queue().records.retain(|r| r.id != self.id);
        self.stored.cancel();
    }
}

/// Static settings of a [`Recorder`].
#[derive(Clone, Default)]
pub struct RecorderConfig {
    /// Model name; an empty name with zero usage marks a call unmetered.
    pub model: String,
    /// Thinking level reported in the normalized request when the request sets none.
    pub thinking_level: Option<ThinkingLevel>,
    /// Body recording switch; `None` = always on.
    pub record_bodies: Option<EnabledFn>,
    /// Context-metrics switch; `None` = always on.
    pub collect_context: Option<EnabledFn>,
    /// Where the recorder counts the records it is still persisting.
    pub pending: PendingRecords,
}

/// Recording decorator wrapping a [`Provider`].
pub struct Recorder {
    inner: Arc<dyn Provider>,
    sink: Arc<dyn RecordSink>,
    cfg: RecorderConfig,
}

impl Recorder {
    /// Returns a recorder decorating `inner` that reports every call to `sink`.
    pub fn new(
        inner: Arc<dyn Provider>,
        sink: Arc<dyn RecordSink>,
        cfg: RecorderConfig,
    ) -> Arc<Recorder> {
        Arc::new(Recorder { inner, sink, cfg })
    }

    /// Awaits every record still being persisted ([`RecorderConfig::pending`]).
    pub async fn drain(&self) {
        self.cfg.pending.drain().await;
    }

    fn shared(&self) -> Shared {
        Shared {
            sink: Arc::clone(&self.sink),
            model: self.cfg.model.clone(),
            pending: self.cfg.pending.clone(),
        }
    }

    /// JSON representation of `req`, keys in sorted order (`max_tokens`, `messages`, `stop`,
    /// `system`, `temperature`, `thinking`, `tools`, `tools_count`), encoding empty `system`
    /// (and empty `messages`) as `null`.
    pub(crate) fn serialize_request(&self, req: &CompletionRequest) -> String {
        let (level_type, level_effort) = match self.cfg.thinking_level {
            None => ("", ""),
            Some(ThinkingLevel::Off) => ("disabled", ""),
            Some(level) => ("enabled", level.as_str()),
        };
        let eff_type = req
            .thinking
            .as_deref()
            .filter(|t| !t.is_empty())
            .unwrap_or(level_type);
        let thinking =
            (!eff_type.is_empty() || !level_effort.is_empty()).then_some(SerializedThinking {
                effort: level_effort,
                r#type: eff_type,
            });
        let (tools, tools_count) = if req.tools.is_empty() {
            (None, None)
        } else {
            let names: Vec<&str> = req.tools.iter().map(|t| t.name.as_str()).collect();
            (Some(names), Some(req.tools.len()))
        };
        let stop = (!req.stop.is_empty()).then_some(req.stop.as_slice());
        let wire = SerializedRequest {
            max_tokens: req.max_tokens.unwrap_or_default(),
            messages: (!req.messages.is_empty()).then_some(req.messages.as_slice()),
            stop,
            system: (!req.system.is_empty()).then_some(req.system.as_slice()),
            temperature: req.temperature,
            thinking,
            tools,
            tools_count,
        };
        serde_json::to_string(&wire).unwrap_or_default()
    }

    fn prepare(&self, ctx: &Ctx, req: &CompletionRequest) -> PreparedCall {
        let record_bodies = self.cfg.record_bodies.as_ref().is_none_or(|f| f());
        let collect_context = self.cfg.collect_context.as_ref().is_none_or(|f| f());
        let start = Instant::now();
        let session = ctx.session_id().unwrap_or_default().to_owned();
        let context = collect_context.then(|| measure_context(req));
        let (call_ctx, req_body, capt) = if record_bodies {
            let body = self.serialize_request(req);
            let (c_ctx, c) = new_capture(ctx);
            (c_ctx, Some(body), Some(c))
        } else {
            (ctx.clone(), None, None)
        };
        PreparedCall {
            ctx: call_ctx,
            meta: CallMeta {
                start,
                session,
                context,
                req_body,
                capt,
            },
        }
    }
}

/// Fields strictly in alphabetical order: the stored JSON has sorted keys.
#[derive(Serialize)]
struct SerializedRequest<'a> {
    max_tokens: u32,
    messages: Option<&'a [Message]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<&'a [String]>,
    system: Option<&'a [String]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<SerializedThinking<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<&'a str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools_count: Option<usize>,
}

/// Alphabetical key order (`effort`, `type`).
#[derive(Serialize)]
struct SerializedThinking<'a> {
    effort: &'a str,
    r#type: &'a str,
}

/// Alphabetical key order of the recorded response.
#[derive(Serialize)]
struct SerializedResponse<'a> {
    stop_reason: &'a str,
    text: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    thinking: &'a str,
    usage: SerializedUsage,
}

/// Alphabetical key order of the recorded usage.
#[derive(Serialize)]
struct SerializedUsage {
    cache_read_tokens: u64,
    cache_write_tokens: u64,
    input_tokens: u64,
    output_tokens: u64,
}

fn serialize_response(text: &str, thinking: &str, stop_reason: &str, usage: Usage) -> String {
    let wire = SerializedResponse {
        stop_reason,
        text,
        thinking,
        usage: SerializedUsage {
            cache_read_tokens: usage.cache_read_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
        },
    };
    serde_json::to_string(&wire).unwrap_or_default()
}

fn thinking_text(msg: &Message) -> String {
    msg.blocks()
        .iter()
        .filter_map(ContentBlock::as_thinking)
        .collect()
}

fn elapsed_ms(start: Instant) -> i64 {
    i64::try_from(start.elapsed().as_millis()).unwrap_or(i64::MAX)
}

fn is_unmetered(model: &str, usage: Usage) -> bool {
    model.is_empty()
        && usage.input_tokens == 0
        && usage.output_tokens == 0
        && usage.cache_read_tokens == 0
        && usage.cache_write_tokens == 0
}

/// Per-recorder handles a stream keeps after the recorder call returns.
struct Shared {
    sink: Arc<dyn RecordSink>,
    model: String,
    pending: PendingRecords,
}

impl Shared {
    /// Hands `rec` to the sink on a task of its own, so the caller never waits for storage;
    /// [`PendingRecords::drain`] does. Outside a tokio runtime the task is returned instead.
    fn persist(self, ctx: Ctx, rec: CallRecord) -> Option<impl Future<Output = ()> + Send> {
        let (before, pending) = self.pending.enqueue(&rec.session_id);
        let sink = self.sink;
        let task = async move {
            let _pending = pending;
            if let Some(stored) = before {
                stored.cancelled().await;
            }
            sink.record(ctx, rec).await;
        };
        match tokio::runtime::Handle::try_current() {
            Ok(rt) => {
                rt.spawn(task);
                None
            }
            Err(_) => Some(task),
        }
    }
}

/// What a call knows before the provider answers.
struct CallMeta {
    start: Instant,
    session: String,
    context: Option<ContextMetrics>,
    /// `Some` iff body recording is on for this call.
    req_body: Option<String>,
    capt: Option<Arc<Capture>>,
}

/// What the provider answered.
#[derive(Default)]
struct Outcome {
    text: String,
    thinking: String,
    stop_reason: String,
    usage: Usage,
    error: Option<String>,
}

impl CallMeta {
    fn into_record(self, model: &str, out: Outcome) -> CallRecord {
        let latency_ms = elapsed_ms(self.start);
        let capt = self.capt.as_deref();
        let bodies = self.req_body.map(|request| CallBodies {
            request,
            response: serialize_response(&out.text, &out.thinking, &out.stop_reason, out.usage),
            raw_request: capt.map_or_else(String::new, Capture::raw_request),
            raw_response: capt.map_or_else(String::new, Capture::raw_response),
        });
        CallRecord {
            session_id: self.session,
            usage: out.usage,
            latency_ms,
            error: out.error,
            metered: !is_unmetered(model, out.usage),
            context: self.context,
            bodies,
        }
    }
}

struct PreparedCall {
    ctx: Ctx,
    meta: CallMeta,
}

struct StreamState {
    shared: Shared,
    ctx: Ctx,
    meta: CallMeta,
    text_buf: String,
    thinking_buf: String,
    usage: Usage,
    stop_reason: String,
    complete: bool,
}

impl StreamState {
    fn observe(&mut self, ev: &StreamEvent) {
        let record_bodies = self.meta.req_body.is_some();
        match ev {
            StreamEvent::TextDelta(text) if record_bodies => self.text_buf.push_str(text),
            StreamEvent::ThinkingDelta(text) if record_bodies => {
                self.thinking_buf.push_str(text);
            }
            StreamEvent::MessageStart { usage } => self.usage += *usage,
            StreamEvent::MessageDelta { stop_reason, usage } => {
                if let Some(reason) = stop_reason.as_deref().filter(|r| !r.is_empty()) {
                    reason.clone_into(&mut self.stop_reason);
                }
                self.usage.merge_echo(*usage);
            }
            StreamEvent::MessageStop if !self.complete => {
                self.complete = true;
                report_stop(&self.ctx, &self.stop_reason);
            }
            _ => {}
        }
    }

    /// Builds the record and reports metered usage to the context's usage sink.
    fn into_parts(self, error: Option<String>) -> (Shared, Ctx, CallRecord) {
        let out = Outcome {
            text: self.text_buf,
            thinking: self.thinking_buf,
            stop_reason: self.stop_reason,
            usage: self.usage,
            error,
        };
        let rec = self.meta.into_record(&self.shared.model, out);
        if rec.metered {
            report_usage(&self.ctx, rec.usage);
        }
        (self.shared, self.ctx, rec)
    }

    /// Reports the call's usage, then persists its record off the stream.
    async fn finish(self, error: Option<String>) {
        let (shared, ctx, rec) = self.into_parts(error);
        if let Some(task) = shared.persist(ctx, rec) {
            task.await;
        }
    }
}

struct StreamFinishGuard {
    state: Option<StreamState>,
}

impl StreamFinishGuard {
    fn state_mut(&mut self) -> Option<&mut StreamState> {
        self.state.as_mut()
    }

    fn take(&mut self) -> Option<StreamState> {
        self.state.take()
    }
}

impl Drop for StreamFinishGuard {
    fn drop(&mut self) {
        let Some(st) = self.state.take() else {
            return;
        };
        let error = if let Some(ctx_err) = st.ctx.err() {
            Some(ctx_err.to_string())
        } else if !st.complete {
            Some(ERR_STREAM_ABANDONED.to_owned())
        } else {
            None
        };
        let (shared, ctx, rec) = st.into_parts(error);
        if shared.persist(ctx, rec).is_some() {
            error!("[llmrec] stream dropped outside tokio runtime; skipping record");
        }
    }
}

impl Provider for Recorder {
    fn context_window(&self, extended: bool) -> Option<u64> {
        self.inner.context_window(extended)
    }

    fn stream(&self, ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        let prep = self.prepare(ctx, &req);
        let inner = Arc::clone(&self.inner);
        let call_ctx = prep.ctx.clone();
        let initial = StreamState {
            shared: self.shared(),
            ctx: prep.ctx,
            meta: prep.meta,
            text_buf: String::new(),
            thinking_buf: String::new(),
            usage: Usage::default(),
            stop_reason: String::new(),
            complete: false,
        };
        Box::pin(async_stream::stream! {
            let mut guard = StreamFinishGuard { state: Some(initial) };
            let mut events = inner.stream(&call_ctx, req);
            while let Some(item) = events.next().await {
                match item {
                    Err(err) => {
                        let err_msg = err.to_string();
                        if let Some(st) = guard.take() {
                            st.finish(Some(err_msg)).await;
                        }
                        yield Err(err);
                        return;
                    }
                    Ok(ev) => {
                        if let Some(st) = guard.state_mut() {
                            st.observe(&ev);
                        }
                        yield Ok(ev);
                    }
                }
            }
            if let Some(st) = guard.take() {
                if !st.complete {
                    report_stop(&st.ctx, &st.stop_reason);
                }
                st.finish(None).await;
            }
        })
    }

    fn complete<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, Result<Completion, LlmError>> {
        let prep = self.prepare(ctx, &req);
        Box::pin(async move {
            let res = self.inner.complete(&prep.ctx, req).await;
            let out = match &res {
                Ok(done) => {
                    report_stop(&prep.ctx, &done.stop_reason);
                    Outcome {
                        text: done.message.text(),
                        thinking: thinking_text(&done.message),
                        stop_reason: done.stop_reason.clone(),
                        usage: done.usage,
                        error: None,
                    }
                }
                Err(err) => Outcome {
                    error: Some(err.to_string()),
                    ..Outcome::default()
                },
            };
            let rec = prep.meta.into_record(&self.cfg.model, out);
            if rec.metered {
                report_usage(&prep.ctx, rec.usage);
            }
            if let Some(task) = self.shared().persist(prep.ctx, rec) {
                task.await;
            }
            res
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tokio::sync::Notify;

    use super::*;
    use crate::types::ToolSchema;

    struct NoopProvider;
    impl Provider for NoopProvider {
        fn stream(&self, _ctx: &Ctx, _req: CompletionRequest) -> BoxStream<StreamEvent> {
            Box::pin(futures::stream::empty())
        }
        fn complete<'a>(
            &'a self,
            _ctx: &'a Ctx,
            _req: CompletionRequest,
        ) -> BoxFuture<'a, Result<Completion, LlmError>> {
            Box::pin(async { Ok(Completion::default()) })
        }
    }

    /// Streams a fixed, complete message: 10 input tokens, "hi", `end_turn`, 3 output tokens.
    struct FixedStream;
    impl Provider for FixedStream {
        fn stream(&self, _ctx: &Ctx, _req: CompletionRequest) -> BoxStream<StreamEvent> {
            let events = vec![
                Ok(StreamEvent::MessageStart {
                    usage: Usage {
                        input_tokens: 10,
                        ..Usage::default()
                    },
                }),
                Ok(StreamEvent::TextDelta("hi".into())),
                Ok(StreamEvent::MessageDelta {
                    stop_reason: Some("end_turn".into()),
                    usage: Usage {
                        output_tokens: 3,
                        ..Usage::default()
                    },
                }),
                Ok(StreamEvent::MessageStop),
            ];
            Box::pin(futures::stream::iter(events))
        }
        fn complete<'a>(
            &'a self,
            _ctx: &'a Ctx,
            _req: CompletionRequest,
        ) -> BoxFuture<'a, Result<Completion, LlmError>> {
            Box::pin(async { Ok(Completion::default()) })
        }
    }

    #[derive(Default)]
    struct VecSink(Mutex<Vec<CallRecord>>);
    impl RecordSink for VecSink {
        fn record(&self, _ctx: Ctx, rec: CallRecord) -> BoxFuture<'_, ()> {
            self.0.lock().expect("sink lock").push(rec);
            Box::pin(async {})
        }
    }

    fn recorder(inner: Arc<dyn Provider>, sink: &Arc<VecSink>) -> Arc<Recorder> {
        Recorder::new(
            inner,
            Arc::clone(sink) as Arc<dyn RecordSink>,
            RecorderConfig {
                model: "m".into(),
                thinking_level: Some(ThinkingLevel::High),
                ..Default::default()
            },
        )
    }

    #[test]
    fn serialize_request_encodes_empty_system_as_null_and_sorts_keys() {
        let rec = Recorder::new(
            Arc::new(NoopProvider),
            Arc::new(VecSink::default()),
            RecorderConfig {
                model: "m".into(),
                thinking_level: Some(ThinkingLevel::High),
                ..Default::default()
            },
        );
        let req = CompletionRequest {
            system: Vec::new(),
            messages: vec![Message::user_text("hi")],
            tools: vec![ToolSchema {
                name: "Bash".into(),
                description: "ignored".into(),
                input_schema: serde_json::Map::new(),
            }],
            max_tokens: Some(128),
            temperature: Some(0.0),
            stop: vec!["END".into()],
            thinking: Some("disabled".into()),
            ..Default::default()
        };
        assert_eq!(
            rec.serialize_request(&req),
            r#"{"max_tokens":128,"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"stop":["END"],"system":null,"temperature":0.0,"thinking":{"effort":"high","type":"disabled"},"tools":["Bash"],"tools_count":1}"#
        );
        assert_eq!(
            Recorder::new(
                Arc::new(NoopProvider),
                Arc::new(VecSink::default()),
                RecorderConfig {
                    model: "m".into(),
                    ..Default::default()
                },
            )
            .serialize_request(&CompletionRequest::default()),
            r#"{"max_tokens":0,"messages":null,"system":null}"#
        );
    }

    #[tokio::test]
    async fn stop_reported_once_even_on_drop() {
        for drain in [true, false] {
            let sink = Arc::new(VecSink::default());
            let rec = recorder(Arc::new(FixedStream), &sink);
            let calls = Arc::new(Mutex::new(Vec::new()));
            let c = calls.clone();
            let ctx = with_stop_sink(
                &Ctx::background(),
                Arc::new(move |s| c.lock().unwrap().push(s)),
            );
            let mut stream = rec.stream(&ctx, CompletionRequest::default());
            while let Some(ev) = stream.next().await {
                if matches!(ev.unwrap(), StreamEvent::MessageStop) && !drain {
                    break;
                }
            }
            drop(stream);
            assert_eq!(*calls.lock().unwrap(), ["end_turn"]);
        }
    }
    #[tokio::test]
    async fn stream_records_completed_call() {
        let sink = Arc::new(VecSink::default());
        let rec = recorder(Arc::new(FixedStream), &sink);
        let events: Vec<_> = rec
            .stream(&Ctx::background(), CompletionRequest::default())
            .collect()
            .await;
        assert_eq!(events.len(), 4);
        rec.drain().await;
        let got = sink.0.lock().expect("sink lock");
        assert_eq!(got.len(), 1);
        let r = &got[0];
        assert_eq!(r.error, None);
        assert!(r.metered);
        assert_eq!(r.usage.output_tokens, 3);
        let response = &r.bodies.as_ref().expect("bodies recorded").response;
        assert!(
            response.contains(r#""stop_reason":"end_turn""#),
            "{response}"
        );
        assert!(response.contains(r#""text":"hi""#), "{response}");
    }

    #[tokio::test]
    async fn dropped_stream_records_abandoned() {
        let sink = Arc::new(VecSink::default());
        let rec = recorder(Arc::new(FixedStream), &sink);
        let mut stream = rec.stream(&Ctx::background(), CompletionRequest::default());
        assert!(stream.next().await.is_some());
        drop(stream);
        rec.drain().await;
        let got = sink.0.lock().expect("sink lock");
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].error.as_deref(), Some(ERR_STREAM_ABANDONED));
    }

    /// A sink whose storage answers only once it is let go.
    #[derive(Default)]
    struct StalledSink {
        release: Notify,
        stored: AtomicUsize,
    }
    impl RecordSink for StalledSink {
        fn record(&self, _ctx: Ctx, _rec: CallRecord) -> BoxFuture<'_, ()> {
            Box::pin(async {
                self.release.notified().await;
                self.stored.fetch_add(1, Ordering::SeqCst);
            })
        }
    }

    #[tokio::test]
    async fn a_call_ends_before_its_record_is_stored_and_drain_awaits_it() {
        let sink = Arc::new(StalledSink::default());
        let pending = PendingRecords::default();
        let recorder = Recorder::new(
            Arc::new(FixedStream),
            Arc::clone(&sink) as Arc<dyn RecordSink>,
            RecorderConfig {
                model: "m".into(),
                pending: pending.clone(),
                ..Default::default()
            },
        );
        let output = Arc::new(Mutex::new(Vec::new()));
        let o = Arc::clone(&output);
        let ctx = with_usage_sink(
            &Ctx::background(),
            Arc::new(move |u: Usage| o.lock().unwrap().push(u.output_tokens)),
        );

        // Both would hang here if they waited for the sink.
        let events: Vec<_> = recorder
            .stream(&ctx, CompletionRequest::default())
            .collect()
            .await;
        assert_eq!(events.len(), 4);
        assert_eq!(*output.lock().unwrap(), [3], "usage is reported at once");
        recorder
            .complete(&ctx, CompletionRequest::default())
            .await
            .unwrap();
        assert_eq!(
            (pending.count(), sink.stored.load(Ordering::SeqCst)),
            (2, 0)
        );

        // The records outlive their recorder.
        drop(recorder);
        let mut drain = Box::pin(pending.drain());
        assert!(futures::poll!(&mut drain).is_pending());
        tokio::task::yield_now().await;
        sink.release.notify_waiters();
        drain.await;
        assert_eq!(
            (pending.count(), sink.stored.load(Ordering::SeqCst)),
            (0, 2)
        );
    }

    #[tokio::test]
    async fn flush_awaits_the_records_pending_when_called_only() {
        let pending = PendingRecords::default();
        let (_, first) = pending.enqueue("a");
        let mut flush = Box::pin(pending.flush());
        assert!(futures::poll!(&mut flush).is_pending());
        let (before, second) = pending.enqueue("a");
        assert!(before.is_some_and(|b| !b.is_cancelled()));
        drop(first);
        flush.await;
        assert_eq!(pending.count(), 1);
        drop(second);
        pending.drain().await;
    }

    #[test]
    fn a_call_outside_a_tokio_runtime_stores_its_record_before_it_ends() {
        let sink = Arc::new(VecSink::default());
        let rec = recorder(Arc::new(FixedStream), &sink);
        let events: Vec<_> = futures::executor::block_on(
            rec.stream(&Ctx::background(), CompletionRequest::default())
                .collect(),
        );
        assert_eq!(events.len(), 4);
        assert_eq!(sink.0.lock().unwrap().len(), 1);
    }

    /// Stores the first record it gets more slowly than the later ones.
    #[derive(Default)]
    struct SlowStart {
        started: AtomicUsize,
        stored: Mutex<Vec<(String, u64)>>,
    }
    impl RecordSink for SlowStart {
        fn record(&self, _ctx: Ctx, rec: CallRecord) -> BoxFuture<'_, ()> {
            let slow = self.started.fetch_add(1, Ordering::SeqCst) == 0;
            Box::pin(async move {
                if slow {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                }
                let mut stored = self.stored.lock().unwrap();
                stored.push((rec.session_id, rec.usage.output_tokens));
            })
        }
    }

    #[tokio::test(start_paused = true)]
    async fn records_of_one_session_are_stored_in_the_order_of_their_calls() {
        /// Reports the request's `max_tokens` as its output, to tell the calls apart.
        struct Echo;
        impl Provider for Echo {
            fn stream(&self, _ctx: &Ctx, _req: CompletionRequest) -> BoxStream<StreamEvent> {
                Box::pin(futures::stream::empty())
            }
            fn complete<'a>(
                &'a self,
                _ctx: &'a Ctx,
                req: CompletionRequest,
            ) -> BoxFuture<'a, Result<Completion, LlmError>> {
                let mut done = Completion::default();
                done.usage.output_tokens = req.max_tokens.unwrap_or_default().into();
                Box::pin(async { Ok(done) })
            }
        }
        let sink = Arc::new(SlowStart::default());
        let pending = PendingRecords::default();
        // Two recorders, as when a session fails over to another model.
        let recorders = [(); 2].map(|()| {
            Recorder::new(
                Arc::new(Echo),
                Arc::clone(&sink) as Arc<dyn RecordSink>,
                RecorderConfig {
                    pending: pending.clone(),
                    ..Default::default()
                },
            )
        });
        for (i, session) in ["a", "a", "b", "a"].into_iter().enumerate() {
            let ctx = Ctx::background().with_session_id(session);
            let req = CompletionRequest {
                max_tokens: Some(1 + i as u32),
                ..Default::default()
            };
            recorders[i % 2].complete(&ctx, req).await.unwrap();
        }
        pending.drain().await;
        let stored = sink.stored.lock().unwrap();
        let of = |session: &str| -> Vec<u64> {
            let mine = stored.iter().filter(|(s, _)| s == session);
            mine.map(|(_, n)| *n).collect()
        };
        assert_eq!(of("a"), [1, 2, 4]);
        assert_eq!(stored[0], ("b".into(), 3), "another session does not wait");
    }
}
