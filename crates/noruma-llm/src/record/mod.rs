//! LLM call recording: a [`Provider`](crate::provider::Provider) decorator ([`Recorder`]) that
//! hands one [`CallRecord`] per call to a [`RecordSink`], with size-only context metrics and the
//! untouched HTTP wire bodies ([`Capture`]).

mod capture;
mod metrics;
mod recorder;

pub use capture::{
    Attempt, Capture, MAX_ATTEMPT_BODY, MAX_CAPTURE_ATTEMPTS, TeeReader, capture_from, new_capture,
};
pub use metrics::{ContextMetrics, measure_context};
pub use recorder::{
    CallBodies, CallRecord, ERR_STREAM_ABANDONED, EnabledFn, PendingRecords, RecordSink, Recorder,
    RecorderConfig, StopSink, UsageSink, with_stop_sink, with_usage_sink,
};
