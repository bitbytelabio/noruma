//! Untouched HTTP wire-body capture for one logical LLM call.
//!
//! [`Recorder`](super::Recorder) creates a [`Capture`] via [`new_capture`] and places it
//! on the request [`Ctx`]. The HTTP transport retrieves it via [`capture_from`], records the first
//! outgoing request body via [`Capture::set_request`], and tees each HTTP attempt's response stream
//! via [`Capture::tee_body`] (or [`Capture::tee_reader`] for sync readers).

use std::fmt::Write as _;
use std::io::{self, Read};
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use serde::{Deserialize, Serialize};

use crate::context::{Body, Ctx};

/// Maximum captured size of one HTTP attempt (`maxAttemptBody = 1 << 20`, 1 MiB).
/// The stream still reaches the caller in full; only the in-memory mirror stops.
pub const MAX_ATTEMPT_BODY: usize = 1 << 20;

/// Maximum number of HTTP attempts one [`Capture`] keeps (`maxCaptureAttempts = 8`).
/// Further attempts pass through unread into the mirror.
pub const MAX_CAPTURE_ATTEMPTS: usize = 8;

/// One HTTP round trip's status code and captured response bytes (`llmrec.Attempt`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attempt {
    /// HTTP status code.
    pub status: i64,
    /// Captured response bytes as text.
    pub body: String,
}

#[derive(Default)]
struct AttemptBuf {
    status: i64,
    body: Vec<u8>,
    full: bool,
}

#[derive(Default)]
struct CaptureInner {
    request: String,
    attempts: Vec<AttemptBuf>,
}

/// Collects the untouched wire bodies of one logical LLM call (`llmrec.Capture`).
///
/// Safe for concurrent access from transport streaming tasks and the recorder snapshot path.
#[derive(Clone, Default)]
pub struct Capture {
    inner: Arc<Mutex<CaptureInner>>,
}

impl std::fmt::Debug for Capture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = lock_inner(&self.inner);
        f.debug_struct("Capture")
            .field("request_len", &st.request.len())
            .field("attempts", &st.attempts.len())
            .finish()
    }
}

#[derive(Clone)]
struct CaptureContextKey(Arc<Capture>);

fn lock_inner(m: &Mutex<CaptureInner>) -> std::sync::MutexGuard<'_, CaptureInner> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn bytes_to_string(b: &[u8]) -> String {
    match std::str::from_utf8(b) {
        Ok(s) => s.to_owned(),
        Err(_) => String::from_utf8_lossy(b).into_owned(),
    }
}

fn record_chunk(inner: &Mutex<CaptureInner>, idx: usize, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    let mut st = lock_inner(inner);
    let Some(a) = st.attempts.get_mut(idx) else {
        return;
    };
    if a.full {
        return;
    }
    let remain = MAX_ATTEMPT_BODY.saturating_sub(a.body.len());
    if data.len() > remain {
        a.body.extend_from_slice(&data[..remain]);
        a.full = true;
    } else {
        a.body.extend_from_slice(data);
    }
}

/// Returns a context carrying a fresh [`Capture`], plus the capture handle.
pub fn new_capture(ctx: &Ctx) -> (Ctx, Arc<Capture>) {
    let c = Arc::new(Capture::default());
    let next = ctx.with_extension(CaptureContextKey(Arc::clone(&c)));
    (next, c)
}

/// Returns the [`Capture`] attached to `ctx`, or `None` when raw capture is off.
pub fn capture_from(ctx: &Ctx) -> Option<Arc<Capture>> {
    ctx.extension::<CaptureContextKey>()
        .map(|k| Arc::clone(&k.0))
}

impl Capture {
    /// Creates a fresh empty capture.
    pub fn new() -> Self {
        Self::default()
    }

    /// Stores the outgoing request body. Retries re-send identical bytes, so only
    /// the first non-empty attempt body is kept.
    pub fn set_request(&self, body: &str) {
        if body.is_empty() {
            return;
        }
        let mut st = lock_inner(&self.inner);
        if st.request.is_empty() {
            st.request = body.to_owned();
        }
    }

    fn open_attempt(&self, status: i64) -> Option<usize> {
        let mut st = lock_inner(&self.inner);
        if st.attempts.len() >= MAX_CAPTURE_ATTEMPTS {
            return None;
        }
        let idx = st.attempts.len();
        st.attempts.push(AttemptBuf {
            status,
            body: Vec::new(),
            full: false,
        });
        Some(idx)
    }

    /// Tees an async [`Body`] stream: opens a new attempt and mirrors streamed chunks
    /// into that attempt without truncating the caller's stream. Capped at [`MAX_ATTEMPT_BODY`]
    /// per attempt and [`MAX_CAPTURE_ATTEMPTS`] attempts total.
    pub fn tee_body(&self, status: i64, mut body: Body) -> Body {
        let Some(idx) = self.open_attempt(status) else {
            return body;
        };
        let inner = Arc::clone(&self.inner);
        Box::pin(async_stream::stream! {
            while let Some(item) = body.next().await {
                if let Ok(chunk) = &item {
                    record_chunk(&inner, idx, chunk);
                }
                yield item;
            }
        })
    }

    /// Synchronous `TeeResponse` helper over any [`Read`]: mirrors reads into a new attempt
    /// without truncating the caller's reads.
    pub fn tee_reader<R: Read>(&self, status: i64, reader: R) -> TeeReader<R> {
        let target = self
            .open_attempt(status)
            .map(|idx| (Arc::clone(&self.inner), idx));
        TeeReader { reader, target }
    }

    /// Returns the outgoing request body as sent, or `""` if nothing was captured.
    pub fn raw_request(&self) -> String {
        lock_inner(&self.inner).request.clone()
    }

    /// Returns the response bytes as received. A single attempt yields the
    /// untouched bytes verbatim; multiple attempts are separated by
    /// `===== attempt i/n — HTTP status =====\n` headers.
    pub fn raw_response(&self) -> String {
        let st = lock_inner(&self.inner);
        match st.attempts.len() {
            0 => String::new(),
            1 => bytes_to_string(&st.attempts[0].body),
            n => {
                let mut out = String::new();
                for (i, a) in st.attempts.iter().enumerate() {
                    let _ = writeln!(out, "===== attempt {}/{n} — HTTP {} =====", i + 1, a.status);
                    let body = bytes_to_string(&a.body);
                    out.push_str(&body);
                    if !body.ends_with('\n') {
                        out.push('\n');
                    }
                }
                out
            }
        }
    }

    /// Returns every captured round trip in order, always with its status code.
    pub fn attempts(&self) -> Vec<Attempt> {
        let st = lock_inner(&self.inner);
        st.attempts
            .iter()
            .map(|a| Attempt {
                status: a.status,
                body: bytes_to_string(&a.body),
            })
            .collect()
    }
}

/// Synchronous reader returned by [`Capture::tee_reader`].
pub struct TeeReader<R> {
    reader: R,
    target: Option<(Arc<Mutex<CaptureInner>>, usize)>,
}

impl<R> TeeReader<R> {
    /// Consumes the tee wrapper and returns the inner reader.
    pub fn into_inner(self) -> R {
        self.reader
    }
}

impl<R: Read> Read for TeeReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.reader.read(buf)?;
        if n > 0
            && let Some((inner, idx)) = &self.target
        {
            record_chunk(inner, *idx, &buf[..n]);
        }
        Ok(n)
    }
}
