//! LLM failover. [`Pool`] is a [`Provider`] that walks an ordered chain of members (model
//! providers) and moves to the next one when the current one cannot serve the request: out of
//! credit, revoked key, rate-limited past the SDK's own retries, or down. [`Registry`] keeps every
//! member's circuit-breaker [`State`] for the whole process: when a task finds a member out of
//! credit, every other task skips it at once, and rebuilding the pool never forgets which backends
//! are broken.

use std::collections::{BTreeMap, HashMap};
use std::error::Error as StdError;
use std::fmt;
use std::mem;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use chrono::{DateTime, TimeDelta, Utc};
use futures::StreamExt as _;

use crate::context::{BoxFuture, BoxStream, Ctx};
use crate::error::{CtxError, HttpStatusError, LlmError, find_in_source_chain};
use crate::provider::{Completion, Provider};
use crate::retry::is_account_rejection;
use crate::types::{CompletionRequest, ContentBlock, ProviderFormat, StreamEvent};

/// The rank the caller gives the chain head (the active model, or an explicitly bound one) so it
/// outranks every other member.
pub const RANK_HEAD: i64 = i64::MAX - 1;

/// The cooling-off ladder, indexed by trip count: the 1st trip cools for a minute,
/// the 2nd for five, everything after that for half an hour.
const BACKOFF: [Duration; 3] = [
    Duration::from_secs(60),
    Duration::from_secs(300),
    Duration::from_secs(1800),
];

/// The default number of consecutive transient failures (429 / 5xx / network)
/// that trip the breaker; deterministic failures trip on the first.
const SOFT_TRIP_AFTER: i64 = 3;

/// How often in a row a member may break off its answer to one session before the session's next
/// request tries the others first. Below the harness's three repeats of such an answer.
const CUTS_BEFORE_SPARE: u32 = 2;

/// How many sessions with a broken-off answer the registry remembers; past it, it starts over.
const CUT_SESSIONS: usize = 1024;

/// Why the pool could not serve a request. The pool's final [`LlmError`] carries it as its
/// source, so callers find it with [`LlmError::downcast_source`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Every member of the failover chain failed; holds the last member's error text.
    #[error("LLM failover: all profiles unavailable: {last_error}")]
    Exhausted { last_error: String },
}

/// One member of the chain, already built into a provider. The caller may wrap the provider with
/// a recorder, so a failed attempt is still recorded under its own member.
pub struct Member {
    /// The member's id, keying its breaker state in the [`Registry`].
    pub id: String,
    /// Display name, for logs and the UI.
    pub name: String,
    /// Model, for logs and the UI.
    pub model: String,
    /// Wire format (display only).
    pub format: ProviderFormat,
    /// The ordering key the caller assigned: members sharing a rank take turns leading. The
    /// caller encodes "this member heads the chain" as [`RANK_HEAD`].
    pub rank: i64,
    /// The model's context window in tokens (0: unknown). A member whose window cannot hold
    /// the request is skipped rather than made to fail on it.
    pub window_tokens: u32,
    /// The member's provider.
    pub prov: Arc<dyn Provider>,
}

impl fmt::Debug for Member {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Member")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("model", &self.model)
            .field("format", &self.format)
            .field("rank", &self.rank)
            .field("window_tokens", &self.window_tokens)
            .finish_non_exhaustive()
    }
}

/// A [`Provider`] that fails over across an ordered chain of members. Safe for
/// concurrent use: members are immutable, and all mutable state lives in the shared
/// [`Registry`] and the rotation counter.
#[derive(Debug)]
pub struct Pool {
    members: Vec<Arc<Member>>, // chain order
    health: Arc<Registry>,
    rr: AtomicU64, // rotates the starting point within an equal-rank group
}

impl Pool {
    /// A pool over `members`, already in chain order; `None` for an empty chain (the
    /// caller then uses the bare provider). Without a registry the pool gets its own. A
    /// single-member pool behaves exactly like its provider.
    #[must_use]
    pub fn new(members: Vec<Arc<Member>>, health: Option<Arc<Registry>>) -> Option<Pool> {
        if members.is_empty() {
            return None;
        }
        Some(Pool {
            members,
            health: health.unwrap_or_default(),
            rr: AtomicU64::new(0),
        })
    }

    /// The chain, in order.
    #[must_use]
    pub fn members(&self) -> &[Arc<Member>] {
        &self.members
    }

    /// The first member of the chain.
    #[must_use]
    pub fn head(&self) -> &Arc<Member> {
        // `new` refuses an empty chain.
        &self.members[0]
    }

    /// The members to try: those not cooling off and whose window can hold the
    /// request, each run of equal ranks rotated so it shares the load. Never empty: with
    /// everything filtered out the head is probed anyway, since stalling the engine is worse
    /// than one more failed request.
    fn order(&self, req: &CompletionRequest) -> Vec<Arc<Member>> {
        let est = estimate_tokens(req);
        let mut open: Vec<Arc<Member>> = self
            .members
            .iter()
            .filter(|m| {
                !self.health.is_open(&m.id)
                    && !(m.window_tokens > 0 && est > i64::from(m.window_tokens))
            })
            .cloned()
            .collect();
        if open.is_empty() {
            return self.members[..1].to_vec();
        }
        rotate_groups(&mut open, self.rr.fetch_add(1, Ordering::Relaxed));
        if let Some(session) = req.session_id.as_deref() {
            // A stable sort: the others keep their order.
            open.sort_by_cached_key(|m| self.health.keeps_cutting(session, &m.id));
        }
        open
    }
}

impl Provider for Pool {
    // All eligible fallbacks must fit. Unknown windows do not mask known limits.
    fn context_window(&self, extended: bool) -> Option<u64> {
        self.members
            .iter()
            .filter_map(|m| {
                m.prov
                    .context_window(extended)
                    .into_iter()
                    .chain((m.window_tokens > 0).then_some(m.window_tokens as u64))
                    .min()
            })
            .min()
    }

    /// Streams with failover. A member may only be abandoned before it has yielded any event:
    /// once output reached the caller, re-sending the request elsewhere would duplicate it, so
    /// a mid-stream failure is surfaced as is. The failures failover exists for (402, 401, 429,
    /// 5xx) surface while the request is established, inside that safe window. A leading
    /// `MessageStart` carries no output: it is held back until the member yields more, so an
    /// overload right after it still fails over.
    ///
    /// A failure after output still counts against the member, so that a caller asking again
    /// gets another one when it keeps breaking off.
    fn stream(&self, ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        let order = self.order(&req);
        let health = Arc::clone(&self.health);
        let session = req.session_id.clone().unwrap_or_default();
        let ctx = ctx.clone();
        Box::pin(async_stream::stream! {
            let mut req = req;
            let mut last_err: Option<String> = None;
            for (i, m) in order.iter().enumerate() {
                let attempt = if i + 1 < order.len() { req.clone() } else { mem::take(&mut req) };
                let mut emitted = false;
                let mut held: Option<StreamEvent> = None;
                let mut failed: Option<LlmError> = None;
                let mut events = m.prov.stream(&ctx, attempt);
                while let Some(item) = events.next().await {
                    match item {
                        Ok(ev @ StreamEvent::MessageStart { .. }) if !emitted => {
                            held = Some(ev);
                        }
                        Ok(ev) => {
                            if let Some(start) = held.take() {
                                yield Ok(start);
                            }
                            emitted = true;
                            yield Ok(ev);
                        }
                        Err(e) => {
                            if !emitted && should_failover(&ctx, &e) {
                                failed = Some(e); // safe window: nothing reached the caller
                                break;
                            }
                            if emitted && should_failover(&ctx, &e) {
                                let text = e.to_string();
                                let (tripped, msg) = health.record_cut(&session, &m.id, &text);
                                log_attempt(m, None, tripped, &msg, &text);
                            }
                            if let Some(start) = held.take() {
                                yield Ok(start);
                            }
                            yield Err(e); // terminal error handed to the caller
                            return;
                        }
                    }
                }
                drop(events);
                if failed.is_none()
                    && let Some(start) = held.take()
                {
                    yield Ok(start);
                }
                let Some(err) = failed else {
                    health.record_call(&ctx, &m.id, /* stream= */ true, /* committed= */ false, None);
                    health.answered(&session);
                    return;
                };
                let (tripped, msg) = health.record_call(&ctx, &m.id, true, false, Some(&err));
                let text = err.to_string();
                log_attempt(m, order.get(i + 1), tripped, &msg, &text);
                last_err = Some(text);
            }
            yield Err(exhausted(order.len(), last_err));
        })
    }

    /// Completes with failover. A non-streaming request never delivers partial output, so
    /// every failover-eligible failure can move on to the next member.
    fn complete<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, crate::Result<Completion>> {
        let order = self.order(&req);
        Box::pin(async move {
            let mut req = req;
            let mut last_err: Option<String> = None;
            for (i, m) in order.iter().enumerate() {
                let attempt = if i + 1 < order.len() {
                    req.clone()
                } else {
                    mem::take(&mut req)
                };
                let err = match m.prov.complete(ctx, attempt).await {
                    Ok(c) => {
                        self.health.record_call(
                            ctx, &m.id, /* stream= */ false, /* committed= */ false, None,
                        );
                        return Ok(c);
                    }
                    Err(e) => e,
                };
                if !should_failover(ctx, &err) {
                    // Cancellation or a deterministic 4xx: surfaced as is; an atomic call
                    // clears the member's state.
                    self.health
                        .record_call(ctx, &m.id, false, false, Some(&err));
                    return Err(err);
                }
                let (tripped, msg) = self
                    .health
                    .record_call(ctx, &m.id, false, false, Some(&err));
                let text = err.to_string();
                log_attempt(m, order.get(i + 1), tripped, &msg, &text);
                last_err = Some(text);
            }
            Err(exhausted(order.len(), last_err))
        })
    }
}

/// The logs of one failed attempt: the breaker opening, and the move to the next member.
fn log_attempt(m: &Member, next: Option<&Arc<Member>>, tripped: bool, msg: &[u8], err: &str) {
    if tripped {
        tracing::warn!(member = %m.name, model = %m.model, reason = %String::from_utf8_lossy(msg), "[failover] member breaker tripped");
    }
    if let Some(n) = next {
        tracing::warn!(
            from_member = %m.name, from_model = %m.model, to_member = %n.name, to_model = %n.model,
            reason = %String::from_utf8_lossy(&trim_err(err.as_bytes())), "[failover] LLM failover"
        );
    }
}

/// The chain is exhausted: the error carries the last member's failure.
fn exhausted(members: usize, last_err: Option<String>) -> LlmError {
    let last_error = last_err.unwrap_or_default();
    tracing::error!(members, last_err = %String::from_utf8_lossy(&trim_err(last_error.as_bytes())), "[failover] failover chain exhausted, all members failed");
    LlmError::external(Error::Exhausted { last_error })
}

/// Rotates each run of equal-ranked members by `n`, so members sharing a rank take turns going
/// first. The chain head has its own rank and stays at the front.
fn rotate_groups(ms: &mut [Arc<Member>], n: u64) {
    let mut i = 0;
    while i < ms.len() {
        let rank = ms[i].rank;
        let j = i + ms[i..].iter().take_while(|m| m.rank == rank).count();
        let g = &mut ms[i..j];
        // The remainder is below `g.len()`, so it fits a `usize`.
        g.rotate_left(usize::try_from(n % g.len() as u64).unwrap_or(0));
        i = j;
    }
}

/// The HTTP status carried by an error or its source chain, or 0 (transport failure).
fn status_of(err: &(dyn StdError + 'static)) -> u16 {
    find_in_source_chain::<HttpStatusError>(err).map_or(0, |h| h.status)
}

/// Whether the error is a 400 about the account rather than the request.
fn is_account_error(err: &(dyn StdError + 'static)) -> bool {
    find_in_source_chain::<HttpStatusError>(err)
        .is_some_and(|h| is_account_rejection(h.status, &h.body))
}

/// Whether a failure justifies trying the next member. Never on cancellation (the user stopping a
/// task, or its timeout: burning a backup key would waste credit and blur the diagnosis), never on
/// a 400 (a bad request fails the same everywhere) unless it is about the member's account; always
/// on a transport failure (no status).
fn should_failover(ctx: &Ctx, err: &(dyn StdError + 'static)) -> bool {
    if ctx.err().is_some() || find_in_source_chain::<CtxError>(err).is_some() {
        return false;
    }
    match status_of(err) {
        0 => true,
        400 => is_account_error(err),
        401 | 402 | 403 | 404 | 408 | 429 => true,
        code => code >= 500,
    }
}

/// Whether `err` is a deterministic failure (the member keeps failing until a human fixes it),
/// which opens the breaker on the first occurrence.
fn is_hard_failure(err: &(dyn StdError + 'static)) -> bool {
    matches!(status_of(err), 401..=404) || is_account_error(err)
}

/// An error text for logs and the UI, newlines as spaces, trimmed, and cut at 300
/// bytes on a rune boundary with `…` appended.
fn trim_err(text: &[u8]) -> Vec<u8> {
    // Trimming before the newline replacement is the same: both are single-byte spaces.
    let t = text.trim_ascii();
    let (body, tail) = if t.len() > 300 {
        let mut cut = 300;
        // Back off UTF-8 continuation bytes (10xxxxxx).
        while cut > 0 && t[cut] & 0xC0 == 0x80 {
            cut -= 1;
        }
        (&t[..cut], "…")
    } else {
        (t, "")
    };
    let mut s = Vec::with_capacity(body.len() + tail.len());
    s.extend(body.iter().map(|&b| if b == b'\n' { b' ' } else { b }));
    s.extend_from_slice(tail.as_bytes());
    s
}

/// A crude size of the request (~3.5 chars per token, biased to over-estimate) that tells "fits"
/// from "nowhere near". The response budget counts: a provider rejects prompt plus max_tokens
/// beyond its window with a 400, which never fails over.
fn estimate_tokens(req: &CompletionRequest) -> i64 {
    let mut n: usize = req.system.iter().map(String::len).sum();
    n = req
        .messages
        .iter()
        .fold(n, |n, m| n.saturating_add(blocks_len(m.blocks())));
    for t in &req.tools {
        // The schema is a decoded map: charge a flat ~120 chars per top-level property.
        let props = t.input_schema.len().saturating_mul(120);
        n = n.saturating_add(t.name.len() + t.description.len() + props);
    }
    if let Some(max_tokens) = req.max_tokens {
        // tokens to chars
        n = n.saturating_add((max_tokens as usize).saturating_mul(7) / 2);
    }
    i64::try_from(n.saturating_mul(2) / 7).unwrap_or(i64::MAX)
}

/// Characters a model reads from `bs`, nested tool results included.
fn blocks_len(bs: &[ContentBlock]) -> usize {
    bs.iter()
        .map(|b| match b {
            ContentBlock::Text { text } => text.len(),
            ContentBlock::Thinking { thinking, .. } => thinking.len(),
            ContentBlock::ToolUse { name, input, .. } => {
                name.len() + input.as_deref().map_or(0, |r| r.get().len())
            }
            ContentBlock::CompactBoundary { input } => {
                input.as_deref().map_or(0, |r| r.get().len())
            }
            ContentBlock::ToolResult { content, .. } => blocks_len(content),
            _ => 0,
        })
        .fold(0, usize::saturating_add)
}

/// One member's circuit-breaker state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    /// Consecutive failures; reset by a success.
    pub fails: i64,
    /// Total trips; indexes the backoff ladder.
    pub trips: i64,
    /// Unset or past: closed (usable).
    pub open_until: Option<DateTime<Utc>>,
    /// The shortened error text of the last failure (raw bytes; may hold invalid UTF-8).
    pub last_error: Vec<u8>,
    /// When the last failure happened; unset when there was none.
    pub last_at: Option<DateTime<Utc>>,
}

impl State {
    /// Whether the breaker is open now (the member should be skipped).
    #[must_use]
    pub fn open(&self) -> bool {
        self.open_until.is_some_and(|until| Utc::now() < until)
    }
}

/// Mirrors a state change to a store, keyed by member id. It runs while the registry lock is
/// held, so a later change to the same member cannot be queued ahead of it; it must not call back
/// into the registry or wait on I/O.
pub type Persist = Box<dyn Fn(&str, State) + Send + Sync>;

/// Drops a member's persisted state (lock held, like [`Persist`]).
pub type Forget = Box<dyn Fn(&str) + Send + Sync>;

#[derive(Default)]
struct Inner {
    m: HashMap<String, State>,
    // Per session, how often each member broke off since the session's last whole answer. Apart
    // from `State`: a member that serves short answers well clears that all the time.
    cuts: HashMap<String, HashMap<String, u32>>,
    // Operator overrides; 0 / zero means the built-in default / ladder.
    soft_trip: i64,
    cooldown: Duration,
}

/// The cooling-off window for the `trips`-th trip (1-based): the fixed override when set, else
/// the ladder, whose last rung repeats. `Err` carries the out-of-range ladder index when
/// `trips <= 0`.
fn cool_for(cooldown: Duration, trips: i64) -> Result<Duration, i64> {
    if !cooldown.is_zero() {
        return Ok(cooldown);
    }
    let i = trips.wrapping_sub(1);
    match usize::try_from(i) {
        Ok(i) => Ok(BACKOFF[i.min(BACKOFF.len() - 1)]),
        Err(_) => Err(i),
    }
}

/// The circuit-breaker state of every member, keyed by member id. Safe for concurrent use;
/// every method takes one lock.
pub struct Registry {
    inner: Mutex<Inner>,
    persist: Option<Persist>,
    forget: Option<Forget>,
}

impl Default for Registry {
    /// A registry without persistence callbacks.
    fn default() -> Registry {
        Registry::new(None, None)
    }
}

impl fmt::Debug for Registry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Registry").finish_non_exhaustive()
    }
}

impl Registry {
    /// An empty registry; `persist` and `forget` may be `None` (no store).
    #[must_use]
    pub fn new(persist: Option<Persist>, forget: Option<Forget>) -> Registry {
        Registry {
            inner: Mutex::new(Inner::default()),
            persist,
            forget,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner
            .lock()
            // INFALLIBLE: only a persist/forget callback that panicked under the lock poisons it,
            // which is a bug in the caller's callback; `trip` releases the lock before its own
            // panic.
            .expect("failover registry lock poisoned by a panicking callback")
    }

    /// Sets the trip policy: `soft_trip` consecutive transient failures trip the breaker (0: the
    /// default 3; negative: never, leaving only deterministic failures); `cooldown` is a fixed
    /// window (zero: the 1min/5min/30min ladder).
    pub fn set_policy(&self, soft_trip: i64, cooldown: Duration) {
        let mut g = self.lock();
        g.soft_trip = soft_trip;
        g.cooldown = cooldown;
    }

    /// Seeds state loaded from a store at startup (no persistence).
    pub fn restore(&self, member_id: &str, st: State) {
        self.lock().m.insert(member_id.to_owned(), st);
    }

    /// A copy of one member's state (the default when untracked).
    #[must_use]
    pub fn get(&self, member_id: &str) -> State {
        self.lock().m.get(member_id).cloned().unwrap_or_default()
    }

    /// Whether a member is in its cooling-off window.
    #[must_use]
    pub fn is_open(&self, member_id: &str) -> bool {
        self.lock().m.get(member_id).is_some_and(State::open)
    }

    /// Records a successful call: it clears the member's counters and forgets its state; a clean
    /// or untracked member is left alone.
    pub fn pass(&self, member_id: &str) {
        let mut g = self.lock();
        match g.m.get(member_id) {
            Some(st) if st.fails != 0 || st.trips != 0 || st.open_until.is_some() => {}
            _ => return,
        }
        g.m.remove(member_id);
        if let Some(forget) = &self.forget {
            forget(member_id);
        }
    }

    /// Records a failed call. `hard` (no credit, bad key, missing model) opens the
    /// breaker at once; a transient failure needs the soft-trip threshold in a row. Returns
    /// whether this call opened the breaker.
    ///
    /// # Panics
    ///
    /// When the breaker opens on the ladder (no fixed cooldown) for a member restored with a
    /// negative trip count, an invalid state. The lock is released first, and the counters
    /// written before the panic stay.
    pub fn trip(&self, member_id: &str, err_msg: &[u8], hard: bool) -> bool {
        let mut g = self.lock();
        let soft_trip = match g.soft_trip {
            0 => SOFT_TRIP_AFTER,
            n => n.max(0), // negative: 0, "never soft-trip"
        };
        let cooldown = g.cooldown;
        let st = g.m.entry(member_id.to_owned()).or_default();
        st.fails = st.fails.wrapping_add(1);
        st.last_error.clear();
        st.last_error.extend_from_slice(err_msg);
        st.last_at = Some(Utc::now());
        let mut tripped = false;
        if hard || (soft_trip > 0 && st.fails >= soft_trip) {
            st.trips = st.trips.wrapping_add(1);
            let cool = match cool_for(cooldown, st.trips) {
                Ok(d) => d,
                Err(i) => {
                    drop(g);
                    // INFALLIBLE: trips <= 0 only after a restore with a negative trip count,
                    // which a store never holds.
                    panic!("failover: backoff ladder index {i} out of range");
                }
            };
            st.open_until =
                Utc::now().checked_add_signed(TimeDelta::from_std(cool).unwrap_or(TimeDelta::MAX));
            st.fails = 0; // counted into this trip; start fresh for the half-open probe
            tripped = true;
        }
        if let Some(persist) = &self.persist {
            persist(member_id, st.clone());
        }
        tripped
    }

    /// Applies the failover health policy to one provider call, the policy the [`Pool`] applies
    /// to each member attempt, for callers that run a provider directly. `stream` tells a
    /// streaming call from an atomic one; `committed` says whether a stream already handed an
    /// event to its caller.
    ///
    /// - success (`err` is `None`) passes;
    /// - a failure that does not fail over (cancellation, a deterministic 4xx) is ignored on a
    ///   stream and passes on an atomic call;
    /// - a failover-eligible failure trips; one that broke off a committed stream is transient,
    ///   whatever its text.
    ///
    /// An empty member id is a no-op. Returns whether the breaker opened, and the shortened
    /// error.
    pub fn record_call(
        &self,
        ctx: &Ctx,
        member_id: &str,
        stream: bool,
        committed: bool,
        err: Option<&(dyn StdError + 'static)>,
    ) -> (bool, Vec<u8>) {
        if member_id.is_empty() {
            return (false, Vec::new());
        }
        let Some(err) = err else {
            self.pass(member_id);
            return (false, Vec::new());
        };
        if !should_failover(ctx, err) {
            if !stream {
                self.pass(member_id);
            }
            return (false, Vec::new());
        }
        let hard = !(stream && committed) && is_hard_failure(err);
        let msg = trim_err(err.to_string().as_bytes());
        (self.trip(member_id, &msg, hard), msg)
    }

    /// Records that a member broke off its answer to `session` (empty: unknown) after output
    /// reached the caller: a transient failure, whatever its text. Returns like
    /// [`Self::record_call`].
    fn record_cut(&self, session: &str, member_id: &str, err: &str) -> (bool, Vec<u8>) {
        if !session.is_empty() {
            let mut g = self.lock();
            if g.cuts.len() >= CUT_SESSIONS && !g.cuts.contains_key(session) {
                g.cuts.clear();
            }
            let members = g.cuts.entry(session.to_owned()).or_default();
            *members.entry(member_id.to_owned()).or_default() += 1;
        }
        let msg = trim_err(err.as_bytes());
        (self.trip(member_id, &msg, false), msg)
    }

    /// Whether the member broke off this session's answer too often to be asked first again.
    fn keeps_cutting(&self, session: &str, member_id: &str) -> bool {
        self.lock()
            .cuts
            .get(session)
            .and_then(|members| members.get(member_id))
            .is_some_and(|&n| n >= CUTS_BEFORE_SPARE)
    }

    /// Records that `session` got a whole answer: the next one starts at the head again.
    fn answered(&self, session: &str) {
        self.lock().cuts.remove(session);
    }

    /// Clears one member's state (the UI's "Recover now") and forgets it.
    pub fn reset(&self, member_id: &str) {
        let mut g = self.lock();
        for members in g.cuts.values_mut() {
            members.remove(member_id);
        }
        g.m.remove(member_id);
        if let Some(forget) = &self.forget {
            forget(member_id);
        }
    }

    /// A copy of all tracked state, ordered by member id.
    #[must_use]
    pub fn snapshot(&self) -> BTreeMap<String, State> {
        self.lock()
            .m
            .iter()
            .map(|(id, st)| (id.clone(), st.clone()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_err_keeps_invalid_utf8_bytes() {
        assert_eq!(trim_err(b"\xff\n\xfe "), vec![0xff, b' ', 0xfe]);
    }
}
