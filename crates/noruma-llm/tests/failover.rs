//! Failover pool and circuit-breaker behavior through the public API, including streaming and
//! concurrent use.

use std::assert_matches;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration as StdDuration;

use chrono::{DateTime, TimeDelta, Utc};
use futures::StreamExt as _;
use futures::executor::block_on;
use http::HeaderMap;
use noruma_llm::context::{BoxFuture, BoxStream, Ctx};
use noruma_llm::failover::{Error, Member, Pool, RANK_HEAD, Registry, State};
use noruma_llm::{
    Accumulator, Completion, CompletionRequest, CtxError, HttpStatusError, LlmError, Message,
    Provider, ProviderFormat, StreamEvent, Usage,
};

const SECOND: i64 = 1_000_000_000;

/// An upstream HTTP error with `status`, displayed as `<message>`.
fn http_err(status: u16, message: &str) -> LlmError {
    LlmError::HttpStatus(Box::new(HttpStatusError {
        status,
        body: String::new(),
        headers: HeaderMap::new(),
        message: message.to_owned(),
    }))
}

/// How one call of a fake ends.
#[derive(Clone, Copy)]
enum End {
    Clean,
    Status(u16),
    Text(&'static str),
    Canceled,
}

/// A fake provider: call n yields `events[n]`, then ends with `ends[n]`; both repeat their last entry.
struct Fake {
    calls: AtomicUsize,
    events: Vec<Vec<&'static str>>,
    ends: Vec<End>,
}

fn at<T: Clone>(s: &[T], n: usize) -> Option<T> {
    s.get(n.min(s.len().checked_sub(1)?)).cloned()
}

impl Provider for Fake {
    fn context_window(&self, extended: bool) -> Option<u64> {
        Some(if extended { 922_000 } else { 272_000 })
    }
    fn stream(&self, _ctx: &Ctx, _req: CompletionRequest) -> BoxStream<StreamEvent> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        let mut items: Vec<noruma_llm::Result<StreamEvent>> = at(&self.events, n)
            .unwrap_or_default()
            .into_iter()
            .map(|t| Ok(StreamEvent::TextDelta(t.to_owned())))
            .collect();
        items.push(match at(&self.ends, n).unwrap_or(End::Clean) {
            End::Clean => Ok(StreamEvent::MessageStop),
            End::Status(code) => Err(http_err(code, &format!("anthropic: status {code}: nope"))),
            End::Text(t) => Err(LlmError::message(t)),
            End::Canceled => Err(CtxError::Canceled.into()),
        });
        futures::stream::iter(items).boxed()
    }

    fn complete<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, noruma_llm::Result<Completion>> {
        let mut events = self.stream(ctx, req);
        Box::pin(async move {
            let mut acc = Accumulator::new();
            while let Some(ev) = events.next().await {
                acc.add(&ev?);
            }
            Ok(Completion {
                message: acc.message(),
                stop_reason: acc.stop_reason.clone(),
                usage: acc.usage,
            })
        })
    }
}

impl Fake {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

/// A provider that always succeeds with one text delta.
fn ok_prov(text: &'static str) -> Arc<Fake> {
    Arc::new(Fake {
        calls: AtomicUsize::new(0),
        events: vec![vec![text]],
        ends: vec![],
    })
}

/// A provider that fails before any event with `status`.
fn fail_prov(status: u16) -> Arc<Fake> {
    Arc::new(Fake {
        calls: AtomicUsize::new(0),
        events: vec![],
        ends: vec![End::Status(status)],
    })
}

fn member(id: &str, name: &str, rank: i64, prov: &Arc<Fake>) -> Member {
    Member {
        id: id.to_owned(),
        name: name.to_owned(),
        model: format!("m{name}"),
        format: ProviderFormat::default(),
        rank,
        window_tokens: 0,
        prov: Arc::clone(prov) as Arc<dyn Provider>,
    }
}

fn pool(members: Vec<Member>, reg: &Arc<Registry>) -> Pool {
    Pool::new(
        members.into_iter().map(Arc::new).collect(),
        Some(Arc::clone(reg)),
    )
    .expect("a non-empty chain")
}

/// The concatenated text and the terminal error.
fn drain(p: &Pool, ctx: &Ctx, req: CompletionRequest) -> (String, Option<LlmError>) {
    let mut events = p.stream(ctx, req);
    block_on(async {
        let mut text = String::new();
        while let Some(item) = events.next().await {
            match item {
                Err(e) => return (text, Some(e)),
                Ok(StreamEvent::TextDelta(t)) => text.push_str(&t),
                Ok(_) => {}
            }
        }
        (text, None)
    })
}

fn bg() -> Ctx {
    Ctx::background()
}

fn req() -> CompletionRequest {
    CompletionRequest::default()
}

/// Nanoseconds from now until `t` (0 when unset).
fn until(t: Option<DateTime<Utc>>) -> i64 {
    t.map_or(0, |t| {
        (t - Utc::now()).num_nanoseconds().unwrap_or(i64::MAX)
    })
}

fn soft(reg: &Registry, id: &str) -> bool {
    reg.trip(id, b"429", /* hard= */ false)
}

#[test]
fn pool_window_tracks_extended_mode_and_member_limit() {
    let p = ok_prov("yes");
    let a = member("a", "a", 0, &p);
    let single = pool(vec![a], &Arc::default());
    let limited = noruma_llm::ratelimit::RateLimit {
        per_second: 1.0,
        ..Default::default()
    }
    .wrap(p.clone());
    for extended in [false, true] {
        assert_eq!(single.context_window(extended), p.context_window(extended));
        assert_eq!(limited.context_window(extended), p.context_window(extended));
    }
    let mut b = member("b", "b", 1, &p);
    b.window_tokens = 125_000;
    assert_eq!(
        pool(vec![member("a", "a", 0, &p), b], &Arc::default()).context_window(true),
        Some(125_000)
    );
}

#[test]
fn failover_on_no_credit() {
    let (a, b) = (fail_prov(402), ok_prov("hello"));
    let p = pool(
        vec![member("1", "a", 10, &a), member("2", "b", 5, &b)],
        &Arc::default(),
    );
    let (got, err) = drain(&p, &bg(), req());
    assert!(err.is_none(), "expected failover to succeed, got {err:?}");
    assert_eq!(got, "hello");
    assert_eq!((a.calls(), b.calls()), (1, 1));
}

/// A 402 is deterministic: one failure opens the breaker, so the next request skips it.
#[test]
fn hard_failure_trips_breaker_immediately() {
    let (a, b) = (fail_prov(402), ok_prov("x"));
    let reg = Arc::default();
    let p = pool(
        vec![member("1", "a", 10, &a), member("2", "b", 5, &b)],
        &reg,
    );
    drain(&p, &bg(), req());
    assert!(
        reg.is_open("1"),
        "402 should have tripped the breaker on the first failure"
    );
    drain(&p, &bg(), req());
    assert_eq!(a.calls(), 1, "tripped member was called again");
    assert_eq!(b.calls(), 2);
}

#[test]
fn soft_failure_needs_repeats() {
    let reg = Registry::default();
    assert!(
        !soft(&reg, "1") && !soft(&reg, "1"),
        "tripped before the 3rd transient failure"
    );
    assert!(soft(&reg, "1"), "should trip on failure #3");
    assert!(reg.is_open("1"));
}

#[test]
fn pass_resets_counters() {
    let reg = Registry::default();
    soft(&reg, "1");
    soft(&reg, "1");
    reg.pass("1");
    assert_eq!(reg.get("1").fails, 0);
    assert!(
        !soft(&reg, "1"),
        "tripped right after a success: counters were not reset"
    );
}

#[test]
fn backoff_ladder_grows() {
    let reg = Registry::default();
    let mut cools = Vec::new();
    for i in 0..5 {
        reg.reset("1");
        reg.restore(
            "1",
            State {
                trips: i,
                ..State::default()
            },
        );
        reg.trip("1", b"402", true);
        cools.push(until(reg.get("1").open_until));
    }
    let want = [60, 300, 1800, 1800, 1800];
    for (got, want) in cools.iter().zip(want) {
        assert!(
            (want * SECOND - SECOND..=want * SECOND).contains(got),
            "cooldown {got}ns, want ~{want}s"
        );
    }
}

/// Once output reached the caller, a mid-stream failure must not move to another model.
#[test]
fn no_failover_after_emit() {
    let a = Arc::new(Fake {
        calls: AtomicUsize::new(0),
        events: vec![vec!["partial"]],
        ends: vec![End::Text("anthropic: status 500: mid-stream drop")],
    });
    let b = ok_prov("full");
    let reg = Arc::default();
    let p = pool(
        vec![member("1", "a", 10, &a), member("2", "b", 5, &b)],
        &reg,
    );
    let (got, err) = drain(&p, &bg(), req());
    assert_eq!(
        err.map(|e| e.to_string()).as_deref(),
        Some("anthropic: status 500: mid-stream drop")
    );
    assert_eq!(got, "partial");
    assert_eq!(
        b.calls(),
        0,
        "fell over after emitting output: would duplicate the turn"
    );
    let st = reg.get("1");
    assert_eq!((st.fails, st.open()), (1, false), "one cut is no trip");
}

/// A member that answers short prompts and cuts every long answer.
struct CutsLong(Arc<Fake>, Arc<Fake>);

impl Provider for CutsLong {
    fn stream(&self, ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        let long = req.session_id.as_deref() == Some("long");
        if long { &self.0 } else { &self.1 }.stream(ctx, req)
    }
    fn complete<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, noruma_llm::Result<Completion>> {
        self.1.complete(ctx, req)
    }
}

/// The harness asks up to four times for an answer that breaks off. A head that cuts it each
/// time is left for the spare by then, also when it answers other conversations in between.
#[test]
fn a_head_that_cuts_every_long_answer_is_left_for_the_spare() {
    for (session, others) in [(None, false), (Some("long"), false), (Some("long"), true)] {
        let cuts = Arc::new(Fake {
            calls: AtomicUsize::new(0),
            events: vec![vec!["partial"]],
            ends: vec![End::Text("anthropic: unexpected EOF")],
        });
        let short = ok_prov("short");
        let mut head = member("1", "a", RANK_HEAD, &cuts);
        if others {
            head.prov = Arc::new(CutsLong(Arc::clone(&cuts), short));
        }
        let spare = ok_prov("full");
        let reg = Arc::default();
        let p = pool(vec![head, member("2", "b", 5, &spare)], &reg);
        let ask = |session: Option<&str>| {
            let session_id = session.map(str::to_owned);
            let req = CompletionRequest {
                session_id,
                ..req()
            };
            drain(&p, &bg(), req)
        };
        let answered = (0..4).any(|_| {
            if others {
                assert_eq!(ask(Some("other")).0, "short", "the head serves the others");
            }
            ask(session).1.is_none()
        });
        assert!(answered, "session {session:?}, others {others}");
        assert_eq!(spare.calls(), 1);
    }
}

/// One cut says nothing about a healthy member: it answers the repeat, which clears the count.
#[test]
fn a_single_cut_does_not_move_a_healthy_head() {
    let head = Arc::new(Fake {
        calls: AtomicUsize::new(0),
        events: vec![vec!["text"]],
        ends: vec![End::Text("anthropic: unexpected EOF"), End::Clean],
    });
    let spare = ok_prov("full");
    let reg = Arc::default();
    let p = pool(
        vec![
            member("1", "a", RANK_HEAD, &head),
            member("2", "b", 5, &spare),
        ],
        &reg,
    );
    let ask = || {
        let session_id = Some("s".to_owned());
        drain(
            &p,
            &bg(),
            CompletionRequest {
                session_id,
                ..req()
            },
        )
        .1
    };
    assert!(ask().is_some());
    assert!(!reg.is_open("1"));
    assert!(ask().is_none());
    assert_eq!((head.calls(), spare.calls()), (2, 0));
    assert_eq!(reg.get("1"), State::default());
}

/// A member that opens the message, then fails with `Some(status)` before any output or answers
/// `text`.
struct Opening {
    fail: Option<u16>,
    text: &'static str,
    calls: AtomicUsize,
}

impl Opening {
    fn new(fail: Option<u16>, text: &'static str) -> Arc<Self> {
        Arc::new(Self {
            fail,
            text,
            calls: AtomicUsize::new(0),
        })
    }
}

impl Provider for Opening {
    fn stream(&self, _ctx: &Ctx, _req: CompletionRequest) -> BoxStream<StreamEvent> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let start = Ok(StreamEvent::MessageStart {
            usage: Usage::default(),
        });
        let rest = match self.fail {
            Some(code) => vec![Err(http_err(code, "anthropic: status 529: overloaded"))],
            None => vec![
                Ok(StreamEvent::TextDelta(self.text.to_owned())),
                Ok(StreamEvent::MessageStop),
            ],
        };
        futures::stream::iter(std::iter::once(start).chain(rest)).boxed()
    }

    fn complete<'a>(
        &'a self,
        _ctx: &'a Ctx,
        _req: CompletionRequest,
    ) -> BoxFuture<'a, noruma_llm::Result<Completion>> {
        Box::pin(async { Err(LlmError::message("unused")) })
    }
}

/// A `MessageStart` carries no output: an overload right after it still fails over, and the
/// caller sees one `MessageStart` (the next member's) followed by that member's text.
#[test]
fn message_start_then_overloaded_fails_over() {
    let (a, b) = (Opening::new(Some(529), ""), Opening::new(None, "from b"));
    let as_member = |id: &str, rank: i64, prov: &Arc<Opening>| Member {
        prov: Arc::clone(prov) as Arc<dyn Provider>,
        ..member(id, id, rank, &ok_prov("unused"))
    };
    let reg = Arc::default();
    let p = pool(vec![as_member("1", 10, &a), as_member("2", 5, &b)], &reg);
    let mut events = p.stream(&bg(), req());
    let (starts, text, err) = block_on(async {
        let (mut starts, mut text, mut err) = (0, String::new(), None);
        while let Some(item) = events.next().await {
            match item {
                Ok(StreamEvent::MessageStart { .. }) => starts += 1,
                Ok(StreamEvent::TextDelta(t)) => text.push_str(&t),
                Ok(_) => {}
                Err(e) => err = Some(e),
            }
        }
        (starts, text, err)
    });
    assert!(err.is_none(), "member 2 answered: {err:?}");
    assert_eq!(starts, 1, "the failed member's start is dropped");
    assert_eq!(text, "from b");
    assert_eq!(
        (
            a.calls.load(Ordering::SeqCst),
            b.calls.load(Ordering::SeqCst)
        ),
        (1, 1)
    );
}

/// Cancelling a task must not burn a backup key, nor count as a member failure.
#[test]
fn no_failover_on_cancel() {
    let (ctx, cancel) = bg().with_cancel();
    cancel.cancel();
    let a = Arc::new(Fake {
        calls: AtomicUsize::new(0),
        events: vec![],
        ends: vec![End::Canceled],
    });
    let b = ok_prov("x");
    let reg = Arc::default();
    let p = pool(
        vec![member("1", "a", 10, &a), member("2", "b", 5, &b)],
        &reg,
    );
    let (_, err) = drain(&p, &ctx, req());
    let err = err.expect("the cancellation surfaces");
    assert_eq!(err.as_ctx_error(), Some(CtxError::Canceled));
    assert_eq!(b.calls(), 0, "failed over on cancellation");
    assert_eq!(
        reg.get("1").fails,
        0,
        "cancellation counted as a member failure"
    );
}

/// Failover eligibility and hardness by status, observed through
/// `record_call` on an atomic call: no failover passes, a soft failure counts, a hard one trips.
#[test]
fn failover_and_hardness_by_status() {
    for (code, failover, hard) in [
        (400, false, false),
        (401, true, true),
        (402, true, true),
        (403, true, true),
        (404, true, true),
        (405, false, false),
        (408, true, false),
        (429, true, false),
        (499, false, false),
        (500, true, false),
        (502, true, false),
        (503, true, false),
        (200, false, false),
    ] {
        let reg = Registry::default();
        let err = http_err(code, &format!("openai: status {code}: body"));
        let (tripped, msg) = reg.record_call(&bg(), "7", false, false, Some(&err));
        assert_eq!(tripped, hard, "status {code}: tripped");
        assert_eq!(!msg.is_empty(), failover, "status {code}: failover");
        assert_eq!(
            reg.get("7").fails,
            i64::from(failover && !hard),
            "status {code}: fails"
        );
    }
    let reg = Registry::default();
    let err = LlmError::message("dial tcp: connection reset by peer");
    assert_eq!(
        reg.record_call(&bg(), "7", false, false, Some(&err)).1,
        b"dial tcp: connection reset by peer",
        "a transport failure (no status) fails over"
    );
}

/// A 400 about the account (Anthropic's spend limit, Gemini's invalid key) fails only there: the
/// next member answers and the breaker opens at once. Other bad requests stay where they are.
#[test]
fn a_bad_request_about_the_account_fails_over() {
    for (body, account) in [
        (
            "You have reached your specified API usage limits. You will regain access on 2026-12-01.",
            true,
        ),
        (
            "You have reached your specified workspace API usage limits.",
            true,
        ),
        (
            "Your credit balance is too low to access the Anthropic API.",
            true,
        ),
        ("API key not valid. Please pass a valid API key.", true),
        (
            "messages.3.content.0: check_rate_limit is not a tool",
            false,
        ),
        ("prompt is too long: 210000 tokens > 200000 maximum", false),
    ] {
        let reg = Registry::default();
        let mut err = http_err(400, "anthropic: status 400");
        if let LlmError::HttpStatus(h) = &mut err {
            h.body = body.to_owned();
        }
        let (tripped, msg) = reg.record_call(&bg(), "7", false, false, Some(&err));
        assert_eq!((tripped, !msg.is_empty()), (account, account), "{body}");
    }
}

/// The status is read from the error's source chain, not its text.
#[test]
fn status_comes_from_the_source_chain() {
    let fails = |err: &LlmError| {
        !Registry::default()
            .record_call(&bg(), "7", false, false, Some(err))
            .1
            .is_empty()
    };
    assert!(
        !fails(&http_err(400, "x").with_context("openai: request")),
        "a wrapped 400 still does not fail over"
    );
    assert!(
        fails(&LlmError::message("openai: status 400: body")),
        "status text without a typed status is a transport failure"
    );
    let ext = LlmError::external(HttpStatusError {
        status: 400,
        body: String::new(),
        headers: HeaderMap::new(),
        message: "host".into(),
    });
    assert!(
        !fails(&ext),
        "a host error carrying a 400 does not fail over"
    );
    let (tripped, _) = Registry::default().record_call(
        &bg(),
        "7",
        false,
        false,
        Some(&http_err(401, "x").with_context("anthropic")),
    );
    assert!(tripped, "a wrapped 401 is a hard failure");

    let (cancelled, cancel) = bg().with_cancel();
    cancel.cancel();
    assert!(
        Registry::default()
            .record_call(&cancelled, "7", false, false, Some(&http_err(500, "x")))
            .1
            .is_empty(),
        "never fail over on a cancelled context"
    );
    let wrapped = LlmError::from(CtxError::Canceled).with_context("x: context canceled");
    assert!(
        !fails(&wrapped),
        "a wrapped cancellation does not fail over"
    );
}

/// The recorded error text is single-line, trimmed, and cut at 300 bytes on a rune boundary.
#[test]
fn recorded_error_is_trimmed_on_rune_boundary() {
    let msg = |text: &str| {
        Registry::default()
            .record_call(&bg(), "7", false, false, Some(&LlmError::message(text)))
            .1
    };
    assert_eq!(msg("  a\nb \n"), b"a b");
    let long = "服务暂时不可用，请稍后重试。".repeat(10);
    let got = msg(&format!("openai: status 503: {long}"));
    assert!(std::str::from_utf8(&got).is_ok(), "cut inside a rune");
    assert!(
        got.ends_with("…".as_bytes()) && got.len() <= 300 + "…".len(),
        "{} bytes",
        got.len()
    );
    let exact = "a".repeat(300);
    assert_eq!(msg(&exact), exact.as_bytes());
    let mut over = "a".repeat(299);
    over.push('é');
    assert_eq!(msg(&over), format!("{}…", "a".repeat(299)).as_bytes());
}

/// A member whose window cannot hold the request is a guaranteed 400: skip it.
#[test]
fn skips_members_too_small_for_request() {
    let (small, big) = (ok_prov("s"), ok_prov("b"));
    let mut ms = member("1", "small", 10, &small);
    ms.window_tokens = 1000;
    let mut mb = member("2", "big", 5, &big);
    mb.window_tokens = 1_000_000;
    let p = pool(vec![ms, mb], &Arc::default());
    let r = CompletionRequest {
        messages: vec![Message::user_text("x".repeat(100_000))],
        ..req()
    };
    assert_eq!(drain(&p, &bg(), r).0, "b");
    assert_eq!(
        small.calls(),
        0,
        "sent a request to a member that can't hold it"
    );
}

/// The estimate is ~3.5 chars per token over the prompt plus the response budget: a window
/// exactly the estimate fits, one token less does not.
#[test]
fn estimate_counts_prompt_and_response_budget() {
    let first = |r: CompletionRequest, window: u32| {
        let (small, big) = (ok_prov("s"), ok_prov("b"));
        let mut ms = member("1", "small", 10, &small);
        ms.window_tokens = window;
        let p = pool(vec![ms, member("2", "big", 5, &big)], &Arc::default());
        drain(&p, &bg(), r).0
    };
    let r = || CompletionRequest {
        system: vec!["x".repeat(3500)],
        max_tokens: Some(100),
        ..req()
    };
    let est = (3500 + 350) * 2 / 7;
    assert_eq!(first(r(), est), "s");
    assert_eq!(first(r(), est - 1), "b");

    let r = || CompletionRequest {
        max_tokens: Some(u32::MAX),
        ..req()
    };
    let est = u32::try_from((u64::from(u32::MAX) * 7 / 2) * 2 / 7).expect("fits u32");
    assert_eq!(first(r(), est), "s");
    assert_eq!(first(r(), est - 1), "b");
}

/// Everything tripped: probing the head beats stalling the engine.
#[test]
fn all_tripped_still_probes_head() {
    let (a, b) = (ok_prov("a"), ok_prov("b"));
    let reg = Arc::new(Registry::default());
    reg.trip("1", b"402", true);
    reg.trip("2", b"402", true);
    let p = pool(
        vec![member("1", "a", 10, &a), member("2", "b", 5, &b)],
        &reg,
    );
    let (got, err) = drain(&p, &bg(), req());
    assert!(err.is_none());
    assert_eq!(
        (got.as_str(), a.calls()),
        ("a", 1),
        "want the head probed as a last resort"
    );
}

#[test]
fn exhausted_chain_reports_clearly() {
    let (a, b) = (fail_prov(402), fail_prov(402));
    let p = pool(
        vec![member("1", "a", 10, &a), member("2", "b", 5, &b)],
        &Arc::default(),
    );
    let err = drain(&p, &bg(), req()).1.expect("an exhausted chain fails");
    assert_matches!(
        err.downcast_source::<Error>(),
        Some(Error::Exhausted { last_error }) if last_error == "anthropic: status 402: nope"
    );
    assert_eq!(
        err.to_string(),
        "LLM failover: all profiles unavailable: anthropic: status 402: nope"
    );
    let err = block_on(p.complete(&bg(), req())).expect_err("still exhausted");
    assert_matches!(
        err.downcast_source::<Error>(),
        Some(Error::Exhausted { .. })
    );
}

/// Equal-rank members take turns leading, so duplicate keys share the load.
#[test]
fn equal_rank_rotates() {
    let (a, b) = (ok_prov("a"), ok_prov("b"));
    let head = member("1", "head", RANK_HEAD, &fail_prov(402));
    let p = pool(
        vec![head, member("2", "a", 5, &a), member("3", "b", 5, &b)],
        &Arc::default(),
    );
    let firsts: Vec<String> = (0..4).map(|_| drain(&p, &bg(), req()).0).collect();
    assert_eq!(firsts, ["a", "b", "a", "b"]);
}

/// The head keeps its own rank and never joins a rotation group.
#[test]
fn head_always_first() {
    let head = ok_prov("H");
    let p = pool(
        vec![
            member("1", "head", RANK_HEAD, &head),
            member("2", "a", 5, &ok_prov("a")),
            member("3", "b", 5, &ok_prov("b")),
        ],
        &Arc::default(),
    );
    for _ in 0..5 {
        assert_eq!(drain(&p, &bg(), req()).0, "H", "head was not tried first");
    }
    assert_eq!(p.head().id, "1");
    assert_eq!(
        p.members()
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        ["1", "2", "3"]
    );
}

#[test]
fn single_member_passthrough() {
    let a = ok_prov("solo");
    let p = pool(vec![member("1", "a", RANK_HEAD, &a)], &Arc::default());
    let (got, err) = drain(&p, &bg(), req());
    assert!(err.is_none());
    assert_eq!(got, "solo");
}

#[test]
fn new_empty_chain_is_none() {
    assert!(
        Pool::new(Vec::new(), None).is_none(),
        "an empty chain yields no pool: callers use the bare provider"
    );
}

#[test]
fn expired_window_is_closed() {
    let reg = Registry::default();
    reg.restore(
        "1",
        State {
            trips: 1,
            open_until: Some(Utc::now() - TimeDelta::seconds(1)),
            ..State::default()
        },
    );
    assert!(!reg.is_open("1"), "expired window should read as closed");
}

/// The window filter charges the response budget as well as the prompt.
#[test]
fn window_filter_charges_max_tokens() {
    let (small, big) = (ok_prov("s"), ok_prov("b"));
    let mut ms = member("1", "small", 10, &small);
    ms.window_tokens = 20_000;
    let mut mb = member("2", "big", 5, &big);
    mb.window_tokens = 1_000_000;
    let p = pool(vec![ms, mb], &Arc::default());
    let r = CompletionRequest {
        messages: vec![Message::user_text("x".repeat(56_000))],
        max_tokens: Some(8192),
        ..req()
    };
    assert_eq!(drain(&p, &bg(), r).0, "b");
    assert_eq!(
        small.calls(),
        0,
        "sent a request whose prompt+max_tokens cannot fit the window"
    );
}

#[test]
fn set_policy_overrides_threshold_and_cooldown() {
    let reg = Registry::default();
    reg.set_policy(2, StdDuration::from_secs(90));
    assert!(!soft(&reg, "1"), "tripped on the first transient failure");
    assert!(soft(&reg, "1"), "should trip on transient failure #2");
    assert!((80 * SECOND..=90 * SECOND).contains(&until(reg.get("1").open_until)));
    reg.trip("1", b"429", true);
    assert!(
        (80 * SECOND..=90 * SECOND).contains(&until(reg.get("1").open_until)),
        "fixed window, no ladder"
    );
}

#[test]
fn set_policy_disables_soft_trip() {
    let reg = Registry::default();
    reg.set_policy(-1, StdDuration::ZERO);
    for i in 1..=10 {
        assert!(
            !soft(&reg, "1"),
            "transient failure #{i} tripped the breaker"
        );
    }
    assert!(!reg.is_open("1"));
    assert!(
        reg.trip("1", b"no credit", true),
        "a hard failure must still trip"
    );
    assert!((50 * SECOND..=60 * SECOND).contains(&until(reg.get("1").open_until)));
}

#[test]
fn zero_policy_keeps_defaults() {
    let reg = Registry::default();
    reg.set_policy(0, StdDuration::ZERO);
    assert!(!soft(&reg, "1") && !soft(&reg, "1"));
    assert!(soft(&reg, "1"));
    assert!((50 * SECOND..=60 * SECOND).contains(&until(reg.get("1").open_until)));
}

/// `record_call` passes, ignores or trips by stream state and error class.
#[test]
fn record_call_policy() {
    let ctx = bg();
    let soft_err = http_err(500, "openai: status 500: down");
    let bad = http_err(400, "openai: status 400: bad request");
    let seed = || {
        let reg = Registry::default();
        reg.record_call(&ctx, "7", false, false, Some(&soft_err));
        assert_eq!(
            (reg.get("7").fails, reg.get("7").trips),
            (1, 0),
            "seed: one soft failure"
        );
        reg
    };
    let counts = |reg: &Registry| (reg.get("7").fails, reg.get("7").trips);

    let reg = seed();
    reg.record_call(&ctx, "7", false, false, None);
    assert_eq!(reg.get("7"), State::default(), "success clears");

    let reg = seed();
    reg.record_call(&ctx, "7", false, false, Some(&bad));
    assert_eq!(
        counts(&reg),
        (0, 0),
        "an atomic 400 clears (Pool::complete policy)"
    );

    let reg = seed();
    reg.record_call(&ctx, "7", true, false, Some(&bad));
    assert_eq!(counts(&reg), (1, 0), "a stream 400 keeps the failure");

    let reg = seed();
    let canceled = LlmError::from(CtxError::Canceled);
    reg.record_call(&ctx, "7", true, false, Some(&canceled));
    assert_eq!(counts(&reg), (1, 0), "a stream cancel keeps the failure");

    let reg = seed();
    let key = http_err(401, "openai: status 401: bad key");
    reg.record_call(&ctx, "7", true, true, Some(&key));
    assert_eq!(counts(&reg), (2, 0), "a cut answer is a transient failure");

    let reg = Registry::default();
    reg.record_call(&ctx, "7", true, false, Some(&soft_err));
    assert_eq!(counts(&reg), (1, 0), "a pre-commit stream failure counts");
    assert!(!reg.get("7").open());

    let reg = Registry::default();
    reg.record_call(&ctx, "7", false, false, Some(&key));
    assert!(
        reg.get("7").trips == 1 && reg.get("7").open(),
        "one hard failure opens the breaker"
    );

    let reg = Registry::default();
    reg.record_call(&ctx, "", false, false, Some(&soft_err));
    assert!(reg.snapshot().is_empty(), "an empty member id is a no-op");
}

/// The pool applies the `record_call` policy to each member attempt.
#[test]
fn pool_feeds_record_call_policy() {
    let a = fail_prov(500);
    let reg = Arc::new(Registry::default());
    let p = pool(
        vec![
            member("1", "a", 10, &a),
            member("2", "b", 5, &ok_prov("full")),
        ],
        &reg,
    );
    assert!(drain(&p, &bg(), req()).1.is_none());
    assert_eq!(
        (reg.get("1").fails, reg.get("1").trips),
        (1, 0),
        "a pre-commit failure counts"
    );
    assert_eq!(
        reg.get("2"),
        State::default(),
        "the backup member stays clean"
    );
}

/// persist and forget run under the registry lock: a second update on the same member cannot
/// be queued before the first callback returns.
#[test]
fn health_callbacks_stay_in_state_order() {
    let entered = Arc::new(AtomicI32::new(0));
    let (first_in_tx, first_in) = mpsc::channel::<()>();
    let (release, release_rx) = mpsc::channel::<()>();
    let release_rx = Mutex::new(release_rx);
    let block: Arc<dyn Fn() + Send + Sync> = Arc::new({
        let entered = Arc::clone(&entered);
        move || {
            if entered.fetch_add(1, Ordering::SeqCst) == 0 {
                first_in_tx
                    .send(())
                    .expect("the test waits for the first callback");
                release_rx
                    .lock()
                    .expect("one blocked callback")
                    .recv()
                    .expect("the test releases the callback");
            }
        }
    });
    let (b1, b2) = (Arc::clone(&block), block);
    let reg = Arc::new(Registry::new(
        Some(Box::new(move |_: &str, _: State| b1())),
        Some(Box::new(move |_: &str| b2())),
    ));
    let r1 = Arc::clone(&reg);
    let trip = thread::spawn(move || r1.trip("1", b"down", true));
    first_in
        .recv_timeout(StdDuration::from_secs(2))
        .expect("trip did not reach persist");
    let (passed_tx, passed) = mpsc::channel::<()>();
    let r2 = Arc::clone(&reg);
    let pass = thread::spawn(move || {
        r2.pass("1");
        passed_tx.send(()).expect("the test waits for pass");
    });
    assert!(
        passed.recv_timeout(StdDuration::from_millis(50)).is_err(),
        "pass ran while trip's persist was still running"
    );
    release.send(()).expect("persist is waiting");
    passed
        .recv_timeout(StdDuration::from_secs(2))
        .expect("pass did not finish after trip released the lock");
    assert!(trip.join().expect("trip thread"), "the hard failure trips");
    pass.join().expect("pass thread");
    assert_eq!(
        entered.load(Ordering::SeqCst),
        2,
        "callbacks: want trip then pass"
    );
}

/// The pool's stream is lazy: the order (and the rotation step) is fixed when
/// `stream` is called, providers run only once the stream is polled, and a caller that stops
/// early leaves the member's state alone.
#[test]
fn stream_is_lazy_and_early_stop_records_nothing() {
    let (a, b) = (ok_prov("a"), ok_prov("b"));
    let reg = Arc::new(Registry::default());
    reg.trip("2", b"429", false);
    let p = pool(vec![member("1", "a", 5, &a), member("2", "b", 5, &b)], &reg);
    drop(p.stream(&bg(), req())); // order [a, b], never polled
    assert_eq!(
        a.calls() + b.calls(),
        0,
        "no provider runs before the first poll"
    );
    let mut events = p.stream(&bg(), req()); // order [b, a]
    let first = block_on(events.next())
        .expect("one event")
        .expect("no error");
    assert!(
        matches!(&first, StreamEvent::TextDelta(t) if t == "b"),
        "the dropped stream still took its rotation turn"
    );
    drop(events);
    assert_eq!(
        reg.get("2").fails,
        1,
        "stopping early neither passes nor trips"
    );
    assert_eq!(drain(&p, &bg(), req()).0, "a");
    assert_eq!(drain(&p, &bg(), req()).0, "b");
    assert_eq!(reg.get("2"), State::default(), "a completed stream passes");
}

/// Many tasks share one pool and one registry.
#[test]
fn pool_is_shared_across_threads() {
    let (a, b) = (ok_prov("a"), ok_prov("b"));
    let p = Arc::new(pool(
        vec![member("1", "a", 5, &a), member("2", "b", 5, &b)],
        &Arc::default(),
    ));
    let workers: Vec<thread::JoinHandle<()>> = (0..4)
        .map(|_| {
            let p = Arc::clone(&p);
            thread::spawn(move || {
                for _ in 0..25 {
                    let (got, err) = drain(&p, &bg(), req());
                    assert!(
                        err.is_none() && (got == "a" || got == "b"),
                        "got {got:?} / {err:?}"
                    );
                }
            })
        })
        .collect();
    for w in workers {
        w.join().expect("worker");
    }
    assert_eq!(a.calls() + b.calls(), 100);
    assert_eq!(
        (a.calls(), b.calls()),
        (50, 50),
        "equal ranks alternate on the shared counter"
    );
}

/// A state restored with a negative trip count panics when the breaker opens on the ladder; the
/// panic leaves the lock released and the counters written before it.
#[test]
fn negative_restored_trips_panic_and_release_the_lock() {
    let reg = Arc::new(Registry::default());
    reg.restore(
        "1",
        State {
            trips: -1,
            ..State::default()
        },
    );
    let r = Arc::clone(&reg);
    let panic = thread::spawn(move || r.trip("1", b"x", true))
        .join()
        .expect_err("trip panics on a negative ladder index");
    assert_eq!(
        panic.downcast_ref::<String>().map(String::as_str),
        Some("failover: backoff ladder index -1 out of range")
    );
    let st = reg.get("1");
    assert_eq!(
        (st.fails, st.trips, st.last_error.as_slice()),
        (1, 0, &b"x"[..]),
        "writes before the panic stay"
    );
    assert!(st.open_until.is_none(), "the window was never set");
    assert!(
        reg.trip("1", b"y", true),
        "the registry still works: trips 1 cools on the first rung"
    );
}

#[test]
fn snapshot_is_ordered_and_reset_forgets() {
    let forgotten = Arc::new(Mutex::new(Vec::new()));
    let f = Arc::clone(&forgotten);
    let reg = Registry::new(
        None,
        Some(Box::new(move |id: &str| {
            f.lock().expect("log").push(id.to_owned());
        })),
    );
    for id in ["5", "3", "9"] {
        reg.trip(id, b"x", true);
    }
    assert_eq!(
        reg.snapshot()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["3", "5", "9"]
    );
    reg.reset("42");
    reg.pass("3");
    reg.pass("77");
    assert_eq!(
        *forgotten.lock().expect("log"),
        ["42", "3"],
        "reset always forgets; pass only a tracked dirty member"
    );
}
