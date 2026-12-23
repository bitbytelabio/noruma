//! What compaction costs over one long tool-using session: a simulated provider with a prefix
//! cache meters every request a real [`Session`] sends, summaries included. No network, no
//! randomness.
//!
//! `cargo test -p noruma-agentcore --test compaction_cost -- --nocapture` prints the table.

use std::collections::HashSet;
use std::fmt;
use std::hash::{DefaultHasher, Hash as _, Hasher as _};
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use futures::future::BoxFuture;
use noruma_agentcore::{Options, Session};
use noruma_compaction::Config;
use noruma_harness::{Event, TerminalReason};
use noruma_llm::accumulate::Accumulator;
use noruma_llm::boundary;
use noruma_llm::context::{BoxStream, Ctx};
use noruma_llm::error::LlmError;
use noruma_llm::provider::{Completion, Provider};
use noruma_llm::types::{CompletionRequest, StreamEvent, Usage};
use noruma_permission::PermissionMode;
use noruma_tool::schema::{map, s};
use noruma_tool::tool::{Spec, Tool, build, run_fn, text};
use serde::{Deserialize, Serialize};

const TURNS: usize = 150;

/// What the session sent and was billed for.
#[derive(Clone, Copy, Debug, Default)]
struct Bill {
    requests: usize,
    summaries: usize,
    /// Input tokens of every request.
    input: u64,
    /// The part of `input` no earlier request started with.
    uncached: u64,
    /// The part of `uncached` summary requests account for.
    summary_uncached: u64,
    output: u64,
    /// Agent requests that did not start with all of the previous one.
    rewrites: usize,
    /// The largest agent request.
    peak: u64,
    /// Requests longer than the window.
    rejected: usize,
}

impl Bill {
    /// Cost in uncached-input tokens at the usual price ratios: cache read 0.1, cache write
    /// 1.25, output 5.
    fn cost(&self) -> u64 {
        (self.input - self.uncached) / 10 + self.uncached * 5 / 4 + self.output * 5
    }
}

impl fmt::Display for Bill {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "| {} | {} | {}k | {}k | {}k | {}k | {} | {}k | {} | {}k |",
            self.requests,
            self.summaries,
            self.input / 1000,
            self.uncached / 1000,
            self.summary_uncached / 1000,
            self.output / 1000,
            self.rewrites,
            self.peak / 1000,
            self.rejected,
            self.cost() / 1000,
        )
    }
}

/// A prefix-caching model that works through [`TURNS`] tool turns.
struct Model {
    /// The largest request it accepts, in tokens.
    window: u64,
    /// Bytes per 10 tokens.
    density: u64,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    turn: usize,
    rng: u64,
    /// Hash chains of everything sent: the prefixes the cache holds.
    cached: HashSet<u64>,
    /// The chain value of the last agent request.
    last: u64,
    bill: Bill,
}

impl State {
    /// A pseudo-random number in `lo..hi`.
    fn pick(&mut self, lo: u64, hi: u64) -> u64 {
        self.rng = self
            .rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        lo + (self.rng >> 33) % (hi - lo)
    }
}

#[derive(Serialize, Deserialize)]
struct Input {
    size: u64,
    note: String,
}

/// `n` bytes of tool-like output, different for every `seed`.
fn output(seed: u64, n: u64) -> String {
    let mut out = format!("exchange #{seed}\n");
    let mut i = 0;
    while (out.len() as u64) < n {
        out.push_str(&format!(
            "GET /api/v1/orders/{}?expand=items HTTP/1.1 -> 200 application/json {}\n",
            seed * 1000 + i,
            (seed + 7) * (i + 13)
        ));
        i += 1;
    }
    out.truncate(usize::try_from(n).expect("a size"));
    out
}

fn is_summary(req: &CompletionRequest) -> bool {
    req.messages
        .last()
        .is_some_and(|m| m.text().contains("a handoff document for another instance"))
}

impl Model {
    fn meter(&self, req: &CompletionRequest) -> Usage {
        let mut units = vec![
            serde_json::to_string(&req.tools).expect("tools"),
            req.system.join("\n"),
            // Another thinking mode or tool choice starts another message cache.
            format!(
                "{:?}{:?}{:?}",
                req.thinking, req.thinking_level, req.tool_choice
            ),
        ];
        for m in &req.messages {
            for b in m.blocks() {
                units.push(format!(
                    "{}{}",
                    m.role,
                    serde_json::to_string(b).expect("block")
                ));
            }
        }
        let summary = is_summary(req);
        let mut st = self.state.lock().expect("state");
        let (mut hasher, mut bytes, mut cached) = (DefaultHasher::new(), 0, 0);
        let (mut chain, mut extends_last) = (0, false);
        for u in &units {
            u.hash(&mut hasher);
            chain = hasher.finish();
            bytes += u.len() as u64;
            extends_last |= chain == st.last;
            if !st.cached.insert(chain) {
                cached = bytes;
            }
        }
        let tokens = |bytes: u64| bytes * 10 / self.density;
        let (input, uncached) = (tokens(bytes), tokens(bytes - cached));
        let bill = &mut st.bill;
        bill.requests += 1;
        bill.input += input;
        bill.uncached += uncached;
        if summary {
            bill.summaries += 1;
            bill.summary_uncached += uncached;
        } else {
            bill.peak = bill.peak.max(input);
            bill.rewrites += usize::from(bill.requests > 1 && !extends_last);
            st.last = chain;
        }
        Usage {
            input_tokens: input,
            cache_read_tokens: input - uncached,
            cache_write_tokens: uncached,
            ..Usage::default()
        }
    }

    /// The next step of the run: a little prose and one or two tool calls.
    fn turn(&self) -> (Vec<StreamEvent>, &'static str) {
        let mut st = self.state.lock().expect("state");
        st.turn += 1;
        let n = st.turn;
        let prose = st.pick(200, 900);
        let mut ev = vec![StreamEvent::TextDelta(output(n as u64, prose))];
        if n > TURNS {
            return (ev, "end_turn");
        }
        let calls = if st.pick(0, 10) == 0 { 2 } else { 1 };
        for index in 0..calls {
            let (name, size) = match st.pick(0, 10) {
                0..3 => ("traffic_get", st.pick(6_000, 12_000)),
                3..6 => ("Bash", st.pick(500, 8_000)),
                6..8 => ("traffic_search", st.pick(3_000, 9_000)),
                8 => ("Read", st.pick(4_000, 12_000)),
                _ => ("record_fact", 200),
            };
            let note = st.pick(80, 800);
            let input = Input {
                size,
                note: output(n as u64, note),
            };
            ev.push(StreamEvent::ToolUseStart {
                index,
                id: format!("call_{n}_{index}"),
                name: name.into(),
            });
            ev.push(StreamEvent::ToolInputJson {
                index,
                partial_json: serde_json::to_string(&input).expect("input"),
            });
        }
        (ev, "tool_use")
    }
}

impl Provider for Model {
    fn stream(&self, _ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        let mut usage = self.meter(&req);
        if usage.input_tokens > self.window {
            self.state.lock().expect("state").bill.rejected += 1;
            let err = LlmError::message("prompt is too long");
            return futures::stream::iter([Err(err)]).boxed();
        }
        let (body, stop) = if is_summary(&req) {
            (
                vec![StreamEvent::TextDelta(format!(
                    "## Goal\n{}",
                    output(0, 6_000)
                ))],
                "end_turn",
            )
        } else {
            self.turn()
        };
        let bytes: usize = body
            .iter()
            .map(|ev| match ev {
                StreamEvent::TextDelta(t)
                | StreamEvent::ToolInputJson {
                    partial_json: t, ..
                } => t.len(),
                _ => 0,
            })
            .sum();
        usage.output_tokens = bytes as u64 * 10 / self.density;
        self.state.lock().expect("state").bill.output += usage.output_tokens;
        let mut events = vec![StreamEvent::MessageStart { usage }];
        events.extend(body);
        events.push(StreamEvent::MessageDelta {
            stop_reason: Some(stop.into()),
            usage: Usage::default(),
        });
        events.push(StreamEvent::MessageStop);
        futures::stream::iter(events.into_iter().map(Ok)).boxed()
    }

    fn complete<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, Result<Completion, LlmError>> {
        Box::pin(async move {
            let mut acc = Accumulator::new();
            let mut events = self.stream(ctx, req);
            while let Some(ev) = events.next().await {
                acc.add_owned(ev?);
            }
            let (message, stop_reason, usage) = acc.finish();
            Ok(Completion {
                message,
                stop_reason,
                usage,
            })
        })
    }
}

fn tool(name: &str) -> Tool {
    build(Spec {
        name: name.into(),
        description: format!("{name} works on the target. ").repeat(60),
        prompt: String::new(),
        schema: Some(map([("type", s("object"))])),
        read_only: Some(Arc::new(|_| true)),
        concurrent: None,
        permissions: None,
        raw_input: false,
        run: run_fn(|_, input, _| {
            let input: Input = serde_json::from_str(input.get()).expect("the model's input");
            let seed = input.note.len() as u64 * 31 + input.size;
            Box::pin(async move { Ok(text(output(seed, input.size))) })
        }),
    })
}

/// Runs the session on a `window`-token model asked for up to `max_output` tokens; returns its
/// bill and how often it compacted.
async fn simulate(window: u64, max_output: u32, density: u64) -> (Bill, usize) {
    let model = Arc::new(Model {
        window,
        density,
        state: Mutex::default(),
    });
    let mut tools: Vec<Tool> = [
        "traffic_get",
        "traffic_search",
        "Bash",
        "Read",
        "record_fact",
    ]
    .map(tool)
    .into();
    tools.extend((0..25).map(|i| tool(&format!("host_tool_{i}"))));
    let mut session = Session::new(Options {
        provider: Some(Arc::clone(&model) as _),
        system_prompt: vec!["Follow the rules of engagement. ".repeat(900)],
        tools: Some(tools),
        max_tokens: Some(max_output),
        max_tool_output_chars: Some(12_000),
        permission_mode: PermissionMode::BypassPermissions,
        disable_background_tasks: true,
        // As SATO sizes it: the output cap above the 20k reservation comes off the window.
        compaction: Some(Config {
            context_window: window - u64::from(max_output.saturating_sub(20_000)),
            max_output_tokens: max_output.into(),
            extra_compactable_tools: &["traffic_get", "traffic_search"],
            ..Config::default()
        }),
        ..Options::default()
    });
    let mut reason = None;
    {
        let mut events = session.prompt(&Ctx::background(), &output(1, 12_000)).await;
        while let Some(ev) = events.next().await {
            if let Event::Result(t) = ev {
                reason = Some(t.reason);
            }
        }
    }
    assert_eq!(reason, Some(TerminalReason::Completed));
    let compactions = session
        .messages()
        .iter()
        .filter(|m| boundary::is_boundary_marker(m))
        .count();
    session.close();
    let bill = model.state.lock().expect("state").bill;
    (bill, compactions)
}

#[tokio::test]
async fn a_long_session_reads_its_context_from_the_prompt_cache() {
    println!(
        "| window/output | bytes/token | compactions | requests | summaries | input | uncached | of it summaries | output | rewrites | peak | rejected | cost |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for (window, max_output, density) in [
        (200_000, 32_000, 32),
        (200_000, 32_000, 24),
        (128_000, 32_000, 32),
        (128_000, 8_000, 32),
        (64_000, 8_000, 32),
        (64_000, 32_000, 32),
    ] {
        let (bill, compactions) = simulate(window, max_output, density).await;
        println!(
            "| {}k/{}k | {}.{} | {compactions} {bill}",
            window / 1000,
            max_output / 1000,
            density / 10,
            density % 10
        );
        assert_eq!(bill.rejected, 0);
        // A summary pays for its instruction and the newest messages, not for the conversation.
        assert!(bill.summary_uncached <= 10_000 * bill.summaries as u64);
        // Neither clears nor compactions come every turn, however little room there is.
        assert!(bill.rewrites <= TURNS / 3, "{bill:?}");
    }
}
