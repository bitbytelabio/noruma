use std::hint::black_box;

use bytes::Bytes;
use criterion::{Criterion, criterion_group, criterion_main};
use futures::StreamExt as _;
use noruma_llm::accumulate::Accumulator;
use noruma_llm::context::{Body, Ctx};
use noruma_llm::error::LlmError;
use noruma_llm::record::measure_context;
use noruma_llm::sse::SseScanner;
use noruma_llm::types::{
    CompletionRequest, ContentBlock, Message, Role, StreamEvent, ToolSchema, raw_json_or_empty,
};

fn make_sse_chunks() -> Vec<Bytes> {
    let mut payload = String::with_capacity(128 * 1024);
    for i in 0..1000 {
        payload.push_str("event: content_block_delta\n");
        payload.push_str(&format!(
            "data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"chunk-{i:04} hello world token \"}}}}\n\n"
        ));
    }
    let bytes = Bytes::from(payload);
    let mut chunks = Vec::new();
    let mut offset = 0;
    while offset < bytes.len() {
        let end = (offset + 257).min(bytes.len());
        chunks.push(bytes.slice(offset..end));
        offset = end;
    }
    chunks
}

fn bench_sse_scanner(c: &mut Criterion) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio rt");
    let chunks = make_sse_chunks();

    c.bench_function("sse_scan_1000_frames", |b| {
        b.to_async(&rt).iter(|| {
            let owned = chunks.clone();
            async move {
                let body: Body =
                    futures::stream::iter(owned.into_iter().map(Ok::<Bytes, LlmError>)).boxed();
                let mut scanner = SseScanner::new(body);
                let mut count = 0usize;
                while let Ok(Some(frame)) = scanner.next().await {
                    count += frame.data.len();
                }
                black_box(count)
            }
        });
    });
}

fn bench_ctx_chain(c: &mut Criterion) {
    let root = Ctx::background();
    let (c1, _f1) = root.with_cancel();
    let (c2, _f2) = c1.with_cancel();
    let (c3, _f3) = c2.with_cancel();
    let (c4, _f4) = c3.with_cancel();

    c.bench_function("ctx_err_depth4_active", |b| {
        b.iter(|| black_box(c4.err()));
    });

    c.bench_function("ctx_child_derive_depth4", |b| {
        b.iter(|| {
            let (child, cancel) = c4.with_cancel();
            black_box((child.err(), cancel));
        });
    });
}

fn bench_accumulator(c: &mut Criterion) {
    let mut events = Vec::with_capacity(510);
    for i in 0..500 {
        events.push(StreamEvent::TextDelta(format!("token-{i:04} ")));
    }
    events.push(StreamEvent::ToolUseStart {
        index: 0,
        id: "toolu_01".into(),
        name: "Read".into(),
    });
    for _ in 0..8 {
        events.push(StreamEvent::ToolInputJson {
            index: 0,
            partial_json: "{\"path\":\"src/lib.rs\"}".into(),
        });
    }
    events.push(StreamEvent::MessageStop);

    c.bench_function("accumulator_500_deltas", |b| {
        b.iter(|| {
            let mut acc = Accumulator::new();
            for ev in &events {
                acc.add(ev);
            }
            black_box(acc.into_message())
        });
    });
}

/// A late agent turn: 200 messages (100 tool calls and their ~8 KB results, ~800 KB) and 40 tools.
fn agent_request() -> CompletionRequest {
    let line = "src/lib.rs:42: let value = \"quoted\";\tcall(value)?;\n";
    let body = line.repeat(8 * 1024 / line.len());
    let messages = (0..100)
        .flat_map(|i| {
            let id = format!("toolu_{i:04}");
            let input = raw_json_or_empty(&format!(r#"{{"command":"rg -n value src/{i}"}}"#));
            [
                Message::new(
                    Role::Assistant,
                    vec![
                        ContentBlock::text("Looking at the next file."),
                        ContentBlock::tool_use(id.as_str(), "Bash", Some(input)),
                    ],
                ),
                Message::new(
                    Role::User,
                    vec![ContentBlock::tool_result_text(id, body.as_str(), false)],
                ),
            ]
        })
        .collect();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File to read"},
            "limit": {"type": "integer", "minimum": 1},
        },
        "required": ["path"],
    });
    let tools = (0..40)
        .map(|i| ToolSchema {
            name: format!("Tool{i}"),
            description: "Reads a file from the workspace. ".repeat(20),
            input_schema: schema.as_object().cloned().unwrap_or_default(),
        })
        .collect();
    CompletionRequest {
        system: vec!["You are a careful agent. ".repeat(400)],
        messages,
        tools,
        ..CompletionRequest::default()
    }
}

fn bench_request(c: &mut Criterion) {
    let req = agent_request();

    c.bench_function("measure_context_800kb_200_messages", |b| {
        b.iter(|| black_box(measure_context(black_box(&req))));
    });

    c.bench_function("request_clone_800kb_200_messages", |b| {
        b.iter(|| black_box(black_box(&req).clone()));
    });

    c.bench_function("request_messages_json_round_trip_800kb", |b| {
        b.iter(|| {
            let json = serde_json::to_vec(black_box(&req.messages)).expect("encode");
            black_box(serde_json::from_slice::<Vec<Message>>(&json).expect("decode"))
        });
    });
}

criterion_group!(
    benches,
    bench_sse_scanner,
    bench_ctx_chain,
    bench_accumulator,
    bench_request
);
criterion_main!(benches);
