//! What NOA does for every request of a long session.

use std::hint::black_box;
use std::sync::Arc;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use noruma_noa::{
    ApplyInput, Archiver, CompressRange, CompressionState, Config, CoreMessage, NoaContentType,
    NoaRole, ProcessTurnInput, Tier, apply_compression, default_count_tokens, highest_used_index,
    process_turn,
};

/// Rounds of a session that fills most of a 200k window.
const ROUNDS: usize = 200;

struct Discard;

impl Archiver for Discard {
    fn write(
        &self,
        _: Tier,
        block_id: &str,
        _: &str,
        _: &str,
        _: &[u8],
    ) -> noruma_noa::Result<(String, String)> {
        Ok((format!("/{block_id}"), block_id.to_owned()))
    }

    fn remove(&self, _: &str) -> noruma_noa::Result<()> {
        Ok(())
    }
}

fn history() -> Vec<CoreMessage> {
    let output = "crates/noruma-noa/src/refs.rs:42: let found = refs.get(id)?;\n".repeat(50);
    let message = |id: String, role, content_type, text: &str| CoreMessage {
        id,
        role,
        content_type,
        text: text.to_owned(),
        ..CoreMessage::default()
    };
    let mut all = vec![message(
        "p_task".into(),
        NoaRole::User,
        NoaContentType::Text,
        "Find out why the cache is missed.",
    )];
    for n in 0..ROUNDS {
        let pair = |mut m: CoreMessage| {
            m.tool_name = "Bash".into();
            m.tool_call_id = format!("call_{n}");
            m
        };
        let id = |kind: &str| format!("p_{kind}{n:012x}");
        let asst = NoaRole::Assistant;
        all.push(message(
            id("r"),
            asst,
            NoaContentType::Reasoning,
            &"The next file tells more. ".repeat(12),
        ));
        all.push(message(
            id("t"),
            asst,
            NoaContentType::Text,
            "Đọc tệp tiếp theo — 次のファイル.",
        ));
        all.push(pair(message(
            id("c"),
            asst,
            NoaContentType::ToolCall,
            r#"{"command":"rg -n refs crates"}"#,
        )));
        all.push(pair(message(
            id("o"),
            NoaRole::Tool,
            NoaContentType::ToolResult,
            &output,
        )));
    }
    all
}

fn turn(messages: Vec<CoreMessage>, state: CompressionState) -> ProcessTurnInput {
    ProcessTurnInput {
        messages,
        state,
        config: Config::new(200_000),
        token_count: 150_000,
        count_tokens: None,
    }
}

/// The state after the first half of `messages` went into four blocks.
fn compressed(messages: &[CoreMessage]) -> CompressionState {
    let state = process_turn(turn(messages.to_vec(), CompressionState::default())).state;
    let ranges = (0..4).map(|n| CompressRange {
        start_ref: format!("m{:05}", 2 + n * ROUNDS / 2),
        end_ref: format!("m{:05}", 1 + (n + 1) * ROUNDS / 2),
        summary: "The cache is missed because the prefix changes on every turn. ".repeat(8),
        ..CompressRange::default()
    });
    let done = apply_compression(ApplyInput {
        ranges: ranges.collect(),
        messages: messages.to_vec(),
        state,
        config: Config::new(200_000),
        archiver: Some(Arc::new(Discard)),
        ..ApplyInput::default()
    });
    assert_eq!(done.blocks_created.len(), 4, "{:?}", done.errors);
    done.state
}

fn benches(c: &mut Criterion) {
    let messages = history();
    let fresh = process_turn(turn(messages.clone(), CompressionState::default())).state;
    let with_blocks = compressed(&messages);

    c.bench_function("highest_used_index/800", |b| {
        b.iter(|| highest_used_index(black_box(&fresh.message_refs)));
    });
    let ascii: String = messages.iter().map(|m| m.text.as_str()).collect();
    let mixed = "Đọc tệp tiếp theo — 次のファイルを読む。 ".repeat(4_000);
    for (name, text) in [("code", &ascii), ("mixed", &mixed)] {
        c.bench_function(&format!("default_count_tokens/{name}"), |b| {
            b.iter(|| default_count_tokens(black_box(text)));
        });
    }
    for (name, state) in [("no_blocks", &fresh), ("four_blocks", &with_blocks)] {
        c.bench_function(&format!("process_turn/{name}"), |b| {
            b.iter_batched(
                || turn(messages.clone(), state.clone()),
                process_turn,
                BatchSize::LargeInput,
            );
        });
    }
}

criterion_group!(noa, benches);
criterion_main!(noa);
