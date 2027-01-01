//! The view of a long session that every request sends.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use noruma_llm::types::{ContentBlock, Message, Role, raw_json_or_empty};
use noruma_noa_adapter::{Options, project, rebuild_from_history};

fn history() -> Vec<Message> {
    let output = "crates/noruma-noa/src/refs.rs:42: let found = refs.get(id)?;\n".repeat(50);
    let mut all = vec![Message::user_text("Find out why the cache is missed.")];
    for n in 0..200 {
        let id = format!("call_{n}");
        all.push(Message::new(
            Role::Assistant,
            vec![
                ContentBlock::text("Đọc tệp tiếp theo — 次のファイル."),
                ContentBlock::ToolUse {
                    id: id.clone(),
                    name: "Bash".into(),
                    input: Some(raw_json_or_empty(r#"{"command":"rg -n refs crates"}"#)),
                    thought_signature: String::new(),
                },
            ],
        ));
        all.push(Message::new(
            Role::User,
            vec![ContentBlock::ToolResult {
                tool_use_id: id,
                content: vec![ContentBlock::text(format!("{n}\n{output}"))],
                is_error: false,
            }],
        ));
    }
    all
}

fn benches(c: &mut Criterion) {
    let messages = history();
    c.bench_function("project/200_rounds", |b| {
        b.iter(|| project(black_box(&messages)));
    });
    let dir = std::env::temp_dir().join(format!("noa-bench-{}", std::process::id()));
    for (name, limit) in [("fits", 400_000), ("trimmed", 150_000)] {
        let session = rebuild_from_history(
            &messages,
            Options {
                archive_base_dir: dir.clone(),
                session_id: name.into(),
                model_context_limit: Some(limit),
                ..Options::default()
            },
        )
        .expect("a session");
        c.bench_function(&format!("view/{name}"), |b| {
            b.iter(|| session.view(black_box(&messages)));
        });
    }
    let _ = std::fs::remove_dir_all(dir);
}

criterion_group!(noa_adapter, benches);
criterion_main!(noa_adapter);
