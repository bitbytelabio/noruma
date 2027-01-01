//! What a tool call costs a script of `Eval`.

use std::sync::Arc;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use noruma_llm::context::Ctx;
use noruma_tool::eval::{EvalOptions, eval_tool_with_handle};
use noruma_tool::tool::{DispatchFn, ToolContext, text};
use serde_json::json;
use serde_json::value::RawValue;

/// A dispatcher whose `Large` answers with 1 MiB and every other tool with its input.
fn dispatch() -> DispatchFn {
    let large = "line of \"output\"\n".repeat((1 << 20) / 17);
    Arc::new(move |_: Ctx, name: String, input: Box<RawValue>| {
        let answer = if name == "Large" {
            large.clone()
        } else {
            input.get().to_owned()
        };
        Box::pin(async move { text(answer) })
    })
}

fn benches(c: &mut Criterion) {
    let runtime = tokio::runtime::Runtime::new().expect("a runtime");
    let (tool, handle) = eval_tool_with_handle(EvalOptions {
        python: "python3".into(),
        ..EvalOptions::default()
    });
    let context = ToolContext {
        dispatch: Some(dispatch()),
        ..ToolContext::default()
    };
    let mut group = c.benchmark_group("eval");
    group
        .sample_size(20)
        .measurement_time(Duration::from_secs(3));
    for (name, language, code) in [
        (
            "100_calls",
            "python",
            "for i in range(100): await tool.Echo(n=i)",
        ),
        (
            "100_calls",
            "js",
            "for (let i = 0; i < 100; i++) await tool.Echo({n: i}); 0",
        ),
        (
            "100_calls",
            "rhai",
            "for i in 0..100 { tool.Echo(#{n: i}); }",
        ),
        (
            "8_large_answers",
            "python",
            "_ = await tool.all([['Large', {}]] * 8)",
        ),
        (
            "8_large_answers",
            "js",
            "await tool.all(Array(8).fill(['Large', {}])); 0",
        ),
        (
            "8_large_answers",
            "rhai",
            "let all = []; for i in 0..8 { all.push([\"Large\", #{}]); } tool.all(all); ()",
        ),
    ] {
        let input = json!({"language": language, "code": code}).to_string();
        let input = RawValue::from_string(input).expect("JSON");
        group.bench_function(format!("{name}/{language}"), |b| {
            b.to_async(&runtime).iter(|| async {
                let done = tool.call(&Ctx::background(), &input, Some(&context)).await;
                let done = done.expect("Eval returns a result");
                assert!(!done.is_error, "{}", done.flatten());
            });
        });
    }
    group.finish();
    handle.shutdown();
}

criterion_group!(eval, benches);
criterion_main!(eval);
