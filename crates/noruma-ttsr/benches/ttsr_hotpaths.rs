use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use noruma_harness::{TtsrCheckContext, TtsrRunner, TtsrSource};
use noruma_ttsr::{Rule, Settings, TtsrManager};

fn build_manager(num_rules: usize) -> TtsrManager {
    let mgr = TtsrManager::new(Settings {
        enabled: true,
        ..Settings::default()
    });
    for i in 0..num_rules {
        mgr.add_rule(Rule {
            name: format!("rule-{i:02}"),
            description: Some(format!("Rule {i}")),
            content: format!("Do not emit forbidden_pattern_{i:02}"),
            condition: Some(vec![format!(r"forbidden_pattern_{i:02}_\d+")]),
            scope: Some(vec!["text".into(), "tool:Edit".into()]),
            ..Rule::default()
        });
    }
    mgr
}

fn bench_ttsr_hotpaths(c: &mut Criterion) {
    let active_mgr = build_manager(20);
    let empty_mgr = build_manager(0);
    let deltas: Vec<&str> = (0..500).map(|_| "hello world normal text ").collect();
    let ctx = TtsrCheckContext {
        source: TtsrSource::Text,
        stream_key: "text",
        tool_name: "",
        is_final: false,
        deferred_only: false,
    };

    c.bench_function("ttsr_is_active_empty", |b| {
        b.iter(|| black_box(empty_mgr.is_active()));
    });

    c.bench_function("ttsr_check_delta_500_chunks_20_rules", |b| {
        b.iter(|| {
            active_mgr.reset_attempt();
            let mut hits = 0usize;
            for delta in &deltas {
                if active_mgr.check_delta(delta, &ctx).is_some() {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });
}

criterion_group!(benches, bench_ttsr_hotpaths);
criterion_main!(benches);
