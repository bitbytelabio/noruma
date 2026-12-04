use std::collections::HashMap;
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use noruma_nemo::embeddings::cosine_similarity;
use noruma_nemo::lexical::{lexical_coverage, tokenize};
use noruma_nemo::recall::clip_preview;

fn bench_nemo_hotpaths(c: &mut Criterion) {
    let mut synonyms: HashMap<String, Vec<String>> = HashMap::new();
    synonyms.insert("cache".into(), vec!["memoize".into(), "buffer".into()]);
    synonyms.insert("backup".into(), vec!["snapshot".into(), "archive".into()]);
    synonyms.insert("database".into(), vec!["postgres".into(), "sqlite".into()]);

    let docs: Vec<String> = (0..500)
        .map(|i| {
            format!(
                "Working memory entry {i}: nightly backups of postgres database caching layer with working_memory table and Hà Nội deployment notes"
            )
        })
        .collect();
    let query = "caching database backups working_memory";

    c.bench_function("nemo_lexical_coverage_500_docs", |b| {
        b.iter(|| {
            let mut total = 0.0f64;
            for doc in &docs {
                total += lexical_coverage(query, doc, &synonyms);
            }
            black_box(total)
        });
    });

    c.bench_function("nemo_tokenize_500_docs", |b| {
        b.iter(|| {
            let mut count = 0usize;
            for doc in &docs {
                count += tokenize(doc).len();
            }
            black_box(count)
        });
    });

    let a: Vec<f32> = (0..1536).map(|i| ((i % 37) as f32) * 0.01 - 0.18).collect();
    let b_vec: Vec<f32> = (0..1536).map(|i| ((i % 29) as f32) * 0.01 - 0.14).collect();
    c.bench_function("nemo_cosine_1536d_x1000", |b| {
        b.iter(|| {
            let mut sum = 0.0f64;
            for _ in 0..1000 {
                sum += cosine_similarity(&a, &b_vec);
            }
            black_box(sum)
        });
    });

    let unicode_doc = "Ghi chú triển khai hệ thống phân tán tại Hà Nội với nhiều thông tin chi tiết về kiến trúc mạng và bảo mật dịch vụ.".repeat(10);
    c.bench_function("nemo_clip_preview_unicode", |b| {
        b.iter(|| black_box(clip_preview(&unicode_doc, 120)));
    });
}

criterion_group!(benches, bench_nemo_hotpaths);
criterion_main!(benches);
