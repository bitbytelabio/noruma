//! Live smoke test against paid search APIs: one query, one result per backend.
//! Ignored by default; run with `mise run test-search-live` (keys come from fnox via rbw).

use noruma_llm::context::Ctx;
use noruma_tool::websearch::{WebSearchConfig, web_search_probe};

async fn probe(backend: &str, env_key: &str, set: fn(&mut WebSearchConfig, String)) {
    let Ok(key) = std::env::var(env_key) else {
        eprintln!("skip {backend}: {env_key} unset");
        return;
    };
    let mut cfg = WebSearchConfig {
        backend: backend.into(),
        ..WebSearchConfig::default()
    };
    set(&mut cfg, key);
    let res = web_search_probe(&Ctx::background(), &cfg, "rust programming language", 1)
        .await
        .unwrap_or_else(|e| panic!("{backend}: {e}"));
    assert!(!res.is_empty(), "{backend}: no results");
    assert!(res[0].url.starts_with("http"), "{backend}: {:?}", res[0]);
    eprintln!("{backend}: {} <{}>", res[0].title, res[0].url);
}

#[tokio::test]
#[ignore = "hits the network"]
async fn live_ddgs() {
    let cfg = WebSearchConfig {
        backend: "ddgs".into(),
        ..WebSearchConfig::default()
    };
    let res = web_search_probe(&Ctx::background(), &cfg, "rust programming language", 3)
        .await
        .unwrap_or_else(|e| panic!("ddgs: {e}"));
    assert!(!res.is_empty(), "ddgs: no results");
    for r in &res {
        assert!(r.url.starts_with("http"), "ddgs: {r:?}");
        eprintln!("ddgs: {} <{}> — {}", r.title, r.url, r.description);
    }
}

#[tokio::test]
#[ignore = "hits paid APIs"]
async fn live_deepseek() {
    probe("deepseek", "DEEPSEEK_API_KEY", |c, k| {
        c.deepseek_api_key = k
    })
    .await;
}

#[tokio::test]
#[ignore = "hits paid APIs"]
async fn live_exa() {
    probe("exa", "EXA_API_KEY", |c, k| c.exa_api_key = k).await;
}

#[tokio::test]
#[ignore = "hits paid APIs"]
async fn live_tavily() {
    probe("tavily", "TAVILY_API_KEY", |c, k| c.tavily_api_key = k).await;
}
