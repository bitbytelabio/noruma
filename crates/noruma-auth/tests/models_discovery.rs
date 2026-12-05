//! `Pool::discover_models` against a mock Codex/Anthropic upstream: live lists, pagination,
//! bundled fallback, and the in-memory cache.

#![cfg(feature = "sqlite")]

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use noruma_auth::models::{ModelSource, bundled};
use noruma_auth::{AuthProvider, OAuthCredential, Pool, PoolOptions};
use serde_json::json;

#[derive(Default)]
struct Mock {
    codex_hits: AtomicUsize,
    anthropic_hits: AtomicUsize,
    /// Answer every request with 401.
    reject: bool,
}

fn bearer(headers: &HeaderMap) -> &str {
    headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or_default()
}

async fn codex_models(
    State(mock): State<Arc<Mock>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    mock.codex_hits.fetch_add(1, Ordering::SeqCst);
    let token = bearer(&headers);
    let account = headers
        .get("chatgpt-account-id")
        .and_then(|v| v.to_str().ok());
    if mock.reject
        || token != "tok-codex"
        || account != Some("acct-tok-codex")
        || !q.contains_key("client_version")
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    Json(json!({ "models": [
        { "slug": "gpt-6-luna", "display_name": "GPT-6-Luna", "context_window": 400000, "priority": 2 },
        { "slug": "gpt-x-wm", "priority": 1 },
        { "slug": "secret", "visibility": "hide" },
    ]}))
    .into_response()
}

async fn anthropic_models(
    State(mock): State<Arc<Mock>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    mock.anthropic_hits.fetch_add(1, Ordering::SeqCst);
    let beta_ok = headers
        .get("anthropic-beta")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("oauth-2025-04-20"));
    if mock.reject || bearer(&headers) != "tok-claude" || !beta_ok {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    match q.get("after_id").map(String::as_str) {
        None => Json(json!({
            "data": [{ "type": "model", "id": "claude-opus-5-5", "display_name": "Claude Opus 5.5" }],
            "has_more": true,
            "last_id": "claude-opus-5-5",
        })),
        Some("claude-opus-5-5") => Json(json!({
            "data": [{ "type": "model", "id": "claude-new-9", "display_name": "Claude New 9" }],
            "has_more": false,
        })),
        Some(_) => Json(json!({ "data": [], "has_more": false })),
    }
    .into_response()
}

async fn spawn_mock(mock: Arc<Mock>) -> String {
    let app = Router::new()
        .route("/codex/models", get(codex_models))
        .route("/v1/models", get(anthropic_models))
        .with_state(mock);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

async fn pool_at(base: &str, name: &str) -> Pool {
    let dir = std::env::temp_dir().join(format!(
        "noruma-auth-models-{name}-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    Pool::open_with(
        &dir,
        PoolOptions {
            anthropic_api_base: base.to_owned(),
            anthropic_oauth_base: base.to_owned(),
            codex_auth_base: base.to_owned(),
            codex_backend_base: base.to_owned(),
        },
    )
    .await
    .expect("open pool")
}

async fn seed(pool: &Pool, provider: AuthProvider, access: &str) {
    pool.store()
        .upsert(
            provider,
            &OAuthCredential {
                access: access.to_owned(),
                refresh: format!("{access}-refresh"),
                expires: noruma_auth::store::now_ms() + 3_600_000,
                email: Some(format!("{access}@example.com")),
                account_id: Some(format!("acct-{access}")),
                ..Default::default()
            },
        )
        .await
        .expect("upsert");
}

#[tokio::test(flavor = "multi_thread")]
async fn codex_live_list_sorted_by_priority_without_hidden() {
    let mock = Arc::new(Mock::default());
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "codex").await;
    seed(&pool, AuthProvider::OpenAiCodex, "tok-codex").await;

    let d = pool
        .discover_models(AuthProvider::OpenAiCodex, false)
        .await
        .expect("discover");
    assert_eq!(d.source, ModelSource::Live, "warning: {:?}", d.warning);
    let ids: Vec<&str> = d.models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["gpt-x-wm", "gpt-6-luna"]);
    let luna = &d.models[1];
    assert_eq!(
        (luna.context_window, luna.max_output_tokens),
        (400_000, 128_000)
    );
    assert!(d.warning.is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn anthropic_live_list_follows_pagination() {
    let mock = Arc::new(Mock::default());
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "claude").await;
    seed(&pool, AuthProvider::Anthropic, "tok-claude").await;

    let d = pool
        .discover_models(AuthProvider::Anthropic, false)
        .await
        .expect("discover");
    assert_eq!(d.source, ModelSource::Live, "warning: {:?}", d.warning);
    let ids: Vec<&str> = d.models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["claude-opus-5-5", "claude-new-9"]);
    assert_eq!(
        (d.models[0].context_window, d.models[0].max_output_tokens),
        (1_000_000, 128_000)
    );
    assert_eq!(
        (d.models[1].context_window, d.models[1].max_output_tokens),
        (200_000, 64_000)
    );
    assert_eq!(mock.anthropic_hits.load(Ordering::SeqCst), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn rejected_or_missing_account_falls_back_to_bundled() {
    let mock = Arc::new(Mock {
        reject: true,
        ..Mock::default()
    });
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "fallback").await;

    let d = pool
        .discover_models(AuthProvider::Anthropic, false)
        .await
        .expect("discover");
    assert_eq!(d.source, ModelSource::Bundled);
    assert_eq!(&*d.models, bundled(AuthProvider::Anthropic).as_slice());
    let w = d.warning.expect("warning");
    assert!(w.starts_with("no signed-in"), "{w}");

    seed(&pool, AuthProvider::OpenAiCodex, "tok-codex").await;
    let d = pool
        .discover_models(AuthProvider::OpenAiCodex, false)
        .await
        .expect("discover");
    assert_eq!(d.source, ModelSource::Bundled);
    assert_eq!(&*d.models, bundled(AuthProvider::OpenAiCodex).as_slice());
    let w = d.warning.expect("warning");
    assert!(w.starts_with("live model list failed"), "{w}");
    // The credential stays usable: discovery never disables accounts.
    let accounts = pool.accounts(None).await.expect("accounts");
    assert!(accounts.iter().all(|a| a.disabled_cause.is_none()));
}

#[tokio::test(flavor = "multi_thread")]
async fn cache_serves_repeat_calls_and_force_refetches() {
    let mock = Arc::new(Mock::default());
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "cache").await;
    seed(&pool, AuthProvider::OpenAiCodex, "tok-codex").await;

    for _ in 0..2 {
        pool.discover_models(AuthProvider::OpenAiCodex, false)
            .await
            .expect("discover");
    }
    assert_eq!(mock.codex_hits.load(Ordering::SeqCst), 1);
    pool.discover_models(AuthProvider::OpenAiCodex, true)
        .await
        .expect("discover");
    assert_eq!(mock.codex_hits.load(Ordering::SeqCst), 2);
}
