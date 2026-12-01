//! Pool resolution, rotation, refresh single-flight, and store identity against a mock upstream.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use noruma_auth::{OAuthCredential, Pool, PoolOptions};
use serde_json::{Value, json};

struct Mock {
    usage: Mutex<HashMap<String, Value>>,
    refreshes: AtomicUsize,
}

impl Mock {
    fn new() -> Arc<Mock> {
        Arc::new(Mock {
            usage: Mutex::new(HashMap::new()),
            refreshes: AtomicUsize::new(0),
        })
    }

    fn set_usage(&self, token: &str, body: Value) {
        self.usage.lock().unwrap().insert(token.to_owned(), body);
    }
}

async fn usage_handler(State(mock): State<Arc<Mock>>, headers: HeaderMap) -> Response {
    let token = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or_default()
        .to_owned();
    match mock.usage.lock().unwrap().get(&token) {
        Some(body) => Json(body.clone()).into_response(),
        None => StatusCode::UNAUTHORIZED.into_response(),
    }
}

async fn token_handler(State(mock): State<Arc<Mock>>) -> Json<Value> {
    mock.refreshes.fetch_add(1, Ordering::SeqCst);
    Json(json!({ "access_token": "tok-new", "expires_in": 3600 }))
}

async fn spawn_mock(mock: Arc<Mock>) -> String {
    let app = Router::new()
        .route("/api/codex/usage", get(usage_handler))
        .route("/oauth/token", post(token_handler))
        .with_state(mock);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock");
    let addr = listener.local_addr().expect("mock addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

fn pool_at(base: &str, name: &str) -> Pool {
    let dir = std::env::temp_dir().join(format!(
        "noruma-auth-{name}-{}-{}",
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
    .expect("open pool")
}

fn seed(pool: &Pool, access: &str, email: &str, expires: i64) -> i64 {
    pool.store()
        .upsert(
            "openai-codex",
            &OAuthCredential {
                access: access.to_owned(),
                refresh: format!("{access}-refresh"),
                expires,
                email: Some(email.to_owned()),
                account_id: Some(format!("acct-{access}")),
                ..OAuthCredential::default()
            },
        )
        .expect("upsert")
}

fn codex_body(primary: f64) -> Value {
    json!({
        "plan_type": "plus",
        "rate_limit": {
            "allowed": true,
            "limit_reached": false,
            "primary_window": { "used_percent": primary, "limit_window_seconds": 18000, "reset_at": 4_000_000 },
            "secondary_window": { "used_percent": 10, "limit_window_seconds": 604800, "reset_at": 9_000_000 }
        }
    })
}

const MODEL: &str = "gpt-5.1-codex";

#[tokio::test(flavor = "multi_thread")]
async fn resolve_prefers_less_used_and_pins_the_session() {
    let mock = Mock::new();
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "resolve");
    let expires = noruma_auth::store::now_ms() + 3_600_000;
    seed(&pool, "tok-a", "a@example.com", expires);
    seed(&pool, "tok-b", "b@example.com", expires);
    mock.set_usage("tok-a", codex_body(10.0));
    mock.set_usage("tok-b", codex_body(80.0));

    let first = pool
        .resolve("openai-codex", MODEL, "session-1", false)
        .await
        .expect("resolved");
    assert_eq!(first.token, "tok-a");
    assert_eq!(first.credential_id, Some(1));

    let again = pool
        .resolve("openai-codex", MODEL, "session-1", false)
        .await
        .expect("pinned");
    assert_eq!(again.token, "tok-a");
}

#[tokio::test(flavor = "multi_thread")]
async fn rotate_blocks_the_429_scope_and_moves_on() {
    let mock = Mock::new();
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "rotate");
    let expires = noruma_auth::store::now_ms() + 3_600_000;
    seed(&pool, "tok-a", "a@example.com", expires);
    seed(&pool, "tok-b", "b@example.com", expires);
    mock.set_usage("tok-a", codex_body(10.0));
    mock.set_usage("tok-b", codex_body(20.0));

    let first = pool
        .resolve("openai-codex", MODEL, "s1", false)
        .await
        .expect("resolved a");
    assert_eq!(first.token, "tok-a");

    let mut headers = HeaderMap::new();
    headers.insert("retry-after", "60".parse().expect("header"));
    let next = pool
        .rotate("openai-codex", MODEL, "s1", Some(429), &headers)
        .await
        .expect("rotated to b");
    assert_eq!(next.token, "tok-b");

    // A fresh session cannot pick the rate-limited account either.
    let other = pool
        .resolve("openai-codex", MODEL, "s2", false)
        .await
        .expect("still b");
    assert_eq!(other.token, "tok-b");

    // With both accounts blocked the pool declines instead of sleeping out a 60 s window.
    let blocked = pool
        .rotate("openai-codex", MODEL, "s2", Some(429), &headers)
        .await;
    assert!(blocked.is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn policy_403_blocks_only_the_model() {
    let mock = Mock::new();
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "policy");
    let expires = noruma_auth::store::now_ms() + 3_600_000;
    seed(&pool, "tok-a", "a@example.com", expires);
    seed(&pool, "tok-b", "b@example.com", expires);
    mock.set_usage("tok-a", codex_body(10.0));
    mock.set_usage("tok-b", codex_body(20.0));

    let _ = pool
        .resolve("openai-codex", MODEL, "s1", false)
        .await
        .expect("resolved a");
    let headers = HeaderMap::new();
    let next = pool
        .rotate("openai-codex", MODEL, "s1", Some(403), &headers)
        .await
        .expect("rotated to b");
    assert_eq!(next.token, "tok-b");

    // A different model is unaffected by a model-policy block.
    let other_model = pool
        .resolve("openai-codex", "gpt-5.1-codex-mini", "s3", false)
        .await
        .expect("resolved a");
    assert_eq!(other_model.token, "tok-a");
}

#[tokio::test(flavor = "multi_thread")]
async fn expiring_tokens_refresh_once_under_concurrency() {
    let mock = Mock::new();
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "refresh");
    // Inside the 60 s refresh window, so both callers want a refresh.
    seed(
        &pool,
        "tok-old",
        "a@example.com",
        noruma_auth::store::now_ms() + 1_000,
    );
    mock.set_usage("tok-old", codex_body(10.0));

    let (first, second) = tokio::join!(
        pool.resolve("openai-codex", MODEL, "s1", true),
        pool.resolve("openai-codex", MODEL, "s2", true)
    );
    assert_eq!(first.expect("first").token, "tok-new");
    assert_eq!(second.expect("second").token, "tok-new");
    assert_eq!(mock.refreshes.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn store_dedupes_accounts_by_identity() {
    let mock = Mock::new();
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "store");
    let expires = noruma_auth::store::now_ms() + 3_600_000;
    let first = seed(&pool, "tok-1", "dup@example.com", expires);
    let second = seed(&pool, "tok-2", "dup@example.com", expires);
    assert_eq!(first, second);
    assert_eq!(pool.accounts(Some("openai-codex")).expect("accounts").len(), 1);

    let accounts = pool.accounts(Some("openai-codex")).expect("accounts");
    assert_eq!(accounts[0].identity_key, "email:dup@example.com");
    assert!(pool.remove(Some("openai-codex"), "dup@example.com").expect("remove"));
    assert!(pool.accounts(Some("openai-codex")).expect("accounts").is_empty());
}
