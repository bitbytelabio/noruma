//! Rotation, retry-after block durations, scope isolation (chat vs spark, model-policy),
//! and body-based usage-limit rotation against a mock `/wham/usage` upstream.

#![cfg(feature = "sqlite")]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use noruma_auth::blocks::{SCOPE_CHAT, provider_key};
use noruma_auth::{AuthProvider, OAuthCredential, Pool, PoolOptions};
use serde_json::{Value, json};

struct Mock {
    usage: Mutex<HashMap<String, Value>>,
}

impl Mock {
    fn new() -> Arc<Mock> {
        Arc::new(Mock {
            usage: Mutex::new(HashMap::new()),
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

async fn spawn_mock(mock: Arc<Mock>) -> String {
    let app = Router::new()
        .route("/wham/usage", get(usage_handler))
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
        "noruma-auth-rotation-{name}-{}-{}",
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

async fn seed(pool: &Pool, access: &str, email: &str) -> i64 {
    pool.store()
        .upsert(
            AuthProvider::OpenAiCodex,
            &OAuthCredential {
                access: access.to_owned(),
                refresh: format!("{access}-refresh"),
                expires: noruma_auth::store::now_ms() + 3_600_000,
                email: Some(email.to_owned()),
                account_id: Some(format!("acct-{access}")),
                ..Default::default()
            },
        )
        .await
        .expect("upsert")
}

fn codex_body(primary: f64, spark_primary: f64) -> Value {
    let future_reset = noruma_auth::store::now_secs() + 3600;
    json!({
        "plan_type": "pro",
        "rate_limit": {
            "allowed": true,
            "limit_reached": false,
            "primary_window": { "used_percent": primary, "limit_window_seconds": 18000, "reset_at": future_reset },
            "secondary_window": { "used_percent": 10, "limit_window_seconds": 604800, "reset_at": future_reset + 86400 }
        },
        "additional_rate_limits": [{
            "limit_name": "GPT-5.3-Codex-Spark",
            "metered_feature": "codex_bengalfox",
            "rate_limit": {
                "allowed": true,
                "limit_reached": false,
                "primary_window": { "used_percent": spark_primary, "limit_window_seconds": 18000, "reset_at": future_reset }
            }
        }]
    })
}

const CHAT_MODEL: &str = "gpt-5.3-codex";
const SPARK_MODEL: &str = "gpt-5.3-codex-spark";

#[tokio::test(flavor = "multi_thread")]
async fn rotate_429_respects_retry_after_30s_and_isolates_chat_from_spark() {
    let mock = Mock::new();
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "retry-30").await;
    let id_a = seed(&pool, "tok-a", "a@example.com").await;
    seed(&pool, "tok-b", "b@example.com").await;
    mock.set_usage("tok-a", codex_body(10.0, 5.0));
    mock.set_usage("tok-b", codex_body(40.0, 50.0));

    let first = pool
        .resolve(AuthProvider::OpenAiCodex, CHAT_MODEL, "s1", false)
        .await
        .expect("resolved a");
    assert_eq!(first.token, "tok-a");

    let mut headers = HeaderMap::new();
    headers.insert("retry-after", "30".parse().unwrap());
    let before = noruma_auth::store::now_ms();
    let next = pool
        .rotate(
            AuthProvider::OpenAiCodex,
            "s1",
            CHAT_MODEL,
            &first.token,
            Some(429),
            "rate limited",
            &headers,
        )
        .await
        .expect("rotated to b");
    assert_eq!(next.token, "tok-b");

    // Verify account A is blocked on `chat` for ≈30s (NOT `shared` and NOT `model-policy`).
    let blocks = pool
        .store()
        .blocks_load(provider_key(AuthProvider::OpenAiCodex))
        .await
        .unwrap();
    let a_blocks: Vec<_> = blocks.iter().filter(|b| b.credential_id == id_a).collect();
    assert_eq!(a_blocks.len(), 1);
    assert_eq!(a_blocks[0].block_scope, SCOPE_CHAT);
    let delta = a_blocks[0].blocked_until_ms - before;
    assert!(
        (25_000..=35_000).contains(&delta),
        "expected ~30s block, got {delta}ms"
    );

    // Spark requests are NOT blocked by a chat 429, so account A (5% spark vs 50% spark) still wins!
    let spark = pool
        .resolve(AuthProvider::OpenAiCodex, SPARK_MODEL, "spark-sess", false)
        .await
        .expect("spark resolved");
    assert_eq!(spark.token, "tok-a");
}

#[tokio::test(flavor = "multi_thread")]
async fn body_usage_limit_on_400_and_live_reset_extension() {
    let mock = Mock::new();
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "body-400").await;
    let id_a = seed(&pool, "tok-a", "a@example.com").await;
    seed(&pool, "tok-b", "b@example.com").await;
    mock.set_usage("tok-a", codex_body(10.0, 10.0));
    mock.set_usage("tok-b", codex_body(20.0, 20.0));

    let first = pool
        .resolve(AuthProvider::OpenAiCodex, CHAT_MODEL, "s1", false)
        .await
        .unwrap();
    assert_eq!(first.token, "tok-a");

    // Now account A's live usage reports 100% exhausted resetting in 500s.
    let reset_secs = noruma_auth::store::now_secs() + 500;
    mock.set_usage(
        "tok-a",
        json!({
            "plan_type": "plus",
            "rate_limit": {
                "allowed": false,
                "limit_reached": true,
                "primary_window": { "used_percent": 100, "limit_window_seconds": 18000, "reset_at": reset_secs }
            }
        }),
    );

    let next = pool
        .rotate(
            AuthProvider::OpenAiCodex,
            "s1",
            CHAT_MODEL,
            &first.token,
            Some(400),
            r#"{"error":{"code":"usage_limit_reached"}}"#,
            &HeaderMap::new(),
        )
        .await
        .expect("rotated to b");
    assert_eq!(next.token, "tok-b");

    let blocks = pool
        .store()
        .blocks_load(provider_key(AuthProvider::OpenAiCodex))
        .await
        .unwrap();
    let chat_block = blocks
        .iter()
        .find(|b| b.credential_id == id_a && b.block_scope == SCOPE_CHAT)
        .expect("chat block extended");
    assert_eq!(chat_block.blocked_until_ms, reset_secs * 1000);
}

#[tokio::test(flavor = "multi_thread")]
async fn policy_403_with_model_body_blocks_only_that_model() {
    let mock = Mock::new();
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "policy-403").await;
    seed(&pool, "tok-a", "a@example.com").await;
    seed(&pool, "tok-b", "b@example.com").await;
    mock.set_usage("tok-a", codex_body(10.0, 10.0));
    mock.set_usage("tok-b", codex_body(20.0, 20.0));

    let first = pool
        .resolve(AuthProvider::OpenAiCodex, CHAT_MODEL, "s1", false)
        .await
        .unwrap();
    assert_eq!(first.token, "tok-a");

    let next = pool
        .rotate(
            AuthProvider::OpenAiCodex,
            "s1",
            CHAT_MODEL,
            &first.token,
            Some(403),
            "This account does not have access to model gpt-5.3-codex",
            &HeaderMap::new(),
        )
        .await
        .expect("rotated to b");
    assert_eq!(next.token, "tok-b");

    // Different model still resolves account A.
    let other_model = pool
        .resolve(AuthProvider::OpenAiCodex, "gpt-6-luna", "s-other", false)
        .await
        .expect("a available for other model");
    assert_eq!(other_model.token, "tok-a");
}

#[tokio::test(flavor = "multi_thread")]
async fn check_runs_concurrently_and_preserves_deterministic_order() {
    let mock = Mock::new();
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "check-concurrent").await;

    let mut expected_ids = Vec::new();
    for i in 0..6 {
        let tok = format!("tok-{i}");
        let email = format!("user{i}@example.com");
        let id = seed(&pool, &tok, &email).await;
        expected_ids.push(id);
        if i % 2 == 0 {
            mock.set_usage(&tok, codex_body(10.0, 10.0));
        }
    }
    // Disable the last credential to verify disabled rows report ok=false with their cause.
    pool.store()
        .disable(expected_ids[5], "revoked by user")
        .await
        .unwrap();

    let rows = pool.check(false).await.expect("check");
    assert_eq!(rows.len(), 6);
    let actual_ids: Vec<i64> = rows.iter().map(|r| r.id).collect();
    assert_eq!(actual_ids, expected_ids);
    assert!(rows[0].ok);
    assert!(!rows[1].ok); // 401 from mock
    assert!(rows[2].ok);
    assert!(!rows[3].ok);
    assert!(rows[4].ok);
    assert!(!rows[5].ok);
    assert_eq!(rows[5].detail, "revoked by user");
    for row in &rows {
        assert_eq!(row.provider, AuthProvider::OpenAiCodex);
    }
}

/// `now + Retry-After` must not overflow into the past, which would hand the account out again.
#[tokio::test(flavor = "multi_thread")]
async fn an_absurd_retry_after_blocks_for_a_week_at_most() {
    let mock = Mock::new();
    let base = spawn_mock(Arc::clone(&mock)).await;
    for (i, raw) in ["1e300", "99999999999", "Fri, 31 Dec 9999 23:59:59 GMT"]
        .iter()
        .enumerate()
    {
        let pool = pool_at(&base, &format!("absurd-{i}")).await;
        let id = seed(&pool, "tok-a", "a@example.com").await;
        let mut headers = HeaderMap::new();
        headers.insert("retry-after", raw.parse().unwrap());
        let before = noruma_auth::store::now_ms();
        pool.rotate(
            AuthProvider::OpenAiCodex,
            "s1",
            CHAT_MODEL,
            "tok-a",
            Some(429),
            "rate limited",
            &headers,
        )
        .await;
        let blocks = pool
            .store()
            .blocks_load(provider_key(AuthProvider::OpenAiCodex))
            .await
            .unwrap();
        let until = blocks
            .iter()
            .find(|b| b.credential_id == id && b.block_scope == SCOPE_CHAT)
            .unwrap_or_else(|| panic!("{raw}: not blocked"))
            .blocked_until_ms;
        let days = (until - before) / 86_400_000;
        assert!((1..=7).contains(&days), "{raw}: blocked for {days} days");
    }
}
