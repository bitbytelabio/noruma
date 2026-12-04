//! Refresh single-flight (8 concurrent resolves -> 1 token call), definitive disable, and transient block.

#![cfg(feature = "sqlite")]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::future::join_all;
use noruma_auth::blocks::{SCOPE_AUTH, provider_key};
use noruma_auth::{AuthProvider, OAuthCredential, Pool, PoolOptions};
use serde_json::{Value, json};

enum TokenMode {
    Ok,
    InvalidGrant,
    Transient503,
}

struct Mock {
    mode: TokenMode,
    refreshes: AtomicUsize,
}

async fn token_handler(State(mock): State<Arc<Mock>>) -> Response {
    mock.refreshes.fetch_add(1, Ordering::SeqCst);
    // Small delay ensures all 8 concurrent callers contend on the single-flight lock.
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    match mock.mode {
        TokenMode::Ok => Json(json!({
            "access_token": "tok-fresh",
            "refresh_token": "ref-fresh",
            "expires_in": 3600
        }))
        .into_response(),
        TokenMode::InvalidGrant => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid_grant", "error_description": "refresh token revoked" })),
        )
            .into_response(),
        TokenMode::Transient503 => {
            (StatusCode::SERVICE_UNAVAILABLE, "temporarily unavailable").into_response()
        }
    }
}

async fn usage_handler() -> Json<Value> {
    Json(json!({
        "plan_type": "plus",
        "rate_limit": {
            "allowed": true,
            "limit_reached": false,
            "primary_window": { "used_percent": 5, "limit_window_seconds": 18000 }
        }
    }))
}

async fn spawn_mock(mock: Arc<Mock>) -> String {
    let app = Router::new()
        .route("/oauth/token", post(token_handler))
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
        "noruma-auth-refresh-{name}-{}-{}",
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

#[tokio::test(flavor = "multi_thread")]
async fn eight_concurrent_resolves_refresh_expired_credential_once() {
    let mock = Arc::new(Mock {
        mode: TokenMode::Ok,
        refreshes: AtomicUsize::new(0),
    });
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "single-flight-8").await;
    pool.store()
        .upsert(
            AuthProvider::OpenAiCodex,
            &OAuthCredential {
                access: "tok-expired".into(),
                refresh: "ref-1".into(),
                expires: noruma_auth::store::now_ms() - 10_000,
                email: Some("sf@example.com".into()),
                account_id: Some("acct-1".into()),
                ..Default::default()
            },
        )
        .await
        .expect("upsert");

    let futs = (0..8).map(|i| {
        let pool = pool.clone();
        async move {
            pool.resolve(
                AuthProvider::OpenAiCodex,
                "gpt-5.3-codex",
                &format!("sess-{i}"),
                false,
            )
            .await
        }
    });
    let results = join_all(futs).await;
    for res in results {
        assert_eq!(res.expect("resolved").token, "tok-fresh");
    }
    assert_eq!(mock.refreshes.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_grant_disables_credential_row() {
    let mock = Arc::new(Mock {
        mode: TokenMode::InvalidGrant,
        refreshes: AtomicUsize::new(0),
    });
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "invalid-grant").await;
    let id = pool
        .store()
        .upsert(
            AuthProvider::OpenAiCodex,
            &OAuthCredential {
                access: "tok-old".into(),
                refresh: "ref-dead".into(),
                expires: noruma_auth::store::now_ms() - 5_000,
                email: Some("dead@example.com".into()),
                account_id: Some("acct-dead".into()),
                ..Default::default()
            },
        )
        .await
        .expect("upsert");

    let resolved = pool
        .resolve(AuthProvider::OpenAiCodex, "gpt-5.3-codex", "s1", false)
        .await;
    assert!(resolved.is_none());

    let row = pool.store().get(id).await.unwrap().unwrap();
    let cause = row.disabled_cause.expect("row must be disabled");
    assert!(cause.starts_with("refresh: "), "cause: {cause}");
    assert!(cause.contains("invalid_grant"));
}

#[tokio::test(flavor = "multi_thread")]
async fn transient_refresh_error_blocks_auth_five_minutes_without_disabling() {
    let mock = Arc::new(Mock {
        mode: TokenMode::Transient503,
        refreshes: AtomicUsize::new(0),
    });
    let base = spawn_mock(Arc::clone(&mock)).await;
    let pool = pool_at(&base, "transient").await;
    let id = pool
        .store()
        .upsert(
            AuthProvider::OpenAiCodex,
            &OAuthCredential {
                access: "tok-old".into(),
                refresh: "ref-1".into(),
                expires: noruma_auth::store::now_ms() - 5_000,
                email: Some("tmp@example.com".into()),
                account_id: Some("acct-tmp".into()),
                ..Default::default()
            },
        )
        .await
        .expect("upsert");

    let before = noruma_auth::store::now_ms();
    assert!(
        pool.resolve(AuthProvider::OpenAiCodex, "gpt-5.3-codex", "s1", false)
            .await
            .is_none()
    );

    let row = pool.store().get(id).await.unwrap().unwrap();
    assert!(row.disabled_cause.is_none(), "transient must not disable");
    let blocks = pool
        .store()
        .blocks_load(provider_key(AuthProvider::OpenAiCodex))
        .await
        .unwrap();
    let auth_block = blocks
        .iter()
        .find(|b| b.credential_id == id && b.block_scope == SCOPE_AUTH)
        .expect("auth block");
    let delta_ms = auth_block.blocked_until_ms - before;
    assert!(
        (290_000..=310_000).contains(&delta_ms),
        "expected ~5m auth block, got {delta_ms}ms"
    );
}
