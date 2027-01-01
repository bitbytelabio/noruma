//! Refresh single-flight (8 concurrent resolves -> 1 token call), definitive disable, and transient block.

#![cfg(feature = "sqlite")]

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::extract::{Form, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::FutureExt as _;
use futures::future::{BoxFuture, join_all};
use noruma_auth::blocks::{SCOPE_AUTH, provider_key};
use noruma_auth::{AuthProvider, OAuthCredential, Pool, PoolOptions};
use serde_json::{Value, json};
use sqlx::Connection as _;
use sqlx::sqlite::{SqliteConnectOptions, SqliteConnection};
use tokio::sync::Notify;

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

/// An issuer whose refresh tokens work once: using a spent one is an `invalid_grant`.
struct Rotating {
    /// The number of the only valid refresh token, `ref-<n>`.
    current: AtomicUsize,
    /// Runs between spending a token and answering with the next one.
    meanwhile: Box<dyn Fn() -> BoxFuture<'static, ()> + Send + Sync>,
}

async fn rotating_handler(
    State(issuer): State<Arc<Rotating>>,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    let n = issuer.current.load(Ordering::SeqCst);
    if form["refresh_token"] != format!("ref-{n}") {
        return (StatusCode::BAD_REQUEST, r#"{"error":"invalid_grant"}"#).into_response();
    }
    let next = n + 1;
    issuer.current.store(next, Ordering::SeqCst);
    (issuer.meanwhile)().await;
    Json(json!({
        "access_token": format!("tok-{next}"),
        "refresh_token": format!("ref-{next}"),
        "expires_in": 3600
    }))
    .into_response()
}

/// A pool with one expired account at an issuer of single-use refresh tokens, and the account's
/// id. `meanwhile` makes what happens while the issuer answers.
async fn rotating_pool(
    name: &str,
    meanwhile: impl FnOnce(&Pool, i64) -> Box<dyn Fn() -> BoxFuture<'static, ()> + Send + Sync>,
) -> (Pool, i64) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let base = format!("http://{}", listener.local_addr().expect("addr"));
    let pool = pool_at(&base, name).await;
    let id = pool
        .store()
        .upsert(
            AuthProvider::OpenAiCodex,
            &OAuthCredential {
                access: "tok-0".into(),
                refresh: "ref-0".into(),
                expires: noruma_auth::store::now_ms() - 10_000,
                email: Some("rot@example.com".into()),
                account_id: Some("acct-rot".into()),
                ..Default::default()
            },
        )
        .await
        .expect("upsert");
    let issuer = Arc::new(Rotating {
        current: AtomicUsize::new(0),
        meanwhile: meanwhile(&pool, id),
    });
    let app = Router::new()
        .route("/oauth/token", post(rotating_handler))
        .with_state(issuer);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (pool, id)
}

async fn resolve(pool: &Pool) -> Option<String> {
    pool.resolve(AuthProvider::OpenAiCodex, "gpt-5.3-codex", "s1", false)
        .await
        .map(|key| key.token)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_call_canceled_during_the_exchange_does_not_lose_the_new_refresh_token() {
    let spent = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (pool, id) = rotating_pool("canceled", |_, _| {
        let spent = Arc::clone(&spent);
        let release = Arc::clone(&release);
        Box::new(move || {
            spent.notify_one();
            Arc::clone(&release).notified_owned().boxed()
        })
    })
    .await;
    tokio::select! {
        () = spent.notified() => {}
        result = resolve(&pool) => panic!("caller returned before the issuer replied: {result:?}"),
        () = tokio::time::sleep(Duration::from_secs(5)) => panic!("issuer never got the token"),
    }
    release.notify_one();

    assert_eq!(resolve(&pool).await.as_deref(), Some("tok-1"));
    let row = pool.store().get(id).await.unwrap().unwrap();
    assert_eq!(row.disabled_cause, None);
    assert_eq!(row.cred.refresh, "ref-1");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_database_that_fails_for_a_moment_does_not_lose_the_new_refresh_token() {
    let (pool, id) = rotating_pool("db-fails", |pool, _| {
        let path = pool.db_path().expect("a database file");
        Box::new(move || {
            let path = path.clone();
            async move {
                let opts = SqliteConnectOptions::new().filename(path);
                let mut db = SqliteConnection::connect_with(&opts).await.expect("opens");
                sqlx::raw_sql(
                    "CREATE TRIGGER full BEFORE UPDATE ON auth_credentials
                     BEGIN SELECT RAISE(ABORT, 'disk full'); END",
                )
                .execute(&mut db)
                .await
                .expect("writes fail from now on");
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    sqlx::raw_sql("DROP TRIGGER full")
                        .execute(&mut db)
                        .await
                        .expect("writes work again");
                });
            }
            .boxed()
        })
    })
    .await;
    assert_eq!(resolve(&pool).await.as_deref(), Some("tok-1"));
    let row = pool.store().get(id).await.unwrap().unwrap();
    assert_eq!(row.cred.refresh, "ref-1");
}

/// A stalled process loses its lease while the issuer answers; its new token is still the only
/// valid one.
#[tokio::test(flavor = "multi_thread")]
async fn a_lease_lost_during_the_exchange_does_not_lose_the_new_refresh_token() {
    let (pool, id) = rotating_pool("lease-lost", |pool, id| {
        let store = pool.store().clone();
        Box::new(move || {
            let store = store.clone();
            async move {
                let later = noruma_auth::store::now_ms() + 60_000;
                let taken = store
                    .lease_acquire(id, "another process", 60_000, later)
                    .await;
                assert!(taken.expect("lease table answers"));
            }
            .boxed()
        })
    })
    .await;
    assert_eq!(resolve(&pool).await.as_deref(), Some("tok-1"));
    let row = pool.store().get(id).await.unwrap().unwrap();
    assert_eq!(row.cred.refresh, "ref-1");
}
