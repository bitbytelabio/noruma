//! PostgreSQL integration suite for `noruma-auth::Store` & `Pool`.
//!
//! Skips cleanly unless `NORUMA_TEST_PG_DSN` is set, e.g.:
//! `NORUMA_TEST_PG_DSN='postgres://postgres:fujin@127.0.0.1:32768/fujin_rec?sslmode=disable' cargo test -p noruma-auth --test postgres -- --nocapture`

#![cfg(feature = "postgres")]

use std::path::PathBuf;

use noruma_auth::AuthProvider;
use noruma_auth::config::{DatabaseConfig, DbBackend};
use noruma_auth::store::{OAuthCredential, Store, now_ms};
use sqlx::postgres::PgPoolOptions;
use sqlx::{AssertSqlSafe, Row as _};

fn test_pg_dsn() -> Option<String> {
    std::env::var("NORUMA_TEST_PG_DSN")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn unique_schema(prefix: &str) -> String {
    let id = uuid::Uuid::new_v4().simple().to_string();
    format!("t_noruma_{prefix}_{}", &id[..12])
}

async fn drop_schema(dsn: &str, schema: &str) {
    if let Ok(pool) = PgPoolOptions::new().max_connections(1).connect(dsn).await {
        let _ = sqlx::query(AssertSqlSafe(format!(
            "DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"
        )))
        .execute(&pool)
        .await;
    }
}

#[tokio::test]
async fn postgres_store_crud_cas_blocks_leases_cache_and_polling() {
    let Some(dsn) = test_pg_dsn() else {
        eprintln!("skipping postgres integration test (NORUMA_TEST_PG_DSN not set)");
        return;
    };

    let schema = unique_schema("crud");
    let cfg = DatabaseConfig::postgres_url_with_schema(&dsn, &schema);
    let home = PathBuf::from("/tmp");

    let store_a = Store::connect(&cfg, &home).await.expect("connect store_a");
    let store_b = Store::connect(&cfg, &home).await.expect("connect store_b");

    assert_eq!(store_a.backend(), DbBackend::Postgres);
    assert!(store_a.db_path().is_none());
    assert!(store_a.display_target().contains(&schema));

    let c1 = OAuthCredential {
        access: "pg-tok-1".into(),
        refresh: "pg-ref-1".into(),
        expires: now_ms() + 3_600_000,
        email: Some("PgUser@Example.com".into()),
        org_id: Some("org-1".into()),
        ..Default::default()
    };
    let id1 = store_a
        .upsert(AuthProvider::Anthropic, &c1)
        .await
        .expect("upsert 1");
    assert!(!store_a.poll_external_changes().await);
    assert!(store_b.poll_external_changes().await);
    assert!(!store_b.poll_external_changes().await);

    // CAS update & stale disable protection.
    let c2 = OAuthCredential {
        access: "pg-tok-2".into(),
        ..c1.clone()
    };
    assert!(!store_a.update_if_matches(id1, "wrong", &c2).await.unwrap());
    assert!(
        store_a
            .update_if_matches(id1, "pg-tok-1", &c2)
            .await
            .unwrap()
    );
    assert!(
        !store_a
            .try_disable_if_matches(id1, "pg-tok-1", "stale")
            .await
            .unwrap()
    );

    // Longest-wins block upsert (GREATEST).
    let now = now_ms();
    store_a
        .blocks_upsert(id1, "anthropic:oauth", "", now + 90_000)
        .await
        .unwrap();
    store_a
        .blocks_upsert(id1, "anthropic:oauth", "", now + 15_000)
        .await
        .unwrap();
    let blocks = store_b.blocks_load("anthropic:oauth").await.unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].blocked_until_ms, now + 90_000);
    assert!(store_b.poll_external_changes().await);

    // Refresh lease contention.
    assert!(
        store_a
            .lease_acquire(id1, "owner-a", 15_000, 1_000)
            .await
            .unwrap()
    );
    assert!(
        !store_b
            .lease_acquire(id1, "owner-b", 15_000, 5_000)
            .await
            .unwrap()
    );
    assert!(
        store_b
            .lease_acquire(id1, "owner-b", 15_000, 20_000)
            .await
            .unwrap()
    );
    store_b.lease_release(id1, "owner-b").await;

    // Cache round-trip.
    store_a.cache_set("k1", "v1", now + 60_000).await;
    assert_eq!(store_b.cache_get("k1", now).await.as_deref(), Some("v1"));
    store_b.cache_delete("k1").await;
    assert!(store_a.cache_get("k1", now).await.is_none());

    // Remove cleans up.
    assert!(store_a.remove(id1).await.unwrap());
    assert!(store_b.get(id1).await.unwrap().is_none());

    drop_schema(&dsn, &schema).await;
}

#[tokio::test]
async fn shared_fujin_pg_pool_does_not_mutate_search_path() {
    let Some(dsn) = test_pg_dsn() else {
        eprintln!("skipping shared PgPool test (NORUMA_TEST_PG_DSN not set)");
        return;
    };

    let schema = unique_schema("shared");
    let shared_pool = PgPoolOptions::new()
        .max_connections(4)
        .connect(&dsn)
        .await
        .expect("connect shared pool");

    let before_sp: String = sqlx::query("SHOW search_path")
        .fetch_one(&shared_pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();

    let store = Store::from_pg_pool(shared_pool.clone(), Some(&schema), true)
        .await
        .expect("from_pg_pool");

    let _ = store
        .upsert(
            AuthProvider::OpenAiCodex,
            &OAuthCredential {
                access: "shared-tok".into(),
                refresh: "shared-ref".into(),
                expires: now_ms() + 60_000,
                email: Some("shared@fujin.local".into()),
                ..Default::default()
            },
        )
        .await
        .expect("upsert");

    let after_sp: String = sqlx::query("SHOW search_path")
        .fetch_one(&shared_pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
    assert_eq!(
        before_sp, after_sp,
        "shared PgPool search_path must remain unchanged"
    );

    drop_schema(&dsn, &schema).await;
}
