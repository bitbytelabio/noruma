//! Store identity-key upsert, org scoping, CAS update/disable, legacy `cache` -> `auth_cache`
//! migration, refresh-lease contention, external-change polling, `import_omp`, and config tests.

use std::path::PathBuf;

use noruma_auth::AuthError;
use noruma_auth::config::{
    DatabaseConfig, DbBackend, build_postgres_dsn_from_parts, redact_dsn, validate_pg_schema,
};
#[cfg(feature = "sqlite")]
use noruma_auth::store::{OAuthCredential, compute_identity_key};
#[cfg(feature = "sqlite")]
use noruma_auth::{AuthProvider, LoginMode, Pool, Store};
#[cfg(feature = "sqlite")]
use noruma_llm::ProviderFormat;

#[cfg(feature = "sqlite")]
fn temp_dir(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "noruma-auth-store-{name}-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ))
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn identity_key_upsert_replaces_same_account_and_separates_orgs() {
    let dir = temp_dir("identity");
    let store = Store::open(&dir).await.expect("open");
    assert_eq!(store.backend(), DbBackend::Sqlite);
    assert_eq!(store.db_path(), Some(dir.join("auth.db").as_path()));

    let c1 = OAuthCredential {
        access: "tok-1".into(),
        refresh: "ref-1".into(),
        expires: 1000,
        email: Some("Alice@Example.com".into()),
        org_id: Some("org-a".into()),
        ..Default::default()
    };
    let id1 = store
        .upsert(AuthProvider::Anthropic, &c1)
        .await
        .expect("upsert 1");
    assert_eq!(
        compute_identity_key(&c1).as_deref(),
        Some("email:alice@example.com|org:org-a")
    );

    // Same email + same org replaces row id1.
    let mut c1_updated = c1.clone();
    c1_updated.access = "tok-1-new".into();
    let id1_again = store
        .upsert(AuthProvider::Anthropic, &c1_updated)
        .await
        .expect("upsert 1b");
    assert_eq!(id1, id1_again);

    // Same email + different org creates a distinct row.
    let mut c2 = c1.clone();
    c2.org_id = Some("org-b".into());
    c2.access = "tok-2".into();
    let id2 = store
        .upsert(AuthProvider::Anthropic, &c2)
        .await
        .expect("upsert 2");
    assert_ne!(id1, id2);
    assert_eq!(store.list(AuthProvider::Anthropic).await.unwrap().len(), 2);

    assert!(
        store
            .remove_by_identity_or_id(
                Some(AuthProvider::Anthropic),
                "email:alice@example.com|org:org-a"
            )
            .await
            .unwrap()
    );
    assert_eq!(store.list(AuthProvider::Anthropic).await.unwrap().len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn cas_update_and_disable_protect_concurrent_rotations() {
    let dir = temp_dir("cas");
    let store = Store::open(&dir).await.expect("open");

    let c1 = OAuthCredential {
        access: "tok-v1".into(),
        refresh: "ref-v1".into(),
        expires: 1000,
        email: Some("cas@example.com".into()),
        ..Default::default()
    };
    let id = store
        .upsert(AuthProvider::OpenAiCodex, &c1)
        .await
        .expect("upsert");

    let c2 = OAuthCredential {
        access: "tok-v2".into(),
        ..c1.clone()
    };
    assert!(
        !store
            .update_if_matches(id, "wrong-token", &c2)
            .await
            .unwrap()
    );
    assert!(store.update_if_matches(id, "tok-v1", &c2).await.unwrap());

    // Stale CAS disable against tok-v1 must NOT disable tok-v2.
    assert!(
        !store
            .try_disable_if_matches(id, "tok-v1", "refresh: invalid_grant")
            .await
            .unwrap()
    );
    assert!(
        store
            .get(id)
            .await
            .unwrap()
            .unwrap()
            .disabled_cause
            .is_none()
    );

    // Matching CAS disable disables tok-v2, and CAS update must NOT resurrect a disabled row.
    assert!(
        store
            .try_disable_if_matches(id, "tok-v2", "refresh: invalid_grant")
            .await
            .unwrap()
    );
    assert!(
        store
            .get(id)
            .await
            .unwrap()
            .unwrap()
            .disabled_cause
            .is_some()
    );
    assert!(!store.update_if_matches(id, "tok-v2", &c1).await.unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn lease_contention_blocks_longest_wins_and_external_change_polling() {
    let dir = temp_dir("lease-blocks");
    let store_a = Store::open(&dir).await.expect("open a");
    let store_b = Store::open(&dir).await.expect("open b");

    let cred = OAuthCredential {
        access: "tok-1".into(),
        refresh: "ref-1".into(),
        expires: 5000,
        email: Some("poll@example.com".into()),
        ..Default::default()
    };
    let id = store_a
        .upsert(AuthProvider::Anthropic, &cred)
        .await
        .expect("upsert");

    // store_a's own write did not trigger external change on store_a, but DOES on store_b.
    assert!(!store_a.poll_external_changes().await);
    assert!(store_b.poll_external_changes().await);
    assert!(!store_b.poll_external_changes().await);

    // Longest-wins block upsert.
    let now = noruma_auth::store::now_ms();
    store_a
        .blocks_upsert(id, "anthropic:oauth", "", now + 60_000)
        .await
        .expect("block 60s");
    store_a
        .blocks_upsert(id, "anthropic:oauth", "", now + 10_000)
        .await
        .expect("shorter block must not shrink deadline");
    let blocks = store_b.blocks_load("anthropic:oauth").await.expect("load");
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].blocked_until_ms, now + 60_000);
    assert!(store_b.poll_external_changes().await);

    // Atomic refresh lease contention.
    assert!(
        store_a
            .lease_acquire(id, "owner-a", 15_000, 1_000)
            .await
            .unwrap()
    );
    assert!(
        !store_b
            .lease_acquire(id, "owner-b", 15_000, 5_000)
            .await
            .unwrap()
    );
    // Same owner can re-acquire/extend while active.
    assert!(
        store_a
            .lease_acquire(id, "owner-a", 15_000, 5_000)
            .await
            .unwrap()
    );
    // After expiry, owner-b can take over.
    assert!(
        store_b
            .lease_acquire(id, "owner-b", 15_000, 25_000)
            .await
            .unwrap()
    );
    store_b.lease_release(id, "owner-b").await;
    assert!(
        store_a
            .lease_acquire(id, "owner-a", 15_000, 26_000)
            .await
            .unwrap()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn legacy_sqlite_cache_table_migrates_to_auth_cache() {
    use sqlx::Connection as _;
    use sqlx::sqlite::{SqliteConnectOptions, SqliteConnection};

    let dir = temp_dir("legacy-cache");
    std::fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("auth.db");

    let opts = SqliteConnectOptions::new()
        .filename(&db_path)
        .create_if_missing(true);
    let mut conn = SqliteConnection::connect_with(&opts).await.unwrap();
    let future_exp = noruma_auth::store::now_ms() + 600_000;
    sqlx::raw_sql(
        "CREATE TABLE auth_schema_version (id INTEGER PRIMARY KEY CHECK (id = 1), version INTEGER NOT NULL);
         INSERT INTO auth_schema_version (id, version) VALUES (1, 1);
         CREATE TABLE cache (key TEXT PRIMARY KEY, value TEXT NOT NULL, expires_at INTEGER NOT NULL);
         CREATE INDEX idx_cache_expires ON cache(expires_at);",
    )
    .execute(&mut conn)
    .await
    .unwrap();
    sqlx::query("INSERT INTO cache (key, value, expires_at) VALUES (?1, ?2, ?3)")
        .bind("session:sticky:anthropic:s1")
        .bind(r#"{"credentialId":7,"lastUsedMs":100}"#)
        .bind(future_exp)
        .execute(&mut conn)
        .await
        .unwrap();
    conn.close().await.unwrap();

    let store = Store::open(&dir).await.expect("open migrates legacy cache");
    let migrated = store
        .cache_get("session:sticky:anthropic:s1", noruma_auth::store::now_ms())
        .await;
    assert_eq!(
        migrated.as_deref(),
        Some(r#"{"credentialId":7,"lastUsedMs":100}"#)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn import_omp_copies_enabled_oauth_rows_and_errors_when_table_missing() {
    use serde_json::json;
    use sqlx::Connection as _;
    use sqlx::sqlite::{SqliteConnectOptions, SqliteConnection};

    let dir = temp_dir("omp-import");
    let pool = Pool::open(&dir).await.expect("open pool");

    // 1. DB without `auth_credentials` returns expected error.
    let empty_db = dir.join("empty.db");
    let mut conn = SqliteConnection::connect_with(
        &SqliteConnectOptions::new()
            .filename(&empty_db)
            .create_if_missing(true),
    )
    .await
    .unwrap();
    sqlx::query("CREATE TABLE other (id INTEGER PRIMARY KEY)")
        .execute(&mut conn)
        .await
        .unwrap();
    conn.close().await.unwrap();

    let err = pool.import_omp(&empty_db).await.unwrap_err();
    assert!(matches!(err, AuthError::Database(_)));
    assert!(
        err.to_string().contains("no auth_credentials table in"),
        "unexpected error: {err}"
    );

    // 2. Fixture DB with omp schema: 2 enabled oauth rows (anthropic + openai-codex),
    //    1 disabled row, and 1 unrelated provider row.
    let omp_db = dir.join("agent.db");
    let mut conn = SqliteConnection::connect_with(
        &SqliteConnectOptions::new()
            .filename(&omp_db)
            .create_if_missing(true),
    )
    .await
    .unwrap();
    sqlx::raw_sql(
        "CREATE TABLE auth_credentials (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            provider TEXT NOT NULL,
            credential_type TEXT NOT NULL,
            data TEXT NOT NULL,
            disabled_cause TEXT DEFAULT NULL,
            identity_key TEXT DEFAULT NULL,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );",
    )
    .execute(&mut conn)
    .await
    .unwrap();
    let ant = json!({
        "access": "sk-ant-oat01-imp",
        "refresh": "ref-ant",
        "expires": 9_999_999_999_000i64,
        "email": "claude@example.com",
        "orgId": "org-1"
    })
    .to_string();
    let cdx = json!({
        "access": "tok-codex-imp",
        "refresh": "ref-cdx",
        "expires": 9_999_999_999_000i64,
        "email": "codex@example.com",
        "accountId": "acct-cdx"
    })
    .to_string();
    let disabled = json!({
        "access": "tok-disabled",
        "refresh": "ref-dis",
        "expires": 1000,
        "email": "disabled@example.com"
    })
    .to_string();
    sqlx::query(
        "INSERT INTO auth_credentials (provider, credential_type, data, disabled_cause, created_at, updated_at)
         VALUES ('anthropic', 'oauth', ?1, NULL, 1, 1),
                ('openai-codex', 'oauth', ?2, NULL, 1, 1),
                ('anthropic', 'oauth', ?3, 'refresh: invalid_grant', 1, 1),
                ('github-copilot', 'oauth', ?2, NULL, 1, 1)",
    )
    .bind(&ant)
    .bind(&cdx)
    .bind(&disabled)
    .execute(&mut conn)
    .await
    .unwrap();
    conn.close().await.unwrap();

    let count = pool.import_omp(&omp_db).await.expect("import_omp");
    assert_eq!(count, 2);
    let accounts = pool.accounts(None).await.unwrap();
    assert_eq!(accounts.len(), 2);
    assert!(
        accounts
            .iter()
            .any(|a| a.identity_key == "email:claude@example.com|org:org-1")
    );
    assert!(
        accounts
            .iter()
            .any(|a| a.identity_key == "email:codex@example.com")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn database_config_redaction_validation_and_env_precedence() {
    assert_eq!(
        redact_dsn("postgres://fujin:TopSecret!@db:5432/fujin?sslmode=disable&password=abc"),
        "postgres://fujin:****@db:5432/fujin?sslmode=disable&password=****"
    );
    assert_eq!(
        redact_dsn("host=127.0.0.1 password='my pass' dbname=fujin sslpassword=key"),
        "host=127.0.0.1 password=**** dbname=fujin sslpassword=****"
    );
    assert_eq!(
        redact_dsn("postgres://user:bad%zz@db:badport/fujin"),
        "postgres://[redacted]"
    );

    assert_eq!(validate_pg_schema("noruma_auth").unwrap(), "noruma_auth");
    assert!(validate_pg_schema("public; DROP TABLE x").is_err());
    assert!(validate_pg_schema("1bad").is_err());
    assert!(validate_pg_schema("").is_err());

    let built = build_postgres_dsn_from_parts(
        Some("postgres"),
        Some(5432),
        Some("fujin"),
        Some("p/ss w@rd"),
        Some("fujin"),
        Some("disable"),
    )
    .unwrap();
    assert_eq!(
        built,
        "postgres://fujin:p%2Fss%20w%40rd@postgres:5432/fujin?sslmode=disable"
    );

    // Custom Debug never exposes password.
    let cfg = DatabaseConfig {
        backend: Some(DbBackend::Postgres),
        url: Some("postgres://u:supersecret@localhost/db".into()),
        password: Some("supersecret".into()),
        ..Default::default()
    };
    let dbg = format!("{cfg:?}");
    assert!(!dbg.contains("supersecret"), "debug leaked secret: {dbg}");

    // Env parser ignores generic DATABASE_URL and reads NORUMA_* vars cleanly.
    let env_cfg = DatabaseConfig::from_env_with(|k| match k {
        "DATABASE_URL" => Some("postgres://wrong:wrong@evil/db".into()),
        "NORUMA_DB_BACKEND" => Some("postgres".into()),
        "NORUMA_PG_HOST" => Some("127.0.0.1".into()),
        "NORUMA_PG_PORT" => Some("32768".into()),
        "NORUMA_PG_USER" => Some("postgres".into()),
        "NORUMA_PG_PASSWORD" => Some("fujin".into()),
        "NORUMA_PG_DBNAME" => Some("fujin".into()),
        "NORUMA_DB_SCHEMA" => Some("noruma_auth".into()),
        _ => None,
    })
    .unwrap();
    assert_eq!(env_cfg.backend, Some(DbBackend::Postgres));
    assert!(env_cfg.url.is_none());
    assert_eq!(env_cfg.port, Some(32768));
    assert_eq!(env_cfg.schema.as_deref(), Some("noruma_auth"));
}

#[tokio::test]
async fn mismatched_backend_and_url_returns_clear_error() {
    let cfg = DatabaseConfig {
        backend: Some(DbBackend::Sqlite),
        url: Some("postgres://user:pass@127.0.0.1:5432/db".into()),
        ..Default::default()
    };
    let err = noruma_auth::Store::connect(&cfg, &PathBuf::from("/tmp"))
        .await
        .err()
        .expect("mismatch must error");
    assert!(matches!(err, AuthError::InvalidConfig(_)));
    let err_msg = err.to_string();
    assert!(err_msg.contains("mismatch"), "unexpected err: {err_msg}");
    assert!(
        !err_msg.contains("pass"),
        "error must redact password: {err_msg}"
    );
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn pool_provider_and_unsupported_login_mode_return_typed_errors() {
    let dir = temp_dir("provider-errors");
    let pool = Pool::open(&dir).await.expect("open pool");

    assert!(
        pool.provider(ProviderFormat::Anthropic, "claude-haiku-4-5")
            .is_ok()
    );
    assert!(
        pool.provider(ProviderFormat::OpenAiCodex, "gpt-5.3-codex")
            .is_ok()
    );
    let err = pool
        .provider(ProviderFormat::OpenAi, "gpt-4o")
        .err()
        .expect("unsupported format must error");
    assert!(matches!(err, AuthError::UnknownProvider(_)));

    let err = pool
        .login(AuthProvider::Anthropic, LoginMode::Device)
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        AuthError::UnsupportedLoginMode {
            provider: AuthProvider::Anthropic,
            mode: LoginMode::Device,
        }
    ));
    let _ = std::fs::remove_dir_all(&dir);
}
