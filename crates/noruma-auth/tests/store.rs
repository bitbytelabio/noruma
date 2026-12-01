//! Store identity-key upsert, org scoping, CAS update/disable, and `import_omp`.

use noruma_auth::Pool;
use noruma_auth::store::{OAuthCredential, Store, compute_identity_key};
use rusqlite::Connection;
use serde_json::json;

fn temp_dir(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "noruma-auth-store-{name}-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ))
}

#[test]
fn identity_key_upsert_replaces_same_account_and_separates_orgs() {
    let dir = temp_dir("identity");
    let store = Store::open(&dir).expect("open");

    let c1 = OAuthCredential {
        access: "tok-1".into(),
        refresh: "ref-1".into(),
        expires: 1000,
        email: Some("Alice@Example.com".into()),
        org_id: Some("org-a".into()),
        ..Default::default()
    };
    let id1 = store.upsert("anthropic", &c1).expect("upsert 1");
    assert_eq!(
        compute_identity_key(&c1).as_deref(),
        Some("email:alice@example.com|org:org-a")
    );

    // Same email + same org replaces row id1.
    let mut c1_updated = c1.clone();
    c1_updated.access = "tok-1-new".into();
    let id1_again = store.upsert("anthropic", &c1_updated).expect("upsert 1b");
    assert_eq!(id1, id1_again);

    // Same email + different org creates a distinct row.
    let mut c2 = c1.clone();
    c2.org_id = Some("org-b".into());
    c2.access = "tok-2".into();
    let id2 = store.upsert("anthropic", &c2).expect("upsert 2");
    assert_ne!(id1, id2);
    assert_eq!(store.list("anthropic").unwrap().len(), 2);

    assert!(
        store
            .remove_by_identity_or_id(Some("anthropic"), "email:alice@example.com|org:org-a")
            .unwrap()
    );
    assert_eq!(store.list("anthropic").unwrap().len(), 1);
}

#[test]
fn cas_update_and_disable_protect_concurrent_rotations() {
    let dir = temp_dir("cas");
    let store = Store::open(&dir).expect("open");

    let c1 = OAuthCredential {
        access: "tok-v1".into(),
        refresh: "ref-v1".into(),
        expires: 1000,
        email: Some("cas@example.com".into()),
        ..Default::default()
    };
    let id = store.upsert("openai-codex", &c1).expect("upsert");

    let c2 = OAuthCredential {
        access: "tok-v2".into(),
        ..c1.clone()
    };
    assert!(!store.update_if_matches(id, "wrong-token", &c2).unwrap());
    assert!(store.update_if_matches(id, "tok-v1", &c2).unwrap());

    // Stale CAS disable against tok-v1 must NOT disable tok-v2.
    assert!(
        !store
            .try_disable_if_matches(id, "tok-v1", "refresh: invalid_grant")
            .unwrap()
    );
    assert!(store.get(id).unwrap().unwrap().disabled_cause.is_none());

    // Matching CAS disable disables tok-v2, and CAS update must NOT resurrect a disabled row.
    assert!(
        store
            .try_disable_if_matches(id, "tok-v2", "refresh: invalid_grant")
            .unwrap()
    );
    assert!(store.get(id).unwrap().unwrap().disabled_cause.is_some());
    assert!(!store.update_if_matches(id, "tok-v2", &c1).unwrap());
}

#[test]
fn import_omp_copies_enabled_oauth_rows_and_errors_when_table_missing() {
    let dir = temp_dir("omp-import");
    let pool = Pool::open(&dir).expect("open pool");

    // 1. DB without `auth_credentials` returns expected error.
    let empty_db = dir.join("empty.db");
    let conn = Connection::open(&empty_db).unwrap();
    conn.execute("CREATE TABLE other (id INTEGER PRIMARY KEY)", [])
        .unwrap();
    drop(conn);
    let err = pool.import_omp(&empty_db).unwrap_err();
    assert!(
        err.contains("no auth_credentials table in"),
        "unexpected error: {err}"
    );

    // 2. Fixture DB with omp schema: 2 enabled oauth rows (anthropic + openai-codex),
    //    1 disabled row, and 1 unrelated provider row.
    let omp_db = dir.join("agent.db");
    let conn = Connection::open(&omp_db).unwrap();
    conn.execute_batch(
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
    conn.execute(
        "INSERT INTO auth_credentials (provider, credential_type, data, disabled_cause, created_at, updated_at)
         VALUES ('anthropic', 'oauth', ?1, NULL, 1, 1),
                ('openai-codex', 'oauth', ?2, NULL, 1, 1),
                ('anthropic', 'oauth', ?3, 'refresh: invalid_grant', 1, 1),
                ('github-copilot', 'oauth', ?2, NULL, 1, 1)",
        rusqlite::params![ant, cdx, disabled],
    )
    .unwrap();
    drop(conn);

    let count = pool.import_omp(&omp_db).expect("import_omp");
    assert_eq!(count, 2);
    let accounts = pool.accounts(None).unwrap();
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
}
