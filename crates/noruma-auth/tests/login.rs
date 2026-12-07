//! Two-step (web) login: `Pool::login_start` / `Pool::login_finish`.
#![cfg(feature = "sqlite")]

use std::assert_matches;
use std::path::PathBuf;

use noruma_auth::{AuthError, AuthProvider, LoginMode, Pool};

struct TempHome(PathBuf);

impl TempHome {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "noruma-auth-login-{name}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        )))
    }
}

impl Drop for TempHome {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn query(url: &str, key: &str) -> Option<String> {
    url::Url::parse(url)
        .expect("challenge url parses")
        .query_pairs()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.into_owned())
}

#[tokio::test]
async fn anthropic_browser_start_returns_pkce_authorize_url() {
    let home = TempHome::new("start");
    let pool = Pool::open(&home.0).await.expect("open pool");
    let ch = pool
        .login_start(AuthProvider::Anthropic, LoginMode::Browser)
        .await
        .expect("start");
    assert!(ch.url.contains("code_challenge="), "{}", ch.url);
    assert!(ch.url.contains("state="), "{}", ch.url);
    assert_eq!(
        query(&ch.url, "redirect_uri").as_deref(),
        Some("http://localhost:54545/callback")
    );
    assert_eq!(
        (ch.provider, ch.mode, ch.user_code.as_deref()),
        (AuthProvider::Anthropic, LoginMode::Browser, None)
    );
    assert_eq!(ch.id.len(), 32, "16 random bytes as hex: {}", ch.id);
    assert!(ch.expires_at_ms > noruma_auth::store::now_ms());

    let json = serde_json::to_value(&ch).expect("serializes");
    assert_eq!(json["provider"], "anthropic");
    assert_eq!(json["mode"], "browser");
    assert_eq!(json["user_code"], serde_json::Value::Null);

    let other = pool
        .login_start(AuthProvider::Anthropic, LoginMode::Browser)
        .await
        .expect("start");
    assert_ne!(ch.id, other.id);
    assert_ne!(query(&ch.url, "state"), query(&other.url, "state"));
}

#[tokio::test]
async fn codex_browser_start_redirects_to_the_cli_port() {
    let home = TempHome::new("codex");
    let pool = Pool::open(&home.0).await.expect("open pool");
    let ch = pool
        .login_start(AuthProvider::OpenAiCodex, LoginMode::Browser)
        .await
        .expect("start");
    assert_eq!(
        query(&ch.url, "redirect_uri").as_deref(),
        Some("http://localhost:1455/auth/callback")
    );
    assert!(query(&ch.url, "code_challenge").is_some(), "{}", ch.url);
}

#[tokio::test]
async fn anthropic_device_start_is_unsupported() {
    let home = TempHome::new("device");
    let pool = Pool::open(&home.0).await.expect("open pool");
    let err = pool
        .login_start(AuthProvider::Anthropic, LoginMode::Device)
        .await
        .unwrap_err();
    assert_matches!(err, AuthError::UnsupportedLoginMode { .. });
}

#[tokio::test]
async fn finish_unknown_login_is_not_found() {
    let home = TempHome::new("unknown");
    let pool = Pool::open(&home.0).await.expect("open pool");
    let err = pool
        .login_finish("nope", Some("code#state"))
        .await
        .unwrap_err();
    assert_matches!(err, AuthError::CredentialNotFound(_));
}

#[tokio::test]
async fn finish_checks_paste_and_state() {
    let home = TempHome::new("state");
    let pool = Pool::open(&home.0).await.expect("open pool");
    let ch = pool
        .login_start(AuthProvider::Anthropic, LoginMode::Browser)
        .await
        .expect("start");

    let err = pool.login_finish(&ch.id, None).await.unwrap_err();
    assert_eq!(err.to_string(), "paste the redirect URL");

    let err = pool
        .login_finish(&ch.id, Some("the-code#not-the-state"))
        .await
        .unwrap_err();
    assert_matches!(
        &err,
        AuthError::OAuth(m) if m == "OAuth state mismatch",
        "a missing paste keeps the login finishable"
    );

    let err = pool
        .login_finish(&ch.id, Some("the-code#not-the-state"))
        .await
        .unwrap_err();
    assert_matches!(
        err,
        AuthError::CredentialNotFound(_),
        "a failed finish consumes the login"
    );
}

#[tokio::test]
async fn finish_rejects_a_mismatched_redirect_url() {
    let home = TempHome::new("redirect");
    let pool = Pool::open(&home.0).await.expect("open pool");
    let ch = pool
        .login_start(AuthProvider::OpenAiCodex, LoginMode::Browser)
        .await
        .expect("start");
    let err = pool
        .login_finish(
            &ch.id,
            Some("http://localhost:1455/auth/callback?code=c&state=forged"),
        )
        .await
        .unwrap_err();
    assert_matches!(&err, AuthError::OAuth(m) if m == "OAuth state mismatch");
}
