//! Credential resolution seam and shared runtime fingerprint helpers.

use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _};
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

use http::HeaderMap;
use sha2::{Digest as _, Sha256};

use super::context::{BoxFuture, Ctx, Error};

/// A resolved credential ready to authenticate one provider request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResolvedKey {
    /// Bearer token or API key.
    pub token: String,
    /// Persistent credential row id (for header observation / usage tracking).
    pub credential_id: Option<i64>,
    /// Account identifier (Anthropic `account_uuid` or Codex `chatgpt_account_id`).
    pub account_id: Option<String>,
    /// True when this credential is an OAuth access token.
    pub oauth: bool,
}

/// Reason a [`CredentialResolver`] is being consulted.
pub enum KeyAttempt<'a> {
    /// First attempt for this request.
    Initial,
    /// Retry after a credential/quota failure (`last_chance = false` requests refresh; `true` requests rotation).
    AfterFailure {
        error: &'a Error,
        status: Option<u16>,
        headers: &'a HeaderMap,
        failed_token: &'a str,
        credential_id: Option<i64>,
        last_chance: bool,
    },
}

/// Resolves and rotates credentials for a provider, and observes response rate-limit headers.
pub trait CredentialResolver: Send + Sync {
    fn resolve<'a>(
        &'a self,
        ctx: &'a Ctx,
        provider: &'a str,
        model: &'a str,
        session_id: &'a str,
        attempt: KeyAttempt<'a>,
    ) -> BoxFuture<'a, Result<Option<ResolvedKey>, Error>>;

    fn observe_headers(&self, provider: &str, credential_id: Option<i64>, headers: &HeaderMap);
}

/// Returns true if `token` is an Anthropic OAuth access token (`sk-ant-oat…`).
pub fn is_anthropic_oauth_token(token: &str) -> bool {
    token.contains("sk-ant-oat")
}

/// Returns `$NORUMA_HOME` if set and non-empty, else `~/.noruma`.
pub fn noruma_home() -> PathBuf {
    if let Ok(v) = std::env::var("NORUMA_HOME")
        && !v.trim().is_empty()
    {
        return PathBuf::from(v.trim());
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".noruma")
}

/// Returns a persistent UUID stored at `$NORUMA_HOME/install-id`, creating it on first use.
pub fn install_id() -> String {
    static CACHE: LazyLock<Mutex<HashMap<PathBuf, String>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    let home = noruma_home();
    if let Ok(g) = CACHE.lock()
        && let Some(id) = g.get(&home)
    {
        return id.clone();
    }
    let id = load_or_create_install_id(home.clone());
    if let Ok(mut g) = CACHE.lock() {
        g.insert(home, id.clone());
    }
    id
}

fn load_or_create_install_id(home: PathBuf) -> String {
    let path = home.join("install-id");
    if let Ok(raw) = fs::read_to_string(&path) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    let id = uuid::Uuid::new_v4().to_string();
    let _ = fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&home);
    if let Ok(mut f) = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
    {
        use std::io::Write as _;
        let _ = f.write_all(id.as_bytes());
        return id;
    }
    fs::read_to_string(&path)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or(id)
}

/// Computes lowercase hex SHA-256 of `input`.
pub(crate) fn sha256_hex(input: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(input);
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}
