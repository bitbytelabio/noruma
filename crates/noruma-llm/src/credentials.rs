//! Credential resolution seam and shared runtime fingerprint helpers.

use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use http::HeaderMap;
use sha2::{Digest as _, Sha256};

use crate::context::{BoxFuture, Ctx};
use crate::error::{LlmError, Result};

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
        error: &'a LlmError,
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
    ) -> BoxFuture<'a, Result<Option<ResolvedKey>>>;

    fn observe_headers(&self, provider: &str, credential_id: Option<i64>, headers: &HeaderMap);
}

/// Returns `true` if `token` is an Anthropic OAuth access token (`sk-ant-oat…`).
#[must_use]
pub fn is_anthropic_oauth_token(token: &str) -> bool {
    token.contains("sk-ant-oat")
}

/// Returns `$NORUMA_HOME` if set and non-empty, else `~/.noruma`.
#[must_use]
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
#[must_use]
pub fn install_id() -> String {
    static CACHE: LazyLock<Mutex<HashMap<PathBuf, String>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    let home = noruma_home();
    if let Ok(g) = CACHE.lock()
        && let Some(id) = g.get(&home)
    {
        return id.clone();
    }
    let id = load_or_create_install_id(&home);
    if let Ok(mut g) = CACHE.lock() {
        g.insert(home, id.clone());
    }
    id
}

fn load_or_create_install_id(home: &Path) -> String {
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
        .create(home);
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

#[cfg(test)]
mod tests {
    use std::os::unix::fs::MetadataExt as _;

    use super::*;

    fn tmp_home() -> PathBuf {
        std::env::temp_dir().join(format!(
            "noruma-llm-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ))
    }

    fn assert_uuid(id: &str) {
        assert_eq!(id.len(), 36, "{id}");
        assert_eq!(id.matches('-').count(), 4, "{id}");
    }

    #[test]
    fn oauth_token_detection() {
        assert!(is_anthropic_oauth_token("sk-ant-oat01-x"));
        assert!(!is_anthropic_oauth_token("sk-ant-api03-x"));
        assert!(is_anthropic_oauth_token("Bearer sk-ant-oat"));
    }

    #[test]
    fn sha256_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn install_id_created_then_stable() {
        let home = tmp_home();
        let id = load_or_create_install_id(&home);
        assert_uuid(&id);
        let path = home.join("install-id");
        assert_eq!(fs::read_to_string(&path).unwrap(), id);
        assert_eq!(load_or_create_install_id(&home), id);
        assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
        assert_eq!(fs::metadata(&home).unwrap().mode() & 0o777, 0o700);
        fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn install_id_reads_trimmed_existing() {
        let home = tmp_home();
        fs::create_dir_all(&home).unwrap();
        fs::write(home.join("install-id"), "  abc\n").unwrap();
        assert_eq!(load_or_create_install_id(&home), "abc");
        fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn install_id_blank_file_not_overwritten() {
        let home = tmp_home();
        fs::create_dir_all(&home).unwrap();
        let path = home.join("install-id");
        fs::write(&path, "  \n").unwrap();
        assert_uuid(&load_or_create_install_id(&home));
        assert_eq!(fs::read_to_string(&path).unwrap(), "  \n");
        fs::remove_dir_all(&home).unwrap();
    }
}
