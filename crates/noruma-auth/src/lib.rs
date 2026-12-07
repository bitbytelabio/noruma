//! Multi-account OAuth pool for Claude Code Max and OpenAI Codex.
//!
//! One [`Pool`] owns an async SQLx credential store (SQLite or PostgreSQL), a single-flight
//! refresher, per-credential block scopes, usage caching, and session affinity. It implements
//! [`noruma_llm::CredentialResolver`], so providers built with [`Pool::provider`] rotate
//! accounts transparently.

pub mod affinity;
pub mod blocks;
pub mod config;
pub mod error;
pub mod models;
pub mod oauth;
pub mod rank;
pub mod refresh;
pub mod resolver;
pub mod rotation;
pub mod select;
pub mod store;
pub mod usage;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use futures::StreamExt as _;
use futures::future::join_all;
use noruma_llm::{
    CompletionRequest, CredentialResolver, Ctx, Message, Provider, ProviderConfig, ProviderFormat,
};
use serde::{Deserialize, Serialize};

use crate::affinity::{Affinity, Lease};
use crate::blocks::BlockStore;
use crate::models::{ModelDiscovery, ModelSource};
use crate::refresh::Refresher;
use crate::store::now_ms;
use crate::usage::{UsageReport, cache};

pub use crate::config::{DatabaseConfig, DbBackend};
pub use crate::error::{AuthError, Result};
pub use crate::oauth::{LoginChallenge, LoginMode, PendingLogin};
pub use crate::store::{Account, AuthProvider, OAuthCredential, Store};

/// Default model used by `Pool::check(strict=true)` for Anthropic credentials.
pub const CHECK_MODEL_ANTHROPIC: &str = "claude-haiku-4-5";
/// Default model used by `Pool::check(strict=true)` for OpenAI Codex credentials.
pub const CHECK_MODEL_CODEX: &str = "gpt-6-luna";

/// Maximum concurrent account checks in [`Pool::check`].
const CHECK_CONCURRENCY: usize = 4;

/// Zero-allocation ASCII case-insensitive substring check (`needle` must be ASCII).
#[must_use]
pub(crate) fn contains_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

/// Zero-allocation ASCII case-insensitive prefix check (`prefix` must be ASCII).
#[must_use]
pub(crate) fn starts_with_ascii_ignore_case(haystack: &str, prefix: &str) -> bool {
    haystack
        .as_bytes()
        .get(..prefix.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(prefix.as_bytes()))
}

/// Endpoints the pool talks to; overridable for tests and self-hosted gateways.
#[derive(Clone, Debug)]
pub struct PoolOptions {
    /// Anthropic API base used for usage and completion.
    pub anthropic_api_base: String,
    /// Anthropic OAuth base used for token refresh.
    pub anthropic_oauth_base: String,
    /// OpenAI auth base used for the Codex Device Flow and refresh.
    pub codex_auth_base: String,
    /// ChatGPT backend base used for usage and completion.
    pub codex_backend_base: String,
}

impl Default for PoolOptions {
    fn default() -> Self {
        PoolOptions {
            anthropic_api_base: oauth::anthropic::DEFAULT_API_BASE.to_owned(),
            anthropic_oauth_base: oauth::anthropic::DEFAULT_OAUTH_BASE.to_owned(),
            codex_auth_base: oauth::codex::DEFAULT_AUTH_BASE.to_owned(),
            codex_backend_base: noruma_llm::openai_codex::CODEX_BASE_URL.to_owned(),
        }
    }
}

pub(crate) struct Inner {
    pub home: PathBuf,
    pub store: Store,
    pub blocks: BlockStore,
    pub refresher: Refresher,
    pub affinity: Arc<Affinity>,
    pub http: reqwest::Client,
    pub opts: PoolOptions,
    pub rotate_index: AtomicU64,
    /// Logins started by [`Pool::login_start`], by challenge id.
    pub pending: Mutex<HashMap<String, PendingLogin>>,
    /// Discovered model lists by provider, with their expiry (epoch ms).
    pub model_cache: Mutex<HashMap<AuthProvider, (i64, ModelDiscovery)>>,
}

/// A shared, cloneable multi-account credential pool.
#[derive(Clone)]
pub struct Pool(pub(crate) Arc<Inner>);

/// One row of [`Pool::check`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckRow {
    /// Credential row id.
    pub id: i64,
    /// Provider name.
    pub provider: AuthProvider,
    /// Org-scoped identity key.
    pub identity_key: String,
    /// Account email, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
    /// Organization or plan display name, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub org_name: Option<String>,
    /// Whether the credential passed auth/health verification.
    pub ok: bool,
    /// Failure or disabled detail (empty when `ok == true`).
    pub detail: String,
}

impl Pool {
    /// Opens (or creates) the default SQLite pool under `home` with default endpoints.
    pub async fn open(home: &Path) -> Result<Pool> {
        Pool::open_with(home, PoolOptions::default()).await
    }

    /// Opens (or creates) the default SQLite pool under `home` with explicit endpoints.
    pub async fn open_with(home: &Path, opts: PoolOptions) -> Result<Pool> {
        Pool::open_with_config(home, &DatabaseConfig::sqlite_in_home(home), opts).await
    }

    /// Connects a pool using an explicit [`DatabaseConfig`] (SQLite or PostgreSQL).
    pub async fn open_with_config(
        home: &Path,
        db: &DatabaseConfig,
        opts: PoolOptions,
    ) -> Result<Pool> {
        let store = Store::connect(db, home).await?;
        Pool::from_store(home.to_path_buf(), store, opts)
    }

    /// Wraps an already-connected [`Store`] (e.g. built from Fujin's shared `PgPool`).
    pub fn from_store(home: PathBuf, store: Store, opts: PoolOptions) -> Result<Pool> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(60))
            .user_agent(format!("noruma/{}", env!("CARGO_PKG_VERSION")))
            .build()?;
        Ok(Pool(Arc::new(Inner {
            home,
            store,
            blocks: BlockStore::new(),
            refresher: Refresher::new(),
            affinity: Arc::new(Affinity::new()),
            http,
            opts,
            rotate_index: AtomicU64::new(0),
            pending: Mutex::new(HashMap::new()),
            model_cache: Mutex::new(HashMap::new()),
        })))
    }

    /// Pool home directory.
    #[must_use]
    pub fn home(&self) -> &Path {
        &self.0.home
    }

    /// Underlying credential store.
    #[must_use]
    pub fn store(&self) -> &Store {
        &self.0.store
    }

    /// Endpoints this pool talks to.
    #[must_use]
    pub fn options(&self) -> &PoolOptions {
        &self.0.opts
    }

    /// Restricts credential resolution for `provider` on sessions starting with `session_id`
    /// to `identity_keys`. Keep the returned [`Lease`] alive while the restriction should hold.
    #[must_use]
    pub fn restrict(
        &self,
        provider: AuthProvider,
        session_id: &str,
        identity_keys: Vec<String>,
    ) -> Lease {
        self.0
            .affinity
            .restrict(provider, session_id, identity_keys)
    }

    /// Explicitly lifts a restriction [`Lease`].
    pub fn unrestrict(&self, lease: Lease) {
        lease.release();
    }

    /// Runs the interactive login flow and stores the resulting credential.
    pub async fn login(&self, provider: AuthProvider, mode: LoginMode) -> Result<Account> {
        let inner = &self.0;
        let cred = match (provider, mode) {
            (AuthProvider::Anthropic, LoginMode::Device) => {
                return Err(AuthError::UnsupportedLoginMode { provider, mode });
            }
            (AuthProvider::Anthropic, LoginMode::Browser) => {
                oauth::anthropic::login(
                    &inner.http,
                    &inner.opts.anthropic_api_base,
                    &inner.opts.anthropic_oauth_base,
                )
                .await?
            }
            (AuthProvider::OpenAiCodex, LoginMode::Browser) => {
                oauth::codex::login_browser(&inner.http, &inner.opts.codex_auth_base).await?
            }
            (AuthProvider::OpenAiCodex, LoginMode::Device) => {
                oauth::codex::login_device(&inner.http, &inner.opts.codex_auth_base).await?
            }
        };
        self.store_login(provider, &cred).await
    }

    /// Starts a login without blocking on it (for web UIs): the returned challenge says what the
    /// user must open (and, for a device login, which code to enter); [`Pool::login_finish`]
    /// completes it within [`oauth::LOGIN_TTL`].
    pub async fn login_start(
        &self,
        provider: AuthProvider,
        mode: LoginMode,
    ) -> Result<LoginChallenge> {
        let inner = &self.0;
        self.prune_pending();
        let (challenge, pending) = match (provider, mode) {
            (AuthProvider::Anthropic, LoginMode::Device) => {
                return Err(AuthError::UnsupportedLoginMode { provider, mode });
            }
            (AuthProvider::Anthropic, LoginMode::Browser) => oauth::anthropic::start()?,
            (AuthProvider::OpenAiCodex, LoginMode::Browser) => {
                oauth::codex::start_browser(&inner.opts.codex_auth_base)?
            }
            (AuthProvider::OpenAiCodex, LoginMode::Device) => {
                oauth::codex::start_device(&inner.http, &inner.opts.codex_auth_base).await?
            }
        };
        self.lock_pending().insert(challenge.id.clone(), pending);
        Ok(challenge)
    }

    /// Finishes a login from [`Pool::login_start`] and stores its credential like
    /// [`Pool::login`]. A browser login needs the `pasted` redirect URL (or `code#state`); a
    /// device login polls for up to 120 s and answers [`AuthError::LoginPending`] while the user
    /// has not approved the code, keeping the login finishable. Any other outcome consumes it.
    pub async fn login_finish(&self, id: &str, pasted: Option<&str>) -> Result<Account> {
        let inner = &self.0;
        self.prune_pending();
        let pending = {
            let mut map = self.lock_pending();
            let pending = map.remove(id).ok_or_else(|| {
                AuthError::credential_not_found(format!(
                    "no pending login {id:?} (unknown or expired)"
                ))
            })?;
            if pending.mode == LoginMode::Browser && pasted.is_none() {
                map.insert(id.to_owned(), pending);
                return Err(AuthError::oauth("paste the redirect URL"));
            }
            pending
        };
        let pasted = pasted.unwrap_or_default();
        let res = match (pending.provider, pending.mode) {
            (AuthProvider::Anthropic, LoginMode::Browser) => {
                oauth::anthropic::finish(
                    &inner.http,
                    &inner.opts.anthropic_api_base,
                    &inner.opts.anthropic_oauth_base,
                    &pending,
                    pasted,
                )
                .await
            }
            (AuthProvider::OpenAiCodex, LoginMode::Browser) => {
                oauth::codex::finish_browser(
                    &inner.http,
                    &inner.opts.codex_auth_base,
                    &pending,
                    pasted,
                )
                .await
            }
            (AuthProvider::OpenAiCodex, LoginMode::Device) => {
                oauth::codex::finish_device(&inner.http, &inner.opts.codex_auth_base, &pending)
                    .await
            }
            (provider @ AuthProvider::Anthropic, mode @ LoginMode::Device) => {
                Err(AuthError::UnsupportedLoginMode { provider, mode })
            }
        };
        match res {
            Ok(cred) => self.store_login(pending.provider, &cred).await,
            Err(AuthError::LoginPending) => {
                self.lock_pending().insert(id.to_owned(), pending);
                Err(AuthError::LoginPending)
            }
            Err(e) => Err(e),
        }
    }

    /// Stores a freshly logged-in credential: upsert, clear its blocks, invalidate its usage.
    async fn store_login(&self, provider: AuthProvider, cred: &OAuthCredential) -> Result<Account> {
        let inner = &self.0;
        let id = inner.store.upsert(provider, cred).await?;
        inner.blocks.clear_all(&inner.store, id, provider).await;
        cache::invalidate(&inner.store, provider, id).await;
        let row = inner.store.get(id).await?.ok_or_else(|| {
            AuthError::credential_not_found(format!("credential {id} vanished after upsert"))
        })?;
        Ok(Account::from(&row))
    }

    /// Models `provider` serves: the live list of the first enabled account that answers (cached
    /// 1 h), else the bundled list with a warning (cached 60 s). `force` skips the cache.
    ///
    /// Only store errors propagate; token refresh is advisory, so this never disables credentials.
    pub async fn discover_models(
        &self,
        provider: AuthProvider,
        force: bool,
    ) -> Result<ModelDiscovery> {
        const LIVE_TTL_MS: i64 = 3_600_000;
        const BUNDLED_TTL_MS: i64 = 60_000;
        let inner = &self.0;
        if !force
            && let Some((expires, d)) = self.lock_model_cache().get(&provider)
            && *expires > now_ms()
        {
            return Ok(d.clone());
        }
        let rows: Vec<_> = inner
            .store
            .list(provider)
            .await?
            .into_iter()
            .filter(|r| r.disabled_cause.is_none())
            .take(3)
            .collect();
        let mut last_err: Option<String> = None;
        for row in &rows {
            let fresh = match inner
                .refresher
                .ensure_fresh_with_options(
                    &inner.store,
                    &inner.blocks,
                    &inner.http,
                    &inner.opts.anthropic_api_base,
                    &inner.opts.anthropic_oauth_base,
                    &inner.opts.codex_auth_base,
                    row,
                    false,
                    true,
                )
                .await
            {
                Ok(fresh) => fresh,
                Err(e) => {
                    last_err = Some(e.to_string());
                    continue;
                }
            };
            let fetched = match provider {
                AuthProvider::Anthropic => {
                    models::anthropic::fetch(
                        &inner.http,
                        &inner.opts.anthropic_api_base,
                        &fresh.cred,
                    )
                    .await
                }
                AuthProvider::OpenAiCodex => {
                    models::codex::fetch(&inner.http, &inner.opts.codex_backend_base, &fresh.cred)
                        .await
                }
            };
            match fetched {
                Ok(Some(list)) => {
                    let d = ModelDiscovery {
                        provider,
                        source: ModelSource::Live,
                        models: list.into(),
                        warning: None,
                    };
                    self.lock_model_cache()
                        .insert(provider, (now_ms() + LIVE_TTL_MS, d.clone()));
                    return Ok(d);
                }
                Ok(None) => last_err = Some("model list unavailable".to_owned()),
                Err(e) => last_err = Some(e.to_string()),
            }
        }
        let warning = match last_err {
            None => format!("no signed-in {provider} account; showing the bundled model list"),
            Some(e) => format!("live model list failed ({e}); showing the bundled model list"),
        };
        let d = ModelDiscovery {
            provider,
            source: ModelSource::Bundled,
            models: models::bundled(provider).into(),
            warning: Some(warning),
        };
        self.lock_model_cache()
            .insert(provider, (now_ms() + BUNDLED_TTL_MS, d.clone()));
        Ok(d)
    }

    fn lock_model_cache(&self) -> MutexGuard<'_, HashMap<AuthProvider, (i64, ModelDiscovery)>> {
        self.0
            .model_cache
            .lock()
            .expect("no code panics holding the model-cache lock")
    }

    fn lock_pending(&self) -> MutexGuard<'_, HashMap<String, PendingLogin>> {
        self.0
            .pending
            .lock()
            .expect("no code panics holding the pending-login lock")
    }

    /// Drops started logins past their expiry.
    fn prune_pending(&self) {
        let now = now_ms();
        self.lock_pending().retain(|_, p| p.expires_at_ms > now);
    }

    /// Lists accounts, redacted of tokens.
    pub async fn accounts(&self, provider: Option<AuthProvider>) -> Result<Vec<Account>> {
        let rows = match provider {
            Some(provider) => self.0.store.list(provider).await?,
            None => self.0.store.list_all().await?,
        };
        Ok(rows.iter().map(Account::from).collect())
    }

    /// Removes an account by identity key or numeric id.
    pub async fn remove(
        &self,
        provider: Option<AuthProvider>,
        identity_or_id: &str,
    ) -> Result<bool> {
        self.0
            .store
            .remove_by_identity_or_id(provider, identity_or_id)
            .await
    }

    /// Fetches usage for every enabled account (in parallel), honoring the 5-minute TTL unless `force`.
    pub async fn usage(
        &self,
        provider: Option<AuthProvider>,
        force: bool,
    ) -> Result<Vec<(Account, Option<UsageReport>)>> {
        let rows: Vec<_> = match provider {
            Some(provider) => self.0.store.list(provider).await?,
            None => self.0.store.list_all().await?,
        }
        .into_iter()
        .filter(|r| r.disabled_cause.is_none())
        .collect();

        let futs = rows.into_iter().map(|row| async move {
            let account = Account::from(&row);
            let now = now_ms();
            let report = if force {
                match self.fetch_usage(row.provider, row.id).await {
                    Some(rep) => Some(rep),
                    None => cache::last_good_report(&self.0.store, row.provider, row.id, now).await,
                }
            } else if let Some(fresh) =
                cache::fresh_report(&self.0.store, row.provider, row.id, now).await
            {
                Some(fresh)
            } else if cache::failed_recently(&self.0.store, row.provider, row.id, now).await {
                cache::last_good_report(&self.0.store, row.provider, row.id, now).await
            } else {
                match self.fetch_usage(row.provider, row.id).await {
                    Some(rep) => Some(rep),
                    None => cache::last_good_report(&self.0.store, row.provider, row.id, now).await,
                }
            };
            (account, report)
        });
        Ok(join_all(futs).await)
    }

    /// Checks every account with bounded concurrency: token refresh + usage reachability, plus a
    /// 16-token completion pinned specifically to that credential when `strict` is true.
    pub async fn check(&self, strict: bool) -> Result<Vec<CheckRow>> {
        let rows = self.0.store.list_all().await?;
        let mut indexed: Vec<(usize, CheckRow)> =
            futures::stream::iter(rows.into_iter().enumerate())
                .map(|(idx, row)| async move {
                    let account = Account::from(&row);
                    let mut detail = row.disabled_cause.clone().unwrap_or_default();
                    let mut ok = row.disabled_cause.is_none();

                    if ok {
                        match self.fetch_usage_detailed(row.provider, row.id).await {
                            Ok(Some(_report)) => {}
                            Ok(None) => {
                                ok = false;
                                detail = "usage endpoint unreachable".to_owned();
                            }
                            Err(err) => {
                                ok = false;
                                detail = err.to_string();
                            }
                        }
                    }
                    if ok
                        && strict
                        && let Err(err) =
                            self.ping(row.provider, row.id, &account.identity_key).await
                    {
                        ok = false;
                        detail = err.to_string();
                    }
                    (
                        idx,
                        CheckRow {
                            id: row.id,
                            provider: row.provider,
                            identity_key: account.identity_key,
                            email: account.email,
                            org_name: account.org_name,
                            ok,
                            detail,
                        },
                    )
                })
                .buffer_unordered(CHECK_CONCURRENCY)
                .collect()
                .await;

        indexed.sort_unstable_by_key(|(idx, _)| *idx);
        Ok(indexed.into_iter().map(|(_, row)| row).collect())
    }

    /// Sends a 16-token completion restricted specifically to `identity_key`.
    async fn ping(
        &self,
        provider: AuthProvider,
        credential_id: i64,
        identity_key: &str,
    ) -> Result<()> {
        let model = match provider {
            AuthProvider::Anthropic => CHECK_MODEL_ANTHROPIC,
            AuthProvider::OpenAiCodex => CHECK_MODEL_CODEX,
        };
        let session_id = format!("check-{credential_id}-{}", uuid::Uuid::new_v4());
        let _lease = self.restrict(provider, &session_id, vec![identity_key.to_owned()]);
        let provider_impl = self.provider(provider.to_llm_format(), model)?;
        let req = CompletionRequest {
            max_tokens: Some(16),
            messages: vec![Message::user_text("Reply with OK.")],
            session_id: Some(session_id),
            ..CompletionRequest::default()
        };
        let ctx = Ctx::background();
        provider_impl.complete(&ctx, req).await?;
        Ok(())
    }

    /// Imports credentials from an omp SQLite database into this pool's backing store.
    pub async fn import_omp(&self, omp_db_path: &Path) -> Result<usize> {
        self.0.store.import_omp(omp_db_path).await
    }

    /// Builds a provider that resolves credentials through this pool.
    pub fn provider(&self, format: ProviderFormat, model: &str) -> Result<Arc<dyn Provider>> {
        let base_url = match format {
            ProviderFormat::Anthropic => self.0.opts.anthropic_api_base.clone(),
            ProviderFormat::OpenAiCodex => self.0.opts.codex_backend_base.clone(),
            other => return Err(AuthError::UnknownProvider(other.to_string())),
        };
        let credentials: Arc<dyn CredentialResolver> = Arc::new(self.clone());
        let mut cfg = ProviderConfig::new(format, model);
        cfg.base_url = Some(base_url);
        cfg.credentials = Some(credentials);
        Ok(cfg.build()?)
    }

    /// Active database backend engine (`sqlite` or `postgres`).
    #[must_use]
    pub fn backend(&self) -> DbBackend {
        self.0.store.backend()
    }

    /// Filesystem path of the SQLite database backing this pool, if any.
    #[must_use]
    pub fn db_path(&self) -> Option<PathBuf> {
        self.0.store.db_path().map(Path::to_path_buf)
    }

    /// Log-safe display string for the database target (path or redacted DSN).
    #[must_use]
    pub fn db_display(&self) -> &str {
        self.0.store.display_target()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_case_insensitive_helpers() {
        assert!(contains_ascii_ignore_case("Token REVOKED!", "revoked"));
        assert!(contains_ascii_ignore_case("claude-FABLE-1", "fable"));
        assert!(contains_ascii_ignore_case("abc", ""));
        assert!(!contains_ascii_ignore_case("ab", "abc"));
        assert!(!contains_ascii_ignore_case("café", "x"));

        assert!(starts_with_ascii_ignore_case("POSTGRES://h", "postgres://"));
        assert!(!starts_with_ascii_ignore_case("pg", "postgres://"));
    }

    #[test]
    fn auth_provider_round_trip_and_serde() {
        for (raw, prov, fmt) in [
            (
                "anthropic",
                AuthProvider::Anthropic,
                ProviderFormat::Anthropic,
            ),
            (
                "openai-codex",
                AuthProvider::OpenAiCodex,
                ProviderFormat::OpenAiCodex,
            ),
        ] {
            assert_eq!(raw.parse::<AuthProvider>().unwrap(), prov);
            assert_eq!(prov.as_str(), raw);
            assert_eq!(prov.to_string(), raw);
            assert_eq!(prov.to_llm_format(), fmt);
            assert_eq!(AuthProvider::from_llm_format(fmt), Some(prov));
            let json = serde_json::to_string(&prov).unwrap();
            assert_eq!(json, format!("\"{raw}\""));
            assert_eq!(serde_json::from_str::<AuthProvider>(&json).unwrap(), prov);
        }
        assert!(matches!(
            "openai".parse::<AuthProvider>(),
            Err(AuthError::UnknownProvider(_))
        ));
        assert_eq!(AuthProvider::from_llm_format(ProviderFormat::OpenAi), None);
    }
}
