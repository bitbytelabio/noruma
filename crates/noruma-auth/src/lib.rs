//! Multi-account OAuth pool for Claude Code Max and OpenAI Codex.
//!
//! One [`Pool`] owns an async SQLx credential store (SQLite or PostgreSQL), a single-flight
//! refresher, per-credential block scopes, usage caching, and session affinity. It implements
//! [`noruma_llm::CredentialResolver`], so providers built with [`Pool::provider`] rotate
//! accounts transparently.

pub mod affinity;
pub mod blocks;
pub mod config;
pub mod oauth;
pub mod rank;
pub mod refresh;
pub mod resolver;
pub mod rotation;
pub mod select;
pub mod store;
pub mod usage;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

use futures::future::join_all;
use noruma_llm::context::{Ctx, Error, errorf};
use noruma_llm::types::{ContentBlock, Message};
use noruma_llm::{
    CompletionRequest, Config, CredentialResolver, FORMAT_ANTHROPIC, FORMAT_OPENAI_CODEX, Provider,
};
use serde::{Deserialize, Serialize};

use crate::affinity::{Affinity, Lease};
use crate::blocks::BlockStore;
use crate::oauth::LoginMode;
use crate::refresh::Refresher;
use crate::store::{Account, PROVIDER_ANTHROPIC, PROVIDER_OPENAI_CODEX, now_ms};
use crate::usage::{UsageReport, cache};

pub use crate::config::{DatabaseConfig, DbBackend};
pub use crate::store::{OAuthCredential, Store};

/// Default model used by `Pool::check(strict=true)` for Anthropic credentials.
pub const CHECK_MODEL_ANTHROPIC: &str = "claude-haiku-4-5";
/// Default model used by `Pool::check(strict=true)` for OpenAI Codex credentials.
pub const CHECK_MODEL_CODEX: &str = "gpt-6-luna";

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
    pub provider: String,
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
    pub async fn open(home: &Path) -> Result<Pool, String> {
        Pool::open_with(home, PoolOptions::default()).await
    }

    /// Opens (or creates) the default SQLite pool under `home` with explicit endpoints.
    pub async fn open_with(home: &Path, opts: PoolOptions) -> Result<Pool, String> {
        Pool::open_with_config(home, &DatabaseConfig::sqlite_in_home(home), opts).await
    }

    /// Connects a pool using an explicit [`DatabaseConfig`] (SQLite or PostgreSQL).
    pub async fn open_with_config(
        home: &Path,
        db: &DatabaseConfig,
        opts: PoolOptions,
    ) -> Result<Pool, String> {
        let store = Store::connect(db, home).await?;
        Pool::from_store(home.to_path_buf(), store, opts)
    }

    /// Wraps an already-connected [`Store`] (e.g. built from Fujin's shared `PgPool`).
    pub fn from_store(home: PathBuf, store: Store, opts: PoolOptions) -> Result<Pool, String> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(60))
            .user_agent(format!("noruma/{}", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| format!("build http client: {e}"))?;
        Ok(Pool(Arc::new(Inner {
            home,
            store,
            blocks: BlockStore::new(),
            refresher: Refresher::new(),
            affinity: Arc::new(Affinity::new()),
            http,
            opts,
            rotate_index: AtomicU64::new(0),
        })))
    }

    /// Pool home directory.
    pub fn home(&self) -> &Path {
        &self.0.home
    }

    /// Underlying credential store.
    pub fn store(&self) -> &Store {
        &self.0.store
    }

    /// Endpoints this pool talks to.
    pub fn options(&self) -> &PoolOptions {
        &self.0.opts
    }

    /// Restricts credential resolution for `provider` on sessions starting with `session_id`
    /// to `identity_keys`. Keep the returned [`Lease`] alive while the restriction should hold.
    pub fn restrict(&self, provider: &str, session_id: &str, identity_keys: Vec<String>) -> Lease {
        self.0
            .affinity
            .restrict(provider, session_id, identity_keys)
    }

    /// Explicitly lifts a restriction [`Lease`].
    pub fn unrestrict(&self, lease: Lease) {
        lease.release();
    }

    /// Runs the interactive login flow and stores the resulting credential.
    pub async fn login(&self, provider: &str, mode: LoginMode) -> Result<Account, String> {
        let inner = &self.0;
        let cred = match provider {
            PROVIDER_ANTHROPIC => {
                if mode == LoginMode::Device {
                    return Err("device login is only supported for openai-codex".to_owned());
                }
                oauth::anthropic::login(
                    &inner.http,
                    &inner.opts.anthropic_api_base,
                    &inner.opts.anthropic_oauth_base,
                )
                .await?
            }
            PROVIDER_OPENAI_CODEX => match mode {
                LoginMode::Browser => {
                    oauth::codex::login_browser(&inner.http, &inner.opts.codex_auth_base).await?
                }
                LoginMode::Device => {
                    oauth::codex::login_device(&inner.http, &inner.opts.codex_auth_base).await?
                }
            },
            other => return Err(format!("unknown provider: {other}")),
        };
        let id = inner.store.upsert(provider, &cred).await?;
        inner.blocks.clear_all(&inner.store, id, provider).await;
        cache::invalidate(&inner.store, provider, id).await;
        let row = inner
            .store
            .get(id)
            .await?
            .ok_or_else(|| format!("credential {id} vanished after upsert"))?;
        Ok(Account::from(&row))
    }

    /// Lists accounts, redacted of tokens.
    pub async fn accounts(&self, provider: Option<&str>) -> Result<Vec<Account>, String> {
        let rows = match provider {
            Some(provider) => self.0.store.list(provider).await?,
            None => self.0.store.list_all().await?,
        };
        Ok(rows.iter().map(Account::from).collect())
    }

    /// Removes an account by identity key or numeric id.
    pub async fn remove(
        &self,
        provider: Option<&str>,
        identity_or_id: &str,
    ) -> Result<bool, String> {
        self.0
            .store
            .remove_by_identity_or_id(provider, identity_or_id)
            .await
    }

    /// Fetches usage for every enabled account (in parallel), honoring the 5-minute TTL unless `force`.
    pub async fn usage(
        &self,
        provider: Option<&str>,
        force: bool,
    ) -> Result<Vec<(Account, Option<UsageReport>)>, String> {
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
                match self.fetch_usage(&row.provider, row.id).await {
                    Some(rep) => Some(rep),
                    None => {
                        cache::last_good_report(&self.0.store, &row.provider, row.id, now).await
                    }
                }
            } else if let Some(fresh) =
                cache::fresh_report(&self.0.store, &row.provider, row.id, now).await
            {
                Some(fresh)
            } else if cache::failed_recently(&self.0.store, &row.provider, row.id, now).await {
                cache::last_good_report(&self.0.store, &row.provider, row.id, now).await
            } else {
                match self.fetch_usage(&row.provider, row.id).await {
                    Some(rep) => Some(rep),
                    None => {
                        cache::last_good_report(&self.0.store, &row.provider, row.id, now).await
                    }
                }
            };
            (account, report)
        });
        Ok(join_all(futs).await)
    }

    /// Checks every account sequentially: token refresh + usage reachability, plus a 16-token
    /// completion pinned specifically to that credential when `strict` is true.
    pub async fn check(&self, strict: bool) -> Result<Vec<CheckRow>, String> {
        let rows = self.0.store.list_all().await?;
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let account = Account::from(&row);
            let mut detail = row.disabled_cause.clone().unwrap_or_default();
            let mut ok = row.disabled_cause.is_none();

            if ok {
                match self.fetch_usage_detailed(&row.provider, row.id).await {
                    Ok(Some(_report)) => {}
                    Ok(None) => {
                        ok = false;
                        detail = "usage endpoint unreachable".to_owned();
                    }
                    Err(err) => {
                        ok = false;
                        detail = err;
                    }
                }
            }
            if ok && strict {
                match self
                    .ping(&row.provider, row.id, &account.identity_key)
                    .await
                {
                    Ok(()) => {}
                    Err(err) => {
                        ok = false;
                        detail = err;
                    }
                }
            }
            out.push(CheckRow {
                id: row.id,
                provider: row.provider,
                identity_key: account.identity_key,
                email: account.email,
                org_name: account.org_name,
                ok,
                detail,
            });
        }
        Ok(out)
    }

    /// Sends a 16-token completion restricted specifically to `identity_key`.
    async fn ping(
        &self,
        provider: &str,
        credential_id: i64,
        identity_key: &str,
    ) -> Result<(), String> {
        let model = if provider == PROVIDER_ANTHROPIC {
            CHECK_MODEL_ANTHROPIC
        } else {
            CHECK_MODEL_CODEX
        };
        let format = if provider == PROVIDER_ANTHROPIC {
            FORMAT_ANTHROPIC
        } else {
            FORMAT_OPENAI_CODEX
        };
        let session_id = format!("check-{credential_id}-{}", uuid::Uuid::new_v4());
        let _lease = self.restrict(provider, &session_id, vec![identity_key.to_owned()]);
        let provider_impl = self.provider(format, model).map_err(|e| e.to_string())?;
        let req = CompletionRequest {
            max_tokens: 16,
            messages: vec![Message::new(
                "user",
                vec![ContentBlock {
                    r#type: "text".to_owned(),
                    text: "Reply with OK.".to_owned(),
                    ..ContentBlock::default()
                }],
            )],
            session_id,
            ..CompletionRequest::default()
        };
        let ctx = Ctx::background();
        provider_impl
            .complete(&ctx, req)
            .await
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    /// Imports credentials from an omp SQLite database into this pool's backing store.
    pub async fn import_omp(&self, omp_db_path: &Path) -> Result<usize, String> {
        self.0.store.import_omp(omp_db_path).await
    }

    /// Builds a provider that resolves credentials through this pool.
    pub fn provider(&self, format: &str, model: &str) -> Result<Arc<dyn Provider>, Error> {
        let base_url = match format {
            FORMAT_ANTHROPIC => self.0.opts.anthropic_api_base.clone(),
            FORMAT_OPENAI_CODEX => self.0.opts.codex_backend_base.clone(),
            other => {
                return Err(errorf(format!(
                    "noruma-auth: unsupported provider format {other:?}"
                )));
            }
        };
        let credentials: Arc<dyn CredentialResolver> = Arc::new(self.clone());
        noruma_llm::new_provider(Config {
            format: format.to_owned(),
            base_url,
            model: model.to_owned(),
            credentials: Some(credentials),
            ..Config::default()
        })
    }

    /// Active database backend engine (`sqlite` or `postgres`).
    pub fn backend(&self) -> DbBackend {
        self.0.store.backend()
    }

    /// Filesystem path of the SQLite database backing this pool, if any.
    pub fn db_path(&self) -> Option<PathBuf> {
        self.0.store.db_path().map(Path::to_path_buf)
    }

    /// Log-safe display string for the database target (path or redacted DSN).
    pub fn db_display(&self) -> &str {
        self.0.store.display_target()
    }
}
