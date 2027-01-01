# noruma-auth

Multi-account OAuth credential pool for Claude Code Max (`anthropic`) and OpenAI Codex (`openai-codex`).

## Main Types

- `Pool`, `PoolOptions`, `OAuthCredential`, `CheckRow`
- `config::{DatabaseConfig, DbBackend}` — SQLite / PostgreSQL settings, env resolution, DSN redaction
- `store::{Store, Account, StoredCredential}` — async SQLx storage (feature-gated `sqlite` and `postgres`), `Store::from_pg_pool` for shared pools (e.g. Sato), org-scoped identity keys, `import_omp`
- `usage::{UsageReport, UsageLimit}` — live `/api/oauth/usage` and `/wham/usage` parsing, header ingestion, 5 min cache
- `rank`, `blocks`, `affinity`, `refresh`, `rotation` — 12-step ranking, scoped block healing, sticky session pins, single-flight refresh leases

## Usage

```rust,no_run
use noruma_auth::{AuthProvider, DatabaseConfig, LoginMode, Pool, PoolOptions};
use noruma_llm::{ProviderFormat, noruma_home};

# async fn demo() -> noruma_auth::Result<()> {
// Standalone SQLite:
let _pool = Pool::open(&noruma_home()).await?;

// Or PostgreSQL (e.g. sharing Sato's Postgres instance under a dedicated schema):
let db = DatabaseConfig::postgres_url_with_schema(
    "postgres://postgres:sato@127.0.0.1:5432/sato?sslmode=disable",
    "noruma_auth",
);
let pool = Pool::open_with_config(&noruma_home(), &db, PoolOptions::default()).await?;

let _account = pool.login(AuthProvider::Anthropic, LoginMode::Browser).await?;
let _provider = pool.provider(ProviderFormat::Anthropic, "claude-sonnet-4-6")?;
# Ok(()) }
```
