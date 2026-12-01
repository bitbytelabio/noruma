# noruma-auth

Multi-account OAuth credential pool for Claude Code Max (`anthropic`) and OpenAI Codex (`openai-codex`).

## Main Types

- `Pool`, `PoolOptions`, `OAuthCredential`, `CheckRow`
- `store::{Store, Account, StoredCredential}` — SQLite storage, org-scoped identity keys, `import_omp`
- `usage::{UsageReport, UsageLimit}` — live `/api/oauth/usage` and `/wham/usage` parsing, header ingestion, 5 min cache
- `rank`, `blocks`, `affinity`, `refresh`, `rotation` — 12-step ranking, scoped block healing, sticky session pins, single-flight refresh leases

## Usage

```rust
use noruma_auth::{Pool, oauth::LoginMode};
use noruma_llm::{FORMAT_ANTHROPIC, noruma_home};

let pool = Pool::open(&noruma_home())?;
let account = pool.login("anthropic", LoginMode::Browser).await?;
let provider = pool.provider(FORMAT_ANTHROPIC, "claude-sonnet-4-6")?;
```
