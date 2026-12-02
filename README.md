# noruma

**noruma** is a pure-Rust **Agent Harness SDK** and **multi-account OAuth HTTP gateway** for Claude Code Max and OpenAI Codex.

It is an idiomatic Rust port of [Norma](https://github.com/Autumn-27/norma) (`github.com/Autumn-27/norma`, Apache-2.0 — see [NOTICE](NOTICE) for attribution), originally ported via `fujin` and rewritten into pure Rust without Go compatibility shims, paired with a standalone multi-account OAuth pool and HTTP gateway ported from `oh-my-pi` (`omp`).

## Crates

| Crate | Responsibility |
|---|---|
| `noruma` | Façade crate re-exporting all SDK crates (`llm`, `agentcore`, `auth`, `noa_adapter`, …). |
| `noruma-llm` | Vendor-neutral message model (`Message` / `ContentBlock` / `StreamEvent`), `Provider` trait, and Anthropic (API key + Claude Code OAuth), OpenAI Chat, OpenAI Responses, and OpenAI Codex adapters. |
| `noruma-tool` | Fail-closed `Tool` contract, `Registry`, JSON Schema validation, core file/shell tools (`Read`, `Write`, `Edit`, `MultiEdit`, `LS`, `Glob`, `Grep`, `Bash`), `WebFetch` / `WebSearch`, `TodoWrite`, `AskUserQuestion`, background tasks, and deferred tools. |
| `noruma-permission` | Safety boundary: `allow` / `deny` / `ask` decisions, six permission modes, deny-priority rule matching, and the four-stage `evaluate` pipeline. |
| `noruma-harness` | Streaming query loop: dispatches read-only tools in parallel and mutating tools serially, guarantees every `tool_use` receives a `tool_result`, enforces termination bounds, and threads `Ctx` cancellation. |
| `noruma-compaction` | Automatic context-window compaction, micro-compact, circuit breaker, reactive overflow recovery, and `compact_boundary` summaries. |
| `noruma-hook` | Lifecycle hook registry (`PreToolUse`, `PostToolUse`, `Stop`, …) that can allow, block, rewrite input, or inject context. |
| `noruma-mcp` | Model Context Protocol (MCP 2.0 / `2026-07-28`) stdio and stateless Streamable HTTP client (with legacy 1.x fallback), MRTR/elicitation, tasks, subscriptions, and in-process servers exposing `mcp__<server>__<tool>` tools. |
| `noruma-plan` | Plan mode controller (`EnterPlanMode` / `ExitPlanMode`) shifting permission mode mid-loop upon approval. |
| `noruma-memory` | File-backed long-term memory with YAML frontmatter, `MEMORY.md` indexing, relevance recall, and `RecallMemory` / `RecordMemory` tools. |
| `noruma-skill` | Reusable instruction packages loaded from `SKILL.md` files and injected via the `Skill` tool (surviving compaction). |
| `noruma-transcript` | Append-only JSONL transcript writer and store supporting session persistence and resume. |
| `noruma-noa` | Model-driven context compression engine (NOA): boundary resolution, pruning, archival, nudging, and compression pipelines. |
| `noruma-noa-adapter` | Bridges `noruma-noa` into `noruma-agentcore` sessions as a host `Compactor` with file/reuse archival. |
| `noruma-agentcore` | High-level stateful `Session` (`prompt`, `resume`) and one-shot `run` aggregating all crates above. |
| `noruma-auth` | Multi-account OAuth pool (async SQLx store for SQLite & PostgreSQL, single-flight cross-process refresh leases, Claude/Codex usage fetching, 12-step ranking, scoped blocks, session pinning, rotation, `omp` DB import). |
| `noruma-auth-gateway` | Standalone binary & library exposing `/v1/messages`, `/v1/responses`, `/v1/chat/completions`, `/v1/models`, `/v1/usage`, `/v1/credentials/check`, and `/healthz` with bearer/`x-api-key` auth and scoped `clients.json`. |

## Quick Start

```rust
use futures::StreamExt as _;
use noruma::agentcore::{Options, Session};
use noruma::harness::event::KIND_TEXT;
use noruma::llm::{self, Config, Ctx, FORMAT_ANTHROPIC};

# async fn example() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
let provider = llm::new_provider(Config {
    format: FORMAT_ANTHROPIC.into(),
    model: "claude-sonnet-4-6".into(),
    api_key: std::env::var("ANTHROPIC_API_KEY").unwrap_or_default(),
    ..Default::default()
})?;

let mut session = Session::new(Options {
    provider: Some(provider),
    system_prompt: vec!["You are a helpful coding agent.".into()],
    ..Default::default()
});

let ctx = Ctx::background();
let mut events = session.prompt(&ctx, "Summarize Cargo.toml.").await;
while let Some(item) = events.next().await {
    let ev = item?;
    if ev.kind == KIND_TEXT {
        print!("{}", ev.text);
    }
}
# Ok(())
# }
```

## Auth Gateway

`noruma-auth-gateway` pools multiple Claude Code Max (`anthropic`) and ChatGPT Plus/Pro (`openai-codex`) OAuth accounts behind one local HTTP server with automatic quota-aware ranking, session stickiness, and 429/401/403 rotation.

### 1. Log in accounts

```sh
# Claude Code Max (browser PKCE + paste code)
cargo run -p noruma-auth-gateway -- login anthropic

# OpenAI Codex (browser callback on localhost:1455, or headless --device)
cargo run -p noruma-auth-gateway -- login openai-codex
cargo run -p noruma-auth-gateway -- login openai-codex --device

# Or import existing unencrypted credentials from an omp SQLite database
cargo run -p noruma-auth-gateway -- import-omp
```

### 2. Inspect quota & health

```sh
cargo run -p noruma-auth-gateway -- accounts
cargo run -p noruma-auth-gateway -- usage
cargo run -p noruma-auth-gateway -- check --strict
```

### 3. Start the gateway

```sh
cargo run -p noruma-auth-gateway -- serve --bind 127.0.0.1:4000
```

Print (or regenerate) the bearer token stored in `$NORUMA_HOME/auth-gateway.token` (mode `0600`):

```sh
noruma-auth-gateway token
noruma-auth-gateway token --regenerate
```

### 4. Point clients at the gateway

**Claude Code** (gateway accepts both `Authorization: Bearer` and `x-api-key`):

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 \
ANTHROPIC_API_KEY=$(noruma-auth-gateway token) \
claude
```

**Codex / OpenAI SDKs** (`/v1/responses` and `/v1/chat/completions`):

```sh
OPENAI_BASE_URL=http://127.0.0.1:4000/v1 \
OPENAI_API_KEY=$(noruma-auth-gateway token) \
codex
```

### Scoped `clients.json`

Pass `--clients /path/to/clients.json` to `serve` (reloaded every 10 s; parse errors fail closed by refusing all client tokens). Generate digests with `noruma-auth-gateway clients hash <token>`:

```json
{
  "ci-runner": {
    "tokenSha256": "<64-hex-sha256-of-client-token>",
    "models": ["anthropic/claude-sonnet-4-6", "openai-codex/*"],
    "accounts": {
      "anthropic": ["email:you@example.com|org:<org-id>"],
      "openai-codex": ["email:you@example.com|org:<account-id>"]
    }
  }
}
```

- Any unknown field rejects the whole file.
- `accounts` doubles as a provider allowlist; every provider referenced in `models` must be listed in `accounts` when `accounts` is set.
- Scoped client tokens receive `403` on gateway-wide `/v1/usage` and `/v1/credentials/check`.

### Plan-gating limitation

Per-model subscription plan gating (e.g. restricting specific Codex models to Plus vs. Pro tiers before dispatch) is inactive because `noruma` does not ship a dynamic model plan-tier catalog. Quota-aware ranking, credit-overage handling, Spark/Chat scope isolation, and reactive 403 `model-policy:<model>` rotation remain active.

## Environment Variables

- `NORUMA_HOME` — state directory holding `auth.db` (when using SQLite), `auth-gateway.token`, `install-id`, and optional `gateway.toml` (defaults to `~/.noruma`).
- `NORUMA_DB_BACKEND` — database backend override (`sqlite` or `postgres`; defaults to `sqlite`).
- `NORUMA_DB_URL` (or `NORUMA_PG_DSN`) — database connection URL or libpq DSN (`postgres://...`, `sqlite:...`).
- `NORUMA_DB_PATH` / `NORUMA_DB_SCHEMA` / `NORUMA_DB_MAX_CONNECTIONS` — SQLite path, PostgreSQL schema (default `public`), and pool size overrides.
- `NORUMA_PG_HOST`, `NORUMA_PG_PORT`, `NORUMA_PG_USER`, `NORUMA_PG_PASSWORD`, `NORUMA_PG_DBNAME`, `NORUMA_PG_SSLMODE` — Fujin-compatible PostgreSQL component overrides.
- `NORUMA_CLAUDE_CODE_VERSION` — overrides the Claude Code CLI version sent in Anthropic OAuth billing headers and `User-Agent` (default `2.1.321`; automatically adopts newer server-required versions on `claude_code_version_too_old`).

### Database Backend Settings (`$NORUMA_HOME/gateway.toml`)

Precedence: CLI flags (`--db-backend`, `--db-url`, `--db-path`, `--db-schema`) > environment variables > `$NORUMA_HOME/gateway.toml` > default SQLite (`$NORUMA_HOME/auth.db`).

```toml
[database]
backend = "postgres" # or "sqlite" (default)
url = "postgres://postgres:fujin@127.0.0.1:5432/fujin?sslmode=disable"
schema = "noruma_auth" # optional, default "public"
max_connections = 16
```

## Development

```sh
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
```

## Reference Sources

- `.ref/norma` — upstream Go Norma repository (Apache-2.0 — see [NOTICE](NOTICE) for attribution).
- `.ref/omp` — upstream `oh-my-pi` reference checkout pinned at commit [`796a9031ac6b2ee87acc3fb35872fa5790b0e3c8`](.ref/omp/REVISION).
