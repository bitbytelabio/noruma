<div align="center">

<img src="docs/banner.gif" alt="noruma — pure-Rust agent harness SDK and OAuth gateway" width="100%">

# noruma <sub><sup>ノルマ</sup></sub>

**The agent core of the RedTeam Platform.**<br>
Autonomous, tool-wielding agents in pure Rust: they read, write, execute, and keep going when one account hits its limit.<br>
Agent Harness SDK + multi-account OAuth gateway for LLM subscriptions.

[![CI](https://github.com/bitbytelabio/noruma/actions/workflows/ci.yml/badge.svg)](https://github.com/bitbytelabio/noruma/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://www.rust-lang.org)

[Quick Start](#quick-start) · [Usage](docs/usage.md) · [Auth Gateway](#auth-gateway) · [Crates](#crates) · [Development](#development)

</div>

## Why noruma

noruma is the engine every agent on the **RedTeam Platform** runs on. One `Session` gives an agent a model, a toolbox (files, search, shell, MCP), a permission gate, and a hard budget, then drives the tool-use loop until the job is done or the budget says stop.

- **Built for long, hostile runs**: turn, time, context, and token budgets are enforced by the harness, not hoped for in the prompt.
- **Gated by default**: every mutating tool call passes a permission pipeline (rules, modes, hooks, human approval) before it touches the box.
- **Never rate-limited into silence**: the OAuth pool spreads load across subscription accounts and fails over on 429/401/403 mid-run.
- **One static binary, no runtime**: Rust with `unsafe` denied by default (each exception is a reviewed, documented opt-in), rustls, embeddable as a library or run as a gateway.

## The name

**ノルマ** (*noruma*) is the Japanese reading of *Norma*, the Go project this SDK is ported from. In Japanese the word means a **quota you are held to**: the target you must hit and the limit you may not cross.

Every run in noruma works against one:

| Quota | How noruma holds it |
|---|---|
| Turns and time | `max_turns` and `max_duration` stop the loop, then a short settlement phase lets the agent wrap up instead of being cut off. |
| Context window | Automatic compaction, micro-compact, and the NOA compression engine keep the transcript under the model's window. |
| Output tokens | `max_tokens` truncations are escalated and resumed rather than dropped. |
| Subscription limits | The gateway ranks Claude Code Max and ChatGPT accounts by remaining quota and rotates on 429/401/403. |

## Highlights

- **Agent harness SDK**: a streaming tool-use loop that runs read-only tools in parallel and mutating tools in order, with permissions, hooks, MCP, plan mode, memory, skills, stream rules, and transcripts.
- **One `Provider` trait**: Anthropic (API key and Claude Code OAuth), OpenAI Chat, OpenAI Responses, and OpenAI Codex.
- **OAuth gateway**: many accounts behind one local Anthropic- and OpenAI-compatible endpoint, with session pinning and scoped client tokens.
- **Rust-first**: `unsafe_code = "deny"` workspace-wide with per-site `#[expect(unsafe_code)]` + `// SAFETY:` for FFI/integrations, rustls TLS, and SQLite or PostgreSQL storage via SQLx.

```mermaid
flowchart LR
    subgraph SDK["Agent Harness SDK"]
        agentcore["agentcore<br>Session"] --> harness["harness<br>query loop"]
        harness --> tool["tool"]
        harness --> permission["permission"]
        harness --> hook["hook · mcp · ttsr"]
        harness --> compaction["compaction · noa"]
    end
    subgraph GW["Auth Gateway"]
        gateway["auth-gateway<br>/v1/*"] --> auth["auth<br>account pool"]
    end
    harness --> llm["llm<br>Provider"]
    gateway --> llm
    llm --> anthropic(["Anthropic"])
    llm --> openai(["OpenAI / Codex"])
```

The SDK is an idiomatic Rust port of [Norma](https://github.com/Autumn-27/norma); the gateway is ported from [oh-my-pi](https://github.com/can1357/oh-my-pi). Attribution is in [NOTICE](NOTICE).

## Crates

Depend on the `noruma` façade; it re-exports every crate below under a short name (`noruma::llm`, `noruma::agentcore`, …).

**Core**

| Crate | Responsibility |
|---|---|
| `noruma-agentcore` | Stateful `Session` (`prompt`, `resume`) and one-shot `run` that wire all crates together. |
| `noruma-harness` | Streaming query loop: parallel read-only tools, serial mutating tools, a `tool_result` for every `tool_use`, turn and time bounds, `Ctx` cancellation. |
| `noruma-llm` | Vendor-neutral `Message` / `ContentBlock` / `StreamEvent` model, the `Provider` trait, and the Anthropic, OpenAI Chat, OpenAI Responses, and Codex adapters. |
| `noruma-tool` | Fail-closed `Tool` contract, `Registry`, JSON Schema validation, file, search and shell tools (`Read`, `Write`, per-model `Edit` / `MultiEdit` / `apply_patch` variants with syntax auto-repair, `Glob`, `Grep`, `AstGrep`, `AstEdit`, `Find`, `Eval`, `Bash`), `WebFetch`, `WebSearch`, `TodoWrite`, `AskUserQuestion`, background tasks, deferred tools. |
| `noruma-toolcmd` | Tools as commands of the agent's shell: the supervisor of a command (`traffic_get --id 7 \| jq .status` in `Bash`), the client behind each tool name, `import tool` for Python. Linux only. |
| `noruma-syntax` | Tree-sitter structure probes (block spans, parse checks) and ast-grep search/rewrite used by the edit and AST tools. |
| `noruma-permission` | `allow` / `deny` / `ask` decisions, six permission modes, deny-first rule matching, four-stage `evaluate` pipeline. |

**Extensions**

| Crate | Responsibility |
|---|---|
| `noruma-hook` | Lifecycle hooks (`PreToolUse`, `PostToolUse`, `Stop`, …) that allow, block, rewrite input, or inject context. |
| `noruma-mcp` | MCP 2.0 (`2026-07-28`) stdio and stateless Streamable HTTP client with 1.x fallback, elicitation, tasks, subscriptions, and in-process servers as `mcp__<server>__<tool>` tools. |
| `noruma-plan` | Plan mode (`EnterPlanMode` / `ExitPlanMode`) that switches permission mode mid-loop on approval. |
| `noruma-memory` | File-backed long-term memory with YAML frontmatter, a `MEMORY.md` index, relevance recall, and `RecallMemory` / `RecordMemory` tools. |
| `noruma-skill` | `SKILL.md` instruction packages loaded through the `Skill` tool; they survive compaction. |
| `noruma-ttsr` | Time-Traveling Stream Rules that watch the model's stream and interrupt on a match, plus the always-apply / rulebook / TTSR rule pipeline with discovery. |

**Context and persistence**

| Crate | Responsibility |
|---|---|
| `noruma-compaction` | Automatic context compaction, micro-compact, circuit breaker, overflow recovery, `compact_boundary` summaries. |
| `noruma-noa` | NOA, a model-driven compression engine: boundary resolution, pruning, archival, nudging. |
| `noruma-noa-adapter` | Plugs NOA into `agentcore` sessions as a `Compactor` with file and reuse archival. |
| `noruma-transcript` | Append-only JSONL transcripts for session persistence and resume. |

**Gateway**

| Crate | Responsibility |
|---|---|
| `noruma-auth` | Multi-account OAuth pool: SQLx store (SQLite, PostgreSQL), single-flight cross-process refresh, Claude and Codex usage fetching, 12-step ranking, scoped blocks, session pinning, rotation, `omp` import. |
| `noruma-auth-gateway` | Binary and library serving `/v1/messages`, `/v1/responses`, `/v1/chat/completions`, `/v1/models`, `/v1/usage`, `/v1/credentials/check`, and `/healthz`, with bearer or `x-api-key` auth and scoped `clients.json`. |

## Installation

The crates are not on crates.io yet; depend on the Git repository:

```toml
[dependencies]
noruma = { git = "https://github.com/bitbytelabio/noruma" }
futures = "0.3"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

Façade feature flags (all on by default):

| Feature | Enables |
|---|---|
| `auth` | `noruma::auth` (OAuth pool, no storage backend on its own) |
| `auth-sqlite` | `auth` with the SQLite store |
| `auth-postgres` | `auth` with the PostgreSQL store |
| `noa-adapter` | `noruma::noa_adapter` (NOA compression as a session `Compactor`) |
| `browser` | `noruma::browser` (CDP browser tools in agentcore sessions) |
| `dap` | `noruma::dap` (debugger tools via DAP) |
| `doc-readers` | PDF/DOCX/… readers in the `read` tool (`noruma-tool/doc-readers`) |

Use `default-features = false` for a lean harness SDK without SQLx, browser, DAP, or document readers; re-enable what you need.

Install the gateway binary from source, or download a prebuilt archive from [Releases](https://github.com/bitbytelabio/noruma/releases):

```sh
cargo install --git https://github.com/bitbytelabio/noruma noruma-auth-gateway
```

## Quick Start

```rust,no_run
use futures::StreamExt as _;
use noruma::agentcore::{Options, Session};
use noruma::harness::Event;
use noruma::llm::{Ctx, ProviderConfig, ProviderFormat};

#[tokio::main]
async fn main() -> noruma::Result<()> {
    let provider = ProviderConfig {
        format: ProviderFormat::Anthropic,
        model: "claude-sonnet-4-6".into(),
        api_key: std::env::var("ANTHROPIC_API_KEY").ok(),
        ..Default::default()
    }
    .build()?;

    let mut session = Session::new(Options {
        provider: Some(provider),
        system_prompt: vec!["You are a helpful coding agent.".into()],
        ..Default::default()
    });

    let ctx = Ctx::background();
    let mut events = session.prompt(&ctx, "Summarize Cargo.toml.").await;
    while let Some(ev) = events.next().await {
        if let Event::Text(text) = ev {
            print!("{text}");
        }
    }
    Ok(())
}
```

To go through the [Auth Gateway](#auth-gateway) instead, set `base_url: Some("http://127.0.0.1:4000".into())` and use the gateway token as `api_key`.

To use the OAuth accounts in `~/.noruma` directly (Claude and Codex), see [docs/usage.md](docs/usage.md); `cargo run -p noruma --example mini_agent` is a minimal interactive coding agent built that way.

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
- `NORUMA_PG_HOST`, `NORUMA_PG_PORT`, `NORUMA_PG_USER`, `NORUMA_PG_PASSWORD`, `NORUMA_PG_DBNAME`, `NORUMA_PG_SSLMODE` — Sato-compatible PostgreSQL component overrides.
- `NORUMA_CLAUDE_CODE_VERSION` — overrides the Claude Code CLI version sent in Anthropic OAuth billing headers and `User-Agent` (default `2.1.321`; automatically adopts newer server-required versions on `claude_code_version_too_old`).

### Database Backend Settings (`$NORUMA_HOME/gateway.toml`)

Precedence: CLI flags (`--db-backend`, `--db-url`, `--db-path`, `--db-schema`) > environment variables > `$NORUMA_HOME/gateway.toml` > default SQLite (`$NORUMA_HOME/auth.db`).

```toml
[database]
backend = "postgres" # or "sqlite" (default)
url = "postgres://postgres:sato@127.0.0.1:5432/sato?sslmode=disable"
schema = "noruma_auth" # optional, default "public"
max_connections = 16
```

## Development

Toolchain is pinned in `rust-toolchain.toml`; the MSRV is Rust 1.100 (edition 2024).

```sh
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
scripts/verus.sh
```

`scripts/verus.sh` checks the [Verus](https://github.com/verus-lang/verus) proofs in `verus! { … }` blocks: the permission gate and dial guard of `noruma-permission`, the thresholds of `noruma-compaction`.

PostgreSQL integration tests self-skip unless `NORUMA_TEST_PG_DSN` is set. To run all PostgreSQL suites (`noruma-transcript`, `noruma-auth`, `noruma-nemo`) against an ephemeral Docker Postgres 17 container:

```sh
./scripts/test-postgres.sh
# or via mise:
mise run test-postgres
# or pass custom cargo test arguments:
./scripts/test-postgres.sh -p noruma-transcript --test backends -- --nocapture
```

Or run manually against an existing container (`docker-compose.test.yml` exposes `127.0.0.1:55432` by default):

```sh
docker compose -f docker-compose.test.yml up -d --wait
NORUMA_TEST_PG_DSN='postgres://postgres:postgres@127.0.0.1:55432/noruma?sslmode=disable' \
  cargo test -p noruma-transcript --test backends -- --nocapture
docker compose -f docker-compose.test.yml down -v
```

## License

Apache-2.0, see [LICENSE](LICENSE). Third-party attribution is in [NOTICE](NOTICE).
