<div align="center">

<img src="docs/banner.gif" alt="noruma: a pure-Rust agent harness SDK and OAuth gateway" width="100%">

# noruma

**Build agents in Rust that use real tools and ask before they change anything.**

[![CI](https://github.com/bitbytelabio/noruma/actions/workflows/ci.yml/badge.svg)](https://github.com/bitbytelabio/noruma/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://www.rust-lang.org)

[Quick Start](#quick-start) · [Usage](docs/usage.md) · [Scripts and tools](docs/scripting.md) · [Gateway](docs/gateway.md) · [Development](docs/development.md)

</div>

noruma is two things:

- **An SDK.** A `Session` connects a model to files, search, a shell and MCP servers, and runs the tool-use loop until the task is done. Calls that change something pass rules, hooks and, if you want, a person first. Turns, time and context size have limits that the code enforces.
- **A gateway.** `noruma-auth-gateway` puts several Claude and ChatGPT accounts behind one local endpoint that speaks the Anthropic and OpenAI APIs.

It is a port of [Norma](https://github.com/Autumn-27/norma) from Go; *noruma* (ノルマ) is how Japanese reads that name. The gateway is ported from [oh-my-pi](https://github.com/can1357/oh-my-pi). Both are credited in [NOTICE](NOTICE).

## Installation

```toml
[dependencies]
noruma = "2.6"
futures = "0.3"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

Features of the `noruma` crate, all on by default except `nemo-local-embeddings`:

| Feature | Enables |
|---|---|
| `auth-sqlite`, `auth-postgres` | `noruma::auth`, the OAuth account pool, with that store; `auth` is short for `auth-sqlite` |
| `transcript-sqlite`, `transcript-postgres` | Transcripts in that database, besides JSONL files |
| `nemo-sqlite`, `nemo-postgres` | `noruma::nemo`, long-term memory with search, in that database; `nemo` is short for `nemo-sqlite` |
| `nemo-local-embeddings` | Embeddings for `nemo` computed on this machine |
| `noa-adapter` | `noruma::noa_adapter`, NOA compression as the `Compactor` of a session |
| `eval-js`, `eval-rhai` | The JavaScript/TypeScript and Rhai kernels of `Eval`; Python is always there |
| `browser` | `noruma::browser` and the `Browser` tool |
| `dap` | `noruma::dap` and the `Debug` tool |
| `doc-readers` | PDF, DOCX, archives and SQLite files in `Read` |

With `default-features = false` you get the agent loop, the tools, and little else. Add what you need.

The gateway is a program of its own. Install it with Cargo, or take a build for Linux (x86-64, ARM64) or macOS (ARM64) from [Releases](https://github.com/bitbytelabio/noruma/releases):

```sh
cargo install noruma-auth-gateway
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

To go through the [gateway](docs/gateway.md) instead, set `base_url: Some("http://127.0.0.1:4000".into())` and use the gateway token as `api_key`.

To use the OAuth accounts in `~/.noruma` directly (Claude and Codex), see [docs/usage.md](docs/usage.md); `cargo run -p noruma --example mini_agent` is a minimal interactive coding agent built that way.

## Crates

Depend on `noruma`. It re-exports the crates below under short names (`noruma::llm`, `noruma::agentcore`, …), except `noruma-shardx` and `noruma-auth-gateway`. Each has a README with an example.

**Core**

| Crate | Responsibility |
|---|---|
| `noruma-agentcore` | Stateful `Session` (`prompt`, `resume`) and one-shot `run` that wire all crates together. |
| `noruma-harness` | Streaming query loop: parallel read-only tools, serial mutating tools, a `tool_result` for every `tool_use`, turn and time bounds, `Ctx` cancellation. |
| `noruma-llm` | Vendor-neutral `Message` / `ContentBlock` / `StreamEvent` model, the `Provider` trait, and the Anthropic, Gemini, OpenAI Chat, OpenAI Responses, and Codex adapters. |
| `noruma-tool` | Fail-closed `Tool` contract, `Registry`, JSON Schema validation, file, search and shell tools (`Read`, `Write`, per-model `Edit` / `MultiEdit` / `apply_patch` variants with syntax auto-repair, `Glob`, `Grep`, `AstGrep`, `AstEdit`, `Find`, `Eval`, `Bash`), `WebFetch`, `web_search`, `TodoWrite`, `AskUserQuestion`, background tasks, deferred tools. |
| `noruma-toolcmd` | Tools as commands of the agent's shell: the supervisor of a command (`traffic_get --id 7 \| jq .status` in `Bash`), the client behind each tool name, `import tool` for Python. The supervisor runs on Linux only. |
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
| `noruma-subagent` | Subagents: agent definitions, the `Agent` and `SendMessage` tools. |
| `noruma-autolearn` | Turns what a session learned into memories and managed skills, in the background. |
| `noruma-browser` | Chrome DevTools Protocol client and the `Browser` tool. |
| `noruma-shardx` | Downloads and starts ShardBrowser with profiles of its own; `noruma-browser` can drive it. |
| `noruma-dap` | Debug Adapter Protocol client and the `Debug` tool. |

**Context and persistence**

| Crate | Responsibility |
|---|---|
| `noruma-compaction` | Automatic context compaction, micro-compact, circuit breaker, overflow recovery, `compact_boundary` summaries. |
| `noruma-noa` | NOA, a model-driven compression engine: boundary resolution, pruning, archival, nudging. |
| `noruma-noa-adapter` | Plugs NOA into `agentcore` sessions as a `Compactor` with file and reuse archival. |
| `noruma-transcript` | Append-only transcripts to store and resume sessions, in JSONL files, SQLite or PostgreSQL. |
| `noruma-nemo` | Long-term memory with full-text and embedding search, in SQLite or PostgreSQL. |

**Gateway**

| Crate | Responsibility |
|---|---|
| `noruma-auth` | Multi-account OAuth pool: SQLx store (SQLite, PostgreSQL), single-flight cross-process refresh, Claude and Codex usage fetching, 12-step ranking, scoped blocks, session pinning, rotation, `omp` import. |
| `noruma-auth-gateway` | Binary and library serving `/v1/messages`, `/v1/responses`, `/v1/chat/completions`, `/v1/models`, `/v1/usage`, `/v1/credentials/check`, and `/healthz`, with bearer or `x-api-key` auth and scoped `clients.json`. |

## License

Apache-2.0, see [LICENSE](LICENSE). Third-party attribution is in [NOTICE](NOTICE).
