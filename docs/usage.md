# Using noruma

This guide shows how to get credentials, turn them into an LLM provider, and drive an agent `Session`. The [`mini_agent`](../crates/noruma/examples/mini_agent.rs) example puts all of it together in about 300 lines.

## 1. Credentials

noruma can call Anthropic and OpenAI with a plain API key, or with Claude Code Max (`anthropic`) and ChatGPT Plus/Pro (`openai-codex`) OAuth accounts kept in a local pool. Log accounts into the pool with the gateway CLI:

```sh
cargo run -p noruma-auth-gateway -- login anthropic
cargo run -p noruma-auth-gateway -- login openai-codex            # browser callback on localhost:1455
cargo run -p noruma-auth-gateway -- login openai-codex --device   # headless
cargo run -p noruma-auth-gateway -- import-omp                    # copy accounts from an omp database
```

Check what is stored and whether it works:

```sh
cargo run -p noruma-auth-gateway -- accounts
cargo run -p noruma-auth-gateway -- check --strict
```

The pool is a SQLite database at `$NORUMA_HOME/auth.db`; `NORUMA_HOME` defaults to `~/.noruma`.

## 2. Getting a provider

Every session needs an `Arc<dyn noruma::llm::Provider>`. There are three ways to get one.

**API key**

```rust,no_run
use noruma::llm::{self, Config, FORMAT_ANTHROPIC};

# fn main() -> Result<(), noruma::llm::Error> {
let provider = llm::new_provider(Config {
    format: FORMAT_ANTHROPIC.into(),
    model: "claude-sonnet-4-6".into(),
    api_key: std::env::var("ANTHROPIC_API_KEY").unwrap_or_default(),
    ..Default::default()
})?;
# Ok(()) }
```

**OAuth pool, in process** (needs the `auth-sqlite` feature, on by default)

```rust,no_run
use noruma::auth::Pool;
use noruma::llm::{self, FORMAT_ANTHROPIC, FORMAT_OPENAI_CODEX};

# async fn demo() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
let pool = Pool::open(&llm::noruma_home()).await?;
let claude = pool.provider(FORMAT_ANTHROPIC, "claude-sonnet-4-6")?;
let codex = pool.provider(FORMAT_OPENAI_CODEX, "gpt-6-luna")?;
# Ok(()) }
```

The pool is the provider's credential resolver: each request picks an account by remaining quota, refreshes expired tokens, and rotates to another account on 429/401/403. `pool.accounts(Some("anthropic"))` (or `Some("openai-codex")`) lists the logged-in accounts without their tokens.

**Through the Auth Gateway**: start `noruma-auth-gateway serve`, then use the API-key form with `base_url: "http://127.0.0.1:4000".into()` and the output of `noruma-auth-gateway token` as `api_key`. Use this when several processes or machines share one pool.

## 3. Running a session

```rust,no_run
use futures::StreamExt as _;
use noruma::agentcore::{Options, Session};
use noruma::harness::event::{KIND_RESULT, KIND_TEXT, KIND_TOOL_USE};
use noruma::llm::{Ctx, Provider};
use noruma::permission::mode;
use std::sync::Arc;

# async fn demo(provider: Arc<dyn Provider>) -> Result<(), noruma::llm::Error> {
let mut session = Session::new(Options {
    provider: Some(provider),
    system_prompt: vec!["You are a concise coding assistant.".into()],
    working_dir: std::env::current_dir()?.display().to_string(),
    permission_mode: mode::ACCEPT_EDITS.into(),
    max_turns: 30,
    ..Default::default()
});

let (ctx, cancel) = Ctx::background().with_cancel(); // cancel.cancel() aborts the turn
let mut events = session.prompt(&ctx, "List the crates in this workspace.").await;
while let Some(item) = events.next().await {
    let ev = item?;
    match ev.kind.as_ref() {
        KIND_TEXT => print!("{}", ev.text),
        KIND_TOOL_USE => println!("\n[tool] {}", ev.tool_use.as_ref().map_or("", |b| b.name.as_str())),
        KIND_RESULT => println!("\n[done: {}]", ev.terminal.as_ref().map_or("?".into(), |t| t.reason.clone())),
        _ => {}
    }
}
drop(events);
session.close_async().await?;
# drop(cancel);
# Ok(()) }
```

### Options used most

| Field | Meaning |
|---|---|
| `provider` | The LLM backend from section 2. |
| `system_prompt` | System prompt parts, sent in order. |
| `tools` | `None` gives the default toolset: Read, Write, the edit tools for the active model, Glob, Grep, AstGrep, AstEdit, Bash, sleep. |
| `edit` | Edit variant per model, omp-style: `model_variants` maps model-key substrings to `replace` (Edit + MultiEdit), `apply_patch`, or `hashline` (the default for other models; defaults map `claude` → `replace`, `codex` → `apply_patch`). Switching models swaps the edit tools. `auto_repair` asks a model to fix an edit that breaks a file's syntax. |
| `find` / `eval` | `Some(..)` adds Find (semantic search judged by a model) / Eval (persistent Python kernel via uv). |
| `working_dir` | Directory file tools and Bash operate in. |
| `permission_mode` | `default` (ask for non-read-only tools), `acceptEdits` (auto-allow file edits), `bypassPermissions` (allow everything), `plan` (read-only tools only). Constants live in `noruma::permission::mode`. |
| `can_use_tool` | `Arc<dyn Fn(&str, &RawValue, &Context) -> Decision>` called when a tool needs approval; return `permission::allowed()` or `permission::denied(reason)`. Without it, approval requests are denied. |
| `max_turns` | Cap on model round trips per prompt. |

Read-only tools (Read, Glob, Grep, AstGrep, Find) never ask for approval.

### Events

`Session::prompt` returns a stream of `Result<Event, Error>`. The kinds an interactive client usually renders:

| `ev.kind` | Payload |
|---|---|
| `text` | `ev.text`: a streamed chunk of the answer. |
| `tool_use` | `ev.tool_use`: a `ContentBlock` with `name` and the JSON `input`. |
| `tool_result` | `ev.tool_result`: `text` or nested `content` blocks, and `is_error`. |
| `result` | `ev.terminal`: why the prompt ended (`reason`), `turns`, `usage`, and `err` if it failed. |

The session keeps the conversation between prompts; `session.reset()` clears it, and `session.usage()` returns the cumulative token usage.

## 4. The `mini_agent` example

A terminal coding agent with a prompt loop, the default toolset, approval prompts for writes and commands, and both OAuth backends. Run it from the directory it should work in:

```sh
cargo run -p noruma --example mini_agent                               # REPL
cargo run -p noruma --example mini_agent -- "explain Cargo.toml"       # one-shot
cargo run -p noruma --example mini_agent -- --codex "explain Cargo.toml"
cargo run -p noruma --example mini_agent -- --yolo "fix the typo in README.md"
cargo run -p noruma --example mini_agent -- --ida "open /tmp/a.out in IDA"  # + ida-mcp tools
```

| Option | Effect |
|---|---|
| `--claude` / `--codex` | Use the `anthropic` or `openai-codex` accounts. Default: the first with a logged-in account, Claude first. |
| `--yolo` | `bypassPermissions`: run Write, Edit, Bash, ... without asking. |
| `NORUMA_MODEL` | Model for the starting backend (defaults: `claude-sonnet-4-6`, `gpt-6-luna`). |
| `NORUMA_HOME` | Where `auth.db` lives (default `~/.noruma`). |

REPL commands: `/use claude|codex [model]` switches backend and starts a new conversation, `/reset` clears the conversation, `/exit` (or Ctrl-D) quits. Ctrl-C cancels the running turn, or quits at the prompt. Approval prompts (`? allow Bash … [y/N]`) are answered with a line: `y` allows, anything else denies.
