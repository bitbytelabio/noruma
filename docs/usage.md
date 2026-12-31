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

**API key** (Anthropic, OpenAI, or native Google Gemini)

```rust,no_run
use noruma::llm::{ProviderConfig, ProviderFormat};

# fn main() -> noruma::llm::Result<()> {
let claude = ProviderConfig {
    format: ProviderFormat::Anthropic,
    model: "claude-sonnet-4-6".into(),
    api_key: std::env::var("ANTHROPIC_API_KEY").ok(),
    ..Default::default()
}
.build()?;

let gemini = ProviderConfig {
    format: ProviderFormat::Gemini,
    model: "gemini-2.5-pro".into(),
    // Falls back to GEMINI_API_KEY / GOOGLE_API_KEY and GEMINI_BASE_URL.
    ..Default::default()
}
.build()?;
# Ok(()) }
```

**OAuth pool, in process** (needs the `auth-sqlite` feature, on by default)

```rust,no_run
use noruma::auth::Pool;
use noruma::llm::{self, ProviderFormat};

# async fn demo() -> noruma::Result<()> {
let pool = Pool::open(&llm::noruma_home()).await?;
let claude = pool.provider(ProviderFormat::Anthropic, "claude-sonnet-4-6")?;
let codex = pool.provider(ProviderFormat::OpenAiCodex, "gpt-6-luna")?;
# Ok(()) }
```

The pool is the provider's credential resolver: each request picks an account by remaining quota, refreshes expired tokens, and rotates to another account on 429/401/403. `pool.accounts(Some(AuthProvider::Anthropic))` (or `Some(AuthProvider::OpenAiCodex)`) lists the logged-in accounts without their tokens.

**Through the Auth Gateway**: start `noruma-auth-gateway serve`, then use the API-key form with `base_url: Some("http://127.0.0.1:4000".into())` and the output of `noruma-auth-gateway token` as `api_key`. Use this when several processes or machines share one pool.

For `openai-codex/gpt-6.3-astra`, opt into persistent reasoning with `thinking_level: Some(noruma::llm::ThinkingLevel::Persistent)` on the Codex request or session. In gateway JSON use `"reasoning": {"effort": "persistent"}` for `/v1/responses` or `"reasoning_effort": "persistent"` for `/v1/chat/completions`. This mode keeps reasoning summaries on by default; it is distinct from `off`.

## 3. Running a session

Extended context is on by default for Codex GPT-6/6.2/6.3 Astra, GPT-6.1/6.2 Sol and GPT-6.1 Terra. Sessions automatically compact against a 922,000-token input window. Set `Options.extended_context` to `Some(false)` for the standard window (272,000 for Astra, 500,000 for Sol/Terra). An explicit `compaction` config or host `compactor` takes precedence. For the gateway's `/v1/models` listing, set `extended_context = false` at the top of `gateway.toml` to advertise standard windows.

```rust,no_run
use futures::StreamExt as _;
use noruma::agentcore::{Options, Session};
use noruma::harness::Event;
use noruma::llm::{ContentBlock, Ctx, Provider};
use noruma::permission::PermissionMode;
use std::sync::Arc;

# async fn demo(provider: Arc<dyn Provider>) -> noruma::Result<()> {
let mut session = Session::new(Options {
    provider: Some(provider),
    system_prompt: vec!["You are a concise coding assistant.".into()],
    working_dir: Some(std::env::current_dir()?),
    permission_mode: PermissionMode::AcceptEdits,
    max_turns: Some(30),
    ..Default::default()
});

let (ctx, cancel) = Ctx::background().with_cancel(); // cancel.cancel() aborts the turn
let mut events = session.prompt(&ctx, "List the crates in this workspace.").await;
while let Some(ev) = events.next().await {
    match ev {
        Event::Text(text) => print!("{text}"),
        Event::ToolUse(ContentBlock::ToolUse { name, .. }) => println!("\n[tool] {name}"),
        Event::Result(t) => println!("\n[done: {}]", t.reason),
        _ => {}
    }
}
drop(events);
session.close_async().await;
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
| `permission_mode` | `PermissionMode::Default` (ask for non-read-only tools), `AcceptEdits` (auto-allow file edits), `BypassPermissions` (allow everything), `Plan` (read-only tools only). |
| `can_use_tool` | `Arc<dyn Fn(&str, &RawValue, &Context) -> Decision>` called when a tool needs approval; return `Decision::allow()` or `Decision::deny(reason)`. Without it, approval requests are denied. |
| `max_turns` | Optional cap (`Option<usize>`) on model round trips per prompt. |
| `mcp` | `Some(McpOptions { servers, fail_fast, include_instructions, connect_timeout, defer_tools })` connects MCP servers concurrently (`Stdio`, `Http`, borrowed `Client`, `InProcess`, `InProcessRich`), injects server instructions, shares tools with subagents, and optionally defers schemas behind `SearchExtraTools`/`ExecuteExtraTool`. |
| `deferred_tools` / `tool_list` | Tools that work but have no definition in the model's tool list; `SearchExtraTools` shows them and `ExecuteExtraTool` runs them. `tool_list` names some in the definition of `ExecuteExtraTool`, in groups with a line each, so that they need no search. A tool with a `CoreTool::brief` sends that as its definition, and its full description and schema stay in its help and in a search. |
| `enable_interactive_shell` | Registers the PTY shell tools (`shell_open`, `shell_send`, `shell_read`, `shell_close`, `shell_list`); requires background tasks. |
| `cache_retention` | Per-session Anthropic prompt-cache retention (`CacheRetention::None`, `Short` 5m, `Long` 1h) covering system, tools, and recent message blocks. |
| `hooks` | Lifecycle hooks (`noruma::hook::Registry`), supporting both Rust closures (`on`) and Claude Code-compatible shell command hooks (`on_command` with JSON stdin/stdout, exit 0/2, regex `matcher`, timeout, and optional `SandboxConfig`). |
| `checkpoints` | `Some(CheckpointOptions::default())` enables automatic/manual conversation + built-in file-tool snapshot checkpoints (`Session::checkpoint`, `Session::checkpoints`, `Session::rewind(id, RewindMode::{ConversationOnly, FilesOnly, Both})`) persisted across transcript resume. |

Read-only tools (Read, Glob, Grep, AstGrep, Find) never ask for approval.

### Tools in scripts

Scripts of `Eval` call every tool of the agent through the object `tool`. On Linux the tools can also be commands of `Bash`, so that one call loops, pipes and writes files (`Grep --pattern TODO --path src | sort | uniq -c`). A program of the host has to supervise each command; the host's own binary can do it:

```rust,ignore
fn main() {
    let mut args = std::env::args_os();
    let program = args.next().unwrap_or_default();
    // Started by the name of a tool, inside a command.
    if noruma::toolcmd::is_client(&program) {
        std::process::exit(noruma::toolcmd::run_client(&program, args.collect()).into());
    }
    let args: Vec<_> = args.collect();
    if args.first().is_some_and(|arg| arg == "--supervise") {
        let command = std::process::Command::new(&args[1]);
        let hello = std::env::var_os(noruma::toolcmd::ENV_LINK).unwrap_or_default();
        let status = noruma::toolcmd::supervise(command, args[2..].to_vec(), &hello);
        std::process::exit(status.into());
    }
    let this = std::env::current_exe().expect("the path of this program");
    noruma::tool::script::ScriptTools {
        launcher: Some(vec![this.to_string_lossy().into_owned(), "--supervise".into()]),
        ..Default::default()
    }
    .install();
    // … run sessions
}
```

A call from a script passes the same permission checks and hooks as one of the model (a hook finds `noruma::tool::script::ScriptCall` in its context) and shows up as `Event::ScriptToolUse` and `Event::ScriptToolResult`. The right to call ends with the `Bash` or `Eval` call. Name tools that wait for a person or end the run in `ScriptTools::direct_only`.

### Events

`Session::prompt` returns an infallible stream of `noruma::harness::Event`. The variants an interactive client usually renders:

| Variant | Payload |
|---|---|
| `Event::Text(String)` | A streamed chunk of the answer. |
| `Event::ToolUse(ContentBlock)` | `ContentBlock::ToolUse { name, input, .. }`. |
| `Event::ToolResult(ContentBlock)` | `ContentBlock::ToolResult { content, is_error, .. }`. |
| `Event::Result(Box<Terminal>)` | Why the prompt ended (`reason`), `turns`, `usage`, and `err` if it failed. |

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
