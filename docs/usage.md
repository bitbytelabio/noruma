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
| `enable_interactive_shell` | Registers the PTY shell tools (`shell_open`, `shell_send`, `shell_read`, `shell_close`, `shell_list`); requires background tasks. |
| `cache_retention` | Per-session Anthropic prompt-cache retention (`CacheRetention::None`, `Short` 5m, `Long` 1h) covering system, tools, and recent message blocks. |
| `hooks` | Lifecycle hooks (`noruma::hook::Registry`), supporting both Rust closures (`on`) and Claude Code-compatible shell command hooks (`on_command` with JSON stdin/stdout, exit 0/2, regex `matcher`, timeout, and optional `SandboxConfig`). |
| `sandbox` | `Some(SandboxConfig { .. })` confines the session, see [below](#confining-a-session). |
| `web_fetch_allowed_hosts` | Hosts `WebFetch` may fetch, subdomains included, in the first URL and in redirects. `None` = any host. |
| `checkpoints` | `Some(CheckpointOptions::default())` enables automatic/manual conversation + built-in file-tool snapshot checkpoints (`Session::checkpoint`, `Session::checkpoints`, `Session::rewind(id, RewindMode::{ConversationOnly, FilesOnly, Both})`) persisted across transcript resume. |

Read-only tools (Read, Glob, Grep, AstGrep, Find) never ask for approval.

### Confining a session

`Options.sandbox` gives a session one view of the file system. The shell gets it from the OS (`bwrap`, else Landlock on Linux; Seatbelt on macOS), and Read, Write, the edit tools, Glob, Grep, AstGrep, AstEdit and Find check the same view in the host process, after following every symlink. A path is hidden, readable or writable; the rule for the deepest path wins, so a part of a hidden tree can be shown again:

```rust,no_run
use noruma::agentcore::{NetworkPolicy, Options, PathRule, SandboxConfig};

let sandbox = SandboxConfig {
    network: NetworkPolicy::Deny,
    path_rules: vec![
        PathRule::hidden("~/project/data"),
        PathRule::read("~/project/data/public"),   // shown again, read-only
        PathRule::write("~/project/data/public/out"),
        PathRule::read("~/project/reports"),       // inside the working directory, but read-only
        PathRule::hidden("/run"),                  // D-Bus and container sockets
    ],
    // Everything else in the host's environment (API keys!) is dropped for commands.
    keep_env: Some(vec!["PATH".into(), "HOME".into(), "LANG".into()]),
    ..SandboxConfig::workspace_write()
};
let options = Options {
    working_dir: Some("/home/me/project".into()),
    sandbox: Some(sandbox),
    ..Options::default()
};
```

The working directory, `writable_paths` and the temp directory are writable unless they lie in a hidden place. A refusal does not tell whether the path exists. `.ignore`, `.gitignore` and `.git/info/exclude` count for Glob, Grep and the like only when the session sees them and they are no links; the global excludes of the user are not read. Long outputs go to `Options.tool_output_dir`, which should be a directory the session cannot write to (`PathRule::read`). `SandboxConfig::view` returns the resolved view for a host that wants to check a path itself. With `private_processes` (Linux, `bwrap`) a command sees no other process and nothing it starts outlives it. Eval and Debug start processes the sandbox does not reach and refuse to run without a `launcher` that confines them; Browser and MCP servers are not covered. The [module docs](../crates/noruma-tool/src/sandbox/mod.rs) list where the OS backends differ.

### Events

`Session::prompt` returns an infallible stream of `noruma::harness::Event`. The variants an interactive client usually renders:

| Variant | Payload |
|---|---|
| `Event::Text(String)` | A streamed chunk of the answer. |
| `Event::ToolUse(ContentBlock)` | `ContentBlock::ToolUse { name, input, .. }`. |
| `Event::ToolResult(ContentBlock)` | `ContentBlock::ToolResult { content, is_error, .. }`. |
| `Event::Result(Box<Terminal>)` | Why the prompt ended (`reason`), `turns`, `usage`, and `err` if it failed. |

The session keeps the conversation between prompts; `session.reset()` clears it, and `session.usage()` returns the cumulative token usage.

## 4. A debate of two sessions

`noruma::agentcore::debate::Debate` lets an author and a critic work against each other. Each side has its own `Options` (model, tools, sandbox, transcript) and token budget; the host gives them the word in turn, and every turn ends with a value of the JSON Schema the host asked for:

```rust,no_run
use noruma::agentcore::Options;
use noruma::agentcore::debate::{Debate, DebateError, DebateOptions, Side};
use noruma::llm::Ctx;
use serde_json::json;

# async fn demo(author: Options, critic: Options) -> Result<(), DebateError> {
let ctx = Ctx::background();
let mut debate = Debate::open(author, critic, DebateOptions::default()).await?;
let plan = json!({"type": "object", "required": ["plan"], "properties": {"plan": {"type": "string"}}});
// Your own rules about a value; what they refuse goes back to the side with the reason.
let filled = |v: &serde_json::Value| match v["plan"].as_str() {
    Some("") => Err("the plan is empty".to_owned()),
    _ => Ok(()),
};
let first = debate.turn(&ctx, Side::Author, "plan", "Plan the change.", &plan, &filled).await?;
// Run your own checks here and tell the critic what they say.
let verdict = json!({"type": "object", "required": ["agree"], "properties": {"agree": {"type": "boolean"}}});
let message = format!("The tests pass. Refute this plan: {}", first.value);
let last = debate.turn(&ctx, Side::Critic, "verdict", &message, &verdict, &|_| Ok(())).await?;
debate.close().await;
# let _ = last;
# Ok(()) }
```

- **Errors.** A side that fails, spends its budget, reports a blocker, stays silent or never hands over a usable value ends the debate with a `DebateError`. There is no agreement by default. After a spent budget, `Debate::set_budget` with a higher one lets it go on.
- **After a crash.** With `transcript` and `session_id` set on both sides, open the debate again and run the same calls: turns are found by their key, answered ones return at once (`Turn::replayed`), the open one goes on where it stopped, and a value the schema or your check refuses is asked for again.
- **Events.** `DebateOptions.events` is one channel for both sides; each event carries its side and turn.

The [`debate`](../crates/noruma/examples/debate.rs) example runs Claude against ChatGPT: `cargo run -p noruma --example debate -- "your question"`.

## 5. The `mini_agent` example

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
