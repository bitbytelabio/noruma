//! `mini_agent`: a minimal interactive coding agent ("mini omp") in the terminal.
//!
//! It authenticates with the Claude (`anthropic`) and ChatGPT Codex (`openai-codex`)
//! OAuth accounts stored in `$NORUMA_HOME/auth.db` (default `~/.noruma`), so no API
//! key and no gateway process are needed. Log accounts in first:
//!
//! ```sh
//! cargo run -p noruma-auth-gateway -- login anthropic
//! cargo run -p noruma-auth-gateway -- login openai-codex
//! ```
//!
//! Then run it from the directory the agent should work in:
//!
//! ```sh
//! cargo run -p noruma --example mini_agent                          # REPL
//! cargo run -p noruma --example mini_agent -- "explain Cargo.toml"  # one-shot
//! cargo run -p noruma --example mini_agent -- --codex "explain Cargo.toml"
//! cargo run -p noruma --example mini_agent -- --yolo "fix the typo" # no approval prompts
//! ```
//!
//! `--claude` / `--codex` pick the backend (default: the first one with an account,
//! Claude first); `NORUMA_MODEL` overrides its model. In the REPL, `/use claude|codex
//! [model]` switches backend and starts a new conversation.
//!
//! Read-only tools (Read, Glob, Grep, AstGrep) run freely; Write, Edit, Bash, ... ask for
//! approval unless `--yolo` is given (answer the `[y/N]` prompt with a line). Ctrl-C
//! cancels the running turn; at the prompt, Ctrl-C, Ctrl-D or `/exit` quits.
//!
//! `--ida` adds the IDA Pro tools of [ida-mcp](https://github.com/HexRaysSA/ida-mcp), started as
//! `ida-mcp stdio --agent=noruma`: `$IDA_MCP` if set (e.g. a venv path), else `ida-mcp` on
//! `PATH`, else `uvx ida-mcp` (needs uv). The
//! session then keeps a JSONL transcript in `$NORUMA_HOME/transcripts`, and the
//! [`mcp_session_meta`] hook sends its path with every `mcp__ida__*` call, so the ida-mcp
//! dashboard links its trace to the transcript:
//!
//! ```sh
//! cargo run -p noruma --example mini_agent -- --ida "open /bin/ls in IDA and list 5 functions"
//! ```

use std::io::{self, Write as _};
use std::mem;
use std::path::PathBuf;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use futures::StreamExt as _;
use noruma::agentcore::{McpOptions, McpServer, Options, Session};
use noruma::auth::{AuthProvider, CHECK_MODEL_CODEX, Pool};
use noruma::harness::{Event, HookRunner};
use noruma::hook::{HookEventKind, Registry, mcp_session_meta};
use noruma::llm::{self, ContentBlock, Ctx, ProviderFormat};
use noruma::mcp::{Client, StdioConfig};
use noruma::permission::{CanUseTool, Decision, PermissionMode};
use noruma::tool::edit::EditSettings;
use noruma::transcript::Store as TranscriptStore;
use tokio::sync::mpsc::{self, UnboundedReceiver};
use tokio::sync::{Mutex, Notify};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Lines typed on stdin. The REPL and the approval prompt both read from this one
/// queue, so no line is lost in a second buffer.
type Input = Arc<Mutex<UnboundedReceiver<String>>>;

const SYSTEM: &str = "You are mini-agent, a concise coding assistant running in the user's terminal. \
Use the tools to inspect and change files in the working directory. Keep answers short.";

const USAGE: &str = "\
mini_agent — interactive coding agent powered by noruma

USAGE:
  mini_agent [OPTIONS] [PROMPT...]

OPTIONS:
  --claude        Use the Anthropic (Claude) OAuth backend
  --codex         Use the OpenAI Codex OAuth backend
  --yolo          Bypass approval prompts (PermissionMode::BypassPermissions)
  --ida           Attach ida-mcp stdio tools and record a session transcript
  -h, --help      Print this help message

REPL COMMANDS:
  /use claude|codex [model]   Switch backend/model and start a new conversation
  /reset                      Clear conversation history
  /exit, /quit                Exit mini_agent";

/// An OAuth account family in the pool and how to talk to it.
struct Backend {
    /// Name used by `--<name>` and `/use <name>`.
    name: &'static str,
    /// Provider column of the pool's accounts.
    account: AuthProvider,
    format: ProviderFormat,
    default_model: &'static str,
}

const BACKENDS: [Backend; 2] = [
    Backend {
        name: "claude",
        account: AuthProvider::Anthropic,
        format: ProviderFormat::Anthropic,
        default_model: "claude-sonnet-4-6",
    },
    Backend {
        name: "codex",
        account: AuthProvider::OpenAiCodex,
        format: ProviderFormat::OpenAiCodex,
        default_model: CHECK_MODEL_CODEX,
    },
];

/// Everything needed to (re)build a session for any backend.
struct Agent {
    pool: Pool,
    home: String,
    cwd: PathBuf,
    yolo: bool,
    input: Input,
    turn_abort: Arc<Notify>,
    turn_cancelled: Arc<AtomicBool>,
    ida: Option<Ida>,
}

/// A running ida-mcp server and what each session needs to use it.
struct Ida {
    /// Owns the server process; sessions borrow it through [`Options::mcp`].
    client: Client,
    hooks: Arc<dyn HookRunner>,
    transcript: Arc<TranscriptStore>,
}

impl Drop for Ida {
    fn drop(&mut self) {
        let _ = self.client.close();
    }
}

impl Ida {
    async fn start(home: &std::path::Path) -> Result<Ida, BoxError> {
        // `IDA_MCP`, else `ida-mcp` on PATH, else `uvx ida-mcp` (the PyPI release).
        let (command, mut args) = match std::env::var("IDA_MCP") {
            Ok(cmd) => (cmd, vec![]),
            Err(_) if on_path("ida-mcp") => ("ida-mcp".to_owned(), vec![]),
            Err(_) => ("uvx".to_owned(), vec!["ida-mcp".to_owned()]),
        };
        args.extend(["stdio".to_owned(), "--agent=noruma".to_owned()]);
        let client = Client::connect_stdio(
            &Ctx::background(),
            StdioConfig {
                server: "ida".into(),
                command,
                args,
                ..Default::default()
            },
        )
        .await?;
        let mut hooks = Registry::new();
        hooks.on(HookEventKind::PreToolUse, mcp_session_meta("ida", "noruma"));
        Ok(Ida {
            client,
            hooks: Arc::new(hooks),
            transcript: Arc::new(TranscriptStore::open(home.join("transcripts"))),
        })
    }
}

impl Agent {
    /// Fails with a login hint when the pool has no account for `backend`.
    async fn session(&self, backend: &Backend, model: &str) -> Result<Session, BoxError> {
        if self.pool.accounts(Some(backend.account)).await?.is_empty() {
            return Err(format!(
                "no {} account in {}; run: cargo run -p noruma-auth-gateway -- login {}",
                backend.account, self.home, backend.account
            )
            .into());
        }
        // The pool is the provider's credential resolver: it picks, refreshes and
        // rotates accounts on every request.
        let provider = self.pool.provider(backend.format, model)?;
        let (permission_mode, can_use_tool) = if self.yolo {
            (PermissionMode::BypassPermissions, None)
        } else {
            (
                PermissionMode::Default,
                Some(approval_prompt(
                    Arc::clone(&self.input),
                    Arc::clone(&self.turn_abort),
                    Arc::clone(&self.turn_cancelled),
                )),
            )
        };
        let (mcp, hooks, transcript) = match &self.ida {
            Some(ida) => (
                Some(McpOptions {
                    servers: vec![McpServer::Client(ida.client.clone())],
                    ..Default::default()
                }),
                Some(Arc::clone(&ida.hooks)),
                Some(Arc::clone(&ida.transcript)),
            ),
            None => (None, None, None),
        };
        let mut session = Session::new(Options {
            provider: Some(provider),
            mcp,
            hooks,
            transcript,
            system_prompt: vec![SYSTEM.into()],
            working_dir: Some(self.cwd.clone()),
            permission_mode,
            can_use_tool,
            max_turns: Some(30),
            // No `models` table here: the backend name picks the edit variant (claude → replace,
            // codex → apply_patch).
            edit: EditSettings {
                selector: format!("{}/{model}", backend.name),
                ..EditSettings::default()
            },
            ..Default::default()
        });
        session.connect_mcp(&Ctx::background()).await?;
        Ok(session)
    }
}

#[tokio::main]
async fn main() -> Result<(), BoxError> {
    let mut yolo = false;
    let mut ida = false;
    let mut chosen = None;
    let mut words = Vec::new();
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--yolo" => yolo = true,
            "--ida" => ida = true,
            "--claude" => chosen = Some(&BACKENDS[0]),
            "--codex" => chosen = Some(&BACKENDS[1]),
            _ => words.push(arg),
        }
    }
    let one_shot = words.join(" ");

    let home = llm::noruma_home();
    let agent = Agent {
        pool: Pool::open(&home).await?,
        home: home.display().to_string(),
        cwd: std::env::current_dir()?,
        yolo,
        input: read_stdin_lines(),
        turn_abort: Arc::new(Notify::new()),
        turn_cancelled: Arc::new(AtomicBool::new(false)),
        ida: if ida {
            Some(Ida::start(&home).await?)
        } else {
            None
        },
    };
    let backend = match chosen {
        Some(b) => b,
        None => first_logged_in(&agent).await?,
    };
    let mut model =
        std::env::var("NORUMA_MODEL").unwrap_or_else(|_| backend.default_model.to_owned());
    let mut session = agent.session(backend, &model).await?;

    if !one_shot.is_empty() {
        let result = run_turn(
            &mut session,
            &one_shot,
            &agent.turn_abort,
            &agent.turn_cancelled,
        )
        .await;
        session.close_async().await;
        if let Some(ida) = &agent.ida {
            let _ = ida.client.close();
        }
        return result;
    }

    let mut current = backend.name;
    println!(
        "mini-agent · {current} {model} · {} · /use claude|codex [model] /reset /exit",
        agent.cwd.display()
    );
    loop {
        print!("\n{current}> ");
        io::stdout().flush()?;
        // Ctrl-C while idle quits; during a turn `run_turn` handles it instead.
        let next = tokio::select! {
            line = async { agent.input.lock().await.recv().await } => line,
            _ = tokio::signal::ctrl_c() => None,
        };
        let Some(line) = next else {
            break;
        };
        let input = line.trim();
        match input {
            "" => {}
            "/exit" | "/quit" => break,
            "/reset" => {
                session.reset();
                println!("(conversation cleared)");
            }
            _ if input.starts_with("/use") => {
                let mut args = input.split_whitespace().skip(1);
                let Some(next) = args
                    .next()
                    .and_then(|n| BACKENDS.iter().find(|b| b.name == n))
                else {
                    println!("usage: /use claude|codex [model]");
                    continue;
                };
                let next_model = args.next().unwrap_or(next.default_model);
                match agent.session(next, next_model).await {
                    Ok(fresh) => {
                        let mut old = mem::replace(&mut session, fresh);
                        old.close_async().await;
                        current = next.name;
                        model = next_model.to_owned();
                        println!("(now {current} {model}; conversation cleared)");
                    }
                    Err(e) => println!("error: {e}"),
                }
            }
            _ => {
                if let Err(e) = run_turn(
                    &mut session,
                    input,
                    &agent.turn_abort,
                    &agent.turn_cancelled,
                )
                .await
                {
                    eprintln!("error: {e}");
                }
            }
        }
    }

    session.close_async().await;
    if let Some(ida) = &agent.ida {
        let _ = ida.client.close();
    }
    Ok(())
}

/// Picks the first backend in [`BACKENDS`] order that has a logged-in account.
async fn first_logged_in(agent: &Agent) -> Result<&'static Backend, BoxError> {
    for backend in &BACKENDS {
        if !agent.pool.accounts(Some(backend.account)).await?.is_empty() {
            return Ok(backend);
        }
    }
    Err(format!(
        "no OAuth account in {}; run: cargo run -p noruma-auth-gateway -- login anthropic \
         (or: login openai-codex)",
        agent.home
    )
    .into())
}

/// Feeds stdin lines into an [`Input`] queue from a background thread.
fn read_stdin_lines() -> Input {
    let (tx, rx) = mpsc::unbounded_channel();
    // Blocking reads live on their own thread; it ends at EOF or when the queue is dropped.
    thread::spawn(move || {
        for line in io::stdin().lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    Arc::new(Mutex::new(rx))
}

/// Asks on the terminal before a non-read-only tool runs.
fn approval_prompt(
    lines: Input,
    turn_abort: Arc<Notify>,
    turn_cancelled: Arc<AtomicBool>,
) -> CanUseTool {
    // The harness calls this inside `spawn_blocking`. Wait asynchronously on both stdin and the
    // turn abort signal so Ctrl-C immediately releases `lines` instead of deadlocking the REPL.
    Arc::new(move |name, input, _ctx| {
        eprint!("\n? allow {name} {}? [y/N] ", trunc(input.get(), 200));
        let _ = io::stderr().flush();
        let answer = tokio::runtime::Handle::current().block_on(async {
            let mut cancelled = pin!(turn_abort.notified());
            cancelled.as_mut().enable();
            if turn_cancelled.load(Ordering::Acquire) {
                return None;
            }
            tokio::select! {
                biased;
                () = &mut cancelled => None,
                line = async {
                    let mut rx = lines.lock().await;
                    rx.recv().await
                } => line,
            }
        });
        let Some(answer) = answer else {
            return Decision::deny("cancelled or stdin closed");
        };
        match answer.trim().to_ascii_lowercase().as_str() {
            "y" | "yes" => Decision::allow(),
            _ => Decision::deny("user declined"),
        }
    })
}

/// Runs one prompt and renders its events; Ctrl-C cancels this turn only.
async fn run_turn(
    session: &mut Session,
    input: &str,
    turn_abort: &Arc<Notify>,
    turn_cancelled: &Arc<AtomicBool>,
) -> Result<(), BoxError> {
    turn_cancelled.store(false, Ordering::Release);
    let (ctx, cancel) = Ctx::background().with_cancel();
    let abort_sig = Arc::clone(turn_abort);
    let cancel_flag = Arc::clone(turn_cancelled);
    let on_ctrl_c = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel_flag.store(true, Ordering::Release);
            abort_sig.notify_waiters();
            cancel.cancel();
        }
    });

    let mut result = Ok(());
    let mut events = session.prompt(&ctx, input).await;
    while let Some(ev) = events.next().await {
        match ev {
            Event::Text(text) => {
                print!("{text}");
                let _ = io::stdout().flush();
            }
            Event::ToolUse(ContentBlock::ToolUse { name, input, .. }) => {
                let args = input.as_deref().map_or("", |raw| raw.get());
                println!("\n● {name}({})", trunc(args, 120));
            }
            Event::ToolResult(ContentBlock::ToolResult {
                content, is_error, ..
            }) => {
                let body = content
                    .iter()
                    .filter_map(ContentBlock::as_text)
                    .collect::<Vec<_>>()
                    .join("\n");
                let mut lines = body.lines();
                let first = trunc(lines.next().unwrap_or(""), 120);
                let more = lines.count();
                let tag = if is_error { "error: " } else { "" };
                if more > 0 {
                    println!("  ⎿ {tag}{first} (+{more} lines)");
                } else {
                    println!("  ⎿ {tag}{first}");
                }
            }
            Event::Result(t) => {
                eprintln!(
                    "\n[{} · {} turns · in {} / out {} tokens]",
                    t.reason, t.turns, t.usage.input_tokens, t.usage.output_tokens
                );
                if let Some(e) = &t.err {
                    result = Err(e.to_string().into());
                }
            }
            _ => {}
        }
    }
    drop(events);
    turn_cancelled.store(true, Ordering::Release);
    turn_abort.notify_waiters();
    on_ctrl_c.abort();
    result
}

/// Returns at most `max` chars of `s` on one line (newlines shown as `⏎`), with `…` when cut.
#[cfg(test)]
#[tokio::test]
async fn turn_propagates_model_error_then_accepts_next_prompt() {
    let first = AtomicBool::new(true);
    let mut s = Session::new(Options {
        tools: Some(vec![]),
        deps: noruma::harness::QueryDeps {
            call_model: Some(Arc::new(move |_, _| {
                let item = if first.swap(false, Ordering::SeqCst) {
                    Err(llm::LlmError::message("provider failed"))
                } else {
                    Ok(llm::types::StreamEvent::TextDelta("recovered".into()))
                };
                futures::stream::iter([item]).boxed()
            })),
            ..Default::default()
        },
        ..Default::default()
    });
    let notify = Arc::new(Notify::new());
    let cancel = Arc::new(AtomicBool::new(false));
    let failed = run_turn(&mut s, "first", &notify, &cancel).await;
    assert!(
        failed
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("provider failed")
    );
    assert_eq!(
        std::process::Termination::report(failed),
        std::process::ExitCode::FAILURE
    );
    run_turn(&mut s, "retry", &notify, &cancel).await.unwrap();
    s.close_async().await;
}

fn trunc(s: &str, max: usize) -> String {
    let mut out: String = s.chars().take(max).collect();
    if s.chars().nth(max).is_some() {
        out.push('…');
    }
    out.replace('\n', "⏎")
}

/// Whether `name` is an executable file in a `PATH` directory.
fn on_path(name: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(name).is_file()))
}
