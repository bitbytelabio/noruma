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
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use futures::StreamExt as _;
use noruma::agentcore::{Options, Session};
use noruma::auth::store::{PROVIDER_ANTHROPIC, PROVIDER_OPENAI_CODEX};
use noruma::auth::{CHECK_MODEL_CODEX, Pool};
use noruma::harness::HookRunner;
use noruma::harness::event::{KIND_RESULT, KIND_TEXT, KIND_TOOL_RESULT, KIND_TOOL_USE};
use noruma::hook::hook::{PRE_TOOL_USE, Registry, mcp_session_meta};
use noruma::llm::{self, Ctx, FORMAT_ANTHROPIC, FORMAT_OPENAI_CODEX};
use noruma::mcp::mcp::Client;
use noruma::mcp::stdio::{StdioConfig, connect_stdio};
use noruma::permission::{CanUseTool, allowed, denied, mode};
use noruma::tool::edit::{EditEnv, EditSettings};
use noruma::tool::registry::default_tools_with;
use noruma::tool::sys::OsSys;
use noruma::tool::tool::Tool;
use noruma::transcript::transcript::{Store as TranscriptStore, new_store};
use tokio::sync::mpsc::{self, UnboundedReceiver};
use tokio::sync::{Mutex, Notify};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Lines typed on stdin. The REPL and the approval prompt both read from this one
/// queue, so no line is lost in a second buffer.
type Input = Arc<Mutex<UnboundedReceiver<String>>>;

const SYSTEM: &str = "You are mini-agent, a concise coding assistant running in the user's terminal. \
Use the tools to inspect and change files in the working directory. Keep answers short.";

/// An OAuth account family in the pool and how to talk to it.
struct Backend {
    /// Name used by `--<name>` and `/use <name>`.
    name: &'static str,
    /// `provider` column of the pool's accounts.
    account: &'static str,
    format: &'static str,
    default_model: &'static str,
}

const BACKENDS: [Backend; 2] = [
    Backend {
        name: "claude",
        account: PROVIDER_ANTHROPIC,
        format: FORMAT_ANTHROPIC,
        default_model: "claude-sonnet-4-6",
    },
    Backend {
        name: "codex",
        account: PROVIDER_OPENAI_CODEX,
        format: FORMAT_OPENAI_CODEX,
        default_model: CHECK_MODEL_CODEX,
    },
];

/// Everything needed to (re)build a session for any backend.
struct Agent {
    pool: Pool,
    home: String,
    cwd: String,
    yolo: bool,
    input: Input,
    turn_abort: Arc<Notify>,
    turn_cancelled: Arc<AtomicBool>,
    ida: Option<Ida>,
}

/// A running ida-mcp server and what each session needs to use it.
struct Ida {
    /// Owns the server process; the tools call through it.
    client: Client,
    tools: Vec<Tool>,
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
        let client = connect_stdio(
            &Ctx::background(),
            StdioConfig {
                server: "ida".into(),
                command,
                args,
                ..Default::default()
            },
        )
        .await?;
        let tools = client.tools(&Ctx::background()).await?;
        let mut hooks = Registry::new();
        hooks.on(PRE_TOOL_USE, mcp_session_meta("ida", "noruma"));
        Ok(Ida {
            client,
            tools,
            hooks: Arc::new(hooks),
            transcript: new_store(home.join("transcripts")),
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
            (mode::BYPASS, None)
        } else {
            (
                mode::DEFAULT,
                Some(approval_prompt(
                    Arc::clone(&self.input),
                    Arc::clone(&self.turn_abort),
                    Arc::clone(&self.turn_cancelled),
                )),
            )
        };
        let (tools, hooks, transcript) = match &self.ida {
            Some(ida) => {
                let env = EditEnv::new(
                    EditSettings {
                        selector: format!("{}/{model}", backend.name),
                        ..EditSettings::default()
                    },
                    None,
                );
                let mut tools = default_tools_with(Arc::new(OsSys), env);
                tools.extend(ida.tools.iter().cloned());
                (
                    Some(tools),
                    Some(Arc::clone(&ida.hooks)),
                    Some(Arc::clone(&ida.transcript)),
                )
            }
            None => (None, None, None),
        };
        Ok(Session::new(Options {
            provider: Some(provider),
            tools,
            hooks,
            transcript,
            system_prompt: vec![SYSTEM.into()],
            working_dir: self.cwd.clone(),
            permission_mode: permission_mode.into(),
            can_use_tool,
            max_turns: 30,
            // No `models` table here: the backend name picks the edit variant (claude → replace,
            // codex → apply_patch).
            edit: EditSettings {
                selector: format!("{}/{model}", backend.name),
                ..EditSettings::default()
            },
            ..Default::default()
        }))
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
        cwd: std::env::current_dir()?.display().to_string(),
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
        run_turn(
            &mut session,
            &one_shot,
            &agent.turn_abort,
            &agent.turn_cancelled,
        )
        .await;
        session.close_async().await?;
        if let Some(ida) = &agent.ida {
            let _ = ida.client.close();
        }
        return Ok(());
    }

    let mut current = backend.name;
    println!(
        "mini-agent · {current} {model} · {} · /use claude|codex [model] /reset /exit",
        agent.cwd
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
                        let old = mem::replace(&mut session, fresh);
                        close(old).await;
                        current = next.name;
                        model = next_model.to_owned();
                        println!("(now {current} {model}; conversation cleared)");
                    }
                    Err(e) => println!("error: {e}"),
                }
            }
            _ => {
                run_turn(
                    &mut session,
                    input,
                    &agent.turn_abort,
                    &agent.turn_cancelled,
                )
                .await;
            }
        }
    }

    session.close_async().await?;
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

async fn close(mut session: Session) {
    if let Err(e) = session.close_async().await {
        eprintln!("warning: closing previous session: {e}");
    }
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
            return denied("cancelled or stdin closed");
        };
        match answer.trim().to_ascii_lowercase().as_str() {
            "y" | "yes" => allowed(),
            _ => denied("user declined"),
        }
    })
}

/// Runs one prompt and renders its events; Ctrl-C cancels this turn only.
async fn run_turn(
    session: &mut Session,
    input: &str,
    turn_abort: &Arc<Notify>,
    turn_cancelled: &Arc<AtomicBool>,
) {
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

    let mut events = session.prompt(&ctx, input).await;
    while let Some(item) = events.next().await {
        let ev = match item {
            Ok(ev) => ev,
            Err(e) => {
                eprintln!("error: {e}");
                break;
            }
        };
        match ev.kind.as_ref() {
            KIND_TEXT => {
                print!("{}", ev.text);
                let _ = io::stdout().flush();
            }
            KIND_TOOL_USE => {
                if let Some(b) = &ev.tool_use {
                    let args = b.input.as_deref().map_or("", |raw| raw.get());
                    println!("\n● {}({})", b.name, trunc(args, 120));
                }
            }
            KIND_TOOL_RESULT => {
                if let Some(b) = &ev.tool_result {
                    let joined;
                    let body = if b.text.is_empty() {
                        let parts: Vec<&str> = b.content.iter().map(|c| c.text.as_str()).collect();
                        joined = parts.join("\n");
                        joined.as_str()
                    } else {
                        b.text.as_str()
                    };
                    let mut lines = body.lines();
                    let first = trunc(lines.next().unwrap_or(""), 120);
                    let more = lines.count();
                    let tag = if b.is_error { "error: " } else { "" };
                    if more > 0 {
                        println!("  ⎿ {tag}{first} (+{more} lines)");
                    } else {
                        println!("  ⎿ {tag}{first}");
                    }
                }
            }
            KIND_RESULT => {
                if let Some(t) = &ev.terminal {
                    eprintln!(
                        "\n[{} · {} turns · in {} / out {} tokens]",
                        t.reason, t.turns, t.usage.input_tokens, t.usage.output_tokens
                    );
                    if let Some(e) = &t.err {
                        eprintln!("error: {e}");
                    }
                }
            }
            _ => {}
        }
    }
    drop(events);
    turn_cancelled.store(true, Ordering::Release);
    turn_abort.notify_waiters();
    on_ctrl_c.abort();
}

/// Returns at most `max` chars of `s` on one line (newlines shown as `⏎`), with `…` when cut.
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
