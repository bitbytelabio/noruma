//! The Bash tool, its catastrophic-command safety floor, and foreground/background execution.

use std::fmt::Write as _;
use std::process::Stdio;
use std::sync::{Arc, LazyLock, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use noruma_llm::context::Ctx;
use noruma_permission::pipeline::{Context as PermissionContext, Decision};
use regex::RegexSet;
use serde::Deserialize;
use serde_json::value::RawValue;
use tokio::sync::oneshot;

use crate::edit::apply_patch;
use crate::edit::{EditEnv, EditSettings};
use crate::error::Result;
use crate::helpers::capture;
use crate::input::{decode, decode_lenient};
use crate::process::{self, Leader};
use crate::sandbox::{self, PreparedSandbox, SandboxMode};
use crate::schema::{Value, any_strings, map, prop, s};
use crate::script::calls::Clock;
use crate::script::link::{Offer, Pipes, Served};
use crate::sys::{OsSys, Sys};
use crate::task::{
    KIND_BASH, MAX_TASK_OUTPUT_BYTES, Manager, OVERFLOW_NOTE, OVERSIZE_NOTE, SpawnSpec,
    TASK_FAILED, Task, background_tasks_disabled_with, format_duration, lock, shell_command, short,
};
use crate::tool::{
    PermissionsFn, Spec, Tool, ToolContext, ToolResult, build, error_result, run_fn, text,
};

static CATASTROPHIC_BASH: LazyLock<RegexSet> = LazyLock::new(|| {
    RegexSet::new([
        r"\brm\s+(-[a-zA-Z]*\s+)*-[a-zA-Z]*[rf][a-zA-Z]*\s+(-[a-zA-Z]+\s+)*/(\s|$)",
        r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;",
        r"\bmkfs\.\w+\s+/dev/",
        r"\bdd\b[^\n]*\bof=/dev/(sd|nvme|hd)",
    ])
    .expect("fixed safety-floor patterns compile")
});

const DISALLOWED_AUTO_BACKGROUND: [&str; 1] = ["sleep"];

/// Runs a shell command with a timeout, optionally in the background.
#[must_use]
pub fn bash_tool() -> Tool {
    bash_tool_with(Arc::new(OsSys), EditEnv::new(EditSettings::default(), None))
}

/// [`bash_tool`] with the in-process `apply_patch` short-circuit disabled, so every command
/// executes exclusively through the shell (and any privilege-drop shim installed for it).
#[must_use]
pub fn bash_tool_without_apply_patch() -> Tool {
    bash_tool_opts(
        Arc::new(OsSys),
        EditEnv::new(EditSettings::default(), None),
        false,
    )
}

/// [`bash_tool`] reading environment and PATH from `sys`; `apply_patch` invocations are applied
/// in-process through `env` instead of running a shell.
#[must_use]
pub fn bash_tool_with(sys: Arc<dyn Sys>, env: Arc<EditEnv>) -> Tool {
    bash_tool_opts(sys, env, true)
}

fn bash_tool_opts(sys: Arc<dyn Sys>, env: Arc<EditEnv>, allow_apply_patch: bool) -> Tool {
    let mut props = map([
        ("command", prop("string", "The shell command to execute.")),
        (
            "timeout_ms",
            prop("integer", "Timeout in ms (default 120000, max 600000)."),
        ),
    ]);
    let mut desc = "Executes a shell command in the working directory and returns combined stdout and stderr. Use for running tests, builds, package managers, and git. Prefer the dedicated file tools for file work.".to_owned();
    let prompt = "The command runs through the shell, so you are not limited to one command: chain steps with && or ;, use pipes, and pass multi-line scripts or heredocs. Where your tools are commands, loop over them and pipe their answers here rather than write HTTP code. For parsing or computation beyond a simple one-liner, prefer a short script (Python, Node, shell, etc.), run from a heredoc or a file, to forcing everything into a single command. A timeout (default 120s, max 600s) applies. Avoid commands needing interactive input.";
    if !background_tasks_disabled_with(sys.as_ref()) {
        props.insert(
            "run_in_background".into(),
            prop(
                "boolean",
                "Run in the background and return immediately; read its output later with TaskOutput or Read, and you are notified when it completes. A foreground command that exceeds its timeout is also moved to the background automatically.",
            ),
        );
        desc.push_str(" Set run_in_background to return immediately and read the output later.");
    }
    build(Spec {
        name: "Bash".into(),
        description: desc,
        prompt: prompt.into(),
        schema: Some(map([
            ("type", s("object")),
            ("properties", Value::Object(props)),
            ("required", any_strings(&["command"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: Some(bash_permissions()),
        run: run_fn(move |ctx, input, tc| {
            let sys = Arc::clone(&sys);
            let env = Arc::clone(&env);
            Box::pin(async move {
                run_bash(sys.as_ref(), &env, allow_apply_patch, ctx, input, tc).await
            })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct CommandIn {
    command: String,
}

pub(crate) fn check_catastrophic(command: &str) -> Option<&'static str> {
    if CATASTROPHIC_BASH.is_match(command) {
        Some("denied: command appears irreversibly destructive and is blocked by the safety floor")
    } else {
        None
    }
}

pub(crate) fn bash_permissions() -> PermissionsFn {
    Arc::new(
        |_: &Ctx, input: &RawValue, _: &PermissionContext| -> Decision {
            let r#in: CommandIn = decode_lenient(input);
            if let Some(msg) = check_catastrophic(&r#in.command) {
                return Decision::deny(msg);
            }
            Decision::ask(format!("run shell command: {}", r#in.command))
        },
    )
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct BashIn {
    command: String,
    timeout_ms: i64,
    run_in_background: bool,
}

async fn run_bash(
    sys: &dyn Sys,
    env: &EditEnv,
    allow_apply_patch: bool,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    let r#in: BashIn = decode(input)?;
    if r#in.command.trim().is_empty() {
        return Ok(error_result("Error: command is required"));
    }
    if allow_apply_patch
        && apply_patch::is_bash_apply_patch(&r#in.command)
        && let Some(patch) = apply_patch::extract_from_bash(&r#in.command)
    {
        if tc
            .and_then(|tc| tc.sandbox.as_ref())
            .is_some_and(|s| s.mode == SandboxMode::ReadOnly)
        {
            return Ok(error_result(
                "Error: apply_patch is blocked by read_only sandbox",
            ));
        }
        return Ok(apply_patch::run_patch(env, ctx, tc, &patch).await);
    }
    let timeout = if r#in.timeout_ms > 0 {
        Duration::from_millis(u64::try_from(r#in.timeout_ms).unwrap_or(600_000))
            .min(Duration::from_secs(600))
    } else {
        Duration::from_secs(120)
    };
    if let Some(tc) = tc
        && tc.tasks.is_some()
        && !background_tasks_disabled_with(sys)
    {
        return Ok(run_bash_managed(ctx, tc, &r#in.command, timeout, r#in.run_in_background).await);
    }
    Ok(run_bash_sync(sys, ctx, tc, &r#in.command, timeout, MAX_TASK_OUTPUT_BYTES).await)
}

async fn run_bash_managed(
    ctx: &Ctx,
    tc: &ToolContext,
    command: &str,
    timeout: Duration,
    explicit_bg: bool,
) -> ToolResult {
    let Some(tasks) = tc.tasks.as_ref() else {
        return error_result("Error: background tasks are not enabled");
    };
    let spec = SpawnSpec {
        command: command.to_owned(),
        kind: KIND_BASH.to_owned(),
        working_dir: tc.working_dir.clone(),
        description: short(command),
        env: tc.env.clone(),
        sandbox: tc.sandbox.clone(),
    };
    if explicit_bg {
        let t = match tasks.spawn(&spec) {
            Ok(t) => t,
            Err(e) => {
                return error_result(format!("Error: failed to start background command: {e}"));
            }
        };
        tasks.background(&t.id);
        return text(format!(
            "Running in background as {}. Output file: {}\nUse TaskOutput{{task_id:{:?}}} or Read to read its output; you are notified when it completes.",
            t.id, t.output_path, t.id
        ));
    }
    let offer = Offer::of(tc);
    let clock = Arc::new(Clock::new(timeout));
    let (t, pipes) = match tasks.spawn_offering(&spec, offer.as_ref()) {
        Ok(started) => started,
        Err(e) => return error_result(format!("Error: {e}")),
    };
    let link = match offer.zip(pipes) {
        Some((offer, pipes)) => match offer.serve(ctx, &clock, pipes) {
            Ok(link) => Some(link),
            Err(e) => {
                tasks.kill(&t.id);
                tasks.forget(&t.id);
                return error_result(format!("Error: serve the tools of the command: {e}"));
            }
        },
        None => None,
    };
    let end = wait(ctx, &clock, t.done()).await;
    if end == Waited::Canceled {
        tasks.kill(&t.id);
        t.done().await;
    }
    // Before anything is said of the command: what it does from here on it does without tools.
    let served = match link {
        Some(link) => link.close().await,
        None => Served::default(),
    };
    let mut result = report(ctx, tc, tasks, &t, command, timeout, end, served.calls > 0).await;
    result.extra = served.extra;
    result
}

/// How the wait for a command ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Waited {
    Done,
    TimedOut,
    Canceled,
}

/// Waits until `done` or until the time of `clock` is up.
async fn wait(ctx: &Ctx, clock: &Clock, done: impl Future<Output = ()>) -> Waited {
    tokio::pin!(done);
    loop {
        let deadline = clock.deadline();
        tokio::select! {
            () = &mut done => return Waited::Done,
            () = tokio::time::sleep_until(deadline) => {
                if clock.deadline() <= deadline {
                    return Waited::TimedOut;
                }
            }
            () = clock.moved.notified() => {}
            () = ctx.done() => return Waited::Canceled,
        }
    }
}

/// The result of a command that ended, or that is left to the background or killed now.
#[expect(clippy::too_many_arguments, reason = "the parts of one command")]
async fn report(
    ctx: &Ctx,
    tc: &ToolContext,
    tasks: &Manager,
    t: &Task,
    command: &str,
    timeout: Duration,
    end: Waited,
    has_called: bool,
) -> ToolResult {
    // The record goes with its output file, so everything the model gets is taken before that.
    let captured = |id: &str| tasks.captured_output(tc, id).unwrap_or_default();
    if end == Waited::Canceled {
        let out = captured(&t.id);
        tasks.forget(&t.id);
        let e = ctx.err().map_or_else(String::new, |e| e.to_string());
        return error_result(if out.trim().is_empty() {
            format!("Error: {e}")
        } else {
            format!("{out}\n\n[command canceled: {e}]")
        });
    }
    if end == Waited::Done {
        let info = tasks.get(&t.id);
        let oversize = tasks.oversize(&t.id);
        let mut out = captured(&t.id);
        tasks.forget(&t.id);
        if info.as_ref().is_some_and(|i| i.status == TASK_FAILED) {
            if out.trim().is_empty() {
                out = "(no output)".to_owned();
            }
            if oversize {
                let _ = write!(out, "\n\n{OVERSIZE_NOTE}");
            } else {
                let code = info.map_or(0, |i| i.exit_code);
                let _ = write!(out, "\n\n[exit code {code}]");
            }
            return error_result(out);
        }
        if out.trim().is_empty() {
            out = "(command produced no output)".to_owned();
        }
        return text(out);
    }
    let timeout_str = format_duration(timeout);
    if auto_background_allowed(command) {
        tasks.background(&t.id);
        let without = if has_called {
            " The tool commands in it fail from now on."
        } else {
            ""
        };
        return text(format!(
            "Command still running after {timeout_str}; moved to background as {}.{without} Output file: {}\nUse TaskOutput{{task_id:{:?}}} to read its output; you are notified when it completes.",
            t.id, t.output_path, t.id
        ));
    }
    tasks.kill(&t.id);
    t.done().await;
    let mut msg = captured(&t.id);
    tasks.forget(&t.id);
    let _ = write!(msg, "\n\n[command timed out after {timeout_str}]");
    error_result(msg)
}

enum SyncEnd {
    Ok,
    Exit(i64),
    Failed(String),
}

async fn run_bash_sync(
    sys: &dyn Sys,
    ctx: &Ctx,
    tc: Option<&ToolContext>,
    command: &str,
    timeout: Duration,
    output_limit: usize,
) -> ToolResult {
    let (dir, env, sb) = match tc {
        Some(tc) => (
            tc.working_dir.as_deref(),
            tc.env.as_slice(),
            tc.sandbox.as_ref(),
        ),
        None => (None, &[][..], None),
    };
    let shell = |line: &str| shell_command(sys, line, dir, env, true);
    let offer = tc.and_then(Offer::of);
    let cmd = match &offer {
        Some(offer) => offer.supervised(command, shell),
        None => shell(command),
    };
    let prepared = match sandbox::wrap_command(sys, cmd, sb, dir, false) {
        Ok(p) => p,
        Err(e) => return error_result(format!("Error: {e}")),
    };
    let ran = run_combined(sys, &prepared, ctx, timeout, offer, output_limit).await;
    let buf_text = String::from_utf8_lossy(&ran.output);
    let mut result = report_sync(ctx, capture(tc, &buf_text), timeout, ran.end, ran.waited);
    result.extra = ran.served.extra;
    result
}

fn report_sync(
    ctx: &Ctx,
    mut out: String,
    timeout: Duration,
    end: SyncEnd,
    waited: Waited,
) -> ToolResult {
    match waited {
        Waited::Done => {}
        Waited::TimedOut => {
            let _ = write!(
                out,
                "\n\n[command timed out after {}]",
                format_duration(timeout)
            );
            return error_result(out);
        }
        Waited::Canceled => {
            let e = ctx.err().map_or_else(String::new, |e| e.to_string());
            let _ = write!(out, "\n\n[command canceled: {e}]");
            return error_result(out);
        }
    }
    match end {
        SyncEnd::Exit(code) => {
            if out.is_empty() {
                out = "(no output)".to_owned();
            }
            let _ = write!(out, "\n\n[exit code {code}]");
            error_result(out)
        }
        SyncEnd::Failed(e) => {
            let _ = write!(out, "\n\n[failed to run: {e}]");
            error_result(out)
        }
        SyncEnd::Ok => {
            if out.trim().is_empty() {
                out = "(command produced no output)".to_owned();
            }
            text(out)
        }
    }
}

/// Output of a command that runs without a task manager, up to [`MAX_TASK_OUTPUT_BYTES`].
struct Collected {
    buf: Vec<u8>,
    /// It is full, or the result was taken: whatever is still written goes nowhere.
    closed: bool,
}

/// Kills the command when the call is dropped before it ended.
struct KillOnDrop(Option<Arc<Leader>>);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        if let Some(l) = &self.0 {
            l.kill();
        }
    }
}

/// A command that ran without a task manager.
struct Ran {
    end: SyncEnd,
    waited: Waited,
    output: Vec<u8>,
    served: Served,
}

async fn run_combined(
    sys: &dyn Sys,
    prepared: &PreparedSandbox,
    ctx: &Ctx,
    timeout: Duration,
    offer: Option<Offer>,
    output_limit: usize,
) -> Ran {
    let failed = |e: String| Ran {
        end: SyncEnd::Failed(e),
        waited: Waited::Done,
        output: Vec::new(),
        served: Served::default(),
    };
    if let Some(e) = ctx.err() {
        return Ran {
            waited: Waited::Canceled,
            ..failed(e.to_string())
        };
    }
    let mut c = match prepared.prepare(sys) {
        Ok(c) => c,
        Err(e) => return failed(e),
    };
    let io_failed = |e: std::io::Error| failed(prepared.cmd.spawn_error(&e));
    let ((pipe, w), (exited_rx, exited_tx)) =
        match process::output_pipe().and_then(|p| Ok((p, std::io::pipe()?))) {
            Ok(p) => p,
            Err(e) => return io_failed(e),
        };
    let connected = if offer.is_some() {
        Pipes::connect(&mut c, w).map(Some)
    } else {
        w.try_clone().map(|w1| {
            c.stdin(Stdio::null()).stdout(w1).stderr(w);
            None
        })
    };
    let pipes = match connected {
        Ok(pipes) => pipes,
        Err(e) => return io_failed(e),
    };
    let collected = Arc::new(Mutex::new(Collected {
        buf: prepared.warning.clone().unwrap_or_default().into_bytes(),
        closed: false,
    }));
    // The reader of the output comes first: once the command runs nothing may fail any more.
    let (leader_tx, leader_rx) = mpsc::channel::<Arc<Leader>>();
    let (status_tx, status_rx) = oneshot::channel();
    let reader = {
        let collected = Arc::clone(&collected);
        let save = move |p: &[u8]| {
            let mut c = lock(&collected);
            if c.closed {
                return;
            }
            let room = output_limit.saturating_sub(c.buf.len());
            c.buf.extend_from_slice(&p[..p.len().min(room)]);
            if p.len() > room {
                c.buf.extend_from_slice(OVERFLOW_NOTE.as_bytes());
                c.closed = true;
            }
        };
        thread::Builder::new().spawn(move || {
            let Ok(leader) = leader_rx.recv() else {
                return;
            };
            process::pump_output(pipe, &exited_rx, save, || {
                let _ = status_tx.send(leader.reap());
            });
        })
    };
    let clock = Arc::new(Clock::new(timeout));
    let link = match offer.zip(pipes) {
        Some((offer, pipes)) => match offer.serve(ctx, &clock, pipes) {
            Ok(link) => Some(link),
            Err(e) => return io_failed(e),
        },
        None => None,
    };
    let leader =
        match reader.and_then(|_| Leader::start(c, prepared.cmd.setsid, move || drop(exited_tx))) {
            Ok(l) => l,
            Err(e) => return io_failed(e),
        };
    let _ = leader_tx.send(Arc::clone(&leader));
    let mut guard = KillOnDrop(Some(leader));
    let mut status = None;
    let ended = async { status_rx.await.ok() };
    tokio::pin!(ended);
    let waited = wait(ctx, &clock, async { status = (&mut ended).await }).await;
    if waited == Waited::Done {
        // What it left running (`server &`) is meant to outlive it.
        guard.0 = None;
    }
    drop(guard);
    let served = match link {
        Some(link) => link.close().await,
        None => Served::default(),
    };
    if waited != Waited::Done {
        status = tokio::time::timeout(Duration::from_millis(500), ended)
            .await
            .ok()
            .flatten();
    }
    let output = {
        let mut c = lock(&collected);
        c.closed = true;
        std::mem::take(&mut c.buf)
    };
    let end = match status {
        Some(Ok(s)) if s.success() => SyncEnd::Ok,
        Some(Ok(s)) => SyncEnd::Exit(s.code().map_or(-1, i64::from)),
        Some(Err(e)) => SyncEnd::Failed(e.to_string()),
        None => SyncEnd::Failed("wait: no child".to_owned()),
    };
    Ran {
        end,
        waited,
        output,
        served,
    }
}

fn auto_background_allowed(command: &str) -> bool {
    let Some(first) = command.split_whitespace().next() else {
        return false;
    };
    let base = match first.rfind(['/', '\\']) {
        Some(i) => &first[i + 1..],
        None => first,
    };
    !DISALLOWED_AUTO_BACKGROUND.contains(&base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safety_floor() {
        let deny = |c: &str| CATASTROPHIC_BASH.is_match(c);
        assert!(deny("rm -rf /"));
        assert!(deny("sudo rm -fr / "));
        assert!(deny(":(){ :|:& };:"));
        assert!(deny("mkfs.ext4 /dev/sda1"));
        assert!(deny("dd if=x of=/dev/sda"));
        assert!(!deny("rm -rf /tmp/x"));
        assert!(!deny("echo rm"));
    }

    #[tokio::test]
    async fn heredoc_apply_patch_is_intercepted() {
        let d = crate::edit::test_support::TestDir::new("bash-patch");
        d.write("a.txt", "one\n");
        let cmd = "apply_patch <<'EOF'\n*** Begin Patch\n*** Update File: a.txt\n-one\n+two\n*** End Patch\nEOF";
        let out = crate::edit::test_support::call(
            &bash_tool(),
            &d,
            serde_json::json!({ "command": cmd }),
        )
        .await;
        assert_eq!(
            out.flatten(),
            "Success. Updated the following files:\nM a.txt"
        );
        assert_eq!(d.read("a.txt"), "two\n");
    }

    #[test]
    fn auto_background() {
        assert!(!auto_background_allowed("sleep 5"));
        assert!(!auto_background_allowed("/bin/sleep 5"));
        assert!(auto_background_allowed("make"));
        assert!(!auto_background_allowed("   "));
    }

    use crate::edit::test_support::TestDir;
    use crate::task::Manager;
    use std::path::PathBuf;
    use std::time::Instant;

    struct TmpSys(PathBuf);

    impl Sys for TmpSys {
        fn getenv(&self, key: &str) -> Option<String> {
            if key == "TMPDIR" {
                return Some(self.0.to_string_lossy().into_owned());
            }
            OsSys.getenv(key)
        }
        fn getwd(&self) -> std::io::Result<PathBuf> {
            OsSys.getwd()
        }
        fn environ(&self) -> Vec<(String, String)> {
            OsSys.environ()
        }
    }

    /// A context with a task manager and an output directory, both under `d`.
    fn managed(d: &TestDir) -> (ToolContext, Arc<Manager>) {
        managed_with_limit(d, MAX_TASK_OUTPUT_BYTES)
    }

    fn managed_with_limit(d: &TestDir, limit: usize) -> (ToolContext, Arc<Manager>) {
        let sys = Arc::new(TmpSys(d.path("tmp")));
        let m = Arc::new(Manager::with_output_limit(sys, "s", limit).expect("task manager"));
        let tc = ToolContext {
            tasks: Some(Arc::clone(&m)),
            output_dir: Some(d.path("spill")),
            max_output_chars: Some(12_000),
            ..d.tc()
        };
        (tc, m)
    }

    async fn bash(ctx: &Ctx, tc: &ToolContext, input: serde_json::Value) -> ToolResult {
        let raw = RawValue::from_string(input.to_string()).unwrap();
        bash_tool().call(ctx, &raw, Some(tc)).await.unwrap()
    }

    fn spilled(d: &TestDir) -> Vec<u8> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(d.path("spill"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(files.len(), 1, "{files:?}");
        std::fs::read(files.pop().unwrap()).unwrap()
    }

    fn numbers(n: usize) -> String {
        (1..=n).map(|i| format!("{i}\n")).collect()
    }

    #[tokio::test]
    async fn large_managed_output_is_saved_whole() {
        let d = TestDir::new("bash-large");
        let (tc, m) = managed(&d);
        let out = bash(
            &Ctx::background(),
            &tc,
            serde_json::json!({"command": "seq 1 60000"}),
        )
        .await
        .flatten();
        let want = numbers(60_000);
        assert!(out.starts_with("1\n2\n3\n"), "{}", &out[..200]);
        assert!(out.ends_with("59999\n60000\n"));
        assert!(
            out.contains(&format!("{} bytes / 60001 lines received", want.len())),
            "{out}"
        );
        assert!(spilled(&d) == want.as_bytes(), "the saved file is complete");
        m.cleanup();
    }

    #[tokio::test]
    async fn large_managed_output_without_output_dir_keeps_its_head() {
        let d = TestDir::new("bash-large-nodir");
        let (mut tc, m) = managed(&d);
        tc.output_dir = None;
        let out = bash(
            &Ctx::background(),
            &tc,
            serde_json::json!({"command": "seq 1 60000; exit 7"}),
        )
        .await
        .flatten();
        assert!(out.starts_with("1\n2\n3\n"), "{}", &out[..200]);
        assert!(out.ends_with("60000\n\n\n[exit code 7]"));
        assert!(out.len() < 13_000, "{}", out.len());
        m.cleanup();
    }

    #[tokio::test]
    async fn cancelled_managed_command_keeps_its_output() {
        let d = TestDir::new("bash-cancel");
        let (tc, m) = managed(&d);
        let (ctx, _cancel) = Ctx::background().with_timeout(Duration::from_millis(400));
        let out = bash(
            &ctx,
            &tc,
            serde_json::json!({"command": "echo partial; sleep 30"}),
        )
        .await;
        assert!(out.is_error);
        assert!(out.flatten().starts_with("partial\n"), "{}", out.flatten());
        m.cleanup();
    }

    #[tokio::test]
    async fn output_over_the_limit_is_reported() {
        let d = TestDir::new("bash-oversize");
        let (tc, m) = managed_with_limit(&d, 64 << 10);
        let start = Instant::now();
        let out = bash(
            &Ctx::background(),
            &tc,
            serde_json::json!({"command": "head -c 100000 /dev/zero | tr '\\0' a; sleep 20"}),
        )
        .await;
        let msg = out.flatten();
        assert!(
            out.is_error && msg.ends_with(OVERSIZE_NOTE),
            "{}",
            &msg[msg.len() - 200..]
        );
        assert!(msg.contains(OVERFLOW_NOTE));
        assert!(start.elapsed() < Duration::from_secs(10));
        m.cleanup();
    }

    /// `/dev/stderr` names the output itself: a program that opens it must add to what is there.
    #[tokio::test]
    async fn reopening_the_output_does_not_truncate_it() {
        let d = TestDir::new("bash-reopen");
        let (tc, m) = managed(&d);
        let out = bash(
            &Ctx::background(),
            &tc,
            serde_json::json!({"command": "echo first; echo second | tee /dev/stderr >/dev/null; echo third"}),
        )
        .await;
        assert_eq!(out.flatten(), "first\nsecond\nthird\n");
        m.cleanup();
    }

    #[tokio::test]
    async fn sync_command_ends_when_a_child_keeps_the_pipe_open() {
        let d = TestDir::new("bash-sync-child");
        let start = Instant::now();
        let out = tokio::time::timeout(
            Duration::from_secs(8),
            bash(
                &Ctx::background(),
                &d.tc(),
                serde_json::json!({"command": "sleep 12 & echo hi", "timeout_ms": 5000}),
            ),
        )
        .await
        .expect("returns once the command itself has exited");
        assert_eq!(out.flatten(), "hi\n");
        assert!(start.elapsed() < Duration::from_secs(4));
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn sync_timeout_keeps_output_and_kills_detached_children() {
        let d = TestDir::new("bash-sync-detached");
        let out = bash(
            &Ctx::background(),
            &d.tc(),
            serde_json::json!({"command": "echo partial; setsid sleep 25 & echo $! > pid; wait", "timeout_ms": 500}),
        )
        .await
        .flatten();
        assert_eq!(out, "partial\n\n\n[command timed out after 500ms]");
        assert_dead(d.read("pid").trim().parse().unwrap()).await;
    }

    #[tokio::test]
    async fn sync_output_is_bounded() {
        let d = TestDir::new("bash-sync-endless");
        let tc = ToolContext {
            output_dir: Some(d.path("spill")),
            ..d.tc()
        };
        let limit = 64 << 10;
        let out = run_bash_sync(
            &OsSys,
            &Ctx::background(),
            Some(&tc),
            "head -c 200000 /dev/zero | tr '\\0' a; touch ended",
            Duration::from_secs(60),
            limit,
        )
        .await;
        assert!(
            !out.is_error && d.exists("ended"),
            "the command runs to its end"
        );
        assert_eq!(spilled(&d).len(), limit + OVERFLOW_NOTE.len());
        assert!(out.flatten().ends_with(OVERFLOW_NOTE));
    }

    #[cfg(target_os = "linux")]
    async fn assert_dead(pid: u32) {
        for _ in 0..40 {
            if !crate::process::alive(pid) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("process {pid} is still alive");
    }

    fn bwrap_config() -> crate::sandbox::SandboxConfig {
        crate::sandbox::SandboxConfig {
            network: crate::sandbox::NetworkPolicy::Allow,
            linux_backend: crate::sandbox::LinuxBackend::Bwrap,
            ..crate::sandbox::SandboxConfig::workspace_write()
        }
    }

    #[cfg(target_os = "linux")]
    fn running(cmdline: &str) -> bool {
        let want = cmdline.replace(' ', "\0") + "\0";
        std::fs::read_dir("/proc")
            .unwrap()
            .flatten()
            .any(|e| std::fs::read_to_string(e.path().join("cmdline")).is_ok_and(|c| c == want))
    }

    #[cfg(target_os = "linux")]
    async fn assert_ends(cmdline: &str) {
        for _ in 0..60 {
            if !running(cmdline) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("{cmdline} is still running");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn sandboxed_command_is_killed_with_its_children() {
        let d = TestDir::new("bash-bwrap-kill");
        let (mut tc, m) = managed(&d);
        tc.sandbox = Some(bwrap_config());
        let probe = bash(
            &Ctx::background(),
            &tc,
            serde_json::json!({"command": "echo ok"}),
        )
        .await;
        if probe.flatten().contains("sandbox unavailable") {
            return;
        }
        assert_eq!(probe.flatten(), "ok\n");
        let stat = bash(
            &Ctx::background(),
            &tc,
            serde_json::json!({"command": "cut -d' ' -f5,6 /proc/$$/stat"}),
        )
        .await
        .flatten();
        let (group, session) = stat.trim().split_once(' ').expect("two numbers");
        assert_eq!(group, session, "it is cut off from our terminal");
        let (ctx, _cancel) = Ctx::background().with_timeout(Duration::from_millis(700));
        bash(
            &ctx,
            &tc,
            serde_json::json!({"command": "sleep 98701; echo"}),
        )
        .await;
        assert_ends("sleep 98701").await;
        bash(
            &Ctx::background(),
            &tc,
            serde_json::json!({"command": "sleep 98702 >/dev/null 2>&1 & sleep 0.2"}),
        )
        .await;
        assert!(running("sleep 98702"), "started with & to outlive the call");
        m.cleanup();
        assert_eq!(m.kill_left_behind(), 1);
        assert_ends("sleep 98702").await;
    }

    /// Much output is no reason to kill a command that is about to end anyway.
    #[tokio::test]
    async fn a_short_burst_over_the_limit_is_cut_not_killed() {
        let d = TestDir::new("bash-burst");
        let (tc, m) = managed_with_limit(&d, 64 << 10);
        let out = bash(
            &Ctx::background(),
            &tc,
            serde_json::json!({"command": "head -c 100000 /dev/zero | tr '\\0' a; touch ended"}),
        )
        .await;
        assert!(!out.is_error && d.exists("ended"));
        assert!(out.flatten().ends_with(OVERFLOW_NOTE));
        m.cleanup();
    }

    /// bwrap dies with the thread that started it, and a runtime retires its threads: a worker
    /// that ran `block_in_place` ends once it has been idle for a while.
    #[test]
    fn sandboxed_command_outlives_the_thread_that_started_it() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .thread_keep_alive(Duration::from_millis(50))
            .enable_all()
            .build()
            .unwrap();
        let d = TestDir::new("bash-bwrap-thread");
        let (mut tc, m) = managed(&d);
        tc.sandbox = Some(bwrap_config());
        let out = rt.block_on(async {
            let tc = tc.clone();
            let run = tokio::spawn(async move {
                bash(
                    &Ctx::background(),
                    &tc,
                    serde_json::json!({"command": "sleep 1; echo done"}),
                )
                .await
                .flatten()
            });
            tokio::time::sleep(Duration::from_millis(300)).await;
            for _ in 0..3 {
                tokio::spawn(async {
                    tokio::task::block_in_place(|| thread::sleep(Duration::from_millis(20)));
                })
                .await
                .unwrap();
            }
            run.await.unwrap()
        });
        assert!(
            out == "done\n" || out.contains("sandbox unavailable"),
            "{out}"
        );
        m.cleanup();
    }

    /// With the process limit almost reached a command fails; it does not take us down with it.
    #[test]
    fn commands_near_the_process_limit_fail_cleanly() {
        const CHILD: &str = "NORUMA_TEST_NPROC";
        if std::env::var_os(CHILD).is_some() {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let d = TestDir::new("bash-nproc");
            let (tc, m) = managed(&d);
            let open = &crate::shell_tools::shell_session_tools()[0];
            rt.block_on(async {
                let input = serde_json::json!({"command": "true"});
                bash(&Ctx::background(), &tc, input.clone()).await;
                bash(&Ctx::background(), &d.tc(), input.clone()).await;
                let raw = RawValue::from_string(input.to_string()).unwrap();
                open.call(&Ctx::background(), &raw, Some(&tc))
                    .await
                    .unwrap();
            });
            m.cleanup();
            return;
        }
        for limit in 1..14 {
            // A user namespace counts its processes from zero.
            let out = std::process::Command::new("bwrap")
                .args(["--unshare-user", "--dev-bind", "/", "/", "--", "prlimit"])
                .arg(format!("--nproc={limit}"))
                .arg(std::env::current_exe().unwrap())
                .args(["--exact", "--test-threads=1"])
                .arg("bash::tests::commands_near_the_process_limit_fail_cleanly")
                .env(CHILD, "1")
                .output();
            let Ok(out) = out else {
                return;
            };
            let text = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
            assert!(!text.contains("panicked"), "limit {limit}: {text}");
        }
    }

    #[tokio::test]
    async fn a_missing_working_directory_is_named() {
        let d = TestDir::new("bash-nodir");
        let (mut tc, m) = managed(&d);
        tc.working_dir = Some(d.path("gone"));
        let input = serde_json::json!({"command": "echo hi"});
        let out = bash(&Ctx::background(), &tc, input.clone()).await.flatten();
        assert!(
            out.contains(&format!("chdir {}: ", d.path("gone").display())),
            "{out}"
        );
        tc.tasks = None;
        let out = bash(&Ctx::background(), &tc, input).await.flatten();
        assert!(
            out.contains(&format!("chdir {}: ", d.path("gone").display())),
            "{out}"
        );
        m.cleanup();
    }

    /// `WarnAndRunUnsandboxed` warns, once per session.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn running_without_the_sandbox_is_said() {
        let d = TestDir::new("bash-unsandboxed");
        let (mut tc, m) = managed(&d);
        tc.sandbox = Some(crate::sandbox::SandboxConfig {
            linux_backend: crate::sandbox::LinuxBackend::Landlock,
            strict_network: true,
            fallback: crate::sandbox::SandboxFallback::WarnAndRunUnsandboxed,
            ..crate::sandbox::SandboxConfig::workspace_write()
        });
        let input = serde_json::json!({"command": "echo hi"});
        let first = bash(&Ctx::background(), &tc, input.clone()).await.flatten();
        assert!(
            first.starts_with("[warning: no OS sandbox, commands run without it: ")
                && first.ends_with("]\nhi\n"),
            "{first}"
        );
        let second = bash(&Ctx::background(), &tc, input.clone()).await.flatten();
        assert_eq!(second, "hi\n");
        tc.tasks = None;
        let sync = bash(&Ctx::background(), &tc, input).await.flatten();
        assert!(
            sync.starts_with("[warning: ") && sync.ends_with("]\nhi\n"),
            "{sync}"
        );
        m.cleanup();
    }
}
