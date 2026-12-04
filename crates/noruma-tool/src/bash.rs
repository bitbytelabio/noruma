//! The Bash tool, its catastrophic-command safety floor, and foreground/background execution.

use std::io::Read as _;
use std::process::Stdio;
use std::sync::{Arc, LazyLock};
use std::thread;
use std::time::Duration;

use noruma_llm::context::{Ctx, Error};
use noruma_permission::pipeline::{self as permission, Context as PermissionContext, Decision};
use regex::Regex;
use serde::Deserialize;
use serde_json::value::RawValue;
use tokio::sync::oneshot;

use super::edit::apply_patch;
use super::edit::{EditEnv, EditSettings};
use super::helpers::capture;
use super::input::{decode, decode_lenient};
use super::process::{self, ProcessCommand};
use super::schema::{Value, any_strings, map, prop, s};
use super::sys::{OsSys, Sys};
use super::task::{
    KIND_BASH, SpawnSpec, TASK_FAILED, background_tasks_disabled_with, format_duration,
    shell_command, short,
};
use super::tool::{
    PermissionsFn, Spec, Tool, ToolContext, ToolResult, build, errorf, run_fn, text,
};

static CATASTROPHIC_BASH: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"\brm\s+(-[a-zA-Z]*\s+)*-[a-zA-Z]*[rf][a-zA-Z]*\s+(-[a-zA-Z]+\s+)*/(\s|$)",
        r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;",
        r"\bmkfs\.\w+\s+/dev/",
        r"\bdd\b[^\n]*\bof=/dev/(sd|nvme|hd)",
    ]
    .iter()
    .map(|p| Regex::new(p).expect("fixed safety-floor pattern compiles"))
    .collect()
});

const DISALLOWED_AUTO_BACKGROUND: [&str; 1] = ["sleep"];

/// Runs a shell command with a timeout, optionally in the background.
pub fn new_bash() -> Tool {
    new_bash_with(Arc::new(OsSys), EditEnv::new(EditSettings::default(), None))
}

/// [`new_bash`] reading environment and PATH from `sys`; `apply_patch` invocations are applied
/// in-process through `env` instead of running a shell.
pub fn new_bash_with(sys: Arc<dyn Sys>, env: Arc<EditEnv>) -> Tool {
    let mut props = map([
        ("command", prop("string", "The shell command to execute.")),
        (
            "timeout_ms",
            prop("integer", "Timeout in ms (default 120000, max 600000)."),
        ),
    ]);
    let mut desc = "Executes a shell command in the working directory and returns combined stdout and stderr. Use for running tests, builds, package managers, and git. Prefer the dedicated file tools for file work.".to_owned();
    let prompt = "The command runs through the shell, so you are not limited to one command: chain steps with && or ;, use pipes, and pass multi-line scripts or heredocs. For anything beyond a simple one-liner — loops, parsing, string/JSON handling, HTTP logic, computation — prefer writing a short script (Python, Node, shell, etc.) and executing it (e.g. via a heredoc or by writing a file then running it) rather than forcing everything into a single command. A timeout (default 120s, max 600s) applies. Avoid commands needing interactive input.";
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
        permissions: bash_permissions(),
        run: run_fn(move |ctx, input, tc| {
            let sys = Arc::clone(&sys);
            let env = Arc::clone(&env);
            Box::pin(async move { run_bash(sys.as_ref(), &env, ctx, input, tc).await })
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
    if CATASTROPHIC_BASH.iter().any(|re| re.is_match(command)) {
        Some("denied: command appears irreversibly destructive and is blocked by the safety floor")
    } else {
        None
    }
}

pub(crate) fn bash_permissions() -> Option<PermissionsFn> {
    Some(Arc::new(
        |_: &Ctx, input: &RawValue, _: &PermissionContext| -> Decision {
            let r#in: CommandIn = decode_lenient(input);
            if let Some(msg) = check_catastrophic(&r#in.command) {
                return permission::denied(msg);
            }
            permission::ask_user(&format!("run shell command: {}", r#in.command))
        },
    ))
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
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult, Error> {
    let r#in: BashIn = decode(input)?;
    if r#in.command.trim().is_empty() {
        return Ok(errorf("Error: command is required"));
    }
    if apply_patch::is_bash_apply_patch(&r#in.command)
        && let Some(patch) = apply_patch::extract_from_bash(&r#in.command)
    {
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
    Ok(run_bash_sync(sys, ctx, tc, &r#in.command, timeout).await)
}

async fn run_bash_managed(
    ctx: &Ctx,
    tc: &ToolContext,
    command: &str,
    timeout: Duration,
    explicit_bg: bool,
) -> ToolResult {
    let Some(tasks) = tc.tasks.as_ref() else {
        return errorf("Error: background tasks are not enabled");
    };
    let spec = SpawnSpec {
        command: command.to_owned(),
        kind: KIND_BASH.to_owned(),
        working_dir: tc.working_dir.clone(),
        description: short(command),
        env: tc.env.clone(),
    };
    if explicit_bg {
        let t = match tasks.spawn(&spec) {
            Ok(t) => t,
            Err(e) => return errorf(format!("Error: failed to start background command: {e}")),
        };
        tasks.background(&t.id);
        return text(format!(
            "Running in background as {}. Output file: {}\nUse TaskOutput{{task_id:{:?}}} or Read to read its output; you are notified when it completes.",
            t.id, t.output_path, t.id
        ));
    }
    let (t, finished, mut output, err) = tasks.run_foreground(ctx, &spec, timeout).await;
    if let Some(e) = err {
        if let Some(t) = &t {
            tasks.forget(&t.id);
        }
        return errorf(format!("Error: {e}"));
    }
    let Some(t) = t else {
        return errorf("Error: background tasks are not enabled");
    };
    if finished {
        let info = tasks.get(&t.id);
        tasks.forget(&t.id);
        if info.as_ref().is_some_and(|i| i.status == TASK_FAILED) {
            if output.trim().is_empty() {
                output = "(no output)".to_owned();
            }
            let mut out = capture(Some(tc), &output);
            let code = info.map_or(0, |i| i.exit_code);
            out.push_str(&format!("\n\n[exit code {code}]"));
            return errorf(out);
        }
        if output.trim().is_empty() {
            output = "(command produced no output)".to_owned();
        }
        return text(capture(Some(tc), &output));
    }
    let timeout_str = format_duration(timeout);
    if auto_background_allowed(command) {
        tasks.background(&t.id);
        return text(format!(
            "Command still running after {timeout_str}; moved to background as {}. Output file: {}\nUse TaskOutput{{task_id:{:?}}} to read its output; you are notified when it completes.",
            t.id, t.output_path, t.id
        ));
    }
    let out = tasks.output(&t.id, 0).unwrap_or_default();
    tasks.kill(&t.id);
    tasks.forget(&t.id);
    let mut msg = capture(Some(tc), &out);
    msg.push_str(&format!("\n\n[command timed out after {timeout_str}]"));
    errorf(msg)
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
) -> ToolResult {
    let (cctx, _cancel) = ctx.with_timeout(timeout);
    let (dir, env) = match tc {
        Some(tc) => (tc.working_dir.as_str(), tc.env.as_slice()),
        None => ("", &[][..]),
    };
    let cmd = shell_command(sys, command, dir, env, true);
    let (end, buf) = run_combined(sys, &cmd, &cctx).await;
    let buf_text = String::from_utf8_lossy(&buf);
    let mut out = capture(tc, &buf_text);
    if cctx.err() == Some(noruma_llm::context::CtxError::DeadlineExceeded) {
        out.push_str(&format!(
            "\n\n[command timed out after {}]",
            format_duration(timeout)
        ));
        return errorf(out);
    }
    if let Some(e) = cctx.err() {
        out.push_str(&format!("\n\n[command canceled: {e}]"));
        return errorf(out);
    }
    match end {
        SyncEnd::Exit(code) => {
            if out.is_empty() {
                out = "(no output)".to_owned();
            }
            out.push_str(&format!("\n\n[exit code {code}]"));
            errorf(out)
        }
        SyncEnd::Failed(e) => {
            out.push_str(&format!("\n\n[failed to run: {e}]"));
            errorf(out)
        }
        SyncEnd::Ok => {
            if out.trim().is_empty() {
                out = "(command produced no output)".to_owned();
            }
            text(out)
        }
    }
}

async fn run_combined(sys: &dyn Sys, cmd: &ProcessCommand, ctx: &Ctx) -> (SyncEnd, Vec<u8>) {
    if let Some(e) = ctx.err() {
        return (SyncEnd::Failed(e.to_string()), Vec::new());
    }
    let mut c = match cmd.prepare(sys) {
        Ok(c) => c,
        Err(e) => return (SyncEnd::Failed(e), Vec::new()),
    };
    let (mut reader, writer) = match std::io::pipe() {
        Ok(p) => p,
        Err(e) => return (SyncEnd::Failed(cmd.spawn_error(&e)), Vec::new()),
    };
    let writer2 = match writer.try_clone() {
        Ok(w) => w,
        Err(e) => return (SyncEnd::Failed(cmd.spawn_error(&e)), Vec::new()),
    };
    c.stdin(Stdio::null()).stdout(writer).stderr(writer2);
    let child = c.spawn();
    drop(c);
    let mut child = match child {
        Ok(ch) => ch,
        Err(e) => return (SyncEnd::Failed(cmd.spawn_error(&e)), Vec::new()),
    };
    let pid = child.id();
    let (out_tx, out_rx) = oneshot::channel();
    thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = reader.read_to_end(&mut buf);
        let _ = out_tx.send(buf);
    });
    let (exit_tx, mut exit_rx) = oneshot::channel();
    thread::spawn(move || {
        let _ = exit_tx.send(child.wait());
    });
    let mut cancelled = false;
    let status = tokio::select! {
        s = &mut exit_rx => s.ok(),
        () = ctx.done() => {
            cancelled = true;
            process::tree_kill(pid);
            tokio::time::timeout(Duration::from_millis(500), exit_rx)
                .await
                .ok()
                .and_then(Result::ok)
        }
    };
    let buf = if cancelled {
        tokio::time::timeout(Duration::from_millis(500), out_rx)
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default()
    } else {
        out_rx.await.unwrap_or_default()
    };
    let end = match status {
        Some(Ok(s)) if s.success() => SyncEnd::Ok,
        Some(Ok(s)) => SyncEnd::Exit(s.code().map_or(-1, i64::from)),
        Some(Err(e)) => SyncEnd::Failed(e.to_string()),
        None => SyncEnd::Failed("wait: no child".to_owned()),
    };
    (end, buf)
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
        let deny = |c: &str| CATASTROPHIC_BASH.iter().any(|re| re.is_match(c));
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
        let out =
            crate::edit::test_support::call(&new_bash(), &d, serde_json::json!({ "command": cmd }))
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
}
