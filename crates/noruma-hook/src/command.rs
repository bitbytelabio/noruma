//! Shell command lifecycle hooks (Claude Code-compatible JSON stdin/stdout + exit code protocol).
//!
//! Each invocation receives a JSON payload on `stdin` describing the hook event, runs via
//! `<shell> -c <command>` in its own process group (optionally wrapped in a [`SandboxConfig`]),
//! and interprets the exit status as follows:
//!
//! - **Exit `0`**: allowed; if `stdout` is a JSON object, its fields (`decision`, `reason`,
//!   `message`, `updatedInput`, `additionalContext`, `continue`, `stopReason`, and nested
//!   `hookSpecificOutput`) populate [`HookResult`]. Non-JSON `stdout` on `UserPromptSubmit`,
//!   `SessionStart`, or `PostToolUse` is forwarded as `additional_context`.
//! - **Exit `2`**: blocking error; `stderr` (falling back to `stdout`) becomes the block message
//!   (and `additional_context` on `Stop` so the model receives the feedback and continues).
//! - **Any other non-zero exit, spawn failure, or timeout**: handled according to
//!   [`HookFailurePolicy`] (default [`HookFailurePolicy::FailOpen`], matching Claude Code).

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use noruma_llm::context::Ctx;
use noruma_llm::types::RawJson;
use noruma_tool::sandbox::{SandboxConfig, kill_process_group, prepare_shell_command};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_json::value::RawValue;
use tokio::io::{AsyncRead, AsyncReadExt as _, AsyncWriteExt as _};
use tokio::process::Command;
use tracing::warn;

use crate::error::{HookError, Result};
use crate::hook::{Event, Func, HookDecision, HookEventKind, HookResult, func};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);
const DEFAULT_MAX_OUTPUT_BYTES: usize = 1024 * 1024;

/// How a shell command hook reacts to spawn errors, timeouts, or non-0/non-2 exit codes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookFailurePolicy {
    /// Log a warning and allow the lifecycle action to proceed (Claude Code default).
    #[default]
    FailOpen,
    /// Block the lifecycle action with a diagnostic message (recommended for security guards).
    FailClosed,
}

/// Configures a shell command lifecycle hook built with [`command_hook`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CommandHookConfig {
    /// Shell command executed via `<shell> -c <command>`.
    pub command: String,
    /// Optional regex matched against `tool_name` (for tool events) or `agent_type` (for
    /// `SubagentStart`). `None`, empty, or `"*"` matches all events.
    pub matcher: Option<String>,
    /// Execution timeout in milliseconds when serialized; `None` defaults to 60 seconds.
    #[serde(
        rename = "timeout_ms",
        default,
        skip_serializing_if = "Option::is_none",
        with = "opt_duration_ms"
    )]
    pub timeout: Option<Duration>,
    /// Working directory override (`None` inherits `ctx.working_dir()`, else process cwd).
    pub working_dir: Option<PathBuf>,
    /// Extra environment variables merged into the hook subprocess environment.
    pub env: HashMap<String, String>,
    /// Optional OS-level sandbox applied to the hook subprocess.
    pub sandbox: Option<SandboxConfig>,
    /// Behavior on spawn failure, timeout, or non-0/non-2 exit status.
    pub failure_policy: HookFailurePolicy,
    /// Shell executable name or path (`None` defaults to `"sh"`).
    pub shell: Option<String>,
    /// Maximum bytes captured from each of `stdout` and `stderr` (`None` defaults to 1 MiB).
    pub max_output_bytes: Option<usize>,
}

impl CommandHookConfig {
    /// Creates a command hook config for `command` with default settings.
    #[must_use]
    pub fn new(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            ..Self::default()
        }
    }

    /// Sets the regex matcher applied to `tool_name` / `agent_type`.
    #[must_use]
    pub fn with_matcher(mut self, matcher: impl Into<String>) -> Self {
        self.matcher = Some(matcher.into());
        self
    }

    /// Sets the command execution timeout.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Sets an explicit working directory for the subprocess.
    #[must_use]
    pub fn with_working_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.working_dir = Some(dir.into());
        self
    }

    /// Adds one extra environment variable.
    #[must_use]
    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    /// Applies an OS-level [`SandboxConfig`] to the hook subprocess.
    #[must_use]
    pub fn with_sandbox(mut self, sandbox: SandboxConfig) -> Self {
        self.sandbox = Some(sandbox);
        self
    }

    /// Sets the failure policy for unexpected errors or timeouts.
    #[must_use]
    pub const fn with_failure_policy(mut self, policy: HookFailurePolicy) -> Self {
        self.failure_policy = policy;
        self
    }

    /// Sets the shell binary invoked with `-c` (default `"sh"`).
    #[must_use]
    pub fn with_shell(mut self, shell: impl Into<String>) -> Self {
        self.shell = Some(shell.into());
        self
    }

    /// Caps captured stdout/stderr bytes per stream.
    #[must_use]
    pub const fn with_max_output_bytes(mut self, max_bytes: usize) -> Self {
        self.max_output_bytes = Some(max_bytes);
        self
    }
}

mod opt_duration_ms {
    use std::time::Duration;

    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        v: &Option<Duration>,
        s: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match v {
            Some(d) => s.serialize_u64(u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
            None => s.serialize_none(),
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<Option<Duration>, D::Error> {
        let opt = Option::<u64>::deserialize(d)?;
        Ok(opt.filter(|&ms| ms > 0).map(Duration::from_millis))
    }
}

struct CompiledCommandHook {
    cfg: CommandHookConfig,
    matcher: Option<Regex>,
}

/// Compiles `cfg` into a lifecycle hook [`Func`] that executes a shell command.
///
/// Validates upfront that `cfg.command` is non-empty and any `cfg.matcher` compiles as a valid
/// regular expression.
pub fn command_hook(cfg: CommandHookConfig) -> Result<Func> {
    if cfg.command.trim().is_empty() {
        return Err(HookError::EmptyCommand);
    }
    let matcher = match cfg.matcher.as_deref().map(str::trim) {
        None | Some("" | "*") => None,
        Some(pat) => Some(Regex::new(pat)?),
    };
    let compiled = Arc::new(CompiledCommandHook { cfg, matcher });
    Ok(func(move |ctx, ev| {
        let compiled = Arc::clone(&compiled);
        Box::pin(async move { run_command_hook(&compiled, ctx, &ev).await })
    }))
}

fn matcher_target(ev: &Event) -> Option<&str> {
    match ev.kind {
        HookEventKind::PreToolUse
        | HookEventKind::PostToolUse
        | HookEventKind::PostToolUseFailure => Some(ev.tool_name.as_str()),
        HookEventKind::SubagentStart => Some(ev.agent_type.as_str()),
        _ => None,
    }
}

fn decode_tool_response(raw: &str) -> String {
    serde_json::from_str::<String>(raw).unwrap_or_else(|_| raw.to_owned())
}

#[derive(Serialize)]
struct StdinPayload<'a> {
    hook_event_name: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    transcript_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cwd: Option<String>,
    #[serde(skip_serializing_if = "str::is_empty")]
    tool_name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_input: Option<&'a RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_response: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    is_error: Option<bool>,
    #[serde(skip_serializing_if = "str::is_empty")]
    prompt: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    agent_type: &'a str,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct HookSpecificOutput {
    #[serde(alias = "permissionDecision")]
    permission_decision: Option<String>,
    #[serde(alias = "permissionDecisionReason")]
    permission_decision_reason: Option<String>,
    #[serde(alias = "updatedInput")]
    updated_input: Option<RawJson>,
    #[serde(alias = "additionalContext")]
    additional_context: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct CommandHookOutput {
    #[serde(rename = "continue")]
    r#continue: Option<bool>,
    #[serde(alias = "stopReason")]
    stop_reason: Option<String>,
    decision: Option<String>,
    reason: Option<String>,
    message: Option<String>,
    #[serde(alias = "updatedInput")]
    updated_input: Option<RawJson>,
    #[serde(alias = "additionalContext")]
    additional_context: Option<String>,
    #[serde(alias = "hookSpecificOutput")]
    hook_specific_output: Option<HookSpecificOutput>,
}

async fn read_bounded<R: AsyncRead + Unpin>(mut reader: R, cap: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if out.len() < cap {
                    let take = (cap - out.len()).min(n);
                    out.extend_from_slice(&buf[..take]);
                }
            }
        }
    }
    out
}

fn on_failure(policy: HookFailurePolicy, kind: HookEventKind, detail: &str) -> HookResult {
    match policy {
        HookFailurePolicy::FailOpen => {
            warn!(
                event = kind.as_str(),
                "command hook failed (fail-open): {detail}"
            );
            HookResult::allow()
        }
        HookFailurePolicy::FailClosed => HookResult::block(format!("hook failed: {detail}")),
    }
}

async fn run_command_hook(compiled: &CompiledCommandHook, ctx: &Ctx, ev: &Event) -> HookResult {
    if let Some(re) = &compiled.matcher
        && let Some(target) = matcher_target(ev)
        && !re.is_match(target)
    {
        return HookResult::allow();
    }

    let cfg = &compiled.cfg;
    let working_dir = cfg
        .working_dir
        .clone()
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| ctx.working_dir().map(std::path::Path::to_path_buf));
    let cwd_str = working_dir
        .as_deref()
        .map(|p| p.to_string_lossy().into_owned())
        .or_else(|| {
            std::env::current_dir()
                .ok()
                .map(|p| p.to_string_lossy().into_owned())
        });
    let transcript_str = ctx
        .transcript_path()
        .map(|p| p.to_string_lossy().into_owned());

    let is_post_tool = matches!(
        ev.kind,
        HookEventKind::PostToolUse | HookEventKind::PostToolUseFailure
    );
    let payload = StdinPayload {
        hook_event_name: ev.kind.as_str(),
        session_id: ctx.session_id(),
        transcript_path: transcript_str.clone(),
        cwd: cwd_str.clone(),
        tool_name: &ev.tool_name,
        tool_input: ev.input.as_deref(),
        tool_response: is_post_tool.then(|| decode_tool_response(&ev.result)),
        is_error: is_post_tool.then_some(ev.is_error),
        prompt: &ev.prompt,
        agent_type: &ev.agent_type,
    };
    let stdin_bytes = match serde_json::to_vec(&payload) {
        Ok(b) => b,
        Err(e) => {
            return on_failure(
                cfg.failure_policy,
                ev.kind,
                &format!("serialize event payload: {e}"),
            );
        }
    };

    let mut extra_env: Vec<(String, String)> = Vec::with_capacity(cfg.env.len() + 5);
    extra_env.push(("NORUMA_HOOK_EVENT".into(), ev.kind.as_str().to_owned()));
    if let Some(sid) = ctx.session_id() {
        extra_env.push(("NORUMA_SESSION_ID".into(), sid.to_owned()));
    }
    if let Some(tp) = transcript_str {
        extra_env.push(("NORUMA_TRANSCRIPT_PATH".into(), tp));
    }
    if let Some(cwd) = cwd_str {
        extra_env.push(("NORUMA_PROJECT_DIR".into(), cwd));
    }
    if !ev.tool_name.is_empty() {
        extra_env.push(("NORUMA_TOOL_NAME".into(), ev.tool_name.clone()));
    }
    for (k, v) in &cfg.env {
        extra_env.push((k.clone(), v.clone()));
    }

    let shell = cfg.shell.as_deref().unwrap_or("sh");
    let prepared = match prepare_shell_command(
        shell,
        &cfg.command,
        working_dir.as_deref(),
        &extra_env,
        cfg.sandbox.as_ref(),
    ) {
        Ok(p) => p,
        Err(e) => return on_failure(cfg.failure_policy, ev.kind, &e),
    };
    let std_cmd = match prepared.prepare() {
        Ok(c) => c,
        Err(e) => return on_failure(cfg.failure_policy, ev.kind, &e),
    };
    let mut cmd = Command::from(std_cmd);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return on_failure(
                cfg.failure_policy,
                ev.kind,
                &format!("spawn hook command: {e}"),
            );
        }
    };
    // Keep `prepared` alive until after `spawn()` returns (Linux Landlock ruleset fd).
    drop(prepared);

    let pid = child.id();
    let max_bytes = cfg
        .max_output_bytes
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_OUTPUT_BYTES);
    let timeout = cfg
        .timeout
        .filter(|d| !d.is_zero())
        .unwrap_or(DEFAULT_TIMEOUT);

    let stdin_task = child.stdin.take().map(|mut stdin| {
        tokio::spawn(async move {
            let _ = stdin.write_all(&stdin_bytes).await;
            let _ = stdin.shutdown().await;
        })
    });
    let stdout_task = child
        .stdout
        .take()
        .map(|out| tokio::spawn(read_bounded(out, max_bytes)));
    let stderr_task = child
        .stderr
        .take()
        .map(|err| tokio::spawn(read_bounded(err, max_bytes)));

    let wait_outcome = tokio::select! {
        status = child.wait() => WaitOutcome::Exited(status),
        () = tokio::time::sleep(timeout) => WaitOutcome::TimedOut,
        () = ctx.done() => WaitOutcome::Cancelled,
    };

    let status = match wait_outcome {
        WaitOutcome::Exited(Ok(s)) => s,
        WaitOutcome::Exited(Err(e)) => {
            return on_failure(cfg.failure_policy, ev.kind, &format!("wait failed: {e}"));
        }
        WaitOutcome::TimedOut => {
            if let Some(p) = pid {
                kill_process_group(p);
            }
            let _ = child.wait().await;
            if let Some(h) = stdin_task {
                h.abort();
            }
            if let Some(h) = stdout_task {
                h.abort();
            }
            if let Some(h) = stderr_task {
                h.abort();
            }
            return on_failure(
                cfg.failure_policy,
                ev.kind,
                &format!("timed out after {}ms", timeout.as_millis()),
            );
        }
        WaitOutcome::Cancelled => {
            if let Some(p) = pid {
                kill_process_group(p);
            }
            let _ = child.wait().await;
            if let Some(h) = stdin_task {
                h.abort();
            }
            if let Some(h) = stdout_task {
                h.abort();
            }
            if let Some(h) = stderr_task {
                h.abort();
            }
            return HookResult::allow();
        }
    };

    if let Some(h) = stdin_task {
        let _ = h.await;
    }
    let stdout_bytes = match stdout_task {
        Some(h) => h.await.unwrap_or_default(),
        None => Vec::new(),
    };
    let stderr_bytes = match stderr_task {
        Some(h) => h.await.unwrap_or_default(),
        None => Vec::new(),
    };

    let stdout_str = String::from_utf8_lossy(&stdout_bytes);
    let stderr_str = String::from_utf8_lossy(&stderr_bytes);
    interpret_output(
        ev.kind,
        status.code(),
        stdout_str.trim(),
        stderr_str.trim(),
        cfg.failure_policy,
    )
}

enum WaitOutcome {
    Exited(std::io::Result<std::process::ExitStatus>),
    TimedOut,
    Cancelled,
}

fn interpret_output(
    kind: HookEventKind,
    code: Option<i32>,
    stdout: &str,
    stderr: &str,
    policy: HookFailurePolicy,
) -> HookResult {
    match code {
        Some(0) => parse_exit_zero(kind, stdout),
        Some(2) => {
            let reason = if !stderr.is_empty() {
                stderr.to_owned()
            } else if !stdout.is_empty() {
                stdout.to_owned()
            } else {
                format!("blocked by {} hook (exit 2)", kind.as_str())
            };
            if kind == HookEventKind::Stop {
                HookResult {
                    decision: HookDecision::Block,
                    message: reason.clone(),
                    additional_context: reason,
                    ..HookResult::default()
                }
            } else {
                HookResult::block(reason)
            }
        }
        other => {
            let code_desc = match other {
                Some(c) => format!("exit code {c}"),
                None => "terminated by signal".to_owned(),
            };
            let detail = if stderr.is_empty() {
                code_desc
            } else {
                format!("{code_desc}: {stderr}")
            };
            on_failure(policy, kind, &detail)
        }
    }
}

fn parse_exit_zero(kind: HookEventKind, stdout: &str) -> HookResult {
    if stdout.is_empty() {
        return HookResult::allow();
    }
    if stdout.starts_with('{')
        && let Ok(val) = serde_json::from_str::<Value>(stdout)
        && val.is_object()
        && let Ok(parsed) = serde_json::from_value::<CommandHookOutput>(val)
    {
        return convert_json_output(parsed);
    }
    match kind {
        HookEventKind::UserPromptSubmit
        | HookEventKind::SessionStart
        | HookEventKind::PostToolUse
        | HookEventKind::PostToolUseFailure => HookResult {
            additional_context: stdout.to_owned(),
            ..HookResult::allow()
        },
        _ => HookResult::allow(),
    }
}

fn convert_json_output(out: CommandHookOutput) -> HookResult {
    let mut res = HookResult::allow();
    if out.r#continue == Some(false) {
        res.prevent_continuation = true;
        res.message = out
            .stop_reason
            .or(out.reason)
            .or(out.message)
            .unwrap_or_default();
        return res;
    }

    let mut decision_str = out.decision;
    let mut reason_str = out.reason.or(out.message);
    let mut updated_input = out.updated_input;
    let mut additional_context = out.additional_context;

    if let Some(spec) = out.hook_specific_output {
        if let Some(pd) = spec.permission_decision {
            decision_str = Some(pd);
        }
        if let Some(pr) = spec.permission_decision_reason {
            reason_str = Some(pr);
        }
        if spec.updated_input.is_some() {
            updated_input = spec.updated_input;
        }
        if spec.additional_context.is_some() {
            additional_context = spec.additional_context;
        }
    }

    if let Some(dec) = decision_str
        && matches!(
            dec.trim().to_ascii_lowercase().as_str(),
            "block" | "deny" | "reject"
        )
    {
        res.decision = HookDecision::Block;
    }
    if let Some(msg) = reason_str {
        res.message = msg;
    }
    res.updated_input = updated_input;
    if let Some(ctx) = additional_context {
        res.additional_context = ctx;
    }
    res
}
