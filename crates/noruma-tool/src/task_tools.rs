//! Background task tools: Monitor, TaskList, TaskOutput, TaskStop, Wait.

use std::fmt::Write as _;
use std::time::Duration;

use noruma_llm::context::Ctx;
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::bash::bash_permissions;
use crate::error::Result;
use crate::helpers::capture;
use crate::input::{decode, decode_lenient};
use crate::schema::{Value, any_strings, map, prop, s};
use crate::task::{
    KIND_MONITOR, Notification, SpawnSpec, TASK_COMPLETED, TASK_FAILED, TASK_RUNNING, WaitOutcome,
    short, task_status_terminal,
};
use crate::tool::{
    Spec, Tool, ToolContext, ToolResult, allow_read_only, always, build, error_result, run_fn, text,
};

const NOT_ENABLED: &str = "Error: background tasks are not enabled";

/// Starts a long-running streaming process in the background.
#[must_use]
pub fn monitor_tool() -> Tool {
    build(Spec {
        name: "Monitor".into(),
        description: "Starts a long-running streaming process in the background (e.g. tail -f, watch, a dev server, a polling loop) and returns immediately with a task id and output-file path. Use Read or TaskOutput to inspect it and TaskStop to end it.".into(),
        prompt: "Provide a command that streams output over time. It always runs in the background; you are notified if it exits on its own.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("command", prop("string", "The streaming command to run.")),
                    ("description", prop("string", "Short description of what is being monitored.")),
                ])),
            ),
            ("required", any_strings(&["command"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: Some(bash_permissions()),
        run: run_fn(|_, input, tc| Box::pin(async move { run_monitor(input, tc) })),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct MonitorIn {
    command: String,
    description: String,
}

fn run_monitor(input: &RawValue, tc: Option<&ToolContext>) -> Result<ToolResult> {
    let r#in: MonitorIn = decode(input)?;
    if r#in.command.trim().is_empty() {
        return Ok(error_result("Error: command is required"));
    }
    let Some((tc, tasks)) = tc.and_then(|tc| tc.tasks.as_ref().map(|t| (tc, t))) else {
        return Ok(error_result(NOT_ENABLED));
    };
    let t = match tasks.spawn(&SpawnSpec {
        command: r#in.command.clone(),
        description: r#in.description.clone(),
        kind: KIND_MONITOR.into(),
        working_dir: tc.working_dir.clone(),
        env: Vec::new(),
        sandbox: tc.sandbox.clone(),
    }) {
        Ok(t) => t,
        Err(e) => return Ok(error_result(format!("Error: failed to start monitor: {e}"))),
    };
    tasks.background(&t.id);
    let id = format!("{:?}", t.id);
    Ok(text(format!(
        "Started monitor {}. Output file: {}\nUse TaskOutput{{task_id:{id}}} or Read to inspect it; TaskStop{{task_id:{id}}} to end it.",
        t.id, t.output_path
    )))
}

/// Lists background tasks with status, exit code, and command.
#[must_use]
pub fn task_list_tool() -> Tool {
    build(Spec {
        name: "TaskList".into(),
        description: "Lists the background tasks started in this session with their status, exit code, and command."
            .into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            ("properties", Value::Object(map([]))),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(|_, _, tc| Box::pin(async move { Ok(run_task_list(tc)) })),
        raw_input: false,
    })
}

fn run_task_list(tc: Option<&ToolContext>) -> ToolResult {
    let Some(tasks) = tc.and_then(|tc| tc.tasks.as_ref()) else {
        return error_result(NOT_ENABLED);
    };
    let list = tasks.list();
    if list.is_empty() {
        return text("No background tasks.");
    }
    let mut b = String::new();
    for t in list {
        let _ = write!(b, "{} [{}] {}", t.id, t.kind, t.status);
        if t.status == TASK_COMPLETED || t.status == TASK_FAILED {
            let _ = write!(b, " exit={}", t.exit_code);
        }
        let _ = writeln!(b, "  {}", short(&t.command));
    }
    text(b)
}

/// Reads a background task's output, optionally waiting for completion.
#[must_use]
pub fn task_output_tool() -> Tool {
    build(Spec {
        name: "TaskOutput".into(),
        description: "Reads the output of a background task started by Bash (run_in_background) or Monitor. You can also Read the task's output-file path directly. Set block=true to wait for the task to finish first.".into(),
        prompt: "Provide the task_id. With block=true the call waits until the task reaches a terminal state (up to timeout_ms) before returning its output.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("task_id", prop("string", "The task id (e.g. task_1).")),
                    ("max_bytes", prop("integer", "Max bytes of output to return from the tail (default 30000).")),
                    ("block", prop("boolean", "Wait until the task finishes before returning (default false).")),
                    ("timeout_ms", prop("integer", "Max wait when block=true (default 30000).")),
                ])),
            ),
            ("required", any_strings(&["task_id"])),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(|ctx, input, tc| Box::pin(run_task_output(ctx, input, tc))),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct TaskOutputIn {
    task_id: String,
    max_bytes: i64,
    block: bool,
    timeout_ms: i64,
}

async fn run_task_output(
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    let r#in: TaskOutputIn = decode(input)?;
    let Some(tasks) = tc.and_then(|tc| tc.tasks.as_ref()) else {
        return Ok(error_result(NOT_ENABLED));
    };
    if r#in.task_id.is_empty() {
        return Ok(error_result("Error: task_id is required"));
    }
    let Some(mut info) = tasks.get(&r#in.task_id) else {
        return Ok(error_result(format!(
            "Error: unknown task {:?}",
            r#in.task_id
        )));
    };
    if r#in.block && !task_status_terminal(&info.status) {
        let timeout = if r#in.timeout_ms > 0 {
            Duration::from_millis(u64::try_from(r#in.timeout_ms).unwrap_or(30_000))
        } else {
            Duration::from_secs(30)
        };
        info = tasks
            .wait(ctx, &r#in.task_id, timeout)
            .await
            .0
            .unwrap_or_default();
    }
    let max_bytes = usize::try_from(r#in.max_bytes).ok().filter(|&n| n > 0);
    let out = match tasks.output(&r#in.task_id, max_bytes) {
        Ok(o) => o,
        Err(e) => return Ok(error_result(format!("Error: {e}"))),
    };
    let mut header = format!("[task {} | {}", info.id, info.status);
    if info.status == TASK_COMPLETED || info.status == TASK_FAILED {
        let _ = write!(header, " | exit {}", info.exit_code);
    }
    header.push_str("]\n");
    header.push_str(&out);
    Ok(text(capture(tc, &header)))
}

/// Blocks until a backgrounded task finishes and returns the queued completion notifications.
#[must_use]
pub fn wait_tool() -> Tool {
    build(Spec {
        name: "Wait".into(),
        description: "Blocks until a background task or agent finishes, then returns its completion notifications.".into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([(
                    "timeout_seconds",
                    prop("integer", "Seconds to wait (1-900, default 120)."),
                )])),
            ),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(|ctx, input, tc| Box::pin(run_wait(ctx, input, tc))),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct WaitIn {
    timeout_seconds: i64,
}

async fn run_wait(ctx: &Ctx, input: &RawValue, tc: Option<&ToolContext>) -> Result<ToolResult> {
    let r#in: WaitIn = decode_lenient(input);
    let Some(tasks) = tc.and_then(|tc| tc.tasks.as_ref()) else {
        return Ok(error_result(NOT_ENABLED));
    };
    let secs = if r#in.timeout_seconds == 0 {
        120
    } else {
        r#in.timeout_seconds.clamp(1, 900)
    };
    let timeout = Duration::from_secs(secs.unsigned_abs());
    Ok(
        match tasks.wait_for_activity(ctx, Some(timeout), false).await {
            WaitOutcome::Notified => text(
                tasks
                    .drain_notifications()
                    .iter()
                    .map(Notification::render)
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
            WaitOutcome::Idle => text("Nothing to wait for: no background task is running."),
            WaitOutcome::TimedOut => {
                let ids: Vec<String> = tasks
                    .list()
                    .into_iter()
                    .filter(|t| t.backgrounded && t.status == TASK_RUNNING)
                    .map(|t| t.id)
                    .collect();
                text(format!(
                    "No background task finished within {secs}s. Still running: {}.",
                    ids.join(", ")
                ))
            }
            WaitOutcome::Cancelled => error_result("Error: wait cancelled"),
        },
    )
}

/// Kills a running background task, or all of them.
#[must_use]
pub fn task_stop_tool() -> Tool {
    build(Spec {
        name: "TaskStop".into(),
        description: "Stops a running background task, killing its process tree. Pass a task_id, or omit it to stop all running tasks.".into(),
        prompt: "Provide task_id to stop one task, or leave it empty to stop all running tasks.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([(
                    "task_id",
                    prop("string", "The id of the task to stop. Empty stops all running tasks."),
                )])),
            ),
            // A misnamed `task_id` would read as "stop everything".
            ("additionalProperties", Value::Bool(false)),
        ])),
        read_only: None,
        concurrent: None,
        permissions: allow_read_only(),
        run: run_fn(|_, input, tc| Box::pin(async move { Ok(run_task_stop(input, tc)) })),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct TaskStopIn {
    task_id: String,
}

fn run_task_stop(input: &RawValue, tc: Option<&ToolContext>) -> ToolResult {
    let r#in: TaskStopIn = decode_lenient(input);
    let Some(tasks) = tc.and_then(|tc| tc.tasks.as_ref()) else {
        return error_result(NOT_ENABLED);
    };
    if r#in.task_id.is_empty() {
        let n = tasks.kill_all();
        return text(format!("Stopped {n} running task(s)."));
    }
    if tasks.kill(&r#in.task_id) {
        return text(format!("Stopped task {}.", r#in.task_id));
    }
    error_result(format!("Error: unknown task {:?}", r#in.task_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn wait_without_tasks_or_work() {
        let input = RawValue::from_string("{}".into()).expect("valid JSON");
        let r = run_wait(&Ctx::background(), &input, None)
            .await
            .expect("ok");
        assert!(r.is_error);
        assert_eq!(r.flatten(), NOT_ENABLED);
        let dir = std::env::temp_dir().join(format!("noruma-wait-{}", std::process::id()));
        let m = std::sync::Arc::new(
            crate::task::Manager::new_with(std::sync::Arc::new(TmpDirSys(dir)), "w")
                .expect("manager"),
        );
        let tc = ToolContext {
            tasks: Some(std::sync::Arc::clone(&m)),
            ..ToolContext::default()
        };
        let r = run_wait(&Ctx::background(), &input, Some(&tc))
            .await
            .expect("ok");
        assert_eq!(
            r.flatten(),
            "Nothing to wait for: no background task is running."
        );
        m.cleanup();
    }

    #[test]
    fn a_misnamed_task_id_does_not_stop_every_task() {
        let tool = task_stop_tool();
        let check = |input| crate::schema::validate_input(tool.input_schema(), input);
        assert!(check(r#"{"id":"task_3"}"#).is_err_and(|e| e.contains("task_id")));
        assert_eq!(check(r#"{"task_id":"task_3"}"#), Ok(()));
        assert_eq!(check("{}"), Ok(()));
    }

    struct TmpDirSys(std::path::PathBuf);

    impl crate::sys::Sys for TmpDirSys {
        fn getenv(&self, key: &str) -> Option<String> {
            (key == "TMPDIR").then(|| self.0.to_string_lossy().into_owned())
        }
        fn getwd(&self) -> std::io::Result<std::path::PathBuf> {
            std::env::current_dir()
        }
        fn environ(&self) -> Vec<(String, String)> {
            Vec::new()
        }
    }
}
