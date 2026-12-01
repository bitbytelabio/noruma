//! Background task tools: Monitor, TaskList, TaskOutput, TaskStop.

use std::time::Duration;

use noruma_llm::context::{Ctx, Error};
use serde::Deserialize;
use serde_json::value::RawValue;

use super::bash::bash_permissions;
use super::helpers::capture;
use super::input::{decode, decode_lenient};
use super::schema::{Value, any_strings, map, prop, s};
use super::task::{
    KIND_MONITOR, SpawnSpec, TASK_COMPLETED, TASK_FAILED, short, task_status_terminal,
};
use super::tool::{
    Spec, Tool, ToolContext, ToolResult, allow_read_only, always, build, errorf, run_fn, text,
};

const NOT_ENABLED: &str = "Error: background tasks are not enabled";

/// Starts a long-running streaming process in the background.
pub fn new_monitor() -> Tool {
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
        permissions: bash_permissions(),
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

fn run_monitor(input: &RawValue, tc: Option<&ToolContext>) -> Result<ToolResult, Error> {
    let r#in: MonitorIn = decode(input)?;
    if r#in.command.trim().is_empty() {
        return Ok(errorf("Error: command is required"));
    }
    let Some((tc, tasks)) = tc.and_then(|tc| tc.tasks.as_ref().map(|t| (tc, t))) else {
        return Ok(errorf(NOT_ENABLED));
    };
    let t = match tasks.spawn(&SpawnSpec {
        command: r#in.command.clone(),
        description: r#in.description.clone(),
        kind: KIND_MONITOR.into(),
        working_dir: tc.working_dir.clone(),
        env: Vec::new(),
    }) {
        Ok(t) => t,
        Err(e) => return Ok(errorf(format!("Error: failed to start monitor: {e}"))),
    };
    tasks.background(&t.id);
    let id = format!("{:?}", t.id);
    Ok(text(format!(
        "Started monitor {}. Output file: {}\nUse TaskOutput{{task_id:{id}}} or Read to inspect it; TaskStop{{task_id:{id}}} to end it.",
        t.id, t.output_path
    )))
}

/// Lists background tasks with status, exit code, and command.
pub fn new_task_list() -> Tool {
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
        return errorf(NOT_ENABLED);
    };
    let list = tasks.list();
    if list.is_empty() {
        return text("No background tasks.");
    }
    let mut b = String::new();
    for t in list {
        b.push_str(&format!("{} [{}] {}", t.id, t.kind, t.status));
        if t.status == TASK_COMPLETED || t.status == TASK_FAILED {
            b.push_str(&format!(" exit={}", t.exit_code));
        }
        b.push_str(&format!("  {}\n", short(&t.command)));
    }
    text(b)
}

/// Reads a background task's output, optionally waiting for completion.
pub fn new_task_output() -> Tool {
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
) -> Result<ToolResult, Error> {
    let r#in: TaskOutputIn = decode(input)?;
    let Some(tasks) = tc.and_then(|tc| tc.tasks.as_ref()) else {
        return Ok(errorf(NOT_ENABLED));
    };
    if r#in.task_id.is_empty() {
        return Ok(errorf("Error: task_id is required"));
    }
    let Some(mut info) = tasks.get(&r#in.task_id) else {
        return Ok(errorf(format!("Error: unknown task {:?}", r#in.task_id)));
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
    let out = match tasks.output(&r#in.task_id, r#in.max_bytes) {
        Ok(o) => o,
        Err(e) => return Ok(errorf(format!("Error: {e}"))),
    };
    let mut header = format!("[task {} | {}", info.id, info.status);
    if info.status == TASK_COMPLETED || info.status == TASK_FAILED {
        header.push_str(&format!(" | exit {}", info.exit_code));
    }
    header.push_str("]\n");
    header.push_str(&out);
    Ok(text(capture(tc, &header)))
}

/// Kills a running background task, or all of them.
pub fn new_task_stop() -> Tool {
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
        return errorf(NOT_ENABLED);
    };
    if r#in.task_id.is_empty() {
        let n = tasks.kill_all();
        return text(format!("Stopped {n} running task(s)."));
    }
    if tasks.kill(&r#in.task_id) {
        return text(format!("Stopped task {}.", r#in.task_id));
    }
    errorf(format!("Error: unknown task {:?}", r#in.task_id))
}
