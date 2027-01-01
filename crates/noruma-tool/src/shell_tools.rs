//! Opt-in interactive PTY shell tools: shell_open, shell_send, shell_read, shell_close, shell_list.

use std::sync::Arc;
use std::time::Duration;

use noruma_llm::context::Ctx;
use noruma_permission::{Decision, ShellInput};
use regex::bytes::Regex;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::bash::check_catastrophic;
use crate::input::decode_lenient;
use crate::schema::{Schema, any_strings, map, prop, s};
use crate::shell_session::{
    SESS_DEF_GRACE_MS, SESS_DEF_QUIET_MS, SESS_DEF_READ_BYTE, SESS_DEF_READ_LINE, SESS_WAIT_CAP_MS,
    fmt_exit, interactive_shell_disabled_with,
};
use crate::sys::{OsSys, Sys};
use crate::task::Manager;
use crate::tool::{
    PermissionsFn, RunFn, Spec, Tool, ToolContext, ToolResult, build, constant, error_result,
    run_fn, text,
};

/// Returns the five interactive-shell tools.
#[must_use]
pub fn shell_session_tools() -> Vec<Tool> {
    shell_session_tools_with(Arc::new(OsSys))
}

/// [`shell_session_tools`] reading `AGENT_CORE_DISABLE_INTERACTIVE_SHELL` from `sys`.
#[must_use]
pub fn shell_session_tools_with(sys: Arc<dyn Sys>) -> Vec<Tool> {
    vec![
        shell_open_tool_with(Arc::clone(&sys)),
        shell_send_tool_with(Arc::clone(&sys)),
        shell_read_tool_with(Arc::clone(&sys)),
        shell_close_tool_with(Arc::clone(&sys)),
        shell_list_tool_with(sys),
    ]
}

fn sess_tool(
    name: &str,
    desc: &str,
    schema: Schema,
    read_only: bool,
    permissions: Option<PermissionsFn>,
    run: RunFn,
) -> Tool {
    build(Spec {
        name: name.into(),
        description: desc.into(),
        prompt: String::new(),
        schema: Some(schema),
        read_only: constant(read_only),
        concurrent: constant(false),
        permissions,
        run,
        raw_input: false,
    })
}

fn obj(props: Schema, required: &[&str]) -> Schema {
    let mut m = map([("type", s("object")), ("properties", Value::Object(props))]);
    if !required.is_empty() {
        m.insert("required".into(), any_strings(required));
    }
    m
}

fn str_prop(d: &str) -> Value {
    prop("string", d)
}

fn bool_prop(d: &str) -> Value {
    prop("boolean", d)
}

fn int_prop(d: &str) -> Value {
    prop("integer", d)
}

fn arr_str(d: &str) -> Value {
    Value::Object(map([
        ("type", s("array")),
        ("items", Value::Object(map([("type", s("string"))]))),
        ("description", s(d)),
    ]))
}

fn json_result(v: &Value) -> ToolResult {
    match serde_json::to_string(v) {
        Ok(s) => text(s),
        Err(e) => error_result(format!("marshal: {e}")),
    }
}

fn sess_manager<'a>(
    sys: &dyn Sys,
    tc: Option<&'a ToolContext>,
) -> Result<&'a Arc<Manager>, ToolResult> {
    if interactive_shell_disabled_with(sys) {
        return Err(error_result(
            "interactive shell is globally disabled (AGENT_CORE_DISABLE_INTERACTIVE_SHELL)",
        ));
    }
    tc.and_then(|tc| tc.tasks.as_ref()).ok_or_else(|| {
        error_result("interactive shell requires the background task manager (not enabled)")
    })
}

fn ms(v: i64, def: i64) -> Duration {
    let v = if v <= 0 { def } else { v }.min(SESS_WAIT_CAP_MS);
    Duration::from_millis(u64::try_from(v).unwrap_or(0))
}

const OPEN_DESC: &str = "Open a persistent PTY interactive session to run [interactive programs / programs that need a real TTY] (msfconsole / interactive ssh / mysql, python and other REPLs / password prompts / nc sessions); returns session_id. **Use Bash for one-shot, non-interactive commands.** mode: interactive = block until the first prompt / silence, then return the startup output; hands-free (default) = return immediately, then poll with shell_read; dispatch = return immediately, send a notification on completion; monitor = return immediately, watch for the watch keywords in the background and send a notification on a hit (the session does not end; it lives only within this run). Set prompt_regex (e.g. 'msf6? >\\s*$') to detect completion precisely. Always shell_close when done.";

#[derive(Deserialize, Default)]
#[serde(default)]
struct OpenIn {
    command: String,
    mode: String,
    prompt_regex: String,
    watch: Vec<String>,
    rows: i64,
    cols: i64,
    quiet_ms: i64,
    startup_grace_ms: i64,
}

#[must_use]
pub fn shell_open_tool() -> Tool {
    shell_open_tool_with(Arc::new(OsSys))
}

#[must_use]
pub fn shell_open_tool_with(sys: Arc<dyn Sys>) -> Tool {
    let schema = obj(
        map([
            (
                "command",
                str_prop(
                    "interactive program to run, e.g. 'msfconsole -q' / 'ssh user@host' / 'python3'",
                ),
            ),
            (
                "mode",
                str_prop("interactive | hands-free (default) | dispatch | monitor"),
            ),
            (
                "watch",
                arr_str(
                    "required in monitor mode: array of keywords/regexes to watch; a hit on any of them in the output sends a notification (each is reported only once)",
                ),
            ),
            (
                "prompt_regex",
                str_prop(
                    "optional: prompt regex that marks a command as complete (matched against the end of the output)",
                ),
            ),
            ("rows", int_prop("optional: PTY rows (default 24)")),
            ("cols", int_prop("optional: PTY columns (default 80)")),
            (
                "quiet_ms",
                int_prop("optional: milliseconds of silence that count as complete (default 8000)"),
            ),
            (
                "startup_grace_ms",
                int_prop(
                    "optional: startup grace in milliseconds, during which silence detection does not trigger (default 15000)",
                ),
            ),
        ]),
        &["command"],
    );
    sess_tool(
        "shell_open",
        OPEN_DESC,
        schema,
        false,
        Some(Arc::new(|_, input: &RawValue, _| {
            let a: OpenIn = decode_lenient(input);
            if let Some(msg) = check_catastrophic(&a.command) {
                return Decision::deny(msg);
            }
            Decision::ask(format!("open interactive shell: {}", a.command))
        })),
        run_fn(move |ctx, input, tc| {
            let sys = Arc::clone(&sys);
            Box::pin(async move { Ok(shell_open(sys.as_ref(), ctx, input, tc).await) })
        }),
    )
}

async fn shell_open(
    sys: &dyn Sys,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> ToolResult {
    let m = match sess_manager(sys, tc) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let a: OpenIn = decode_lenient(input);
    if a.command.is_empty() {
        return error_result("command is required");
    }
    let mode = if a.mode.is_empty() {
        "hands-free".to_owned()
    } else {
        a.mode.clone()
    };
    if !matches!(
        mode.as_str(),
        "hands-free" | "interactive" | "dispatch" | "monitor"
    ) {
        return error_result("mode must be interactive | hands-free | dispatch | monitor");
    }
    let mut watch = Vec::new();
    if mode == "monitor" {
        if a.watch.is_empty() {
            return error_result("monitor mode requires watch (the keywords/regexes to watch)");
        }
        for w in &a.watch {
            match Regex::new(w) {
                Ok(re) => watch.push(re),
                Err(e) => return error_result(format!("invalid watch regex {w}: {e}")),
            }
        }
    }
    let mut pr = None;
    if !a.prompt_regex.is_empty() {
        match Regex::new(&a.prompt_regex) {
            Ok(re) => pr = Some(re),
            Err(e) => return error_result(format!("invalid prompt_regex: {e}")),
        }
    }
    let (work_dir, env, sb) = tc.map_or((None, &[][..], None), |tc| {
        (
            tc.working_dir.as_deref(),
            tc.env.as_slice(),
            tc.sandbox.as_ref(),
        )
    });
    let sess = match m.open_session(
        &a.command,
        work_dir,
        env,
        sb,
        a.rows,
        a.cols,
        &mode,
        pr.clone(),
    ) {
        Ok(s) => s,
        Err(e) => return error_result(format!("failed to open session: {e}")),
    };
    let (quiet, grace) = (
        ms(a.quiet_ms, SESS_DEF_QUIET_MS),
        ms(a.startup_grace_ms, SESS_DEF_GRACE_MS),
    );
    match mode.as_str() {
        "interactive" => {
            let by = sess
                .wait_complete(
                    ctx,
                    0,
                    quiet,
                    grace,
                    ms(0, SESS_WAIT_CAP_MS),
                    pr.as_ref(),
                    b"",
                )
                .await;
            let (out, cur, _) = sess.read_since(0, 0, SESS_DEF_READ_BYTE * 4, false);
            json_result(&json!({
                "session_id": sess.id,
                "state": sess.state(),
                "done_by": by,
                "output": String::from_utf8_lossy(&out),
                "cursor": cur,
                "running": sess.running(),
            }))
        }
        "dispatch" => {
            let (m2, s2) = (Arc::clone(m), Arc::clone(&sess));
            tokio::spawn(async move {
                m2.dispatch_waiter(s2, quiet, grace, ms(0, SESS_WAIT_CAP_MS))
                    .await
            });
            json_result(&json!({
                "session_id": sess.id,
                "state": "running",
                "dispatched": true,
            }))
        }
        "monitor" => {
            let n = i64::try_from(watch.len()).unwrap_or(i64::MAX);
            let (m2, s2) = (Arc::clone(m), Arc::clone(&sess));
            tokio::spawn(async move { m2.monitor_waiter(s2, watch).await });
            json_result(&json!({
                "session_id": sess.id,
                "state": "running",
                "monitoring": n,
            }))
        }
        _ => json_result(&json!({
            "session_id": sess.id,
            "state": "running",
        })),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct SendIn {
    session_id: String,
    prompt_regex: String,
    wait: Option<bool>,
    quiet_ms: i64,
    timeout_ms: i64,
}

#[must_use]
pub fn shell_send_tool() -> Tool {
    shell_send_tool_with(Arc::new(OsSys))
}

#[must_use]
pub fn shell_send_tool_with(sys: Arc<dyn Sys>) -> Tool {
    let schema = obj(
        map([
            (
                "session_id",
                str_prop("session id (returned by shell_open)"),
            ),
            ("text", str_prop("text to type (no automatic Enter)")),
            (
                "submit",
                bool_prop("whether to append Enter after the text to execute it"),
            ),
            (
                "keys",
                arr_str("named keys: ctrl+c/ctrl+d/tab/enter/esc/up/down/left/right/..."),
            ),
            (
                "hex",
                arr_str("raw bytes in hex, e.g. ['0x1b','0x5b','0x41']"),
            ),
            (
                "paste",
                str_prop(
                    "multi-line paste (bracketed paste, does not trigger line-by-line execution)",
                ),
            ),
            (
                "wait",
                bool_prop(
                    "whether to wait synchronously for the command to complete (default true)",
                ),
            ),
            (
                "prompt_regex",
                str_prop("optional: overrides the session's default completion prompt"),
            ),
            (
                "quiet_ms",
                int_prop("optional: silence threshold in milliseconds (default 8000)"),
            ),
            (
                "timeout_ms",
                int_prop("optional: hard timeout for wait in milliseconds (default 120000)"),
            ),
        ]),
        &["session_id"],
    );
    sess_tool(
        "shell_send",
        "Send input to an interactive session: text/submit/keys/hex/paste can be combined and are sent in the order they appear (see each field for its meaning). wait=true (default) waits for the command to complete and returns the incremental output.",
        schema,
        false,
        Some(Arc::new(|_, input: &RawValue, _| {
            let typed = decode_lenient::<ShellInput>(input).to_typed_text();
            if let Some(msg) = check_catastrophic(&typed) {
                return Decision::deny(msg);
            }
            let a: SendIn = decode_lenient(input);
            Decision::ask(format!(
                "send input to interactive shell session {}",
                a.session_id
            ))
        })),
        run_fn(move |ctx, input, tc| {
            let sys = Arc::clone(&sys);
            Box::pin(async move { Ok(shell_send(sys.as_ref(), ctx, input, tc).await) })
        }),
    )
}

async fn shell_send(
    sys: &dyn Sys,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> ToolResult {
    let m = match sess_manager(sys, tc) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let a: SendIn = decode_lenient(input);
    let Some(sess) = m.session(&a.session_id) else {
        return error_result(format!("session not found: {}", a.session_id));
    };
    if !sess.running() {
        return error_result(format!(
            "session has ended (exit {}); use shell_read to read the tail of the output, or shell_close",
            fmt_exit(sess.exit())
        ));
    }
    let override_pr = if a.prompt_regex.is_empty() {
        None
    } else {
        match Regex::new(&a.prompt_regex) {
            Ok(re) => Some(re),
            Err(e) => return error_result(format!("invalid prompt_regex: {e}")),
        }
    };
    let before = sess.total();
    let payload = match decode_lenient::<ShellInput>(input).to_bytes() {
        Ok(p) => p,
        Err(e) => return error_result(e.to_string()),
    };
    if payload.is_empty() {
        return error_result("nothing to send (give at least one of text/submit/keys/hex/paste)");
    }
    let timeout = ms(a.timeout_ms, SESS_WAIT_CAP_MS);
    if let Err(e) = sess.write_input(ctx, &payload, timeout).await {
        return error_result(format!("write failed: {e}"));
    }
    let sent = i64::try_from(payload.len()).unwrap_or(i64::MAX);
    if !a.wait.unwrap_or(true) {
        return json_result(&json!({
            "session_id": sess.id,
            "sent": sent,
            "running": sess.running(),
        }));
    }
    let pr = override_pr.as_ref().or(sess.prompt.as_ref());
    let by = sess
        .wait_complete(
            ctx,
            before,
            ms(a.quiet_ms, SESS_DEF_QUIET_MS),
            Duration::ZERO,
            timeout,
            pr,
            b"",
        )
        .await;
    let (out, cur, omitted) = sess.read_since(before, 0, SESS_DEF_READ_BYTE, false);
    json_result(&json!({
        "session_id": sess.id,
        "output": String::from_utf8_lossy(&out),
        "done_by": by,
        "cursor": cur,
        "running": sess.running(),
        "omitted": omitted,
    }))
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ReadIn {
    session_id: String,
    view: String,
    since_cursor: Option<i64>,
    max_lines: i64,
    max_bytes: i64,
    drain: bool,
}

#[must_use]
pub fn shell_read_tool() -> Tool {
    shell_read_tool_with(Arc::new(OsSys))
}

#[must_use]
pub fn shell_read_tool_with(sys: Arc<dyn Sys>) -> Tool {
    let schema = obj(
        map([
            ("session_id", str_prop("session id")),
            ("view", str_prop("stream (default) | screen")),
            (
                "since_cursor",
                int_prop(
                    "stream: read after this cursor; if omitted, continue from the session's internal cursor",
                ),
            ),
            (
                "max_lines",
                int_prop("stream: maximum lines to return (default 200)"),
            ),
            (
                "max_bytes",
                int_prop("stream: maximum bytes to return (default 8192)"),
            ),
            (
                "drain",
                bool_prop(
                    "stream: true = return the whole raw stream since the last read (ignores the limits)",
                ),
            ),
        ]),
        &["session_id"],
    );
    sess_tool(
        "shell_read",
        "Read an interactive session's output (sends no input). view=stream (default): the incremental raw stream (preferred for streaming output; continues from the last read, drain returns everything); view=screen: a full-screen vt snapshot (suited to full-screen programs such as vim/htop).",
        schema,
        true,
        Some(Arc::new(|_, _, _| Decision::allow())),
        run_fn(move |_, input, tc| {
            let sys = Arc::clone(&sys);
            Box::pin(async move { Ok(shell_read(sys.as_ref(), input, tc)) })
        }),
    )
}

fn shell_read(sys: &dyn Sys, input: &RawValue, tc: Option<&ToolContext>) -> ToolResult {
    let m = match sess_manager(sys, tc) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let a: ReadIn = decode_lenient(input);
    let Some(sess) = m.session(&a.session_id) else {
        return error_result(format!("session not found: {}", a.session_id));
    };
    if a.view == "screen" {
        let sc = sess.screen();
        return json_result(&json!({
            "view": "screen",
            "screen": String::from_utf8_lossy(&sc.grid),
            "rows": sc.rows,
            "cols": sc.cols,
            "cursor": { "row": sc.cur_y, "col": sc.cur_x },
            "running": sess.running(),
        }));
    }
    let from = a.since_cursor.unwrap_or_else(|| sess.read_cursor());
    let max_lines = if a.max_lines <= 0 {
        SESS_DEF_READ_LINE
    } else {
        a.max_lines
    };
    let max_bytes = if a.max_bytes <= 0 {
        SESS_DEF_READ_BYTE
    } else {
        a.max_bytes
    };
    let (out, cur, omitted) = sess.read_since(from, max_lines, max_bytes, a.drain);
    sess.set_read_cursor(cur);
    let mut res = Map::new();
    res.insert("view".into(), Value::String("stream".into()));
    res.insert(
        "output".into(),
        Value::String(String::from_utf8_lossy(&out).into_owned()),
    );
    res.insert("cursor".into(), Value::from(cur));
    res.insert("running".into(), Value::Bool(sess.running()));
    res.insert("omitted".into(), Value::Bool(omitted));
    if let Some(ec) = sess.exit() {
        res.insert("exit_code".into(), Value::from(ec));
    }
    json_result(&Value::Object(res))
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct SessionIn {
    session_id: String,
}

#[must_use]
pub fn shell_close_tool() -> Tool {
    shell_close_tool_with(Arc::new(OsSys))
}

#[must_use]
pub fn shell_close_tool_with(sys: Arc<dyn Sys>) -> Tool {
    sess_tool(
        "shell_close",
        "Close an interactive session (kills the process and releases the PTY).",
        obj(
            map([("session_id", str_prop("session id"))]),
            &["session_id"],
        ),
        false,
        Some(Arc::new(|_, _, _| Decision::allow())),
        run_fn(move |_, input, tc| {
            let sys = Arc::clone(&sys);
            Box::pin(async move { Ok(shell_close(sys.as_ref(), input, tc)) })
        }),
    )
}

fn shell_close(sys: &dyn Sys, input: &RawValue, tc: Option<&ToolContext>) -> ToolResult {
    let m = match sess_manager(sys, tc) {
        Ok(m) => m,
        Err(r) => return r,
    };
    let a: SessionIn = decode_lenient(input);
    let Some(sess) = m.session(&a.session_id) else {
        return error_result(format!("session not found: {}", a.session_id));
    };
    let ec = sess.exit();
    m.close_session(&sess);
    m.remove_session(&a.session_id);
    json_result(&json!({
        "closed": a.session_id,
        "exit_code": ec,
    }))
}

#[must_use]
pub fn shell_list_tool() -> Tool {
    shell_list_tool_with(Arc::new(OsSys))
}

#[must_use]
pub fn shell_list_tool_with(sys: Arc<dyn Sys>) -> Tool {
    sess_tool(
        "shell_list",
        "List all current interactive sessions and their status.",
        obj(map([]), &[]),
        true,
        Some(Arc::new(|_, _, _| Decision::allow())),
        run_fn(move |_, _, tc| {
            let sys = Arc::clone(&sys);
            Box::pin(async move { Ok(shell_list(sys.as_ref(), tc)) })
        }),
    )
}

fn shell_list(sys: &dyn Sys, tc: Option<&ToolContext>) -> ToolResult {
    let m = match sess_manager(sys, tc) {
        Ok(m) => m,
        Err(r) => return r,
    };
    m.reap_sessions();
    let out: Vec<Value> = m
        .sessions()
        .iter()
        .map(|sess| {
            json!({
                "session_id": sess.id,
                "command": sess.command,
                "state": sess.state(),
                "mode": sess.mode,
                "idle_ms": sess.idle_ms(),
            })
        })
        .collect();
    json_result(&json!({ "sessions": out }))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    struct TestSys {
        tmp: PathBuf,
        disabled: bool,
    }

    impl Sys for TestSys {
        fn getenv(&self, key: &str) -> Option<String> {
            match key {
                "TMPDIR" => Some(self.tmp.to_string_lossy().into_owned()),
                "AGENT_CORE_DISABLE_INTERACTIVE_SHELL" if self.disabled => Some("1".into()),
                "PATH" => OsSys.getenv(key),
                _ => None,
            }
        }
        fn getwd(&self) -> std::io::Result<PathBuf> {
            std::env::current_dir()
        }
        fn environ(&self) -> Vec<(String, String)> {
            OsSys.environ()
        }
    }

    fn sys(name: &str, disabled: bool) -> Arc<dyn Sys> {
        Arc::new(TestSys {
            tmp: std::env::temp_dir()
                .join(format!("noruma-tool-{}-shell-{name}", std::process::id())),
            disabled,
        })
    }

    fn raw(s: &str) -> Box<RawValue> {
        RawValue::from_string(s.to_owned()).unwrap()
    }

    async fn call(t: &Tool, input: &str, tc: Option<&ToolContext>) -> ToolResult {
        t.call(&Ctx::background(), &raw(input), tc).await.unwrap()
    }

    /// Runs `f` with a [`ToolContext`] holding a fresh task manager, then cleans up.
    async fn with_manager<F>(name: &str, f: F)
    where
        F: AsyncFnOnce(&[Tool], &ToolContext),
    {
        let tmp = std::env::temp_dir().join(format!("noruma-tool-{}-{name}", std::process::id()));
        let s: Arc<dyn Sys> = Arc::new(TestSys {
            tmp: tmp.clone(),
            disabled: false,
        });
        let m = Arc::new(Manager::new_with(Arc::clone(&s), "w").expect("manager"));
        let tc = ToolContext {
            tasks: Some(Arc::clone(&m)),
            ..ToolContext::default()
        };
        let tools = shell_session_tools_with(s);
        f(&tools, &tc).await;
        m.cleanup();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn tool_set_names_and_read_only() {
        let tools = shell_session_tools_with(sys("names", false));
        let names: Vec<&str> = tools.iter().map(|t| t.name()).collect();
        assert_eq!(
            names,
            [
                "shell_open",
                "shell_send",
                "shell_read",
                "shell_close",
                "shell_list"
            ]
        );
        let input = raw("{}");
        let ro: Vec<bool> = tools.iter().map(|t| t.is_read_only(&input)).collect();
        assert_eq!(ro, [false, false, true, false, true]);
        assert_eq!(
            tools[0].input_schema().unwrap()["required"],
            serde_json::json!(["command"])
        );
    }

    #[tokio::test]
    async fn disabled_env_blocks_all() {
        for t in shell_session_tools_with(sys("disabled", true)) {
            let r = call(&t, r#"{"command":"x","session_id":"s"}"#, None).await;
            assert!(r.is_error, "{}", t.name());
            assert_eq!(
                r.flatten(),
                "interactive shell is globally disabled (AGENT_CORE_DISABLE_INTERACTIVE_SHELL)"
            );
        }
    }

    #[tokio::test]
    async fn no_manager() {
        for t in shell_session_tools_with(sys("nomgr", false)) {
            let r = call(&t, r#"{"command":"x","session_id":"s"}"#, None).await;
            assert!(r.is_error, "{}", t.name());
            assert_eq!(
                r.flatten(),
                "interactive shell requires the background task manager (not enabled)"
            );
        }
    }

    #[tokio::test]
    async fn open_validation_order() {
        with_manager("open", async |tools, tc| {
            let open = &tools[0];
            let cases = [
                ("{}", "command is required"),
                (
                    r#"{"command":"x","mode":"bogus"}"#,
                    "mode must be interactive | hands-free | dispatch | monitor",
                ),
                (
                    r#"{"command":"x","mode":"monitor"}"#,
                    "monitor mode requires watch (the keywords/regexes to watch)",
                ),
            ];
            for (input, want) in cases {
                let r = call(open, input, Some(tc)).await;
                assert!(r.is_error, "{input}");
                assert_eq!(r.flatten(), want, "{input}");
            }
            let r = call(
                open,
                r#"{"command":"x","mode":"monitor","watch":["("]}"#,
                Some(tc),
            )
            .await;
            assert!(r.is_error);
            assert!(
                r.flatten().starts_with("invalid watch regex ("),
                "{}",
                r.flatten()
            );
            let r = call(open, r#"{"command":"x","prompt_regex":"["}"#, Some(tc)).await;
            assert!(r.is_error);
            assert!(
                r.flatten().starts_with("invalid prompt_regex:"),
                "{}",
                r.flatten()
            );
        })
        .await;
    }

    #[tokio::test]
    async fn unknown_session_and_empty_list() {
        with_manager("unknown", async |tools, tc| {
            for t in &tools[1..4] {
                let r = call(t, r#"{"session_id":"nope"}"#, Some(tc)).await;
                assert!(r.is_error, "{}", t.name());
                assert_eq!(r.flatten(), "session not found: nope", "{}", t.name());
            }
            let r = call(&tools[4], "{}", Some(tc)).await;
            assert!(!r.is_error);
            assert_eq!(r.flatten(), r#"{"sessions":[]}"#);
        })
        .await;
    }

    #[test]
    fn ms_defaults() {
        assert_eq!(ms(0, 8000), Duration::from_secs(8));
        assert_eq!(ms(-5, 8000), Duration::from_secs(8));
        assert_eq!(ms(250, 8000), Duration::from_millis(250));
        assert_eq!(
            ms(i64::MAX, 8000),
            Duration::from_millis(SESS_WAIT_CAP_MS as u64)
        );
    }

    #[test]
    fn shell_open_and_send_require_permissions_and_block_catastrophic() {
        use noruma_permission::Behavior;
        use noruma_permission::pipeline::Context as PermissionContext;

        let tools = shell_session_tools_with(sys("perm", false));
        let (open, send) = (&tools[0], &tools[1]);
        let ctx = Ctx::background();
        let pc = PermissionContext::default();
        assert_eq!(
            open.check_permissions(&ctx, &raw(r#"{"command":"python3"}"#), &pc)
                .behavior,
            Behavior::Ask
        );
        assert_eq!(
            open.check_permissions(&ctx, &raw(r#"{"command":"rm -rf /"}"#), &pc)
                .behavior,
            Behavior::Deny
        );
        assert_eq!(
            send.check_permissions(&ctx, &raw(r#"{"session_id":"sh_1","text":"ls"}"#), &pc)
                .behavior,
            Behavior::Ask
        );
        assert_eq!(
            send.check_permissions(
                &ctx,
                &raw(r#"{"session_id":"sh_1","text":"rm -rf /"}"#),
                &pc
            )
            .behavior,
            Behavior::Deny
        );
    }

    async fn until(what: &str, f: impl Fn() -> bool) {
        for _ in 0..100 {
            if f() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("timed out: {what}");
    }

    async fn json(t: &Tool, input: serde_json::Value, tc: &ToolContext) -> Value {
        let r = call(t, &input.to_string(), Some(tc)).await;
        assert!(!r.is_error, "{}", r.flatten());
        serde_json::from_str(&r.flatten()).unwrap()
    }

    /// Pasting more than the terminal takes into a program that does not read returns.
    #[test]
    fn send_to_a_program_that_does_not_read_ends() {
        let (tx, rx) = std::sync::mpsc::channel();
        let (id_tx, id_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(with_manager("noread", async |tools, tc| {
                let o = json(&tools[0], json!({"command": "stty raw -echo; sleep 60"}), tc).await;
                id_tx.send(tc.tasks.clone().unwrap()).unwrap();
                tokio::time::sleep(Duration::from_millis(500)).await;
                let r = call(
                    &tools[1],
                    &json!({"session_id": o["session_id"], "paste": "x".repeat(1 << 20), "timeout_ms": 1000}).to_string(),
                    Some(tc),
                )
                .await;
                tx.send((r.is_error, r.flatten())).unwrap();
            }));
        });
        let m = id_rx.recv().unwrap();
        let got = rx.recv_timeout(Duration::from_secs(8));
        m.close_all_sessions();
        let _ = worker.join();
        let (is_error, msg) = got.expect("shell_send returns after its timeout");
        assert!(is_error && msg.contains("not reading its input"), "{msg}");
    }

    #[tokio::test]
    async fn large_paste_reaches_a_reading_program() {
        with_manager("paste", async |tools, tc| {
            let o = json(
                &tools[0],
                json!({"command": "stty raw -echo; echo ready; head -c 300012 | wc -c; sleep 60"}),
                tc,
            )
            .await;
            let m = tc.tasks.clone().unwrap();
            let s = m.session(o["session_id"].as_str().unwrap()).unwrap();
            until("ready", || s.total() >= 6).await;
            let r = json(
                &tools[1],
                json!({"session_id": s.id, "paste": "x".repeat(300_000), "prompt_regex": "300012"}),
                tc,
            )
            .await;
            assert_eq!(r["done_by"], "prompt", "{r}");
        })
        .await;
    }

    // Block the current-thread runtime so the watcher cannot scan a partial burst.
    fn wait_for_output(session: &crate::shell_session::PtySession, bytes: i64) {
        for _ in 0..1000 {
            if session.total() >= bytes {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("only {} of {bytes} bytes arrived", session.total());
    }

    async fn monitor_note(m: &Manager) -> String {
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let changed = m.inner.changed.notified();
                let mut notes = m.drain_notifications();
                if let Some(note) = notes.pop() {
                    assert!(notes.is_empty(), "extra notifications: {notes:?}");
                    return note.summary;
                }
                changed.await;
            }
        })
        .await
        .expect("monitor notification")
    }

    /// Output printed before the watcher runs counts, however quiet the program is afterwards.
    #[tokio::test]
    async fn monitor_reports_a_match_printed_at_once() {
        with_manager("monitor", async |tools, tc| {
            let m = tc.tasks.clone().unwrap();
            for i in 0..10 {
                let opened = json(
                    &tools[0],
                    json!({"command": format!("echo LISTENING{i}; sleep 60"), "mode": "monitor", "watch": [format!("LISTENING{i}")]}),
                    tc,
                )
                .await;
                let s = m.session(opened["session_id"].as_str().unwrap()).unwrap();
                wait_for_output(&s, 10);
                let note = monitor_note(&m).await;
                assert!(note.contains(&format!("matched /LISTENING{i}/")), "{note}");
            }
        })
        .await;
    }

    /// A match followed by more output than the old 8 KB look-back is still found.
    #[tokio::test]
    async fn monitor_finds_a_match_inside_a_burst() {
        with_manager("burst", async |tools, tc| {
            let m = tc.tasks.clone().unwrap();
            let opened = json(
                &tools[0],
                json!({"command": "read -r line; echo NEEDLE; seq 1 20000; sleep 60", "mode": "monitor", "watch": ["NEEDLE"]}),
                tc,
            )
            .await;
            let s = m.session(opened["session_id"].as_str().unwrap()).unwrap();
            tokio::task::yield_now().await;
            s.write_input(&Ctx::background(), b"\n", Duration::from_secs(2))
                .await
                .expect("release burst");
            // 88,894 digits and 20,000 CRLFs, plus the match.
            wait_for_output(&s, 128_902);
            let note = monitor_note(&m).await;
            assert!(note.contains("NEEDLE\r\n1\r\n"), "{note}");
        })
        .await;
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn background_jobs_of_a_closed_shell_end_when_the_host_says_so() {
        with_manager("jobs", async |tools, tc| {
            let o = json(
                &tools[0],
                json!({"command": "PS1='$ ' bash --norc --noprofile -i"}),
                tc,
            )
            .await;
            let r = json(
                &tools[1],
                json!({"session_id": o["session_id"], "text": "sleep 120 & echo pid=$!=", "submit": true, "prompt_regex": "pid=\\d+=", "quiet_ms": 3000}),
                tc,
            )
            .await;
            let out = r["output"].as_str().unwrap();
            let pid: u32 = regex::Regex::new(r"pid=(\d+)=").unwrap().captures(out).expect(out)[1]
                .parse()
                .unwrap();
            assert!(crate::process::alive(pid));
            json(&tools[3], json!({"session_id": o["session_id"]}), tc).await;
            let m = tc.tasks.clone().unwrap();
            m.cleanup();
            assert!(crate::process::alive(pid), "a job started with & outlives its shell");
            assert_eq!(m.kill_left_behind(), 1);
            until("job killed", || !crate::process::alive(pid)).await;
        })
        .await;
    }

    /// The program is gone although something it started keeps the terminal open.
    #[tokio::test]
    async fn exit_is_reported_while_a_child_holds_the_terminal() {
        with_manager("held", async |tools, tc| {
            let o = json(
                &tools[0],
                json!({"command": "trap '' HUP; sleep 120 & echo pid=$!=; exit 3"}),
                tc,
            )
            .await;
            let m = tc.tasks.clone().unwrap();
            let s = m.session(o["session_id"].as_str().unwrap()).unwrap();
            until("exit seen", || !s.running()).await;
            let r = json(&tools[2], json!({"session_id": s.id}), tc).await;
            assert_eq!((&r["exit_code"], &r["running"]), (&json!(3), &json!(false)));
            let pid: u32 = r["output"]
                .as_str()
                .unwrap()
                .split('=')
                .nth(1)
                .unwrap()
                .parse()
                .unwrap();
            json(&tools[3], json!({"session_id": s.id}), tc).await;
            until("child killed", || !crate::process::alive(pid)).await;
        })
        .await;
    }

    #[tokio::test]
    async fn read_does_not_split_a_character() {
        with_manager("utf8", async |tools, tc| {
            let o = json(
                &tools[0],
                json!({"command": "stty raw -echo; printf 'a\\346\\227'; sleep 1; printf '\\245b'; sleep 60"}),
                tc,
            )
            .await;
            let id = o["session_id"].clone();
            let m = tc.tasks.clone().unwrap();
            let s = m.session(id.as_str().unwrap()).unwrap();
            until("first part", || s.total() >= 3).await;
            let a = json(&tools[2], json!({"session_id": id}), tc).await;
            until("second part", || s.total() >= 5).await;
            let b = json(&tools[2], json!({"session_id": id}), tc).await;
            assert_eq!((&a["output"], &b["output"]), (&json!("a"), &json!("\u{65e5}b")));
            let sc = json(&tools[2], json!({"session_id": id, "view": "screen"}), tc).await;
            assert!(sc["screen"].as_str().unwrap().starts_with("a\u{65e5}b\n"), "{sc}");
        })
        .await;
    }

    #[tokio::test]
    async fn screen_keeps_a_character_split_between_reads() {
        with_manager("utf8-screen", async |tools, tc| {
            let o = json(
                &tools[0],
                json!({"command": "stty raw -echo; printf 'a'; sleep 0.5; printf '\\346\\227'; sleep 0.5; printf '\\245b'; sleep 60"}),
                tc,
            )
            .await;
            let id = o["session_id"].clone();
            let m = tc.tasks.clone().unwrap();
            let s = m.session(id.as_str().unwrap()).unwrap();
            // The emulator exists from here on and is fed read by read.
            json(&tools[2], json!({"session_id": id, "view": "screen"}), tc).await;
            until("all output", || s.total() >= 5).await;
            let sc = json(&tools[2], json!({"session_id": id, "view": "screen"}), tc).await;
            assert!(sc["screen"].as_str().unwrap().starts_with("a\u{65e5}b\n"), "{sc}");
        })
        .await;
    }

    #[tokio::test]
    async fn read_gets_past_bytes_that_are_not_text() {
        with_manager("binary", async |tools, tc| {
            let o = json(
                &tools[0],
                json!({"command": "stty raw -echo; head -c 20000 /dev/zero | tr '\\0' '\\252'; echo end; sleep 60"}),
                tc,
            )
            .await;
            let id = o["session_id"].clone();
            let m = tc.tasks.clone().unwrap();
            let s = m.session(id.as_str().unwrap()).unwrap();
            until("all output", || s.total() >= 20_004).await;
            let mut last = String::new();
            for _ in 0..6 {
                last = json(&tools[2], json!({"session_id": id}), tc).await["output"]
                    .as_str()
                    .unwrap()
                    .to_owned();
                if last.contains("end") {
                    break;
                }
            }
            assert!(last.contains("end"), "never got past the binary part");
        })
        .await;
    }

    #[tokio::test]
    async fn waiting_sessions_are_not_reaped() {
        with_manager("reap", async |tools, tc| {
            let m = tc.tasks.clone().unwrap();
            let watched = json(
                &tools[0],
                json!({"command": "sleep 60", "mode": "monitor", "watch": ["connect"]}),
                tc,
            )
            .await;
            let used = json(&tools[0], json!({"command": "sleep 60"}), tc).await;
            let idle = json(&tools[0], json!({"command": "sleep 60"}), tc).await;
            for o in [&watched, &used, &idle] {
                m.session(o["session_id"].as_str().unwrap())
                    .unwrap()
                    .backdate(Duration::from_secs(31 * 60));
            }
            json(&tools[2], json!({"session_id": used["session_id"]}), tc).await;
            let left: Vec<String> = json(&tools[4], json!({}), tc).await["sessions"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s["session_id"].as_str().unwrap().to_owned())
                .collect();
            assert_eq!(
                left,
                [
                    watched["session_id"].as_str().unwrap(),
                    used["session_id"].as_str().unwrap()
                ]
            );
        })
        .await;
    }

    /// The safety floor reads what reaches the shell, whatever fields it is spread over.
    #[test]
    fn send_checks_every_field_that_is_typed() {
        use noruma_permission::Behavior;
        use noruma_permission::pipeline::Context as PermissionContext;

        let send = &shell_session_tools_with(sys("perm-fields", false))[1];
        let hex: Vec<String> = "rm -rf /\r".bytes().map(|b| format!("0x{b:02x}")).collect();
        for (input, want) in [
            (json!({"hex": hex}), Behavior::Deny),
            (json!({"text": "rm -r", "paste": "f /\n"}), Behavior::Deny),
            (
                json!({"text": "rm -rf", "keys": ["space"], "hex": ["2f"], "submit": false}),
                Behavior::Deny,
            ),
            (
                json!({"text": "rm -rf /tmp/x", "submit": true}),
                Behavior::Ask,
            ),
        ] {
            let d = send.check_permissions(
                &Ctx::background(),
                &raw(&input.to_string()),
                &PermissionContext::default(),
            );
            assert_eq!(d.behavior, want, "{input}");
        }
    }

    /// The bytes of one call with every field, in the documented order.
    #[tokio::test]
    async fn send_writes_the_fields_in_order() {
        with_manager("fields", async |tools, tc| {
            let o = json(
                &tools[0],
                json!({"command": "stty raw -echo; echo ready; head -c 21 | od -An -c; sleep 60"}),
                tc,
            )
            .await;
            let m = tc.tasks.clone().unwrap();
            let s = m.session(o["session_id"].as_str().unwrap()).unwrap();
            until("ready", || s.total() >= 6).await;
            let r = json(
                &tools[1],
                json!({"session_id": s.id, "text": "ab", "submit": true, "keys": ["tab", "up"], "hex": ["0x41"], "paste": "p", "prompt_regex": r"1\s+~"}),
                tc,
            )
            .await;
            assert_eq!(r["sent"], Value::Null);
            let out: Vec<&str> = r["output"].as_str().unwrap().split_whitespace().collect();
            assert_eq!(
                out.join(" "),
                r"a b \r \t 033 [ A A 033 [ 2 0 0 ~ p 033 [ 2 0 1 ~",
                "{r}"
            );
        })
        .await;
    }
}
