//! Opt-in interactive PTY shell tools: shell_open, shell_send, shell_read, shell_close, shell_list.

use std::sync::Arc;
use std::time::Duration;

use noruma_llm::context::Ctx;
use noruma_permission::Decision;
use regex::bytes::Regex;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::bash::check_catastrophic;
use crate::input::decode_lenient;
use crate::schema::{Schema, any_strings, map, prop, s};
use crate::shell_session::{
    SESS_DEF_GRACE_MS, SESS_DEF_QUIET_MS, SESS_DEF_READ_BYTE, SESS_DEF_READ_LINE, SESS_WAIT_CAP_MS,
    fmt_exit, hex_to_bytes, interactive_shell_disabled_with, key_to_bytes,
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
    text: String,
    paste: String,
    prompt_regex: String,
    submit: bool,
    keys: Vec<String>,
    hex: Vec<String>,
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
            let a: SendIn = decode_lenient(input);
            if let Some(msg) = check_catastrophic(&a.text).or_else(|| check_catastrophic(&a.paste))
            {
                return Decision::deny(msg);
            }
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
    let mut payload: Vec<u8> = Vec::new();
    payload.extend_from_slice(a.text.as_bytes());
    if a.submit {
        payload.push(b'\r');
    }
    for k in &a.keys {
        match key_to_bytes(k) {
            Some(b) => payload.extend_from_slice(b),
            None => return error_result(format!("unknown key: {k}")),
        }
    }
    payload.extend_from_slice(&hex_to_bytes(&a.hex));
    if !a.paste.is_empty() {
        payload.extend_from_slice(b"\x1b[200~");
        payload.extend_from_slice(a.paste.as_bytes());
        payload.extend_from_slice(b"\x1b[201~");
    }
    if payload.is_empty() {
        return error_result("nothing to send (give at least one of text/submit/keys/hex/paste)");
    }
    if let Err(e) = sess.write_input(&payload) {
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
            ms(a.timeout_ms, SESS_WAIT_CAP_MS),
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
    sess.kill();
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
                _ => None,
            }
        }
        fn getwd(&self) -> std::io::Result<PathBuf> {
            std::env::current_dir()
        }
        fn environ(&self) -> Vec<(String, String)> {
            Vec::new()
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
}
