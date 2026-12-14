//! Scripted-adapter tests: a fake DAP adapter over `tokio::io::duplex` drives the real tool.

use std::sync::atomic::AtomicBool;

use super::*;

use noruma_permission::{Behavior, Context as PermissionContext};
use serde_json::value::RawValue;
use tokio::io::{BufReader, duplex, split};

use crate::framing::{read_message, write_message};

type Handler = Box<dyn FnMut(&Value) -> Option<Vec<Value>> + Send>;
type Log = Arc<Mutex<Vec<Value>>>;

fn resp(req: &Value, body: &Value) -> Value {
    json!({"type": "response", "seq": 0, "request_seq": req["seq"], "command": req["command"], "success": true, "body": body})
}

fn event(name: &str, body: &Value) -> Value {
    json!({"type": "event", "seq": 0, "event": name, "body": body})
}

/// An adapter that stops on entry at `0x104003f50` and never stops after `continue`.
fn standard(req: &Value) -> Option<Vec<Value>> {
    let ok = |body: Value| Some(vec![resp(req, &body)]);
    match req["command"].as_str().unwrap_or("") {
        "initialize" => Some(vec![
            resp(
                req,
                &json!({"supportsConfigurationDoneRequest": true, "supportsInstructionBreakpoints": true, "supportsModulesRequest": true}),
            ),
            event("initialized", &json!({})),
        ]),
        "configurationDone" => Some(vec![
            resp(req, &json!({})),
            event("stopped", &json!({"reason": "entry", "threadId": 1})),
        ]),
        "stackTrace" => ok(
            json!({"stackFrames": [{"id": 1, "name": "main", "line": 0, "column": 0, "instructionPointerReference": "0x104003f50"}]}),
        ),
        "modules" => {
            ok(json!({"modules": [{"id": 1, "name": "target", "addressRange": "0x104000000"}]}))
        }
        "threads" => ok(json!({"threads": [{"id": 1, "name": "main"}]})),
        "setInstructionBreakpoints" => {
            let n = req["arguments"]["breakpoints"]
                .as_array()
                .map_or(0, Vec::len);
            ok(json!({"breakpoints": vec![json!({"verified": true}); n]}))
        }
        _ => ok(json!({})),
    }
}

struct Harness {
    tool: Tool,
    log: Log,
    dir: PathBuf,
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Harness {
    fn new(name: &str, handler: Handler) -> Harness {
        let dir = std::env::temp_dir().join(format!("noruma-dap-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("temp dir");
        let opts = DebugOptions {
            adapters: BTreeMap::from([(
                "lldb-dap".to_owned(),
                AdapterSpec {
                    command: "/bin/sh".into(),
                    ..AdapterSpec::default()
                },
            )]),
            ..DebugOptions::default()
        };
        let m = DebugManager::new(opts, &dir);
        let log: Log = Arc::default();
        let handler = Arc::new(Mutex::new(handler));
        let fake_log = Arc::clone(&log);
        *lock(&m.connector) = Some(Box::new(move || {
            let (ours, theirs) = duplex(1 << 20);
            let (r, w) = split(ours);
            let (handler, log) = (Arc::clone(&handler), Arc::clone(&fake_log));
            tokio::spawn(async move {
                let (tr, mut tw) = split(theirs);
                let mut tr = BufReader::new(tr);
                while let Ok(Some(req)) = read_message(&mut tr).await {
                    lock(&log).push(req.clone());
                    let reply = (lock(&handler))(&req);
                    let Some(msgs) = reply else {
                        return;
                    };
                    for m in msgs {
                        write_message(&mut tw, &m).await.expect("fake write");
                    }
                }
            });
            (
                Box::new(BufReader::new(r)) as client::Reader,
                Box::new(w) as client::Writer,
            )
        }));
        Harness {
            tool: m.tool(),
            log,
            dir,
        }
    }

    async fn call(&self, input: Value) -> (bool, String) {
        let raw = RawValue::from_string(input.to_string()).expect("raw json");
        let tc = ToolContext {
            working_dir: Some(self.dir.clone()),
            ..ToolContext::default()
        };
        let r = self
            .tool
            .call(&Ctx::background(), &raw, Some(&tc))
            .await
            .expect("tool call");
        (r.is_error, r.flatten())
    }

    async fn ok(&self, input: Value) -> String {
        let (err, out) = self.call(input).await;
        assert!(!err, "unexpected error: {out}");
        out
    }

    fn requests(&self, command: &str) -> Vec<Value> {
        lock(&self.log)
            .iter()
            .filter(|r| r["command"] == command)
            .cloned()
            .collect()
    }

    fn program(&self) -> String {
        self.dir.join("target").to_string_lossy().into_owned()
    }

    fn write_map(&self) -> String {
        let path = self.dir.join("target.symbols.json");
        let map = json!({"format": "noruma-symbols/1", "module": "target", "imagebase": "0x100000000",
            "functions": [{"start": "0x100003f40", "end": "0x100003f80", "name": "_target_fn"}]});
        fs::write(&path, map.to_string()).expect("write map");
        path.to_string_lossy().into_owned()
    }
}

#[tokio::test]
async fn launch_symbols_and_instruction_breakpoint_by_ida_name() {
    let h = Harness::new("launch", Box::new(standard));
    let out = h
        .ok(json!({"action": "launch", "adapter": "lldb-dap", "program": h.program()}))
        .await;
    assert!(
        out.contains("Session debug-1\nAdapter: lldb-dap\nStatus: stopped"),
        "{out}"
    );
    assert!(
        out.contains("Stop reason: entry\nFrame: main\nInstruction pointer: 0x104003f50"),
        "{out}"
    );
    let launch = &h.requests("launch")[0]["arguments"];
    assert_eq!(launch["program"], json!(h.program()));
    assert_eq!(launch["stopOnEntry"], json!(true));

    let out = h
        .ok(json!({"action": "load_symbols", "path": h.write_map()}))
        .await;
    assert_eq!(
        out,
        "Loaded 1 functions, 0 names for module 'target' (imagebase 0x100000000).\nRuntime base: 0x104000000 (slide +0x4000000)"
    );
    let out = h.ok(json!({"action": "pause"})).await;
    assert!(
        out.contains("\nIDA: ida:_target_fn+0x10 (static 0x100003f50)\n"),
        "{out}"
    );
    assert!(out.ends_with("Program paused."), "{out}");
    let out = h.ok(json!({"action": "sessions"})).await;
    assert!(
        out.contains("  ida=ida:_target_fn+0x10 (static 0x100003f50)"),
        "{out}"
    );
    assert!(
        out.ends_with("Symbol maps:\n- target imagebase=0x100000000 functions=1"),
        "{out}"
    );

    let out = h.ok(json!({"action": "set_instruction_breakpoint", "instruction_reference": "ida:_target_fn"})).await;
    assert_eq!(
        out,
        "Instruction breakpoints:\n- 0x104003f40 (ida:_target_fn): verified"
    );
    let sent = &h.requests("setInstructionBreakpoints")[0]["arguments"]["breakpoints"][0];
    assert_eq!(sent["instructionReference"], json!("0x104003f40"));

    let out = h
        .ok(json!({"action": "rebase", "address": "0x104003f50"}))
        .await;
    assert_eq!(
        out,
        "Runtime: 0x104003f50\nStatic: 0x100003f50\nIDA: ida:_target_fn+0x10 (static 0x100003f50)\nModule: target (slide +0x4000000)"
    );

    let (err, out) = h
        .call(json!({"action": "launch", "adapter": "lldb-dap", "program": h.program()}))
        .await;
    assert!(err);
    assert_eq!(
        out,
        "Error: Debug session debug-1 is still active. Terminate it before launching another."
    );

    let out = h.ok(json!({"action": "terminate"})).await;
    assert!(out.ends_with("Debug session terminated."), "{out}");
    assert_eq!(
        h.requests("disconnect")[0]["arguments"],
        json!({"terminateDebuggee": true})
    );
    let out = h.ok(json!({"action": "sessions"})).await;
    assert!(out.starts_with("debug-1: terminated"), "{out}");
}

#[tokio::test]
async fn remote_attach_maps_to_gdb_remote() {
    let h = Harness::new("attach", Box::new(standard));
    let out = h
        .ok(json!({"action": "attach", "adapter": "lldb-dap", "host": "10.0.0.5", "port": 3334, "program": "target"}))
        .await;
    assert!(out.contains("Status: stopped"), "{out}");
    let args = &h.requests("attach")[0]["arguments"];
    assert_eq!(args["gdb-remote-port"], json!(3334));
    assert_eq!(args["gdb-remote-hostname"], json!("10.0.0.5"));
    assert_eq!(args["program"], json!(h.program()));
    assert!(args.get("pid").is_none(), "{args}");
}

#[tokio::test(start_paused = true)]
async fn continue_reports_a_still_running_program() {
    let h = Harness::new("continue", Box::new(standard));
    h.ok(json!({"action": "launch", "adapter": "lldb-dap", "program": h.program()}))
        .await;
    let out = h.ok(json!({"action": "continue", "timeout": 5})).await;
    assert_eq!(
        out,
        "Program is still running after 5s. Use pause to interrupt and inspect state."
    );
    assert_eq!(
        h.requests("continue")[0]["arguments"],
        json!({"threadId": 1})
    );
}

#[tokio::test]
async fn adapter_death_fails_the_request_and_terminates() {
    let h = Harness::new(
        "death",
        Box::new(|req: &Value| {
            if req["command"] == "threads" {
                None
            } else {
                standard(req)
            }
        }),
    );
    h.ok(json!({"action": "launch", "adapter": "lldb-dap", "program": h.program()}))
        .await;
    let (err, out) = h.call(json!({"action": "threads"})).await;
    assert!(err);
    assert!(
        out.starts_with("Error: DAP threads failed: DAP adapter exited"),
        "{out}"
    );
    let out = h.ok(json!({"action": "sessions"})).await;
    assert!(out.starts_with("debug-1: terminated"), "{out}");
}

#[tokio::test]
async fn read_actions_skip_permission_prompts() {
    let h = Harness::new("perm", Box::new(standard));
    let raw = |a: &str| RawValue::from_string(json!({"action": a}).to_string()).expect("raw json");
    for a in ["stack_trace", "load_symbols"] {
        assert!(h.tool.is_read_only(&raw(a)), "{a} is read-only");
    }
    assert!(!h.tool.is_read_only(&raw("ida_setup")));
    assert!(!h.tool.is_read_only(&raw("launch")));
    let input = RawValue::from_string(
        json!({"action": "launch", "adapter": "lldb-dap", "program": "/bin/ls"}).to_string(),
    )
    .expect("raw json");
    let d = h
        .tool
        .check_permissions(&Ctx::background(), &input, &PermissionContext::default());
    assert_eq!(
        (d.behavior, d.message.as_str()),
        (
            Behavior::Ask,
            "debug launch /bin/ls via lldb-dap: /bin/sh (configured in DebugOptions.adapters)"
        )
    );
}

#[tokio::test]
async fn failed_step_keeps_the_stop() {
    let h = Harness::new(
        "stepfail",
        Box::new(|req: &Value| {
            if req["command"] == "stepOut" {
                let msg = "\"finish\" not meaningful in the outermost frame.";
                return Some(vec![
                    json!({"type": "response", "seq": 0, "request_seq": req["seq"],
                    "command": "stepOut", "success": false, "message": msg}),
                ]);
            }
            standard(req)
        }),
    );
    h.ok(json!({"action": "launch", "adapter": "lldb-dap", "program": h.program()}))
        .await;
    let (err, out) = h.call(json!({"action": "step_out"})).await;
    assert!(err);
    assert!(
        out.starts_with("Error: DAP stepOut failed: \"finish\""),
        "{out}"
    );
    let out = h.ok(json!({"action": "sessions"})).await;
    assert!(out.starts_with("debug-1: stopped"), "{out}");
    assert!(out.contains("  ip=0x104003f50"), "{out}");
}

#[tokio::test(start_paused = true)]
async fn reads_never_send_configuration_done() {
    // `initialized` only arrives with the first `threads` response, after launch returned.
    let h = Harness::new(
        "lateinit",
        Box::new(|req: &Value| match req["command"].as_str().unwrap_or("") {
            "initialize" => Some(vec![resp(
                req,
                &json!({"supportsConfigurationDoneRequest": true}),
            )]),
            "threads" => Some(vec![
                resp(req, &json!({"threads": [{"id": 1, "name": "main"}]})),
                event("initialized", &json!({})),
            ]),
            _ => standard(req),
        }),
    );
    h.ok(json!({"action": "launch", "adapter": "lldb-dap", "program": h.program(), "timeout": 5}))
        .await;
    h.ok(json!({"action": "threads"})).await;
    h.ok(json!({"action": "stack_trace"})).await;
    assert!(h.requests("configurationDone").is_empty());
    h.call(json!({"action": "continue", "timeout": 5})).await;
    assert_eq!(h.requests("configurationDone").len(), 1);
}

#[tokio::test]
async fn run_in_terminal_only_during_launch() {
    let rit = |seq: i64| {
        json!({"type": "request", "seq": seq, "command": "runInTerminal",
            "arguments": {"args": ["/bin/echo", "hi"]}})
    };
    let h = Harness::new(
        "rit",
        Box::new(
            move |req: &Value| match req["command"].as_str().unwrap_or("") {
                "launch" => Some(vec![rit(100), resp(req, &json!({}))]),
                "threads" => Some(vec![
                    rit(101),
                    resp(req, &json!({"threads": [{"id": 1, "name": "main"}]})),
                ]),
                _ => standard(req),
            },
        ),
    );
    h.ok(json!({"action": "launch", "adapter": "lldb-dap", "program": h.program()}))
        .await;
    h.ok(json!({"action": "threads"})).await;
    h.ok(json!({"action": "modules"})).await;
    let replies = h.requests("runInTerminal");
    assert_eq!(replies.len(), 2, "{replies:?}");
    assert_eq!(replies[0]["success"], json!(true));
    assert!(replies[0]["body"]["processId"].as_u64().is_some());
    assert_eq!(replies[1]["success"], json!(false));
    assert_eq!(
        replies[1]["message"],
        json!("runInTerminal is only accepted while launch or attach is pending")
    );
}

#[tokio::test]
async fn continue_wait_honors_ctx_cancellation_and_failed_bp_does_not_corrupt_table() {
    let fail_bp = Arc::new(AtomicBool::new(true));
    let fbp = Arc::clone(&fail_bp);
    let h = Harness::new(
        "cancel_bp",
        Box::new(
            move |req: &Value| match req["command"].as_str().unwrap_or("") {
                "setBreakpoints" => {
                    if fbp.load(Ordering::SeqCst) {
                        Some(vec![json!({
                            "type": "response", "seq": 0, "request_seq": req["seq"],
                            "command": "setBreakpoints", "success": false, "message": "bad line"
                        })])
                    } else {
                        let n = req["arguments"]["breakpoints"]
                            .as_array()
                            .map_or(0, Vec::len);
                        Some(vec![resp(
                            req,
                            &json!({"breakpoints": vec![json!({"verified": true}); n]}),
                        )])
                    }
                }
                _ => standard(req),
            },
        ),
    );
    h.ok(json!({"action": "launch", "adapter": "lldb-dap", "program": h.program()}))
        .await;

    // First setBreakpoints fails; line 10 must NOT be retained when line 20 is later added.
    let (err, _) = h
        .call(json!({"action": "set_breakpoint", "file": "main.rs", "line": 10}))
        .await;
    assert!(err);
    fail_bp.store(false, Ordering::SeqCst);
    let out = h
        .ok(json!({"action": "set_breakpoint", "file": "main.rs", "line": 20}))
        .await;
    assert!(out.contains("line 20: verified"), "{out}");
    assert!(
        !out.contains("line 10"),
        "failed bp leaked into table: {out}"
    );

    // Context cancellation aborts continue wait promptly.
    let (ctx, cancel) = Ctx::background().with_cancel();
    let cancel_task = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(30)).await;
        cancel.cancel();
    });
    let raw = RawValue::from_string(json!({"action": "continue", "timeout": 60}).to_string())
        .expect("raw json");
    let res = tokio::time::timeout(Duration::from_secs(2), h.tool.call(&ctx, &raw, None))
        .await
        .expect("cancel must not wait 60s")
        .expect("tool result");
    cancel_task.await.unwrap();
    assert!(res.is_error);
    assert!(res.flatten().contains("cancelled"), "{}", res.flatten());
}
