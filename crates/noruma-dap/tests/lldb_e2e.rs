//! End-to-end runs against a real `lldb-dap`: set `NORUMA_TEST_LLDB_DAP` to its path (and
//! `NORUMA_TEST_DEBUGSERVER` to a `debugserver` for the remote case); otherwise each test returns.

use std::collections::BTreeMap;
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use noruma_dap::{AdapterSpec, DebugManager, DebugOptions};
use noruma_llm::context::Ctx;
use noruma_tool::tool::{Tool, ToolContext};
use serde_json::value::RawValue;
use serde_json::{Value, json};

struct Fixture {
    dir: PathBuf,
    program: PathBuf,
    map: PathBuf,
    tool: Tool,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Fixture {
    fn new(name: &str, lldb_dap: &str) -> Fixture {
        let dir =
            std::env::temp_dir().join(format!("noruma-dap-e2e-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("temp dir");
        let program = dir.join("target");
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/target.c");
        let st = Command::new("cc")
            .arg("-O0")
            .arg("-g")
            .arg("-o")
            .arg(&program)
            .arg(&src)
            .status()
            .expect("run cc");
        assert!(st.success(), "cc failed to build the fixture");
        let map = dir.join("target.symbols.json");
        fs::write(&map, symbol_map(&program).to_string()).expect("write map");
        let opts = DebugOptions {
            adapters: BTreeMap::from([(
                "lldb-dap".to_owned(),
                AdapterSpec {
                    command: lldb_dap.to_owned(),
                    ..AdapterSpec::default()
                },
            )]),
            ..DebugOptions::default()
        };
        let tool = DebugManager::new(opts, &dir).tool();
        Fixture {
            dir,
            program,
            map,
            tool,
        }
    }

    async fn call(&self, input: Value) -> String {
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
        let out = r.flatten();
        println!("> {input}\n{out}\n");
        assert!(!r.is_error, "{input} failed: {out}");
        out
    }

    /// Breakpoint at `_target_fn` by IDA name, run to it, and check the IDA-annotated stack.
    async fn hit_target_fn(&self) {
        let out = self
            .call(json!({"action": "load_symbols", "path": self.map}))
            .await;
        assert!(out.contains("Runtime base: 0x"), "{out}");
        let out = self.call(json!({"action": "set_instruction_breakpoint", "instruction_reference": "ida:_target_fn"})).await;
        assert!(out.contains("(ida:_target_fn)"), "{out}");
        let out = self
            .call(json!({"action": "continue", "timeout": 20}))
            .await;
        assert!(out.contains("Continue stopped at"), "{out}");
        let out = self
            .call(json!({"action": "stack_trace", "levels": 3}))
            .await;
        assert!(out.contains("[ida:_target_fn (static 0x"), "{out}");
        self.call(json!({"action": "disassemble", "instruction_count": 3}))
            .await;
        let out = self.call(json!({"action": "terminate"})).await;
        assert!(out.ends_with("Debug session terminated."), "{out}");
    }
}

/// `noruma-symbols/1` map built from `nm -n`: each function ends where the next symbol starts.
fn symbol_map(program: &Path) -> Value {
    let out = Command::new("nm")
        .arg("-n")
        .arg(program)
        .output()
        .expect("run nm");
    let text = String::from_utf8_lossy(&out.stdout);
    let syms: Vec<(u64, String)> = text
        .lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            let addr = u64::from_str_radix(it.next()?, 16).ok()?;
            let _kind = it.next()?;
            Some((addr, it.next()?.to_owned()))
        })
        .collect();
    let i = syms
        .iter()
        .position(|(_, n)| n == "_target_fn")
        .expect("_target_fn in nm output");
    let start = syms[i].0;
    let end = syms[i + 1..]
        .iter()
        .map(|s| s.0)
        .find(|a| *a > start)
        .unwrap_or(start + 0x40);
    json!({"format": "noruma-symbols/1", "module": "target", "imagebase": "0x100000000",
        "functions": [{"start": format!("0x{start:x}"), "end": format!("0x{end:x}"), "name": "_target_fn"}]})
}

#[tokio::test]
async fn local_launch_breaks_on_ida_name() {
    let Ok(lldb_dap) = std::env::var("NORUMA_TEST_LLDB_DAP") else {
        return;
    };
    let f = Fixture::new("local", &lldb_dap);
    let out = f
        .call(json!({"action": "launch", "adapter": "lldb-dap", "program": f.program}))
        .await;
    assert!(out.contains("Adapter: lldb-dap"), "{out}");
    f.hit_target_fn().await;
}

#[tokio::test]
async fn remote_debugserver_attach_breaks_on_ida_name() {
    let (Ok(lldb_dap), Ok(debugserver)) = (
        std::env::var("NORUMA_TEST_LLDB_DAP"),
        std::env::var("NORUMA_TEST_DEBUGSERVER"),
    ) else {
        return;
    };
    let f = Fixture::new("remote", &lldb_dap);
    let port = TcpListener::bind("127.0.0.1:0")
        .expect("bind")
        .local_addr()
        .expect("addr")
        .port();
    let mut server = Command::new(&debugserver)
        .arg(format!("127.0.0.1:{port}"))
        .arg(&f.program)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn debugserver");
    tokio::time::sleep(Duration::from_millis(500)).await;
    if let Ok(Some(status)) = server.try_wait() {
        let mut err = String::new();
        if let Some(mut e) = server.stderr.take() {
            let _ = std::io::Read::read_to_string(&mut e, &mut err);
        }
        println!("skipping remote case: debugserver exited ({status}): {err}");
        return;
    }
    let out = f
        .call(json!({"action": "attach", "adapter": "lldb-dap", "host": "127.0.0.1", "port": port, "program": f.program}))
        .await;
    assert!(out.contains("Status: stopped"), "{out}");
    f.hit_target_fn().await;
    let deadline = Instant::now() + Duration::from_secs(10);
    while server.try_wait().expect("try_wait").is_none() {
        assert!(
            Instant::now() < deadline,
            "debugserver still running after terminate"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}
