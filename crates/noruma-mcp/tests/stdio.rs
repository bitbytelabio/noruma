//! Stdio MCP server lifecycle integration tests.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};
use std::{fs, process, thread};

use noruma_llm::context::Ctx;
use noruma_mcp::mcp::{Client, ClientSource, wrap_tools};
use noruma_mcp::protocol::{
    NegotiatedProtocol, PROTOCOL_VERSION_2_0, PROTOCOL_VERSION_2024_11_05, ToolDef,
};
use noruma_mcp::stdio::StdioConfig;
use noruma_tool::sys::Sys;
use noruma_tool::tool::Tool;
use rustix::process::{
    Pid, Resource, Rlimit, Signal, getrlimit, kill_process, setrlimit, test_kill_process,
};
use serde_json::value::RawValue;

const SERVER: &str = r#"echo $$ > "$1"
IFS= read -r _
printf '{"jsonrpc":"2.0","id":1,"result":{"resultType":"complete","supportedVersions":["2026-07-28"],"capabilities":{"tools":{}},"ttlMs":0,"cacheScope":"private"}}\n'
IFS= read -r _
printf '{"jsonrpc":"2.0","id":2,"result":{"resultType":"complete","tools":[{"name":"%s-%s-%s"}],"ttlMs":0,"cacheScope":"private"}}\n' "${A-unset}" "${B-unset}" "${HOME-unset}"
exec /bin/sleep 30
"#;

const HOLDING_SERVER: &str = r#"echo $$ > "$1"
IFS= read -r _
printf '{"jsonrpc":"2.0","id":1,"result":{"resultType":"complete","supportedVersions":["2026-07-28"],"capabilities":{"tools":{}},"ttlMs":0,"cacheScope":"private"}}\n'
IFS= read -r _
printf '{"jsonrpc":"2.0","id":2,"result":{"resultType":"complete","tools":[{"name":"echo"}],"ttlMs":0,"cacheScope":"private"}}\n'
/bin/sh -c 'echo $$ > "$1"; exec /bin/sleep 30' sh "$1.child"; :
"#;

const LEGACY_SERVER: &str = r#"echo $$ > "$1"
IFS= read -r _
printf '{"jsonrpc":"2.0","id":1,"error":{"code":-32601,"message":"Method not found"}}\n'
IFS= read -r _
printf '{"jsonrpc":"2.0","id":2,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{}},"serverInfo":{"name":"old-bash","version":"0.9"}}}\n'
IFS= read -r _
IFS= read -r _
printf '{"jsonrpc":"2.0","id":3,"result":{"tools":[{"name":"legacy_ok"}]}}\n'
exec /bin/sleep 30
"#;

/// Answers the handshake and a `tools/list`, then runs `$2`.
const SCRIPTED_SERVER: &str = r#"echo $$ > "$1"
IFS= read -r _
printf '{"jsonrpc":"2.0","id":1,"result":{"resultType":"complete","supportedVersions":["2026-07-28"],"capabilities":{"tools":{}}}}\n'
IFS= read -r _
printf '{"jsonrpc":"2.0","id":2,"result":{"resultType":"complete","tools":[{"name":"echo"}]}}\n'
eval "$2"
"#;

struct Case(PathBuf);

impl Case {
    fn new(name: &str) -> Case {
        let d = std::env::temp_dir().join(format!("noruma-mcp-test-{}-{name}", process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).expect("case dir");
        Case(d)
    }

    fn args(&self) -> Vec<String> {
        self.args_for(SERVER)
    }

    fn args_for(&self, script: &str) -> Vec<String> {
        let pid = self.0.join("pid").to_string_lossy().into_owned();
        vec!["-c".into(), script.into(), "mcp-test".into(), pid]
    }

    fn pid(&self) -> Pid {
        read_pid(&self.0.join("pid")).expect("pid file")
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        if let Some(pid) = read_pid(&self.0.join("pid.child")) {
            let _ = kill_process(pid, Signal::KILL);
        }
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn read_pid(path: &Path) -> Option<Pid> {
    let text = fs::read_to_string(path).ok()?;
    Pid::from_raw(text.trim().parse().ok()?)
}

fn alive(pid: Pid) -> bool {
    test_kill_process(pid).is_ok()
}

/// Whether `cond` holds within 10 seconds.
fn eventually(cond: impl Fn() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !cond() {
        if Instant::now() > deadline {
            return false;
        }
        thread::sleep(Duration::from_millis(20));
    }
    true
}

fn bash_cfg(args: Vec<String>, env: BTreeMap<String, String>) -> StdioConfig {
    StdioConfig {
        server: "s".into(),
        command: "bash".into(),
        args,
        env,
        ..Default::default()
    }
}

#[tokio::test]
async fn close_kills_and_reaps_the_server() {
    let case = Case::new("close");
    let client = Client::connect_stdio(&Ctx::background(), bash_cfg(case.args(), BTreeMap::new()))
        .await
        .expect("handshake");
    assert_eq!(
        client.protocol(),
        NegotiatedProtocol::Stateless2026(PROTOCOL_VERSION_2_0.into())
    );
    let pid = case.pid();
    assert!(alive(pid));
    assert!(client.close().is_ok());
    assert!(eventually(|| !alive(pid)));
    assert!(client.close().is_ok());
    let err = client
        .tools(&Ctx::background())
        .await
        .err()
        .expect("closed stdin");
    assert_eq!(err.to_string(), "write |1: file already closed");
}

#[tokio::test]
async fn legacy_stdio_server_fallback() {
    let case = Case::new("legacy");
    let client = Client::connect_stdio(
        &Ctx::background(),
        bash_cfg(case.args_for(LEGACY_SERVER), BTreeMap::new()),
    )
    .await
    .expect("legacy handshake");
    assert_eq!(
        client.protocol(),
        NegotiatedProtocol::Legacy1x(PROTOCOL_VERSION_2024_11_05.into())
    );
    assert_eq!(client.server_info().unwrap().name, "old-bash");
    let tools = client.tools(&Ctx::background()).await.expect("tools");
    assert_eq!(tools[0].name(), "mcp__s__legacy_ok");
    let pid = case.pid();
    assert!(alive(pid));
    client.close().expect("close");
    assert!(eventually(|| !alive(pid)));
}

#[tokio::test]
async fn handshake_context_does_not_bound_the_server() {
    let case = Case::new("ctx");
    let (ctx, cancel) = Ctx::background().with_cancel();
    let client = Client::connect_stdio(&ctx, bash_cfg(case.args(), BTreeMap::new()))
        .await
        .expect("handshake");
    cancel.cancel();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let pid = case.pid();
    assert!(alive(pid));
    client.close().expect("close");
    assert!(eventually(|| !alive(pid)));
}

#[tokio::test]
async fn dropped_client_kills_and_reaps_the_server() {
    let case = Case::new("drop");
    let client = Client::connect_stdio(&Ctx::background(), bash_cfg(case.args(), BTreeMap::new()))
        .await
        .expect("handshake");
    let pid = case.pid();
    assert!(alive(pid));
    let cloned = client.clone();
    drop(client);
    assert!(alive(pid));
    drop(cloned);
    assert!(eventually(|| !alive(pid)));
}

struct Env(Vec<(String, String)>);

impl Sys for Env {
    fn getenv(&self, key: &str) -> Option<String> {
        self.0
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
    }
    fn getwd(&self) -> std::io::Result<PathBuf> {
        Err(std::io::Error::other("getwd: unused"))
    }
    fn environ(&self) -> Vec<(String, String)> {
        self.0.clone()
    }
}

#[tokio::test]
async fn env_map_is_appended_to_the_process_environment() {
    let case = Case::new("env");
    let path = std::env::var("PATH").unwrap_or_default();
    let sys = Env(vec![
        ("PATH".into(), path),
        ("A".into(), "1".into()),
        ("HOME".into(), "/h".into()),
    ]);
    let env = BTreeMap::from([
        ("A".to_owned(), "3".to_owned()),
        ("B".to_owned(), "2".to_owned()),
    ]);
    let client = Client::connect_stdio_with(&sys, &Ctx::background(), bash_cfg(case.args(), env))
        .await
        .expect("handshake");
    let tools = client.tools(&Ctx::background()).await.expect("tools");
    assert_eq!(tools[0].name(), "mcp__s__3-2-_h");
    client.close().expect("close");

    let case = Case::new("env-empty");
    let client = Client::connect_stdio_with(
        &sys,
        &Ctx::background(),
        bash_cfg(case.args(), BTreeMap::new()),
    )
    .await
    .expect("handshake");
    let tools = client.tools(&Ctx::background()).await.expect("tools");
    assert_eq!(tools[0].name(), "mcp__s__1-unset-_h");
    client.close().expect("close");
}

fn within<T, F, Fut>(mut runtime: tokio::runtime::Builder, scenario: F) -> T
where
    T: Send + 'static,
    F: FnOnce() -> Fut + Send + 'static,
    Fut: Future<Output = T>,
{
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let rt = runtime.enable_all().build().expect("runtime");
        let _ = tx.send(rt.block_on(scenario()));
    });
    rx.recv_timeout(Duration::from_secs(10))
        .expect("the scenario finishes without hanging")
}

async fn holding_client(args: &[String]) -> (Client, Tool) {
    let client =
        Client::connect_stdio(&Ctx::background(), bash_cfg(args.to_vec(), BTreeMap::new()))
            .await
            .expect("handshake");
    let mut tools = client.tools(&Ctx::background()).await.expect("tools");
    (client, tools.remove(0))
}

fn big_input() -> Box<RawValue> {
    RawValue::from_string(format!(r#"{{"data":"{}"}}"#, "x".repeat(1 << 20))).unwrap()
}

#[test]
fn close_ends_a_write_the_server_does_not_read() {
    let case = Case::new("blocked-write");
    let args = case.args_for(HOLDING_SERVER);
    let (closed, call, later) =
        within(tokio::runtime::Builder::new_multi_thread(), || async move {
            let (client, tool) = holding_client(&args).await;
            let call =
                tokio::spawn(
                    async move { tool.call(&Ctx::background(), &big_input(), None).await },
                );
            tokio::time::sleep(Duration::from_millis(300)).await;
            let closed = client.close().is_ok();
            let call = call.await.expect("call task").expect("call");
            let later = client
                .tools(&Ctx::background())
                .await
                .err()
                .map(|e| e.to_string());
            (closed, call, later)
        });
    assert!(closed);
    assert!(call.is_error);
    assert_eq!(
        call.flatten(),
        "Error: write |1: file already closed; what was open in the server is lost"
    );
    assert_eq!(later.as_deref(), Some("write |1: file already closed"));
}

#[test]
fn close_ends_calls_waiting_on_a_server_whose_child_holds_stdout() {
    let case = Case::new("in-flight");
    let args = case.args_for(HOLDING_SERVER);
    let call = within(tokio::runtime::Builder::new_multi_thread(), || async move {
        let (client, tool) = holding_client(&args).await;
        let input = RawValue::from_string("{}".to_owned()).unwrap();
        let call = tokio::spawn(async move { tool.call(&Ctx::background(), &input, None).await });
        tokio::time::sleep(Duration::from_millis(300)).await;
        client.close().expect("close");
        call.await.expect("call task").expect("call")
    });
    assert!(call.is_error);
    assert_eq!(
        call.flatten(),
        "Error: mcp: connection closed; what was open in the server is lost"
    );
}

#[test]
fn a_blocked_write_leaves_the_runtime_running() {
    let case = Case::new("runtime");
    let args = case.args_for(HOLDING_SERVER);
    let later = within(
        tokio::runtime::Builder::new_current_thread(),
        || async move {
            let (client, tool) = holding_client(&args).await;
            let (ctx, input) = (Ctx::background(), big_input());
            tokio::select! {
                _ = tool.call(&ctx, &input, None) => {
                    panic!("the server reads nothing, so the call cannot finish");
                }
                () = tokio::time::sleep(Duration::from_millis(300)) => {}
            }
            client.close().expect("close");
            client
                .tools(&Ctx::background())
                .await
                .err()
                .map(|e| e.to_string())
        },
    );
    assert_eq!(later.as_deref(), Some("write |1: file already closed"));
}

/// A client of [`SCRIPTED_SERVER`] running `then`, and its tool.
async fn scripted(case: &Case, then: &str) -> (Client, Tool) {
    let mut args = case.args_for(SCRIPTED_SERVER);
    args.push(then.to_owned());
    holding_client(&args).await
}

fn no_input() -> Box<RawValue> {
    RawValue::from_string("{}".to_owned()).unwrap()
}

#[tokio::test]
async fn a_server_refusing_the_probe_with_any_error_is_legacy() {
    let case = Case::new("legacy-32602");
    // What the Python SDK 1.x answers to a method it does not know.
    let script = LEGACY_SERVER.replace(
        r#"{"code":-32601,"message":"Method not found"}"#,
        r#"{"code":-32602,"message":"Invalid request parameters","data":""}"#,
    );
    let client = Client::connect_stdio(
        &Ctx::background(),
        bash_cfg(case.args_for(&script), BTreeMap::new()),
    )
    .await
    .expect("legacy handshake");
    let tools = client.tools(&Ctx::background()).await.expect("tools");
    assert_eq!(tools[0].name(), "mcp__s__legacy_ok");
}

#[test]
fn a_server_ignoring_the_probe_is_legacy() {
    let case = Case::new("legacy-silent");
    let script = LEGACY_SERVER.replace(
        r#"printf '{"jsonrpc":"2.0","id":1,"error":{"code":-32601,"message":"Method not found"}}\n'"#,
        ":",
    );
    assert!(!script.contains("-32601"));
    let cfg = bash_cfg(case.args_for(&script), BTreeMap::new());
    let mut runtime = tokio::runtime::Builder::new_current_thread();
    runtime.enable_all().start_paused(true);
    let name = within(runtime, || async move {
        let client = Client::connect_stdio(&Ctx::background(), cfg)
            .await
            .expect("legacy handshake");
        client.server_info().unwrap().name
    });
    assert_eq!(name, "old-bash");
}

#[tokio::test]
async fn an_oversized_response_fails_its_call_and_not_the_connection() {
    let case = Case::new("oversized");
    let (_client, tool) = scripted(
        &case,
        r#"IFS= read -r _
printf '{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"'
head -c 9000000 /dev/zero | tr '\0' a
printf '"}]}}\n'
IFS= read -r _
printf '{"jsonrpc":"2.0","id":4,"result":{"content":[{"type":"text","text":"small"}]}}\n'
exec /bin/sleep 30"#,
    )
    .await;
    let big = tool
        .call(&Ctx::background(), &no_input(), None)
        .await
        .unwrap();
    assert_eq!(big.flatten(), "Error: mcp: response exceeds 8388608 bytes");
    let small = tool
        .call(&Ctx::background(), &no_input(), None)
        .await
        .unwrap();
    assert_eq!(small.flatten(), "small");
}

#[tokio::test]
async fn a_malformed_response_fails_its_call_and_a_log_line_does_not() {
    let case = Case::new("malformed");
    let (_client, tool) = scripted(
        &case,
        r#"IFS= read -r _
printf '{"jsonrpc":"2.0","id":3,"error":{"code":"E_FAIL","message":"no"}}\n'
IFS= read -r _
printf '{"level":30,"id":4,"msg":"handling request"}\n'
printf '{"jsonrpc":"2.0","id":4,"result":{"content":[{"type":"text","text":"done"}]}}\n'
exec /bin/sleep 30"#,
    )
    .await;
    let (ctx, _cancel) = Ctx::background().with_timeout(Duration::from_secs(5));
    let bad = tool.call(&ctx, &no_input(), None).await.unwrap();
    assert!(
        bad.flatten().contains("malformed response"),
        "{}",
        bad.flatten()
    );
    let good = tool
        .call(&Ctx::background(), &no_input(), None)
        .await
        .unwrap();
    assert_eq!(good.flatten(), "done");
}

#[tokio::test]
async fn a_dropped_call_is_cancelled_and_a_queued_one_never_sent() {
    let case = Case::new("cancel");
    let (client, tool) = scripted(&case, r#"/bin/sleep 1; cat > "$1.log""#).await;
    let ctx = Ctx::background();
    let within = Duration::from_millis(300);
    // The server reads nothing yet: the first call fills the pipe, the second waits behind it.
    let queued = RawValue::from_string(r#"{"queued":true}"#.to_owned()).unwrap();
    let big = big_input();
    let (first, second) = tokio::join!(
        tokio::time::timeout(within, tool.call(&ctx, &big, None)),
        tokio::time::timeout(within, tool.call(&ctx, &queued, None)),
    );
    assert!(first.is_err() && second.is_err());
    let log = case.0.join("pid.log");
    let read = || fs::read_to_string(&log).unwrap_or_default();
    assert!(
        eventually(|| read().contains(r#""requestId":3"#)),
        "the server was not told that its caller is gone"
    );
    assert!(!read().contains("queued"), "a cancelled call was sent");
    client.close().expect("close");
}

#[tokio::test]
async fn close_lets_the_server_clean_up_and_ends_what_a_wrapper_started() {
    let case = Case::new("group");
    // A wrapper (npx, a shell script) that waits for the server proper, which ignores the end
    // of its input.
    let (client, _tool) = scripted(
        &case,
        r#"touch "$1.lock"; trap 'rm "$1.lock"' EXIT
/bin/sh -c 'echo $$ > "$1"; exec /bin/sleep 30' sh "$1.child"; :"#,
    )
    .await;
    let child = case.0.join("pid.child");
    assert!(eventually(|| read_pid(&child).is_some()));
    let (pid, child) = (case.pid(), read_pid(&child).unwrap());
    client.close().expect("close");
    assert!(eventually(|| !alive(pid)));
    assert!(eventually(|| !alive(child)), "the server proper runs on");
    assert!(
        !case.0.join("pid.lock").exists(),
        "the wrapper was killed before its clean-up"
    );
}

#[tokio::test]
async fn tools_of_a_source_reach_a_server_started_again() {
    /// Answers one call of `db.query`, and exits in the next.
    const SERVER: &str = r#"echo $$ > "$1"
IFS= read -r _
printf '{"jsonrpc":"2.0","id":1,"result":{"resultType":"complete","supportedVersions":["2026-07-28"],"capabilities":{"tools":{}}}}\n'
IFS= read -r line
case "$line" in *'"name":"db.query"'*) ;; *) exit 1 ;; esac
printf '{"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":"answered by %s"}]}}\n' "$$"
IFS= read -r _
"#;

    let case = Case::new("source");
    let args = case.args_for(SERVER);
    let open = Arc::new(tokio::sync::Mutex::new(None::<Client>));
    let source: ClientSource = Arc::new(move || {
        let (open, args) = (Arc::clone(&open), args.clone());
        Box::pin(async move {
            let mut open = open.lock().await;
            if let Some(client) = open.as_ref().filter(|c| !c.is_closed()) {
                return Ok(client.clone());
            }
            let cfg = bash_cfg(args, BTreeMap::new());
            let client = Client::connect_stdio(&Ctx::background(), cfg).await?;
            Ok(open.insert(client).clone())
        })
    });
    let defs = ["db.query", "db_query"].map(|name| ToolDef {
        name: name.to_owned(),
        ..ToolDef::default()
    });
    let tools = wrap_tools("s", defs.to_vec(), &source);
    let names: Vec<_> = tools.iter().map(|t| t.name()).collect();
    assert_eq!(names, ["mcp__s__db_query"], "providers refuse a name twice");

    let call = async || {
        let res = tools[0].call(&Ctx::background(), &no_input(), None).await;
        res.expect("call").flatten()
    };
    let first = call().await;
    assert!(first.starts_with("answered by "), "{first}");
    assert_eq!(
        call().await,
        "Error: mcp: connection closed; what was open in the server is lost"
    );
    let again = call().await;
    assert!(again.starts_with("answered by "), "{again}");
    assert_ne!(again, first, "the same process answered");
}

/// The limit holds for the whole process, so the scenario runs in one of its own. (Root is not
/// bound by it.)
#[test]
fn close_works_when_no_thread_can_be_started() {
    const NAME: &str = "close_works_when_no_thread_can_be_started";
    if std::env::var_os(NAME).is_none() {
        let status = process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME])
            .env(NAME, "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let case = Case::new("no-threads");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let (client, _tool) = scripted(&case, "exec /bin/sleep 30").await;
        let pid = case.pid();
        let maximum = getrlimit(Resource::Nproc).maximum;
        let limit = |current| Rlimit { current, maximum };
        setrlimit(Resource::Nproc, limit(Some(0))).unwrap();
        client.close().expect("close");
        assert!(eventually(|| !alive(pid)));
        let refused = bash_cfg(case.args(), BTreeMap::new());
        let err = Client::connect_stdio(&Ctx::background(), refused).await;
        assert!(err.is_err());
    });
}
