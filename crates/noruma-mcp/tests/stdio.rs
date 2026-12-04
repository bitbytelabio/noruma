//! Stdio MCP server lifecycle integration tests.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;
use std::{fs, process, thread};

use noruma_llm::context::Ctx;
use noruma_mcp::mcp::Client;
use noruma_mcp::protocol::{NegotiatedProtocol, PROTOCOL_VERSION_2_0, PROTOCOL_VERSION_2024_11_05};
use noruma_mcp::stdio::StdioConfig;
use noruma_tool::sys::Sys;
use noruma_tool::tool::Tool;
use rustix::process::{Pid, Signal, kill_process, test_kill_process};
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
    assert!(!alive(pid));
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
    assert!(!alive(pid));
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
    assert!(!alive(pid));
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
    assert!(!alive(pid));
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
    assert_eq!(tools[0].name(), "mcp__s__3-2-/h");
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
    assert_eq!(tools[0].name(), "mcp__s__1-unset-/h");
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
    assert_eq!(call.flatten(), "Error: write |1: file already closed");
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
    assert_eq!(call.flatten(), "Error: mcp: connection closed");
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
