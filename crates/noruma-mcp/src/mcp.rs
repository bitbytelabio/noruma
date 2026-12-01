//! MCP tool naming (`mcp__<server>__<tool>`), in-process servers, newline-delimited JSON-RPC 2.0
//! transport, and [`Client`].

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::thread;

use noruma_llm::context::{BoxFuture, Ctx, Error, errorf};
use noruma_llm::types::{RawJson, text_block};
use noruma_permission::pipeline as permission;
use noruma_tool::helpers::capture;
use noruma_tool::schema::{self, Schema};
use noruma_tool::tool::{self, Spec, Tool, ToolContext, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use serde_json::value::RawValue;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use super::decode::{self, RemoteTool};

/// Builds the three-segment MCP tool name `mcp__<server>__<name>`.
pub fn tool_name(server: &str, name: &str) -> String {
    format!("mcp__{server}__{name}")
}

/// Async handler for an in-process MCP tool.
pub type Handler = Arc<
    dyn for<'a> Fn(&'a Ctx, &'a RawValue) -> BoxFuture<'a, Result<String, Error>> + Send + Sync,
>;

/// Wraps a closure as a [`Handler`].
pub fn handler<F>(f: F) -> Handler
where
    F: for<'a> Fn(&'a Ctx, &'a RawValue) -> BoxFuture<'a, Result<String, Error>>
        + Send
        + Sync
        + 'static,
{
    Arc::new(f)
}

/// Native tool exposed under the MCP naming convention.
#[derive(Clone)]
pub struct InProcessTool {
    pub name: String,
    pub description: String,
    pub schema: Option<Schema>,
    pub handler: Handler,
}

/// Exposes `tools` as `mcp__<server>__<name>` tools requiring user approval.
pub fn in_process_server(server: &str, tools: &[InProcessTool]) -> Vec<Tool> {
    tools
        .iter()
        .map(|it| {
            let full = tool_name(server, &it.name);
            let ask = format!("call MCP tool {full}?");
            let h = Arc::clone(&it.handler);
            tool::build(Spec {
                name: full,
                description: it.description.clone(),
                prompt: String::new(),
                schema: it.schema.clone(),
                read_only: None,
                concurrent: None,
                permissions: Some(Arc::new(move |_, _, _| permission::ask_user(&ask))),
                run: tool::run_fn(move |ctx, input, tc| {
                    let h = Arc::clone(&h);
                    Box::pin(async move {
                        Ok(match h(ctx, input).await {
                            Err(e) => tool::errorf(format!("Error: {e}")),
                            Ok(text) => tool::text(capture(tc, &text)),
                        })
                    })
                }),
                raw_input: false,
            })
        })
        .collect()
}

// ---------------------------------------------------------------- JSON-RPC transport

#[derive(Serialize)]
struct RpcRequest<'a> {
    jsonrpc: &'a str,
    #[serde(skip_serializing_if = "is_zero")]
    id: i64,
    method: &'a str,
    params: &'a Value,
}

fn is_zero(id: &i64) -> bool {
    *id == 0
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct RpcResponse {
    id: i64,
    result: Option<RawJson>,
    error: Option<RpcError>,
}

/// JSON-RPC error object returned by an MCP server.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
}

impl std::fmt::Display for RpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "mcp rpc error {}: {}", self.code, self.message)
    }
}

impl std::error::Error for RpcError {}

pub(crate) struct ConnState {
    w: Box<dyn Write + Send>,
    next_id: i64,
    pub(crate) pending: HashMap<i64, oneshot::Sender<RpcResponse>>,
}

struct Job {
    method: &'static str,
    params: Value,
    reply: Option<oneshot::Sender<RpcResponse>>,
    wrote: oneshot::Sender<Result<(), Error>>,
}

pub(crate) struct Conn {
    #[cfg(test)]
    pub(crate) st: Arc<Mutex<ConnState>>,
    jobs: mpsc::Sender<Job>,
    closed: CancellationToken,
}

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock()
        .expect("mcp lock: no code panics while holding it")
}

const START_BUF: usize = 64 * 1024;
const MAX_LINE: usize = 8 * 1024 * 1024;

impl Conn {
    pub(crate) fn new(mut r: Box<dyn Read + Send>, w: Box<dyn Write + Send>) -> Arc<Conn> {
        let st = Arc::new(Mutex::new(ConnState {
            w,
            next_id: 0,
            pending: HashMap::new(),
        }));
        let closed = CancellationToken::new();
        let (jobs, queue) = mpsc::channel();
        let wst = Arc::clone(&st);
        thread::spawn(move || write_loop(&wst, queue));
        let (rst, rclosed) = (Arc::clone(&st), closed.clone());
        thread::spawn(move || read_loop(&rst, &rclosed, &mut *r));
        Arc::new(Conn {
            #[cfg(test)]
            st,
            jobs,
            closed,
        })
    }

    async fn write(
        &self,
        method: &'static str,
        params: Value,
        reply: Option<oneshot::Sender<RpcResponse>>,
    ) -> Result<(), Error> {
        let (wrote, written) = oneshot::channel();
        self.jobs
            .send(Job {
                method,
                params,
                reply,
                wrote,
            })
            .expect("the mcp writer thread runs as long as its connection");
        written
            .await
            .expect("the mcp writer thread answers every job")
    }

    pub(crate) async fn notify(&self, method: &'static str, params: Value) -> Result<(), Error> {
        self.write(method, params, None).await
    }

    pub(crate) async fn call(
        &self,
        ctx: &Ctx,
        method: &'static str,
        params: Value,
    ) -> Result<Option<RawJson>, Error> {
        let (tx, rx) = oneshot::channel();
        self.write(method, params, Some(tx)).await?;
        tokio::select! {
            biased;
            Ok(resp) = rx => match resp.error {
                Some(e) => Err(Box::new(e)),
                None => Ok(resp.result),
            },
            () = ctx.done() => Err(ctx.err_boxed()),
            () = self.closed.cancelled() => Err(errorf("mcp: connection closed")),
        }
    }
}

fn read_loop(st: &Mutex<ConnState>, closed: &CancellationToken, r: &mut dyn Read) {
    let mut sc = Scanner::new();
    while let Some(line) = sc.scan(r) {
        if line.is_empty() {
            continue;
        }
        let Ok(resp) = serde_json::from_slice::<RpcResponse>(line) else {
            continue;
        };
        if resp.id == 0 {
            continue;
        }
        let ch = lock(st).pending.remove(&resp.id);
        if let Some(ch) = ch {
            let _ = ch.send(resp);
        }
    }
    closed.cancel();
}

fn write_loop(st: &Mutex<ConnState>, jobs: mpsc::Receiver<Job>) {
    for job in jobs {
        let mut g = lock(st);
        let id = match job.reply {
            Some(tx) => {
                g.next_id += 1;
                let id = g.next_id;
                g.pending.insert(id, tx);
                id
            }
            None => 0,
        };
        let req = RpcRequest {
            jsonrpc: "2.0",
            id,
            method: job.method,
            params: &job.params,
        };
        let res = write_locked(&mut g, &req);
        drop(g);
        let _ = job.wrote.send(res);
    }
}

fn write_locked(st: &mut ConnState, v: &RpcRequest<'_>) -> Result<(), Error> {
    let mut data = serde_json::to_vec(v).map_err(|e| errorf(e.to_string()))?;
    data.push(b'\n');
    st.w.write_all(&data).map_err(|e| errorf(e.to_string()))
}

struct Scanner {
    buf: Vec<u8>,
    start: usize,
    end: usize,
    done: bool,
}

impl Scanner {
    fn new() -> Scanner {
        Scanner {
            buf: vec![0; START_BUF],
            start: 0,
            end: 0,
            done: false,
        }
    }

    fn scan(&mut self, r: &mut dyn Read) -> Option<&[u8]> {
        loop {
            if self.end > self.start || self.done {
                let data = &self.buf[self.start..self.end];
                if let Some(i) = data.iter().position(|&b| b == b'\n') {
                    let s = self.start;
                    self.start += i + 1;
                    return Some(drop_cr(&self.buf[s..s + i]));
                }
                if self.done {
                    if data.is_empty() {
                        return None;
                    }
                    let (s, e) = (self.start, self.end);
                    self.start = e;
                    return Some(drop_cr(&self.buf[s..e]));
                }
            }
            if self.done {
                return None;
            }
            let len = self.buf.len();
            if self.start > 0 && (self.end == len || self.start > len / 2) {
                self.buf.copy_within(self.start..self.end, 0);
                self.end -= self.start;
                self.start = 0;
            }
            if self.end == len {
                if len >= MAX_LINE {
                    self.done = true;
                    self.start = self.end;
                    return None;
                }
                self.buf.resize((len * 2).min(MAX_LINE), 0);
            }
            loop {
                match r.read(&mut self.buf[self.end..]) {
                    Ok(0) => self.done = true,
                    Ok(n) => self.end += n,
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => self.done = true,
                }
                break;
            }
        }
    }
}

fn drop_cr(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r").unwrap_or(line)
}

// ---------------------------------------------------------------- client

/// Transport close hook behind [`Client`].
pub trait Closer: Send + Sync {
    fn close(&self) -> Result<(), Error>;
}

/// Connected MCP client.
pub struct Client {
    pub(crate) server: String,
    pub(crate) conn: Arc<Conn>,
    pub(crate) closer: Option<Box<dyn Closer>>,
}

impl Client {
    pub(crate) async fn initialize(&self, ctx: &Ctx) -> Result<(), Error> {
        let params = json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {
                "name": "noruma",
                "version": "0.1",
            },
        });
        self.conn.call(ctx, "initialize", params).await?;
        self.conn
            .notify("notifications/initialized", json!({}))
            .await
    }

    /// Discovers remote tools and wraps each as a [`Tool`].
    pub async fn tools(&self, ctx: &Ctx) -> Result<Vec<Tool>, Error> {
        let raw = self.conn.call(ctx, "tools/list", json!({})).await?;
        let res = decode::tool_list(raw.as_deref()).map_err(|e| errorf(e.to_string()))?;
        Ok(res.tools.into_iter().map(|rt| self.wrap(rt)).collect())
    }

    fn wrap(&self, rt: RemoteTool) -> Tool {
        let schema: Schema = rt
            .input_schema
            .unwrap_or_else(|| schema::map([("type", schema::s("object"))]));
        let full = tool_name(&self.server, &rt.name);
        let ask = format!("call MCP tool {full}?");
        let conn = Arc::clone(&self.conn);
        let name = rt.name;
        tool::build(Spec {
            name: full,
            description: rt.description,
            prompt: String::new(),
            schema: Some(schema),
            read_only: None,
            concurrent: None,
            permissions: Some(Arc::new(move |_, _, _| permission::ask_user(&ask))),
            run: tool::run_fn(move |ctx, input, tc| {
                let conn = Arc::clone(&conn);
                let name = name.clone();
                Box::pin(async move { Ok(run_remote(&conn, ctx, &name, input, tc).await) })
            }),
            raw_input: false,
        })
    }

    /// Shuts down the client's transport.
    pub fn close(&self) -> Result<(), Error> {
        match &self.closer {
            Some(c) => c.close(),
            None => Ok(()),
        }
    }
}

async fn run_remote(
    conn: &Conn,
    ctx: &Ctx,
    name: &str,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> ToolResult {
    let args = serde_json::from_str::<Value>(input.get()).unwrap_or(Value::Null);
    let params = json!({
        "name": name,
        "arguments": args,
    });
    let raw = match conn.call(ctx, "tools/call", params).await {
        Ok(raw) => raw,
        Err(e) => return tool::errorf(format!("Error: {e}")),
    };
    let res = match decode::call_result(raw.as_deref()) {
        Ok(res) => res,
        Err(e) => return tool::errorf(format!("Error: bad MCP response: {e}")),
    };
    let mut text = String::new();
    for blk in res.content {
        text.push_str(&blk.text);
    }
    ToolResult {
        content: vec![text_block(capture(tc, &text))],
        is_error: res.is_error,
        extra: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn in_process_server_naming_and_call() {
        let add = InProcessTool {
            name: "add".into(),
            description: "add".into(),
            schema: Some(schema::map([("type", schema::s("object"))])),
            handler: handler(|_, _| Box::pin(async { Ok("sum".to_owned()) })),
        };
        let fail = InProcessTool {
            name: "fail".into(),
            description: String::new(),
            schema: None,
            handler: handler(|_, _| Box::pin(async { Err(errorf("boom")) })),
        };
        let tools = in_process_server("calc", &[add, fail]);
        assert_eq!(tools[0].name(), "mcp__calc__add");
        let ctx = Ctx::background();
        let input = RawValue::from_string(r#"{"a":1,"b":2}"#.to_owned()).unwrap();
        let res = tools[0].call(&ctx, &input, None).await.expect("call");
        assert_eq!(res.flatten(), "sum");
        let res = tools[1].call(&ctx, &input, None).await.expect("call");
        assert!(res.is_error);
        assert_eq!(res.flatten(), "Error: boom");
        let pc = permission::Context::default();
        assert_eq!(
            tools[1].check_permissions(&ctx, &input, &pc).message,
            "call MCP tool mcp__calc__fail?"
        );
    }

    fn lines(input: &[u8]) -> Vec<Vec<u8>> {
        let mut sc = Scanner::new();
        let mut r = input;
        let mut out = Vec::new();
        while let Some(l) = sc.scan(&mut r) {
            out.push(l.to_vec());
        }
        out
    }

    #[test]
    fn scanner_splits_lines() {
        assert_eq!(lines(b"a\r\nb\r\r\n\nc"), [&b"a"[..], b"b\r", b"", b"c"]);
        assert_eq!(lines(b"x\r"), [b"x"]);
        assert!(lines(b"").is_empty());
    }

    #[test]
    fn scanner_line_limit() {
        let ok = [vec![b'a'; MAX_LINE - 1], b"\nz".to_vec()].concat();
        assert_eq!(lines(&ok).len(), 2);
        let too_long = [vec![b'a'; MAX_LINE], b"\nz".to_vec()].concat();
        assert!(lines(&too_long).is_empty());
        let at_eof = vec![b'a'; MAX_LINE];
        assert!(lines(&at_eof).is_empty());
        assert_eq!(lines(&vec![b'a'; MAX_LINE - 1]).len(), 1);
        let after = [b"first\n".to_vec(), vec![b'a'; MAX_LINE], b"\n".to_vec()].concat();
        assert_eq!(lines(&after), [b"first"]);
    }
}
