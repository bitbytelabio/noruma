//! Streamable HTTP against scripted servers: legacy sessions, broken streams, tasks, headers.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::{StreamExt as _, stream};
use http::{HeaderMap, HeaderValue};
use noruma_llm::context::{Body, BoxFuture, Ctx, HttpClient, Request, Response, RoundTripper};
use noruma_mcp::http::HttpConfig;
use noruma_mcp::mcp::{Client, tool_name};
use noruma_mcp::protocol::{CallToolResult, ContentBlock, PROTOCOL_VERSION_2_0};
use serde_json::{Value, json};
use tokio::sync::Notify;

type Reply = BoxFuture<'static, Response>;

/// Answers each request with `reply(verb, message, headers)`.
struct Server<F>(F);

impl<F> RoundTripper for Server<F>
where
    F: Fn(String, Value, HeaderMap) -> Reply + Send + Sync,
{
    fn round_trip<'a>(
        &'a self,
        _ctx: &'a Ctx,
        req: Request,
    ) -> BoxFuture<'a, noruma_llm::Result<Response>> {
        let message = serde_json::from_slice(&req.body).unwrap_or_default();
        let reply = (self.0)(req.method, message, req.header);
        Box::pin(async move { Ok(reply.await) })
    }
}

async fn connect(
    reply: impl Fn(String, Value, HeaderMap) -> Reply + Send + Sync + 'static,
) -> noruma_mcp::Result<Client> {
    let mut cfg = HttpConfig::new("s", "http://mcp.test/mcp");
    cfg.http_client = Some(HttpClient::new(Arc::new(Server(reply))));
    Client::connect_http(&Ctx::background(), cfg).await
}

fn response(status: u16, content_type: &'static str, body: Body) -> Response {
    let mut header = HeaderMap::new();
    header.insert("content-type", HeaderValue::from_static(content_type));
    Response {
        status,
        header,
        body,
    }
}

fn json_body(status: u16, body: &Value) -> Response {
    let bytes = body.to_string().into();
    response(
        status,
        "application/json",
        stream::iter([Ok(bytes)]).boxed(),
    )
}

#[expect(clippy::needless_pass_by_value)]
fn result(id: &Value, result: Value) -> Response {
    json_body(
        200,
        &json!({ "jsonrpc": "2.0", "id": id, "result": result }),
    )
}

/// An event stream of `text`, then `rest`.
fn events(text: String, rest: Body) -> Response {
    let body = stream::iter([Ok(text.into())]).chain(rest).boxed();
    response(200, "text/event-stream", body)
}

fn text(id: &Value, text: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": { "content": [{ "type": "text", "text": text }] }
    })
}

/// The handshake of a legacy server, handing out the sessions `s1`, `s2`, and so on.
fn legacy_handshake(message: &Value, sessions: &AtomicUsize) -> Option<Response> {
    match message["method"].as_str()? {
        // The answer of the TypeScript SDK to a request outside a session.
        "server/discover" => Some(json_body(
            400,
            &json!({
                "jsonrpc": "2.0",
                "error": { "code": -32000, "message": "Bad Request: Server not initialized" },
                "id": null
            }),
        )),
        "initialize" => {
            let n = sessions.fetch_add(1, Ordering::SeqCst) + 1;
            let mut resp = result(
                &message["id"],
                json!({ "protocolVersion": "2025-11-25", "capabilities": { "tools": {} } }),
            );
            let session = HeaderValue::from_str(&format!("s{n}")).unwrap();
            resp.header.insert("mcp-session-id", session);
            Some(resp)
        }
        "notifications/initialized" => Some(response(202, "", stream::empty().boxed())),
        _ => None,
    }
}

fn modern_handshake(message: &Value) -> Option<Response> {
    (message["method"] == "server/discover").then(|| {
        result(
            &message["id"],
            json!({
                "resultType": "complete",
                "supportedVersions": [PROTOCOL_VERSION_2_0],
                "capabilities": {}
            }),
        )
    })
}

async fn call(client: &Client, name: &str) -> String {
    let (ctx, _cancel) = Ctx::background().with_timeout(Duration::from_secs(20));
    match client.call_tool(&ctx, name, json!({})).await {
        Ok(res) => res.into_tool_result(None).flatten(),
        Err(e) => format!("Error: {e}"),
    }
}

#[tokio::test]
async fn an_expired_legacy_session_is_renewed_once_for_all_calls() {
    let sessions = Arc::new(AtomicUsize::new(0));
    let opened = Arc::clone(&sessions);
    let client = connect(move |_, message, headers| {
        if let Some(resp) = legacy_handshake(&message, &sessions) {
            return Box::pin(async { resp });
        }
        let session = headers["mcp-session-id"].to_str().unwrap().to_owned();
        Box::pin(async move {
            // The server restarted since it handed out s1.
            if session == "s1" {
                let error = json!({ "code": -32001, "message": "Session not found" });
                return json_body(
                    404,
                    &json!({ "jsonrpc": "2.0", "id": null, "error": error }),
                );
            }
            json_body(200, &text(&message["id"], &session))
        })
    })
    .await
    .expect("connect");
    let got = tokio::join!(call(&client, "a"), call(&client, "b"));
    assert_eq!(got, ("s2".to_owned(), "s2".to_owned()));
    assert_eq!(opened.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_dropped_legacy_call_is_cancelled_on_the_server() {
    let cancelled = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&cancelled);
    let started = Arc::new(Notify::new());
    let received = Arc::clone(&started);
    let done = Arc::new(Notify::new());
    let notified = Arc::clone(&done);
    let sessions = AtomicUsize::new(0);
    let client = connect(move |_, message, _| {
        if let Some(resp) = legacy_handshake(&message, &sessions) {
            return Box::pin(async { resp });
        }
        if message["method"] == "notifications/cancelled" {
            let id = message["params"]["requestId"].clone();
            seen.lock().unwrap().push(id);
            notified.notify_one();
            return Box::pin(async { response(202, "", stream::empty().boxed()) });
        }
        if message["method"] == "tools/call" {
            received.notify_one();
        }
        Box::pin(std::future::pending())
    })
    .await
    .expect("connect");
    let ctx = Ctx::background();
    tokio::select! {
        () = started.notified() => {}
        _ = client.call_tool(&ctx, "scan", json!({})) => panic!("call ended before it was dropped"),
        () = tokio::time::sleep(Duration::from_secs(5)) => panic!("server never got the call"),
    }
    tokio::time::timeout(Duration::from_secs(5), done.notified())
        .await
        .expect("dropping the call sends a cancellation");
    assert_eq!(*cancelled.lock().unwrap(), [json!(3)]);
}

#[tokio::test]
async fn a_legacy_server_asking_during_a_call_is_answered() {
    let answered = Arc::new(Notify::new());
    let sessions = AtomicUsize::new(0);
    let client = connect(move |_, message, _| {
        if let Some(resp) = legacy_handshake(&message, &sessions) {
            return Box::pin(async { resp });
        }
        if message["id"] == "ask" {
            assert_eq!(message["error"]["code"], -32601);
            answered.notify_one();
            return Box::pin(async { response(202, "", stream::empty().boxed()) });
        }
        // The response waits for the client's reply.
        let answered = Arc::clone(&answered);
        let ask = json!({ "jsonrpc": "2.0", "id": "ask", "method": "roots/list" });
        let answer = stream::once(async move {
            answered.notified().await;
            Ok(format!("data: {}\n\n", text(&message["id"], "done")).into())
        });
        Box::pin(async move { events(format!("data: {ask}\n\n"), answer.boxed()) })
    })
    .await
    .expect("connect");
    let got = tokio::time::timeout(Duration::from_secs(5), call(&client, "a")).await;
    assert_eq!(got.as_deref(), Ok("done"));
}

#[tokio::test]
async fn a_legacy_stream_ended_early_is_resumed() {
    let resumed = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&resumed);
    let sessions = AtomicUsize::new(0);
    let call_id = Mutex::new(Value::Null);
    let client = connect(move |verb, message, headers| {
        if let Some(resp) = legacy_handshake(&message, &sessions) {
            return Box::pin(async { resp });
        }
        if verb == "GET" {
            let mut seen = seen.lock().unwrap();
            seen.push(headers["last-event-id"].to_str().unwrap().to_owned());
            let reply = if seen.len() == 1 {
                "id: e2\nretry: 1\ndata: \n\n".to_owned()
            } else {
                format!("data: {}\n\n", text(&call_id.lock().unwrap(), "late"))
            };
            return Box::pin(async { events(reply, stream::empty().boxed()) });
        }
        *call_id.lock().unwrap() = message["id"].clone();
        // `e9` was never finished: resuming after it would lose the event.
        let start = "retry: 1\nid: e1\ndata:\n\nid: e9\ndata: {\"cut".to_owned();
        Box::pin(async { events(start, stream::empty().boxed()) })
    })
    .await
    .expect("connect");
    assert_eq!(call(&client, "slow").await, "late");
    assert_eq!(*resumed.lock().unwrap(), ["e1", "e2"]);
}

#[tokio::test]
async fn close_ends_calls_in_flight() {
    let client = connect(|_, message, _| match modern_handshake(&message) {
        Some(resp) => Box::pin(async { resp }),
        None => Box::pin(std::future::pending()),
    })
    .await
    .expect("connect");
    let (got, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(call(&client, "a"), async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            client.close().expect("close");
        })
    })
    .await
    .expect("the call ends with the client");
    assert_eq!(got, "Error: mcp http: client closed");
}

/// A server whose tool starts the task `t`, answering the n-th `tasks/get` with `poll(n)`.
async fn task_client(
    cancels: Arc<AtomicUsize>,
    poll: impl Fn(usize, &Value) -> Reply + Send + Sync + 'static,
) -> Client {
    let polls = AtomicUsize::new(0);
    connect(move |_, message, _| {
        if let Some(resp) = modern_handshake(&message) {
            return Box::pin(async { resp });
        }
        let id = message["id"].clone();
        match message["method"].as_str() {
            Some("tasks/get") => poll(polls.fetch_add(1, Ordering::SeqCst), &id),
            Some("tasks/cancel") => {
                cancels.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move { result(&id, json!({})) })
            }
            _ => Box::pin(async move {
                let task = json!({ "resultType": "task", "taskId": "t", "pollIntervalMs": 10 });
                result(&id, task)
            }),
        }
    })
    .await
    .expect("connect")
}

#[tokio::test]
async fn a_failed_poll_does_not_lose_the_task() {
    let cancels = Arc::new(AtomicUsize::new(0));
    let client = task_client(Arc::clone(&cancels), |n, id| {
        let resp = if n < 3 {
            json_body(502, &json!({}))
        } else {
            let done = json!({ "content": [{ "type": "text", "text": "found" }] });
            result(
                id,
                json!({ "taskId": "t", "status": "completed", "result": done }),
            )
        };
        Box::pin(async { resp })
    })
    .await;
    assert_eq!(call(&client, "scan").await, "found");
    assert_eq!(cancels.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_task_is_cancelled_when_its_caller_leaves_during_a_poll() {
    let cancels = Arc::new(AtomicUsize::new(0));
    let polling = Arc::new(Notify::new());
    let reached = Arc::clone(&polling);
    let client = task_client(Arc::clone(&cancels), move |_, id| {
        let (id, reached) = (id.clone(), Arc::clone(&reached));
        Box::pin(async move {
            reached.notify_one();
            tokio::time::sleep(Duration::from_millis(100)).await;
            json_body(499, &json!({ "id": id }))
        })
    })
    .await;
    let (ctx, cancel) = Ctx::background().with_cancel();
    let (res, ()) = tokio::join!(client.call_tool(&ctx, "scan", json!({})), async {
        polling.notified().await;
        cancel.cancel();
    });
    assert!(res.is_err());
    assert_eq!(cancels.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_list_changed_while_it_was_read_is_not_cached() {
    let lists = Arc::new(AtomicUsize::new(0));
    let client = connect(move |_, message, _| {
        if let Some(resp) = modern_handshake(&message) {
            return Box::pin(async { resp });
        }
        let n = lists.fetch_add(1, Ordering::SeqCst);
        let changed = json!({ "method": "notifications/tools/list_changed" });
        let list = json!({
            "id": message["id"],
            "result": { "tools": [{ "name": format!("t{n}") }], "ttlMs": 60000 }
        });
        let body = format!("data: {changed}\n\ndata: {list}\n\n");
        Box::pin(async { events(body, stream::empty().boxed()) })
    })
    .await
    .expect("connect");
    for name in ["t0", "t1"] {
        let tools = client.list_tools(&Ctx::background()).await.expect("tools");
        assert_eq!(tools[0].name, name);
    }
}

#[tokio::test]
async fn names_http_headers_cannot_carry_are_encoded() {
    let client = connect(|_, message, headers| {
        let resp = modern_handshake(&message).unwrap_or_else(|| {
            assert_eq!(headers["mcp-name"], "=?base64?ZmlsZTovLy90w6BpLnR4dA==?=");
            result(&message["id"], json!({ "contents": [] }))
        });
        Box::pin(async { resp })
    })
    .await
    .expect("connect");
    let uri = "file:///t\u{e0}i.txt";
    client
        .read_resource(&Ctx::background(), uri)
        .await
        .expect("read");
    let mut args = BTreeMap::new();
    args.insert("k".to_owned(), "v".to_owned());
    client
        .get_prompt(&Ctx::background(), uri, args)
        .await
        .expect("prompt");
}

#[tokio::test]
async fn listed_tools_are_ones_providers_accept() {
    let client = connect(|_, message, _| {
        let resp = modern_handshake(&message).unwrap_or_else(|| {
            let tools = json!([
                { "name": "admin.tools.list" },
                { "name": "admin.tools.list" },
                { "name": "x".repeat(200), "inputSchema": {} },
                { "name": "either", "inputSchema": {
                    "properties": { "a": {} },
                    "anyOf": [{ "required": ["a"] }]
                } },
            ]);
            result(&message["id"], json!({ "tools": tools }))
        });
        Box::pin(async { resp })
    })
    .await
    .expect("connect");
    let tools = client.tools(&Ctx::background()).await.expect("tools");
    let names: Vec<&str> = tools.iter().map(|t| t.name()).collect();
    let long = tool_name("s", &"x".repeat(200));
    assert_eq!(names, ["mcp__s__admin_tools_list", &long, "mcp__s__either"]);
    assert!(long.len() < 128);
    assert_ne!(long, tool_name("s", &"x".repeat(201)));
    for tool in &tools {
        let schema = tool.input_schema().expect("schema");
        assert_eq!(schema["type"], "object", "{}", tool.name());
        assert!(!schema.contains_key("anyOf"));
    }
}

#[test]
fn an_image_providers_refuse_becomes_text() {
    let cases = [
        // A PNG header of 800x600 called a JPEG, and one of 1280x9000.
        (
            "image/jpeg",
            "iVBORw0KGgoAAAANSUhEUgAAAyAAAAJY",
            Some("image/png"),
        ),
        ("image/png", "iVBORw0KGgoAAAANSUhEUgAABQAAACMo", None),
        ("image/svg+xml", "PHN2Zz48L3N2Zz4=", None),
        ("image/png", "iVBORw0KGgo-", None),
    ];
    // The most `Read` shows, and one byte more.
    let png = |bytes: usize| {
        let mut data = "iVBORw0KGgoAAAANSUhEUgAAAyAAAAJY".to_owned();
        data.push_str(&"AAAA".repeat(bytes / 3 - 8));
        data.push_str(["", "AA==", "AAA="][bytes % 3]);
        data
    };
    let (most, over) = (png(5 << 20), png((5 << 20) + 1));
    let cases = cases.into_iter().chain([
        ("image/png", most.as_str(), Some("image/png")),
        ("image/png", over.as_str(), None),
    ]);
    for (mime, data, shown) in cases {
        let res = CallToolResult {
            content: vec![ContentBlock::image(mime, data)],
            ..Default::default()
        };
        let block = serde_json::to_value(&res.into_tool_result(None).content[0]).unwrap();
        match shown {
            Some(media_type) => assert_eq!(block["source"]["media_type"], media_type),
            None => assert!(
                block["text"]
                    .as_str()
                    .unwrap()
                    .starts_with("[image not shown: "),
                "{block}"
            ),
        }
    }
}
