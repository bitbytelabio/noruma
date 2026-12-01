//! Stdio MCP server subprocess client.

use std::collections::BTreeMap;
use std::io::{self, ErrorKind, PipeReader, PipeWriter, Read, Write};
use std::os::fd::AsFd;
use std::path::Path;
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use noruma_llm::context::{Ctx, Error, errorf};
use noruma_tool::sys::{self, OsSys, Sys};
use rustix::event::{PollFd, PollFlags, poll};
use rustix::io::Errno;

use super::mcp::{Client, Closer, Conn, lock};
use super::process;

/// Spawns `command args...` as an MCP stdio server and completes the initialize handshake.
pub async fn new_stdio_client(
    ctx: &Ctx,
    server: &str,
    command: &str,
    env: &BTreeMap<String, String>,
    args: &[String],
) -> Result<Client, Error> {
    new_stdio_client_with(&OsSys, ctx, server, command, env, args).await
}

/// [`new_stdio_client`] reading environment and `PATH` from `sys`.
pub async fn new_stdio_client_with(
    sys: &dyn Sys,
    ctx: &Ctx,
    server: &str,
    command: &str,
    env: &BTreeMap<String, String>,
    args: &[String],
) -> Result<Client, Error> {
    let mut cmd = process::command(sys, command, args);
    if !env.is_empty() {
        let mut e = sys.environ();
        e.extend(env.iter().map(|(k, v)| (k.clone(), v.clone())));
        cmd.env = Some(e);
    }
    let p = pipes().map_err(|e| errorf(format!("{PIPE_SYSCALL}: {e}")))?;
    let mut c = cmd.prepare(sys).map_err(errorf)?;
    c.stdin(Stdio::from(p.child_stdin))
        .stdout(Stdio::from(p.child_stdout))
        .stderr(Stdio::null());
    let child = c.spawn().map_err(|e| errorf(cmd.spawn_error(&e)))?;
    drop(c);
    let (stdin, stdout) = (Arc::new(p.stdin), Arc::new(p.stdout));
    let client = Client {
        server: server.to_owned(),
        conn: Conn::new(
            Box::new(SharedReader(Arc::clone(&stdout))),
            Box::new(SharedWriter(Arc::clone(&stdin))),
        ),
        closer: Some(Box::new(StdioCloser {
            child: Mutex::new(Some(child)),
            stdin,
            stdout,
        })),
    };
    if let Err(e) = client.initialize(ctx).await {
        let _ = client.close();
        return Err(e);
    }
    Ok(client)
}

#[cfg(test)]
pub(crate) async fn new_client_with_conn(
    ctx: &Ctx,
    server: &str,
    r: Box<dyn std::io::Read + Send>,
    w: Box<dyn Write + Send>,
    closer: Option<Box<dyn Closer>>,
) -> Result<Client, Error> {
    let c = Client {
        server: server.to_owned(),
        conn: Conn::new(r, w),
        closer,
    };
    if let Err(e) = c.initialize(ctx).await {
        let _ = c.close();
        return Err(e);
    }
    Ok(c)
}

const PIPE_SYSCALL: &str = if cfg!(target_os = "linux") {
    "pipe2"
} else {
    "pipe"
};

struct Pipes {
    stdin: PollPipe<PipeWriter>,
    child_stdin: PipeReader,
    stdout: PollPipe<PipeReader>,
    child_stdout: PipeWriter,
}

fn pipes() -> io::Result<Pipes> {
    let (child_stdin, stdin) = io::pipe()?;
    let (stdout, child_stdout) = io::pipe()?;
    Ok(Pipes {
        stdin: PollPipe::new("|1", stdin)?,
        child_stdin,
        stdout: PollPipe::new("|0", stdout)?,
        child_stdout,
    })
}

struct PollPipe<F> {
    name: &'static str,
    f: Mutex<Option<F>>,
    closing: AtomicBool,
    wake_r: PipeReader,
    wake_w: PipeWriter,
}

impl<F: AsFd> PollPipe<F> {
    fn new(name: &'static str, f: F) -> io::Result<PollPipe<F>> {
        rustix::io::ioctl_fionbio(&f, true)?;
        let (wake_r, wake_w) = io::pipe()?;
        Ok(PollPipe {
            name,
            f: Mutex::new(Some(f)),
            closing: AtomicBool::new(false),
            wake_r,
            wake_w,
        })
    }

    fn io<T>(
        &self,
        g: Option<&F>,
        op: &str,
        events: PollFlags,
        mut call: impl FnMut(&F) -> io::Result<T>,
    ) -> io::Result<T> {
        loop {
            let Some(f) = g.filter(|_| !self.closing.load(Ordering::Acquire)) else {
                return Err(io::Error::other(sys::path_error_text(
                    op,
                    Path::new(self.name),
                    "file already closed",
                )));
            };
            match call(f) {
                Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(io::Error::other(sys::path_error(
                        op,
                        Path::new(self.name),
                        &e,
                    )));
                }
                Ok(v) => return Ok(v),
            }
            let mut fds = [
                PollFd::new(f, events),
                PollFd::new(&self.wake_r, PollFlags::IN),
            ];
            match poll(&mut fds, None) {
                Ok(_) | Err(Errno::INTR) => {}
                Err(e) => {
                    return Err(io::Error::other(sys::path_error(
                        op,
                        Path::new(self.name),
                        &e.into(),
                    )));
                }
            }
        }
    }

    fn close(&self) {
        if !self.closing.swap(true, Ordering::AcqRel) {
            (&self.wake_w)
                .write_all(&[0])
                .expect("the mcp wake pipe takes one byte");
        }
        lock(&self.f).take();
    }
}

impl PollPipe<PipeWriter> {
    fn write_all(&self, data: &[u8]) -> io::Result<()> {
        let g = lock(&self.f);
        let mut off = 0;
        while off < data.len() {
            off += self.io(g.as_ref(), "write", PollFlags::OUT, |mut f| {
                f.write(&data[off..])
            })?;
        }
        Ok(())
    }
}

struct SharedReader(Arc<PollPipe<PipeReader>>);

impl Read for SharedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let g = lock(&self.0.f);
        self.0
            .io(g.as_ref(), "read", PollFlags::IN, |mut f| f.read(buf))
    }
}

struct SharedWriter(Arc<PollPipe<PipeWriter>>);

impl Write for SharedWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.0.write_all(data)?;
        Ok(data.len())
    }
    fn write_all(&mut self, data: &[u8]) -> io::Result<()> {
        self.0.write_all(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct StdioCloser {
    child: Mutex<Option<Child>>,
    stdin: Arc<PollPipe<PipeWriter>>,
    stdout: Arc<PollPipe<PipeReader>>,
}

impl Closer for StdioCloser {
    fn close(&self) -> Result<(), Error> {
        self.stdin.close();
        let child = lock(&self.child).take();
        if let Some(mut child) = child {
            let _ = child.kill();
            let _ = child.wait();
            self.stdout.close();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead as _, BufReader};
    use std::thread;
    use std::time::Duration;

    use serde_json::Value;
    use serde_json::value::RawValue;

    use super::*;

    fn fake_server(r: io::PipeReader, mut w: io::PipeWriter, hold: &'static [&'static str]) {
        let mut held: Option<Vec<u8>> = None;
        for line in BufReader::new(r).lines() {
            let Ok(line) = line else { return };
            let Ok(Value::Object(req)) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let Some(id) = req.get("id") else { continue };
            let method = req.get("method").and_then(Value::as_str).unwrap_or("");
            let result = match method {
                "initialize" => r#"{"protocolVersion":"2024-11-05"}"#,
                "tools/list" => {
                    r#"{"tools":[{"name":"echo","description":"echoes","inputSchema":{"type":"object"}}]}"#
                }
                "tools/call" => r#"{"content":[{"type":"text","text":"echoed!"}]}"#,
                _ => "null",
            };
            let resp =
                format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{result}}}\n").into_bytes();
            if let Some(h) = held.take() {
                let _ = w.write_all(&h);
            }
            if hold.contains(&method) {
                held = Some(resp);
            } else if w.write_all(&resp).is_err() {
                return;
            }
        }
    }

    async fn pipe_client(hold: &'static [&'static str]) -> Client {
        let (c_reader, s_writer) = io::pipe().expect("pipe");
        let (s_reader, c_writer) = io::pipe().expect("pipe");
        thread::spawn(move || fake_server(s_reader, s_writer, hold));
        new_client_with_conn(
            &Ctx::background(),
            "srv",
            Box::new(c_reader),
            Box::new(c_writer),
            None,
        )
        .await
        .expect("init")
    }

    #[tokio::test]
    async fn stdio_client_over_pipes() {
        let client = pipe_client(&[]).await;
        let tools = client.tools(&Ctx::background()).await.expect("tools");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name(), "mcp__srv__echo");
        let input = RawValue::from_string(r#"{"msg":"hi"}"#.to_owned()).unwrap();
        let res = tools[0]
            .call(&Ctx::background(), &input, None)
            .await
            .expect("call");
        assert!(res.flatten().contains("echoed!"));
        assert!(client.close().is_ok());
    }

    #[tokio::test]
    async fn cancelled_call_leaves_pending_entry() {
        let client = pipe_client(&["tools/list"]).await;
        let (ctx, cancel) = Ctx::background().with_cancel();
        let canceller = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            cancel.cancel();
        });
        let err = client.tools(&ctx).await.err().expect("cancelled");
        assert_eq!(err.to_string(), "context canceled");
        canceller.await.expect("canceller");
        assert_eq!(lock(&client.conn.st).pending.len(), 1);
        let (ctx, _cancel) = Ctx::background().with_timeout(Duration::from_millis(300));
        let err = client.tools(&ctx).await.err().expect("held");
        assert_eq!(err.to_string(), "context deadline exceeded");
        assert_eq!(lock(&client.conn.st).pending.len(), 1);
    }

    #[tokio::test]
    async fn closed_stream_fails_calls() {
        let (c_reader, s_writer) = io::pipe().expect("pipe");
        let (s_reader, c_writer) = io::pipe().expect("pipe");
        thread::spawn(move || {
            let mut r = BufReader::new(s_reader);
            let mut line = String::new();
            let _ = r.read_line(&mut line);
            drop(s_writer);
            let _ = io::copy(&mut r, &mut io::sink());
        });
        let err = new_client_with_conn(
            &Ctx::background(),
            "s",
            Box::new(c_reader),
            Box::new(c_writer),
            None,
        )
        .await
        .err()
        .expect("closed");
        assert_eq!(err.to_string(), "mcp: connection closed");
    }
}
