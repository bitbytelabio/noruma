//! [`CellPort`] over the Python kernel's NDJSON pipes.

use serde::Deserialize;
use serde_json::json;
use serde_json::value::RawValue;
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};

use super::cell::{CellPort, CellReply, PortEvent, ToolReply, empty_args};

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum FrameKind {
    Result,
    ToolCall,
    Progress,
}

// Keep `args` directly on the frame: an internally tagged enum buffers it before
// deserialization and loses the raw JSON.
#[derive(Deserialize)]
struct Frame {
    #[serde(rename = "type")]
    kind: FrameKind,
    id: u64,
    call: Option<u64>,
    name: Option<String>,
    args: Option<Box<RawValue>>,
    #[serde(default)]
    text: String,
    #[serde(flatten)]
    result: CellReply,
}

/// Longest line of a kernel: a report with its images, or the input of a tool call.
const MAX_LINE: usize = 64 << 20;

/// What a kernel writes, line by line.
pub(crate) struct KernelLines {
    from: BufReader<ChildStdout>,
    /// The line so far. It stays when the wait for the rest of it is given up.
    line: Vec<u8>,
}

impl KernelLines {
    pub(crate) fn new(stdout: ChildStdout) -> Self {
        Self {
            from: BufReader::new(stdout),
            line: Vec::new(),
        }
    }

    /// The next line; `None` when the kernel is gone or writes one without end.
    async fn next(&mut self) -> Option<Vec<u8>> {
        loop {
            let there = self.from.fill_buf().await.ok()?;
            if there.is_empty() {
                return None;
            }
            let end = there.iter().position(|&byte| byte == b'\n');
            let part = end.map_or(there.len(), |end| end + 1);
            self.line.extend_from_slice(&there[..part]);
            self.from.consume(part);
            if self.line.len() > MAX_LINE {
                return None;
            }
            if end.is_some() {
                return Some(std::mem::take(&mut self.line));
            }
        }
    }
}

pub(crate) struct PythonPort<'kernel> {
    pub(crate) child: &'kernel Child,
    pub(crate) stdin: &'kernel mut ChildStdin,
    pub(crate) stdout: &'kernel mut KernelLines,
    /// Id of the running cell.
    pub(crate) id: u64,
}

impl PythonPort<'_> {
    async fn send(&mut self, id: u64, call: u64, r: ToolReply) -> Result<(), ()> {
        let mut line =
            json!({"type": "tool_reply", "id": id, "call": call, "ok": r.ok, "text": r.text})
                .to_string();
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await.map_err(|_| ())
    }
}

impl CellPort for PythonPort<'_> {
    async fn next(&mut self) -> Option<PortEvent> {
        loop {
            let line = self.stdout.next().await?;
            let Ok(frame) = serde_json::from_slice::<Frame>(&line) else {
                continue;
            };
            let id = frame.id;
            match frame.kind {
                FrameKind::Result if id == self.id => {
                    return Some(PortEvent::Finished(frame.result));
                }
                FrameKind::Progress if id == self.id => {
                    return Some(PortEvent::Progress(frame.text));
                }
                FrameKind::ToolCall => {
                    let (Some(call), Some(name)) = (frame.call, frame.name) else {
                        continue;
                    };
                    if id != self.id {
                        let r = ToolReply {
                            ok: false,
                            text: format!("eval cell {id} already finished"),
                        };
                        self.send(id, call, r).await.ok()?;
                        continue;
                    }
                    let args = frame.args.unwrap_or_else(empty_args);
                    return Some(PortEvent::ToolCall { call, name, args });
                }
                FrameKind::Result | FrameKind::Progress => {}
            }
        }
    }

    async fn reply(&mut self, call: u64, r: ToolReply) -> Result<(), ()> {
        self.send(self.id, call, r).await
    }

    fn interrupt(&mut self) {
        if let Some(pid) = self
            .child
            .id()
            .and_then(|p| i32::try_from(p).ok())
            .and_then(rustix::process::Pid::from_raw)
            && rustix::process::kill_process_group(pid, rustix::process::Signal::INT).is_err()
        {
            let _ = rustix::process::kill_process(pid, rustix::process::Signal::INT);
        }
    }
}
