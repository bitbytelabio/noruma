//! [`CellPort`] over the Python kernel's NDJSON pipes.

use serde::Deserialize;
use serde_json::json;
use tokio::io::{AsyncWriteExt as _, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout};

use super::cell::{CellPort, CellReply, PortEvent, ToolReply};

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Frame {
    Result(CellReply),
    ToolCall {
        id: u64,
        call: u64,
        name: String,
        // `RawValue` cannot sit inside an internally tagged enum.
        #[serde(default)]
        args: serde_json::Value,
    },
    Progress {
        id: u64,
        #[serde(default)]
        text: String,
    },
}

pub(crate) struct PythonPort<'kernel> {
    pub(crate) child: &'kernel Child,
    pub(crate) stdin: &'kernel mut ChildStdin,
    pub(crate) stdout: &'kernel mut Lines<BufReader<ChildStdout>>,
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
            let line = self.stdout.next_line().await.ok()??;
            let Ok(frame) = serde_json::from_str::<Frame>(&line) else {
                continue;
            };
            match frame {
                Frame::Result(r) if r.id == self.id => return Some(PortEvent::Finished(r)),
                Frame::Progress { id, text } if id == self.id => {
                    return Some(PortEvent::Progress(text));
                }
                Frame::ToolCall {
                    id,
                    call,
                    name,
                    args,
                } => {
                    if id != self.id {
                        let r = ToolReply {
                            ok: false,
                            text: format!("eval cell {id} already finished"),
                        };
                        self.send(id, call, r).await.ok()?;
                        continue;
                    }
                    let args = if args.is_null() {
                        serde_json::Value::Object(serde_json::Map::new())
                    } else {
                        args
                    };
                    let Ok(args) = serde_json::value::to_raw_value(&args) else {
                        continue;
                    };
                    return Some(PortEvent::ToolCall { call, name, args });
                }
                Frame::Result(_) | Frame::Progress { .. } => {}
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
