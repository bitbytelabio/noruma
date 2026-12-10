//! Runs the session on its own task: `Session::prompt` borrows the session for the stream's
//! lifetime, so the UI talks to it through channels instead.

use futures::StreamExt as _;
use noruma_agentcore::Session;
use noruma_harness::Event;
use noruma_llm::context::Ctx;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

pub(crate) enum AgentCmd {
    Prompt(String),
    /// Cancels the running turn; ignored while idle.
    Cancel,
}

pub(crate) enum AgentMsg {
    Event(Event),
    /// The prompt stream ended; the session accepts the next prompt.
    TurnDone,
}

/// Dropping the command sender cancels a running turn, then closes the session and ends the task.
pub(crate) fn spawn_driver(
    mut session: Session,
) -> (
    mpsc::UnboundedSender<AgentCmd>,
    mpsc::UnboundedReceiver<AgentMsg>,
    JoinHandle<()>,
) {
    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
    let (msg_tx, msg_rx) = mpsc::unbounded_channel();
    let task = tokio::spawn(async move {
        while let Some(cmd) = cmd_rx.recv().await {
            let AgentCmd::Prompt(text) = cmd else {
                continue;
            };
            let (ctx, cancel) = Ctx::background().with_cancel();
            let mut stream = session.prompt(&ctx, text).await;
            let mut cancelled = false;
            loop {
                tokio::select! {
                    ev = stream.next() => match ev {
                        Some(ev) => {
                            // A gone UI still lets the turn finish so the session stays consistent.
                            let _ = msg_tx.send(AgentMsg::Event(ev));
                        }
                        None => break,
                    },
                    cmd = cmd_rx.recv(), if !cancelled => match cmd {
                        Some(AgentCmd::Cancel) | None => {
                            cancel.cancel();
                            cancelled = true;
                        }
                        // The UI steers through the inbox while busy; it never sends a prompt.
                        Some(AgentCmd::Prompt(_)) => {}
                    },
                }
            }
            drop(stream);
            let _ = msg_tx.send(AgentMsg::TurnDone);
        }
        session.close_async().await;
    });
    (cmd_tx, msg_rx, task)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use noruma_agentcore::Options;
    use noruma_harness::QueryDeps;
    use noruma_harness::query::CallModelFn;
    use noruma_llm::error::LlmError;
    use noruma_llm::types::{StreamEvent, Usage};
    use noruma_permission::PermissionMode;

    use super::*;

    pub(crate) fn text_turn(t: &str) -> Vec<StreamEvent> {
        vec![
            StreamEvent::TextDelta(t.into()),
            StreamEvent::MessageDelta {
                stop_reason: Some("end_turn".into()),
                usage: Usage::default(),
            },
            StreamEvent::MessageStop,
        ]
    }

    /// A model answering call `i` with `turns[i]`, the last turn after that.
    pub(crate) fn scripted(turns: Vec<Vec<StreamEvent>>) -> CallModelFn {
        let n = AtomicUsize::new(0);
        Arc::new(move |_ctx, _req| {
            let i = n.fetch_add(1, Ordering::SeqCst).min(turns.len() - 1);
            let items: Vec<Result<StreamEvent, LlmError>> =
                turns[i].iter().cloned().map(Ok).collect();
            futures::stream::iter(items).boxed()
        })
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn prompt_streams_events_then_turn_done_and_drop_closes() {
        let inbox = noruma_harness::Inbox::new();
        let session = Session::new(Options {
            inbox: Some(Arc::clone(&inbox)),
            tools: Some(vec![]),
            disable_background_tasks: true,
            permission_mode: PermissionMode::BypassPermissions,
            deps: QueryDeps {
                call_model: Some(scripted(vec![text_turn("done")])),
                ..QueryDeps::default()
            },
            ..Options::default()
        });
        let (cmds, mut msgs, task) = spawn_driver(session);
        cmds.send(AgentCmd::Prompt("go".into())).ok();
        let mut seen = Vec::new();
        loop {
            let msg = tokio::time::timeout(Duration::from_secs(5), msgs.recv())
                .await
                .expect("driver answers within 5s")
                .expect("driver alive");
            match msg {
                AgentMsg::Event(Event::Text(t)) => seen.push(format!("text:{t}")),
                AgentMsg::Event(ev @ Event::Result(_)) => seen.push(ev.kind().to_owned()),
                AgentMsg::Event(_) => {}
                AgentMsg::TurnDone => {
                    seen.push("done".into());
                    break;
                }
            }
        }
        assert_eq!(seen, ["text:done", "result", "done"]);
        drop(cmds);
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("driver ends after the sender drops")
            .expect("driver task does not panic");
    }
}
