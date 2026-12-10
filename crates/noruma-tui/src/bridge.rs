//! Connects a session's interactive callbacks to the UI.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use noruma_harness::Inbox;
use noruma_llm::context::Ctx;
use noruma_permission::{CanUseTool, Context, Decision, PermissionMode};
use noruma_tool::ask::{Answer, AskUserFunc, Question};
use serde_json::value::RawValue;
use tokio::sync::{mpsc, oneshot};

pub(crate) enum BridgeEvent {
    Permission(PermissionRequest),
    Ask(AskRequest),
}

pub(crate) struct PermissionRequest {
    pub tool: String,
    /// Raw JSON tool input.
    pub input: String,
    pub mode: PermissionMode,
    pub reply: oneshot::Sender<PermissionReply>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PermissionReply {
    AllowOnce,
    /// Allow this call and, until the bridge is dropped, every later call of the same tool.
    AllowSession,
    /// Deny with a reason; empty means "user denied".
    Deny(String),
    /// Allow with this replacement input, already validated as JSON.
    Edit(String),
}

pub(crate) struct AskRequest {
    pub question: Question,
    pub reply: oneshot::Sender<Answer>,
}

/// Routes a session's permission prompts, questions and steering messages through the UI.
///
/// Build the session with [`Bridge::can_use_tool`], [`Bridge::ask_user`] and [`Bridge::inbox`] in
/// its options, then hand both to [`crate::TuiRunner::new`].
pub struct Bridge {
    tx: mpsc::UnboundedSender<BridgeEvent>,
    rx: Mutex<Option<mpsc::UnboundedReceiver<BridgeEvent>>>,
    inbox: Arc<Inbox>,
    session_allow: Arc<Mutex<HashSet<String>>>,
}

impl Default for Bridge {
    fn default() -> Self {
        Self::new()
    }
}

impl Bridge {
    #[must_use]
    pub fn new() -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            tx,
            rx: Mutex::new(Some(rx)),
            inbox: Inbox::new(),
            session_allow: Arc::default(),
        }
    }

    /// Approval callback for `Options::can_use_tool`. It blocks its caller until the operator
    /// answers, which the harness allows: it runs the callback on a blocking thread.
    #[must_use]
    pub fn can_use_tool(&self) -> CanUseTool {
        let tx = self.tx.clone();
        let session_allow = Arc::clone(&self.session_allow);
        Arc::new(move |tool: &str, input: &RawValue, ctx: &Context| {
            if lock(&session_allow).contains(tool) {
                return Decision::allow();
            }
            let (reply, reply_rx) = oneshot::channel();
            let req = PermissionRequest {
                tool: tool.to_owned(),
                input: input.get().to_owned(),
                mode: ctx.mode,
                reply,
            };
            if tx.send(BridgeEvent::Permission(req)).is_err() {
                return Decision::deny("noruma-tui is not running");
            }
            match reply_rx.blocking_recv() {
                Err(_) => Decision::deny("approval cancelled"),
                Ok(PermissionReply::AllowOnce) => Decision::allow(),
                Ok(PermissionReply::AllowSession) => {
                    lock(&session_allow).insert(tool.to_owned());
                    Decision::allow()
                }
                Ok(PermissionReply::Deny(reason)) if reason.is_empty() => {
                    Decision::deny("user denied")
                }
                Ok(PermissionReply::Deny(reason)) => Decision::deny(reason),
                Ok(PermissionReply::Edit(json)) => match RawValue::from_string(json) {
                    Ok(raw) => Decision {
                        updated_input: Some(raw),
                        ..Decision::allow()
                    },
                    Err(_) => Decision::deny("edited input is not JSON"),
                },
            }
        })
    }

    /// Question callback for `Options::ask_user`; an unanswered or skipped question yields an
    /// empty [`Answer`].
    #[must_use]
    pub fn ask_user(&self) -> AskUserFunc {
        let tx = self.tx.clone();
        Arc::new(move |_ctx: &Ctx, question: Question| {
            let tx = tx.clone();
            Box::pin(async move {
                let (reply, reply_rx) = oneshot::channel();
                if tx
                    .send(BridgeEvent::Ask(AskRequest { question, reply }))
                    .is_err()
                {
                    return Answer::default();
                }
                reply_rx.await.unwrap_or_default()
            })
        })
    }

    /// Steering queue for `Options::inbox`; the composer pushes here while a turn runs.
    #[must_use]
    pub fn inbox(&self) -> Arc<Inbox> {
        Arc::clone(&self.inbox)
    }

    /// The UI's end of the channel; `None` after the first call.
    pub(crate) fn take_events(&self) -> Option<mpsc::UnboundedReceiver<BridgeEvent>> {
        lock(&self.rx).take()
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock()
        .expect("no code panics while holding a bridge lock")
}

#[cfg(test)]
mod tests {
    use noruma_permission::Behavior;
    use noruma_tool::ask::QuestionOption;

    use super::*;

    fn raw(s: &str) -> Box<RawValue> {
        RawValue::from_string(s.to_owned()).unwrap()
    }

    /// Runs the approval callback on a blocking thread, as the harness does.
    fn ask_permission(bridge: &Bridge, tool: &'static str) -> tokio::task::JoinHandle<Decision> {
        let cb = bridge.can_use_tool();
        tokio::task::spawn_blocking(move || cb(tool, &raw(r#"{"cmd":"ls"}"#), &Context::default()))
    }

    async fn next_permission(rx: &mut mpsc::UnboundedReceiver<BridgeEvent>) -> PermissionRequest {
        match rx.recv().await {
            Some(BridgeEvent::Permission(p)) => p,
            _ => panic!("expected a permission request"),
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn permission_replies_map_to_decisions() {
        let bridge = Bridge::new();
        let mut rx = bridge.take_events().unwrap();
        assert!(bridge.take_events().is_none());

        let call = ask_permission(&bridge, "Bash");
        let req = next_permission(&mut rx).await;
        assert_eq!(
            (req.tool.as_str(), req.input.as_str()),
            ("Bash", r#"{"cmd":"ls"}"#)
        );
        req.reply.send(PermissionReply::AllowSession).unwrap();
        assert_eq!(call.await.unwrap().behavior, Behavior::Allow);
        let again = ask_permission(&bridge, "Bash").await.unwrap();
        assert_eq!(again.behavior, Behavior::Allow);
        assert!(matches!(
            rx.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));

        let call = ask_permission(&bridge, "Write");
        let req = next_permission(&mut rx).await;
        req.reply
            .send(PermissionReply::Deny("nope".into()))
            .unwrap();
        let d = call.await.unwrap();
        assert_eq!((d.behavior, d.message.as_str()), (Behavior::Deny, "nope"));

        let call = ask_permission(&bridge, "Write");
        let req = next_permission(&mut rx).await;
        req.reply
            .send(PermissionReply::Edit(r#"{"a":1}"#.into()))
            .unwrap();
        let d = call.await.unwrap();
        assert_eq!(d.behavior, Behavior::Allow);
        assert_eq!(
            d.updated_input.as_deref().map(RawValue::get),
            Some(r#"{"a":1}"#)
        );

        let call = ask_permission(&bridge, "Write");
        drop(next_permission(&mut rx).await);
        let d = call.await.unwrap();
        assert_eq!(
            (d.behavior, d.message.as_str()),
            (Behavior::Deny, "approval cancelled")
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn ask_user_returns_the_answer_or_empty() {
        let bridge = Bridge::new();
        let mut rx = bridge.take_events().unwrap();
        let ask = bridge.ask_user();
        let question = Question {
            question: "Which?".into(),
            options: vec![QuestionOption {
                label: "A".into(),
                description: String::new(),
            }],
            ..Question::default()
        };

        let pending = tokio::spawn(ask(&Ctx::background(), question.clone()));
        let Some(BridgeEvent::Ask(req)) = rx.recv().await else {
            panic!("expected a question");
        };
        assert_eq!(req.question, question);
        let answer = Answer {
            selected: vec!["A".into()],
        };
        req.reply.send(answer.clone()).unwrap();
        assert_eq!(pending.await.unwrap(), answer);

        let pending = tokio::spawn(ask(&Ctx::background(), question));
        drop(rx.recv().await);
        assert_eq!(pending.await.unwrap(), Answer::default());
    }
}
