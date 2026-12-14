//! The `SendMessage` tool: steers a running agent through its inbox, or resumes an idle one.

use std::sync::{Arc, Weak};

use noruma_llm::context::Ctx;
use noruma_permission::Decision;
use noruma_tool::input::{decode, decode_lenient};
use noruma_tool::schema::{Value, any_strings, map, prop, s};
use noruma_tool::tool::{BoolFn, Spec, Tool, ToolContext, ToolResult, always, build, run_fn};
use serde::Deserialize;
use serde_json::value::RawValue;

use super::registry::{AgentStatus, Resume};
use super::run::{Drive, drive, register_background, resume_log};
use super::runtime::{AgentTree, RUNTIME_CLOSED, Subagents};

#[derive(Deserialize, Default)]
#[serde(default)]
struct SendIn {
    to: String,
    message: String,
    run_in_background: bool,
}

/// The `SendMessage` tool for the session behind `sa`.
#[must_use]
pub fn send_message_tool(sa: Arc<Subagents>) -> Tool {
    let mut props = vec![
        (
            "to",
            prop("string", "Agent id, or `main` for the top-level agent."),
        ),
        ("message", prop("string", "The message.")),
    ];
    if sa.background {
        props.push((
            "run_in_background",
            prop(
                "boolean",
                "When resuming an idle agent, return at once; it reports with a notification.",
            ),
        ));
    }
    build(Spec {
        name: "SendMessage".into(),
        description: "Sends a message to another agent: delivered at a running agent's next turn boundary, or resumes an idle agent with it as a new prompt.".into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            ("properties", Value::Object(map(props))),
            ("required", any_strings(&["to", "message"])),
        ])),
        read_only: Some(read_only(Weak::clone(&sa.tree))),
        concurrent: always(),
        permissions: Some(Arc::new(|_: &Ctx, _: &RawValue, _: &_| Decision::allow())),
        run: run_fn(move |ctx, input, tc| Box::pin(run_send(Arc::clone(&sa), ctx, input, tc))),
        raw_input: false,
    })
}

/// Delivering to `main` or a running agent is read-only; resuming an idle agent is not.
fn read_only(tree: Weak<AgentTree>) -> BoolFn {
    Arc::new(move |input: &RawValue| {
        let r#in: SendIn = decode_lenient(input);
        let to = r#in.to.trim();
        to.eq_ignore_ascii_case("main")
            || tree
                .upgrade()
                .is_some_and(|t| t.registry.status(to) == Some(AgentStatus::Running))
    })
}

async fn run_send(
    sa: Arc<Subagents>,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> noruma_tool::Result<ToolResult> {
    let Some(tree) = sa.tree() else {
        return Ok(ToolResult::error(RUNTIME_CLOSED));
    };
    let r#in: SendIn = match decode(input) {
        Ok(v) => v,
        Err(e) => return Ok(ToolResult::error(format!("Error: invalid input: {e}"))),
    };
    let to = r#in.to.trim();
    if to.is_empty() || r#in.message.trim().is_empty() {
        return Ok(ToolResult::error("Error: `to` and `message` are required"));
    }
    if to.eq_ignore_ascii_case(&sa.owner) {
        return Ok(ToolResult::error("Error: cannot message yourself"));
    }
    let wrapped = format!(
        "<message from=\"{}\">\n{}\n</message>",
        sa.owner, r#in.message
    );
    if to.eq_ignore_ascii_case("main") {
        tree.root_inbox().push(wrapped);
        return Ok(ToolResult::text("Delivered to main."));
    }
    let tasks = tc.and_then(|tc| tc.tasks.clone());
    if r#in.run_in_background && !(sa.background && tasks.is_some()) {
        return Ok(ToolResult::error(
            "Error: run_in_background requires background tasks (disabled for this session)",
        ));
    }
    let (session, info, slot) = match tree.registry.begin_resume(to) {
        Err(e) => return Ok(ToolResult::error(format!("Error: {e}"))),
        Ok(Resume::Running(inbox)) => {
            inbox.push(wrapped);
            return Ok(ToolResult::text(format!(
                "Delivered to {to} (running); it sees the message at its next turn boundary."
            )));
        }
        Ok(Resume::Session {
            session,
            info,
            slot,
            ..
        }) => (session, info, slot),
    };
    if r#in.run_in_background
        && let Some(tasks) = &tasks
    {
        let registered = register_background(
            tasks,
            &tree,
            ctx,
            &info.id,
            format!("agent {}: resume", info.agent),
            "SendMessage resume".into(),
        );
        let (cctx, ext) = match registered {
            Ok(r) => r,
            Err(e) => {
                tree.registry.restore(&info.id, session);
                return Ok(ToolResult::error(format!(
                    "Error: could not resume {} in background: {e}",
                    info.id
                )));
            }
        };
        let d = Drive {
            id: info.id.clone(),
            agent: info.agent.clone(),
            session,
            log: resume_log(info.output_path.as_deref(), &wrapped),
            input: wrapped,
            slot,
            worktree: None,
            emit: None,
            ext: Some(ext),
        };
        let tree2 = Arc::clone(&tree);
        tokio::spawn(async move {
            drive_resume(&sa, &tree2, &cctx, d).await;
        });
        return Ok(ToolResult::text(format!(
            "Resumed {} in background; it reports with a <task-notification>.",
            info.id
        )));
    }
    let d = Drive {
        id: info.id.clone(),
        agent: info.agent.clone(),
        session,
        log: resume_log(info.output_path.as_deref(), &wrapped),
        input: wrapped,
        slot,
        worktree: None,
        emit: tc.and_then(|tc| tc.emit.clone()),
        ext: None,
    };
    let (fctx, cancel) = ctx.with_cancel();
    tree.registry.set_cancel(&info.id, cancel);
    let report = drive_resume(&sa, &tree, &fctx, d).await;
    let body = report.render(tree.opts.max_result_chars());
    Ok(if report.status == AgentStatus::Failed {
        ToolResult::error(body)
    } else {
        ToolResult::text(body)
    })
}

async fn drive_resume(
    sa: &Subagents,
    tree: &AgentTree,
    ctx: &Ctx,
    d: Drive,
) -> super::run::AgentReport {
    let _permit = tokio::select! {p=sa.permits.acquire()=>p.ok(),()=ctx.done()=>None,};
    drive(tree, ctx, d).await
}
#[cfg(test)]
mod tests {
    use noruma_harness::Inbox;
    use noruma_llm::context::BoxFuture;
    use noruma_permission::PermissionMode;

    use crate::error::{Result, SubagentError};

    use super::super::definition::Spawns;
    use super::super::options::SubagentOptions;
    use super::super::registry::AgentInfo;
    use super::super::runtime::{
        ChildFactory, ChildOutcome, ChildSession, ChildSpec, ToolObserver,
    };
    use super::*;

    struct Refuse;

    impl ChildFactory for Refuse {
        fn create<'a>(
            &'a self,
            _: &'a Ctx,
            _: ChildSpec,
        ) -> BoxFuture<'a, Result<Box<dyn ChildSession>>> {
            Box::pin(async { Err(SubagentError::message("refused")) })
        }
    }

    struct Idle;

    impl ChildSession for Idle {
        fn run<'a>(
            &'a mut self,
            _: &'a Ctx,
            _: String,
            _: ToolObserver,
        ) -> BoxFuture<'a, ChildOutcome> {
            Box::pin(async { ChildOutcome::default() })
        }

        fn close(&mut self) {}
    }

    fn setup(owner: &str, background: bool) -> (Arc<AgentTree>, Tool) {
        let (tree, _) = AgentTree::new(
            SubagentOptions::default(),
            Vec::new(),
            std::path::Path::new(""),
            "s",
        );
        let sa = Subagents::new(
            &tree,
            Arc::new(Refuse),
            1,
            owner,
            Spawns::None,
            Arc::new(|| PermissionMode::Default),
            background,
        );
        (tree, send_message_tool(sa))
    }

    fn raw(s: &str) -> Box<RawValue> {
        RawValue::from_string(s.to_owned()).expect("valid JSON")
    }

    async fn send(tool: &Tool, input: &str) -> ToolResult {
        tool.call(&Ctx::background(), &raw(input), None)
            .await
            .expect("tool call")
    }

    /// Registers running agent `w`, returning its inbox.
    fn running(tree: &AgentTree) -> Arc<Inbox> {
        let inbox = Inbox::new();
        tree.registry().reserve(
            Some("w"),
            AgentInfo::new("scout", "main", 1),
            Arc::clone(&inbox),
            None,
        );
        inbox
    }

    fn has_bg_prop(tool: &Tool) -> bool {
        tool.input_schema().expect("schema")["properties"]
            .as_object()
            .expect("properties")
            .contains_key("run_in_background")
    }

    #[test]
    fn schema_hides_run_in_background_without_background_tasks() {
        assert!(!has_bg_prop(&setup("main", false).1));
        assert!(has_bg_prop(&setup("main", true).1));
    }

    #[tokio::test]
    async fn rejects_bad_inputs() {
        let (_tree, tool) = setup("main", false);
        for input in [
            "{}",
            r#"{"to":"main","message":"  "}"#,
            r#"{"to":" ","message":"m"}"#,
        ] {
            let r = send(&tool, input).await;
            assert!(r.is_error);
            assert_eq!(r.flatten(), "Error: `to` and `message` are required");
        }
        let r = send(&tool, r#"{"to":5}"#).await;
        assert!(
            r.is_error && r.flatten().starts_with("Error: invalid input:"),
            "{r:?}"
        );
        let r = send(&tool, r#"{"to":"MAIN","message":"hi"}"#).await;
        assert!(r.is_error);
        assert_eq!(r.flatten(), "Error: cannot message yourself");
    }

    #[tokio::test]
    async fn message_to_main_wraps_and_pushes_to_root_inbox() {
        let (tree, tool) = setup("scout-1", false);
        let r = send(&tool, r#"{"to":"Main","message":"hi"}"#).await;
        assert!(!r.is_error);
        assert_eq!(r.flatten(), "Delivered to main.");
        assert_eq!(
            tree.root_inbox().drain(),
            ["<message from=\"scout-1\">\nhi\n</message>"]
        );
    }

    #[tokio::test]
    async fn message_to_running_agent_lands_in_its_inbox() {
        let (tree, tool) = setup("main", false);
        let inbox = running(&tree);
        let r = send(&tool, r#"{"to":" w ","message":"steer"}"#).await;
        assert!(!r.is_error);
        assert_eq!(
            r.flatten(),
            "Delivered to w (running); it sees the message at its next turn boundary."
        );
        assert_eq!(
            inbox.drain(),
            ["<message from=\"main\">\nsteer\n</message>"]
        );
    }

    #[tokio::test]
    async fn unknown_agent_error_lists_known() {
        let (tree, tool) = setup("main", false);
        let r = send(&tool, r#"{"to":"ghost","message":"m"}"#).await;
        assert!(r.is_error);
        assert_eq!(r.flatten(), "Error: unknown agent \"ghost\"; known: (none)");
        running(&tree);
        let r = send(&tool, r#"{"to":"ghost","message":"m"}"#).await;
        assert_eq!(r.flatten(), "Error: unknown agent \"ghost\"; known: w");
    }

    #[tokio::test]
    async fn non_resumable_statuses() {
        for status in [AgentStatus::Failed, AgentStatus::Done] {
            let (tree, tool) = setup("main", false);
            running(&tree);
            tree.registry()
                .finish("w", status, &ChildOutcome::default(), None);
            let r = send(&tool, r#"{"to":"w","message":"m"}"#).await;
            assert!(r.is_error);
            assert_eq!(
                r.flatten(),
                format!("Error: agent \"w\" is {status} and cannot be resumed")
            );
        }
    }

    #[tokio::test]
    async fn run_in_background_requires_background_tasks() {
        let (_tree, tool) = setup("main", false);
        let r = send(
            &tool,
            r#"{"to":"ghost","message":"m","run_in_background":true}"#,
        )
        .await;
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            "Error: run_in_background requires background tasks (disabled for this session)"
        );
    }

    #[test]
    fn read_only_predicate() {
        let (tree, tool) = setup("scout-1", false);
        running(&tree);
        tree.registry().reserve(
            Some("i"),
            AgentInfo::new("scout", "main", 1),
            Inbox::new(),
            None,
        );
        tree.registry().finish(
            "i",
            AgentStatus::Idle,
            &ChildOutcome::default(),
            Some(Box::new(Idle)),
        );
        let ro = |to: &str| tool.is_read_only(&raw(&format!(r#"{{"to":"{to}","message":"m"}}"#)));
        assert!(ro("main") && ro("MAIN"));
        assert!(ro("w"));
        assert!(!ro("i"));
        assert!(!ro("ghost"));
        assert!(!tool.is_read_only(&raw("[1]")));
        drop(tree);
        assert!(!ro("w"));
        assert!(ro("main"));
    }

    #[tokio::test]
    async fn closed_runtime_error() {
        let (tree, tool) = setup("main", false);
        drop(tree);
        let r = send(&tool, r#"{"to":"main","message":"m"}"#).await;
        assert!(r.is_error);
        assert_eq!(r.flatten(), RUNTIME_CLOSED);
    }
}
