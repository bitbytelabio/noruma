//! The `SendMessage` tool: steers a running agent through its inbox, or resumes an idle one.

use std::sync::{Arc, Weak};

use noruma_llm::context::{Ctx, Error};
use noruma_permission::pipeline as permission;
use noruma_tool::schema::{Value, any_strings, map, prop, s};
use noruma_tool::tool::{
    BoolFn, Spec, Tool, ToolContext, ToolResult, always, build, errorf, run_fn, text,
};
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
pub fn new_send_message_tool(sa: Arc<Subagents>) -> Tool {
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
        read_only: read_only(Weak::clone(&sa.tree)),
        concurrent: always(),
        permissions: Some(Arc::new(|_: &Ctx, _: &RawValue, _: &_| {
            permission::allowed()
        })),
        run: run_fn(move |ctx, input, tc| Box::pin(run_send(Arc::clone(&sa), ctx, input, tc))),
        raw_input: false,
    })
}

/// Delivering to `main` or a running agent is read-only; resuming an idle agent is not.
fn read_only(tree: Weak<AgentTree>) -> Option<BoolFn> {
    Some(Arc::new(move |input: &RawValue| {
        let r#in: SendIn = serde_json::from_str(input.get()).unwrap_or_default();
        let to = r#in.to.trim();
        to.eq_ignore_ascii_case("main")
            || tree
                .upgrade()
                .is_some_and(|t| t.registry.status(to) == Some(AgentStatus::Running))
    }))
}

async fn run_send(
    sa: Arc<Subagents>,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult, Error> {
    let Some(tree) = sa.tree() else {
        return Ok(errorf(RUNTIME_CLOSED));
    };
    let r#in: SendIn = match serde_json::from_str(input.get()) {
        Ok(v) => v,
        Err(e) => return Ok(errorf(format!("Error: invalid input: {e}"))),
    };
    let to = r#in.to.trim();
    if to.is_empty() || r#in.message.trim().is_empty() {
        return Ok(errorf("Error: `to` and `message` are required"));
    }
    if to.eq_ignore_ascii_case(&sa.owner) {
        return Ok(errorf("Error: cannot message yourself"));
    }
    let wrapped = format!(
        "<message from=\"{}\">\n{}\n</message>",
        sa.owner, r#in.message
    );
    if to.eq_ignore_ascii_case("main") {
        tree.root_inbox().push(wrapped);
        return Ok(text("Delivered to main."));
    }
    let tasks = tc.and_then(|tc| tc.tasks.clone());
    if r#in.run_in_background && !(sa.background && tasks.is_some()) {
        return Ok(errorf(
            "Error: run_in_background requires background tasks (disabled for this session)",
        ));
    }
    let (session, info, slot) = match tree.registry.begin_resume(to) {
        Err(msg) => return Ok(errorf(format!("Error: {msg}"))),
        Ok(Resume::Running(inbox)) => {
            inbox.push(wrapped);
            return Ok(text(format!(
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
            &info.id,
            format!("agent {}: resume", info.agent),
            "SendMessage resume".into(),
        );
        let (cctx, ext) = match registered {
            Ok(r) => r,
            Err(e) => {
                tree.registry.restore(&info.id, session);
                return Ok(errorf(format!(
                    "Error: could not resume {} in background: {e}",
                    info.id
                )));
            }
        };
        let d = Drive {
            id: info.id.clone(),
            agent: info.agent.clone(),
            session,
            log: resume_log(&info.output_path, &wrapped),
            input: wrapped,
            slot,
            worktree: None,
            emit: None,
            ext: Some(ext),
        };
        let tree2 = Arc::clone(&tree);
        tokio::spawn(async move {
            drive(&tree2, &cctx, d).await;
        });
        return Ok(text(format!(
            "Resumed {} in background; it reports with a <task-notification>.",
            info.id
        )));
    }
    let d = Drive {
        id: info.id.clone(),
        agent: info.agent.clone(),
        session,
        log: resume_log(&info.output_path, &wrapped),
        input: wrapped,
        slot,
        worktree: None,
        emit: tc.and_then(|tc| tc.emit.clone()),
        ext: None,
    };
    let (fctx, cancel) = ctx.with_cancel();
    tree.registry.set_cancel(&info.id, cancel);
    let permit = tokio::select! {
        p = sa.permits.acquire() => p.ok(),
        () = ctx.done() => None,
    };
    let report = drive(&tree, &fctx, d).await;
    drop(permit);
    let body = report.render(tree.opts.max_result_chars());
    Ok(if report.status == AgentStatus::Failed {
        errorf(body)
    } else {
        text(body)
    })
}
