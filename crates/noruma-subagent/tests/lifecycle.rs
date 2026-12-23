//! What a child leaves behind when two sessions share a directory, when a message meets its
//! stop, and when it crashes.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use noruma_harness::{Inbox, TerminalReason};
use noruma_llm::context::{BoxFuture, Ctx};
use noruma_permission::PermissionMode;
use noruma_subagent::{
    AgentDefinition, AgentStatus, AgentTree, ChildFactory, ChildOutcome, ChildSession, ChildSpec,
    Result, Resume, Spawns, SubagentOptions, Subagents, ToolObserver, agent_tool,
};
use noruma_tool::tool::ToolResult;
use serde_json::value::RawValue;

type RunFn = Arc<dyn Fn(&str, &Inbox) -> String + Send + Sync>;

/// A child whose every run answers with what the function returns.
struct Child {
    run: RunFn,
    inbox: Arc<Inbox>,
}

impl ChildSession for Child {
    fn run<'a>(
        &'a mut self,
        _: &'a Ctx,
        input: String,
        _: ToolObserver,
    ) -> BoxFuture<'a, ChildOutcome> {
        Box::pin(async move {
            ChildOutcome {
                text: (self.run)(&input, &self.inbox),
                reason: TerminalReason::Completed,
                turns: 1,
                ..ChildOutcome::default()
            }
        })
    }
    fn close(&mut self) {}
}

struct Factory(RunFn);

impl ChildFactory for Factory {
    fn create<'a>(
        &'a self,
        _: &'a Ctx,
        spec: ChildSpec,
    ) -> BoxFuture<'a, Result<Box<dyn ChildSession>>> {
        let child = Child {
            run: Arc::clone(&self.0),
            inbox: spec.inbox,
        };
        Box::pin(async move { Ok(Box::new(child) as Box<dyn ChildSession>) })
    }
}

fn scratch() -> PathBuf {
    std::env::temp_dir().join(format!("noruma-lifecycle-{}", uuid::Uuid::new_v4()))
}

fn tree(dir: &Path) -> Arc<AgentTree> {
    let opts = SubagentOptions {
        agents: vec![AgentDefinition {
            name: "scout".into(),
            description: "d".into(),
            ..AgentDefinition::default()
        }],
        artifacts_dir: Some(dir.to_owned()),
        ..SubagentOptions::default()
    };
    AgentTree::new(opts, Vec::new(), Path::new(""), "s").0
}

async fn spawn(tree: &Arc<AgentTree>, run: RunFn) -> ToolResult {
    let sa = Subagents::new(
        tree,
        Arc::new(Factory(run)),
        0,
        "main",
        Spawns::All,
        Arc::new(|| PermissionMode::BypassPermissions),
        false,
    );
    let input = RawValue::from_string(r#"{"tasks":[{"agent":"scout","task":"look"}]}"#.into())
        .expect("valid JSON");
    agent_tool(sa)
        .call(&Ctx::background(), &input, None)
        .await
        .expect("tool result")
}

/// Every session numbers its agents from one, and sessions of one task share a directory.
#[tokio::test]
async fn sessions_on_one_directory_keep_their_outputs() {
    let dir = scratch();
    let mut paths = Vec::new();
    for word in ["alpha", "beta"] {
        let t = tree(&dir);
        let res = spawn(&t, Arc::new(move |_, _| format!("found {word}"))).await;
        assert!(res.flatten().contains(word), "{res:?}");
        let path = t.list()[0].output_path.clone().expect("output file");
        paths.push((path, word));
    }
    for (path, word) in &paths {
        let body = std::fs::read_to_string(path).expect("output file");
        assert!(body.contains(&format!("found {word}")), "{path:?}: {body}");
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// The sender was told that the message is delivered.
#[tokio::test]
async fn a_message_that_meets_the_stop_is_answered() {
    let dir = scratch();
    let t = tree(&dir);
    let run: RunFn = Arc::new(|input, inbox| {
        if input == "look" {
            inbox.push("also check /admin".into());
            return "found /login".into();
        }
        format!("answer to: {input}")
    });
    let res = spawn(&t, run).await.flatten();
    assert!(res.contains("answer to: also check /admin"), "{res}");
    assert!(res.contains("found /login"), "{res}");
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn a_crashed_child_does_not_stay_running() {
    let dir = scratch();
    let t = tree(&dir);
    let t2 = Arc::clone(&t);
    let crash = tokio::spawn(async move { spawn(&t2, Arc::new(|_, _| panic!("child"))).await });
    assert!(crash.await.is_err());
    let info = &t.list()[0];
    assert_eq!(info.status, AgentStatus::Failed);
    assert!(!matches!(
        t.registry().begin_resume(&info.id),
        Ok(Resume::Running(_))
    ));
    let _ = std::fs::remove_dir_all(dir);
}
