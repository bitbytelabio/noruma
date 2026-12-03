//! Every model-facing string of the subagent runtime.

use std::fmt::Write as _;
use std::path::Path;

use noruma_tool::schema::Schema;

use super::definition::AgentDefinition;
use super::runtime::{AgentTree, Subagents};

pub(crate) const AGENT_DESCRIPTION: &str = "Delegates self-contained sub-tasks to subagents. Each runs with its own context and tools and returns only its final result. Put independent tasks in one call to run them in parallel.";

pub(crate) const MISSING_SUBMIT_WARNING: &str =
    "SYSTEM WARNING: Subagent exited without calling SubmitResult after 3 reminders.";

pub(crate) const SCHEMA_OVERRIDE_WARNING: &str = "SYSTEM WARNING: Subagent exhausted its schema-retry budget; the result was accepted despite failing the output schema.";

/// Re-prompt for a child that ended without calling `SubmitResult` (reminder `n` of 3).
pub(crate) fn submit_reminder(n: u32) -> String {
    format!(
        "<system-reminder>\nYou ended your turn without calling SubmitResult (reminder {n} of 3). If the work is complete, call SubmitResult with your result in `data`; if blocked, call it with `error`; otherwise continue working.\n</system-reminder>"
    )
}

/// The `Agent` tool's prompt: inputs and the agents this session may spawn.
pub(crate) fn agent_prompt(sa: &Subagents, tree: &AgentTree) -> String {
    let mut p =
        String::from("# Inputs\n- `tasks[]`: one item per agent; items run concurrently.\n");
    let default = tree.default_agent().unwrap_or("none");
    let _ = writeln!(
        p,
        "  - `agent`: most specific agent below; omit only for the default (`{default}`)."
    );
    p.push_str("  - `task`: self-contained assignment: target files and non-goals, the change, the observable acceptance result. Children start blank: they see only `context` and `task`.\n");
    p.push_str("  - `name`: id to address the agent later (SendMessage, TaskOutput); auto-generated if omitted.\n");
    let models = model_names(tree);
    if !models.is_empty() {
        let _ = writeln!(
            p,
            "  - `model`: one of {}; omit for the agent's configured model.",
            models.join(", ")
        );
    }
    p.push_str("  - `effort`: `lo` | `med` | `hi`; omit for the agent's default.\n");
    if let Some(iso) = &tree.opts.isolation {
        let fate = if iso.apply {
            "applied to your working tree"
        } else {
            "saved as a patch file"
        };
        let _ = writeln!(
            p,
            "  - `isolated`: run in a private git worktree; on success its changes are {fate}."
        );
    }
    p.push_str("  - `output_schema`: JSON Schema the agent must return through SubmitResult; omit for a free-text result.\n");
    p.push_str("- `context`: shared background for every task (goal, contracts, constraints); never repeat it per task.\n");
    if sa.background {
        p.push_str("- `run_in_background`: return at once; each agent reports with a <task-notification>. Wait blocks, TaskOutput reads, TaskStop cancels, SendMessage steers.\n");
    }
    p.push_str(
        "\nGive each task its own files; one agent owns each shared edit.\n\n# Available agents\n",
    );
    for d in tree.definitions() {
        if !sa.spawns.allows(&d.name) {
            continue;
        }
        let ro = if d.is_read_only() { " (read-only)" } else { "" };
        let _ = writeln!(p, "- `{}`{ro}: {}", d.name, d.description);
    }
    p.trim_end().to_owned()
}

/// Sorted names of `SubagentOptions.models`.
pub(crate) fn model_names(tree: &AgentTree) -> Vec<String> {
    let mut names: Vec<String> = tree.opts.models.keys().cloned().collect();
    names.sort();
    names
}

/// Inputs of [`child_system_prompt`].
pub(crate) struct ChildPrompt<'a> {
    pub def: &'a AgentDefinition,
    pub context: &'a str,
    pub id: &'a str,
    pub owner: &'a str,
    pub worktree: Option<&'a Path>,
    pub schema: Option<&'a Schema>,
}

/// System prompt segments of a child: the host preamble, then role, context, coop and
/// completion sections.
pub(crate) fn child_system_prompt(tree: &AgentTree, c: &ChildPrompt<'_>) -> Vec<String> {
    let mut out = tree.opts.child_system_prompt.clone();
    let mut p = format!("⁂ Role\n{}\n\n", c.def.system_prompt);
    if !c.context.trim().is_empty() {
        let _ = write!(p, "⁂ Context\n{}\n\n", c.context.trim());
    }
    let owner = c.owner;
    let _ = writeln!(
        p,
        "⁂ Coop\nYou are subagent `{}`, working on a piece of work assigned by `{owner}`.",
        c.id
    );
    if let Some(wt) = c.worktree {
        let _ = writeln!(
            p,
            "You work in an isolated git worktree at `{}`. NEVER modify files outside it.",
            wt.display()
        );
    }
    let _ = write!(
        p,
        "SendMessage reaches `{owner}` or another agent by id. Use it only for a question that blocks you or a blocker/decision report, never for progress. Your final result reaches `{owner}` automatically.\n\n⁂ Completion\n"
    );
    match c.schema {
        Some(schema) => {
            let pretty = serde_json::to_string_pretty(schema).unwrap_or_default();
            let _ = write!(
                p,
                "Call SubmitResult once with your final result in `data`; it MUST match this JSON Schema, and NEVER goes in plain text:\n```json\n{pretty}\n```\nIf truly blocked, call SubmitResult with `error` describing what you tried and the exact blocker."
            );
        }
        None => {
            let _ = write!(
                p,
                "Your final message is your result; it reaches `{owner}` verbatim. While work remains, continue with another tool call; NEVER end on a plan, a promise of further work, or a question. If truly blocked, your final message describes what you tried and the exact blocker."
            );
        }
    }
    out.push(p);
    out
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use futures::StreamExt as _;
    use futures::future::BoxFuture;
    use noruma_llm::Provider;
    use noruma_llm::context::{BoxStream, Ctx, Error, errorf};
    use noruma_llm::provider::Completion;
    use noruma_llm::types::{CompletionRequest, StreamEvent};

    use super::super::definition::Spawns;
    use super::super::options::{IsolationOptions, SubagentOptions};
    use super::super::runtime::{ChildFactory, ChildSession, ChildSpec};
    use super::*;

    struct Refuse;

    impl ChildFactory for Refuse {
        fn create<'a>(
            &'a self,
            _: &'a Ctx,
            _: ChildSpec,
        ) -> BoxFuture<'a, Result<Box<dyn ChildSession>, String>> {
            Box::pin(async { Err("refused".to_owned()) })
        }
    }

    struct NoModel;

    impl Provider for NoModel {
        fn stream(&self, _: &Ctx, _: CompletionRequest) -> BoxStream<StreamEvent> {
            futures::stream::empty().boxed()
        }

        fn complete<'a>(
            &'a self,
            _: &'a Ctx,
            _: CompletionRequest,
        ) -> BoxFuture<'a, Result<Completion, Error>> {
            Box::pin(async { Err(errorf("unused")) })
        }
    }

    fn def(name: &str, tools: &[&str]) -> AgentDefinition {
        AgentDefinition {
            name: name.into(),
            description: format!("{name} desc"),
            system_prompt: format!("{name} role"),
            tools: tools.iter().map(|t| (*t).to_owned()).collect(),
            ..AgentDefinition::default()
        }
    }

    fn setup(opts: SubagentOptions, spawns: Spawns, background: bool) -> String {
        let (tree, _) = AgentTree::new(
            SubagentOptions {
                agents: vec![def("scout", &["Read"]), def("doer", &[])],
                ..opts
            },
            Path::new(""),
            "s",
        );
        let sa = Subagents::new(
            &tree,
            Arc::new(Refuse),
            0,
            "main",
            spawns,
            Arc::new(|| "default".to_owned()),
            background,
        );
        agent_prompt(&sa, &tree)
    }

    #[test]
    fn agent_prompt_lists_only_spawnable_agents_and_flags_read_only() {
        let p = setup(
            SubagentOptions::default(),
            Spawns::Only(vec!["scout".into()]),
            false,
        );
        assert!(p.contains("- `scout` (read-only): scout desc"), "{p}");
        assert!(!p.contains("`doer`"), "{p}");
        assert!(p.contains("omit only for the default (`none`)"), "{p}");

        let p = setup(SubagentOptions::default(), Spawns::All, false);
        assert!(p.contains("- `doer`: doer desc"), "{p}");
    }

    #[test]
    fn agent_prompt_conditional_sections() {
        let p = setup(SubagentOptions::default(), Spawns::All, false);
        assert!(!p.contains("run_in_background"), "{p}");
        assert!(!p.contains("`isolated`"), "{p}");
        assert!(!p.contains("`model`"), "{p}");

        let p = setup(SubagentOptions::default(), Spawns::All, true);
        assert!(p.contains("- `run_in_background`:"), "{p}");

        let iso = |apply| SubagentOptions {
            isolation: Some(IsolationOptions {
                apply,
                ..IsolationOptions::default()
            }),
            ..SubagentOptions::default()
        };
        assert!(setup(iso(false), Spawns::All, false).contains("saved as a patch file"));
        assert!(setup(iso(true), Spawns::All, false).contains("applied to your working tree"));

        let mut models: HashMap<String, Arc<dyn Provider>> = HashMap::new();
        models.insert("b".into(), Arc::new(NoModel));
        models.insert("a".into(), Arc::new(NoModel));
        let p = setup(
            SubagentOptions {
                models,
                ..SubagentOptions::default()
            },
            Spawns::All,
            false,
        );
        assert!(p.contains("- `model`: one of a, b;"), "{p}");
    }

    #[test]
    fn child_system_prompt_sections() {
        let (tree, _) = AgentTree::new(
            SubagentOptions {
                child_system_prompt: vec!["pre1".into(), "pre2".into()],
                ..SubagentOptions::default()
            },
            Path::new(""),
            "s",
        );
        let d = def("scout", &[]);
        let base = ChildPrompt {
            def: &d,
            context: "  ",
            id: "scout-1",
            owner: "main",
            worktree: None,
            schema: None,
        };
        let out = child_system_prompt(&tree, &base);
        assert_eq!(out.len(), 3);
        assert_eq!(out[..2], ["pre1", "pre2"]);
        let last = &out[2];
        assert!(last.starts_with("⁂ Role\nscout role\n\n⁂ Coop\n"), "{last}");
        assert!(!last.contains("⁂ Context"));
        assert!(!last.contains("worktree"));
        assert!(last.contains("Your final message is your result"));
        assert!(last.contains("You are subagent `scout-1`"));

        let schema: Schema = serde_json::from_str(r#"{"type":"object"}"#).unwrap();
        let wt = Path::new("/wt");
        let out = child_system_prompt(
            &tree,
            &ChildPrompt {
                context: "  ctx  ",
                worktree: Some(wt),
                schema: Some(&schema),
                ..base
            },
        );
        let last = &out[2];
        assert!(last.contains("⁂ Context\nctx\n\n⁂ Coop"), "{last}");
        assert!(last.contains("isolated git worktree at `/wt`"), "{last}");
        assert!(last.contains("```json\n"), "{last}");
        assert!(last.contains("SubmitResult"), "{last}");
        assert!(!last.contains("Your final message is your result"));
    }
}
