//! The `Agent` tool: validates a batch of tasks, then runs them in the foreground (concurrently)
//! or in the background.

use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, Weak};

use futures::future::{Either, join_all};
use noruma_harness::Inbox;
use noruma_llm::context::Ctx;
use noruma_llm::types::Usage;
use noruma_permission::{Decision, PermissionMode};
use noruma_tool::input::decode;
use noruma_tool::schema::{Schema, Value, any_strings, map, prop, s};
use noruma_tool::tool::{BoolFn, Spec, Tool, ToolContext, ToolResult, always, build, run_fn};
use serde::Deserialize;
use serde_json::value::RawValue;

use super::definition::AgentDefinition;
use super::prompts::{AGENT_DESCRIPTION, agent_prompt};
use super::registry::{AgentInfo, AgentStatus};
use super::run::{AgentReport, Launch, claim_output, register_background, run_one};
use super::runtime::{AgentTree, ChildOutcome, RUNTIME_CLOSED, Subagents};

#[derive(Deserialize, Default)]
#[serde(default)]
struct AgentIn {
    context: String,
    tasks: Vec<TaskIn>,
    run_in_background: bool,
}

#[derive(Deserialize, Default, Clone)]
#[serde(default)]
struct TaskIn {
    agent: String,
    name: String,
    task: String,
    model: String,
    effort: String,
    isolated: bool,
    output_schema: Option<Value>,
}

/// The `Agent` tool for the session behind `sa`.
///
/// # Panics
///
/// Panics if the agent tree of `sa` was already dropped; sessions build their tools while
/// holding it.
#[must_use]
pub fn agent_tool(sa: Arc<Subagents>) -> Tool {
    let tree = sa
        .tree()
        .expect("the agent tree outlives the session building its tools");
    let prompt = agent_prompt(&sa, &tree);
    let schema = input_schema(&sa, &tree);
    let weak = Arc::downgrade(&tree);
    drop(tree);
    build(Spec {
        name: "Agent".into(),
        description: AGENT_DESCRIPTION.into(),
        prompt,
        schema: Some(schema),
        read_only: Some(read_only(weak)),
        concurrent: always(),
        permissions: Some(Arc::new(|_: &Ctx, _: &RawValue, _: &_| Decision::allow())),
        run: run_fn(move |ctx, input, tc| Box::pin(run_agent(Arc::clone(&sa), ctx, input, tc))),
        raw_input: false,
    })
}

fn input_schema(sa: &Subagents, tree: &AgentTree) -> Schema {
    let mut item = vec![
        (
            "agent",
            prop("string", "Agent name; omit for the default agent."),
        ),
        (
            "name",
            prop(
                "string",
                "Id to address the agent later; auto-generated if omitted.",
            ),
        ),
        ("task", prop("string", "Self-contained assignment.")),
    ];
    let models = tree.models();
    if !models.is_empty() {
        let names: Vec<&str> = models.iter().map(String::as_str).collect();
        item.push((
            "model",
            Value::Object(map([
                ("type", s("string")),
                ("enum", any_strings(&names)),
                ("description", s("Model override.")),
            ])),
        ));
    }
    item.push((
        "effort",
        Value::Object(map([
            ("type", s("string")),
            ("enum", any_strings(&["lo", "med", "hi"])),
            ("description", s("Reasoning effort override.")),
        ])),
    ));
    if tree.opts.isolation.is_some() {
        item.push((
            "isolated",
            prop("boolean", "Run in a private git worktree."),
        ));
    }
    item.push((
        "output_schema",
        prop(
            "object",
            "JSON Schema the agent must return through SubmitResult.",
        ),
    ));
    let item = map([
        ("type", s("object")),
        ("properties", Value::Object(map(item))),
        ("required", any_strings(&["task"])),
    ]);
    let mut props = vec![
        (
            "context",
            prop("string", "Shared background for every task."),
        ),
        (
            "tasks",
            Value::Object(map([
                ("type", s("array")),
                ("items", Value::Object(item)),
                (
                    "description",
                    s("One item per agent; items run concurrently."),
                ),
            ])),
        ),
    ];
    if sa.background {
        props.push((
            "run_in_background",
            prop(
                "boolean",
                "Return at once; agents report with notifications.",
            ),
        ));
    }
    map([
        ("type", s("object")),
        ("properties", Value::Object(map(props))),
        ("required", any_strings(&["tasks"])),
    ])
}

/// Read-only iff every task resolves to a read-only agent and none is isolated, so plan mode
/// can spawn read-only agents.
fn read_only(tree: Weak<AgentTree>) -> BoolFn {
    Arc::new(move |input: &RawValue| {
        let Some(tree) = tree.upgrade() else {
            return false;
        };
        let Ok(r#in) = decode::<AgentIn>(input) else {
            return false;
        };
        !r#in.tasks.is_empty()
            && r#in.tasks.iter().all(|t| {
                !t.isolated
                    && resolve_name(&tree, &t.agent)
                        .and_then(|n| tree.definition(&n))
                        .is_some_and(AgentDefinition::is_read_only)
            })
    })
}

fn resolve_name(tree: &AgentTree, agent: &str) -> Option<String> {
    let a = agent.trim().to_lowercase();
    if a.is_empty() {
        tree.default_agent().map(str::to_owned)
    } else {
        Some(a)
    }
}

fn valid_task_name(n: &str) -> bool {
    let mut cs = n.chars();
    n.chars().count() <= 32
        && cs.next().is_some_and(|c| c.is_ascii_alphabetic())
        && cs.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// A validated task.
struct Item {
    def: AgentDefinition,
    name: Option<String>,
    task: String,
    /// Selected model key (`None` = inherit the spawning session's model).
    model: Option<String>,
    effort: Option<String>,
    schema: Option<Schema>,
    isolated: bool,
    background: bool,
}

struct PreflightErrors(Vec<String>);

impl fmt::Display for PreflightErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, err) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str("\n")?;
            }
            write!(f, "Error: {err}")?;
        }
        Ok(())
    }
}

/// Validates every task before any starts; all problems are reported together.
fn preflight(
    sa: &Subagents,
    tree: &AgentTree,
    r#in: &AgentIn,
    has_tasks: bool,
) -> std::result::Result<Vec<Item>, PreflightErrors> {
    let mut errs = Vec::new();
    let available: Vec<&str> = tree
        .definitions()
        .iter()
        .filter(|d| sa.spawns.allows(&d.name))
        .map(|d| d.name.as_str())
        .collect();
    let available = if available.is_empty() {
        "(none)".to_owned()
    } else {
        available.join(", ")
    };
    let models = tree.models();
    let models_list = if models.is_empty() {
        "(none)".to_owned()
    } else {
        models.join(", ")
    };
    let plan = (sa.mode)() == PermissionMode::Plan;
    if r#in.tasks.is_empty() {
        errs.push("tasks must contain at least one item".to_owned());
    }
    if r#in.run_in_background && !(sa.background && has_tasks) {
        errs.push("run_in_background requires background tasks (disabled for this session)".into());
    }
    let mut names = HashSet::new();
    let mut items = Vec::new();
    for (i, t) in r#in.tasks.iter().enumerate() {
        if t.task.trim().is_empty() {
            errs.push(format!("tasks[{i}]: task is empty"));
        }
        let def = match resolve_name(tree, &t.agent) {
            None => {
                errs.push(format!(
                    "tasks[{i}]: agent is required; available: {available}"
                ));
                None
            }
            Some(a) => match tree.definition(&a) {
                None => {
                    errs.push(format!(
                        "tasks[{i}]: unknown agent {a:?}; available: {available}"
                    ));
                    None
                }
                Some(_) if !sa.spawns.allows(&a) => {
                    errs.push(format!("tasks[{i}]: this agent may not spawn {a:?}"));
                    None
                }
                Some(d) => Some(d.clone()),
            },
        };
        let name = t.name.trim();
        if !name.is_empty() {
            if !valid_task_name(name) {
                errs.push(format!(
                    "tasks[{i}]: name {name:?} must match [A-Za-z][A-Za-z0-9_-]{{0,31}}"
                ));
            } else if name.eq_ignore_ascii_case("main") || name.eq_ignore_ascii_case("all") {
                errs.push(format!("tasks[{i}]: name {name:?} is reserved"));
            } else if !names.insert(name.to_lowercase()) {
                errs.push(format!("tasks[{i}]: duplicate name {name:?}"));
            }
        }
        let model = t.model.trim();
        if !model.is_empty() && !models.iter().any(|m| m == model) {
            errs.push(format!(
                "tasks[{i}]: model {model:?} is not available; available: {models_list}"
            ));
        }
        let effort = t.effort.trim();
        if !matches!(effort, "" | "lo" | "med" | "hi") {
            errs.push(format!("tasks[{i}]: effort must be lo, med or hi"));
        }
        if t.isolated {
            if tree.opts.isolation.is_none() {
                errs.push(format!(
                    "tasks[{i}]: isolated requires SubagentOptions.isolation"
                ));
            } else if plan {
                errs.push(format!("tasks[{i}]: isolated is not allowed in plan mode"));
            }
        }
        let schema = match &t.output_schema {
            None | Some(Value::Null) => None,
            Some(Value::Object(m)) => Some(m.clone()),
            Some(_) => {
                errs.push(format!("tasks[{i}]: output_schema must be a JSON object"));
                None
            }
        };
        let Some(def) = def else {
            continue;
        };
        let model = if model.is_empty() {
            def.model.iter().find(|m| models.contains(m)).cloned()
        } else {
            Some(model.to_owned())
        };
        let eff = if effort.is_empty() {
            def.effort.as_deref().unwrap_or("")
        } else {
            effort
        };
        let effort = match eff {
            "lo" => Some("low".to_owned()),
            "med" => Some("medium".to_owned()),
            "hi" => Some("high".to_owned()),
            _ => None,
        };
        items.push(Item {
            schema: schema.or_else(|| def.output.clone()),
            background: r#in.run_in_background && !def.blocking,
            name: (!name.is_empty()).then(|| name.to_owned()),
            task: t.task.clone(),
            model,
            effort,
            isolated: t.isolated,
            def,
        });
    }
    if errs.is_empty() {
        Ok(items)
    } else {
        Err(PreflightErrors(errs))
    }
}

fn permission_mode(sa: &Subagents, def: &AgentDefinition) -> PermissionMode {
    if (sa.mode)() == PermissionMode::Plan {
        PermissionMode::Plan
    } else {
        def.permission_mode
            .unwrap_or(PermissionMode::BypassPermissions)
    }
}

fn first_line(s: &str) -> &str {
    s.trim().lines().next().unwrap_or_default()
}

fn head(s: &str, n: usize) -> String {
    let s = s.trim().replace('\n', " ");
    match s.char_indices().nth(n) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s,
    }
}

async fn run_agent(
    sa: Arc<Subagents>,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> noruma_tool::Result<ToolResult> {
    let Some(tree) = sa.tree() else {
        return Ok(ToolResult::error(RUNTIME_CLOSED));
    };
    let r#in: AgentIn = match decode(input) {
        Ok(v) => v,
        Err(e) => return Ok(ToolResult::error(format!("Error: invalid input: {e}"))),
    };
    let tasks = tc.and_then(|tc| tc.tasks.clone());
    let items = match preflight(&sa, &tree, &r#in, tasks.is_some()) {
        Ok(items) => items,
        Err(e) => return Ok(ToolResult::error(e.to_string())),
    };
    let working_dir = tc.and_then(|tc| tc.working_dir.clone());
    let emit = tc.and_then(|tc| tc.emit.clone());

    let mut started = Vec::new();
    let mut foreground = Vec::new();
    for item in items {
        let inbox = Inbox::new();
        let mut info = AgentInfo::new(&item.def.name, &sa.owner, sa.depth + 1);
        info.isolated = item.isolated;
        info.background = item.background;
        let (fctx, cancel) = ctx.with_cancel();
        let id = tree.registry.reserve_free(
            item.name.as_deref(),
            info,
            Arc::clone(&inbox),
            (!item.background).then_some(cancel),
            |id| claim_output(&tree, id),
        );
        let launch = Launch {
            id: id.clone(),
            permission_mode: permission_mode(&sa, &item.def),
            task: item.task,
            context: r#in.context.clone(),
            model: item.model,
            effort: item.effort,
            schema: item.schema,
            isolated: item.isolated,
            inbox,
            working_dir: working_dir.clone(),
            emit: None,
            ext: None,
            def: item.def,
        };
        if item.background {
            let Some(tasks) = &tasks else {
                unreachable!("preflight requires background tasks for run_in_background");
            };
            let agent = launch.def.name.clone();
            let command = format!("agent {agent}: {}", head(&launch.task, 80));
            let description = first_line(&launch.task).to_owned();
            match register_background(tasks, &tree, ctx, &id, command, description) {
                Ok((cctx, ext)) => {
                    let launch = Launch {
                        ext: Some(ext),
                        ..launch
                    };
                    let (sa, tree) = (Arc::clone(&sa), Arc::clone(&tree));
                    tokio::spawn(async move {
                        run_one(&sa, &tree, &cctx, launch).await;
                    });
                    started.push(format!("{id} ({agent})"));
                }
                Err(e) => {
                    let err_text = format!("could not start in background: {e}");
                    let r = AgentReport {
                        id: id.clone(),
                        agent,
                        status: AgentStatus::Failed,
                        reason: "error",
                        turns: 0,
                        usage: Usage::default(),
                        output_path: None,
                        text: err_text.clone(),
                        isolation_note: String::new(),
                    };
                    tree.registry.finish(
                        &id,
                        r.status,
                        &ChildOutcome {
                            error: Some(err_text),
                            ..ChildOutcome::default()
                        },
                        None,
                    );
                    foreground.push(Either::Left(async move { r }));
                }
            }
        } else {
            let launch = Launch {
                emit: emit.clone(),
                ..launch
            };
            let (sa, tree) = (Arc::clone(&sa), Arc::clone(&tree));
            foreground.push(Either::Right(async move {
                run_one(&sa, &tree, &fctx, launch).await
            }));
        }
    }

    let mut reports = join_all(foreground).await;
    for report in &mut reports {
        if report.status == AgentStatus::Idle
            && let Some(status) = tree.registry.status(&report.id)
        {
            report.status = status;
        }
    }
    let max = tree.opts.max_result_chars();
    let mut out = Vec::new();
    if !started.is_empty() {
        out.push(format!(
            "Started {} background agent(s): {}\nEach finishes with a <task-notification> whose task id is the agent id. Wait blocks until one finishes; TaskOutput reads an agent's output; TaskStop cancels it; SendMessage steers a running agent.",
            started.len(),
            started.join(", ")
        ));
    }
    out.extend(reports.iter().map(|r| r.render(max)));
    let all_failed = started.is_empty() && reports.iter().all(|r| r.status == AgentStatus::Failed);
    let body = out.join("\n");
    Ok(if all_failed {
        ToolResult::error(body)
    } else {
        ToolResult::text(body)
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use noruma_llm::context::BoxFuture;

    use crate::error::{Result, SubagentError};

    use super::super::definition::Spawns;
    use super::super::options::SubagentOptions;
    use super::super::runtime::{ChildFactory, ChildSession, ChildSpec};
    use super::*;

    struct Counting(Arc<AtomicUsize>);

    impl ChildFactory for Counting {
        fn create<'a>(
            &'a self,
            _: &'a Ctx,
            _: ChildSpec,
        ) -> BoxFuture<'a, Result<Box<dyn ChildSession>>> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Err(SubagentError::message("not in this test")) })
        }
    }

    /// Records each child's permission mode and refuses to build it.
    struct Modes(Arc<std::sync::Mutex<Vec<PermissionMode>>>);

    impl ChildFactory for Modes {
        fn create<'a>(
            &'a self,
            _: &'a Ctx,
            spec: ChildSpec,
        ) -> BoxFuture<'a, Result<Box<dyn ChildSession>>> {
            self.0
                .lock()
                .expect("modes lock")
                .push(spec.permission_mode);
            Box::pin(async { Err(SubagentError::message("refused")) })
        }
    }

    #[tokio::test]
    async fn plan_mode_is_forced_on_children() {
        let defs = vec![
            AgentDefinition {
                name: "reader".into(),
                description: "d".into(),
                tools: vec!["Read".into()],
                permission_mode: Some(PermissionMode::AcceptEdits),
                ..AgentDefinition::default()
            },
            AgentDefinition {
                name: "doer".into(),
                description: "d".into(),
                ..AgentDefinition::default()
            },
        ];
        let (tree, _) = AgentTree::new(
            SubagentOptions {
                agents: defs,
                artifacts_dir: Some(
                    std::env::temp_dir().join(format!("noruma-subagent-{}", uuid::Uuid::new_v4())),
                ),
                ..SubagentOptions::default()
            },
            Vec::new(),
            std::path::Path::new(""),
            "s",
        );
        let modes = Arc::new(std::sync::Mutex::new(Vec::new()));
        let current = Arc::new(std::sync::Mutex::new(PermissionMode::Plan));
        let live = Arc::clone(&current);
        let sa = Subagents::new(
            &tree,
            Arc::new(Modes(Arc::clone(&modes))),
            0,
            "main",
            Spawns::All,
            Arc::new(move || *live.lock().expect("mode lock")),
            false,
        );
        let tool = agent_tool(sa);
        let one = RawValue::from_string(r#"{"tasks":[{"agent":"reader","task":"r"}]}"#.into())
            .expect("valid JSON");
        let both = RawValue::from_string(
            r#"{"tasks":[{"agent":"reader","task":"r"},{"agent":"doer","task":"d"}]}"#.into(),
        )
        .expect("valid JSON");
        assert!(tool.is_read_only(&one));
        assert!(!tool.is_read_only(&both));
        let r = tool.call(&Ctx::background(), &one, None).await.expect("ok");
        assert!(
            r.is_error && r.flatten().contains("status=\"failed\""),
            "{r:?}"
        );
        *current.lock().expect("mode lock") = PermissionMode::Default;
        tool.call(&Ctx::background(), &both, None)
            .await
            .expect("ok");
        assert_eq!(
            *modes.lock().expect("modes lock"),
            [
                PermissionMode::Plan,
                PermissionMode::AcceptEdits,
                PermissionMode::BypassPermissions,
            ]
        );
    }

    #[tokio::test]
    async fn preflight_rejects_whole_batch() {
        let def = AgentDefinition {
            name: "scout".into(),
            description: "d".into(),
            ..AgentDefinition::default()
        };
        let (tree, warnings) = AgentTree::new(
            SubagentOptions {
                agents: vec![def],
                artifacts_dir: Some(
                    std::env::temp_dir().join(format!("noruma-subagent-{}", uuid::Uuid::new_v4())),
                ),
                ..SubagentOptions::default()
            },
            Vec::new(),
            std::path::Path::new(""),
            "s",
        );
        assert!(warnings.is_empty(), "{warnings:?}");
        let creates = Arc::new(AtomicUsize::new(0));
        let sa = Subagents::new(
            &tree,
            Arc::new(Counting(Arc::clone(&creates))),
            0,
            "main",
            Spawns::All,
            Arc::new(|| PermissionMode::Default),
            false,
        );
        let tool = agent_tool(sa);
        let input = RawValue::from_string(
            r#"{"tasks":[{"agent":"ghost","task":"a"},{"task":"b","name":"main"},{"agent":"scout","task":"c","effort":"max"}],"run_in_background":true}"#.into(),
        )
        .expect("valid JSON");
        let r = tool
            .call(&Ctx::background(), &input, None)
            .await
            .expect("ok");
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            "Error: run_in_background requires background tasks (disabled for this session)\nError: tasks[0]: unknown agent \"ghost\"; available: scout\nError: tasks[1]: name \"main\" is reserved\nError: tasks[2]: effort must be lo, med or hi"
        );
        assert_eq!(creates.load(Ordering::SeqCst), 0);
        assert!(tree.list().is_empty());
    }
}
