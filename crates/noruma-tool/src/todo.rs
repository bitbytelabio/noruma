//! The TodoWrite tool and in-memory todo store.

use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

use noruma_permission::Decision;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::error::{Result, ToolError};
use crate::input::decode;
use crate::schema::{Value, any_strings, map, s};
use crate::task::lock;
use crate::tool::{Spec, Tool, ToolResult, build, constant, run_fn, text};

pub const TODO_PENDING: &str = "pending";
pub const TODO_IN_PROGRESS: &str = "in_progress";
pub const TODO_COMPLETED: &str = "completed";

/// One task in the agent's working plan.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Todo {
    pub content: String,
    pub status: String,
}

/// Decodes a JSON array of [`Todo`]s (`null` decodes as empty).
pub fn decode_todos(data: &[u8]) -> Result<Vec<Todo>> {
    serde_json::from_slice::<Option<Vec<Todo>>>(data)
        .map(Option::unwrap_or_default)
        .map_err(ToolError::Json)
}

/// Thread-safe todo list shared across tool calls.
#[derive(Debug, Default)]
pub struct TodoStore {
    items: Mutex<Vec<Todo>>,
}

impl TodoStore {
    /// Creates an empty store.
    pub fn new() -> Arc<TodoStore> {
        Arc::new(TodoStore::default())
    }

    /// Snapshot of current todos.
    pub fn list(&self) -> Vec<Todo> {
        lock(&self.items).clone()
    }

    fn set(&self, items: Vec<Todo>) {
        *lock(&self.items) = items;
    }

    /// Builds the `TodoWrite` tool bound to this store.
    pub fn tool(self: &Arc<Self>) -> Tool {
        let store = Arc::clone(self);
        build(Spec {
            name: "TodoWrite".into(),
            description: "Records and updates a structured todo list for the current task. Use it to plan multi-step work and to mark progress — replace the whole list each call, marking exactly one item in_progress while working.".into(),
            prompt: "status is one of: pending, in_progress, completed. Keep the list current: mark a task completed as soon as it's done; don't batch completions.".into(),
            schema: Some(map([
                ("type", s("object")),
                (
                    "properties",
                    Value::Object(map([(
                        "todos",
                        Value::Object(map([
                            ("type", s("array")),
                            (
                                "items",
                                Value::Object(map([
                                    ("type", s("object")),
                                    (
                                        "properties",
                                        Value::Object(map([
                                            ("content", Value::Object(map([("type", s("string"))]))),
                                            (
                                                "status",
                                                Value::Object(map([
                                                    ("type", s("string")),
                                                    ("enum", any_strings(&["pending", "in_progress", "completed"])),
                                                ])),
                                            ),
                                        ])),
                                    ),
                                    ("required", any_strings(&["content", "status"])),
                                ])),
                            ),
                        ])),
                    )])),
                ),
                ("required", any_strings(&["todos"])),
            ])),
            read_only: constant(false),
            concurrent: constant(false),
            permissions: Some(Arc::new(|_, _, _| Decision::allow())),
            run: run_fn(move |_, input, _| {
                let store = Arc::clone(&store);
                Box::pin(async move { store.run(input) })
            }),
            raw_input: false,
        })
    }

    fn run(&self, input: &RawValue) -> Result<ToolResult> {
        let r#in: TodoIn = decode(input)?;
        self.set(r#in.todos);
        Ok(text(TODO_ACK))
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct TodoIn {
    todos: Vec<Todo>,
}

const TODO_ACK: &str = "Todos have been modified successfully. Keep the todo list current and continue with the tasks.";

/// Renders numbered `N. [status] content` lines; empty for no todos.
#[must_use]
pub fn render_todo_reminder(todos: &[Todo]) -> String {
    let mut b = String::new();
    for (i, t) in todos.iter().enumerate() {
        if i > 0 {
            b.push('\n');
        }
        let _ = write!(b, "{}. [{}] {}", i + 1, t.status, t.content);
    }
    b
}

#[cfg(test)]
mod tests {
    use noruma_llm::context::Ctx;

    use super::*;

    fn todo(content: &str, status: &str) -> Todo {
        Todo {
            content: content.into(),
            status: status.into(),
        }
    }

    fn raw(s: &str) -> Box<RawValue> {
        RawValue::from_string(s.to_owned()).unwrap()
    }

    #[test]
    fn decode_todos_cases() {
        assert_eq!(decode_todos(b"null").unwrap(), Vec::<Todo>::new());
        assert_eq!(
            decode_todos(br#"[{"content":"a"}]"#).unwrap(),
            vec![todo("a", "")]
        );
        assert!(decode_todos(b"{").is_err());
        assert!(decode_todos(b"[1]").is_err());
    }

    #[test]
    fn render_reminder() {
        assert_eq!(render_todo_reminder(&[]), "");
        assert_eq!(
            render_todo_reminder(&[todo("a", TODO_PENDING), todo("b", TODO_COMPLETED)]),
            "1. [pending] a\n2. [completed] b"
        );
    }

    #[tokio::test]
    async fn tool_replaces_whole_list() {
        let store = TodoStore::new();
        let t = store.tool();
        let ctx = Ctx::background();
        let r = t
            .call(
                &ctx,
                &raw(r#"{"todos":[{"content":"a","status":"pending"}]}"#),
                None,
            )
            .await
            .unwrap();
        assert_eq!(
            r.flatten(),
            "Todos have been modified successfully. Keep the todo list current and continue with the tasks."
        );
        assert_eq!(store.list(), vec![todo("a", "pending")]);
        t.call(&ctx, &raw(r#"{"todos":[]}"#), None).await.unwrap();
        assert!(store.list().is_empty());
        assert!(!t.is_read_only(&raw("{}")));
    }

    #[tokio::test]
    async fn bad_input_keeps_store() {
        let store = TodoStore::new();
        let t = store.tool();
        let ctx = Ctx::background();
        t.call(
            &ctx,
            &raw(r#"{"todos":[{"content":"a","status":"pending"}]}"#),
            None,
        )
        .await
        .unwrap();
        assert!(t.call(&ctx, &raw(r#"{"todos":5}"#), None).await.is_err());
        assert_eq!(store.list(), vec![todo("a", "pending")]);
    }
}
