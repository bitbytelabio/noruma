//! `RecallMemory` and `RecordMemory` tools backed by [`Store`].

use std::sync::Arc;

use chrono::Utc;
use noruma_llm::context::{Ctx, Error, errorf as llm_errorf};
use noruma_permission::pipeline::{self as permission, Context as PermissionContext};
use noruma_tool::schema::{Value, any_strings, map, prop, s};
use noruma_tool::tool::{BoolFn, PermissionsFn, Spec, Tool, build, errorf, run_fn, text};
use serde::Deserialize;
use serde_json::value::RawValue;

use super::memory::{Memory, Store};
use super::relevant::render_for_injection;

/// Returns `RecallMemory` and `RecordMemory` tools bound to `s`.
pub fn tools(s: &Arc<Store>) -> Vec<Tool> {
    vec![recall_tool(Arc::clone(s)), record_tool(Arc::clone(s))]
}

fn constant(v: bool) -> Option<BoolFn> {
    Some(Arc::new(move |_: &RawValue| v))
}

fn allow() -> Option<PermissionsFn> {
    Some(Arc::new(|_: &Ctx, _: &RawValue, _: &PermissionContext| {
        permission::allowed()
    }))
}

fn unmarshal<T: for<'de> Deserialize<'de>>(input: &RawValue) -> Result<T, Error> {
    serde_json::from_str(input.get()).map_err(|e| llm_errorf(e.to_string()))
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RecallIn {
    query: String,
}

/// Builds the `RecallMemory` tool.
pub fn recall_tool(store: Arc<Store>) -> Tool {
    build(Spec {
        name: "RecallMemory".into(),
        description: "Searches your long-term memory for facts relevant to a query and returns their full content. Use it when prior context (user preferences, project state, past decisions) would help.".into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([("query", prop("string", "What to recall."))])),
            ),
            ("required", any_strings(&["query"])),
        ])),
        read_only: constant(true),
        concurrent: constant(true),
        permissions: allow(),
        run: run_fn(move |_, input, _| {
            let store = Arc::clone(&store);
            Box::pin(async move {
                let a: RecallIn = unmarshal(input)?;
                let mems = store.relevant(&a.query, 5);
                if mems.is_empty() {
                    return Ok(text("No relevant memories found."));
                }
                Ok(text(render_for_injection(&mems, Utc::now())))
            })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RecordIn {
    name: String,
    description: String,
    r#type: String,
    content: String,
}

/// Builds the `RecordMemory` tool.
pub fn record_tool(store: Arc<Store>) -> Tool {
    build(Spec {
        name: "RecordMemory".into(),
        description: "Saves a durable fact to long-term memory so it persists across sessions. Record stable facts (user preferences, project constraints, decisions) — not transient conversation detail.".into(),
        prompt: "type is one of: user (about the user), feedback (how you should work), project (ongoing work/constraints), reference (external resources). Give a short name and a one-line description.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("name", prop("string", "Short title for the memory.")),
                    ("description", prop("string", "One-line summary.")),
                    ("type", prop("string", "user | feedback | project | reference")),
                    ("content", prop("string", "The fact to remember (markdown).")),
                ])),
            ),
            ("required", any_strings(&["name", "content"])),
        ])),
        read_only: constant(false),
        concurrent: constant(false),
        permissions: allow(),
        run: run_fn(move |_, input, _| {
            let store = Arc::clone(&store);
            Box::pin(async move {
                let a: RecordIn = unmarshal(input)?;
                if a.name.trim().is_empty() || a.content.trim().is_empty() {
                    return Ok(errorf("Error: name and content are required"));
                }
                let quoted = format!("{:?}", a.name);
                let m = Memory {
                    name: a.name,
                    description: a.description,
                    typ: a.r#type,
                    content: a.content,
                    ..Memory::default()
                };
                if let Err(e) = store.save(&m) {
                    return Ok(errorf(format!("Error saving memory: {e}")));
                }
                Ok(text(format!("Saved memory {quoted}.")))
            })
        }),
        raw_input: false,
    })
}
