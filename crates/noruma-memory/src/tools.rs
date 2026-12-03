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

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use std::path::PathBuf;

    fn tmp(tag: &str) -> PathBuf {
        let p =
            std::env::temp_dir().join(format!("noruma-memory-{}-tools-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    fn raw(s: &str) -> Box<RawValue> {
        RawValue::from_string(s.to_owned()).unwrap()
    }

    fn call(t: &Tool, input: &str) -> Result<noruma_tool::tool::ToolResult, Error> {
        block_on(t.call(&Ctx::background(), &raw(input), None))
    }

    #[test]
    fn tools_returns_recall_then_record() {
        let dir = tmp("list");
        let ts = tools(&Arc::new(Store::new(&dir)));
        let names: Vec<&str> = ts.iter().map(|t| t.name()).collect();
        assert_eq!(names, ["RecallMemory", "RecordMemory"]);
        let input = raw("{}");
        assert!(ts[0].is_read_only(&input) && ts[0].is_concurrency_safe(&input));
        assert!(!ts[1].is_read_only(&input) && !ts[1].is_concurrency_safe(&input));
        let pc = PermissionContext::default();
        for t in &ts {
            let d = t.check_permissions(&Ctx::background(), &input, &pc);
            assert_eq!(d.behavior, permission::ALLOW);
        }
    }

    #[test]
    fn record_requires_name_and_content() {
        let dir = tmp("req");
        let rec = record_tool(Arc::new(Store::new(&dir)));
        for input in [
            r#"{"name":"  ","content":"x"}"#,
            r#"{"name":"n","content":""}"#,
            "{}",
        ] {
            let r = call(&rec, input).expect("call");
            assert!(r.is_error, "{input}");
            assert_eq!(r.flatten(), "Error: name and content are required");
        }
        assert!(!dir.exists(), "nothing written on validation failure");
    }

    #[test]
    fn record_success_message_quotes_name_with_debug_escaping() {
        let dir = tmp("quote");
        let s = Arc::new(Store::new(&dir));
        let rec = record_tool(Arc::clone(&s));
        let r = call(&rec, r#"{"name":"He said \"hi\"","content":"body"}"#).expect("call");
        assert!(!r.is_error);
        assert_eq!(r.flatten(), r#"Saved memory "He said \"hi\""."#);
        let m = s.read("He said \"hi\"").expect("persisted");
        assert_eq!(m.content.trim(), "body");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_maps_type_field() {
        let dir = tmp("type");
        let s = Arc::new(Store::new(&dir));
        let rec = record_tool(Arc::clone(&s));
        let r = call(
            &rec,
            r#"{"name":"Plan","description":"d","type":"project","content":"c"}"#,
        )
        .expect("call");
        assert!(!r.is_error);
        let m = s.read("Plan").expect("read");
        assert_eq!(m.typ, "project");
        assert_eq!(m.description, "d");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn recall_with_no_matches_message() {
        let dir = tmp("empty");
        let recall = recall_tool(Arc::new(Store::new(&dir)));
        let r = call(&recall, r#"{"query":"deploy"}"#).expect("call");
        assert!(!r.is_error);
        assert_eq!(r.flatten(), "No relevant memories found.");
    }

    #[test]
    fn recall_returns_rendered_memory_after_record() {
        let dir = tmp("recall");
        let s = Arc::new(Store::new(&dir));
        let (rec, recall) = (record_tool(Arc::clone(&s)), recall_tool(Arc::clone(&s)));
        let r = call(&rec, r#"{"name":"deploy","content":"use blue/green"}"#).expect("rec");
        assert!(!r.is_error);
        let out = call(&recall, r#"{"query":"deploy"}"#)
            .expect("recall")
            .flatten();
        assert!(
            out.starts_with("Relevant memories (saved earlier):\n"),
            "{out}"
        );
        assert!(out.contains("use blue/green"));
        for i in 0..6 {
            let input = format!(r#"{{"name":"deploy note {i}","content":"deploy step {i}"}}"#);
            assert!(!call(&rec, &input).expect("rec").is_error);
        }
        let out = call(&recall, r#"{"query":"deploy"}"#)
            .expect("recall")
            .flatten();
        assert_eq!(out.matches("\n--- ").count(), 5, "recall caps at 5: {out}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_json_is_err_not_tool_error() {
        let dir = tmp("badjson");
        let s = Arc::new(Store::new(&dir));
        assert!(call(&recall_tool(Arc::clone(&s)), "[1]").is_err());
        assert!(call(&record_tool(s), "[1]").is_err());
    }
}
