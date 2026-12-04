//! `RecallMemory` and `RecordMemory` tools backed by [`Store`].

use std::sync::Arc;

use chrono::Utc;
use noruma_llm::context::Ctx;
use noruma_permission::pipeline::{Context as PermissionContext, Decision};
use noruma_tool::error::{Result as ToolCallResult, ToolError};
use noruma_tool::schema::{Value, any_strings, map, prop, s};
use noruma_tool::tool::{
    PermissionsFn, Spec, Tool, ToolResult, allow_read_only, always, build, constant, error_result,
    run_fn,
};
use serde::Deserialize;
use serde_json::value::RawValue;

use super::memory::{Memory, MemoryKind, Store};
use super::relevant::render_for_injection;

/// Returns `RecallMemory` and `RecordMemory` tools bound to `s`.
#[must_use]
pub fn tools(s: &Arc<Store>) -> Vec<Tool> {
    vec![recall_tool(Arc::clone(s)), record_tool(Arc::clone(s))]
}

fn allow() -> Option<PermissionsFn> {
    Some(Arc::new(|_: &Ctx, _: &RawValue, _: &PermissionContext| {
        Decision::allow()
    }))
}

fn decode_input<T: for<'de> Deserialize<'de>>(input: &RawValue) -> ToolCallResult<T> {
    serde_json::from_str(input.get()).map_err(ToolError::Json)
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RecallIn {
    query: String,
}

/// Builds the `RecallMemory` tool.
#[must_use]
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
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(move |_, input, _| {
            let store = Arc::clone(&store);
            Box::pin(async move {
                let a: RecallIn = decode_input(input)?;
                let mems = store.relevant(&a.query, 5);
                if mems.is_empty() {
                    return Ok(ToolResult::text("No relevant memories found."));
                }
                Ok(ToolResult::text(render_for_injection(&mems, Utc::now())))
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
#[must_use]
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
                let a: RecordIn = decode_input(input)?;
                if a.name.trim().is_empty() || a.content.trim().is_empty() {
                    return Ok(error_result("Error: name and content are required"));
                }
                let kind = if a.r#type.trim().is_empty() {
                    None
                } else {
                    match a.r#type.parse::<MemoryKind>() {
                        Ok(k) => Some(k),
                        Err(e) => return Ok(error_result(format!("Error: {e}"))),
                    }
                };
                let quoted = format!("{:?}", a.name);
                let m = Memory {
                    name: a.name,
                    description: a.description,
                    kind,
                    content: a.content,
                    ..Memory::default()
                };
                if let Err(e) = store.save(&m) {
                    return Ok(error_result(format!("Error saving memory: {e}")));
                }
                Ok(ToolResult::text(format!("Saved memory {quoted}.")))
            })
        }),
        raw_input: false,
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use futures::executor::block_on;
    use noruma_permission::Behavior;

    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let p =
            std::env::temp_dir().join(format!("noruma-memory-{}-tools-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    fn raw(s: &str) -> Box<RawValue> {
        RawValue::from_string(s.to_owned()).unwrap()
    }

    fn call(t: &Tool, input: &str) -> ToolCallResult<ToolResult> {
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
            assert_eq!(d.behavior, Behavior::Allow);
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
        assert_eq!(m.kind, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_maps_and_validates_type_field() {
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
        assert_eq!(m.kind, Some(MemoryKind::Project));
        assert_eq!(m.description, "d");

        let bad = call(
            &rec,
            r#"{"name":"Bad","type":"bogus","content":"c"}"#,
        )
        .expect("call");
        assert!(bad.is_error);
        assert!(bad.flatten().contains("invalid memory kind"));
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
        assert!(matches!(
            call(&recall_tool(Arc::clone(&s)), "[1]"),
            Err(ToolError::Json(_))
        ));
        assert!(matches!(
            call(&record_tool(s), "[1]"),
            Err(ToolError::Json(_))
        ));
    }
}
