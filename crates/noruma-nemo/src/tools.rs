//! Agent-facing Nemo tools (`recall`, `retain`, `reflect`, `memory_edit`, `read_memory`).

use std::sync::Arc;

use noruma_llm::context::{Ctx, Error, errorf as llm_errorf};
use noruma_memory::MemoryScope;
use noruma_permission::pipeline::{self as permission, Context as PermissionContext};
use noruma_tool::schema::{Value, any_strings, map, prop, s};
use noruma_tool::tool::{BoolFn, PermissionsFn, Spec, Tool, build, errorf, run_fn, text};
use serde::Deserialize;
use serde_json::json;
use serde_json::value::RawValue;

use crate::backend::NemoSessionState;
use crate::config::Scoping;
use crate::types::{EditOp, EditRequest, EditStatus, RememberOptions, Veracity};

/// Builds the full Nemo toolset bound to `state`:
/// `recall`, `retain`, `reflect`, `memory_edit`, and `read_memory` (`memory://`).
pub fn nemo_tools(state: Arc<NemoSessionState>) -> Vec<Tool> {
    vec![
        recall_tool(Arc::clone(&state)),
        retain_tool(Arc::clone(&state)),
        reflect_tool(Arc::clone(&state)),
        memory_edit_tool(Arc::clone(&state)),
        read_memory_tool(state),
    ]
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
    limit: Option<usize>,
}

/// Builds the `recall` tool.
pub fn recall_tool(state: Arc<NemoSessionState>) -> Tool {
    build(Spec {
        name: "recall".into(),
        description: "Searches scoped Nemo long-term memories (hybrid/polyphonic) and returns clipped previews with memory IDs. Use `read_memory` with `memory://<id>` to read full unclipped content.".into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("query", prop("string", "Natural-language search query.")),
                    (
                        "limit",
                        prop("integer", "Optional maximum number of memories to return (default 8)."),
                    ),
                ])),
            ),
            ("required", any_strings(&["query"])),
        ])),
        read_only: constant(true),
        concurrent: constant(true),
        permissions: allow(),
        run: run_fn(move |ctx, input, _| {
            let state = Arc::clone(&state);
            Box::pin(async move {
                let a: RecallIn = unmarshal(input)?;
                if a.query.trim().is_empty() {
                    return Ok(errorf("Error: query is required"));
                }
                let limit = a
                    .limit
                    .unwrap_or_else(|| state.nemo().beam().config().recall_limit);
                match state.recall_results_scoped(ctx, &a.query, limit, None).await {
                    Ok(hits) if hits.is_empty() => Ok(text("No relevant memories found.")),
                    Ok(hits) => Ok(text(state.format_scoped_recall_with_ids(&hits))),
                    Err(e) => Ok(errorf(format!("Error recalling memories: {e}"))),
                }
            })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RetainItemIn {
    content: String,
    context: Option<String>,
    scope: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RetainIn {
    items: Vec<RetainItemIn>,
}

fn retain_has_global_scope(input: &RawValue) -> bool {
    serde_json::from_str::<RetainIn>(input.get()).is_ok_and(|a| {
        a.items.iter().any(|it| {
            it.scope
                .as_deref()
                .is_some_and(|sc| sc.trim().eq_ignore_ascii_case("global"))
        })
    })
}

/// Builds the `retain` tool (`veracity: tool`, dynamic read/write approval based on `scope: global`
/// or `Scoping::Global`).
pub fn retain_tool(state: Arc<NemoSessionState>) -> Tool {
    let scoping = state.banks().scoping;
    let global_enabled = scoping.supports_global_scope();
    let always_global = scoping == Scoping::Global;
    let mut item_props = map([
        (
            "content",
            prop("string", "Durable fact, decision, or insight to store."),
        ),
        (
            "context",
            prop("string", "Optional source context for this item."),
        ),
    ]);
    if global_enabled {
        item_props.insert(
            "scope".to_owned(),
            Value::Object(map([
                ("type", s("string")),
                ("enum", any_strings(&["project", "global"])),
                (
                    "description",
                    s("Target scope: \"project\" (default) or shared cross-project \"global\"."),
                ),
            ])),
        );
    }

    let prompt = if global_enabled {
        "Items default to scope \"project\". Reserve scope \"global\" for cross-project facts shared across repositories.".to_owned()
    } else {
        "Stores durable facts into the active project memory bank.".to_owned()
    };

    build(Spec {
        name: "retain".into(),
        description: "Explicitly stores one or more durable facts into Nemo long-term memory."
            .into(),
        prompt,
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([(
                    "items",
                    Value::Object(map([
                        ("type", s("array")),
                        ("minItems", Value::from(1)),
                        (
                            "items",
                            Value::Object(map([
                                ("type", s("object")),
                                ("properties", Value::Object(item_props)),
                                ("required", any_strings(&["content"])),
                            ])),
                        ),
                    ])),
                )])),
            ),
            ("required", any_strings(&["items"])),
        ])),
        read_only: Some(Arc::new(move |input: &RawValue| {
            !(always_global || retain_has_global_scope(input))
        })),
        concurrent: constant(false),
        permissions: Some(Arc::new(
            move |_: &Ctx, input: &RawValue, _: &PermissionContext| {
                if always_global || retain_has_global_scope(input) {
                    permission::ask_user("approve retaining global cross-project memory?")
                } else {
                    permission::allowed()
                }
            },
        )),
        run: run_fn(move |ctx, input, _| {
            let state = Arc::clone(&state);
            Box::pin(async move {
                let a: RetainIn = unmarshal(input)?;
                if a.items.is_empty() {
                    return Ok(errorf("Error: items must contain at least one entry"));
                }
                let mut stored = Vec::with_capacity(a.items.len());
                for item in a.items {
                    if item.content.trim().is_empty() {
                        return Ok(errorf("Error: each item requires non-empty content"));
                    }
                    let scope = match item.scope.as_deref() {
                        Some(raw) => match MemoryScope::parse(raw) {
                            Ok(s) => s,
                            Err(e) => return Ok(errorf(format!("Error: {e}"))),
                        },
                        None => MemoryScope::Project,
                    };
                    let body = match item
                        .context
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        Some(c) => format!("{}\nContext: {c}", item.content.trim()),
                        None => item.content.trim().to_owned(),
                    };
                    match state
                        .remember_scoped(
                            ctx,
                            &body,
                            scope,
                            RememberOptions {
                                bank: None,
                                source: "coding-agent-retain".to_owned(),
                                channel: "retain".to_owned(),
                                memory_type: "fact".to_owned(),
                                importance: 0.7,
                                veracity: Veracity::Tool,
                                metadata: json!({
                                    "context": item.context,
                                    "scope": scope.as_str(),
                                }),
                                extract_facts: true,
                                created_at_ms: None,
                            },
                        )
                        .await
                    {
                        Ok((id, bank)) => stored.push(format!("{id} (bank: {bank})")),
                        Err(e) => return Ok(errorf(format!("Error retaining memory: {e}"))),
                    }
                }
                Ok(text(format!(
                    "Retained {} memory item(s): {}",
                    stored.len(),
                    stored.join(", ")
                )))
            })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ReflectIn {
    query: String,
    context: Option<String>,
}

/// Builds the `reflect` tool (recalls scoped memories and returns formatted context without running
/// a separate synthesis LLM, matching OMP `memory-reflect.ts`).
pub fn reflect_tool(state: Arc<NemoSessionState>) -> Tool {
    build(Spec {
        name: "reflect".into(),
        description: "Gathers and formats relevant Nemo memories around a question and optional additional context for reflection.".into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("query", prop("string", "Topic or question to reflect on.")),
                    ("context", prop("string", "Optional additional context appended to the query.")),
                ])),
            ),
            ("required", any_strings(&["query"])),
        ])),
        read_only: constant(true),
        concurrent: constant(true),
        permissions: allow(),
        run: run_fn(move |ctx, input, _| {
            let state = Arc::clone(&state);
            Box::pin(async move {
                let a: ReflectIn = unmarshal(input)?;
                if a.query.trim().is_empty() {
                    return Ok(errorf("Error: query is required"));
                }
                let effective_query = match a.context.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(c) => format!("{}\n\nAdditional context:\n{c}", a.query.trim()),
                    None => a.query.trim().to_owned(),
                };
                let cfg = state.nemo().beam().config();
                match state
                    .recall_results_scoped(ctx, &effective_query, cfg.recall_limit, None)
                    .await
                {
                    Ok(hits) if hits.is_empty() => {
                        Ok(text("No relevant information found to reflect on."))
                    }
                    Ok(hits) => {
                        let body = state.format_context_scoped(&hits, cfg.injection_token_limit);
                        if body.is_empty() {
                            Ok(text("No relevant information found to reflect on."))
                        } else {
                            Ok(text(format!("Based on recalled memories:\n\n{body}")))
                        }
                    }
                    Err(e) => Ok(errorf(format!("Error reflecting on memories: {e}"))),
                }
            })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct EditIn {
    op: String,
    id: String,
    content: Option<String>,
    importance: Option<f64>,
    replacement_id: Option<String>,
}

/// Builds the `memory_edit` tool (`update`, `forget`, `invalidate`).
pub fn memory_edit_tool(state: Arc<NemoSessionState>) -> Tool {
    build(Spec {
        name: "memory_edit".into(),
        description: "Updates, forgets (hard-deletes), or invalidates (soft-supersedes) an editable Nemo memory by ID.".into(),
        prompt: "Read full content via `read_memory` (`memory://<id>`) before `update` so clipped previews are not accidentally truncated. `update` and `forget` apply to working memories; `invalidate` applies to working and episodic memories; fact IDs are read-only.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "op",
                        Value::Object(map([
                            ("type", s("string")),
                            ("enum", any_strings(&["update", "forget", "invalidate"])),
                            ("description", s("Edit operation to perform.")),
                        ])),
                    ),
                    ("id", prop("string", "Memory ID returned by `recall`.")),
                    (
                        "content",
                        prop("string", "Wholesale replacement content for `update`."),
                    ),
                    (
                        "importance",
                        prop("number", "Updated importance score clamped to 0..1 for `update`."),
                    ),
                    (
                        "replacement_id",
                        prop("string", "Optional superseding memory ID recorded on `invalidate`."),
                    ),
                ])),
            ),
            ("required", any_strings(&["op", "id"])),
        ])),
        // Matches OMP: memory_edit uses read-level approval even though it mutates local DB.
        read_only: constant(false),
        concurrent: constant(false),
        permissions: allow(),
        run: run_fn(move |ctx, input, _| {
            let state = Arc::clone(&state);
            Box::pin(async move {
                let a: EditIn = unmarshal(input)?;
                let op = match a.op.trim().to_ascii_lowercase().as_str() {
                    "update" => EditOp::Update,
                    "forget" => EditOp::Forget,
                    "invalidate" => EditOp::Invalidate,
                    other => {
                        return Ok(errorf(format!(
                            "Error: invalid op {other:?} (expected update, forget, or invalidate)"
                        )));
                    }
                };
                match state
                    .edit_scoped_memory(
                        ctx,
                        EditRequest {
                            op,
                            id: a.id,
                            content: a.content,
                            importance: a.importance,
                            replacement_id: a.replacement_id,
                        },
                    )
                    .await
                {
                    Ok(res) => {
                        let status = match res.status {
                            EditStatus::Updated => "updated",
                            EditStatus::Forgotten => "forgotten",
                            EditStatus::Invalidated => "invalidated",
                            EditStatus::NotFound => "not_found",
                            EditStatus::NotEditable => "not_editable",
                        };
                        let body = format!("[{status}] {}", res.message);
                        if matches!(res.status, EditStatus::NotFound | EditStatus::NotEditable) {
                            Ok(errorf(body))
                        } else {
                            Ok(text(body))
                        }
                    }
                    Err(e) => Ok(errorf(format!("Error: {e}"))),
                }
            })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ReadMemoryIn {
    uri: String,
}

/// Builds the `read_memory` tool resolving `memory://<id>` or `memory://<bank>/<store>/<id>`.
pub fn read_memory_tool(state: Arc<NemoSessionState>) -> Tool {
    build(Spec {
        name: "read_memory".into(),
        description: "Reads the full unclipped content and YAML metadata of a Nemo memory by `memory://<id>` or `memory://<bank>/<store>/<id>` URI within the active session's scoped banks.".into(),
        prompt: "Pass either `memory://<id>`, `memory://<bank>/<store>/<id>`, or a plain memory ID returned by `recall`.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([(
                    "uri",
                    prop(
                        "string",
                        "Memory URI (`memory://<id>` or `memory://<bank>/<store>/<id>`) or bare ID.",
                    ),
                )])),
            ),
            ("required", any_strings(&["uri"])),
        ])),
        read_only: constant(true),
        concurrent: constant(true),
        permissions: allow(),
        run: run_fn(move |_, input, _| {
            let state = Arc::clone(&state);
            Box::pin(async move {
                let a: ReadMemoryIn = unmarshal(input)?;
                match state.read_scoped_uri(&a.uri).await {
                    Ok(doc) => Ok(text(doc.render_markdown())),
                    Err(e) => Ok(errorf(format!("Error: {e}"))),
                }
            })
        }),
        raw_input: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{NemoConfig, Scoping};
    use crate::test_support::{mem_cfg, mem_nemo};
    use noruma_tool::tool::ToolResult;

    fn raw(s: &str) -> Box<RawValue> {
        RawValue::from_string(s.to_owned()).expect("valid json")
    }

    async fn session(cfg: NemoConfig) -> Arc<NemoSessionState> {
        Arc::new(NemoSessionState::new(
            mem_nemo(cfg).await,
            Some("/tmp/noruma-nemo-tools-test".into()),
        ))
    }

    async fn call(tool: &Tool, input: &str) -> ToolResult {
        tool.call(&Ctx::background(), &raw(input), None)
            .await
            .expect("tool call")
    }

    #[test]
    fn retain_global_scope_detection() {
        assert!(retain_has_global_scope(&raw(
            r#"{"items":[{"content":"a"},{"content":"b","scope":" Global "}]}"#
        )));
        assert!(!retain_has_global_scope(&raw(
            r#"{"items":[{"content":"a","scope":"project"}]}"#
        )));
        assert!(!retain_has_global_scope(&raw(
            r#"{"items":[{"content":"a"}]}"#
        )));
        assert!(!retain_has_global_scope(&raw(r#"{"items":"nope"}"#)));
    }

    #[tokio::test]
    async fn recall_empty_query_and_no_hits() {
        let tool = recall_tool(session(mem_cfg()).await);
        let r = call(&tool, r#"{"query":"  "}"#).await;
        assert!(r.is_error);
        assert_eq!(r.flatten(), "Error: query is required");
        let r = call(&tool, r#"{"query":"redis"}"#).await;
        assert!(!r.is_error);
        assert_eq!(r.flatten(), "No relevant memories found.");
    }

    #[tokio::test]
    async fn retain_validation_errors() {
        let tool = retain_tool(session(mem_cfg()).await);
        for (input, want) in [
            (
                r#"{"items":[]}"#,
                "Error: items must contain at least one entry",
            ),
            (
                r#"{"items":[{"content":"  "}]}"#,
                "Error: each item requires non-empty content",
            ),
        ] {
            let r = call(&tool, input).await;
            assert!(r.is_error);
            assert_eq!(r.flatten(), want);
        }
        let r = call(&tool, r#"{"items":[{"content":"x","scope":"team"}]}"#).await;
        assert!(r.is_error);
        assert!(
            r.flatten()
                .starts_with("Error: invalid memory scope \"team\""),
            "{}",
            r.flatten()
        );
    }

    #[tokio::test]
    async fn retain_global_under_per_project_errors() {
        let st = session(NemoConfig {
            scoping: Scoping::PerProject,
            ..mem_cfg()
        })
        .await;
        let r = call(
            &retain_tool(st),
            r#"{"items":[{"content":"x","scope":"global"}]}"#,
        )
        .await;
        assert!(r.is_error);
        assert!(
            r.flatten()
                .starts_with("Error retaining memory: Global memory scope is unavailable"),
            "{}",
            r.flatten()
        );
    }

    #[tokio::test]
    async fn retain_context_appended_and_stored() {
        let st = session(mem_cfg()).await;
        let r = call(
            &retain_tool(Arc::clone(&st)),
            r#"{"items":[{"content":" x ","context":" c "}]}"#,
        )
        .await;
        assert!(!r.is_error, "{}", r.flatten());
        let out = r.flatten();
        let rest = out
            .strip_prefix("Retained 1 memory item(s): ")
            .expect("summary prefix");
        let id = rest.strip_suffix(" (bank: default)").expect("bank suffix");
        assert!(id.starts_with("wm_"), "{id}");
        st.nemo().flush_extractions().await;
        let row = st
            .nemo()
            .beam()
            .store()
            .get_working("default", id)
            .await
            .unwrap()
            .expect("stored row");
        assert_eq!(row.content, "x\nContext: c");
        assert_eq!(row.veracity, Veracity::Tool);
        assert_eq!(row.source, "coding-agent-retain");
    }

    #[tokio::test]
    async fn memory_edit_invalid_op_and_not_found() {
        let st = session(mem_cfg()).await;
        let tool = memory_edit_tool(Arc::clone(&st));
        let r = call(&tool, r#"{"op":"nuke","id":"x"}"#).await;
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            "Error: invalid op \"nuke\" (expected update, forget, or invalidate)"
        );
        let r = call(&tool, r#"{"op":"forget","id":"wm_missing"}"#).await;
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            "[not_found] Nemo memory wm_missing not found in scoped banks."
        );

        let id = st
            .nemo()
            .remember(
                &Ctx::background(),
                "old body",
                RememberOptions {
                    extract_facts: false,
                    ..RememberOptions::default()
                },
            )
            .await
            .unwrap();
        let r = call(
            &tool,
            &format!(r#"{{"op":"UPDATE","id":"{id}","content":"new body"}}"#),
        )
        .await;
        assert!(!r.is_error, "{}", r.flatten());
        assert_eq!(
            r.flatten(),
            "[updated] Updated working memory in bank default."
        );
    }

    #[tokio::test]
    async fn read_memory_unknown_and_markdown() {
        let st = session(mem_cfg()).await;
        let tool = read_memory_tool(Arc::clone(&st));
        let r = call(&tool, r#"{"uri":"memory://wm_nope"}"#).await;
        assert!(r.is_error);
        assert!(r.flatten().starts_with("Error: "), "{}", r.flatten());

        let id = st
            .nemo()
            .remember(
                &Ctx::background(),
                "full body",
                RememberOptions {
                    extract_facts: false,
                    ..RememberOptions::default()
                },
            )
            .await
            .unwrap();
        let r = call(&tool, &format!(r#"{{"uri":"memory://{id}"}}"#)).await;
        assert!(!r.is_error);
        let md = r.flatten();
        assert!(md.starts_with(&format!("---\nid: {id}\n")), "{md}");
        assert!(md.ends_with("---\n\nfull body"));
    }

    #[tokio::test]
    async fn global_scoping_requires_approval_for_retain_and_learn() {
        use noruma_memory::MemoryBackend as _;
        use noruma_permission::pipeline::{ALLOW, ASK};

        let global_cfg = NemoConfig {
            scoping: Scoping::Global,
            ..mem_cfg()
        };
        let global_nemo = mem_nemo(global_cfg).await;
        let global_backend = crate::backend::NemoBackend::new(global_nemo.clone(), None);
        assert!(global_backend.requires_write_approval_for_learn(MemoryScope::Project));
        assert!(global_backend.requires_write_approval_for_learn(MemoryScope::Global));

        let global_retain = retain_tool(Arc::clone(global_backend.state()));
        let input = raw(r#"{"items":[{"content":"fact"}]}"#);
        assert!(!global_retain.is_read_only(&input));
        assert_eq!(
            global_retain
                .check_permissions(&Ctx::background(), &input, &PermissionContext::default())
                .behavior,
            ASK
        );

        let tagged_cfg = NemoConfig {
            scoping: Scoping::PerProjectTagged,
            ..mem_cfg()
        };
        let tagged_nemo = mem_nemo(tagged_cfg).await;
        let tagged_backend = crate::backend::NemoBackend::new(tagged_nemo, None);
        assert!(!tagged_backend.requires_write_approval_for_learn(MemoryScope::Project));
        assert!(tagged_backend.requires_write_approval_for_learn(MemoryScope::Global));

        let tagged_retain = retain_tool(Arc::clone(tagged_backend.state()));
        assert!(tagged_retain.is_read_only(&input));
        assert_eq!(
            tagged_retain
                .check_permissions(&Ctx::background(), &input, &PermissionContext::default())
                .behavior,
            ALLOW
        );
    }
}
