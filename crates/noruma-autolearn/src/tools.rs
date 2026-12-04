//! `manage_skill` and `learn` tools matching `can1357/oh-my-pi` contracts.

use std::sync::Arc;

use noruma_llm::context::Ctx;
use noruma_memory::{LearnedLessonRequest, MemoryBackend, MemoryScope};
use noruma_permission::{Context as PermissionContext, Decision};
use noruma_skill::Registry as SkillRegistry;
use noruma_tool::input;
use noruma_tool::schema::{Value, any_strings, map, prop, s};
use noruma_tool::tool::{Spec, Tool, ToolResult, build, constant, error_result, run_fn};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::error::Result;
use crate::managed_skills::{ManagedSkillStore, normalize_skill_name};
use crate::prompts::{render_learn_prompt, render_manage_skill_prompt};

/// Callback invoked by `manage_skill` after a successful FS mutation to hot-reload the active
/// session's `<skills>` catalog.
pub type RefreshSkillsFn = Arc<dyn Fn() -> Result<()> + Send + Sync>;

#[derive(Deserialize, Default)]
#[serde(default)]
struct ManageSkillIn {
    action: String,
    name: String,
    description: Option<String>,
    body: Option<String>,
}

/// Builds the `manage_skill` tool (`create` | `update` | `delete` under `managed-skills`,
/// authored-skill shadow check on `create`, hot `refresh_skills` after success).
#[must_use]
pub fn manage_skill_tool(
    store: Arc<ManagedSkillStore>,
    skills: Option<Arc<SkillRegistry>>,
    refresh_skills: Option<RefreshSkillsFn>,
) -> Tool {
    let prompt = render_manage_skill_prompt(store.root());
    build(Spec {
        name: "manage_skill".into(),
        description: "Creates, updates, or deletes an isolated managed skill (`SKILL.md` under `managed-skills`). Never edits user-authored skills.".into(),
        prompt,
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "action",
                        Value::Object(map([
                            ("type", s("string")),
                            ("enum", any_strings(&["create", "update", "delete"])),
                            ("description", s("Mutation verb.")),
                        ])),
                    ),
                    (
                        "name",
                        prop(
                            "string",
                            "Skill name in kebab-case (lowercase letters, digits, hyphens).",
                        ),
                    ),
                    (
                        "description",
                        prop(
                            "string",
                            "One-line discovery description (required for create and update).",
                        ),
                    ),
                    (
                        "body",
                        prop(
                            "string",
                            "Markdown procedure body without YAML frontmatter (required for create and update).",
                        ),
                    ),
                ])),
            ),
            ("required", any_strings(&["action", "name"])),
        ])),
        read_only: constant(false),
        concurrent: constant(false),
        permissions: Some(Arc::new(|_: &Ctx, _: &RawValue, _: &PermissionContext| {
            Decision::ask("approve writing managed skill?")
        })),
        run: run_fn(move |_, raw_input, _| {
            let store = Arc::clone(&store);
            let skills = skills.clone();
            let refresh = refresh_skills.clone();
            Box::pin(async move {
                let a: ManageSkillIn = input::decode(raw_input)?;
                let action = a.action.trim().to_ascii_lowercase();
                let outcome = match action.as_str() {
                    "create" => {
                        let (Some(desc), Some(body)) = (a.description.as_deref(), a.body.as_deref())
                        else {
                            return Ok(error_result(
                                "\"create\" requires both \"description\" and \"body\".",
                            ));
                        };
                        let norm = match normalize_skill_name(&a.name) {
                            Ok(n) => n,
                            Err(e) => return Ok(error_result(e.to_string())),
                        };
                        if skills
                            .as_ref()
                            .is_some_and(|reg| reg.has_authored(&norm))
                        {
                            return Ok(error_result(format!(
                                "Cannot create managed skill \"{norm}\": an active user-authored skill with that name already exists (managed skill would be shadowed)."
                            )));
                        }
                        match store.create(&norm, desc, body).await {
                            Ok(name) => format!(
                                "Created managed skill \"{name}\" (managed-skills/{name}/SKILL.md)."
                            ),
                            Err(e) => return Ok(error_result(e.to_string())),
                        }
                    }
                    "update" => {
                        let (Some(desc), Some(body)) = (a.description.as_deref(), a.body.as_deref())
                        else {
                            return Ok(error_result(
                                "\"update\" requires both \"description\" and \"body\".",
                            ));
                        };
                        match store.update(&a.name, desc, body).await {
                            Ok(name) => format!(
                                "Updated managed skill \"{name}\" (managed-skills/{name}/SKILL.md)."
                            ),
                            Err(e) => return Ok(error_result(e.to_string())),
                        }
                    }
                    "delete" => match store.delete(&a.name).await {
                        Ok(name) => format!("Deleted managed skill \"{name}\"."),
                        Err(e) => return Ok(error_result(e.to_string())),
                    },
                    other => {
                        return Ok(error_result(format!(
                            "Invalid action {other:?}: expected \"create\", \"update\", or \"delete\"."
                        )));
                    }
                };

                if let Some(ref_fn) = refresh
                    && let Err(e) = ref_fn()
                {
                    return Ok(error_result(format!(
                        "{outcome} However, refreshing active skills failed: {e}"
                    )));
                }
                Ok(ToolResult::text(outcome))
            })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct LearnSkillIn {
    action: String,
    name: String,
    description: String,
    body: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct LearnIn {
    memory: String,
    context: Option<String>,
    scope: Option<String>,
    skill: Option<LearnSkillIn>,
}

fn learn_needs_write_approval(backend: &dyn MemoryBackend, raw_input: &RawValue) -> bool {
    let Ok(a) = input::decode::<LearnIn>(raw_input) else {
        return true;
    };
    if a.skill.is_some() {
        return true;
    }
    let scope = a
        .scope
        .as_deref()
        .and_then(|s| s.parse::<MemoryScope>().ok())
        .unwrap_or(MemoryScope::Project);
    backend.requires_write_approval_for_learn(scope)
}

/// Builds the `learn` tool (lesson persisted to `backend` strictly BEFORE any optional
/// managed-skill write; dynamic read/write approval; intentionally does NOT call `refresh_skills`
/// so the current session's prompt-cache prefix stays intact).
#[must_use]
pub fn learn_tool(
    backend: Arc<dyn MemoryBackend>,
    store: Arc<ManagedSkillStore>,
    skills: Option<Arc<SkillRegistry>>,
    session_id: Option<String>,
    cwd: Option<String>,
) -> Tool {
    let global_scope = backend.supports_global_scope();
    let prompt = render_learn_prompt(store.root(), global_scope);

    let mut props = map([
        (
            "memory",
            prop(
                "string",
                "Durable, self-contained lesson (what, when, why) to store in long-term memory.",
            ),
        ),
        (
            "context",
            prop("string", "Optional source context for the lesson."),
        ),
        (
            "skill",
            Value::Object(map([
                ("type", s("object")),
                (
                    "description",
                    s("Optional repeatable procedure to create or update as a managed skill."),
                ),
                (
                    "properties",
                    Value::Object(map([
                        (
                            "action",
                            Value::Object(map([
                                ("type", s("string")),
                                ("enum", any_strings(&["create", "update"])),
                            ])),
                        ),
                        ("name", prop("string", "Kebab-case managed skill name.")),
                        (
                            "description",
                            prop("string", "One-line discovery description."),
                        ),
                        (
                            "body",
                            prop("string", "Markdown body without YAML frontmatter."),
                        ),
                    ])),
                ),
                (
                    "required",
                    any_strings(&["action", "name", "description", "body"]),
                ),
            ])),
        ),
    ]);
    if global_scope {
        props.insert(
            "scope".to_owned(),
            Value::Object(map([
                ("type", s("string")),
                ("enum", any_strings(&["project", "global"])),
                (
                    "description",
                    s("Target memory scope: \"project\" (default) or cross-project \"global\"."),
                ),
            ])),
        );
    }

    let perm_backend = Arc::clone(&backend);
    let ro_backend = Arc::clone(&backend);

    build(Spec {
        name: "learn".into(),
        description: "Captures a reusable lesson in long-term memory and optionally creates or updates a managed skill.".into(),
        prompt,
        schema: Some(map([
            ("type", s("object")),
            ("properties", Value::Object(props)),
            ("required", any_strings(&["memory"])),
        ])),
        read_only: Some(Arc::new(move |raw_input: &RawValue| {
            !learn_needs_write_approval(ro_backend.as_ref(), raw_input)
        })),
        concurrent: constant(false),
        permissions: Some(Arc::new(
            move |_: &Ctx, raw_input: &RawValue, _: &PermissionContext| {
                if learn_needs_write_approval(perm_backend.as_ref(), raw_input) {
                    Decision::ask("approve storing lesson / writing managed skill?")
                } else {
                    Decision::allow()
                }
            },
        )),
        run: run_fn(move |ctx, raw_input, _| {
            let backend = Arc::clone(&backend);
            let store = Arc::clone(&store);
            let skills = skills.clone();
            let session_id = session_id.clone();
            let cwd = cwd.clone();
            Box::pin(async move {
                let a: LearnIn = input::decode(raw_input)?;
                let scope = match a.scope.as_deref() {
                    Some(raw) => match MemoryScope::parse(raw) {
                        Ok(s) => s,
                        Err(e) => return Ok(error_result(e.to_string())),
                    },
                    None => MemoryScope::Project,
                };

                // 1. Lesson persistence strictly BEFORE any skill mutation.
                let lesson = match backend
                    .save_learned_lesson(
                        ctx,
                        LearnedLessonRequest {
                            memory: a.memory,
                            context: a.context,
                            scope,
                            session_id,
                            cwd,
                        },
                    )
                    .await
                {
                    Ok(out) => out,
                    Err(e) => return Ok(error_result(e.to_string())),
                };

                // 2. Optional managed-skill mutation (no rollback on partial failure; no refresh_skills).
                let Some(sk) = a.skill else {
                    return Ok(ToolResult::text(lesson.summary));
                };

                let sk_action = sk.action.trim().to_ascii_lowercase();
                match sk_action.as_str() {
                    "create" => {
                        let norm = match normalize_skill_name(&sk.name) {
                            Ok(n) => n,
                            Err(e) => {
                                return Ok(error_result(format!(
                                    "{}, but the managed skill could not be written: {e}",
                                    lesson.summary
                                )));
                            }
                        };
                        if skills
                            .as_ref()
                            .is_some_and(|reg| reg.has_authored(&norm))
                        {
                            return Ok(error_result(format!(
                                "{}, but managed skill \"{norm}\" was not created because an active user-authored skill shadows it.",
                                lesson.summary
                            )));
                        }
                        match store.create(&norm, &sk.description, &sk.body).await {
                            Ok(name) => Ok(ToolResult::text(format!(
                                "{} Created managed skill \"{name}\" (managed-skills/{name}/SKILL.md).",
                                lesson.summary
                            ))),
                            Err(e) => Ok(error_result(format!(
                                "{}, but the managed skill could not be written: {e}",
                                lesson.summary
                            ))),
                        }
                    }
                    "update" => match store.update(&sk.name, &sk.description, &sk.body).await {
                        Ok(name) => Ok(ToolResult::text(format!(
                            "{} Updated managed skill \"{name}\" (managed-skills/{name}/SKILL.md).",
                            lesson.summary
                        ))),
                        Err(e) => Ok(error_result(format!(
                            "{}, but the managed skill could not be written: {e}",
                            lesson.summary
                        ))),
                    },
                    other => Ok(error_result(format!(
                        "{}, but the managed skill could not be written: invalid skill action {other:?} (expected \"create\" or \"update\").",
                        lesson.summary
                    ))),
                }
            })
        }),
        raw_input: false,
    })
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::path::PathBuf;
    use std::sync::Mutex;

    use noruma_llm::context::BoxFuture;
    use noruma_llm::types::Message;
    use noruma_memory::{LearnedLessonOutcome, LocalBackend, LocalBackendOptions, Store};
    use noruma_permission::Behavior;
    use noruma_skill::{Skill, SkillProviderKind, SkillSourceMeta};
    use noruma_tool::{ToolError, tool::Tool};

    use super::*;
    use crate::error::AutoLearnError;

    fn mk_temp(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "noruma-autolearn-{}-tools-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create temp dir");
        p
    }

    fn raw(s: &str) -> Box<RawValue> {
        RawValue::from_string(s.to_owned()).unwrap()
    }

    async fn call(t: &Tool, input: &str) -> noruma_tool::Result<ToolResult> {
        t.call(&Ctx::background(), &raw(input), None).await
    }

    /// Nemo-like backend: project-scoped learn needs no write approval, global scope supported.
    #[derive(Default)]
    struct StubBackend {
        saved: Mutex<Vec<LearnedLessonRequest>>,
    }

    impl MemoryBackend for StubBackend {
        fn kind(&self) -> &'static str {
            "nemo"
        }

        fn supports_global_scope(&self) -> bool {
            true
        }

        fn before_agent_start<'a>(
            &'a self,
            _ctx: &'a Ctx,
            _history: &'a [Message],
            _user_input: &'a str,
            _is_first_turn: bool,
        ) -> BoxFuture<'a, noruma_memory::Result<Option<String>>> {
            Box::pin(async { Ok(None) })
        }

        fn save_learned_lesson<'a>(
            &'a self,
            _ctx: &'a Ctx,
            req: LearnedLessonRequest,
        ) -> BoxFuture<'a, noruma_memory::Result<LearnedLessonOutcome>> {
            self.saved.lock().unwrap().push(req);
            Box::pin(async {
                Ok(LearnedLessonOutcome {
                    summary: "SUM".into(),
                    ..LearnedLessonOutcome::default()
                })
            })
        }
    }

    fn local_backend(dir: &std::path::Path) -> Arc<dyn MemoryBackend> {
        Arc::new(LocalBackend::new(
            Arc::new(Store::new(dir.join("mem"))),
            LocalBackendOptions::default(),
        ))
    }

    fn authored_registry(dir: &std::path::Path, name: &str) -> Arc<SkillRegistry> {
        Arc::new(SkillRegistry::new([Skill {
            name: name.into(),
            description: "user skill".into(),
            instructions: "do it".into(),
            source: SkillSourceMeta {
                provider: SkillProviderKind::Native,
                scope: "project".into(),
                path: dir.join(name).join("SKILL.md"),
            },
            ..Skill::default()
        }]))
    }

    #[tokio::test]
    async fn manage_skill_input_validation() {
        let dir = mk_temp("ms-validate");
        let store = Arc::new(ManagedSkillStore::new(dir.join("managed-skills")));
        let t = manage_skill_tool(Arc::clone(&store), None, None);
        for (action, msg) in [
            (
                "create",
                "\"create\" requires both \"description\" and \"body\".",
            ),
            (
                "update",
                "\"update\" requires both \"description\" and \"body\".",
            ),
        ] {
            let r = call(&t, &format!(r#"{{"action":"{action}","name":"x"}}"#))
                .await
                .unwrap();
            assert!(r.is_error);
            assert_eq!(r.flatten(), msg);
        }
        let r = call(
            &t,
            r#"{"action":"CREATE ","name":"x","description":"d","body":"b"}"#,
        )
        .await
        .unwrap();
        assert!(!r.is_error, "{}", r.flatten());
        assert!(store.root().join("x/SKILL.md").is_file());
        let r = call(&t, r#"{"action":"purge","name":"x"}"#).await.unwrap();
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            r#"Invalid action "purge": expected "create", "update", or "delete"."#
        );
        assert_matches!(call(&t, r#""create""#).await, Err(ToolError::Json(_)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn manage_skill_refresh_failure_still_reports_outcome() {
        let dir = mk_temp("ms-refresh");
        let store = Arc::new(ManagedSkillStore::new(dir.join("managed-skills")));
        let t = manage_skill_tool(
            Arc::clone(&store),
            None,
            Some(Arc::new(|| Err(AutoLearnError::message("disk")))),
        );
        let r = call(
            &t,
            r#"{"action":"create","name":"x","description":"d","body":"b"}"#,
        )
        .await
        .unwrap();
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            "Created managed skill \"x\" (managed-skills/x/SKILL.md). However, refreshing active skills failed: disk"
        );
        assert!(store.root().join("x/SKILL.md").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manage_skill_permissions_always_ask_and_not_read_only() {
        let dir = mk_temp("ms-perm");
        let t = manage_skill_tool(
            Arc::new(ManagedSkillStore::new(dir.join("managed-skills"))),
            None,
            None,
        );
        let input = raw(r#"{"action":"delete","name":"x"}"#);
        let d = t.check_permissions(&Ctx::background(), &input, &PermissionContext::default());
        assert_eq!(d.behavior, Behavior::Ask);
        assert_eq!(d.message, "approve writing managed skill?");
        assert!(!t.is_read_only(&input));
        assert!(!t.is_concurrency_safe(&input));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn manage_skill_update_and_delete_messages() {
        let dir = mk_temp("ms-upd");
        let store = Arc::new(ManagedSkillStore::new(dir.join("managed-skills")));
        let t = manage_skill_tool(Arc::clone(&store), None, None);
        let r = call(
            &t,
            r#"{"action":"create","name":"x","description":"d","body":"b"}"#,
        )
        .await
        .unwrap();
        assert!(!r.is_error, "{}", r.flatten());
        let r = call(
            &t,
            r#"{"action":"update","name":"x","description":"d2","body":"b2"}"#,
        )
        .await
        .unwrap();
        assert!(!r.is_error);
        assert_eq!(
            r.flatten(),
            "Updated managed skill \"x\" (managed-skills/x/SKILL.md)."
        );
        let r = call(&t, r#"{"action":"delete","name":"x"}"#).await.unwrap();
        assert!(!r.is_error);
        assert_eq!(r.flatten(), "Deleted managed skill \"x\".");
        assert!(!store.root().join("x").exists());

        let r = call(
            &t,
            r#"{"action":"update","name":"x","description":"d","body":"b"}"#,
        )
        .await
        .unwrap();
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            "Managed skill \"x\" does not exist; use action \"create\" instead."
        );
        let r = call(&t, r#"{"action":"delete","name":"x"}"#).await.unwrap();
        assert!(r.is_error);
        assert_eq!(r.flatten(), "Managed skill \"x\" does not exist.");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn learn_permission_matrix() {
        let dir = mk_temp("learn-perm");
        let store = Arc::new(ManagedSkillStore::new(dir.join("managed-skills")));
        let ctx = Ctx::background();
        let pc = PermissionContext::default();

        // Local backend: every learn needs write approval.
        let local = learn_tool(local_backend(&dir), Arc::clone(&store), None, None, None);
        let input = raw(r#"{"memory":"m"}"#);
        assert_eq!(
            local.check_permissions(&ctx, &input, &pc).behavior,
            Behavior::Ask
        );
        assert!(!local.is_read_only(&input));

        // Nemo-like backend: project memory-only is read-level; global / skill / malformed ask.
        let stub = Arc::new(StubBackend::default());
        let backend: Arc<dyn MemoryBackend> = stub.clone();
        let t = learn_tool(backend, Arc::clone(&store), None, None, None);
        for (input, ask) in [
            (r#"{"memory":"m"}"#, false),
            (r#"{"memory":"m","scope":"project"}"#, false),
            (r#"{"memory":"m","scope":"bogus"}"#, false),
            (r#"{"memory":"m","scope":"global"}"#, true),
            (
                r#"{"memory":"m","skill":{"action":"create","name":"a","description":"d","body":"b"}}"#,
                true,
            ),
            ("[1]", true),
        ] {
            let r = raw(input);
            let want = if ask { Behavior::Ask } else { Behavior::Allow };
            assert_eq!(t.check_permissions(&ctx, &r, &pc).behavior, want, "{input}");
            assert_eq!(t.is_read_only(&r), !ask, "{input}");
        }

        // Approval falls back to project for a bad scope, but the call itself rejects it.
        let r = call(&t, r#"{"memory":"m","scope":"bogus"}"#).await.unwrap();
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            r#"invalid memory scope "bogus" (expected "project" or "global")"#
        );
        assert!(stub.saved.lock().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn schema_has_scope(t: &Tool) -> bool {
        t.input_schema()
            .and_then(|s| s.get("properties"))
            .and_then(|p| p.get("scope"))
            .is_some()
    }

    #[test]
    fn learn_schema_scope_only_when_global_supported() {
        let dir = mk_temp("learn-schema");
        let store = Arc::new(ManagedSkillStore::new(dir.join("managed-skills")));
        let local = learn_tool(local_backend(&dir), Arc::clone(&store), None, None, None);
        assert!(!schema_has_scope(&local));
        let stub: Arc<dyn MemoryBackend> = Arc::new(StubBackend::default());
        assert!(schema_has_scope(&learn_tool(stub, store, None, None, None)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn learn_skill_partial_failure_messages() {
        let dir = mk_temp("learn-partial");
        let store = Arc::new(ManagedSkillStore::new(dir.join("managed-skills")));
        let stub = Arc::new(StubBackend::default());
        let backend: Arc<dyn MemoryBackend> = stub.clone();
        let t = learn_tool(
            backend,
            Arc::clone(&store),
            Some(authored_registry(&dir, "authored-x")),
            Some("s1".into()),
            Some("/proj".into()),
        );

        let r = call(
            &t,
            r#"{"memory":"m1","skill":{"action":"create","name":"Bad Name","description":"d","body":"b"}}"#,
        )
        .await
        .unwrap();
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            r#"SUM, but the managed skill could not be written: Invalid skill name "Bad Name": must match ^[a-z0-9][a-z0-9-]{0,63}$ (kebab-case)."#
        );

        let r = call(
            &t,
            r#"{"memory":"m2","skill":{"action":"create","name":"Authored-X","description":"d","body":"b"}}"#,
        )
        .await
        .unwrap();
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            "SUM, but managed skill \"authored-x\" was not created because an active user-authored skill shadows it."
        );
        assert!(!store.root().join("authored-x").exists());

        let r = call(
            &t,
            r#"{"memory":"m3","skill":{"action":"delete","name":"x","description":"d","body":"b"}}"#,
        )
        .await
        .unwrap();
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            r#"SUM, but the managed skill could not be written: invalid skill action "delete" (expected "create" or "update")."#
        );

        let saved = stub.saved.lock().unwrap();
        let memories: Vec<&str> = saved.iter().map(|r| r.memory.as_str()).collect();
        assert_eq!(
            memories,
            ["m1", "m2", "m3"],
            "lesson persisted before skill write"
        );
        assert_eq!(saved[0].session_id.as_deref(), Some("s1"));
        assert_eq!(saved[0].cwd.as_deref(), Some("/proj"));
        drop(saved);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn learn_without_skill_returns_summary_only() {
        let dir = mk_temp("learn-plain");
        let store = Arc::new(ManagedSkillStore::new(dir.join("managed-skills")));
        let stub = Arc::new(StubBackend::default());
        let backend: Arc<dyn MemoryBackend> = stub.clone();
        let t = learn_tool(backend, store, None, None, None);
        let r = call(&t, r#"{"memory":"m","context":"c","scope":"global"}"#)
            .await
            .unwrap();
        assert!(!r.is_error);
        assert_eq!(r.flatten(), "SUM");
        let saved = stub.saved.lock().unwrap();
        assert_eq!(saved[0].scope, MemoryScope::Global);
        assert_eq!(saved[0].context.as_deref(), Some("c"));
        drop(saved);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
