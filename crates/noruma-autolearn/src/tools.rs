//! `manage_skill` and `learn` tools matching `can1357/oh-my-pi` contracts.

use std::sync::Arc;

use noruma_llm::context::{Ctx, Error, errorf as llm_errorf};
use noruma_memory::{LearnedLessonRequest, MemoryBackend, MemoryScope};
use noruma_permission::pipeline::{self as permission, Context as PermissionContext};
use noruma_skill::Registry as SkillRegistry;
use noruma_tool::schema::{Value, any_strings, map, prop, s};
use noruma_tool::tool::{Spec, Tool, build, errorf, run_fn, text};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::managed_skills::{ManagedSkillStore, normalize_skill_name};
use crate::prompts::{render_learn_prompt, render_manage_skill_prompt};

/// Callback invoked by `manage_skill` after a successful FS mutation to hot-reload the active
/// session's `<skills>` catalog.
pub type RefreshSkillsFn = Arc<dyn Fn() -> Result<(), String> + Send + Sync>;

fn unmarshal<T: for<'de> Deserialize<'de>>(input: &RawValue) -> Result<T, Error> {
    serde_json::from_str(input.get()).map_err(|e| llm_errorf(e.to_string()))
}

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
        read_only: Some(Arc::new(|_: &RawValue| false)),
        concurrent: Some(Arc::new(|_: &RawValue| false)),
        permissions: Some(Arc::new(|_: &Ctx, _: &RawValue, _: &PermissionContext| {
            permission::ask_user("approve writing managed skill?")
        })),
        run: run_fn(move |_, input, _| {
            let store = Arc::clone(&store);
            let skills = skills.clone();
            let refresh = refresh_skills.clone();
            Box::pin(async move {
                let a: ManageSkillIn = unmarshal(input)?;
                let action = a.action.trim().to_ascii_lowercase();
                let outcome = match action.as_str() {
                    "create" => {
                        let (Some(desc), Some(body)) = (a.description.as_deref(), a.body.as_deref())
                        else {
                            return Ok(errorf(
                                "\"create\" requires both \"description\" and \"body\".",
                            ));
                        };
                        let norm = match normalize_skill_name(&a.name) {
                            Ok(n) => n,
                            Err(e) => return Ok(errorf(e)),
                        };
                        if skills
                            .as_ref()
                            .is_some_and(|reg| reg.has_authored(&norm))
                        {
                            return Ok(errorf(format!(
                                "Cannot create managed skill \"{norm}\": an active user-authored skill with that name already exists (managed skill would be shadowed)."
                            )));
                        }
                        match store.create(&norm, desc, body).await {
                            Ok(name) => format!(
                                "Created managed skill \"{name}\" (managed-skills/{name}/SKILL.md)."
                            ),
                            Err(e) => return Ok(errorf(e)),
                        }
                    }
                    "update" => {
                        let (Some(desc), Some(body)) = (a.description.as_deref(), a.body.as_deref())
                        else {
                            return Ok(errorf(
                                "\"update\" requires both \"description\" and \"body\".",
                            ));
                        };
                        match store.update(&a.name, desc, body).await {
                            Ok(name) => format!(
                                "Updated managed skill \"{name}\" (managed-skills/{name}/SKILL.md)."
                            ),
                            Err(e) => return Ok(errorf(e)),
                        }
                    }
                    "delete" => match store.delete(&a.name).await {
                        Ok(name) => format!("Deleted managed skill \"{name}\"."),
                        Err(e) => return Ok(errorf(e)),
                    },
                    other => {
                        return Ok(errorf(format!(
                            "Invalid action {other:?}: expected \"create\", \"update\", or \"delete\"."
                        )));
                    }
                };

                if let Some(ref_fn) = refresh
                    && let Err(e) = ref_fn()
                {
                    return Ok(errorf(format!(
                        "{outcome} However, refreshing active skills failed: {e}"
                    )));
                }
                Ok(text(outcome))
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

fn learn_needs_write_approval(backend: &dyn MemoryBackend, input: &RawValue) -> bool {
    let Ok(a) = serde_json::from_str::<LearnIn>(input.get()) else {
        return true;
    };
    if a.skill.is_some() {
        return true;
    }
    let scope = a
        .scope
        .as_deref()
        .and_then(|s| MemoryScope::parse(s).ok())
        .unwrap_or(MemoryScope::Project);
    backend.requires_write_approval_for_learn(scope)
}

/// Builds the `learn` tool (lesson persisted to `backend` strictly BEFORE any optional
/// managed-skill write; dynamic read/write approval; intentionally does NOT call `refresh_skills`
/// so the current session's prompt-cache prefix stays intact).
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
        read_only: Some(Arc::new(move |input: &RawValue| {
            !learn_needs_write_approval(ro_backend.as_ref(), input)
        })),
        concurrent: Some(Arc::new(|_: &RawValue| false)),
        permissions: Some(Arc::new(
            move |_: &Ctx, input: &RawValue, _: &PermissionContext| {
                if learn_needs_write_approval(perm_backend.as_ref(), input) {
                    permission::ask_user("approve storing lesson / writing managed skill?")
                } else {
                    permission::allowed()
                }
            },
        )),
        run: run_fn(move |ctx, input, _| {
            let backend = Arc::clone(&backend);
            let store = Arc::clone(&store);
            let skills = skills.clone();
            let session_id = session_id.clone();
            let cwd = cwd.clone();
            Box::pin(async move {
                let a: LearnIn = unmarshal(input)?;
                let scope = match a.scope.as_deref() {
                    Some(raw) => match MemoryScope::parse(raw) {
                        Ok(s) => s,
                        Err(e) => return Ok(errorf(e)),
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
                    Err(e) => return Ok(errorf(e)),
                };

                // 2. Optional managed-skill mutation (no rollback on partial failure; no refresh_skills).
                let Some(sk) = a.skill else {
                    return Ok(text(lesson.summary));
                };

                let sk_action = sk.action.trim().to_ascii_lowercase();
                match sk_action.as_str() {
                    "create" => {
                        let norm = match normalize_skill_name(&sk.name) {
                            Ok(n) => n,
                            Err(e) => {
                                return Ok(errorf(format!(
                                    "{}, but the managed skill could not be written: {e}",
                                    lesson.summary
                                )));
                            }
                        };
                        if skills
                            .as_ref()
                            .is_some_and(|reg| reg.has_authored(&norm))
                        {
                            return Ok(errorf(format!(
                                "{}, but managed skill \"{norm}\" was not created because an active user-authored skill shadows it.",
                                lesson.summary
                            )));
                        }
                        match store.create(&norm, &sk.description, &sk.body).await {
                            Ok(name) => Ok(text(format!(
                                "{} Created managed skill \"{name}\" (managed-skills/{name}/SKILL.md).",
                                lesson.summary
                            ))),
                            Err(e) => Ok(errorf(format!(
                                "{}, but the managed skill could not be written: {e}",
                                lesson.summary
                            ))),
                        }
                    }
                    "update" => match store.update(&sk.name, &sk.description, &sk.body).await {
                        Ok(name) => Ok(text(format!(
                            "{} Updated managed skill \"{name}\" (managed-skills/{name}/SKILL.md).",
                            lesson.summary
                        ))),
                        Err(e) => Ok(errorf(format!(
                            "{}, but the managed skill could not be written: {e}",
                            lesson.summary
                        ))),
                    },
                    other => Ok(errorf(format!(
                        "{}, but the managed skill could not be written: invalid skill action {other:?} (expected \"create\" or \"update\").",
                        lesson.summary
                    ))),
                }
            })
        }),
        raw_input: false,
    })
}
