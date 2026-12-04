//! Named reusable instruction packages (`SKILL.md` files with YAML frontmatter), registry,
//! and the `Skill` tool.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use noruma_llm::skillmsg::skill_invocation_message;
use noruma_llm::types::{ContentBlock, Message};
use noruma_tool::error::{Result as ToolCallResult, ToolError};
use noruma_tool::schema::{Value, any_strings, map, prop, s};
use noruma_tool::sys;
use noruma_tool::tool::{
    Spec, Tool, ToolResult, allow_read_only, always, build, constant, error_result, run_fn,
};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::discovery::{SkillProviderKind, SkillSourceMeta};
use crate::error::{Result, SkillError};

/// Minimum interval between automatic live skill rediscoveries on unknown skill lookup.
const REDISCOVER_THROTTLE: Duration = Duration::from_secs(2);

/// Callback run to rediscover skills on demand (e.g. when a newly learned skill is invoked).
pub type RediscoverFn = Arc<dyn Fn() -> Vec<Skill> + Send + Sync>;

/// One invokable skill package.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub license: String,
    pub compatibility: String,
    pub when_to_use: String,
    pub instructions: String,
    pub mcps: Option<Vec<String>>,
    /// Manual-only: loaded and invokable by exact name (`Skill` tool, `/skill:<name>`, TTSR rule
    /// `skills`), but left out of the model-facing listing. Set by frontmatter `hide: true` /
    /// `disable-model-invocation: true` or by `SkillDiscoveryOptions::manual_skills`.
    pub hide: bool,
    pub dir: PathBuf,
    /// Provenance metadata populated by [`crate::discovery::discover`].
    pub source: SkillSourceMeta,
}

impl Skill {
    /// Returns `true` when this skill originated from the isolated `managed-skills` directory.
    #[must_use]
    pub const fn is_managed(&self) -> bool {
        matches!(self.source.provider, SkillProviderKind::Managed)
    }
}

/// Callback run when a skill is invoked; non-empty return value is appended to the tool result.
pub type OnInvoke = Arc<dyn Fn(&Skill) -> String + Send + Sync>;

#[derive(Default)]
struct Inner {
    order: Vec<String>,
    by_name: HashMap<String, Skill>,
    on_invoke: Option<OnInvoke>,
    rediscover: Option<RediscoverFn>,
    last_rediscover: Option<Instant>,
}

/// Thread-safe name-indexed set of skills.
#[derive(Clone, Default)]
pub struct Registry {
    inner: Arc<Mutex<Inner>>,
}

impl std::fmt::Debug for Registry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Registry")
            .field("order", &self.lock().order)
            .finish()
    }
}

const MAX_SKILL_LISTING_CHARS: usize = 8000;
const MAX_SKILL_DESC_CHARS: usize = 500;

impl Registry {
    /// Creates a registry pre-populated with `skills`.
    #[must_use]
    pub fn new(skills: impl IntoIterator<Item = Skill>) -> Self {
        let r = Self::default();
        for s in skills {
            r.add(s);
        }
        r
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .expect("no code panics while holding the registry lock")
    }

    pub fn add(&self, s: Skill) {
        let mut g = self.lock();
        if !g.by_name.contains_key(&s.name) {
            g.order.push(s.name.clone());
        }
        g.by_name.insert(s.name.clone(), s);
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<Skill> {
        self.lock().by_name.get(name).cloned()
    }

    #[must_use]
    pub fn list(&self) -> Vec<Skill> {
        let g = self.lock();
        g.order
            .iter()
            .filter_map(|n| g.by_name.get(n).cloned())
            .collect()
    }

    pub fn set_on_invoke(&self, f: Option<OnInvoke>) {
        self.lock().on_invoke = f;
    }

    #[must_use]
    pub fn on_invoke(&self) -> Option<OnInvoke> {
        self.lock().on_invoke.clone()
    }

    /// Replaces the entire skill set atomically (used by hot `refresh_skills`).
    pub fn replace_all(&self, skills: impl IntoIterator<Item = Skill>) {
        let mut g = self.lock();
        g.order.clear();
        g.by_name.clear();
        for s in skills {
            if !g.by_name.contains_key(&s.name) {
                g.order.push(s.name.clone());
            }
            g.by_name.insert(s.name.clone(), s);
        }
    }

    /// Returns `true` if an active **non-managed** (authored) skill currently owns `name`.
    #[must_use]
    pub fn has_authored(&self, name: &str) -> bool {
        let target = name.trim().to_ascii_lowercase();
        self.lock()
            .by_name
            .values()
            .any(|s| !s.is_managed() && s.name.to_ascii_lowercase() == target)
    }

    /// Installs an optional live rediscovery hook triggered (at most once every 2s) when
    /// invoking an unknown skill name.
    pub fn set_rediscover(&self, f: Option<RediscoverFn>) {
        let mut g = self.lock();
        g.rediscover = f;
        g.last_rediscover = None;
    }

    fn maybe_rediscover(&self) -> bool {
        let hook = {
            let mut g = self.lock();
            let Some(f) = g.rediscover.clone() else {
                return false;
            };
            let now = Instant::now();
            if g.last_rediscover
                .is_some_and(|prev| now.duration_since(prev) < REDISCOVER_THROTTLE)
            {
                return false;
            }
            g.last_rediscover = Some(now);
            f
        };
        let refreshed = hook();
        self.replace_all(refreshed);
        true
    }

    /// Sorted names of the skills visible to the model (manual-only skills excluded).
    fn names(&self) -> Vec<String> {
        let g = self.lock();
        let mut out: Vec<String> = g
            .order
            .iter()
            .filter(|n| g.by_name.get(*n).is_some_and(|s| !s.hide))
            .cloned()
            .collect();
        out.sort();
        out
    }

    /// Renders the available-skills block (`\n- name: description` per skill), degrading to names
    /// only once the 8000-byte budget is exceeded. Manual-only (`hide`) skills are omitted.
    #[must_use]
    pub fn listing(&self) -> String {
        let mut b = String::new();
        let mut used = 0;
        let mut names_only = false;
        let visible = self.list().into_iter().filter(|s| !s.hide);
        for s in visible {
            let desc_src = if s.description.is_empty() {
                s.when_to_use.as_str()
            } else {
                s.description.as_str()
            };
            let desc = if desc_src.len() > MAX_SKILL_DESC_CHARS {
                let cut = desc_src.floor_char_boundary(MAX_SKILL_DESC_CHARS);
                format!("{}…", &desc_src[..cut])
            } else {
                desc_src.to_owned()
            };
            let mut line = format!("\n- {}", s.name);
            if !names_only {
                let full = format!("{line}: {desc}");
                if used + full.len() > MAX_SKILL_LISTING_CHARS {
                    names_only = true;
                } else {
                    line = full;
                }
            }
            used += line.len();
            b.push_str(&line);
        }
        b
    }

    /// Builds the `Skill` tool bound to this registry.
    #[must_use]
    pub fn tool(&self) -> Tool {
        let prompt = format!("Available skills:{}", self.listing());
        let r = self.clone();
        build(Spec {
            name: "Skill".into(),
            description: "Invokes a named skill — a reusable procedure — and returns its step-by-step instructions for you to follow. Use a skill when the task matches one of the available skills below.".into(),
            prompt,
            schema: Some(map([
                ("type", s("object")),
                (
                    "properties",
                    Value::Object(map([
                        ("name", prop("string", "The skill to invoke.")),
                        ("args", prop("string", "Optional additional context for the skill.")),
                    ])),
                ),
                ("required", any_strings(&["name"])),
            ])),
            read_only: always(),
            concurrent: constant(false),
            permissions: allow_read_only(),
            run: run_fn(move |_, input, _| {
                let out = r.invoke(input);
                Box::pin(async move { out })
            }),
            raw_input: false,
        })
    }

    fn invoke(&self, input: &RawValue) -> ToolCallResult<ToolResult> {
        let inp: InvokeIn = serde_json::from_str(input.get()).map_err(ToolError::Json)?;
        let Some(inv) = self.invoke_named(&inp.name, &inp.args) else {
            return Ok(error_result(format!(
                "Error: unknown skill {:?}. Available: {}",
                inp.name,
                self.names().join(", ")
            )));
        };
        let mut ack = format!(
            "Skill {:?} loaded. Its instructions were added to the conversation as a separate guidance message — follow them.",
            inv.name
        );
        if !inv.notice.is_empty() {
            ack.push_str("\n\n");
            ack.push_str(&inv.notice);
        }
        Ok(ToolResult {
            content: vec![ContentBlock::text(ack)],
            is_error: false,
            extra: vec![inv.message],
        })
    }

    /// Resolves `name` (optional `skill://` prefix; hidden skills included; throttled live
    /// rediscovery on a miss), expands `${SKILL_DIR}`, appends non-blank `args` under
    /// `"## Additional context from the caller"`, and fires `on_invoke`.
    #[must_use]
    pub fn invoke_named(&self, name: &str, args: &str) -> Option<Invocation> {
        let lookup = name.trim().trim_prefix("skill://");
        if lookup.is_empty() {
            return None;
        }
        let s = match self.get(lookup) {
            Some(s) => s,
            None if self.maybe_rediscover() => self.get(lookup)?,
            None => return None,
        };
        let dir_str = s.dir.to_string_lossy();
        let mut body = if dir_str.is_empty() {
            s.instructions.clone()
        } else {
            s.instructions.replace("${SKILL_DIR}", &dir_str)
        };
        if !args.trim().is_empty() {
            body.push_str("\n\n## Additional context from the caller\n\n");
            body.push_str(args);
        }
        let message = skill_invocation_message(&s.name, &dir_str, &body);
        let notice = self.on_invoke().map(|f| f(&s)).unwrap_or_default();
        Some(Invocation {
            name: s.name,
            message,
            notice,
        })
    }
}

/// A resolved skill invocation: the guidance message to append and the `on_invoke` notice.
#[derive(Clone, Debug, PartialEq)]
pub struct Invocation {
    pub name: String,
    pub message: Message,
    /// `on_invoke` output; empty when none.
    pub notice: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct InvokeIn {
    name: String,
    args: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Frontmatter {
    name: String,
    description: String,
    license: String,
    compatibility: String,
    #[serde(rename = "whenToUse")]
    when_to_use: String,
    #[serde(rename = "when_to_use", alias = "when-to-use")]
    when_to_use_us: String,
    mcps: StringOrList,
    mcp: StringOrList,
    hide: bool,
    #[serde(
        rename = "disable-model-invocation",
        alias = "disableModelInvocation",
        alias = "disable_model_invocation"
    )]
    disable_model_invocation: bool,
}

#[derive(Default)]
struct StringOrList(Option<Vec<String>>);

fn parse_list(v: &str) -> Option<Vec<String>> {
    let v = v.trim().trim_prefix('[').trim_suffix(']');
    let out: Vec<String> = v
        .split(',')
        .map(|p| p.trim().trim_matches(['"', '\'', ' ']).trim())
        .filter(|p| !p.is_empty())
        .map(str::to_owned)
        .collect();
    if out.is_empty() { None } else { Some(out) }
}

impl<'de> Deserialize<'de> for StringOrList {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let val = serde_norway::Value::deserialize(deserializer)?;
        let parsed = match val {
            serde_norway::Value::String(s) => parse_list(&s),
            serde_norway::Value::Sequence(seq) => {
                let mut out = Vec::with_capacity(seq.len());
                let mut all_str = true;
                for item in seq {
                    match item {
                        serde_norway::Value::String(s) => {
                            let trimmed = s.trim();
                            if !trimmed.is_empty() {
                                out.push(trimmed.to_owned());
                            }
                        }
                        _ => {
                            all_str = false;
                            break;
                        }
                    }
                }
                if all_str && !out.is_empty() {
                    Some(out)
                } else {
                    None
                }
            }
            // Match legacy YAML tolerance: unparseable values leave `mcps` unset
            // rather than failing deserialization of the entire frontmatter block.
            _ => None,
        };
        Ok(StringOrList(parsed))
    }
}

impl StringOrList {
    fn into_option(self) -> Option<Vec<String>> {
        self.0
    }
}

/// Loads skills from `dir` (sorted by entry name): subdirectories holding `SKILL.md` or `.md` files.
pub fn load_dir(dir: &Path) -> Result<Registry> {
    let r = Registry::default();
    let entries = sys::read_dir(dir).map_err(|e| SkillError::path_io("open", dir, e))?;
    for e in entries {
        let path = if e.is_dir {
            let p = dir.join(&e.name).join("SKILL.md");
            if sys::stat(&p).is_err() {
                continue;
            }
            p
        } else if e.name.ends_with(".md") {
            dir.join(&e.name)
        } else {
            continue;
        };
        let Ok(data) = sys::read_file(&path) else {
            continue;
        };
        let text = String::from_utf8_lossy(&data);
        let mut s = parse(&text);
        if s.name.is_empty() {
            s.name = e.name.trim_suffix(".md").to_owned();
        }
        s.dir = if e.is_dir {
            dir.join(&e.name)
        } else {
            dir.to_path_buf()
        };
        r.add(s);
    }
    Ok(r)
}

/// Parses YAML frontmatter (via `serde_norway`) and trimmed body. Malformed frontmatter drops
/// every field while still returning the body.
#[must_use]
pub fn parse(s: &str) -> Skill {
    let mut sk = Skill::default();
    let mut body = s;
    if let Some(after) = s.strip_prefix("---") {
        let rest = after.trim_start_matches(['\r', '\n']);
        if let Some(i) = rest.find("\n---") {
            let head = &rest[..i];
            body = rest[i + 4..].trim_start_matches(['-', '\r', '\n']);
            if let Ok(fm) = serde_norway::from_str::<Frontmatter>(head) {
                sk.name = fm.name;
                sk.description = fm.description;
                sk.license = fm.license;
                sk.compatibility = fm.compatibility;
                sk.when_to_use = if fm.when_to_use.is_empty() {
                    fm.when_to_use_us
                } else {
                    fm.when_to_use
                };
                sk.mcps = fm.mcps.into_option().or_else(|| fm.mcp.into_option());
                sk.hide = fm.hide || fm.disable_model_invocation;
            }
        }
    }
    sk.instructions = body.trim().to_owned();
    sk
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;
    use noruma_llm::context::Ctx;
    use noruma_permission::pipeline::Context as PermissionContext;

    use super::*;

    fn call(t: &Tool, input: &str) -> ToolResult {
        let ctx = Ctx::background();
        let raw = RawValue::from_string(input.to_owned()).expect("valid json");
        block_on(t.call(&ctx, &raw, None)).expect("the input decodes")
    }

    #[test]
    fn tool_returns_instructions_and_allows_permissions() {
        let r = Registry::new([Skill {
            name: "release".into(),
            description: "cut a release".into(),
            when_to_use: "when the user wants to ship a version".into(),
            instructions: "1. bump version\n2. tag\n3. push".into(),
            ..Skill::default()
        }]);
        let t = r.tool();
        let empty = RawValue::from_string("{}".to_owned()).unwrap();
        assert!(t.is_read_only(&empty));
        assert!(!t.is_concurrency_safe(&empty));
        assert!(
            t.check_permissions(&Ctx::background(), &empty, &PermissionContext::default())
                .is_allow()
        );
        assert!(
            t.prompt().contains("release: cut a release"),
            "{}",
            t.prompt()
        );
        let res = call(&t, r#"{"name":"release","args":"v2.0"}"#);
        assert!(res.flatten().contains("loaded"));
        assert_eq!(res.extra.len(), 1);
        let body = res.extra[0].text();
        assert!(
            body.contains("1. bump version") && body.contains("v2.0"),
            "{body}"
        );
        assert_eq!(
            noruma_llm::skillmsg::skill_invocation_name(&res.extra[0]).as_deref(),
            Some("release")
        );
        assert!(call(&t, r#"{"name":"nope"}"#).is_error);
        let bad = RawValue::from_string("[1]".to_owned()).unwrap();
        assert!(matches!(
            block_on(t.call(&Ctx::background(), &bad, None)),
            Err(ToolError::Json(_))
        ));
    }

    #[test]
    fn load_dir_reads_subdirs_and_markdown_and_reports_missing_dir() {
        let root = std::env::temp_dir().join(format!("noruma-skill-load-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let missing = root.join("does-not-exist");
        assert!(matches!(
            load_dir(&missing),
            Err(SkillError::PathIo { op: "open", .. })
        ));

        let sub = root.join("deploy");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(
            sub.join("SKILL.md"),
            "---\nname: deploy\ndescription: ship\n---\nrun deploy\n",
        )
        .unwrap();
        std::fs::write(root.join("quick.md"), "plain body").unwrap();
        let reg = load_dir(&root).expect("load_dir");
        assert_eq!(reg.get("deploy").unwrap().instructions, "run deploy");
        assert_eq!(reg.get("quick").unwrap().instructions, "plain body");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn on_invoke_appends_and_fires() {
        let reg = Registry::new([Skill {
            name: "browsing".into(),
            description: "d".into(),
            instructions: "do it".into(),
            mcps: Some(vec!["browser".into()]),
            ..Skill::default()
        }]);
        let t = reg.tool();
        let fired = Arc::new(Mutex::new(Vec::new()));
        let f = Arc::clone(&fired);
        reg.set_on_invoke(Some(Arc::new(move |s: &Skill| {
            f.lock().expect("test lock").push(s.name.clone());
            format!("UNLOCKED:{}", s.mcps.clone().unwrap_or_default().join(","))
        })));
        let txt = call(&t, r#"{"name":"browsing"}"#).flatten();
        assert_eq!(
            *fired.lock().expect("test lock"),
            vec!["browsing".to_owned()]
        );
        assert!(txt.contains("UNLOCKED:browser"), "{txt}");
    }

    #[test]
    fn listing_budget_degrades_to_names_only() {
        let r = Registry::default();
        for i in 0..100u8 {
            let name = format!(
                "skill{}{}",
                char::from(b'A' + i % 26),
                char::from(b'0' + i / 26)
            );
            r.add(Skill {
                name,
                description: "d".repeat(400),
                ..Skill::default()
            });
        }
        let list = r.tool().prompt().to_owned();
        assert!(
            list.len() <= MAX_SKILL_LISTING_CHARS + 2000,
            "listing not bounded: {}",
            list.len()
        );
        for s in r.list() {
            let needle = format!("- {}", s.name);
            assert!(list.contains(&needle), "{needle} dropped from the listing");
        }
    }

    #[test]
    fn listing_cuts_on_char_boundary() {
        let mut desc = "x".repeat(499);
        desc.push('é');
        let r = Registry::new([Skill {
            name: "a".into(),
            description: desc,
            ..Skill::default()
        }]);
        assert!(r.listing().ends_with("x…"));
    }

    #[test]
    fn parse_frontmatter() {
        let sk = parse(
            "---\nname: deploy\ndescription: \"ship it: fast and safe\"\nwhenToUse: |\n  line one\n  line two\nmcps:\n  - browser\n  - nmap\n---\nBody here.",
        );
        assert_eq!(sk.description, "ship it: fast and safe");
        assert_eq!(sk.when_to_use, "line one\nline two\n");
        assert_eq!(sk.mcps, Some(vec!["browser".into(), "nmap".into()]));
        assert_eq!(sk.instructions, "Body here.");
        let sk = parse("---\n: : : not valid\n\t- bad indent\n---\nStill loads.");
        assert_eq!(sk.instructions, "Still loads.");
        assert_eq!(parse("---\nname: d\n---\nbody").mcps, None);
    }

    #[test]
    fn parse_mcps_comma_list_and_invalid_type_tolerance() {
        assert_eq!(
            parse("---\nname: a\nmcps: browser\n---\nbody").mcps,
            Some(vec!["browser".into()])
        );
        assert_eq!(
            parse("---\nname: b\nmcps: browser, nmap\n---\nbody").mcps,
            Some(vec!["browser".into(), "nmap".into()])
        );
        assert_eq!(
            parse("---\nname: c\nmcps: [browser, \"nmap\"]\n---\nbody").mcps,
            Some(vec!["browser".into(), "nmap".into()])
        );
        assert_eq!(
            parse("---\nname: d\nmcps: \"[browser, 'nmap']\"\n---\nbody").mcps,
            Some(vec!["browser".into(), "nmap".into()])
        );
        assert_eq!(parse("---\nname: e\nmcps: []\n---\nbody").mcps, None);
        let sk = parse("---\nname: keep-me\ndescription: intact\nmcps: 123\n---\nBody");
        assert_eq!(sk.name, "keep-me");
        assert_eq!(sk.description, "intact");
        assert_eq!(sk.mcps, None);
        assert_eq!(sk.instructions, "Body");
    }

    #[test]
    fn parse_hide_keys() {
        for key in [
            "hide",
            "disable-model-invocation",
            "disableModelInvocation",
            "disable_model_invocation",
        ] {
            let sk = parse(&format!("---\nname: d\n{key}: true\n---\nbody"));
            assert!(sk.hide, "{key}");
        }
        assert!(!parse("---\nname: d\n---\nbody").hide);
    }

    #[test]
    fn hidden_skill_unlisted_but_invokable() {
        let r = Registry::new([
            Skill {
                name: "a".into(),
                description: "visible".into(),
                instructions: "a steps".into(),
                ..Skill::default()
            },
            Skill {
                name: "b".into(),
                description: "manual".into(),
                instructions: "b steps".into(),
                hide: true,
                ..Skill::default()
            },
        ]);
        let t = r.tool();
        assert!(t.prompt().contains("- a"), "{}", t.prompt());
        assert!(!t.prompt().contains("- b"), "{}", t.prompt());
        let res = call(&t, r#"{"name":"b"}"#);
        assert!(!res.is_error, "{}", res.flatten());
        assert!(res.extra[0].text().contains("b steps"));
        assert_eq!(
            call(&t, r#"{"name":"zzz"}"#).flatten(),
            r#"Error: unknown skill "zzz". Available: a"#
        );
        assert!(r.invoke_named("  ", "").is_none());
        let inv = r.invoke_named("skill://b", "ctx").expect("hidden resolves");
        assert_eq!(inv.name, "b");
        assert!(inv.message.text().contains("ctx"));
    }

    #[test]
    fn has_authored_and_throttled_rediscover() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let reg = Registry::new([
            Skill {
                name: "authored".into(),
                description: "a".into(),
                instructions: "run authored".into(),
                source: SkillSourceMeta {
                    provider: SkillProviderKind::Native,
                    scope: "project".into(),
                    path: PathBuf::from("/tmp/authored/SKILL.md"),
                },
                ..Skill::default()
            },
            Skill {
                name: "auto-one".into(),
                description: "m".into(),
                instructions: "run managed".into(),
                source: SkillSourceMeta {
                    provider: SkillProviderKind::Managed,
                    scope: "managed".into(),
                    path: PathBuf::from("/tmp/managed/auto-one/SKILL.md"),
                },
                ..Skill::default()
            },
        ]);
        assert!(reg.has_authored("authored"));
        assert!(!reg.has_authored("auto-one"));

        let calls = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&calls);
        reg.set_rediscover(Some(Arc::new(move || {
            c.fetch_add(1, Ordering::SeqCst);
            vec![Skill {
                name: "newly-minted".into(),
                description: "fresh".into(),
                instructions: "do fresh steps".into(),
                source: SkillSourceMeta {
                    provider: SkillProviderKind::Managed,
                    scope: "managed".into(),
                    path: PathBuf::from("/tmp/managed/newly-minted/SKILL.md"),
                },
                ..Skill::default()
            }]
        })));
        let t = reg.tool();
        let res = call(&t, r#"{"name":"skill://newly-minted"}"#);
        assert!(!res.is_error, "{}", res.flatten());
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Second unknown lookup immediately after is throttled (within 2s).
        let res2 = call(&t, r#"{"name":"still-missing"}"#);
        assert!(res2.is_error);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}
