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
    /// Held while the rediscovery hook runs, so a concurrent miss waits for its result.
    rediscovering: Arc<Mutex<()>>,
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

    fn maybe_rediscover(&self) {
        let _running = self
            .rediscovering
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hook = {
            let mut g = self.lock();
            let Some(f) = g.rediscover.clone() else {
                return;
            };
            let now = Instant::now();
            if g.last_rediscover
                .is_some_and(|prev| now.duration_since(prev) < REDISCOVER_THROTTLE)
            {
                return;
            }
            g.last_rediscover = Some(now);
            f
        };
        let refreshed = hook();
        self.replace_all(refreshed);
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
            None => {
                self.maybe_rediscover();
                self.get(lookup)?
            }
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

/// Frontmatter fields by key. Values keep their YAML type: a field of an unexpected type is read
/// as far as it makes sense and never costs the other fields.
struct Frontmatter(serde_norway::Mapping);

impl Frontmatter {
    /// Parses `head` as YAML, or line by line when it is not valid YAML (an unquoted `: ` inside a
    /// description is the usual case).
    fn parse(head: &str) -> Self {
        match serde_norway::from_str::<serde_norway::Value>(head) {
            Ok(serde_norway::Value::Mapping(m)) => Self(m),
            Ok(_) => Self(serde_norway::Mapping::new()),
            Err(_) => Self(scalar_lines(head)),
        }
    }

    /// The first of `keys` holding a scalar, as text; empty when none does.
    fn text(&self, keys: &[&str]) -> String {
        keys.iter()
            .filter_map(|k| match self.0.get(*k)? {
                serde_norway::Value::String(s) => Some(s.clone()),
                serde_norway::Value::Number(n) => Some(n.to_string()),
                serde_norway::Value::Bool(b) => Some(b.to_string()),
                _ => None,
            })
            .find(|s| !s.is_empty())
            .unwrap_or_default()
    }

    /// Whether any of `keys` is switched on; YAML 1.1 spellings and quoted booleans count.
    fn flag(&self, keys: &[&str]) -> bool {
        matches!(
            self.text(keys).trim().to_ascii_lowercase().as_str(),
            "true" | "yes" | "on" | "1"
        )
    }

    /// The first of `keys` holding a list of strings, or a comma-separated string.
    fn list(&self, keys: &[&str]) -> Option<Vec<String>> {
        keys.iter().find_map(|k| match self.0.get(*k)? {
            serde_norway::Value::String(s) => parse_list(s),
            serde_norway::Value::Sequence(seq) => {
                let items: Option<Vec<&str>> =
                    seq.iter().map(serde_norway::Value::as_str).collect();
                let out: Vec<String> = items?
                    .into_iter()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
                (!out.is_empty()).then_some(out)
            }
            _ => None,
        })
    }
}

/// The unindented `key: value` lines of `head`, values unquoted.
fn scalar_lines(head: &str) -> serde_norway::Mapping {
    let mut out = serde_norway::Mapping::new();
    for line in head.lines() {
        if line.starts_with([' ', '\t', '#', '-']) {
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let (key, value) = (key.trim(), value.trim());
        if key.is_empty() || value.is_empty() {
            continue;
        }
        let value = ['"', '\'']
            .iter()
            .find_map(|q| value.strip_prefix(*q)?.strip_suffix(*q))
            .unwrap_or(value);
        out.insert(key.into(), value.into());
    }
    out
}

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

/// Parses YAML frontmatter (via `serde_norway`) and trimmed body. Frontmatter that is not valid
/// YAML still yields its unindented `key: value` lines.
#[must_use]
pub fn parse(s: &str) -> Skill {
    let mut sk = Skill::default();
    let s = s.strip_prefix('\u{feff}').unwrap_or(s);
    let mut body = s;
    if let Some(after) = s.strip_prefix("---")
        && let Some(i) = after.find("\n---")
    {
        // Only the closing line's own dashes belong to the delimiter: the body may start with a
        // list item.
        let rest = after[i + 1..].trim_start_matches('-');
        body = match rest.split_once('\n') {
            Some((line, below)) if line.trim().is_empty() => below,
            _ => rest,
        };
        let fm = Frontmatter::parse(&after[..i]);
        sk.name = fm.text(&["name"]);
        sk.description = fm.text(&["description"]);
        sk.license = fm.text(&["license"]);
        sk.compatibility = fm.text(&["compatibility"]);
        sk.when_to_use = fm.text(&["whenToUse", "when_to_use", "when-to-use"]);
        sk.mcps = fm.list(&["mcps", "mcp"]);
        sk.hide = fm.flag(&["hide"])
            || fm.flag(&[
                "disable-model-invocation",
                "disableModelInvocation",
                "disable_model_invocation",
            ]);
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
    fn odd_field_types_keep_the_other_fields() {
        for field in [
            "compatibility: {os: linux}",
            "license: [a, b]",
            "whenToUse: 3",
            "metadata:\n  version: 1.0",
        ] {
            let sk = parse(&format!("---\nname: n\ndescription: d\n{field}\n---\nbody"));
            assert_eq!((&*sk.name, &*sk.description), ("n", "d"), "{field}");
        }
        for yes in ["yes", "\"true\"", "on", "True"] {
            let sk = parse(&format!(
                "---\nname: n\ndescription: d\ndisable-model-invocation: {yes}\n---\nbody"
            ));
            assert!(sk.hide, "{yes}");
            assert_eq!(sk.description, "d", "{yes}");
        }
        assert!(!parse("---\nname: n\nhide: no\n---\nbody").hide);
    }

    #[test]
    fn invalid_yaml_keeps_its_plain_lines() {
        let sk = parse(
            "---\nname: \"recon\"\ndescription: Use when: a scan is due\nhide: true\n---\nbody",
        );
        assert_eq!(sk.name, "recon");
        assert_eq!(sk.description, "Use when: a scan is due");
        assert!(sk.hide);
        assert_eq!(sk.instructions, "body");
    }

    #[test]
    fn body_and_delimiters() {
        let sk = parse("---\nname: n\n---\n- one\n- two\n");
        assert_eq!(sk.instructions, "- one\n- two");
        let sk = parse("---\r\nname: n\r\n---\r\n\r\n--flag first\r\n");
        assert_eq!(sk.instructions, "--flag first");
        let sk = parse("\u{feff}---\nname: n\n---\nbody");
        assert_eq!((&*sk.name, &*sk.instructions), ("n", "body"));
        assert_eq!(parse("---\n---\nbody").instructions, "body");
    }

    #[test]
    fn concurrent_miss_waits_for_a_running_rediscovery() {
        let reg = Registry::default();
        let (started_tx, started) = std::sync::mpsc::channel();
        reg.set_rediscover(Some(Arc::new(move || {
            started_tx.send(()).expect("test receiver");
            std::thread::sleep(Duration::from_millis(100));
            vec![Skill {
                name: "fresh".into(),
                ..Skill::default()
            }]
        })));
        std::thread::scope(|s| {
            let first = s.spawn(|| reg.invoke_named("fresh", ""));
            started.recv().expect("the hook runs");
            assert!(reg.invoke_named("fresh", "").is_some());
            assert!(first.join().expect("no panic").is_some());
        });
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
