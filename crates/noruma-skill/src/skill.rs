//! Named reusable instruction packages (`SKILL.md` files with YAML frontmatter), registry,
//! and the `Skill` tool.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use noruma_llm::context::{Ctx, errorf};
use noruma_llm::skillmsg::skill_invocation_message;
use noruma_llm::types::text_block;
use noruma_permission::pipeline::{self as permission, Context as PermissionContext};
use noruma_tool::schema::{Value, any_strings, map, prop, s};
use noruma_tool::sys;
use noruma_tool::tool::{Spec, Tool, ToolResult, build, errorf as tool_errorf, run_fn};
use serde::Deserialize;
use serde_json::value::RawValue;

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
    pub dir: PathBuf,
}

/// Callback run when a skill is invoked; non-empty return value is appended to the tool result.
pub type OnInvoke = Arc<dyn Fn(&Skill) -> String + Send + Sync>;

#[derive(Default)]
struct Inner {
    order: Vec<String>,
    by_name: HashMap<String, Skill>,
    on_invoke: Option<OnInvoke>,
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
    pub fn new(skills: impl IntoIterator<Item = Skill>) -> Registry {
        let r = Registry::default();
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

    pub fn get(&self, name: &str) -> Option<Skill> {
        self.lock().by_name.get(name).cloned()
    }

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

    pub fn on_invoke(&self) -> Option<OnInvoke> {
        self.lock().on_invoke.clone()
    }

    fn names(&self) -> Vec<String> {
        let mut out = self.lock().order.clone();
        out.sort();
        out
    }

    /// Renders the available-skills block (`\n- name: description` per skill), degrading to names
    /// only once the 8000-byte budget is exceeded.
    pub fn listing(&self) -> String {
        let mut b = String::new();
        let mut used = 0;
        let mut names_only = false;
        for s in self.list() {
            let desc_src = if s.description.is_empty() {
                s.when_to_use.as_str()
            } else {
                s.description.as_str()
            };
            let desc = if desc_src.len() > MAX_SKILL_DESC_CHARS {
                let cut = desc_src
                    .char_indices()
                    .take_while(|(i, c)| *i + c.len_utf8() <= MAX_SKILL_DESC_CHARS)
                    .last()
                    .map_or(0, |(i, c)| i + c.len_utf8());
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
            read_only: Some(Arc::new(|_: &RawValue| true)),
            concurrent: Some(Arc::new(|_: &RawValue| false)),
            permissions: Some(Arc::new(|_: &Ctx, _: &RawValue, _: &PermissionContext| {
                permission::allowed()
            })),
            run: run_fn(move |_, input, _| {
                let out = r.invoke(input);
                Box::pin(async move { out })
            }),
            raw_input: false,
        })
    }

    fn invoke(&self, input: &RawValue) -> Result<ToolResult, noruma_llm::context::Error> {
        let inp: InvokeIn = serde_json::from_str(input.get()).map_err(|e| errorf(e.to_string()))?;
        let Some(s) = self.get(&inp.name) else {
            return Ok(tool_errorf(format!(
                "Error: unknown skill {:?}. Available: {}",
                inp.name,
                self.names().join(", ")
            )));
        };
        let dir_str = s.dir.to_string_lossy();
        let mut body = if dir_str.is_empty() {
            s.instructions.clone()
        } else {
            s.instructions.replace("${SKILL_DIR}", &dir_str)
        };
        if !inp.args.trim().is_empty() {
            body.push_str("\n\n## Additional context from the caller\n\n");
            body.push_str(&inp.args);
        }
        let invocation = skill_invocation_message(&s.name, &dir_str, &body);
        let mut ack = format!(
            "Skill {:?} loaded. Its instructions were added to the conversation as a separate guidance message — follow them.",
            s.name
        );
        if let Some(f) = self.on_invoke() {
            let extra = f(&s);
            if !extra.is_empty() {
                ack.push_str("\n\n");
                ack.push_str(&extra);
            }
        }
        Ok(ToolResult {
            content: vec![text_block(ack)],
            is_error: false,
            extra: vec![invocation],
        })
    }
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
}

#[derive(Deserialize, Default)]
#[serde(untagged)]
enum StringOrList {
    #[default]
    None,
    One(String),
    Many(Vec<String>),
}

impl StringOrList {
    fn into_option(self) -> Option<Vec<String>> {
        match self {
            StringOrList::None => None,
            StringOrList::One(s) if s.is_empty() => None,
            StringOrList::One(s) => Some(vec![s]),
            StringOrList::Many(v) => Some(v),
        }
    }
}

/// Loads skills from `dir` (sorted by entry name): subdirectories holding `SKILL.md` or `.md` files.
pub fn load_dir(dir: &Path) -> Result<Registry, String> {
    let r = Registry::default();
    let (entries, err) = sys::read_dir(dir);
    if let Some(e) = err {
        return Err(sys::path_error("open", dir, &e));
    }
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
            s.name = e.name.strip_suffix(".md").unwrap_or(&e.name).to_owned();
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
            }
        }
    }
    sk.instructions = body.trim().to_owned();
    sk
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;

    use super::*;

    fn call(t: &Tool, input: &str) -> ToolResult {
        let ctx = Ctx::background();
        let raw = RawValue::from_string(input.to_owned()).expect("valid json");
        block_on(t.call(&ctx, &raw, None)).expect("the input decodes")
    }

    #[test]
    fn tool_returns_instructions() {
        let r = Registry::new([Skill {
            name: "release".into(),
            description: "cut a release".into(),
            when_to_use: "when the user wants to ship a version".into(),
            instructions: "1. bump version\n2. tag\n3. push".into(),
            ..Skill::default()
        }]);
        let t = r.tool();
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
}
