//! Ordered, name-indexed tool collection and default toolset.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use noruma_llm::types::ToolSchema;

use super::edit::{EditEnv, EditSettings, edit_tools};
use super::sys::{OsSys, Sys};
use super::tool::{Tool, split_details};

/// Tools in registration order, indexed by name.
#[derive(Default)]
pub struct Registry {
    inner: RwLock<Inner>,
}

#[derive(Default)]
struct Inner {
    order: Vec<String>,
    by_name: HashMap<String, Tool>,
}

impl Registry {
    /// Builds a registry containing `tools`.
    pub fn new(tools: impl IntoIterator<Item = Tool>) -> Registry {
        let r = Registry::default();
        for t in tools {
            r.add(t);
        }
        r
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Inner> {
        self.inner
            .read()
            .expect("no code panics while holding the registry lock")
    }

    /// Registers `t`, replacing any existing tool with the same name in place.
    pub fn add(&self, t: Tool) {
        let mut g = self
            .inner
            .write()
            .expect("no code panics while holding the registry lock");
        let name = t.name().to_owned();
        if !g.by_name.contains_key(&name) {
            g.order.push(name.clone());
        }
        g.by_name.insert(name, t);
    }

    /// Removes every tool whose name fails `keep`.
    pub fn retain(&self, keep: impl Fn(&str) -> bool) {
        let mut g = self
            .inner
            .write()
            .expect("no code panics while holding the registry lock");
        let Inner { order, by_name } = &mut *g;
        order.retain(|n| {
            let ok = keep(n);
            if !ok {
                by_name.remove(n);
            }
            ok
        });
    }

    /// Looks up a tool by name.
    pub fn get(&self, name: &str) -> Option<Tool> {
        self.read().by_name.get(name).cloned()
    }

    /// The registered name that `name` spells another way, when `name` itself is not registered
    /// and exactly one registered name matches; `None` otherwise. Case and word separators do
    /// not count: `NodeDetail` is `node_detail`.
    pub fn respelled(&self, name: &str) -> Option<String> {
        fn letters(name: &str) -> impl Iterator<Item = u8> {
            let bytes = name.bytes().filter(|b| !matches!(b, b'_' | b'-'));
            bytes.map(|b| b.to_ascii_lowercase())
        }
        let g = self.read();
        if g.by_name.contains_key(name) {
            return None;
        }
        let mut hits = g.order.iter().filter(|n| letters(n).eq(letters(name)));
        let first = hits.next()?;
        hits.next().is_none().then(|| first.clone())
    }

    /// All registered tools in registration order.
    pub fn list(&self) -> Vec<Tool> {
        let g = self.read();
        g.order
            .iter()
            .filter_map(|n| g.by_name.get(n).cloned())
            .collect()
    }

    /// Provider-facing tool definitions: the brief of a tool that has one, else its description
    /// with its prompt behind it.
    pub fn schemas(&self) -> Vec<ToolSchema> {
        self.list()
            .iter()
            .map(|t| {
                if let Some(brief) = t.brief() {
                    return ToolSchema {
                        name: t.name().to_owned(),
                        description: brief.description.clone(),
                        input_schema: brief.schema.clone(),
                    };
                }
                let mut description = split_details(t.description()).0.to_owned();
                if !t.prompt().is_empty() {
                    description.push_str("\n\n");
                    description.push_str(t.prompt());
                }
                ToolSchema {
                    name: t.name().to_owned(),
                    description,
                    input_schema: t.input_schema().cloned().unwrap_or_default(),
                }
            })
            .collect()
    }
}

/// Default toolset with default edit settings and no model: Read, Write, the hashline Edit,
/// Glob, Grep, AstGrep, AstEdit, Bash, and sleep.
pub fn default_tools() -> Vec<Tool> {
    default_tools_with(Arc::new(OsSys), EditEnv::new(EditSettings::default(), None))
}

/// Default toolset with Bash reading process state from `sys` and the edit tools (plus the
/// Read/Grep/Write hashline integration) driven by `env`.
#[must_use]
pub fn default_tools_with(sys: Arc<dyn Sys>, env: Arc<EditEnv>) -> Vec<Tool> {
    use super::{ast, bash, files, search, sleep};
    let mut tools = vec![files::read_tool(&env), files::write_tool(&env)];
    tools.extend(edit_tools(&env));
    tools.extend([
        search::glob_tool(),
        search::grep_tool(&env),
        ast::ast_grep_tool(),
        ast::ast_edit_tool(&env),
        bash::bash_tool_with(sys, env),
        sleep::sleep_tool(),
    ]);
    tools
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retain_drops_tools() {
        let r = Registry::new(default_tools());
        r.retain(|n| n == "Read" || n == "Bash");
        let names: Vec<String> = r.schemas().into_iter().map(|s| s.name).collect();
        assert_eq!(names, ["Read", "Bash"]);
        assert!(r.get("Write").is_none());
    }

    #[test]
    fn a_respelled_name_resolves_to_the_one_tool_it_means() {
        let r = Registry::new(default_tools());
        for (name, tool) in [
            ("bash", "Bash"),
            ("GREP", "Grep"),
            ("ast_grep", "AstGrep"),
            ("ast-edit", "AstEdit"),
        ] {
            assert_eq!(r.respelled(name).as_deref(), Some(tool), "{name}");
        }
        for name in ["Bash", "nope", "", "_"] {
            assert_eq!(r.respelled(name), None, "{name}");
        }
    }

    #[test]
    fn a_name_that_two_tools_share_but_for_its_spelling_is_none() {
        use crate::tool::{Spec, build, run_fn, text};
        let tool = |name: &str| {
            build(Spec {
                name: name.into(),
                description: String::new(),
                prompt: String::new(),
                schema: None,
                read_only: None,
                concurrent: None,
                permissions: None,
                run: run_fn(|_, _, _| Box::pin(async { Ok(text("")) })),
                raw_input: false,
            })
        };
        let r = Registry::new([tool("node_detail"), tool("nodeDetail")]);
        assert_eq!(r.respelled("NodeDetail"), None);
    }

    #[test]
    fn default_names() {
        let names: Vec<String> = Registry::new(default_tools())
            .schemas()
            .into_iter()
            .map(|s| s.name)
            .collect();
        assert_eq!(
            names,
            [
                "Read", "Write", "Edit", "Glob", "Grep", "AstGrep", "AstEdit", "Bash", "sleep"
            ]
        );
    }
}
