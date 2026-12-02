//! Ordered, name-indexed tool collection and default toolset.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use noruma_llm::types::ToolSchema;

use super::sys::{OsSys, Sys};
use super::tool::Tool;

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

    /// All registered tools in registration order.
    pub fn list(&self) -> Vec<Tool> {
        let g = self.read();
        g.order
            .iter()
            .filter_map(|n| g.by_name.get(n).cloned())
            .collect()
    }

    /// Provider-facing tool definitions with each tool's prompt merged into its description.
    pub fn schemas(&self) -> Vec<ToolSchema> {
        self.list()
            .iter()
            .map(|t| {
                let mut description = t.description().to_owned();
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

/// Default toolset: Read, Write, Edit, MultiEdit, LS, Glob, Grep, Bash, Sleep.
pub fn default_tools() -> Vec<Tool> {
    default_tools_with(Arc::new(OsSys))
}

/// [`default_tools`] using `sys` for Bash and Grep environment reads.
pub fn default_tools_with(sys: Arc<dyn Sys>) -> Vec<Tool> {
    use super::{bash, files, search, sleep};
    vec![
        files::new_read(),
        files::new_write(),
        files::new_edit(),
        files::new_multi_edit(),
        files::new_ls(),
        search::new_glob(),
        search::new_grep_with(Arc::clone(&sys)),
        bash::new_bash_with(sys),
        sleep::new_sleep(),
    ]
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
}
