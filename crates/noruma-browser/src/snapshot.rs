//! Compact AI-friendly accessibility tree formatter (`Accessibility.getFullAXTree`)
//! with deterministic `@e1..@eN` element references mapped to `backendDOMNodeId`.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use serde::Deserialize;
use serde_json::Value;

/// Default character ceiling for formatted snapshots.
pub const DEFAULT_SNAPSHOT_MAX_CHARS: usize = 24_000;

/// Rendered accessibility tree plus its `@eN -> backendDOMNodeId` lookup table.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub text: String,
    pub refs: HashMap<String, i64>,
    pub total_refs: usize,
    pub truncated: bool,
}

#[derive(Deserialize)]
struct AxTreeResponse {
    #[serde(default)]
    nodes: Vec<AxNode>,
}

#[derive(Deserialize)]
struct AxNode {
    #[serde(rename = "nodeId")]
    node_id: String,
    #[serde(default)]
    ignored: bool,
    #[serde(default)]
    role: Option<AxValue>,
    #[serde(default)]
    name: Option<AxValue>,
    #[serde(default)]
    value: Option<AxValue>,
    #[serde(default)]
    properties: Vec<AxProperty>,
    #[serde(default, rename = "childIds")]
    child_ids: Vec<String>,
    #[serde(default, rename = "parentId")]
    parent_id: Option<String>,
    #[serde(default, rename = "backendDOMNodeId")]
    backend_dom_node_id: Option<i64>,
}

#[derive(Deserialize)]
struct AxValue {
    #[serde(default)]
    value: Value,
}

#[derive(Deserialize)]
struct AxProperty {
    name: String,
    value: AxValue,
}

impl AxNode {
    fn role_str(&self) -> &str {
        self.role
            .as_ref()
            .and_then(|r| r.value.as_str())
            .unwrap_or("")
    }

    fn name_str(&self) -> &str {
        self.name
            .as_ref()
            .and_then(|n| n.value.as_str())
            .unwrap_or("")
            .trim()
    }

    fn value_str(&self) -> Option<String> {
        let v = &self.value.as_ref()?.value;
        match v {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            Value::Bool(b) => Some(b.to_string()),
            _ => None,
        }
    }

    fn prop(&self, key: &str) -> Option<&Value> {
        self.properties
            .iter()
            .find(|p| p.name == key)
            .map(|p| &p.value.value)
    }
}

fn is_interactive_role(role: &str) -> bool {
    matches!(
        role,
        "button"
            | "link"
            | "textbox"
            | "searchbox"
            | "combobox"
            | "listbox"
            | "option"
            | "checkbox"
            | "radio"
            | "switch"
            | "slider"
            | "spinbutton"
            | "tab"
            | "menuitem"
            | "menuitemcheckbox"
            | "menuitemradio"
            | "treeitem"
            | "menu"
            | "menubar"
            | "tablist"
    )
}

fn is_structural_role(role: &str) -> bool {
    matches!(
        role,
        "RootWebArea"
            | "WebArea"
            | "heading"
            | "StaticText"
            | "paragraph"
            | "img"
            | "image"
            | "navigation"
            | "main"
            | "banner"
            | "contentinfo"
            | "complementary"
            | "region"
            | "form"
            | "dialog"
            | "alertdialog"
            | "alert"
            | "status"
            | "table"
            | "row"
            | "cell"
            | "columnheader"
            | "rowheader"
            | "list"
            | "listitem"
            | "article"
            | "section"
            | "code"
            | "blockquote"
            | "label"
    )
}

fn should_skip_wrapper(node: &AxNode, interactive_only: bool) -> bool {
    if node.ignored {
        return true;
    }
    let role = node.role_str();
    if role.is_empty() || matches!(role, "none" | "generic" | "InlineTextBox" | "LineBreak") {
        return true;
    }
    if interactive_only {
        !is_interactive_role(role)
    } else {
        !is_interactive_role(role) && !is_structural_role(role) && node.name_str().is_empty()
    }
}

/// Converts a raw CDP `Accessibility.getFullAXTree` result into a compact [`Snapshot`].
#[must_use]
pub fn build_snapshot(ax_response: &Value, interactive_only: bool, max_chars: usize) -> Snapshot {
    let parsed: AxTreeResponse = match serde_json::from_value(ax_response.clone()) {
        Ok(v) => v,
        Err(_) => return Snapshot::default(),
    };
    if parsed.nodes.is_empty() {
        return Snapshot::default();
    }

    let by_id: HashMap<&str, &AxNode> = parsed
        .nodes
        .iter()
        .map(|n| (n.node_id.as_str(), n))
        .collect();

    let mut roots: Vec<&str> = Vec::new();
    for node in &parsed.nodes {
        let is_root = match node.parent_id.as_deref() {
            None => true,
            Some(pid) => !by_id.contains_key(pid),
        };
        if is_root {
            roots.push(node.node_id.as_str());
        }
    }
    if roots.is_empty() {
        roots.push(parsed.nodes[0].node_id.as_str());
    }

    let mut ctx = WalkCtx {
        by_id: &by_id,
        visited: HashSet::with_capacity(parsed.nodes.len()),
        interactive_only,
        max_chars: max_chars.max(256),
        refs: HashMap::new(),
        next_ref: 1,
        text: String::new(),
        truncated: false,
    };

    ctx.walk(&roots);

    if ctx.truncated {
        let _ = write!(
            ctx.text,
            "\n... [snapshot truncated at {} chars; {} element refs indexed]",
            ctx.max_chars,
            ctx.refs.len()
        );
    }

    let total_refs = ctx.refs.len();
    Snapshot {
        text: ctx.text,
        refs: ctx.refs,
        total_refs,
        truncated: ctx.truncated,
    }
}

struct WalkCtx<'a> {
    by_id: &'a HashMap<&'a str, &'a AxNode>,
    visited: HashSet<&'a str>,
    interactive_only: bool,
    max_chars: usize,
    refs: HashMap<String, i64>,
    next_ref: usize,
    text: String,
    truncated: bool,
}

impl<'a> WalkCtx<'a> {
    /// Emits the trees under `roots` in document order. The page decides how deep they are, so
    /// the open nodes are kept on the heap.
    fn walk(&mut self, roots: &[&'a str]) {
        let mut open: Vec<(&'a str, usize)> = roots.iter().rev().map(|id| (*id, 0)).collect();
        while let Some((node_id, depth)) = open.pop() {
            if !self.visited.insert(node_id) {
                continue;
            }
            let Some(node) = self.by_id.get(node_id).copied() else {
                continue;
            };
            let child_depth = if should_skip_wrapper(node, self.interactive_only) {
                depth
            } else {
                self.emit_node(node, depth);
                depth + 1
            };
            let children = node.child_ids.iter().rev();
            open.extend(children.map(|id| (id.as_str(), child_depth)));
        }
    }

    fn emit_node(&mut self, node: &AxNode, depth: usize) {
        let role = node.role_str();
        let name = node.name_str();
        let interactive = is_interactive_role(role);

        // Skip bare unnamed StaticText / structural noise.
        if !interactive
            && name.is_empty()
            && !matches!(role, "RootWebArea" | "WebArea" | "dialog" | "form" | "main")
        {
            return;
        }

        // Always index refs for interactive nodes (and clickable/addressable nodes with backendDOMNodeId),
        // even after text truncation, or stop emitting text once ceiling is reached.
        let assigned_ref = if let Some(backend_id) = node.backend_dom_node_id
            && (interactive || !name.is_empty())
        {
            let tag = format!("@e{}", self.next_ref);
            self.next_ref += 1;
            self.refs.insert(tag.clone(), backend_id);
            Some(tag)
        } else {
            None
        };

        if self.truncated {
            return;
        }

        let mut line = String::new();
        let indent = depth.min(16) * 2;
        for _ in 0..indent {
            line.push(' ');
        }
        line.push_str("- ");
        line.push_str(role);

        if !name.is_empty() {
            let clipped = clip_inline(name, 160);
            let _ = write!(line, " {:?}", clipped);
        }

        if let Some(ref tag) = assigned_ref {
            let _ = write!(line, " [{tag}]");
        }

        let mut attrs: Vec<String> = Vec::new();
        if let Some(val) = node.value_str() {
            attrs.push(format!("value={:?}", clip_inline(&val, 100)));
        }
        if let Some(level) = node.prop("level").and_then(Value::as_i64) {
            attrs.push(format!("level={level}"));
        }
        for flag in ["focused", "disabled", "required", "selected", "expanded"] {
            if node.prop(flag).and_then(Value::as_bool) == Some(true) {
                attrs.push(flag.to_owned());
            }
        }
        if let Some(checked) = node.prop("checked") {
            match checked {
                Value::Bool(true) => attrs.push("checked".into()),
                Value::String(s) if s == "true" || s == "mixed" => {
                    attrs.push(format!("checked={s}"));
                }
                _ => {}
            }
        }
        if !attrs.is_empty() {
            let _ = write!(line, " ({})", attrs.join(", "));
        }
        line.push('\n');

        if self.text.len() + line.len() > self.max_chars {
            self.truncated = true;
            return;
        }
        self.text.push_str(&line);
    }
}

fn clip_inline(s: &str, max_chars: usize) -> String {
    let single_line: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single_line.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}
