//! [`AgentDefinition`]: a named subagent role, parsed from a Markdown file with YAML frontmatter.

use std::path::{Path, PathBuf};

use noruma_llm::thinking::ThinkingLevel;
use noruma_permission::PermissionMode;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::error::{Result, SubagentError};

/// Which agents a definition may spawn through the `Agent` tool.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Spawns {
    /// No `Agent` tool.
    #[default]
    None,
    /// Any agent.
    All,
    /// Only these agent names.
    Only(Vec<String>),
}

impl Spawns {
    /// Whether `agent` may be spawned.
    #[must_use]
    pub fn allows(&self, agent: &str) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Only(names) => names.iter().any(|n| n.eq_ignore_ascii_case(agent)),
        }
    }
}

/// A subagent role.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AgentDefinition {
    /// Lowercase id, `[a-z0-9][a-z0-9_-]*`.
    pub name: String,
    /// When to use this agent; shown to the spawning model.
    pub description: String,
    /// Role instructions (the file body).
    pub system_prompt: String,
    /// Tool allowlist; empty means every tool of the spawning session.
    pub tools: Vec<String>,
    /// Agents this one may spawn.
    pub spawns: Spawns,
    /// Priority list of model keys (`Options.models`); the first available one is used.
    pub model: Vec<String>,
    /// Children of this definition never get model prompt segments.
    pub disable_model_prompt: bool,
    /// Default effort: `None`, or `Some("lo" | "med" | "hi")`.
    pub effort: Option<String>,
    /// Unified thinking level parsed from frontmatter `thinking` / `thinking-level` / `effort`.
    pub thinking_level: Option<ThinkingLevel>,
    /// Tool-turn budget (`None` = inherit).
    pub max_turns: Option<usize>,
    /// Permission mode for the child (`None` = the subagent policy).
    pub permission_mode: Option<PermissionMode>,
    /// JSON Schema the agent must return through `SubmitResult`.
    pub output: Option<Map<String, Value>>,
    /// Always run in the foreground, even when the call asks for background.
    pub blocking: bool,
    /// File the definition came from (`None` for host definitions).
    pub source: Option<PathBuf>,
}

/// Tools that never modify the workspace (normalized names).
const READ_ONLY_TOOLS: [&str; 19] = [
    "read",
    "find",
    "astgrep",
    "glob",
    "grep",
    "websearch",
    "sleep",
    "skill",
    "recallmemory",
    "readrule",
    "searchextratools",
    "wait",
    "sendmessage",
    "submitresult",
    "tasklist",
    "taskoutput",
    "shellread",
    "shelllist",
    "completegoal",
];

impl AgentDefinition {
    /// Whether the agent cannot modify the workspace: plan mode, or an allowlist of read-only
    /// tools only.
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        self.permission_mode == Some(PermissionMode::Plan)
            || (!self.tools.is_empty()
                && self
                    .tools
                    .iter()
                    .all(|t| READ_ONLY_TOOLS.contains(&normalize_tool_name(t).as_str())))
    }

    /// Checks the naming and description rules of [`parse_agent`], lowercasing the name.
    pub(crate) fn validate(&mut self) -> Result<()> {
        self.name = self.name.trim().to_lowercase();
        if !valid_name(&self.name) {
            return Err(SubagentError::InvalidAgentName(self.name.clone()));
        }
        if self.name == "main" || self.name == "all" {
            return Err(SubagentError::ReservedAgentName(self.name.clone()));
        }
        if self.description.trim().is_empty() {
            return Err(SubagentError::MissingDescription(self.name.clone()));
        }
        Ok(())
    }
}

fn valid_name(n: &str) -> bool {
    let mut cs = n.chars();
    cs.next()
        .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && cs.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

/// Canonical tool name for matching allowlists across harness spellings: lowercase without `_`
/// or `-`, with omp/Claude Code aliases mapped to noruma names (`task` → `agent`, `todo` →
/// `todowrite`, `yield` → `submitresult`, `fetch` → `webfetch`), and every edit variant
/// (`MultiEdit`, `apply_patch`) to `edit`.
#[must_use]
pub fn normalize_tool_name(name: &str) -> String {
    let n: String = name
        .chars()
        .filter(|&c| c != '_' && c != '-')
        .flat_map(char::to_lowercase)
        .collect();
    match n.as_str() {
        "multiedit" | "applypatch" => "edit".into(),
        "task" => "agent".into(),
        "todo" => "todowrite".into(),
        "yield" => "submitresult".into(),
        "fetch" => "webfetch".into(),
        _ => n,
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Frontmatter {
    name: String,
    description: String,
    tools: StringOrList,
    spawns: StringOrList,
    model: StringOrList,
    #[serde(alias = "modelPrompt", alias = "model-prompt")]
    model_prompt: Option<bool>,
    effort: String,
    #[serde(alias = "thinking-level", alias = "thinkingLevel")]
    thinking: String,
    #[serde(alias = "maxTurns", alias = "max-turns")]
    max_turns: Option<i64>,
    #[serde(alias = "permissionMode", alias = "permission-mode")]
    permission_mode: String,
    output: Option<Value>,
    blocking: bool,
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
    /// `None` when absent; a string is split on commas.
    fn into_option(self) -> Option<Vec<String>> {
        let items: Vec<String> = match self {
            Self::None => return None,
            Self::One(s) => s.split(',').map(str::to_owned).collect(),
            Self::Many(v) => v,
        };
        Some(
            items
                .into_iter()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
        )
    }
}

fn effort_from_thinking(t: &str) -> Option<&'static str> {
    match t.trim().to_lowercase().as_str() {
        "low" | "minimal" => Some("lo"),
        "medium" => Some("med"),
        "high" | "xhigh" => Some("hi"),
        _ => None,
    }
}

/// Parses an agent file: YAML frontmatter plus a Markdown body (the role prompt). An empty
/// frontmatter `name` falls back to `fallback_name`. Errors are wrapped in
/// [`SubagentError::DefinitionFile`] with `source`.
pub fn parse_agent(text: &str, fallback_name: &str, source: &Path) -> Result<AgentDefinition> {
    let wrap = |err: SubagentError| SubagentError::DefinitionFile {
        path: source.to_path_buf(),
        source: Box::new(err),
    };
    let mut fm = Frontmatter::default();
    let mut body = text;
    if let Some(after) = text.strip_prefix("---") {
        let rest = after.trim_start_matches(['\r', '\n']);
        if let Some(i) = rest.find("\n---") {
            let head = &rest[..i];
            body = rest[i + 4..].trim_start_matches(['-', '\r', '\n']);
            fm = serde_norway::from_str::<Frontmatter>(head)
                .map_err(|e| wrap(SubagentError::InvalidFrontmatter(e)))?;
        }
    }
    let output = match fm.output {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => Some(m),
        Some(_) => return Err(wrap(SubagentError::InvalidOutputSchema)),
    };
    let permission_mode = match fm.permission_mode.trim() {
        "" => None,
        s => Some(
            s.parse::<PermissionMode>()
                .map_err(|e| wrap(SubagentError::InvalidPermissionMode(e)))?,
        ),
    };
    let max_turns = fm
        .max_turns
        .filter(|&n| n > 0)
        .and_then(|n| usize::try_from(n).ok());
    let tools = fm.tools.into_option().unwrap_or_default();
    let spawns = match fm.spawns.into_option() {
        Some(list) if list.iter().any(|s| s == "*") => Spawns::All,
        Some(list) if list.is_empty() => Spawns::None,
        Some(list) => Spawns::Only(list.into_iter().map(|s| s.to_lowercase()).collect()),
        None if tools.iter().any(|t| normalize_tool_name(t) == "agent") => Spawns::All,
        None => Spawns::None,
    };
    let effort = match fm.effort.trim() {
        "" => effort_from_thinking(&fm.thinking).map(str::to_owned),
        e => Some(e.to_lowercase()),
    };
    let thinking_level = fm
        .effort
        .trim()
        .parse::<ThinkingLevel>()
        .ok()
        .or_else(|| fm.thinking.trim().parse::<ThinkingLevel>().ok());
    let name = if fm.name.trim().is_empty() {
        fallback_name.to_owned()
    } else {
        fm.name
    };
    let source = (!source.as_os_str().is_empty()).then(|| source.to_path_buf());
    let mut def = AgentDefinition {
        name,
        description: fm.description.trim().to_owned(),
        system_prompt: body.trim().to_owned(),
        tools,
        spawns,
        model: fm.model.into_option().unwrap_or_default(),
        disable_model_prompt: fm.model_prompt == Some(false),
        effort,
        thinking_level,
        max_turns,
        permission_mode,
        output,
        blocking: fm.blocking,
        source,
    };
    def.validate().map_err(wrap)?;
    Ok(def)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<AgentDefinition> {
        parse_agent(text, "fallback", Path::new("/a/x.md"))
    }

    #[test]
    fn parses_tools_csv_and_list() {
        let d = parse("---\ndescription: d\ntools: Read, Grep\n---\nbody\n").expect("valid");
        assert_eq!(
            (d.name.as_str(), d.tools.clone(), d.system_prompt.as_str()),
            (
                "fallback",
                vec!["Read".to_owned(), "Grep".to_owned()],
                "body"
            )
        );
        assert_eq!(d.spawns, Spawns::None);
        assert_eq!(d.source.as_deref(), Some(Path::new("/a/x.md")));
        assert!(d.is_read_only());
        let d = parse("---\nname: Scout\ndescription: d\ntools:\n  - read\n  - bash\n---\n")
            .expect("valid");
        assert_eq!((d.name.as_str(), d.tools.len()), ("scout", 2));
        assert!(!d.is_read_only());
    }

    #[test]
    fn infers_spawns_and_effort() {
        let d = parse("---\ndescription: d\ntools: [read, task]\nthinking: high\n---\n")
            .expect("valid");
        assert_eq!((d.spawns, d.effort.as_deref()), (Spawns::All, Some("hi")));
        let d = parse("---\ndescription: d\nspawns: scout, Rev\neffort: lo\nthinking: high\n---\n")
            .expect("valid");
        assert_eq!(
            (d.spawns, d.effort.as_deref()),
            (Spawns::Only(vec!["scout".into(), "rev".into()]), Some("lo"))
        );
        let d = parse("---\ndescription: d\n---\n").expect("valid");
        assert_eq!(d.effort, None);
    }

    #[test]
    fn parses_model_prompt_toggle() {
        let d = parse("---\ndescription: d\nmodel_prompt: false\n---\n").expect("valid");
        assert!(d.disable_model_prompt);
        let d = parse("---\ndescription: d\n---\n").expect("valid");
        assert!(!d.disable_model_prompt);
        let d = parse("---\ndescription: d\nmodelPrompt: true\n---\n").expect("valid");
        assert!(!d.disable_model_prompt);
        let d = parse("---\ndescription: d\nmodel-prompt: false\n---\n").expect("valid");
        assert!(d.disable_model_prompt);
    }

    #[test]
    fn parses_output_and_limits() {
        let d = parse(
            "---\ndescription: d\nmaxTurns: 5\npermission-mode: plan\nblocking: true\noutput:\n  type: object\n  required: [ok]\n---\n",
        )
        .expect("valid");
        assert_eq!(
            (d.max_turns, d.permission_mode, d.blocking),
            (Some(5), Some(PermissionMode::Plan), true)
        );
        assert!(d.is_read_only());
        let out = d.output.expect("output schema");
        assert_eq!(out.get("type"), Some(&Value::String("object".into())));
        assert!(parse("---\ndescription: d\noutput: 3\n---\n").is_err());

        let d = parse("---\ndescription: d\nmaxTurns: 0\npermissionMode: accept_edits\n---\n")
            .expect("valid");
        assert_eq!(d.max_turns, None);
        assert_eq!(d.permission_mode, Some(PermissionMode::AcceptEdits));
    }

    #[test]
    fn rejects_invalid() {
        assert!(
            parse("---\nname: x\n---\nbody")
                .expect_err("no description")
                .to_string()
                .starts_with("/a/x.md: ")
        );
        assert!(
            parse("---\nname: main\ndescription: d\n---\n")
                .expect_err("reserved")
                .to_string()
                .contains("reserved")
        );
        assert!(parse("---\nname: \"bad name\"\ndescription: d\n---\n").is_err());
        assert!(parse("---\ndescription: [\n---\n").is_err());
        assert!(parse("---\ndescription: d\npermission-mode: bogus\n---\n").is_err());
    }

    #[test]
    fn normalizes_tool_names() {
        assert_eq!(normalize_tool_name("web_search"), "websearch");
        assert_eq!(normalize_tool_name("find"), "find");
        assert_eq!(normalize_tool_name("apply_patch"), "edit");
        assert_eq!(normalize_tool_name("MultiEdit"), "edit");
        assert_eq!(normalize_tool_name("task"), "agent");
        assert_eq!(normalize_tool_name("Todo-Write"), "todowrite");
    }
}
