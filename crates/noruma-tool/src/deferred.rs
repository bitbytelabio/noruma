//! Deferred tools stay callable while their schemas are withheld from the model's tool list.
//! Discovery happens via `SearchExtraTools` and invocation via `ExecuteExtraTool`, gated by an
//! [`UnlockSet`].

use std::borrow::Cow;
use std::collections::{BTreeSet, HashSet};
use std::fmt::Write as _;
use std::sync::{Arc, RwLock, Weak};

use noruma_llm::context::Ctx;
use noruma_llm::types::{RawJson, empty_raw_json};
use noruma_permission::pipeline::{self as permission, Context as PermissionContext, Decision};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::input::decode_lenient;
use crate::registry::Registry;
use crate::schema::{Value, any_strings, correct_input, fit_input, map, prop, s, validate_input};
use crate::script::closest;
use crate::tool::{
    Spec, Tool, ToolResult, build, constant, error_result, run_fn, split_details, text,
};

pub const SEARCH_EXTRA_TOOLS_NAME: &str = "SearchExtraTools";
pub const EXECUTE_EXTRA_TOOL_NAME: &str = "ExecuteExtraTool";

/// Hosts and hooks that check a deferred call look at the tool it names, one level deep.
const NESTED_RUNNER: &str =
    "Error: ExecuteExtraTool cannot run itself; name the tool to run in tool_name";

/// Deferred-tool names currently unlocked for `ExecuteExtraTool`.
#[derive(Debug, Default)]
pub struct UnlockSet {
    names: RwLock<BTreeSet<String>>,
}

impl UnlockSet {
    pub fn new<S: AsRef<str>>(initial: &[S]) -> Arc<UnlockSet> {
        Arc::new(UnlockSet {
            names: RwLock::new(initial.iter().map(|n| n.as_ref().to_owned()).collect()),
        })
    }

    pub fn add<S: AsRef<str>>(&self, names: &[S]) {
        let mut g = self
            .names
            .write()
            .expect("no code panics while holding the unlock lock");
        g.extend(names.iter().map(|n| n.as_ref().to_owned()));
    }

    pub fn has(&self, name: &str) -> bool {
        self.names
            .read()
            .expect("no code panics while holding the unlock lock")
            .contains(name)
    }

    pub fn list(&self) -> Vec<String> {
        let names = self
            .names
            .read()
            .expect("no code panics while holding the unlock lock");
        names.iter().cloned().collect()
    }
}

/// The deferred tools that the model is told about, in groups. The list stands in the definition of
/// [`EXECUTE_EXTRA_TOOL_NAME`] and is the same for the whole session, whatever gets unlocked.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolList {
    pub groups: Vec<ToolGroup>,
}

/// Tools for one kind of work.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolGroup {
    pub title: String,
    pub tools: Vec<ListedTool>,
}

/// A line of the list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListedTool {
    /// Several where one is of no use without the others.
    pub names: Vec<String>,
    /// When to use it.
    pub when: String,
}

impl ToolList {
    /// Renders the lines of the tools that `is_there` accepts, the groups without any left out.
    /// A name for which `is_direct` holds is marked as one that scripts cannot call; a taken
    /// command name stands as `` `tool <name>` ``.
    pub(crate) fn render(
        &self,
        is_there: impl Fn(&str) -> bool,
        is_direct: impl Fn(&str) -> bool,
        is_taken: impl Fn(&str) -> bool,
    ) -> String {
        let mut b = String::new();
        for group in &self.groups {
            let mut has_title = false;
            for tool in &group.tools {
                let names: Vec<&str> = tool
                    .names
                    .iter()
                    .map(String::as_str)
                    .filter(|name| is_there(name))
                    .collect();
                if names.is_empty() {
                    continue;
                }
                if !has_title {
                    let _ = write!(b, "\n{}", group.title);
                    has_title = true;
                }
                let shown: Vec<Cow<'_, str>> = names
                    .iter()
                    .map(|&name| {
                        if !is_direct(name) && is_taken(name) {
                            Cow::Owned(format!("`tool {name}`"))
                        } else {
                            Cow::Borrowed(name)
                        }
                    })
                    .collect();
                let _ = write!(b, "\n- {}: {}", shown.join(", "), tool.when);
                if names.iter().any(|name| is_direct(name)) {
                    b.push_str(" (only here, never from a script)");
                }
            }
        }
        b
    }
}

/// Renders the `<available-deferred-tools>` system prompt block.
pub fn render_deferred_tools_block<S: AsRef<str>>(names: &[S]) -> String {
    if names.is_empty() {
        return String::new();
    }
    let mut sorted: Vec<&str> = names.iter().map(AsRef::as_ref).collect();
    sorted.sort_unstable();
    let mut b = String::from("<available-deferred-tools>\n");
    for n in sorted {
        b.push_str(n);
        b.push('\n');
    }
    b.push_str("</available-deferred-tools>\n");
    b.push_str("IMPORTANT: The tools listed above are deferred — they are NOT in your tool list. ");
    let _ = write!(
        b,
        "To use one you MUST first discover it via {SEARCH_EXTRA_TOOLS_NAME} (returns its schema), then invoke it via {EXECUTE_EXTRA_TOOL_NAME}. A deferred tool built for the job beats rebuilding it by hand in a shell."
    );
    b
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct QueryIn {
    query: String,
}

/// Always-loaded discovery tool over deferred tools in `reg`.
#[must_use]
pub fn search_extra_tools_tool(reg: Weak<Registry>, deferred: &[String]) -> Tool {
    let deferred_set: HashSet<String> = deferred.iter().cloned().collect();
    let mut ordered: Vec<String> = deferred.to_vec();
    ordered.sort_unstable();
    let deferred_set = Arc::new(deferred_set);
    let ordered = Arc::new(ordered);
    build(Spec {
        name: SEARCH_EXTRA_TOOLS_NAME.into(),
        description: format!(
            "Shows the documentation and parameters of tools that are not in your tool list; {EXECUTE_EXTRA_TOOL_NAME} runs them. Query forms: \"select:Name\" exact, \"select:A,B\" multiple, or free keywords to match name/description. Not needed before a tool that {EXECUTE_EXTRA_TOOL_NAME} lists."
        ),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([(
                    "query",
                    prop(
                        "string",
                        "\"select:<name>\" exact (comma-separated for multiple), or keywords.",
                    ),
                )])),
            ),
            ("required", any_strings(&["query"])),
        ])),
        read_only: constant(true),
        concurrent: None,
        permissions: Some(Arc::new(|_, _, _| Decision::allow())),
        run: run_fn(move |_, input, _| {
            let (reg, set, ordered) = (
                reg.upgrade(),
                Arc::clone(&deferred_set),
                Arc::clone(&ordered),
            );
            Box::pin(async move {
                let Some(reg) = reg else {
                    return Ok(error_result("Error: tool registry is no longer available"));
                };
                Ok(search(&reg, &set, &ordered, input))
            })
        }),
        raw_input: false,
    })
}

/// Bytes of tool documentation one search returns. Tools past them are only named: a result too
/// long for the model is cut in the middle of a schema.
const MAX_SEARCH_DOCS: usize = 9_000;
/// Tools a search names without their documentation.
const MAX_SEARCH_NAMES: usize = 20;
/// Tools of the model's own list a search points to.
const MAX_SEARCH_DIRECT: usize = 3;

fn search(
    reg: &Registry,
    deferred: &HashSet<String>,
    ordered: &[String],
    input: &RawValue,
) -> ToolResult {
    let args: QueryIn = decode_lenient(input);
    let q = args.query.trim();
    if q.is_empty() {
        return error_result("Error: query is required");
    }
    let found = match q.strip_prefix("select:") {
        Some(names) => by_name(reg, deferred, ordered, names),
        None => by_keywords(reg, deferred, ordered, q),
    };
    text(found.render(q))
}

/// What a search came up with.
#[derive(Default)]
struct Found {
    matches: Vec<Tool>,
    /// Tools that match only a part of the keywords.
    close: Vec<Tool>,
    /// Tools of the model's own list that it seems to look for.
    direct: Vec<String>,
    /// Those of them asked for by name whose definition there is only a brief one.
    brief: Vec<Tool>,
    /// Names no tool has.
    unknown: Vec<String>,
}

impl Found {
    fn render(&self, q: &str) -> String {
        let mut b = String::new();
        let mut named = Vec::new();
        if self.matches.is_empty() {
            let _ = writeln!(b, "No matching deferred tools for query: {q}");
        } else {
            let _ = writeln!(
                b,
                "Found {} deferred tool(s). Invoke with {EXECUTE_EXTRA_TOOL_NAME}({{\"tool_name\":\"<name>\",\"params\":{{...}}}}):",
                self.matches.len()
            );
            let start = b.len();
            for t in &self.matches {
                let doc = document(t);
                if b.len() == start || b.len() + doc.len() <= start + MAX_SEARCH_DOCS {
                    b.push_str(&doc);
                } else {
                    named.push(t);
                }
            }
        }
        for (title, tools) in [
            ("More that match", named),
            ("Closest", self.close.iter().collect()),
        ] {
            if tools.is_empty() {
                continue;
            }
            let _ = writeln!(b, "\n{title} (query \"select:<name>\" shows one in full):");
            for t in tools.iter().take(MAX_SEARCH_NAMES) {
                let _ = writeln!(b, "- {}: {}", t.name(), first_words(t.description()));
            }
            if tools.len() > MAX_SEARCH_NAMES {
                let _ = writeln!(b, "- and {} more", tools.len() - MAX_SEARCH_NAMES);
            }
        }
        if !self.direct.is_empty() {
            let _ = writeln!(
                b,
                "\nIn your tool list already, call directly: {}",
                self.direct.join(", ")
            );
        }
        for t in &self.brief {
            b.push_str(&document(t));
        }
        if !self.unknown.is_empty() {
            let _ = writeln!(b, "\nNo tool here is named: {}", self.unknown.join(", "));
        }
        b.truncate(b.trim_end().len());
        b
    }
}

/// All the model needs to know to call `t`. The parameters come first: a long text is cut at its
/// end.
fn document(t: &Tool) -> String {
    let schema = serde_json::to_string(&t.input_schema()).unwrap_or_default();
    let description = split_details(t.description()).0;
    let mut b = format!(
        "\n## {}\nparams schema: {schema}\n{description}\n",
        t.name()
    );
    // A tool in the model's list carries its prompt in the description.
    if !t.prompt().is_empty() {
        let _ = writeln!(b, "{}", t.prompt());
    }
    b
}

/// The start of a description, on one line.
fn first_words(description: &str) -> String {
    let line = description.lines().find(|l| !l.trim().is_empty());
    let line = line.unwrap_or_default().trim();
    let line = line.strip_prefix("<purpose>").unwrap_or(line);
    let end = line.floor_char_boundary(160);
    let cut = if end < line.len() { "…" } else { "" };
    format!("{}{cut}", line[..end].trim_end_matches("</purpose>"))
}

/// The tools a comma-separated list names, exactly or by a part of their name.
fn by_name(reg: &Registry, deferred: &HashSet<String>, ordered: &[String], names: &str) -> Found {
    let mut found = Found::default();
    let mut seen = HashSet::new();
    for name in names.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        let lower = name.to_lowercase();
        let wanted: Vec<&str> = if deferred.contains(name) {
            vec![name]
        } else {
            let is_meant = |full: &&String| full.to_lowercase().contains(&lower);
            ordered
                .iter()
                .filter(is_meant)
                .map(String::as_str)
                .collect()
        };
        let tools: Vec<Tool> = wanted.iter().filter_map(|n| reg.get(n)).collect();
        if tools.is_empty() {
            let direct = reg.get(name).or_else(|| reg.get(&reg.respelled(name)?));
            match direct {
                Some(direct) => {
                    found.direct.push(direct.name().to_owned());
                    found
                        .brief
                        .extend(Some(direct).filter(|t| t.brief().is_some()));
                }
                None => found.unknown.push(name.to_owned()),
            }
        }
        found.matches.extend(
            tools
                .into_iter()
                .filter(|t| seen.insert(t.name().to_owned())),
        );
    }
    found
}

/// The tools whose name or description has every word of `q`, best first. If there are none, the
/// ones with the most of them.
fn by_keywords(reg: &Registry, deferred: &HashSet<String>, ordered: &[String], q: &str) -> Found {
    let lower = q.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|w| !w.is_empty())
        .collect();
    // How many words a tool has, and how many of them in its name.
    let rank = |t: &Tool| {
        let name = t.name().to_lowercase();
        let description = t.description().to_lowercase();
        let in_name = words.iter().filter(|w| name.contains(**w)).count();
        let has = |w: &&&str| name.contains(**w) || description.contains(**w);
        (words.iter().filter(has).count(), in_name)
    };
    let mut ranked: Vec<_> = ordered
        .iter()
        .filter_map(|n| reg.get(n))
        .map(|t| (rank(&t), t))
        .filter(|((has, _), _)| *has > 0)
        .collect();
    // Stable: tools that match equally well stay in the order of their names.
    ranked.sort_by_key(|(rank, _)| std::cmp::Reverse(*rank));
    let (all, some): (Vec<_>, Vec<_>) = ranked
        .into_iter()
        .partition(|((has, _), _)| *has == words.len());

    let mut own: Vec<_> = reg
        .list()
        .into_iter()
        .filter(|t| !deferred.contains(t.name()))
        .filter(|t| ![SEARCH_EXTRA_TOOLS_NAME, EXECUTE_EXTRA_TOOL_NAME].contains(&t.name()))
        .map(|t| (rank(&t), t))
        .filter(|((has, in_name), _)| *in_name > 0 && 2 * has >= words.len())
        .collect();
    own.sort_by_key(|(rank, _)| std::cmp::Reverse(*rank));
    let tools = |ranked: Vec<(_, Tool)>| ranked.into_iter().map(|(_, t)| t);
    Found {
        close: if all.is_empty() {
            tools(some).take(5).collect()
        } else {
            Vec::new()
        },
        matches: tools(all).collect(),
        direct: tools(own)
            .take(MAX_SEARCH_DIRECT)
            .map(|t| t.name().to_owned())
            .collect(),
        brief: Vec::new(),
        unknown: Vec::new(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ExecuteIn {
    tool_name: String,
    params: Option<RawJson>,
}

/// The input `raw` for `tool` as [`fit_input`] writes it and, for the runner of deferred tools,
/// with its `params` as the tool of `reg` they are for takes them. A host fits a call before it
/// judges it, so that what it judged is what runs.
pub fn fit_call(reg: &Registry, tool: &Tool, raw: &str) -> Result<Option<String>, String> {
    let fitted = fit_input(tool.input_schema(), raw)?;
    if tool.name() != EXECUTE_EXTRA_TOOL_NAME {
        return Ok(fitted);
    }
    let call = serde_json::from_str::<ExecuteIn>(fitted.as_deref().unwrap_or(raw)).ok();
    let params = call.and_then(|call| {
        let wrapped = reg.get(&call.tool_name)?;
        if wrapped.accepts_raw_input() {
            return None;
        }
        // The runner refuses params that cannot be fitted, and says why.
        let params = fit_input(wrapped.input_schema(), call.params?.get()).ok()??;
        Some((call.tool_name, params))
    });
    Ok(match params {
        Some((name, params)) => Some(format!(
            r#"{{"tool_name":{},"params":{params}}}"#,
            Value::String(name)
        )),
        None => fitted,
    })
}

/// The tool that a call of `tool` runs: the one that `input`, as [`fit_call`] leaves it, names to
/// the runner of deferred tools, or `tool` itself. Of a name given twice the last one counts.
#[must_use]
pub fn called_tool(tool: &str, input: &str) -> String {
    if tool != EXECUTE_EXTRA_TOOL_NAME {
        return tool.to_owned();
    }
    let once = fit_input(None, input).ok().flatten();
    let call = serde_json::from_str::<ExecuteIn>(once.as_deref().unwrap_or(input)).ok();
    call.map(|call| call.tool_name)
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| tool.to_owned())
}

/// The name and the parameters of the deferred tool that a call of `tool` with `input` runs, for a
/// record that shows it like any other call. `None` for a call that names none.
#[must_use]
pub fn called(tool: &str, input: &str) -> Option<(String, String)> {
    if tool != EXECUTE_EXTRA_TOOL_NAME {
        return None;
    }
    let once = fit_input(None, input).ok().flatten();
    let call: ExecuteIn = serde_json::from_str(once.as_deref().unwrap_or(input)).ok()?;
    let params = call.params.unwrap_or_else(empty_raw_json);
    (!call.tool_name.is_empty()).then(|| (call.tool_name, params.get().to_owned()))
}

/// Why no tool is called `name`, with the one that is probably meant.
fn unknown_tool(reg: &Registry, name: &str) -> String {
    let tools = reg.list();
    let meant = closest(name, tools.iter().map(|t| t.name()));
    let hint = meant.map_or_else(
        || format!("call {SEARCH_EXTRA_TOOLS_NAME} to find the exact name"),
        |meant| format!("did you mean {meant}?"),
    );
    format!("Error: unknown tool {name}; {hint}")
}

/// Always-loaded invoker of deferred tools. `unlock` gates only names in `deferred`; other
/// registered tools run directly.
#[must_use]
pub fn execute_extra_tool(
    reg: Weak<Registry>,
    unlock: Option<Arc<UnlockSet>>,
    deferred: &[String],
) -> Tool {
    let gated: Arc<HashSet<String>> = Arc::new(deferred.iter().cloned().collect());
    let reg_ro = reg.clone();
    let unlock_ro = unlock.clone();
    let gated_ro = Arc::clone(&gated);
    let reg_cc = reg.clone();
    let unlock_cc = unlock.clone();
    let gated_cc = Arc::clone(&gated);
    let reg_perm = reg.clone();
    let unlock_perm = unlock.clone();
    let gated_perm = Arc::clone(&gated);
    build(Spec {
        name: EXECUTE_EXTRA_TOOL_NAME.into(),
        description: "Runs a tool that is not in your tool list: its exact name, and params as its documentation says.".into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "tool_name",
                        prop("string", "Exact name of the tool."),
                    ),
                    (
                        "params",
                        prop("object", "Parameters for the tool, matching its schema."),
                    ),
                ])),
            ),
            ("required", any_strings(&["tool_name"])),
            // Parameters put next to `params` would be lost without a word.
            ("additionalProperties", Value::Bool(false)),
        ])),
        read_only: Some(Arc::new(move |input: &RawValue| {
            let args: ExecuteIn = decode_lenient(input);
            if args.tool_name.is_empty() {
                return false;
            }
            let Some(reg) = reg_ro.upgrade() else {
                return false;
            };
            let Some(t) = reg.get(&args.tool_name) else {
                return false;
            };
            if let Some(u) = &unlock_ro
                && gated_ro.contains(&args.tool_name)
                && !u.has(&args.tool_name)
            {
                return false;
            }
            let params = args
                .params
                .filter(|p| !p.get().trim().is_empty())
                .unwrap_or_else(empty_raw_json);
            t.is_read_only(&params)
        })),
        // A call runs alongside others exactly when the wrapped tool would with these params.
        concurrent: Some(Arc::new(move |input: &RawValue| {
            let args: ExecuteIn = decode_lenient(input);
            let Some(t) = reg_cc.upgrade().and_then(|reg| reg.get(&args.tool_name)) else {
                return false;
            };
            if let Some(u) = &unlock_cc
                && gated_cc.contains(&args.tool_name)
                && !u.has(&args.tool_name)
            {
                return false;
            }
            let params = args
                .params
                .filter(|p| !p.get().trim().is_empty())
                .unwrap_or_else(empty_raw_json);
            t.is_read_only(&params) && t.is_concurrency_safe(&params)
        })),
        permissions: Some(Arc::new(
            move |ctx: &Ctx, input: &RawValue, pc: &PermissionContext| -> Decision {
                let args: ExecuteIn = decode_lenient(input);
                if args.tool_name.is_empty() {
                    return Decision::deny("Error: tool_name is required");
                }
                if args.tool_name == EXECUTE_EXTRA_TOOL_NAME {
                    return Decision::deny(NESTED_RUNNER);
                }
                let Some(reg) = reg_perm.upgrade() else {
                    return Decision::deny("Error: tool registry is no longer available");
                };
                let Some(t) = reg.get(&args.tool_name) else {
                    return Decision::deny(unknown_tool(&reg, &args.tool_name));
                };
                if let Some(u) = &unlock_perm
                    && gated_perm.contains(&args.tool_name)
                    && !u.has(&args.tool_name)
                {
                    return Decision::deny(format!(
                        "Error: tool {} is not unlocked in this session — load the skill that provides it first.",
                        args.tool_name
                    ));
                }
                let params = args
                    .params
                    .filter(|p| !p.get().trim().is_empty())
                    .unwrap_or_else(empty_raw_json);
                let inner_decision = t.check_permissions(ctx, &params, pc);
                let ask_pass = inner_decision.clone();
                // Evaluate the full inner tool policy (deny rules, mode, allow rules, tool check);
                // if it requires interactive confirmation, return the target tool's ASK decision
                // so the outer pipeline invokes the host approval callback.
                permission::evaluate(&permission::Request {
                    tool_name: t.name().to_owned(),
                    input: Some(params.clone()),
                    is_read_only: t.is_read_only(&params),
                    tool_decision: Some(inner_decision),
                    ctx: pc.clone(),
                    ask: Some(Arc::new(move |_, _, _| ask_pass.clone())),
                })
            },
        )),
        run: run_fn(move |ctx, input, tc| {
            let (reg, unlock, gated) = (reg.upgrade(), unlock.clone(), Arc::clone(&gated));
            Box::pin(async move {
                let Some(reg) = reg else {
                    return Ok(error_result("Error: tool registry is no longer available"));
                };
                let args: ExecuteIn = match serde_json::from_str(input.get()) {
                    Ok(a) => a,
                    Err(e) => return Ok(error_result(format!("Error: {e}"))),
                };
                if args.tool_name.is_empty() {
                    return Ok(error_result("Error: tool_name is required"));
                }
                if args.tool_name == EXECUTE_EXTRA_TOOL_NAME {
                    return Ok(error_result(NESTED_RUNNER));
                }
                let Some(t) = reg.get(&args.tool_name) else {
                    return Ok(error_result(unknown_tool(&reg, &args.tool_name)));
                };
                if let Some(u) = &unlock
                    && gated.contains(&args.tool_name)
                    && !u.has(&args.tool_name)
                {
                    return Ok(error_result(format!(
                        "Error: tool {} is not unlocked in this session — load the skill that provides it first.",
                        args.tool_name
                    )));
                }
                let params = args
                    .params
                    .filter(|p| !p.get().trim().is_empty())
                    .unwrap_or_else(empty_raw_json);
                // Not fitted here: what the host judged is what has to run (see `fit_call`).
                if !t.accepts_raw_input()
                    && let Err(e) = validate_input(t.input_schema(), params.get())
                {
                    let right = t
                        .input_schema()
                        .and_then(|s| correct_input(s, params.get()));
                    let right = right
                        .map_or_else(String::new, |right| format!("\nCorrected params: {right}"));
                    return Ok(error_result(format!(
                        "Error: invalid params for {}: {e}{right}",
                        args.tool_name
                    )));
                }
                // Whether it may run was judged with the rules of the run (`permissions` above).
                t.call(ctx, &params, tc).await
            })
        }),
        raw_input: false,
    })
}

#[cfg(test)]
mod tests {
    use noruma_llm::context::Ctx;
    use noruma_permission::Behavior;

    use super::*;
    use crate::script::{ScriptScope, ScriptTools};

    fn raw(s: &str) -> Box<RawValue> {
        RawValue::from_string(s.to_owned()).unwrap()
    }

    /// Tool whose result echoes the raw input it received.
    fn tool(name: &str, desc: &str, schema: Option<super::super::schema::Schema>) -> Tool {
        build(Spec {
            name: name.into(),
            description: desc.into(),
            prompt: String::new(),
            schema,
            read_only: None,
            concurrent: None,
            permissions: None,
            run: run_fn(|_, input, _| {
                let got = input.get().to_owned();
                Box::pin(async move { Ok(text(got)) })
            }),
            raw_input: false,
        })
    }

    fn registry() -> Arc<Registry> {
        let needs_q = map([("type", s("object")), ("required", any_strings(&["q"]))]);
        Arc::new(Registry::new([
            tool("mcp__srv__echo", "Echo text back", None),
            tool("mcp__srv__ping", "Check the server", None),
            tool("Other", "Not deferred", None),
            tool("Strict", "Needs q", Some(needs_q)),
        ]))
    }

    fn deferred() -> Vec<String> {
        vec!["mcp__srv__ping".into(), "mcp__srv__echo".into()]
    }

    async fn call(t: &Tool, input: &str) -> ToolResult {
        t.call(&Ctx::background(), &raw(input), None).await.unwrap()
    }

    #[test]
    fn unlock_set_dedups_sorted() {
        let u = UnlockSet::new(&["b", "a"]);
        u.add(&["a", "c"]);
        assert_eq!(u.list(), vec!["a", "b", "c"]);
        assert!(u.has("c"));
        assert!(!u.has("z"));
    }

    #[test]
    fn render_block() {
        assert_eq!(render_deferred_tools_block(&[] as &[&str]), "");
        let b = render_deferred_tools_block(&["zeta", "alpha"]);
        assert!(
            b.starts_with(
                "<available-deferred-tools>\nalpha\nzeta\n</available-deferred-tools>\nIMPORTANT:"
            ),
            "{b}"
        );
        assert!(b.contains(SEARCH_EXTRA_TOOLS_NAME));
        assert!(b.contains(EXECUTE_EXTRA_TOOL_NAME));
    }

    #[tokio::test]
    async fn search_select_resolves_suffix_and_dedups() {
        let reg = registry();
        let t = search_extra_tools_tool(Arc::downgrade(&reg), &deferred());

        let r = call(&t, r#"{"query":"select:echo"}"#).await;
        assert!(!r.is_error);
        let out = r.flatten();
        assert!(out.starts_with("Found 1 deferred tool(s)."), "{out}");
        assert!(out.contains("## mcp__srv__echo"));
        assert!(!out.contains("mcp__srv__ping"));

        let out = call(&t, r#"{"query":"select:echo,mcp__srv__echo"}"#)
            .await
            .flatten();
        assert!(out.starts_with("Found 1 deferred tool(s)."), "{out}");

        let r = call(&t, r#"{"query":"select:other, echo ,nope"}"#).await;
        assert!(!r.is_error);
        let out = r.flatten();
        assert!(out.starts_with("Found 1 deferred tool(s)."), "{out}");
        assert!(out.contains("call directly: Other"), "{out}");
        assert!(out.ends_with("No tool here is named: nope"), "{out}");

        let out = call(&t, r#"{"query":"select:Other"}"#).await.flatten();
        assert_eq!(
            out,
            "No matching deferred tools for query: select:Other\n\nIn your tool list already, call directly: Other"
        );
    }

    /// Agents describe the tool they look for in words that no single description has.
    #[tokio::test]
    async fn a_search_points_to_what_comes_closest() {
        let reg = Arc::new(Registry::new([
            tool("Browser", "Opens pages: navigate, snapshot, click", None),
            tool("browser_trace", "Records what a page runs", None),
            tool("list_facts", "Lists the facts", None),
            tool("waf", "Names the firewall", None),
        ]));
        let deferred = ["browser_trace".to_owned(), "waf".to_owned()];
        let t = search_extra_tools_tool(Arc::downgrade(&reg), &deferred);
        let ask = async |q: &str| {
            let input = serde_json::json!({ "query": q }).to_string();
            call(&t, &input).await.flatten()
        };

        let out = ask("browser navigate snapshot click fill").await;
        assert!(out.starts_with("No matching deferred tools"), "{out}");
        assert!(out.contains("- browser_trace: Records what"), "{out}");
        assert!(out.contains("call directly: Browser"), "{out}");
        assert!(!out.contains("waf") && !out.contains("list_facts"), "{out}");

        let out = ask("facts list").await;
        assert!(out.ends_with("call directly: list_facts"), "{out}");
        assert_eq!(
            ask("zzz").await,
            "No matching deferred tools for query: zzz"
        );
    }

    /// A broad word matches many tools: the best are shown in full, the others named.
    #[tokio::test]
    async fn a_broad_search_stays_short() {
        let names: Vec<String> = (0..30).map(|i| format!("scan_{i:02}")).collect();
        let long = format!("Scans things.\n{}", "é".repeat(1_500));
        let mut tools: Vec<Tool> = names.iter().map(|n| tool(n, &long, None)).collect();
        tools.push(tool("zz_scan_things", "Scans things.", None));
        let reg = Arc::new(Registry::new(tools));
        let mut deferred = names.clone();
        deferred.push("zz_scan_things".to_owned());
        let t = search_extra_tools_tool(Arc::downgrade(&reg), &deferred);

        let out = call(&t, r#"{"query":"scan things"}"#).await.flatten();
        assert!(out.starts_with("Found 31 deferred tool(s)."), "{out}");
        let first = out.find("## ").map(|at| &out[at..at + 17]);
        assert_eq!(first, Some("## zz_scan_things"), "the name has both words");
        assert!(out.contains("## scan_00") && !out.contains("## scan_05"));
        assert!(out.contains("- scan_05: Scans things.\n"), "{out}");
        assert!(out.contains("more"), "{out}");
        assert!(out.len() < 12_000, "{} bytes", out.len());
    }

    #[tokio::test]
    async fn search_keywords_and_empty() {
        let reg = registry();
        let t = search_extra_tools_tool(Arc::downgrade(&reg), &deferred());

        let out = call(&t, r#"{"query":"srv PING"}"#).await.flatten();
        assert!(out.starts_with("Found 1 deferred tool(s)."), "{out}");
        assert!(out.contains("## mcp__srv__ping"));
        assert!(!out.contains("mcp__srv__echo"));

        for input in [r#"{"query":"  "}"#, "{}"] {
            let r = call(&t, input).await;
            assert!(r.is_error);
            assert_eq!(r.flatten(), "Error: query is required");
        }
    }

    #[tokio::test]
    async fn search_finds_a_full_name_without_select_and_shows_the_prompt() {
        let reg = registry();
        reg.add(build(Spec {
            name: "mcp__srv__paged".into(),
            description: "Lists rows".into(),
            prompt: "Pass skip for the next page.".into(),
            schema: None,
            read_only: None,
            concurrent: None,
            permissions: None,
            run: run_fn(|_, _, _| Box::pin(async { Ok(text("")) })),
            raw_input: false,
        }));
        let t = search_extra_tools_tool(Arc::downgrade(&reg), &["mcp__srv__paged".into()]);
        let out = call(&t, r#"{"query":"mcp__srv__paged"}"#).await.flatten();
        assert!(out.starts_with("Found 1 deferred tool(s)."), "{out}");
        assert!(out.contains("Pass skip for the next page."), "{out}");
    }

    #[test]
    fn a_call_is_named_by_the_last_of_two_names() {
        let runner = EXECUTE_EXTRA_TOOL_NAME;
        for (tool, input, called) in [
            (
                runner,
                r#"{"tool_name":"a","tool_name":"b","params":{}}"#,
                "b",
            ),
            (runner, r#"{"params":{"tool_name":"c"}}"#, runner),
            (runner, "[]", runner),
            ("Read", r#"{"tool_name":"a"}"#, "Read"),
        ] {
            assert_eq!(called_tool(tool, input), called, "{input}");
        }
    }

    #[test]
    fn a_record_shows_the_tool_that_ran() {
        let runner = EXECUTE_EXTRA_TOOL_NAME;
        let ran = |name: &str, params: &str| Some((name.to_owned(), params.to_owned()));
        for (tool, input, want) in [
            (
                runner,
                r#"{"tool_name":"a","params":{"x":"1"}}"#,
                ran("a", r#"{"x":"1"}"#),
            ),
            (runner, r#"{"tool_name":"a"}"#, ran("a", "{}")),
            (runner, r#"{"params":{}}"#, None),
            (runner, "[]", None),
            ("Read", r#"{"tool_name":"a"}"#, None),
        ] {
            assert_eq!(called(tool, input), want, "{input}");
        }
    }

    /// The list is part of the cached prefix of a session: it names what is there, and does not
    /// change when a skill unlocks something.
    #[test]
    fn the_list_names_the_deferred_tools_that_are_there() {
        let line = |names: &[&str], when: &str| ListedTool {
            names: names.iter().map(|&n| n.to_owned()).collect(),
            when: when.to_owned(),
        };
        let list = ToolList {
            groups: vec![
                ToolGroup {
                    title: "Server".into(),
                    tools: vec![
                        line(&["mcp__srv__echo", "gone"], "say it again"),
                        line(&["mcp__srv__ping"], "is it up"),
                        line(&["compare", "sleep"], "taken shell names"),
                    ],
                },
                ToolGroup {
                    title: "Nothing here".into(),
                    tools: vec![line(&["Other"], "in the tool list already")],
                },
            ],
        };
        let reg = Arc::new(Registry::new(
            registry()
                .list()
                .into_iter()
                .chain([
                    tool("Bash", "Shell", None),
                    tool("compare", "Compare", None),
                    tool("sleep", "Sleep", None),
                ])
                .collect::<Vec<_>>(),
        ));
        let all_deferred = || {
            let mut names = deferred();
            names.extend(["compare".into(), "sleep".into()]);
            names
        };
        let scope = |deferred: Vec<String>, launcher: Option<Vec<String>>| {
            let tools = ScriptTools {
                launcher,
                direct_only: vec!["mcp__srv__ping".into()],
                ..ScriptTools::default()
            };
            let deferred = deferred.into_iter().collect();
            ScriptScope::new(Arc::new(tools), Arc::clone(&reg), deferred)
        };
        assert_eq!(
            scope(all_deferred(), None).list_note(&list),
            "\n\nThese work at once, without a search: here. A wrong call is answered with the right one. A tool built for the job beats rebuilding it in a shell.\nServer\n- mcp__srv__echo: say it again\n- mcp__srv__ping: is it up (only here, never from a script)\n- compare, sleep: taken shell names"
        );
        if cfg!(target_os = "linux") {
            assert_eq!(
                scope(all_deferred(), Some(Vec::new())).list_note(&list),
                "\n\nThese work at once, without a search: as Bash commands (`<name> --help` prints usage, arguments and examples), or here. A wrong call is answered with the right one. A tool built for the job beats rebuilding it in a shell.\nServer\n- mcp__srv__echo: say it again\n- mcp__srv__ping: is it up (only here, never from a script)\n- `tool compare`, `tool sleep`: taken shell names"
            );
        }
        assert_eq!(scope(Vec::new(), None).list_note(&list), "");
    }

    #[tokio::test]
    async fn execute_never_runs_itself() {
        let reg = registry();
        let exec = execute_extra_tool(Arc::downgrade(&reg), None, &[]);
        reg.add(Arc::clone(&exec));
        let nested = r#"{"tool_name":"ExecuteExtraTool","params":{"tool_name":"Other"}}"#;
        let pc = PermissionContext {
            mode: noruma_permission::PermissionMode::BypassPermissions,
            ..PermissionContext::default()
        };
        let d = exec.check_permissions(&Ctx::background(), &raw(nested), &pc);
        assert_eq!(d.behavior, Behavior::Deny);
        let r = call(&exec, nested).await;
        assert!(r.is_error, "{}", r.flatten());
        assert_eq!(r.flatten(), NESTED_RUNNER);
    }

    #[tokio::test]
    async fn execute_checks_input_like_a_direct_call() {
        let strict = map([("type", s("object")), ("required", any_strings(&["q"]))]);
        let reg = Arc::new(Registry::new([build(Spec {
            name: "Raw".into(),
            description: String::new(),
            prompt: String::new(),
            schema: Some(strict),
            read_only: None,
            concurrent: None,
            permissions: None,
            run: run_fn(|_, input, _| {
                let got = input.get().to_owned();
                Box::pin(async move { Ok(text(got)) })
            }),
            raw_input: true,
        })]));
        let exec = execute_extra_tool(Arc::downgrade(&reg), None, &[]);
        let r = call(&exec, r#"{"tool_name":"Raw","params":{"other":1}}"#).await;
        assert_eq!(r.flatten(), r#"{"other":1}"#, "the tool decodes on its own");

        let misplaced = r#"{"tool_name":"Raw","q":"x"}"#;
        let err = crate::schema::validate_input(exec.input_schema(), misplaced)
            .expect_err("a parameter outside `params` never reaches the tool");
        assert!(err.contains("\"q\"") && err.contains("params"), "{err}");
    }

    #[tokio::test]
    async fn execute_error_order() {
        let reg = registry();
        let unlock = UnlockSet::new(&["Strict"]);
        let t = execute_extra_tool(Arc::downgrade(&reg), Some(unlock), &deferred());

        let cases = [
            (r#"{"tool_name":""}"#, "Error: tool_name is required"),
            (
                r#"{"tool_name":"nope"}"#,
                "Error: unknown tool nope; call SearchExtraTools to find the exact name",
            ),
            (
                r#"{"tool_name":"Othr"}"#,
                "Error: unknown tool Othr; did you mean Other?",
            ),
            (
                r#"{"tool_name":"mcp__srv__ping"}"#,
                "Error: tool mcp__srv__ping is not unlocked in this session — load the skill that provides it first.",
            ),
            (
                r#"{"tool_name":"Strict","params":{}}"#,
                "Error: invalid params for Strict: input: missing required property \"q\"\nCorrected params: {\"q\":\"<value>\"}",
            ),
        ];
        for (input, want) in cases {
            let r = call(&t, input).await;
            assert!(r.is_error, "{input}");
            assert_eq!(r.flatten(), want, "{input}");
        }

        let r = call(&t, r#"{"tool_name":5}"#).await;
        assert!(r.is_error);
        assert!(r.flatten().starts_with("Error: "));
    }

    #[tokio::test]
    async fn execute_runs_non_deferred_tool_without_unlock() {
        let reg = registry();
        let unlock = UnlockSet::new(&[] as &[&str]);
        let t = execute_extra_tool(Arc::downgrade(&reg), Some(unlock), &deferred());

        let r = call(&t, r#"{"tool_name":"Other","params":{"a":1}}"#).await;
        assert!(
            !r.is_error,
            "non-deferred tool must bypass the unlock gate: {}",
            r.flatten()
        );
        assert_eq!(r.flatten(), r#"{"a":1}"#);

        let r = call(&t, r#"{"tool_name":"mcp__srv__echo"}"#).await;
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            "Error: tool mcp__srv__echo is not unlocked in this session — load the skill that provides it first."
        );
    }

    #[tokio::test]
    async fn execute_forwards_params() {
        let reg = registry();
        let unlock = UnlockSet::new(&["Strict", "Other"]);
        let t = execute_extra_tool(Arc::downgrade(&reg), Some(unlock), &deferred());

        let r = call(&t, r#"{"tool_name":"Strict","params":{"q":"x"}}"#).await;
        assert!(!r.is_error);
        assert_eq!(r.flatten(), r#"{"q":"x"}"#);

        for input in [
            r#"{"tool_name":"Other"}"#,
            r#"{"tool_name":"Other","params":null}"#,
        ] {
            let r = call(&t, input).await;
            assert!(!r.is_error, "{input}");
            assert_eq!(r.flatten(), "{}", "{input}");
        }

        // Without an unlock set every registered tool is callable.
        let open = execute_extra_tool(Arc::downgrade(&reg), None, &[]);
        let r = call(&open, r#"{"tool_name":"Other","params":{"a":1}}"#).await;
        assert_eq!(r.flatten(), r#"{"a":1}"#);
    }

    #[tokio::test]
    async fn execute_delegates_permissions_and_handles_dropped_registry() {
        let reg = Arc::new(Registry::new([
            crate::bash::bash_tool(),
            tool("Other", "Not deferred", None),
        ]));
        let exec = execute_extra_tool(Arc::downgrade(&reg), None, &[]);
        let ctx = Ctx::background();
        let pc = PermissionContext {
            mode: noruma_permission::PermissionMode::Default,
            ..PermissionContext::default()
        };
        // Catastrophic Bash command through ExecuteExtraTool is hard-denied.
        let d = exec.check_permissions(
            &ctx,
            &raw(r#"{"tool_name":"Bash","params":{"command":"rm -rf /"}}"#),
            &pc,
        );
        assert_eq!(d.behavior, Behavior::Deny);
        // Normal Bash command asks for approval instead of auto-allowing.
        let d = exec.check_permissions(
            &ctx,
            &raw(r#"{"tool_name":"Bash","params":{"command":"echo hi"}}"#),
            &pc,
        );
        assert_eq!(d.behavior, Behavior::Ask);
        // Disallowed rule for inner tool is enforced even in BYPASS mode.
        let pc_disallowed = PermissionContext {
            mode: noruma_permission::PermissionMode::BypassPermissions,
            disallowed: vec!["Other".into()],
            ..PermissionContext::default()
        };
        let d = exec.check_permissions(&ctx, &raw(r#"{"tool_name":"Other"}"#), &pc_disallowed);
        assert_eq!(d.behavior, Behavior::Deny);
        // Dropping the registry returns an error instead of panicking.
        drop(reg);
        let r = call(&exec, r#"{"tool_name":"Other"}"#).await;
        assert!(r.is_error);
        assert!(
            r.flatten().contains("no longer available"),
            "{}",
            r.flatten()
        );
    }
}
