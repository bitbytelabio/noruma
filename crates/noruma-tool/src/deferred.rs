//! Deferred tools stay callable while their schemas are withheld from the model's tool list.
//! Discovery happens via `SearchExtraTools` and invocation via `ExecuteExtraTool`, gated by an
//! [`UnlockSet`].

use std::collections::{BTreeSet, HashSet};
use std::fmt::Write as _;
use std::sync::{Arc, RwLock, Weak};

use noruma_llm::context::Ctx;
use noruma_llm::types::{RawJson, empty_raw_json};
use noruma_permission::Behavior;
use noruma_permission::pipeline::{self as permission, Context as PermissionContext, Decision};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::input::decode_lenient;
use crate::registry::Registry;
use crate::schema::{Value, any_strings, map, prop, s, validate_input};
use crate::tool::{Spec, Tool, ToolResult, build, constant, error_result, run_fn, text};

pub const SEARCH_EXTRA_TOOLS_NAME: &str = "SearchExtraTools";
pub const EXECUTE_EXTRA_TOOL_NAME: &str = "ExecuteExtraTool";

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
            "Discover deferred tools (not in your tool list) and get their schemas, then invoke via {EXECUTE_EXTRA_TOOL_NAME}. Query forms: \"select:Name\" exact, \"select:A,B\" multiple, or free keywords to match name/description."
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
    let mut acc = Acc {
        reg,
        deferred,
        seen: HashSet::new(),
        matches: Vec::new(),
    };
    if let Some(sel) = q.strip_prefix("select:") {
        for part in sel.split(',') {
            acc.add_by_query(part, ordered);
        }
    } else {
        let lower_q = q.to_lowercase();
        let tokens: Vec<&str> = lower_q.split_whitespace().collect();
        for name in ordered {
            let Some(t) = reg.get(name) else {
                continue;
            };
            let haystack = format!("{} {}", t.name(), t.description())
                .to_lowercase()
                .replace("__", " ");
            if tokens.iter().all(|tok| haystack.contains(tok)) {
                acc.add_by_full_name(name);
            }
        }
    }
    let matches = acc.matches;
    if matches.is_empty() {
        return text(format!("No matching deferred tools for query: {q}"));
    }
    let mut b = format!(
        "Found {} deferred tool(s). Invoke with {EXECUTE_EXTRA_TOOL_NAME}({{\"tool_name\":\"<name>\",\"params\":{{...}}}}):\n",
        matches.len()
    );
    for t in &matches {
        let schema = serde_json::to_string(&t.input_schema()).unwrap_or_default();
        let _ = writeln!(
            b,
            "\n## {}\n{}\nparams schema: {schema}",
            t.name(),
            t.description()
        );
    }
    text(b)
}

struct Acc<'a> {
    reg: &'a Registry,
    deferred: &'a HashSet<String>,
    seen: HashSet<String>,
    matches: Vec<Tool>,
}

impl Acc<'_> {
    fn add_by_full_name(&mut self, name: &str) {
        if self.seen.contains(name) || !self.deferred.contains(name) {
            return;
        }
        if let Some(t) = self.reg.get(name) {
            self.seen.insert(name.to_owned());
            self.matches.push(t);
        }
    }

    fn add_by_query(&mut self, token: &str, ordered: &[String]) {
        let token = token.trim();
        if token.is_empty() {
            return;
        }
        self.add_by_full_name(token);
        if self.seen.contains(token) {
            return;
        }
        let lower = token.to_lowercase();
        let suffix = format!("__{lower}");
        for name in ordered {
            let lname = name.to_lowercase();
            if lname == lower || lname.ends_with(&suffix) || lname.contains(&lower) {
                self.add_by_full_name(name);
            }
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ExecuteIn {
    tool_name: String,
    params: Option<RawJson>,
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
        description: format!(
            "Invoke a deferred tool discovered via {SEARCH_EXTRA_TOOLS_NAME}. tool_name is the deferred tool's exact name; params must match its schema."
        ),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "tool_name",
                        prop(
                            "string",
                            &format!(
                                "Exact name of the deferred tool (from {SEARCH_EXTRA_TOOLS_NAME} / <available-deferred-tools>)."
                            ),
                        ),
                    ),
                    (
                        "params",
                        prop("object", "Parameters for the tool, matching its schema."),
                    ),
                ])),
            ),
            ("required", any_strings(&["tool_name"])),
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
                let Some(reg) = reg_perm.upgrade() else {
                    return Decision::deny("Error: tool registry is no longer available");
                };
                let Some(t) = reg.get(&args.tool_name) else {
                    return Decision::deny(format!("Error: unknown tool {}", args.tool_name));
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
                let Some(t) = reg.get(&args.tool_name) else {
                    return Ok(error_result(format!(
                        "Error: unknown tool {}; call SearchExtraTools to find the exact name",
                        args.tool_name
                    )));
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
                if let Err(e) = validate_input(t.input_schema(), params.get()) {
                    return Ok(error_result(format!(
                        "Error: invalid params for {}: {e}",
                        args.tool_name
                    )));
                }
                let pc = PermissionContext {
                    working_dir: tc
                        .and_then(|c| c.working_dir.as_deref())
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    ..PermissionContext::default()
                };
                let d = t.check_permissions(ctx, &params, &pc);
                if d.behavior == Behavior::Deny {
                    return Ok(error_result(if d.message.is_empty() {
                        format!(
                            "denied: tool {} blocked by permission policy",
                            args.tool_name
                        )
                    } else {
                        d.message
                    }));
                }
                t.call(ctx, &params, tc).await
            })
        }),
        raw_input: false,
    })
}

#[cfg(test)]
mod tests {
    use noruma_llm::context::Ctx;

    use super::*;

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

        let r = call(&t, r#"{"query":"select:Other"}"#).await;
        assert!(!r.is_error);
        assert_eq!(
            r.flatten(),
            "No matching deferred tools for query: select:Other"
        );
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
                r#"{"tool_name":"mcp__srv__ping"}"#,
                "Error: tool mcp__srv__ping is not unlocked in this session — load the skill that provides it first.",
            ),
            (
                r#"{"tool_name":"Strict","params":{}}"#,
                "Error: invalid params for Strict: input: missing required property \"q\"",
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
