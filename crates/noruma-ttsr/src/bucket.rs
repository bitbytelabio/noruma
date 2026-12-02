//! 3-bucket rule routing (`TTSR` -> `alwaysApply` -> `rulebook`), `ActiveRules` (`rule://`)
//! resolver, `ReadRule` tool, and system-prompt renderers.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use noruma_llm::context::{Ctx, errorf};
use noruma_permission::pipeline::{self as permission, Context as PermissionContext};
use noruma_tool::schema::{Value, any_strings, map, prop, s};
use noruma_tool::tool::{Spec, Tool, ToolResult, build, errorf as tool_errorf, run_fn, text};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::glob::match_agent_glob;
use crate::manager::TtsrManager;
use crate::rule::{Rule, RuleProviderKind};

/// Options controlling [`bucket_rules`].
#[derive(Clone, Debug)]
pub struct BucketOptions {
    pub disabled_rules: Vec<String>,
    pub builtin_rules: bool,
    /// Agent identity (`"main"` for top-level session, `"sub"` for unnamed subagents, or custom
    /// definition name).
    pub agent_name: String,
}

impl Default for BucketOptions {
    fn default() -> BucketOptions {
        BucketOptions {
            disabled_rules: Vec::new(),
            builtin_rules: true,
            agent_name: "main".into(),
        }
    }
}

/// Output of the 3-bucket pipeline.
#[derive(Clone, Debug, Default)]
pub struct RuleBuckets {
    /// Rules accepted into the [`TtsrManager`].
    pub ttsr: Vec<Rule>,
    /// Remaining rules with `always_apply == Some(true)` (injected verbatim into system prompt).
    pub always_apply: Vec<Rule>,
    /// Remaining rules with a `description` (listed in system prompt `<domain-rules>`).
    pub rulebook: Vec<Rule>,
    /// Combined addressable rule snapshot (`rulebook + always_apply + manager.rules()`).
    pub active: ActiveRules,
    /// Non-fatal compilation or compatibility warnings surfaced during bucketing.
    pub warnings: Vec<String>,
}

/// Snapshot of active rules addressable by name or `rule://<name>` URI.
#[derive(Clone, Debug, Default)]
pub struct ActiveRules {
    order: Vec<String>,
    by_name: HashMap<String, Rule>,
}

impl ActiveRules {
    pub fn from_rules(rules: impl IntoIterator<Item = Rule>) -> ActiveRules {
        let mut out = ActiveRules::default();
        for r in rules {
            if r.name.is_empty() {
                continue;
            }
            if !out.by_name.contains_key(&r.name) {
                out.order.push(r.name.clone());
            }
            out.by_name.insert(r.name.clone(), r);
        }
        out
    }

    /// Resolves either `"rule://<name>"` or plain `"<name>"`.
    pub fn resolve(&self, uri_or_name: &str) -> Option<Rule> {
        let trimmed = uri_or_name.trim();
        let name = trimmed.strip_prefix("rule://").unwrap_or(trimmed).trim();
        self.by_name.get(name).cloned()
    }

    /// Returns all active rules in registration order.
    pub fn list(&self) -> Vec<Rule> {
        self.order
            .iter()
            .filter_map(|n| self.by_name.get(n).cloned())
            .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }

    /// Builds a read-only `ReadRule` tool that resolves `rule://<name>` or `<name>` on demand.
    pub fn read_tool(&self) -> Tool {
        let snapshot = self.clone();
        build(Spec {
            name: "ReadRule".into(),
            description: "Reads the full instructions of an active project or domain rule by name or `rule://<name>` URI.".into(),
            prompt: "Pass either the rule name (e.g. `typed-retries`) or its `rule://<name>` URI.".into(),
            schema: Some(map([
                ("type", s("object")),
                (
                    "properties",
                    Value::Object(map([(
                        "name",
                        prop("string", "Rule name or `rule://<name>` URI to read."),
                    )])),
                ),
                ("required", any_strings(&["name"])),
            ])),
            read_only: Some(Arc::new(|_: &RawValue| true)),
            concurrent: Some(Arc::new(|_: &RawValue| true)),
            permissions: Some(Arc::new(|_: &Ctx, _: &RawValue, _: &PermissionContext| {
                permission::allowed()
            })),
            run: run_fn(move |_, input, _| {
                let res = invoke_read_rule(&snapshot, input);
                Box::pin(async move { res })
            }),
            raw_input: false,
        })
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ReadRuleIn {
    name: String,
}

fn invoke_read_rule(
    rules: &ActiveRules,
    input: &RawValue,
) -> Result<ToolResult, noruma_llm::context::Error> {
    let inp: ReadRuleIn = serde_json::from_str(input.get()).map_err(|e| errorf(e.to_string()))?;
    let Some(rule) = rules.resolve(&inp.name) else {
        let mut names = rules.order.clone();
        names.sort();
        return Ok(tool_errorf(format!(
            "Error: unknown rule {:?}. Available: {}",
            inp.name,
            names.join(", ")
        )));
    };
    Ok(text(rule.content))
}

/// Routes discovered/explicit rules through OMP's 3-bucket pipeline:
/// 1. Filter out `disabled_rules`, disabled `builtin_rules`, and non-matching `agents` globs.
/// 2. Register rules with `condition` into `manager` (**TTSR-only** when accepted).
/// 3. Route remaining `always_apply == true` rules to `always_apply`.
/// 4. Route remaining rules with non-empty `description` to `rulebook`.
pub fn bucket_rules(rules: Vec<Rule>, manager: &TtsrManager, opts: &BucketOptions) -> RuleBuckets {
    let disabled: HashSet<&str> = opts.disabled_rules.iter().map(String::as_str).collect();
    let agent = if opts.agent_name.trim().is_empty() {
        "main"
    } else {
        opts.agent_name.trim()
    };

    let mut out = RuleBuckets::default();

    for rule in rules {
        if disabled.contains(rule.name.as_str()) {
            continue;
        }
        if !opts.builtin_rules && rule.source.provider == RuleProviderKind::BuiltinDefaults {
            continue;
        }
        if let Some(agents) = &rule.agents
            && !agents.is_empty()
            && !agents.iter().any(|pat| match_agent_glob(pat, agent))
        {
            continue;
        }

        let has_cond = rule.condition.as_ref().is_some_and(|c| !c.is_empty());
        let has_unsupported_only = !has_cond
            && (rule.ast_condition.as_ref().is_some_and(|a| !a.is_empty())
                || rule.question.as_ref().is_some_and(|q| !q.trim().is_empty()));

        if has_unsupported_only {
            out.warnings.push(format!(
                "ttsr: rule {:?} defines only `astCondition`/`question` which are not enabled in the pure-Rust regex engine; falling back to non-TTSR buckets",
                rule.name
            ));
        }

        if has_cond {
            let (accepted, warnings) = manager.add_rule_with_warnings(rule.clone());
            out.warnings.extend(warnings);
            if accepted {
                out.ttsr.push(rule);
                continue;
            }
        }

        if rule.always_apply == Some(true) {
            out.always_apply.push(rule);
        } else if rule
            .description
            .as_ref()
            .is_some_and(|d| !d.trim().is_empty())
        {
            out.rulebook.push(rule);
        }
    }

    let mut active_list =
        Vec::with_capacity(out.rulebook.len() + out.always_apply.len() + out.ttsr.len());
    active_list.extend(out.rulebook.iter().cloned());
    active_list.extend(out.always_apply.iter().cloned());
    active_list.extend(manager.rules());
    out.active = ActiveRules::from_rules(active_list);
    out
}

/// Renders `alwaysApply` rules verbatim as a system-prompt segment.
pub fn render_always_apply(rules: &[Rule]) -> String {
    if rules.is_empty() {
        return String::new();
    }
    let mut out = String::from("<always-apply-rules>\n");
    for (idx, r) in rules.iter().enumerate() {
        if idx > 0 {
            out.push_str("\n\n");
        }
        out.push_str("## ");
        out.push_str(&r.name);
        out.push('\n');
        out.push_str(r.content.trim());
    }
    out.push_str("\n</always-apply-rules>");
    out
}

/// Renders advisory `rulebook` entries as a `<domain-rules>` system-prompt listing.
pub fn render_rulebook(rules: &[Rule]) -> String {
    if rules.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "<domain-rules>\nThe following domain rules are available on demand. Call `ReadRule` with `rule://<name>` when working in a matching area:\n",
    );
    for r in rules {
        out.push_str("- ");
        out.push_str(&r.name);
        if let Some(globs) = &r.globs
            && !globs.is_empty()
        {
            out.push_str(" (");
            out.push_str(&globs.join(", "));
            out.push(')');
        }
        if let Some(desc) = &r.description {
            out.push_str(": ");
            out.push_str(desc.trim());
        }
        out.push('\n');
    }
    out.push_str("</domain-rules>");
    out
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;

    use super::*;
    use crate::rule::{Settings, SourceMeta};

    #[test]
    fn bucket_routing_disabled_agents_and_read_tool() {
        let mgr = TtsrManager::new(Settings::default());
        let rules = vec![
            Rule {
                name: "ttsr-rule".into(),
                condition: Some(vec!["Box::leak".into()]),
                always_apply: Some(true), // TTSR wins over alwaysApply
                description: Some("Should stay TTSR-only".into()),
                content: "No Box::leak".into(),
                ..Rule::default()
            },
            Rule {
                name: "const-rule".into(),
                always_apply: Some(true),
                description: Some("Ignored for rulebook".into()),
                content: "Always obey".into(),
                ..Rule::default()
            },
            Rule {
                name: "book-rule".into(),
                description: Some("Rust error conventions".into()),
                globs: Some(vec!["**/*.rs".into()]),
                content: "Use Result everywhere".into(),
                ..Rule::default()
            },
            Rule {
                name: "disabled-one".into(),
                always_apply: Some(true),
                content: "Never loaded".into(),
                ..Rule::default()
            },
            Rule {
                name: "reviewer-only".into(),
                agents: Some(vec!["{scout, reviewer}".into()]),
                always_apply: Some(true),
                content: "Reviewer rule".into(),
                ..Rule::default()
            },
            Rule {
                name: "ast-only".into(),
                ast_condition: Some(vec!["$X as any".into()]),
                description: Some("AST fallback".into()),
                content: "No casts".into(),
                ..Rule::default()
            },
            Rule {
                name: "builtin-one".into(),
                always_apply: Some(true),
                content: "Builtin".into(),
                source: SourceMeta {
                    provider: RuleProviderKind::BuiltinDefaults,
                    scope: "builtin".into(),
                    ..SourceMeta::default()
                },
                ..Rule::default()
            },
        ];

        let b = bucket_rules(
            rules,
            &mgr,
            &BucketOptions {
                disabled_rules: vec!["disabled-one".into()],
                builtin_rules: false,
                agent_name: "main".into(),
            },
        );
        assert_eq!(b.ttsr.len(), 1);
        assert_eq!(b.ttsr[0].name, "ttsr-rule");
        assert_eq!(b.always_apply.len(), 1);
        assert_eq!(b.always_apply[0].name, "const-rule");
        assert_eq!(b.rulebook.len(), 2); // book-rule + ast-only fallback
        assert!(b.warnings.iter().any(|w| w.contains("ast-only")));
        assert!(b.active.resolve("disabled-one").is_none());
        assert!(b.active.resolve("rule://ttsr-rule").is_some());
        assert!(b.active.resolve("rule://book-rule").is_some());

        let tool = b.active.read_tool();
        let raw = RawValue::from_string(r#"{"name":"rule://book-rule"}"#.into()).unwrap();
        let res = block_on(tool.call(&Ctx::background(), &raw, None)).unwrap();
        assert!(!res.is_error);
        assert_eq!(res.flatten(), "Use Result everywhere");

        let prompt_rb = render_rulebook(&b.rulebook);
        assert!(prompt_rb.contains("- book-rule (**/*.rs): Rust error conventions"));
        let prompt_aa = render_always_apply(&b.always_apply);
        assert!(prompt_aa.contains("## const-rule\nAlways obey"));
    }
}
