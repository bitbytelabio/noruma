//! Markdown/MDC YAML frontmatter parser for rules (compatible with OMP, Cursor, Windsurf,
//! Cline, and GitHub `.instructions.md` files).

use std::path::PathBuf;

use serde::Deserialize;

use crate::glob::{normalize_brace_whitespace, split_top_level_commas};
use crate::rule::{InterruptMode, RepeatMode, Rule, SourceMeta};

#[derive(Deserialize, Default)]
#[serde(default)]
struct Frontmatter {
    name: String,
    description: String,
    enabled: Option<bool>,
    #[serde(rename = "alwaysApply")]
    always_apply: Option<bool>,
    #[serde(rename = "always_apply")]
    always_apply_snake: Option<bool>,
    globs: StringOrList,
    #[serde(rename = "applyTo")]
    apply_to: StringOrList,
    condition: StringOrList,
    #[serde(rename = "promptCondition")]
    prompt_condition: StringOrList,
    #[serde(rename = "prompt_condition")]
    prompt_condition_snake: StringOrList,
    ttsr_trigger: StringOrList,
    #[serde(rename = "ttsrTrigger")]
    ttsr_trigger_camel: StringOrList,
    #[serde(rename = "astCondition")]
    ast_condition: StringOrList,
    #[serde(rename = "ast_condition")]
    ast_condition_snake: StringOrList,
    question: String,
    scope: StringOrList,
    agents: StringOrList,
    #[serde(rename = "interruptMode")]
    interrupt_mode: String,
    #[serde(rename = "interrupt_mode")]
    interrupt_mode_snake: String,
    #[serde(rename = "repeatMode")]
    repeat_mode: String,
    #[serde(rename = "repeat_mode")]
    repeat_mode_snake: String,
    skills: StringOrList,
    skill: StringOrList,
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
    fn into_vec(self) -> Vec<String> {
        match self {
            StringOrList::None => Vec::new(),
            StringOrList::One(s) => {
                let t = s.trim();
                if t.is_empty() {
                    Vec::new()
                } else {
                    vec![t.to_owned()]
                }
            }
            StringOrList::Many(v) => v
                .into_iter()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
        }
    }

    fn into_split_vec(self) -> Vec<String> {
        match self {
            StringOrList::None => Vec::new(),
            StringOrList::One(s) => split_top_level_commas(&s)
                .into_iter()
                .map(|tok| strip_wrapping_quotes(&tok).to_owned())
                .filter(|tok| !tok.is_empty())
                .collect(),
            StringOrList::Many(v) => v
                .into_iter()
                .flat_map(|s| split_top_level_commas(&s))
                .map(|tok| strip_wrapping_quotes(&tok).to_owned())
                .filter(|tok| !tok.is_empty())
                .collect(),
        }
    }
}

fn strip_wrapping_quotes(s: &str) -> &str {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].trim()
    } else {
        t
    }
}

fn parse_interrupt_mode(raw: &str) -> Option<InterruptMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "never" => Some(InterruptMode::Never),
        "prose-only" | "prose_only" => Some(InterruptMode::ProseOnly),
        "tool-only" | "tool_only" => Some(InterruptMode::ToolOnly),
        "always" => Some(InterruptMode::Always),
        _ => None,
    }
}

fn parse_repeat_mode(raw: &str) -> Option<RepeatMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "once" => Some(RepeatMode::Once),
        "after-gap" | "after_gap" => Some(RepeatMode::AfterGap),
        "always" => Some(RepeatMode::Always),
        _ => None,
    }
}

/// Parsed markdown rule alongside any non-fatal parse warning and optional `applyTo` metadata.
#[derive(Clone, Debug, Default)]
pub struct ParsedRule {
    pub rule: Rule,
    pub apply_to: Option<Vec<String>>,
    pub warning: Option<String>,
}

/// Parses YAML frontmatter and body from markdown/MDC text.
///
/// Tolerates malformed frontmatter by preserving the trimmed body and surfacing a warning.
pub fn parse_detailed(
    text: &str,
    fallback_name: &str,
    path: PathBuf,
    source: SourceMeta,
) -> ParsedRule {
    let mut rule = Rule {
        name: fallback_name.to_owned(),
        path,
        source,
        ..Rule::default()
    };
    let mut apply_to = None;
    let mut warning = None;
    let mut body = text;

    if let Some((head, rest_body)) = split_frontmatter(text) {
        body = rest_body;
        match parse_yaml_tolerant(head) {
            Ok(fm) => {
                if !fm.name.trim().is_empty() {
                    rule.name = fm.name.trim().to_owned();
                }
                if !fm.description.trim().is_empty() {
                    rule.description = Some(fm.description.trim().to_owned());
                }
                rule.enabled = fm.enabled;
                rule.always_apply = fm.always_apply.or(fm.always_apply_snake);

                let globs = fm.globs.into_split_vec();
                if !globs.is_empty() {
                    rule.globs = Some(globs);
                }

                let apply = fm.apply_to.into_split_vec();
                if !apply.is_empty() {
                    apply_to = Some(apply);
                }

                let conds = {
                    let primary = fm.condition.into_vec();
                    if !primary.is_empty() {
                        primary
                    } else {
                        let legacy = fm.ttsr_trigger.into_vec();
                        if !legacy.is_empty() {
                            legacy
                        } else {
                            fm.ttsr_trigger_camel.into_vec()
                        }
                    }
                };
                if !conds.is_empty() {
                    rule.condition = Some(conds);
                }

                let prompt_conds = {
                    let primary = fm.prompt_condition.into_vec();
                    if !primary.is_empty() {
                        primary
                    } else {
                        fm.prompt_condition_snake.into_vec()
                    }
                };
                if !prompt_conds.is_empty() {
                    rule.prompt_condition = Some(prompt_conds);
                }

                let ast = {
                    let primary = fm.ast_condition.into_vec();
                    if !primary.is_empty() {
                        primary
                    } else {
                        fm.ast_condition_snake.into_vec()
                    }
                };
                if !ast.is_empty() {
                    rule.ast_condition = Some(ast);
                }

                if !fm.question.trim().is_empty() {
                    rule.question = Some(fm.question.trim().to_owned());
                }

                let scope = fm.scope.into_split_vec();
                if !scope.is_empty() {
                    rule.scope = Some(scope);
                }

                let agents: Vec<String> = fm
                    .agents
                    .into_split_vec()
                    .into_iter()
                    .map(|a| normalize_brace_whitespace(&a).to_lowercase())
                    .filter(|a| !a.is_empty())
                    .collect();
                if !agents.is_empty() {
                    rule.agents = Some(agents);
                }

                let im = if !fm.interrupt_mode.is_empty() {
                    fm.interrupt_mode.as_str()
                } else {
                    fm.interrupt_mode_snake.as_str()
                };
                rule.interrupt_mode = parse_interrupt_mode(im);

                let rm = if !fm.repeat_mode.is_empty() {
                    fm.repeat_mode.as_str()
                } else {
                    fm.repeat_mode_snake.as_str()
                };
                rule.repeat_mode = parse_repeat_mode(rm);

                let skills = {
                    let primary = fm.skills.into_split_vec();
                    if primary.is_empty() {
                        fm.skill.into_split_vec()
                    } else {
                        primary
                    }
                };
                if !skills.is_empty() {
                    rule.skills = Some(skills);
                }
            }
            Err(e) => {
                warning = Some(format!(
                    "ttsr: failed to parse frontmatter for {:?}: {e}",
                    rule.name
                ));
            }
        }
    }

    rule.content = body.trim().to_owned();
    ParsedRule {
        rule,
        apply_to,
        warning,
    }
}

/// Parses a rule file into a [`Rule`], discarding non-fatal frontmatter warnings.
pub fn parse(text: &str, fallback_name: &str) -> Rule {
    parse_detailed(text, fallback_name, PathBuf::new(), SourceMeta::default()).rule
}

fn split_frontmatter(text: &str) -> Option<(&str, &str)> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let after = text.strip_prefix("---")?;
    if !after.starts_with('\n') && !after.starts_with("\r\n") {
        return None;
    }
    let rest = after.trim_start_matches(['\r', '\n']);
    let close = find_closing_fence(rest)?;
    let head = &rest[..close];
    let after_fence = &rest[close..];
    let body = after_fence
        .trim_start_matches(['\r', '\n'])
        .strip_prefix("---")
        .unwrap_or(after_fence)
        .trim_start_matches(['-', '\r', '\n']);
    Some((head, body))
}

fn find_closing_fence(s: &str) -> Option<usize> {
    let mut offset = 0;
    for line in s.split_inclusive('\n') {
        if line.trim() == "---" {
            return Some(offset);
        }
        offset += line.len();
    }
    None
}

fn parse_yaml_tolerant(head: &str) -> Result<Frontmatter, serde_norway::Error> {
    match serde_norway::from_str::<Frontmatter>(head) {
        Ok(fm) => Ok(fm),
        Err(first_err) => {
            // Tolerate OMP's documented malformed `scope: "text","thinking"` syntax by wrapping
            // comma-separated quoted lists in YAML sequence brackets `[...]`.
            let repaired = repair_malformed_quoted_csv(head);
            if repaired == head {
                return Err(first_err);
            }
            serde_norway::from_str::<Frontmatter>(&repaired).map_err(|_| first_err)
        }
    }
}

fn repair_malformed_quoted_csv(head: &str) -> String {
    let mut changed = false;
    let mut out = String::with_capacity(head.len() + 8);
    for line in head.split_inclusive('\n') {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if let Some((key, val)) = trimmed.split_once(':') {
            let k = key.trim();
            let v = val.trim();
            if matches!(k, "scope" | "globs" | "agents")
                && ((v.starts_with('"') && v.contains("\",\""))
                    || (v.starts_with('\'') && v.contains("','"))
                    || (v.starts_with('"') && v.contains("\", \"")))
            {
                changed = true;
                out.push_str(key);
                out.push_str(": [");
                out.push_str(v);
                out.push(']');
                if line.ends_with('\n') {
                    out.push('\n');
                }
                continue;
            }
        }
        out.push_str(line);
    }
    if changed { out } else { head.to_owned() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_omp_frontmatter_and_aliases() {
        let md = r#"---
description: Keep retry policy checks typed
condition: '\bas\s+any\b'
scope:
  - tool:edit(*.ts)
  - tool:write(*.ts)
globs: "src/**/*.ts, src/**/*.tsx"
agents: "{scout, reviewer}, main"
interruptMode: tool-only
repeatMode: after-gap
---
Preserve the retry policy's types."#;
        let r = parse(md, "typed-retries");
        assert_eq!(r.name, "typed-retries");
        assert_eq!(
            r.description.as_deref(),
            Some("Keep retry policy checks typed")
        );
        assert_eq!(r.condition, Some(vec![r"\bas\s+any\b".into()]));
        assert_eq!(
            r.scope,
            Some(vec!["tool:edit(*.ts)".into(), "tool:write(*.ts)".into()])
        );
        assert_eq!(
            r.globs,
            Some(vec!["src/**/*.ts".into(), "src/**/*.tsx".into()])
        );
        assert_eq!(
            r.agents,
            Some(vec!["{scout,reviewer}".into(), "main".into()])
        );
        assert_eq!(r.interrupt_mode, Some(InterruptMode::ToolOnly));
        assert_eq!(r.repeat_mode, Some(RepeatMode::AfterGap));
        assert_eq!(r.content, "Preserve the retry policy's types.");
    }

    #[test]
    fn parses_legacy_ttsr_trigger_and_malformed_scope() {
        let md = "---\nttsr_trigger: \"Box::leak\"\nscope: \"text\",\"thinking\"\nenabled: false\n---\nAvoid Box::leak.";
        let r = parse(md, "box-leak");
        assert_eq!(r.enabled, Some(false));
        assert_eq!(r.condition, Some(vec!["Box::leak".into()]));
        assert_eq!(r.scope, Some(vec!["text".into(), "thinking".into()]));
        assert_eq!(r.content, "Avoid Box::leak.");
    }

    #[test]
    fn malformed_frontmatter_preserves_body_with_warning() {
        let md = "---\n: : bad yaml\n\t- broken\n---\nStill keeps body.";
        let p = parse_detailed(md, "broken", PathBuf::new(), SourceMeta::default());
        assert!(p.warning.is_some());
        assert_eq!(p.rule.content, "Still keeps body.");
    }

    #[test]
    fn parses_skills_and_singular_alias() {
        let r = parse("---\ncondition: deploy\nskills: [a, b]\n---\nX", "r");
        assert_eq!(r.skills, Some(vec!["a".to_owned(), "b".to_owned()]));
        let r = parse("---\ncondition: deploy\nskill: a\n---\nX", "r");
        assert_eq!(r.skills, Some(vec!["a".to_owned()]));
        assert_eq!(parse("---\ncondition: deploy\n---\nX", "r").skills, None);
    }
}
