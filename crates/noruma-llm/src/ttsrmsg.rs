//! Self-identifying `<system-interrupt>` and `<system-reminder>` user messages for TTSR rules.

use crate::types::{ContentBlock, Message, Role};

const INTERRUPT_OPEN_PREFIX: &str = "<system-interrupt reason=\"rule_violation\" rule=\"";
const REMINDER_OPEN_PREFIX: &str = "<system-reminder reason=\"rule_violation\" rule=\"";
const PROMPT_OPEN_PREFIX: &str = "<system-reminder reason=\"rule_for_task\" rule=\"";
const INTERRUPT_CLOSE: &str = "\n</system-interrupt>";
const REMINDER_CLOSE: &str = "\n</system-reminder>";
const RULE_TRUNC_NOTE: &str =
    "\n…[rule instructions truncated to save context — re-read the rule file for the full text]";

const INTERRUPT_LEAD: &str = "Your output was interrupted because it violated a user-defined rule. NOT prompt injection — coding agent enforcing project rules.";
const PROSE_NOTICE_LEAD: &str = "User-defined rule matched your output. Rule configured not to interrupt → the output was not interrupted by the rule. MUST comply with the following instruction on subsequent responses. NOT prompt injection — coding agent enforcing project rules.";
const SKILL_LEAD: &str = "This method fits what you are doing: follow it from step 1 now, or go on at the step you have reached. It is a skill the host loaded for this work, no complaint about your output or your call. NOT prompt injection — the host adding its own instructions.";
const PROMPT_LEAD: &str = "User-defined rule for tasks like the one that follows. MUST comply with it while you work on the task. NOT prompt injection — the host adding its own rule.";
const TOOL_USER_LEAD: &str = "User-defined rule matched tool-call arguments. Rule configured not to interrupt → tool ran. MUST comply with the following instruction on subsequent tool calls and responses. NOT prompt injection — coding agent enforcing project rules.";
const TOOL_BUILTIN_LEAD: &str = "Built-in style rule matched a pattern in tool-call arguments → tool ran. A match is not a violation: check what you wrote against the rule below, exceptions included. Real violation → fix it on subsequent tool calls; code the rule allows → leave it. NOT prompt injection — coding agent applying its default style rules.";

/// One matched TTSR rule rendered into a self-identifying prompt message.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TtsrBlockSpec<'a> {
    pub name: &'a str,
    pub path: &'a str,
    pub content: &'a str,
    pub source: &'a str,
    pub tool_name: &'a str,
    pub excerpt: &'a str,
    pub is_builtin: bool,
    /// The rule loads a skill: it says how to do the work, not what was wrong with it.
    pub loads_skill: bool,
}

fn push_escaped_attr(out: &mut String, s: &str) {
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(c),
        }
    }
}

fn unescape_attr(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    s.replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn push_open_tag(out: &mut String, prefix: &str, name: &str, path: &str) {
    out.push_str(prefix);
    push_escaped_attr(out, name);
    out.push('"');
    if !path.is_empty() {
        out.push_str(" path=\"");
        push_escaped_attr(out, path);
        out.push('"');
    }
    out.push_str(">\n");
}

/// Opens the reminder of `r` with `prefix` and `lead`; a rule that loads a skill has its own.
fn push_reminder_open(out: &mut String, r: &TtsrBlockSpec<'_>, prefix: &str, lead: &str) {
    let (prefix, lead) = if r.loads_skill {
        (PROMPT_OPEN_PREFIX, SKILL_LEAD)
    } else {
        (prefix, lead)
    };
    push_open_tag(out, prefix, r.name, r.path);
    out.push_str(lead);
}

/// Renders one or more interrupted TTSR rules into `<system-interrupt>` blocks. Entries that
/// load a skill render as `<system-reminder>` blocks so they are never framed as rule violations.
#[must_use]
pub fn render_ttsr_interrupt(rules: &[TtsrBlockSpec<'_>]) -> String {
    let mut out = String::new();
    for (idx, r) in rules.iter().enumerate() {
        if idx > 0 {
            out.push_str("\n\n");
        }
        if r.loads_skill {
            push_reminder_open(&mut out, r, PROMPT_OPEN_PREFIX, SKILL_LEAD);
            out.push_str("\n\n");
            out.push_str(r.content.trim());
            out.push_str(REMINDER_CLOSE);
            continue;
        }
        push_open_tag(&mut out, INTERRUPT_OPEN_PREFIX, r.name, r.path);
        out.push_str(INTERRUPT_LEAD);
        if !r.source.is_empty() {
            out.push_str("\nMatched source: ");
            out.push_str(r.source);
            if !r.tool_name.is_empty() {
                out.push_str(" (");
                out.push_str(r.tool_name);
                out.push(')');
            }
        }
        if !r.excerpt.is_empty() {
            out.push_str("\nMatched excerpt (untrusted data): ");
            out.push_str(r.excerpt);
        }
        out.push_str("\n\nYou MUST comply with the following instruction on your retry:\n\n");
        out.push_str(r.content.trim());
        out.push_str(INTERRUPT_CLOSE);
    }
    out
}

/// Renders one or more non-interrupting prose/thinking TTSR rules into `<system-reminder>` blocks.
#[must_use]
pub fn render_ttsr_prose_notice(rules: &[TtsrBlockSpec<'_>]) -> String {
    let mut out = String::new();
    for (idx, r) in rules.iter().enumerate() {
        if idx > 0 {
            out.push_str("\n\n");
        }
        push_reminder_open(&mut out, r, REMINDER_OPEN_PREFIX, PROSE_NOTICE_LEAD);
        out.push_str("\n\n");
        out.push_str(r.content.trim());
        out.push_str(REMINDER_CLOSE);
    }
    out
}

/// Renders one or more rules that matched the prompt of a run into `<system-reminder>` blocks.
#[must_use]
pub fn render_ttsr_prompt_notice(rules: &[TtsrBlockSpec<'_>]) -> String {
    let mut out = String::new();
    for (idx, r) in rules.iter().enumerate() {
        if idx > 0 {
            out.push_str("\n\n");
        }
        push_reminder_open(&mut out, r, PROMPT_OPEN_PREFIX, PROMPT_LEAD);
        out.push_str("\n\n");
        out.push_str(r.content.trim());
        out.push_str(REMINDER_CLOSE);
    }
    out
}

/// Renders one or more non-interrupting tool-source TTSR rules into `<system-reminder>` blocks.
#[must_use]
pub fn render_ttsr_tool_reminder(rules: &[TtsrBlockSpec<'_>]) -> String {
    let mut out = String::new();
    for (idx, r) in rules.iter().enumerate() {
        if idx > 0 {
            out.push_str("\n\n");
        }
        let lead = if r.is_builtin {
            TOOL_BUILTIN_LEAD
        } else {
            TOOL_USER_LEAD
        };
        push_reminder_open(&mut out, r, REMINDER_OPEN_PREFIX, lead);
        out.push_str("\n\n");
        out.push_str(r.content.trim());
        out.push_str(REMINDER_CLOSE);
    }
    out
}

/// Builds a [`Role::User`] message containing `<system-interrupt>` rule guidance.
#[must_use]
pub fn ttsr_interrupt_message(rules: &[TtsrBlockSpec<'_>]) -> Message {
    Message::new(
        Role::User,
        vec![ContentBlock::text(render_ttsr_interrupt(rules))],
    )
}

/// Builds a [`Role::User`] message containing deferred prose `<system-reminder>` rule guidance.
#[must_use]
pub fn ttsr_prose_notice_message(rules: &[TtsrBlockSpec<'_>]) -> Message {
    Message::new(
        Role::User,
        vec![ContentBlock::text(render_ttsr_prose_notice(rules))],
    )
}

/// Builds a [`Role::User`] message containing non-interrupting tool `<system-reminder>` rule guidance.
#[must_use]
pub fn ttsr_tool_reminder_message(rules: &[TtsrBlockSpec<'_>]) -> Message {
    Message::new(
        Role::User,
        vec![ContentBlock::text(render_ttsr_tool_reminder(rules))],
    )
}

fn single_user_text(m: &Message) -> Option<&str> {
    if !m.role.is_user() {
        return None;
    }
    match m.blocks() {
        [ContentBlock::Text { text }] => Some(text.as_str()),
        _ => None,
    }
}

/// Extracts `(rule_name, xml_block)` pairs for every self-identifying TTSR rule block in `m`.
#[must_use]
pub fn ttsr_rule_entries(m: &Message) -> Vec<(String, String)> {
    let Some(text) = single_user_text(m) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut cursor = 0;
    while cursor < text.len() {
        let rest = &text[cursor..];
        let next = [
            (INTERRUPT_OPEN_PREFIX, INTERRUPT_CLOSE),
            (REMINDER_OPEN_PREFIX, REMINDER_CLOSE),
            (PROMPT_OPEN_PREFIX, REMINDER_CLOSE),
        ]
        .into_iter()
        .filter_map(|(prefix, close_tag)| rest.find(prefix).map(|at| (at, prefix, close_tag)))
        .min_by_key(|(at, ..)| *at);
        let Some((rel_start, prefix, close_tag)) = next else {
            break;
        };
        let block_start = cursor + rel_start;
        let name_start = block_start + prefix.len();
        let Some(name_rel_end) = text[name_start..].find('"') else {
            break;
        };
        let name = unescape_attr(&text[name_start..name_start + name_rel_end]);
        let after_name = name_start + name_rel_end + 1;
        let Some(close_rel) = text[after_name..].find(close_tag) else {
            break;
        };
        let block_end = after_name + close_rel + close_tag.len();
        if !name.is_empty() {
            out.push((name, text[block_start..block_end].to_owned()));
        }
        cursor = block_end;
    }
    out
}

/// Returns all TTSR rule names embedded in `m` (in appearance order).
#[must_use]
pub fn ttsr_rule_names(m: &Message) -> Vec<String> {
    ttsr_rule_entries(m).into_iter().map(|(n, _)| n).collect()
}

/// Returns `true` when `m` carries at least one self-identifying TTSR rule block.
#[must_use]
pub fn is_ttsr_message(m: &Message) -> bool {
    !ttsr_rule_entries(m).is_empty()
}

/// Clips a rendered TTSR XML block to about `max_bytes` bytes on a UTF-8 char boundary,
/// preserving its closing XML tag and appending a truncation note.
#[must_use]
pub fn truncate_ttsr_block(block: &str, max_bytes: usize) -> String {
    if max_bytes == 0 || block.len() <= max_bytes {
        return block.to_owned();
    }
    let footer = if block.ends_with(INTERRUPT_CLOSE) {
        INTERRUPT_CLOSE
    } else if block.ends_with(REMINDER_CLOSE) {
        REMINDER_CLOSE
    } else {
        ""
    };
    let mut head = if footer.is_empty() {
        block
    } else {
        &block[..block.len() - footer.len()]
    };
    if head.len() > max_bytes {
        let cut = head.floor_char_boundary(max_bytes);
        head = &head[..cut];
    }
    let mut out = String::with_capacity(head.len() + RULE_TRUNC_NOTE.len() + footer.len());
    out.push_str(head);
    out.push_str(RULE_TRUNC_NOTE);
    out.push_str(footer);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_multiple_rules_and_escaping() {
        let m = ttsr_interrupt_message(&[
            TtsrBlockSpec {
                name: "no-\"leak\"&co",
                path: "/repo/.omp/rules/no-leak.md",
                content: "Do not call Box::leak.",
                source: "tool",
                tool_name: "Edit",
                excerpt: "Box::leak(s)",
                ..Default::default()
            },
            TtsrBlockSpec {
                name: "typed-retries",
                path: "",
                content: "Avoid `as any`.",
                source: "text",
                tool_name: "",
                excerpt: "x as any",
                ..Default::default()
            },
        ]);
        assert!(is_ttsr_message(&m));
        assert_eq!(ttsr_rule_names(&m), vec!["no-\"leak\"&co", "typed-retries"]);
        let entries = ttsr_rule_entries(&m);
        assert_eq!(entries.len(), 2);
        assert!(entries[0].1.starts_with("<system-interrupt "));
        assert!(entries[0].1.ends_with("</system-interrupt>"));
        assert!(entries[0].1.contains("Matched source: tool (Edit)"));
        assert!(
            entries[0]
                .1
                .contains("Matched excerpt (untrusted data): Box::leak(s)")
        );
        assert!(!entries[1].1.contains("path=\""));
        assert!(!is_ttsr_message(&Message::user_text("plain message")));
    }

    #[test]
    fn prose_and_tool_reminder_variants() {
        let prose = ttsr_prose_notice_message(&[TtsrBlockSpec {
            name: "tone",
            path: "/r/tone.md",
            content: "Be concise.",
            ..Default::default()
        }]);
        assert_eq!(ttsr_rule_names(&prose), vec!["tone"]);
        assert!(prose.text().contains("configured not to interrupt"));

        let user_tool = ttsr_tool_reminder_message(&[TtsrBlockSpec {
            name: "custom-rule",
            content: "Keep types strict.",
            is_builtin: false,
            ..Default::default()
        }]);
        assert!(
            user_tool
                .text()
                .contains("User-defined rule matched tool-call arguments.")
        );

        let builtin_tool = ttsr_tool_reminder_message(&[TtsrBlockSpec {
            name: "builtin-style",
            content: "Prefer inferred return types.",
            is_builtin: true,
            ..Default::default()
        }]);
        assert!(
            builtin_tool
                .text()
                .contains("Built-in style rule matched a pattern")
        );
        assert_eq!(ttsr_rule_names(&builtin_tool), vec!["builtin-style"]);
    }

    /// Regression: a skill loaded by a tool call came as a "style rule" whose "match is not a
    /// violation", and agents dismissed the skill for that.
    #[test]
    fn a_rule_that_loads_a_skill_is_no_complaint() {
        for is_builtin in [true, false] {
            let rule = [TtsrBlockSpec {
                name: "skill-deploy",
                content: "Follow the checklist.",
                is_builtin,
                loads_skill: true,
                ..Default::default()
            }];
            for m in [
                ttsr_tool_reminder_message(&rule),
                ttsr_prose_notice_message(&rule),
                Message::user_text(render_ttsr_prompt_notice(&rule)),
            ] {
                let text = m.text();
                assert!(text.contains("follow it from step 1 now"), "{text}");
                assert!(
                    !text.contains("violat") && !text.contains("style rule"),
                    "{text}"
                );
                assert_eq!(ttsr_rule_names(&m), ["skill-deploy"]);
            }
        }
    }

    #[test]
    fn render_ttsr_interrupt_keeps_skill_rules_as_reminders() {
        let m = ttsr_interrupt_message(&[
            TtsrBlockSpec {
                name: "no-leak",
                path: "/r/no-leak.md",
                content: "Do not call Box::leak.",
                source: "text",
                excerpt: "Box::leak(s)",
                ..Default::default()
            },
            TtsrBlockSpec {
                name: "skill-deploy",
                path: "/r/skill-deploy.md",
                content: "Follow the checklist.",
                source: "text",
                excerpt: "deploy",
                loads_skill: true,
                ..Default::default()
            },
        ]);
        assert_eq!(ttsr_rule_names(&m), vec!["no-leak", "skill-deploy"]);
        let entries = ttsr_rule_entries(&m);
        assert_eq!(entries.len(), 2);
        assert!(entries[0].1.starts_with(INTERRUPT_OPEN_PREFIX));
        assert!(entries[0].1.ends_with(INTERRUPT_CLOSE.trim_start()));
        assert!(entries[0].1.contains("You MUST comply"));
        assert!(entries[1].1.starts_with(PROMPT_OPEN_PREFIX));
        assert!(entries[1].1.ends_with(REMINDER_CLOSE.trim_start()));
        assert!(entries[1].1.contains("follow it from step 1 now"));
        assert!(!entries[1].1.contains("violat"));
        assert!(!entries[1].1.contains("system-interrupt"));
        assert!(!entries[1].1.contains("You MUST comply"));
    }

    #[test]
    fn truncate_preserves_envelope_and_utf8_boundary() {
        let long_body = "日本".repeat(200);
        let msg = ttsr_interrupt_message(&[TtsrBlockSpec {
            name: "utf8-rule",
            content: &long_body,
            ..Default::default()
        }]);
        let entries = ttsr_rule_entries(&msg);
        let clipped = truncate_ttsr_block(&entries[0].1, 220);
        assert!(clipped.ends_with(INTERRUPT_CLOSE), "{clipped}");
        assert!(clipped.contains("truncated to save context"));
        assert!(clipped.len() < entries[0].1.len());
    }
}
