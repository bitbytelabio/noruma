//! Folds harness events into transcript entries and renders them as lines.

use noruma_harness::Event;
use noruma_llm::types::ContentBlock;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use serde_json::Value;

use crate::theme::{ACCENT, CODE, ERR, MUTED, OK};

/// Entries rendered; older ones stay in memory but off screen, keeping scroll offsets in `u16`.
const VISIBLE_ENTRIES: usize = 500;
const TOOL_SUMMARY_CHARS: usize = 60;
const TOOL_INPUT_LINES: usize = 40;
const TOOL_RESULT_LINES: usize = 200;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Entry {
    User {
        text: String,
        steer: bool,
    },
    Assistant(String),
    Thinking(String),
    Tool {
        id: String,
        name: String,
        input: String,
        /// Result text and whether it is an error; `None` while running.
        result: Option<(String, bool)>,
    },
    Notice(String),
}

#[derive(Debug, Default)]
pub(crate) struct Transcript {
    pub entries: Vec<Entry>,
    /// Index after the last user entry: a TTSR rewind never removes entries before it.
    turn_start: usize,
}

impl Transcript {
    pub(crate) fn push_user(&mut self, text: String, steer: bool) {
        self.entries.push(Entry::User { text, steer });
        self.turn_start = self.entries.len();
    }

    pub(crate) fn apply(&mut self, ev: Event) {
        match ev {
            Event::Text(d) => match self.entries.last_mut() {
                Some(Entry::Assistant(s)) => s.push_str(&d),
                _ => self.entries.push(Entry::Assistant(d)),
            },
            Event::Thinking(d) => match self.entries.last_mut() {
                Some(Entry::Thinking(s)) => s.push_str(&d),
                _ => self.entries.push(Entry::Thinking(d)),
            },
            Event::ToolUse(ContentBlock::ToolUse {
                id, name, input, ..
            }) => self.entries.push(Entry::Tool {
                id,
                name,
                input: input.map(|r| r.get().to_owned()).unwrap_or_default(),
                result: None,
            }),
            Event::ToolResult(ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            }) => {
                let text = content
                    .iter()
                    .filter_map(ContentBlock::as_text)
                    .collect::<Vec<_>>()
                    .join("\n");
                let tool = self.entries.iter_mut().rev().find_map(|e| match e {
                    Entry::Tool { id, result, .. } if *id == tool_use_id => Some(result),
                    _ => None,
                });
                match tool {
                    Some(result) => *result = Some((text, is_error)),
                    None => self
                        .entries
                        .push(Entry::Notice("result for unknown tool call".into())),
                }
            }
            Event::Ttsr(t) => {
                if t.discarded {
                    while self.entries.len() > self.turn_start
                        && matches!(
                            self.entries.last(),
                            Some(Entry::Assistant(_) | Entry::Thinking(_))
                        )
                    {
                        self.entries.pop();
                    }
                }
                let names = t
                    .rules
                    .iter()
                    .map(|r| r.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                self.entries.push(Entry::Notice(format!(
                    "stream rule {names} ({:?})",
                    t.action
                )));
            }
            Event::Goal(g) => self.entries.push(Entry::Notice(format!(
                "goal {:?} #{}: {}",
                g.kind, g.iteration, g.message
            ))),
            Event::Result(t) => {
                self.entries.push(Entry::Notice(format!(
                    "{} · {} turns · in {} / out {}",
                    t.reason, t.turns, t.usage.input_tokens, t.usage.output_tokens
                )));
                if let Some(e) = &t.err {
                    self.entries.push(Entry::Notice(format!("error: {e}")));
                }
            }
            // Usage and Progress feed the status bar (see `App::on_agent`); tool events with
            // other block kinds carry nothing to show.
            _ => {}
        }
    }

    pub(crate) fn lines(&self, show_thinking: bool, expand_tools: bool) -> Vec<Line<'static>> {
        let muted = Style::new().fg(MUTED);
        let mut out = Vec::new();
        let start = self.entries.len().saturating_sub(VISIBLE_ENTRIES);
        for (i, entry) in self.entries[start..].iter().enumerate() {
            if i > 0 {
                out.push(Line::default());
            }
            match entry {
                Entry::User { text, steer } => {
                    for (j, line) in text.split('\n').enumerate() {
                        let mut spans = Vec::with_capacity(3);
                        if j == 0 {
                            spans.push(Span::styled("› ", Style::new().fg(ACCENT)));
                            if *steer {
                                spans.push(Span::styled("(steer) ", muted));
                            }
                        } else {
                            spans.push(Span::raw("  "));
                        }
                        spans.push(Span::raw(line.to_owned()));
                        out.push(Line::from(spans));
                    }
                }
                Entry::Assistant(text) => {
                    let mut in_code = false;
                    for line in text.split('\n') {
                        let fence = line.trim_start().starts_with("```");
                        if fence || in_code {
                            out.push(Line::styled(line.to_owned(), Style::new().fg(CODE)));
                        } else {
                            out.push(Line::raw(line.to_owned()));
                        }
                        if fence {
                            in_code = !in_code;
                        }
                    }
                }
                Entry::Thinking(text) if show_thinking => {
                    let style = muted.add_modifier(Modifier::ITALIC);
                    out.extend(text.split('\n').map(|l| Line::styled(l.to_owned(), style)));
                }
                Entry::Thinking(text) => out.push(Line::styled(
                    format!("▸ thinking ({} lines)", text.lines().count()),
                    muted,
                )),
                Entry::Tool {
                    name,
                    input,
                    result,
                    ..
                } => tool_lines(&mut out, name, input, result.as_ref(), expand_tools),
                Entry::Notice(text) => {
                    out.extend(text.split('\n').map(|l| Line::styled(l.to_owned(), muted)));
                }
            }
        }
        out
    }
}

fn tool_lines(
    out: &mut Vec<Line<'static>>,
    name: &str,
    input: &str,
    result: Option<&(String, bool)>,
    expand: bool,
) {
    let muted = Style::new().fg(MUTED);
    let mut header = vec![
        Span::styled(if expand { "▾ " } else { "▸ " }, Style::new().fg(ACCENT)),
        Span::styled(name.to_owned(), Style::new().add_modifier(Modifier::BOLD)),
    ];
    if !expand {
        header.push(Span::styled(format!(" {}", one_line(input)), muted));
    }
    header.push(match result {
        None => Span::styled(" …", muted),
        Some((_, true)) => Span::styled(" ✗", Style::new().fg(ERR)),
        Some((_, false)) => Span::styled(" ✓", Style::new().fg(OK)),
    });
    let result_lines = result.map_or(0, |(text, _)| text.lines().count());
    if !expand && result_lines > 1 {
        header.push(Span::styled(
            format!(" (+{} lines)", result_lines - 1),
            muted,
        ));
    }
    out.push(Line::from(header));
    if !expand {
        return;
    }
    let pretty = serde_json::from_str::<Value>(input)
        .ok()
        .and_then(|v| serde_json::to_string_pretty(&v).ok());
    let input = pretty.as_deref().unwrap_or(input);
    push_capped(out, input, TOOL_INPUT_LINES, muted);
    if let Some((text, is_error)) = result {
        let style = if *is_error {
            Style::new().fg(ERR)
        } else {
            Style::new()
        };
        push_capped(out, text, TOOL_RESULT_LINES, style);
    }
}

fn push_capped(out: &mut Vec<Line<'static>>, text: &str, max: usize, style: Style) {
    let total = text.lines().count();
    out.extend(
        text.lines()
            .take(max)
            .map(|l| Line::styled(format!("  {l}"), style)),
    );
    if total > max {
        out.push(Line::styled(
            format!("  … {} more lines", total - max),
            Style::new().fg(MUTED),
        ));
    }
}

/// `s` on one line, cut to [`TOOL_SUMMARY_CHARS`] chars.
fn one_line(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(TOOL_SUMMARY_CHARS)
        .collect();
    if s.chars().nth(TOOL_SUMMARY_CHARS).is_some() {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use noruma_harness::{TtsrAction, TtsrEvent};

    use super::*;

    fn text_of(lines: &[Line<'_>]) -> Vec<String> {
        lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect()
    }

    #[test]
    fn text_deltas_merge_into_one_assistant_entry() {
        let mut t = Transcript::default();
        t.apply(Event::Text("a".into()));
        t.apply(Event::Text("b".into()));
        assert_eq!(t.entries, [Entry::Assistant("ab".into())]);
    }

    #[test]
    fn tool_card_collapses_to_a_summary_line() {
        let mut t = Transcript::default();
        t.apply(Event::ToolUse(ContentBlock::tool_use("t1", "Bash", None)));
        let collapsed = text_of(&t.lines(false, false));
        assert!(collapsed[0].contains('…'), "running tool: {collapsed:?}");
        t.apply(Event::ToolResult(ContentBlock::tool_result_text(
            "t1", "l1\nl2", false,
        )));
        let collapsed = text_of(&t.lines(false, false));
        assert_eq!(collapsed.len(), 1);
        let header = &collapsed[0];
        assert!(
            header.contains("▸ Bash") && header.contains('✓') && header.contains("(+1 lines)"),
            "{header}"
        );
        let expanded = text_of(&t.lines(false, true));
        assert!(expanded.iter().any(|l| l == "  l2"), "{expanded:?}");
    }

    #[test]
    fn unknown_tool_result_becomes_a_notice() {
        let mut t = Transcript::default();
        t.apply(Event::ToolResult(ContentBlock::tool_result_text(
            "nope", "x", true,
        )));
        assert_eq!(
            t.entries,
            [Entry::Notice("result for unknown tool call".into())]
        );
    }

    #[test]
    fn discarded_ttsr_rewinds_the_partial_reply_only() {
        let mut t = Transcript::default();
        t.push_user("hi".into(), false);
        t.apply(Event::Text("x".into()));
        t.apply(Event::Ttsr(TtsrEvent {
            action: TtsrAction::Interrupt,
            rules: Vec::new(),
            discarded: true,
        }));
        assert_eq!(t.entries.len(), 2, "{:?}", t.entries);
        assert!(matches!(t.entries[0], Entry::User { .. }));
        assert!(matches!(&t.entries[1], Entry::Notice(n) if n.starts_with("stream rule")));
    }

    #[test]
    fn code_fences_are_coloured() {
        let mut t = Transcript::default();
        t.apply(Event::Text("a\n```\ncode\n```\nb".into()));
        let lines = t.lines(false, false);
        let colours: Vec<_> = lines.iter().map(|l| l.style.fg).collect();
        assert_eq!(colours, [None, Some(CODE), Some(CODE), Some(CODE), None]);
    }
}
