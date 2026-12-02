//! Rendering TTSR rule payloads via `noruma_llm::ttsrmsg` and bounded match-excerpt extraction.

use std::ops::Range;

use noruma_harness::{TtsrAction, TtsrRuleInfo};
use noruma_llm::ttsrmsg::{
    TtsrBlockSpec, render_ttsr_interrupt, render_ttsr_prose_notice, render_ttsr_tool_reminder,
};

const MAX_EXCERPT_BYTES: usize = 160;

/// Extracts a short, single-line UTF-8-safe excerpt around `span` inside `haystack`.
pub fn bounded_excerpt(haystack: &str, span: Range<usize>) -> String {
    if haystack.is_empty() || span.start > haystack.len() || span.end > haystack.len() {
        return String::new();
    }
    let half_context = 40usize;
    let raw_start = span.start.saturating_sub(half_context);
    let raw_end = (span.end.saturating_add(half_context)).min(haystack.len());

    let start = floor_char_boundary(haystack, raw_start);
    let mut end = ceil_char_boundary(haystack, raw_end);
    if end.saturating_sub(start) > MAX_EXCERPT_BYTES {
        end = floor_char_boundary(haystack, start + MAX_EXCERPT_BYTES);
    }
    if end < start {
        return String::new();
    }

    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    for ch in haystack[start..end].chars() {
        match ch {
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '\t' => out.push(' '),
            c => out.push(c),
        }
    }
    if end < haystack.len() {
        out.push('…');
    }
    out
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// Renders one or more triggered rules for the given [`TtsrAction`].
pub fn render_rules(action: TtsrAction, rules: &[TtsrRuleInfo]) -> String {
    if rules.is_empty() {
        return String::new();
    }
    let specs: Vec<TtsrBlockSpec<'_>> = rules
        .iter()
        .map(|r| TtsrBlockSpec {
            name: &r.name,
            path: &r.path,
            content: &r.content,
            source: &r.source,
            tool_name: &r.tool_name,
            excerpt: &r.excerpt,
            is_builtin: r.is_builtin,
        })
        .collect();
    match action {
        TtsrAction::Interrupt => render_ttsr_interrupt(&specs),
        TtsrAction::DeferProse => render_ttsr_prose_notice(&specs),
        TtsrAction::ToolReminder => render_ttsr_tool_reminder(&specs),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excerpt_is_utf8_safe_and_bounded() {
        let s = format!("{}Box::leak(x){}", "あ".repeat(50), "い".repeat(50));
        let pos = s.find("Box::leak").unwrap();
        let ex = bounded_excerpt(&s, pos..pos + 9);
        assert!(ex.contains("Box::leak"));
        assert!(ex.starts_with('…'));
        assert!(ex.ends_with('…'));
    }
}
