//! Guards: outgoing tool-result trimming, dead-range refusal, and overflow window parsing.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::LazyLock;

use noruma_noa::types::{COMPRESS_TOOL_NAME, DEAD_REPEAT_REJECT};
use noruma_noa::{
    CompressRange, CompressionState, CoreMessage, NoaContentType, active_block_spans,
};
use regex::{Regex, RegexSet};

const BOUND_MIN_RUNES: usize = 512;
const BOUND_KEEP_RUNES: usize = 128;
const BOUND_MARKER: &str = "\n[noa: tool result shortened for this request only; the full original is retained in the session history]\n";

fn shorten_middle(text: &str, keep: usize) -> String {
    let head_end = text
        .char_indices()
        .nth(keep)
        .map_or(text.len(), |(idx, _)| idx);
    let tail_start = text
        .char_indices()
        .rev()
        .nth(keep.saturating_sub(1))
        .map_or(0, |(idx, _)| idx);
    let mut out = String::with_capacity(head_end + BOUND_MARKER.len() + (text.len() - tail_start));
    out.push_str(&text[..head_end]);
    out.push_str(BOUND_MARKER);
    out.push_str(&text[tail_start..]);
    out
}

pub(crate) fn bound_tool_copies(
    view: Vec<CoreMessage>,
    target: u64,
    mut total: u64,
    mut cost: impl FnMut(&CoreMessage) -> u64,
) -> (Vec<CoreMessage>, usize) {
    let runes = |m: &CoreMessage| m.text.chars().count();
    let mut candidates: Vec<(usize, usize)> = view
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            if m.content_type == NoaContentType::ToolResult && m.tool_name != COMPRESS_TOOL_NAME {
                let n = runes(m);
                (n > BOUND_MIN_RUNES).then_some((i, n))
            } else {
                None
            }
        })
        .collect();
    if candidates.is_empty() || total <= target {
        return (view, 0);
    }
    candidates.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let mut out = view;
    let mut trimmed = 0usize;
    for (i, _) in candidates {
        let old = cost(&out[i]);
        out[i].text = shorten_middle(&out[i].text, BOUND_KEEP_RUNES);
        total = total.saturating_sub(old).saturating_add(cost(&out[i]));
        trimmed += 1;
        if total <= target {
            break;
        }
    }
    (out, trimmed)
}

/// Refuses repeated submissions of range sets that already failed.
#[derive(Clone, Debug, Default)]
pub struct DeadRangeTracker {
    seen: HashMap<String, usize>,
}

fn signature(ranges: &[CompressRange]) -> String {
    let mut parts: Vec<String> = ranges
        .iter()
        .map(|r| {
            format!(
                "{}..{}",
                r.start_ref.trim().to_lowercase(),
                r.end_ref.trim().to_lowercase()
            )
        })
        .collect();
    parts.sort();
    parts.join(",")
}

impl DeadRangeTracker {
    #[must_use]
    pub fn new() -> DeadRangeTracker {
        DeadRangeTracker::default()
    }

    #[must_use]
    pub fn check(&self, ranges: &[CompressRange], state: &CompressionState) -> Option<String> {
        if ranges.is_empty()
            || self.seen.get(&signature(ranges)).copied().unwrap_or(0) < DEAD_REPEAT_REJECT
        {
            return None;
        }
        let mut b = format!(
            "This exact range set has already failed {DEAD_REPEAT_REJECT} times and will fail again — \
             the refs do not resolve against the current context. Do not resubmit it."
        );
        let spans = active_block_spans(state);
        if !spans.is_empty() {
            let live: Vec<String> = spans
                .iter()
                .map(|s| {
                    format!(
                        "{}(T{})={}–{}",
                        s.block_id,
                        s.tier.as_u8(),
                        s.start_ref,
                        s.end_ref
                    )
                })
                .collect();
            let _ = write!(
                b,
                "\nLive blocks you can target instead: {}.",
                live.join(", ")
            );
        }
        b.push_str("\nOtherwise use the refs shown in the <noa-ref> tags of the current context.");
        Some(b)
    }

    pub fn record(&mut self, ranges: &[CompressRange]) {
        if !ranges.is_empty() {
            *self.seen.entry(signature(ranges)).or_insert(0) += 1;
        }
    }

    pub fn reset(&mut self) {
        self.seen.clear();
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OverflowState {
    learned_window: u64,
    armed: bool,
}

impl OverflowState {
    pub(crate) fn arm(&mut self, configured: u64) {
        self.armed = true;
        if self.learned_window == 0 {
            self.learned_window = configured;
        }
    }

    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }

    pub(crate) fn armed_floor(&self) -> u64 {
        if !self.armed || self.learned_window == 0 {
            return 0;
        }
        (self.learned_window as f64 * 0.95) as u64
    }

    pub(crate) fn learn(&mut self, window: Option<u64>) {
        if let Some(w) = window
            && w > 0
        {
            self.learned_window = w;
        }
    }
}

const WINDOW_PATTERN_SRCS: [&str; 4] = [
    r"(?i)maximum context length is (\d+)",
    r"(?i)context (?:window|length) (?:of|is) (\d+)",
    r"(?i)max(?:imum)?[ _-]?tokens?[^0-9]{0,20}(\d{4,})",
    r"(?i)limit(?:ed)? to (\d{4,}) tokens",
];

static WINDOW_SET: LazyLock<RegexSet> = LazyLock::new(|| {
    RegexSet::new(WINDOW_PATTERN_SRCS).expect("fixed overflow window RegexSet compiles")
});

static WINDOW_PATTERNS: LazyLock<[Regex; 4]> = LazyLock::new(|| {
    WINDOW_PATTERN_SRCS.map(|p| Regex::new(p).expect("fixed overflow window regex compiles"))
});

/// Extracts the context window reported in an overflow error message, if present.
#[must_use]
pub fn parse_overflow_window(msg: &str) -> Option<u64> {
    if !WINDOW_SET.is_match(msg) {
        return None;
    }
    for idx in WINDOW_SET.matches(msg) {
        if let Some(c) = WINDOW_PATTERNS[idx].captures(msg)
            && let Some(m) = c.get(1)
            && let Ok(n) = m.as_str().parse::<u64>()
            && n > 0
        {
            return Some(n);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn big(tool: &str, n: usize) -> CoreMessage {
        CoreMessage {
            content_type: NoaContentType::ToolResult,
            tool_name: tool.into(),
            text: "é".repeat(n),
            ..CoreMessage::default()
        }
    }

    #[test]
    fn bound_trims_largest_first_and_spares_compress() {
        let view = vec![
            big("Read", 600),
            big(COMPRESS_TOOL_NAME, 5000),
            big("Bash", 2000),
        ];
        let total = view.iter().map(|m| m.text.chars().count() as u64).sum();
        let (out, n) = bound_tool_copies(view, 5000 + 600 + 400, total, |m| {
            m.text.chars().count() as u64
        });
        assert_eq!(n, 1);
        assert_eq!(out[1].text.chars().count(), 5000);
        assert_eq!(
            out[2].text.chars().count(),
            256 + BOUND_MARKER.chars().count()
        );
        assert_eq!(out[0].text.chars().count(), 600);
    }

    #[test]
    fn trimming_cost_is_linear_in_the_number_of_results() {
        for n in [10, 50, 100] {
            let view = vec![big("Read", 8192); n];
            let mut calls = 0;
            let (out, trimmed) = bound_tool_copies(view, 5000, 5000 + 4096 * n as u64, |m| {
                calls += 1;
                (m.text.len() / 4) as u64
            });
            assert_eq!((trimmed, calls), (n, 2 * n));
            assert!(out.iter().all(|m| m.text.contains(BOUND_MARKER)));
        }
    }

    #[test]
    fn bound_leaves_a_fitting_view_alone() {
        let view = vec![big("Read", 600)];
        let (out, n) = bound_tool_copies(view.clone(), 10_000, 1, |_| 1);
        assert_eq!((out, n), (view, 0));
    }

    #[test]
    fn overflow_floor() {
        let mut o = OverflowState::default();
        assert_eq!(o.armed_floor(), 0);
        o.learn(Some(128_000));
        o.arm(200_000);
        assert_eq!(o.armed_floor(), 121_600);
        o.disarm();
        assert_eq!(o.armed_floor(), 0);
    }
}
