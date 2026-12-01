//! Guards: outgoing tool-result trimming, dead-range refusal, and overflow window parsing.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::LazyLock;

use noruma_noa::types::{COMPRESS_TOOL_NAME, CT_TOOL_RESULT, DEAD_REPEAT_REJECT};
use noruma_noa::{CompressRange, CompressionState, CoreMessage, active_block_spans};
use regex::Regex;

const BOUND_MIN_RUNES: usize = 512;
const BOUND_KEEP_RUNES: usize = 128;
const BOUND_MARKER: &str = "\n[noa: tool result shortened for this request only; the full original is retained in the session history]\n";

pub(crate) fn bound_tool_copies(
    view: Vec<CoreMessage>,
    target: i64,
    mut size: impl FnMut(&[CoreMessage]) -> i64,
) -> (Vec<CoreMessage>, i64) {
    let runes = |m: &CoreMessage| m.text.chars().count();
    let mut candidates: Vec<usize> = (0..view.len())
        .filter(|&i| {
            let m = &view[i];
            m.content_type == CT_TOOL_RESULT
                && m.tool_name != COMPRESS_TOOL_NAME
                && runes(m) > BOUND_MIN_RUNES
        })
        .collect();
    if candidates.is_empty() || size(&view) <= target {
        return (view, 0);
    }
    candidates.sort_by_key(|&i| std::cmp::Reverse(runes(&view[i])));
    let mut out = view;
    let mut trimmed = 0;
    for i in candidates {
        let r: Vec<char> = out[i].text.chars().collect();
        let head: String = r[..BOUND_KEEP_RUNES].iter().collect();
        let tail: String = r[r.len() - BOUND_KEEP_RUNES..].iter().collect();
        out[i].text = format!("{head}{BOUND_MARKER}{tail}");
        trimmed += 1;
        if size(&out) <= target {
            break;
        }
    }
    (out, trimmed)
}

/// Refuses repeated submissions of range sets that already failed.
#[derive(Clone, Debug, Default)]
pub struct DeadRangeTracker {
    seen: HashMap<String, i64>,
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
    pub fn new() -> DeadRangeTracker {
        DeadRangeTracker::default()
    }

    pub fn check(&self, ranges: &[CompressRange], state: &CompressionState) -> String {
        if ranges.is_empty()
            || self.seen.get(&signature(ranges)).copied().unwrap_or(0) < DEAD_REPEAT_REJECT
        {
            return String::new();
        }
        let mut b = format!(
            "This exact range set has already failed {DEAD_REPEAT_REJECT} times and will fail again — \
             the refs do not resolve against the current context. Do not resubmit it."
        );
        let spans = active_block_spans(state);
        if !spans.is_empty() {
            let live: Vec<String> = spans
                .iter()
                .map(|s| format!("{}(T{})={}–{}", s.block_id, s.tier, s.start_ref, s.end_ref))
                .collect();
            let _ = write!(
                b,
                "\nLive blocks you can target instead: {}.",
                live.join(", ")
            );
        }
        b.push_str("\nOtherwise use the refs shown in the <noa-ref> tags of the current context.");
        b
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
    learned_window: i64,
    armed: bool,
}

impl OverflowState {
    pub(crate) fn arm(&mut self, configured: i64) {
        self.armed = true;
        if self.learned_window == 0 {
            self.learned_window = configured;
        }
    }

    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }

    pub(crate) fn armed_floor(&self) -> i64 {
        if !self.armed || self.learned_window <= 0 {
            return 0;
        }
        (self.learned_window as f64 * 0.95) as i64
    }

    pub(crate) fn learn(&mut self, window: i64) {
        if window > 0 {
            self.learned_window = window;
        }
    }
}

static WINDOW_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"(?i)maximum context length is (\d+)",
        r"(?i)context (?:window|length) (?:of|is) (\d+)",
        r"(?i)max(?:imum)?[ _-]?tokens?[^0-9]{0,20}(\d{4,})",
        r"(?i)limit(?:ed)? to (\d{4,}) tokens",
    ]
    .iter()
    .map(|p| Regex::new(p).unwrap_or_else(|e| panic!("regex compile({p}): {e}")))
    .collect()
});

/// Extracts the context window reported in an overflow error message, or 0.
pub fn parse_overflow_window(msg: &str) -> i64 {
    for re in WINDOW_PATTERNS.iter() {
        if let Some(c) = re.captures(msg)
            && let Some(m) = c.get(1)
            && let Ok(n) = m.as_str().parse::<i64>()
            && n > 0
        {
            return n;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn big(tool: &str, n: usize) -> CoreMessage {
        CoreMessage {
            content_type: CT_TOOL_RESULT.into(),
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
        let total = |v: &[CoreMessage]| v.iter().map(|m| m.text.chars().count() as i64).sum();
        let (out, n) = bound_tool_copies(view, 5000 + 600 + 400, total);
        assert_eq!(n, 1);
        assert_eq!(out[1].text.chars().count(), 5000);
        assert_eq!(
            out[2].text.chars().count(),
            256 + BOUND_MARKER.chars().count()
        );
        assert_eq!(out[0].text.chars().count(), 600);
    }

    #[test]
    fn bound_leaves_a_fitting_view_alone() {
        let view = vec![big("Read", 600)];
        let (out, n) = bound_tool_copies(view.clone(), 10_000, |_| 1);
        assert_eq!((out, n), (view, 0));
    }

    #[test]
    fn overflow_floor() {
        let mut o = OverflowState::default();
        assert_eq!(o.armed_floor(), 0);
        o.learn(128_000);
        o.arm(200_000);
        assert_eq!(o.armed_floor(), 121_600);
        o.disarm();
        assert_eq!(o.armed_floor(), 0);
    }
}
