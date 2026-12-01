//! Ports `panel.go`: what the Compress tool reports back to the model.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use super::compress::ApplyResult;
use super::refs::{find_block, ref_to_index};
use super::types::{CompressionBlock, CompressionState, CoreMessage, round_half_up, sl};

/// Mirrors `NoRangesMessage`.
pub const NO_RANGES_MESSAGE: &str = "No ranges provided.";

static PANEL_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bb\d+\(T\d+\)=").expect("static pattern"));

/// Mirrors `FormatTokens`: exact below 1000, one decimal below 10000, whole thousands above.
pub fn format_tokens(n: i64) -> String {
    if n < 1000 {
        n.to_string()
    } else if n < 10000 {
        format!("{:.1}K", n as f64 / 1000.0)
    } else {
        format!("{}K", round_half_up(n as f64 / 1000.0))
    }
}

/// Mirrors `PanelInput`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PanelInput {
    #[serde(rename = "Result")]
    pub result: ApplyResult,
    #[serde(rename = "BeforeTokens")]
    pub before_tokens: i64,
    #[serde(rename = "AfterTokens")]
    pub after_tokens: i64,
    #[serde(rename = "Messages")]
    pub messages: Option<Vec<CoreMessage>>,
}

/// Mirrors `FormatPanel`: each block line reports the span it actually covers.
pub fn format_panel(input: &PanelInput) -> String {
    let r = &input.result;
    let mut b = String::new();
    let created = sl(&r.blocks_created);
    if created.is_empty() {
        b.push_str("▣ noa | 0 blocks created");
        if !sl(&r.errors).is_empty() {
            b.push('\n');
            for e in sl(&r.errors) {
                b.push_str(&format!("  error: {e}\n"));
            }
        }
        for w in sl(&r.warnings) {
            b.push_str(&format!("  warn: {w}\n"));
        }
        return b.trim_end_matches('\n').to_owned();
    }
    let reclaimed = input.before_tokens.wrapping_sub(input.after_tokens);
    b.push_str(&format!(
        "▣ noa | {} → {} tokens (~{} reclaimed)\n",
        format_tokens(input.before_tokens),
        format_tokens(input.after_tokens),
        format_tokens(reclaimed.max(0))
    ));
    let covered: HashSet<&str> = created
        .iter()
        .flat_map(|blk| blk.effective().iter().map(String::as_str))
        .collect();
    for blk in created {
        let star = if span_has_uncovered(blk, &r.state, &covered) {
            "*"
        } else {
            ""
        };
        b.push_str(&format!(
            "  {}(T{})={}–{}{star} → {}\n",
            blk.block_id, blk.tier, blk.start_ref, blk.end_ref, blk.archive_path
        ));
    }
    let surviving = sl(&r.surviving_block_ids);
    if !surviving.is_empty() {
        let parts: Vec<String> = surviving
            .iter()
            .map(|id| match find_block(&r.state, id) {
                Some(blk) => format!("{id}(T{})", blk.tier),
                None => id.clone(),
            })
            .collect();
        b.push_str(&format!(
            "  note: {} was inside the requested range but was not consumed\n",
            parts.join(", ")
        ));
        b.push_str(
            "        (only the lowest tier present is absorbed). Compress that layer separately.\n",
        );
    }
    for e in sl(&r.errors) {
        b.push_str(&format!("  error: {e}\n"));
    }
    for w in sl(&r.warnings) {
        b.push_str(&format!("  warn: {w}\n"));
    }
    b.trim_end_matches('\n').to_owned()
}

fn span_has_uncovered(
    blk: &CompressionBlock,
    state: &CompressionState,
    covered: &HashSet<&str>,
) -> bool {
    let (Some(lo), Some(hi)) = (ref_to_index(&blk.start_ref), ref_to_index(&blk.end_ref)) else {
        return false;
    };
    state.message_refs.by_ref.iter().any(|(r, raw)| {
        ref_to_index(r).is_some_and(|n| n >= lo && n <= hi) && !covered.contains(raw.as_str())
    })
}

/// Mirrors `PanelBlockCount`.
pub fn panel_block_count(panel: &str) -> i64 {
    PANEL_BLOCK_RE.find_iter(panel).count() as i64
}
