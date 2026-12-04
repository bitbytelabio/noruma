//! Compress tool response panel formatting and block-line counter.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use super::compress::ApplyResult;
use super::refs::{find_block, ref_to_index};
use super::types::{
    CompressionBlock, CompressionState, CoreMessage, de_null_default, round_half_up_u64,
};

/// Standard tool response when a Compress call carries no ranges.
pub const NO_RANGES_MESSAGE: &str = "No ranges provided.";

static PANEL_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bb\d+\(T\d+\)=").expect("static pattern"));

/// Formats a token count: exact below 1000, one decimal below 10000, whole thousands above.
#[must_use]
pub fn format_tokens(n: u64) -> String {
    if n < 1000 {
        n.to_string()
    } else if n < 10_000 {
        format!("{:.1}K", n as f64 / 1000.0)
    } else {
        format!("{}K", round_half_up_u64(n as f64 / 1000.0))
    }
}

/// Input to [`format_panel`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PanelInput {
    #[serde(alias = "Result", deserialize_with = "de_null_default")]
    pub result: ApplyResult,
    #[serde(alias = "BeforeTokens", deserialize_with = "de_null_default")]
    pub before_tokens: u64,
    #[serde(alias = "AfterTokens", deserialize_with = "de_null_default")]
    pub after_tokens: u64,
    #[serde(alias = "Messages", deserialize_with = "de_null_default")]
    pub messages: Vec<CoreMessage>,
}

/// Renders the panel returned by the Compress tool to the model.
#[must_use]
pub fn format_panel(input: &PanelInput) -> String {
    let r = &input.result;
    let mut b = String::new();
    let created = &r.blocks_created;
    if created.is_empty() {
        b.push_str("▣ noa | 0 blocks created");
        if !r.errors.is_empty() {
            b.push('\n');
            for e in &r.errors {
                let _ = writeln!(b, "  error: {e}");
            }
        }
        for w in &r.warnings {
            let _ = writeln!(b, "  warn: {w}");
        }
        return b.trim_end_matches('\n').to_owned();
    }
    let reclaimed = input.before_tokens.saturating_sub(input.after_tokens);
    let _ = writeln!(
        b,
        "▣ noa | {} → {} tokens (~{} reclaimed)",
        format_tokens(input.before_tokens),
        format_tokens(input.after_tokens),
        format_tokens(reclaimed)
    );
    let covered: HashSet<&str> = created
        .iter()
        .flat_map(|blk| blk.effective_message_ids.iter().map(String::as_str))
        .collect();
    for blk in created {
        let star = if span_has_uncovered(blk, &r.state, &covered) {
            "*"
        } else {
            ""
        };
        let _ = writeln!(
            b,
            "  {}(T{})={}–{}{star} → {}",
            blk.block_id, blk.tier, blk.start_ref, blk.end_ref, blk.archive_path
        );
    }
    if !r.surviving_block_ids.is_empty() {
        b.push_str("  note: ");
        for (i, id) in r.surviving_block_ids.iter().enumerate() {
            if i > 0 {
                b.push_str(", ");
            }
            match find_block(&r.state, id) {
                Some(blk) => {
                    let _ = write!(b, "{id}(T{})", blk.tier);
                }
                None => b.push_str(id),
            }
        }
        b.push_str(" was inside the requested range but was not consumed\n");
        b.push_str(
            "        (only the lowest tier present is absorbed). Compress that layer separately.\n",
        );
    }
    for e in &r.errors {
        let _ = writeln!(b, "  error: {e}");
    }
    for w in &r.warnings {
        let _ = writeln!(b, "  warn: {w}");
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

/// Counts `bN(TN)=` block entries reported in a formatted panel.
#[must_use]
pub fn panel_block_count(panel: &str) -> usize {
    PANEL_BLOCK_RE.find_iter(panel).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::block;
    use crate::types::Tier;

    #[test]
    fn format_tokens_thresholds() {
        assert_eq!(format_tokens(0), "0");
        assert_eq!(format_tokens(999), "999");
        assert_eq!(format_tokens(1000), "1.0K");
        assert_eq!(format_tokens(2500), "2.5K");
        assert_eq!(format_tokens(9999), "10.0K");
        assert_eq!(format_tokens(10_000), "10K");
        assert_eq!(format_tokens(50_500), "51K");
    }

    #[test]
    fn format_panel_empty_and_created() {
        let empty = format_panel(&PanelInput {
            result: ApplyResult {
                errors: vec!["bad ref".into()],
                warnings: vec!["snapped".into()],
                ..ApplyResult::default()
            },
            ..PanelInput::default()
        });
        assert_eq!(
            empty,
            "▣ noa | 0 blocks created\n  error: bad ref\n  warn: snapped"
        );
        assert_eq!(panel_block_count(&empty), 0);

        let b1 = CompressionBlock {
            start_ref: "m00001".into(),
            end_ref: "m00003".into(),
            archive_path: "/a/b1.md".into(),
            ..block("b1", Tier::T1, true, &["a1", "a3"])
        };
        let b2 = block("b2", Tier::T2, true, &[]);
        let mut st = CompressionState::default();
        st.message_refs.by_ref.insert("m00001".into(), "a1".into());
        st.message_refs.by_ref.insert("m00002".into(), "a2".into());
        st.message_refs.by_ref.insert("m00003".into(), "a3".into());
        st.blocks = vec![b1.clone(), b2];

        let panel = format_panel(&PanelInput {
            result: ApplyResult {
                state: st,
                blocks_created: vec![b1],
                surviving_block_ids: vec!["b2".into()],
                ..ApplyResult::default()
            },
            before_tokens: 10_000,
            after_tokens: 4_000,
            messages: Vec::new(),
        });
        assert!(panel.contains("▣ noa | 10K → 4.0K tokens (~6.0K reclaimed)"));
        assert!(panel.contains("  b1(T1)=m00001–m00003* → /a/b1.md"));
        assert!(panel.contains("  note: b2(T2) was inside the requested range"));
        assert_eq!(panel_block_count(&panel), 1);
    }

    #[test]
    fn panel_input_serde_snake_and_legacy() {
        let p = PanelInput {
            before_tokens: 5000,
            after_tokens: 1000,
            ..PanelInput::default()
        };
        let snake = serde_json::to_string(&p).unwrap();
        assert!(snake.contains("\"before_tokens\":5000"), "{snake}");
        assert_eq!(serde_json::from_str::<PanelInput>(&snake).unwrap(), p);

        let legacy = r#"{"Result":null,"BeforeTokens":5000,"AfterTokens":1000,"Messages":null}"#;
        assert_eq!(serde_json::from_str::<PanelInput>(legacy).unwrap(), p);
    }
}
