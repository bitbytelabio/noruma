//! Per-turn projection pipeline (`process_turn`), projected token sizing, and prune-only mode.

use serde::{Deserialize, Serialize};

use super::nudge::nudge_inject_node;
use super::prune::{
    emergency_truncate_node, hide_compress_calls_node, is_rendered_summary_message, prune_node,
    sync_blocks_node,
};
use super::refs::{
    AssignRefsOptions, assign_refs, ensure_maps, highest_used_index, is_message_protected,
};
use super::tokenize::counter;
use super::types::{
    CompressionState, Config, CoreMessage, NUDGE_MESSAGE_ID, NodeFunc, NodeIO, NudgeDecision,
    PipelineContext, PipelineNode, TokenCountFn, de_null_default, run_pipeline,
};

fn assign_refs_node() -> Box<dyn PipelineNode> {
    Box::new(NodeFunc {
        name: "assign-refs",
        enabled: None,
        run: |mut io, ctx| {
            let is_protected = |m: &CoreMessage| is_message_protected(m, &ctx.config);
            let should_skip =
                |m: &CoreMessage| is_rendered_summary_message(m) || m.id == NUDGE_MESSAGE_ID;
            let next_index = highest_used_index(&io.state.message_refs) + 1;
            let res = assign_refs(
                &io.messages,
                AssignRefsOptions {
                    next_index,
                    existing: std::mem::take(&mut io.state.message_refs),
                    is_protected: Some(&is_protected),
                    should_skip: Some(&should_skip),
                },
            );
            io.state.message_refs = res.map;
            io
        },
    })
}

/// Input to [`process_turn`].
#[derive(Clone, Default)]
pub struct ProcessTurnInput {
    pub messages: Vec<CoreMessage>,
    pub state: CompressionState,
    pub config: Config,
    pub token_count: u64,
    pub count_tokens: Option<TokenCountFn>,
}

/// Output of [`process_turn`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProcessTurnResult {
    #[serde(alias = "Messages", deserialize_with = "de_null_default")]
    pub messages: Vec<CoreMessage>,
    #[serde(alias = "State", deserialize_with = "de_null_default")]
    pub state: CompressionState,
    #[serde(alias = "Nudge")]
    pub nudge: Option<NudgeDecision>,
    #[serde(alias = "TruncatedCount", deserialize_with = "de_null_default")]
    pub truncated_count: usize,
}

/// Projects one turn's message view through ref assignment, block sync, pruning, call hiding,
/// emergency truncation, and nudge gating.
#[must_use]
pub fn process_turn(input: ProcessTurnInput) -> ProcessTurnResult {
    process(input, false).0
}

/// Size the pruned projection once and use the larger of that estimate and
/// the supplied provider measurement for emergency handling and nudges.
#[must_use]
pub fn process_turn_sized(input: ProcessTurnInput) -> (ProcessTurnResult, u64) {
    process(input, true)
}

fn process(mut input: ProcessTurnInput, measure: bool) -> (ProcessTurnResult, u64) {
    ensure_maps(&mut input.state);
    let mut ctx = PipelineContext {
        config: input.config,
        token_count: input.token_count,
        count_tokens: input.count_tokens,
    };
    let io = NodeIO {
        messages: input.messages,
        state: input.state,
        ..NodeIO::default()
    };
    let io = run_pipeline(&sizing_nodes(), io, &ctx);
    if measure {
        let count = counter(ctx.count_tokens.as_ref());
        ctx.token_count = ctx
            .token_count
            .max(io.messages.iter().map(|m| count(&m.text)).sum());
    }
    let io = run_pipeline(&[emergency_truncate_node(), nudge_inject_node()], io, &ctx);
    (
        ProcessTurnResult {
            messages: io.messages,
            state: io.state,
            nudge: io.nudge,
            truncated_count: io.truncated_count,
        },
        ctx.token_count,
    )
}

fn sizing_nodes() -> Vec<Box<dyn PipelineNode>> {
    vec![
        assign_refs_node(),
        sync_blocks_node(),
        prune_node(),
        hide_compress_calls_node(),
    ]
}

/// Computes the total token count of the pruned message view without mutating `state`.
#[must_use]
pub fn projected_token_count(
    msgs: &[CoreMessage],
    state: &CompressionState,
    cfg: &Config,
    count: Option<&TokenCountFn>,
) -> u64 {
    let mut state = state.clone();
    ensure_maps(&mut state);
    let ctx = PipelineContext {
        config: cfg.clone(),
        token_count: 0,
        count_tokens: count.cloned(),
    };
    let io = NodeIO {
        messages: msgs.to_vec(),
        state,
        ..NodeIO::default()
    };
    let io = run_pipeline(&sizing_nodes(), io, &ctx);
    let count = counter(count);
    io.messages
        .iter()
        .fold(0u64, |t, m| t.saturating_add(count(&m.text)))
}

/// Runs only ref assignment, block liveness sync, and range pruning (no truncation or nudging).
#[must_use]
pub fn run_prune_only(
    msgs: &[CoreMessage],
    mut state: CompressionState,
    cfg: &Config,
) -> (Vec<CoreMessage>, CompressionState) {
    ensure_maps(&mut state);
    let ctx = PipelineContext {
        config: cfg.clone(),
        ..PipelineContext::default()
    };
    let io = NodeIO {
        messages: msgs.to_vec(),
        state,
        ..NodeIO::default()
    };
    let io = run_pipeline(
        &[assign_refs_node(), sync_blocks_node(), prune_node()],
        io,
        &ctx,
    );
    (io.messages, io.state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prune::render_summary_message;
    use crate::test_support::{asst, block, call, result, user};
    use crate::types::{BLOCKED_REF, CompressionBlock, TRUNCATION_MARKER, Tier};

    fn turn(
        messages: Vec<CoreMessage>,
        state: CompressionState,
        token_count: u64,
    ) -> ProcessTurnResult {
        process_turn(ProcessTurnInput {
            messages,
            state,
            config: Config::new(100_000),
            token_count,
            count_tokens: None,
        })
    }

    fn ids(msgs: &[CoreMessage]) -> Vec<&str> {
        msgs.iter().map(|m| m.id.as_str()).collect()
    }

    #[test]
    fn empty_turn() {
        let r = turn(vec![], CompressionState::default(), 0);
        assert!(r.messages.is_empty());
        assert_eq!(r.nudge, None);
        assert!(r.state.message_refs.by_raw.is_empty());
        assert!(r.state.message_refs.by_ref.is_empty());
        assert_eq!(r.truncated_count, 0);
        assert_eq!(r.state.next_block_id, 1);
    }

    #[test]
    fn refs_continue_after_highest() {
        let mut st = CompressionState::default();
        st.message_refs.by_raw.insert("x".into(), "m00007".into());
        st.message_refs.by_ref.insert("m00007".into(), "x".into());
        let msgs = vec![
            user("a", "q"),
            asst("b", "r"),
            user("", "no id"),
            user(NUDGE_MESSAGE_ID, "nudge"),
            render_summary_message(&block("b1", Tier::T1, true, &[])),
            call("cc", "C", "Compress", "{}"),
        ];
        let r = turn(msgs.clone(), st, 0);
        let refs = &r.state.message_refs;
        assert_eq!(refs.by_raw.get("a").map(String::as_str), Some("m00008"));
        assert_eq!(refs.by_raw.get("b").map(String::as_str), Some("m00009"));
        assert_eq!(refs.by_raw.get("cc").map(String::as_str), Some(BLOCKED_REF));
        assert!(!refs.by_raw.contains_key(""));
        assert!(!refs.by_raw.contains_key(NUDGE_MESSAGE_ID));
        assert!(!refs.by_raw.contains_key("noa_summary_b1"));
        assert_eq!(refs.by_raw.len(), 4);

        let again = turn(msgs, r.state.clone(), 0);
        assert_eq!(again.state.message_refs, r.state.message_refs);
    }

    #[test]
    fn process_turn_stamps_baseline() {
        let r = turn(vec![user("a", "q")], CompressionState::default(), 500);
        assert_eq!(r.state.nudge.last_per_message_nudge_tokens, 500);
        assert_eq!(r.nudge, None);
    }

    fn pruned_fixture() -> (Vec<CoreMessage>, CompressionState) {
        let body = "x".repeat(400);
        let msgs = vec![
            user("u", "q"),
            asst("m2", &body),
            asst("m3", &body),
            asst("m4", "tail"),
        ];
        let st = CompressionState {
            blocks: vec![CompressionBlock {
                summary: "short summary".into(),
                ..block("b1", Tier::T1, true, &["m2", "m3"])
            }],
            ..CompressionState::default()
        };
        (msgs, st)
    }

    #[test]
    fn process_turn_prunes_active_block() {
        let (msgs, st) = pruned_fixture();
        let r = turn(msgs, st, 0);
        assert_eq!(ids(&r.messages), ["u", "noa_summary_b1", "m4"]);
    }

    #[test]
    fn process_turn_emergency() {
        let mut cfg = Config::new(10_000);
        cfg.preserve_recent_messages = 0;
        let r = process_turn(ProcessTurnInput {
            messages: vec![user("u", "q"), result("r", "X", "Bash", &"x".repeat(8000))],
            state: CompressionState::default(),
            config: cfg,
            token_count: 9_500,
            count_tokens: None,
        });
        assert!(r.truncated_count > 0);
        assert!(r.messages[1].text.contains(TRUNCATION_MARKER));
    }

    #[test]
    fn projected_token_count_uses_pruned_view() {
        let (msgs, st) = pruned_fixture();
        let before = st.clone();
        let len: TokenCountFn = std::sync::Arc::new(|s| s.len() as u64);
        let got = projected_token_count(&msgs, &st, &Config::new(100_000), Some(&len));
        let summary = render_summary_message(&st.blocks[0]);
        assert_eq!(
            got,
            (msgs[0].text.len() + summary.text.len() + msgs[3].text.len()) as u64
        );
        assert_eq!(st, before);
    }

    #[test]
    fn run_prune_only_cases() {
        let cfg = Config::new(100_000);
        let (out, st) = run_prune_only(&[], CompressionState::default(), &cfg);
        assert!(out.is_empty());
        assert_eq!(st.next_block_id, 1);

        let mut small = Config::new(1_000);
        small.preserve_recent_messages = 0;
        let big = vec![user("u", "q"), result("r", "X", "Bash", &"x".repeat(8000))];
        let (out, st) = run_prune_only(&big, CompressionState::default(), &small);
        assert_eq!(out, big);
        assert_eq!(st.message_refs.by_raw.len(), 2);
        assert_eq!(st.nudge.last_per_message_nudge_tokens, 0);

        let (msgs, st) = pruned_fixture();
        let (out, st) = run_prune_only(&msgs, st, &cfg);
        assert_eq!(ids(&out), ["u", "noa_summary_b1", "m4"]);
        assert_eq!(st.message_refs.by_raw.len(), 4);
    }

    #[test]
    fn process_turn_result_serde_snake_and_legacy() {
        let r = turn(vec![user("a", "q")], CompressionState::default(), 500);
        let snake = serde_json::to_string(&r).unwrap();
        assert!(snake.contains("\"truncated_count\":0"), "{snake}");
        assert_eq!(
            serde_json::from_str::<ProcessTurnResult>(&snake).unwrap(),
            r
        );

        let legacy = r#"{"Messages":null,"State":null,"Nudge":null,"TruncatedCount":2}"#;
        let dec: ProcessTurnResult = serde_json::from_str(legacy).unwrap();
        assert!(dec.messages.is_empty());
        assert_eq!(dec.truncated_count, 2);
    }
}
