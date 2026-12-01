//! Ports `processturn.go` and `RunPruneOnly` (`rebuild.go`): the per-turn projection.

use serde::Serialize;

use super::nudge::nudge_inject_node;
use super::prune::{
    emergency_truncate_node, hide_compress_calls_node, is_rendered_summary_message, prune_node,
    sync_blocks_node,
};
use super::refs::{
    AssignRefsOptions, assign_refs, clone_state, ensure_maps, highest_used_index,
    is_message_protected,
};
use super::tokenize::counter;
use super::types::{
    CompressionState, Config, CoreMessage, NUDGE_MESSAGE_ID, NodeFunc, NodeIO, NudgeDecision,
    PipelineContext, PipelineNode, TokenCountFn, nil_if_empty, run_pipeline, sl,
};

/// Mirrors `assignRefsNode`.
fn assign_refs_node() -> Box<dyn PipelineNode> {
    Box::new(NodeFunc {
        name: "assign-refs",
        enabled: None,
        run: |mut io, ctx| {
            let mut state = clone_state(&io.state);
            let is_protected = |m: &CoreMessage| is_message_protected(m, &ctx.config);
            let should_skip =
                |m: &CoreMessage| is_rendered_summary_message(m) || m.id == NUDGE_MESSAGE_ID;
            let res = assign_refs(
                sl(&io.messages),
                AssignRefsOptions {
                    next_index: highest_used_index(&state.message_refs) + 1,
                    existing: std::mem::take(&mut state.message_refs),
                    is_protected: Some(&is_protected),
                    should_skip: Some(&should_skip),
                },
            );
            state.message_refs = res.map;
            io.state = state;
            io
        },
    })
}

/// Mirrors `ProcessTurnInput`.
#[derive(Clone, Default)]
pub struct ProcessTurnInput {
    pub messages: Vec<CoreMessage>,
    pub state: CompressionState,
    pub config: Config,
    pub token_count: i64,
    pub count_tokens: Option<TokenCountFn>,
}

/// Mirrors `ProcessTurnResult`.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ProcessTurnResult {
    #[serde(rename = "Messages")]
    pub messages: Option<Vec<CoreMessage>>,
    #[serde(rename = "State")]
    pub state: CompressionState,
    #[serde(rename = "Nudge")]
    pub nudge: Option<NudgeDecision>,
    #[serde(rename = "TruncatedCount")]
    pub truncated_count: i64,
}

/// Mirrors `ProcessTurn`: a pure projection of one turn's view.
pub fn process_turn(mut input: ProcessTurnInput) -> ProcessTurnResult {
    ensure_maps(&mut input.state);
    let ctx = PipelineContext {
        config: input.config,
        token_count: input.token_count,
        count_tokens: input.count_tokens,
    };
    let io = NodeIO {
        messages: nil_if_empty(input.messages),
        state: input.state,
        ..NodeIO::default()
    };
    let io = run_pipeline(&pipeline_nodes(), io, &ctx);
    ProcessTurnResult {
        messages: io.messages,
        state: io.state,
        nudge: io.nudge,
        truncated_count: io.truncated_count,
    }
}

fn pipeline_nodes() -> Vec<Box<dyn PipelineNode>> {
    let mut nodes = sizing_nodes();
    nodes.push(emergency_truncate_node());
    nodes.push(nudge_inject_node());
    nodes
}

fn sizing_nodes() -> Vec<Box<dyn PipelineNode>> {
    vec![
        assign_refs_node(),
        sync_blocks_node(),
        prune_node(),
        hide_compress_calls_node(),
    ]
}

/// Mirrors `ProjectedTokenCount`: the size of the pruned view.
pub fn projected_token_count(
    msgs: &[CoreMessage],
    state: &CompressionState,
    cfg: &Config,
    count: Option<&TokenCountFn>,
) -> i64 {
    let mut state = clone_state(state);
    ensure_maps(&mut state);
    let ctx = PipelineContext {
        config: cfg.clone(),
        token_count: 0,
        count_tokens: count.cloned(),
    };
    let io = NodeIO {
        messages: nil_if_empty(msgs.to_vec()),
        state,
        ..NodeIO::default()
    };
    let io = run_pipeline(&sizing_nodes(), io, &ctx);
    let count = counter(count);
    sl(&io.messages)
        .iter()
        .fold(0i64, |t, m| t.wrapping_add(count(&m.text)))
}

/// Mirrors `RunPruneOnly`: refs, block sync and prune, nothing else.
pub fn run_prune_only(
    msgs: &[CoreMessage],
    mut state: CompressionState,
    cfg: &Config,
) -> (Option<Vec<CoreMessage>>, CompressionState) {
    ensure_maps(&mut state);
    let ctx = PipelineContext {
        config: cfg.clone(),
        ..PipelineContext::default()
    };
    let io = NodeIO {
        messages: nil_if_empty(msgs.to_vec()),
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
