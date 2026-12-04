//! Projects `noruma_llm::Message` histories into NOA's flat representation and reassembles them.

use std::collections::{BTreeMap, HashMap};

use noruma_llm::boundary::{last_boundary_index, pair_tool_blocks};
use noruma_llm::types::{
    BLOCK_IMAGE, BLOCK_REDACTED_THINKING, BLOCK_TEXT, BLOCK_THINKING, BLOCK_TOOL_RESULT,
    BLOCK_TOOL_USE, ContentBlock, Message, ROLE_ASSISTANT, ROLE_USER, text_block,
};
use noruma_noa::types::ROLE_ASSISTANT as NOA_ASSISTANT;
use noruma_noa::types::ROLE_USER as NOA_USER;
use noruma_noa::types::{
    CT_REASONING, CT_TEXT, CT_TOOL_CALL, CT_TOOL_RESULT, NUDGE_MESSAGE_ID, ROLE_TOOL,
    SUMMARY_ID_PREFIX, TRUNCATION_MARKER,
};
use noruma_noa::{CompressionState, CoreMessage};
use serde_json::value::RawValue;

use super::identity::{ClusterCounter, derive_message_id, strip_ref_tag, tagged};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Origin {
    pub msg_idx: usize,
    pub blk_idx: usize,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sidecar {
    pub signatures: BTreeMap<String, String>,
    pub origins: HashMap<String, Origin>,
    pub tool_result_is_error: BTreeMap<String, bool>,
}

fn after_boundary(msgs: &[Message]) -> &[Message] {
    let i = last_boundary_index(msgs);
    if i >= 0 {
        &msgs[i as usize + 1..]
    } else {
        msgs
    }
}

/// Flattens `msgs` (after the last compact boundary) into NOA's [`CoreMessage`] list.
pub fn project(msgs: &[Message]) -> (Vec<CoreMessage>, Sidecar) {
    let msgs = after_boundary(msgs);
    let mut sc = Sidecar::default();
    let mut cc = ClusterCounter::new();
    let mut out = Vec::new();

    let mut tool_names: HashMap<&str, &str> = HashMap::new();
    for b in msgs.iter().flat_map(Message::blocks) {
        if b.r#type == BLOCK_TOOL_USE {
            tool_names.insert(&b.id, &b.name);
        }
    }

    for (mi, m) in msgs.iter().enumerate() {
        for (bi, b) in m.blocks().iter().enumerate() {
            let Some(mut core) = project_block(&m.role, b, &tool_names) else {
                continue;
            };
            core.id = cc.next(&derive_message_id(
                &core.role,
                &core.content_type,
                &core.text,
                &core.tool_call_id,
                &core.tool_name,
            ));
            sc.origins.insert(
                core.id.clone(),
                Origin {
                    msg_idx: mi,
                    blk_idx: bi,
                },
            );
            if b.r#type == BLOCK_THINKING {
                sc.signatures.insert(core.id.clone(), b.signature.clone());
            }
            if b.r#type == BLOCK_TOOL_RESULT && b.is_error {
                sc.tool_result_is_error.insert(core.id.clone(), true);
            }
            out.push(core);
        }
    }
    (out, sc)
}

fn core(role: &str, ct: &str, text: String) -> CoreMessage {
    CoreMessage {
        role: role.to_owned(),
        content_type: ct.to_owned(),
        text,
        ..CoreMessage::default()
    }
}

fn project_block(
    role: &str,
    b: &ContentBlock,
    tool_names: &HashMap<&str, &str>,
) -> Option<CoreMessage> {
    match b.r#type.as_str() {
        BLOCK_TEXT => Some(if role == ROLE_USER {
            core(NOA_USER, CT_TEXT, strip_ref_tag(&b.text))
        } else {
            core(NOA_ASSISTANT, CT_TEXT, b.text.clone())
        }),
        BLOCK_THINKING => Some(core(NOA_ASSISTANT, CT_REASONING, b.thinking.clone())),
        BLOCK_REDACTED_THINKING => Some(core(NOA_ASSISTANT, CT_REASONING, b.data.clone())),
        BLOCK_IMAGE => Some(core(
            if role == ROLE_USER {
                NOA_USER
            } else {
                NOA_ASSISTANT
            },
            CT_TEXT,
            "[image]".to_owned(),
        )),
        BLOCK_TOOL_USE => Some(CoreMessage {
            tool_name: b.name.clone(),
            tool_call_id: b.id.clone(),
            ..core(
                NOA_ASSISTANT,
                CT_TOOL_CALL,
                b.input
                    .as_deref()
                    .map(|r| r.get().to_owned())
                    .unwrap_or_default(),
            )
        }),
        BLOCK_TOOL_RESULT => Some(CoreMessage {
            tool_call_id: b.tool_use_id.clone(),
            tool_name: tool_names
                .get(b.tool_use_id.as_str())
                .map_or_else(String::new, |s| (*s).to_owned()),
            ..core(
                ROLE_TOOL,
                CT_TOOL_RESULT,
                strip_ref_tag(&flatten_tool_result(&b.content)),
            )
        }),
        _ => None,
    }
}

fn flatten_tool_result(blocks: &[ContentBlock]) -> String {
    let parts: Vec<&str> = blocks
        .iter()
        .filter(|b| b.r#type == BLOCK_TEXT && !b.text.is_empty())
        .map(|b| b.text.as_str())
        .collect();
    parts.join("\n")
}

#[derive(Debug, Default)]
pub struct ReassembleOptions<'a> {
    pub state: Option<&'a mut CompressionState>,
    pub tag: bool,
}

/// Rebuilds host messages from a projected, pruned view.
pub fn reassemble(
    cores: &[CoreMessage],
    originals: &[Message],
    sc: &Sidecar,
    mut opts: ReassembleOptions<'_>,
) -> Vec<Message> {
    let originals = after_boundary(originals);
    let mut out = Vec::new();
    let mut i = 0;
    while i < cores.len() {
        let c = &cores[i];
        if is_synthetic(c) {
            out.push(Message::new(ROLE_USER, vec![text_block(c.text.clone())]));
            i += 1;
            continue;
        }
        let o = match sc.origins.get(&c.id) {
            Some(o) if o.msg_idx < originals.len() => *o,
            _ => {
                out.push(Message::new(
                    role_to_llm(&c.role),
                    vec![text_block(c.text.clone())],
                ));
                i += 1;
                continue;
            }
        };
        let mut j = i + 1;
        while j < cores.len() && !is_synthetic(&cores[j]) {
            match sc.origins.get(&cores[j].id) {
                Some(oj) if oj.msg_idx == o.msg_idx => j += 1,
                _ => break,
            }
        }
        let group = &cores[i..j];
        i = j;
        if let Some(m) = rebuild_message(&originals[o.msg_idx], group, sc, &mut opts) {
            out.push(m);
        }
    }
    drop_empty(pair_tool_blocks(&out))
}

fn rebuild_message(
    orig: &Message,
    group: &[CoreMessage],
    sc: &Sidecar,
    opts: &mut ReassembleOptions<'_>,
) -> Option<Message> {
    let blocks = orig.blocks();
    let content: Vec<ContentBlock> = group
        .iter()
        .filter_map(|c| {
            let o = sc.origins.get(&c.id)?;
            let b = blocks.get(o.blk_idx)?;
            Some(rebuild_block(b.clone(), c, sc, opts))
        })
        .collect();
    (!content.is_empty()).then(|| Message::new(orig.role.clone(), content))
}

fn rebuild_block(
    mut b: ContentBlock,
    c: &CoreMessage,
    sc: &Sidecar,
    opts: &mut ReassembleOptions<'_>,
) -> ContentBlock {
    match b.r#type.as_str() {
        BLOCK_TEXT => {
            let body = if opts.tag && c.role == NOA_USER {
                tagged(&c.text, c, opts.state.as_deref_mut())
            } else {
                c.text.clone()
            };
            b.text = body;
        }
        BLOCK_THINKING => {
            if b.signature.is_empty() {
                b.thinking.clone_from(&c.text);
            }
            b.signature = sc.signatures.get(&c.id).cloned().unwrap_or_default();
        }
        BLOCK_TOOL_USE => {
            let orig_raw = b.input.as_deref().map_or("", RawValue::get);
            if c.text != orig_raw
                && let Ok(raw) = RawValue::from_string(c.text.clone())
            {
                b.input = Some(raw);
                b.thought_signature.clear();
            }
        }
        BLOCK_TOOL_RESULT => {
            let non_text: Vec<ContentBlock> = if !c.text.contains(TRUNCATION_MARKER) {
                b.content
                    .iter()
                    .filter(|cb| cb.r#type != BLOCK_TEXT)
                    .cloned()
                    .collect()
            } else {
                Vec::new()
            };
            let body = if opts.tag {
                tagged(&c.text, c, opts.state.as_deref_mut())
            } else {
                c.text.clone()
            };
            let mut new_content = Vec::with_capacity(1 + non_text.len());
            if !body.is_empty() || non_text.is_empty() {
                new_content.push(text_block(body));
            }
            new_content.extend(non_text);
            b.content = new_content;
            b.is_error = sc.tool_result_is_error.get(&c.id).copied().unwrap_or(false);
        }
        _ => {}
    }
    b
}

fn is_synthetic(c: &CoreMessage) -> bool {
    c.id.starts_with(SUMMARY_ID_PREFIX) || c.id == NUDGE_MESSAGE_ID
}

fn role_to_llm(r: &str) -> &'static str {
    if r == NOA_ASSISTANT {
        ROLE_ASSISTANT
    } else {
        ROLE_USER
    }
}

fn drop_empty(msgs: Vec<Message>) -> Vec<Message> {
    msgs.into_iter()
        .filter(|m| {
            if m.blocks().is_empty() {
                return false;
            }
            if m.role == ROLE_ASSISTANT && m.text().is_empty() && m.tool_uses().is_none() {
                return m
                    .blocks()
                    .iter()
                    .any(|b| b.r#type == BLOCK_THINKING || b.r#type == BLOCK_IMAGE);
            }
            true
        })
        .collect()
}
