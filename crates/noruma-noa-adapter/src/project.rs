//! Projects `noruma_llm::Message` histories into NOA's flat representation and reassembles them.

use std::collections::{BTreeMap, HashMap};

use noruma_llm::boundary::{last_boundary_index, pair_tool_blocks, tool_blocks_paired};
use noruma_llm::types::{ContentBlock, Message, Role};
use noruma_noa::types::{NUDGE_MESSAGE_ID, SUMMARY_ID_PREFIX, TRUNCATION_MARKER};
use noruma_noa::{CompressionState, CoreMessage, NoaContentType, NoaRole};
use serde_json::value::RawValue;

use crate::identity::{message_id_bytes, tagged, without_ref_tag};
use sha2::{Digest as _, Sha256};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Origin {
    pub msg_idx: usize,
    pub blk_idx: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sidecar {
    pub signatures: BTreeMap<String, String>,
    pub origins: HashMap<String, Origin>,
    pub tool_result_is_error: BTreeMap<String, bool>,
}

fn after_boundary(msgs: &[Message]) -> &[Message] {
    match last_boundary_index(msgs) {
        Some(i) => &msgs[i + 1..],
        None => msgs,
    }
}

/// Flattens `msgs` (after the last compact boundary) into NOA's [`CoreMessage`] list.
#[must_use]
pub fn project(msgs: &[Message]) -> (Vec<CoreMessage>, Sidecar) {
    let msgs = after_boundary(msgs);
    let mut sc = Sidecar::default();
    let mut prefix = Sha256::new();
    let mut out = Vec::new();

    let mut tool_names: HashMap<&str, &str> = HashMap::new();
    for (mi, m) in msgs.iter().enumerate() {
        if m.role.is_assistant() {
            tool_names.clear();
            for b in m.blocks() {
                if let ContentBlock::ToolUse { id, name, .. } = b {
                    tool_names.insert(id.as_str(), name.as_str());
                }
            }
        }
        for (bi, b) in m.blocks().iter().enumerate() {
            let Some(mut core) = project_block(&m.role, b, &tool_names) else {
                continue;
            };
            prefix.update(message_id_bytes(
                core.role,
                core.content_type,
                &core.text,
                &core.tool_call_id,
                &core.tool_name,
            ));
            prefix.update((mi as u64).to_le_bytes());
            prefix.update((bi as u64).to_le_bytes());
            match b {
                ContentBlock::Image { .. } => {
                    prefix.update(serde_json::to_vec(b).expect("image JSON"))
                }
                ContentBlock::ToolResult {
                    content, is_error, ..
                } => {
                    prefix.update([u8::from(*is_error)]);
                    for item in content
                        .iter()
                        .filter(|b| !matches!(b, ContentBlock::Text { .. }))
                    {
                        prefix.update(serde_json::to_vec(item).expect("tool output JSON"));
                    }
                }
                _ => {}
            }
            // Identical text on a divergent branch must not inherit coverage.
            let digest = prefix.clone().finalize();
            core.id = format!(
                "p_{:016x}",
                u64::from_be_bytes(digest[..8].try_into().unwrap())
            );
            sc.origins.insert(
                core.id.clone(),
                Origin {
                    msg_idx: mi,
                    blk_idx: bi,
                },
            );
            match b {
                ContentBlock::Thinking { signature, .. } => {
                    sc.signatures.insert(core.id.clone(), signature.clone());
                }
                ContentBlock::ToolResult { is_error: true, .. } => {
                    sc.tool_result_is_error.insert(core.id.clone(), true);
                }
                _ => {}
            }
            out.push(core);
        }
    }
    (out, sc)
}

fn core(role: NoaRole, content_type: NoaContentType, text: String) -> CoreMessage {
    CoreMessage {
        role,
        content_type,
        text,
        ..CoreMessage::default()
    }
}

fn project_block(
    role: &Role,
    b: &ContentBlock,
    tool_names: &HashMap<&str, &str>,
) -> Option<CoreMessage> {
    match b {
        ContentBlock::Text { text } => Some(if *role == Role::User {
            core(
                NoaRole::User,
                NoaContentType::Text,
                without_ref_tag(text).to_owned(),
            )
        } else {
            core(NoaRole::Assistant, NoaContentType::Text, text.clone())
        }),
        ContentBlock::Thinking { thinking, .. } => Some(core(
            NoaRole::Assistant,
            NoaContentType::Reasoning,
            thinking.clone(),
        )),
        ContentBlock::RedactedThinking { data } => Some(core(
            NoaRole::Assistant,
            NoaContentType::Reasoning,
            data.clone(),
        )),
        ContentBlock::Image { .. } => Some(core(
            if *role == Role::User {
                NoaRole::User
            } else {
                NoaRole::Assistant
            },
            NoaContentType::Text,
            "[image]".to_owned(),
        )),
        ContentBlock::ToolUse {
            id, name, input, ..
        } => Some(CoreMessage {
            tool_name: name.clone(),
            tool_call_id: id.clone(),
            ..core(
                NoaRole::Assistant,
                NoaContentType::ToolCall,
                input
                    .as_deref()
                    .map(|r| r.get().to_owned())
                    .unwrap_or_default(),
            )
        }),
        ContentBlock::ToolResult {
            tool_use_id,
            content,
            ..
        } => Some(CoreMessage {
            tool_call_id: tool_use_id.clone(),
            tool_name: tool_names
                .get(tool_use_id.as_str())
                .map_or_else(String::new, |s| (*s).to_owned()),
            ..core(
                NoaRole::Tool,
                NoaContentType::ToolResult,
                tool_result_text(content),
            )
        }),
        _ => None,
    }
}

pub(crate) fn restore_tool_results(view: &mut [CoreMessage], msgs: &[Message], sc: &Sidecar) {
    let msgs = after_boundary(msgs);
    for m in view {
        if m.content_type == NoaContentType::ToolResult
            && let Some(origin) = sc.origins.get(&m.id)
            && let ContentBlock::ToolResult { content, .. } =
                &msgs[origin.msg_idx].blocks()[origin.blk_idx]
        {
            m.text = tool_result_text(content);
        }
    }
}

fn tool_result_text(blocks: &[ContentBlock]) -> String {
    let parts: Vec<&str> = blocks
        .iter()
        .filter_map(ContentBlock::as_text)
        .filter(|t| !t.is_empty())
        .collect();
    let mut text = parts.join("\n");
    text.truncate(without_ref_tag(&text).len());
    text
}

#[derive(Debug, Default)]
pub struct ReassembleOptions<'a> {
    pub state: Option<&'a mut CompressionState>,
    pub tag: bool,
}

#[cfg(test)]
thread_local! {pub(crate) static REBUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };}

/// Rebuilds host messages from a projected, pruned view.
#[must_use]
pub fn reassemble(
    cores: &[CoreMessage],
    originals: &[Message],
    sc: &Sidecar,
    mut opts: ReassembleOptions<'_>,
) -> Vec<Message> {
    #[cfg(test)]
    crate::project::REBUILDS.set(crate::project::REBUILDS.get() + 1);
    let originals = after_boundary(originals);
    let mut out = Vec::new();
    let mut i = 0;
    while i < cores.len() {
        let c = &cores[i];
        if is_synthetic(c) {
            out.push(Message::new(Role::User, vec![ContentBlock::text(&c.text)]));
            i += 1;
            continue;
        }
        let o = match sc.origins.get(&c.id) {
            Some(o) if o.msg_idx < originals.len() => *o,
            _ => {
                out.push(Message::new(
                    role_to_llm(c.role),
                    vec![ContentBlock::text(&c.text)],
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
    drop_empty(if pairing_changes_nothing(&out) {
        out
    } else {
        pair_tool_blocks(&out)
    })
}

/// Whether [`pair_tool_blocks`] would only copy `msgs`. [`tool_blocks_paired`] accepts results in
/// any order, pairing puts them in the order of the calls.
fn pairing_changes_nothing(msgs: &[Message]) -> bool {
    tool_blocks_paired(msgs)
        && msgs.array_windows().all(|[call, answer]| {
            !call.role.is_assistant()
                || call.tool_uses().zip(answer.blocks()).all(|pair| {
                    matches!(
                        pair,
                        (
                            ContentBlock::ToolUse { id, .. },
                            ContentBlock::ToolResult { tool_use_id, .. },
                        ) if id == tool_use_id
                    )
                })
        })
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
            Some(rebuild_block(b, c, sc, opts))
        })
        .collect();
    (!content.is_empty()).then(|| Message::new(orig.role.clone(), content))
}

fn rebuild_block(
    b: &ContentBlock,
    c: &CoreMessage,
    sc: &Sidecar,
    opts: &mut ReassembleOptions<'_>,
) -> ContentBlock {
    match b {
        ContentBlock::Text { .. } => {
            let text = if opts.tag && c.role == NoaRole::User {
                tagged(&c.text, c, opts.state.as_deref_mut())
            } else {
                c.text.clone()
            };
            ContentBlock::Text { text }
        }
        ContentBlock::Thinking {
            thinking,
            signature,
        } => ContentBlock::Thinking {
            thinking: if signature.is_empty() {
                c.text.clone()
            } else {
                thinking.clone()
            },
            signature: sc.signatures.get(&c.id).cloned().unwrap_or_default(),
        },
        ContentBlock::ToolUse {
            id,
            name,
            input,
            thought_signature,
        } => {
            let orig_raw = input.as_deref().map_or("", RawValue::get);
            let edited = if c.text == orig_raw {
                None
            } else {
                RawValue::from_string(c.text.clone()).ok()
            };
            let (input, thought_signature) = match edited {
                Some(raw) => (Some(raw), String::new()),
                None => (input.clone(), thought_signature.clone()),
            };
            ContentBlock::ToolUse {
                id: id.clone(),
                name: name.clone(),
                input,
                thought_signature,
            }
        }
        ContentBlock::ToolResult {
            tool_use_id,
            content,
            ..
        } => {
            let mut non_text: Vec<ContentBlock> = content
                .iter()
                .filter(|cb| !matches!(cb, ContentBlock::Text { .. }))
                .cloned()
                .collect();
            if !non_text.is_empty() && c.text.contains(TRUNCATION_MARKER) {
                non_text.clear();
            }
            let body = if opts.tag {
                tagged(&c.text, c, opts.state.as_deref_mut())
            } else {
                c.text.clone()
            };
            let mut new_content = Vec::with_capacity(1 + non_text.len());
            if !body.is_empty() || non_text.is_empty() {
                new_content.push(ContentBlock::text(body));
            }
            new_content.extend(non_text);
            ContentBlock::ToolResult {
                tool_use_id: tool_use_id.clone(),
                content: new_content,
                is_error: sc.tool_result_is_error.get(&c.id).copied().unwrap_or(false),
            }
        }
        _ => b.clone(),
    }
}

fn is_synthetic(c: &CoreMessage) -> bool {
    c.id.starts_with(SUMMARY_ID_PREFIX) || c.id == NUDGE_MESSAGE_ID
}

const fn role_to_llm(r: NoaRole) -> Role {
    match r {
        NoaRole::Assistant => Role::Assistant,
        NoaRole::User | NoaRole::Tool => Role::User,
    }
}

fn drop_empty(msgs: Vec<Message>) -> Vec<Message> {
    msgs.into_iter()
        .filter(|m| {
            if m.blocks().is_empty() {
                return false;
            }
            let mut texts = m.blocks().iter().filter_map(ContentBlock::as_text);
            if m.role == Role::Assistant && texts.all(str::is_empty) && !m.has_tool_uses() {
                return m.blocks().iter().any(|b| {
                    matches!(
                        b,
                        ContentBlock::Thinking { .. } | ContentBlock::Image { .. }
                    )
                });
            }
            true
        })
        .collect()
}
