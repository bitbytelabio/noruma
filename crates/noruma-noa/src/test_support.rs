//! Shared fixtures for the in-crate unit tests.

use std::sync::Mutex;

use crate::compress::{ArchiveError, Archiver, archive_file_name, archive_tier_dir};
use crate::refs::{AssignRefsOptions, assign_refs};
use crate::types::{
    CT_REASONING, CT_TEXT, CT_TOOL_CALL, CT_TOOL_RESULT, CompressionBlock, CompressionState,
    CoreMessage, ROLE_ASSISTANT, ROLE_TOOL, ROLE_USER, Tier,
};

pub(crate) fn m(id: &str, role: &str, ct: &str, text: &str) -> CoreMessage {
    CoreMessage {
        id: id.into(),
        role: role.into(),
        content_type: ct.into(),
        text: text.into(),
        ..CoreMessage::default()
    }
}

pub(crate) fn user(id: &str, text: &str) -> CoreMessage {
    m(id, ROLE_USER, CT_TEXT, text)
}

pub(crate) fn asst(id: &str, text: &str) -> CoreMessage {
    m(id, ROLE_ASSISTANT, CT_TEXT, text)
}

pub(crate) fn reasoning(id: &str) -> CoreMessage {
    m(id, ROLE_ASSISTANT, CT_REASONING, "thinking")
}

pub(crate) fn call(id: &str, call_id: &str, tool: &str, text: &str) -> CoreMessage {
    CoreMessage {
        tool_name: tool.into(),
        tool_call_id: call_id.into(),
        ..m(id, ROLE_ASSISTANT, CT_TOOL_CALL, text)
    }
}

pub(crate) fn result(id: &str, call_id: &str, tool: &str, text: &str) -> CoreMessage {
    CoreMessage {
        tool_name: tool.into(),
        tool_call_id: call_id.into(),
        ..m(id, ROLE_TOOL, CT_TOOL_RESULT, text)
    }
}

/// A state whose refs are `m00001..` in message order.
pub(crate) fn refs_for(msgs: &[CoreMessage]) -> CompressionState {
    let res = assign_refs(msgs, AssignRefsOptions::default());
    CompressionState {
        message_refs: res.map,
        next_block_id: 1,
        ..CompressionState::default()
    }
}

pub(crate) fn block(id: &str, tier: Tier, active: bool, eff: &[&str]) -> CompressionBlock {
    CompressionBlock {
        block_id: id.into(),
        tier,
        active,
        effective_message_ids: Some(eff.iter().map(|s| (*s).to_owned()).collect()),
        ..CompressionBlock::default()
    }
}

pub(crate) type ArchiveWrite = (Tier, String, String, String, Vec<u8>);

/// An in-memory [`Archiver`] that can fail on the n-th write (0-based).
#[derive(Default)]
pub(crate) struct MemArchiver {
    pub fail_on: Option<usize>,
    pub writes: Mutex<Vec<ArchiveWrite>>,
    pub removed: Mutex<Vec<String>>,
}

impl Archiver for MemArchiver {
    fn write(
        &self,
        tier: Tier,
        block_id: &str,
        start_ref: &str,
        end_ref: &str,
        content: &[u8],
    ) -> Result<(String, String), ArchiveError> {
        let mut writes = self.writes.lock().unwrap();
        if self.fail_on == Some(writes.len()) {
            return Err("disk full".into());
        }
        writes.push((
            tier,
            block_id.to_owned(),
            start_ref.to_owned(),
            end_ref.to_owned(),
            content.to_vec(),
        ));
        let name = archive_file_name(block_id, start_ref, end_ref);
        Ok((
            format!("/mem/{name}"),
            format!("{}/{name}", archive_tier_dir(tier)),
        ))
    }

    fn remove(&self, abs: &str) -> Result<(), ArchiveError> {
        self.removed.lock().unwrap().push(abs.to_owned());
        Ok(())
    }
}
