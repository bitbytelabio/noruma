//! Signed thinking an endpoint refused to read back.

use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash as _, Hasher as _};
use std::sync::{Mutex, MutexGuard};

use crate::types::{ContentBlock, Message};

/// How many refused signatures a provider remembers. Past it, it starts over: a conversation
/// whose refusals are forgotten is refused once more and learns them again.
const REMEMBERED: usize = 1 << 16;

/// The signatures one endpoint refused, by session: another provider made them (the history
/// outlives a failover), or what comes before them changed (a compaction). A request holding one
/// is refused whole, so later requests of the session leave them out. Another session may hold
/// the same thinking behind the history it was made for, where it is still good.
#[derive(Default)]
pub(crate) struct RejectedSignatures<const LIMIT: usize = REMEMBERED>(Mutex<HashSet<u64>>);

/// The signatures one request leaves out. A request without a session is judged on its own:
/// nothing tells which conversation it belongs to, so its refusals are not remembered.
#[derive(Default)]
pub(crate) struct LeftOut<'a> {
    session: Option<&'a str>,
    refused: HashSet<u64>,
}

impl<const LIMIT: usize> RejectedSignatures<LIMIT> {
    /// What a request of `session` with the history `msgs` leaves out from the start.
    pub(crate) fn known<'a>(&self, session: Option<&'a str>, msgs: &[Message]) -> LeftOut<'a> {
        let session = session.filter(|s| !s.is_empty());
        let refused = match session {
            Some(_) => {
                let known = self.lock();
                hashes(session, msgs)
                    .filter(|h| known.contains(h))
                    .collect()
            }
            None => HashSet::new(),
        };
        LeftOut { session, refused }
    }

    /// Refuses every signature in `msgs`: which of them the endpoint meant is not said, and
    /// dropping only some thinking of a turn is an error too. Returns whether the request just
    /// sent held any of them, that is, whether sending it again can end differently.
    pub(crate) fn reject_all(&self, left_out: &mut LeftOut<'_>, msgs: &[Message]) -> bool {
        let before = left_out.refused.len();
        left_out.refused.extend(hashes(left_out.session, msgs));
        if left_out.refused.len() == before {
            return false;
        }
        if left_out.session.is_some() {
            let mut known = self.lock();
            if known.len() + left_out.refused.len() > LIMIT {
                known.clear();
            }
            known.extend(&left_out.refused);
        }
        true
    }

    fn lock(&self) -> MutexGuard<'_, HashSet<u64>> {
        self.0
            .lock()
            .expect("no code panics while holding the refused signatures")
    }
}

impl LeftOut<'_> {
    pub(crate) fn contains(&self, signature: &str) -> bool {
        !self.refused.is_empty() && self.refused.contains(&hash(self.session, signature))
    }
}

fn hashes(session: Option<&str>, msgs: &[Message]) -> impl Iterator<Item = u64> {
    msgs.iter()
        .flat_map(Message::blocks)
        .filter_map(signature)
        .map(move |s| hash(session, s))
}

fn hash(session: Option<&str>, signature: &str) -> u64 {
    let mut h = DefaultHasher::new();
    (session, signature).hash(&mut h);
    h.finish()
}

/// The signature or encrypted payload `block` is verified by.
fn signature(block: &ContentBlock) -> Option<&str> {
    let s = match block {
        ContentBlock::Thinking { signature, .. } => signature,
        ContentBlock::RedactedThinking { data } => data,
        ContentBlock::ToolUse {
            thought_signature, ..
        } => thought_signature,
        _ => return None,
    };
    (!s.is_empty()).then_some(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Role;

    #[test]
    fn the_store_stays_bounded_and_keeps_the_latest_refusals() {
        const LIMIT: usize = 8;
        let store = RejectedSignatures::<LIMIT>::default();
        for turn in 0..5 {
            let blocks = (0..LIMIT / 2)
                .map(|i| ContentBlock::thinking("", format!("{turn}-{i}")))
                .collect();
            let msgs = [Message::new(Role::Assistant, blocks)];
            assert!(store.reject_all(&mut store.known(Some("s"), &msgs), &msgs));
            assert!(store.lock().len() <= LIMIT);
            assert!(!store.reject_all(&mut store.known(Some("s"), &msgs), &msgs));
        }
    }
}
