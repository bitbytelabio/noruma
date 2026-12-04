//! Message identity hashing and `<noa-ref>` tag attachment/stripping.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::LazyLock;

use noruma_llm::types::Message;
use noruma_noa::types::BLOCKED_REF;
use noruma_noa::{
    CompressionState, CoreMessage, NoaContentType, NoaRole, default_count_tokens, format_tokens,
};
use regex::Regex;
use sha2::{Digest as _, Sha256};

/// Derives `h_<16 hex>` from `role|ct|toolCallID|toolName|text`.
#[must_use]
pub fn derive_message_id(
    role: NoaRole,
    ct: NoaContentType,
    text: &str,
    tool_call_id: &str,
    tool_name: &str,
) -> String {
    let mut h = Sha256::new();
    for part in [
        role.as_str(),
        "|",
        ct.as_str(),
        "|",
        tool_call_id,
        "|",
        tool_name,
        "|",
        text,
    ] {
        h.update(part.as_bytes());
    }
    let mut out = String::with_capacity(18);
    out.push_str("h_");
    for b in &h.finalize()[..8] {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Disambiguates messages that hash identically within one projection pass.
#[derive(Clone, Debug, Default)]
pub struct ClusterCounter {
    counts: HashMap<String, usize>,
}

impl ClusterCounter {
    #[must_use]
    pub fn new() -> ClusterCounter {
        ClusterCounter::default()
    }

    pub fn next(&mut self, base: &str) -> String {
        let n = self.counts.entry(base.to_owned()).or_insert(0);
        let k = *n;
        *n += 1;
        if k == 0 {
            base.to_owned()
        } else {
            format!("{base}_{k}")
        }
    }
}

static TRAILING_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?:^|\n)<noa-ref\s+id="m\d{5}"[^>]*/>\s*$"#).expect("fixed regex compiles")
});
static ANY_REF_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"<noa-ref\s+id="(m\d{5})"[^>]*/>"#).expect("fixed regex compiles")
});

/// Removes a trailing `<noa-ref .../>` tag (and one preceding newline).
#[must_use]
pub fn strip_ref_tag(s: &str) -> String {
    TRAILING_TAG_RE.replace_all(s, "").into_owned()
}

/// Returns the first `<noa-ref id="..."/>` in `m`, if present.
#[must_use]
pub fn message_ref(m: &Message) -> Option<String> {
    for b in m.blocks() {
        if let Some(txt) = b.as_text()
            && let Some(c) = ANY_REF_TAG_RE.captures(txt)
            && let Some(r) = c.get(1)
        {
            return Some(r.as_str().to_owned());
        }
    }
    None
}

fn src_of(m: &CoreMessage) -> &str {
    match m.content_type {
        NoaContentType::ToolCall | NoaContentType::ToolResult => {
            if m.tool_name.is_empty() {
                "tool"
            } else {
                m.tool_name.as_str()
            }
        }
        NoaContentType::Text => "",
        NoaContentType::Reasoning => NoaContentType::Reasoning.as_str(),
    }
}

/// Formats `<noa-ref id="mNNNNN" tokens="…" src="…"/>`.
#[must_use]
pub fn ref_tag(r: &str, m: &CoreMessage, tokens: u64) -> String {
    let mut b = format!("<noa-ref id={r:?} tokens={:?}", format_tokens(tokens));
    let s = src_of(m);
    if !s.is_empty() {
        let _ = write!(b, " src={s:?}");
    }
    b.push_str("/>");
    b
}

pub(crate) fn token_for_ref(snapshot: &mut BTreeMap<String, u64>, r: &str, body: &str) -> u64 {
    if let Some(&n) = snapshot.get(r) {
        return n;
    }
    let n = default_count_tokens(body);
    snapshot.insert(r.to_owned(), n);
    n
}

/// Appends `tag` after a newline (or returns `tag` alone when `body` is empty).
#[must_use]
pub fn append_ref_tag(body: &str, tag: &str) -> String {
    if body.is_empty() {
        return tag.to_owned();
    }
    format!("{body}\n{tag}")
}

pub(crate) fn tagged(body: &str, c: &CoreMessage, state: Option<&mut CompressionState>) -> String {
    let Some(state) = state else {
        return body.to_owned();
    };
    let Some(r) = state.message_refs.by_raw.get(&c.id).cloned() else {
        return body.to_owned();
    };
    if r == BLOCKED_REF {
        return body.to_owned();
    }
    let tokens = token_for_ref(&mut state.token_snapshot, &r, body);
    append_ref_tag(body, &ref_tag(&r, c, tokens))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_message_id_shape() {
        let id = derive_message_id(NoaRole::User, NoaContentType::Text, "same text", "", "");
        assert_eq!(id.len(), 18);
        assert!(id.starts_with("h_"));
        assert_ne!(
            id,
            derive_message_id(
                NoaRole::Assistant,
                NoaContentType::Text,
                "same text",
                "",
                ""
            )
        );
    }

    #[test]
    fn cluster_counter_suffixes() {
        let mut c = ClusterCounter::new();
        assert_eq!(c.next("b"), "b");
        assert_eq!(c.next("b"), "b_1");
        assert_eq!(c.next("x"), "x");
        assert_eq!(c.next("b"), "b_2");
    }

    #[test]
    fn strip_round_trips_one_newline() {
        let body = "line\nsecond";
        let tagged = append_ref_tag(body, r#"<noa-ref id="m00001" tokens="3"/>"#);
        assert_eq!(strip_ref_tag(&tagged), body);
    }
}
