//! Built-in token estimator.

use super::types::{CoreMessage, TokenCountFn};

/// One token per CJK scalar plus one per four other scalars.
#[must_use]
pub fn default_count_tokens(text: &str) -> u64 {
    if text.is_empty() {
        return 0;
    }
    let (mut cjk, mut other) = (0u64, 0u64);
    for r in text.chars() {
        if is_cjk(r) {
            cjk += 1;
        } else {
            other += 1;
        }
    }
    cjk + other.div_ceil(4)
}

/// Fast heuristic: `ceil(chars / 4)`.
#[must_use]
pub fn estimate_tokens_fast(text: &str) -> u64 {
    (text.chars().count() as u64).div_ceil(4)
}

/// Counts tokens for `m` using `count` or [`default_count_tokens`].
#[must_use]
pub fn count_message_tokens(m: &CoreMessage, count: Option<&TokenCountFn>) -> u64 {
    match count {
        Some(f) => f(&m.text),
        None => default_count_tokens(&m.text),
    }
}

pub(crate) fn counter(count: Option<&TokenCountFn>) -> impl Fn(&str) -> u64 + '_ {
    move |s| match count {
        Some(f) => f(s),
        None => default_count_tokens(s),
    }
}

fn is_cjk(r: char) -> bool {
    let r = r as u32;
    (0x4E00..=0x9FFF).contains(&r)
        || (0x3040..=0x30FF).contains(&r)
        || (0xAC00..=0xD7AF).contains(&r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_count_tokens_cjk_and_other() {
        assert_eq!(default_count_tokens(""), 0);
        assert_eq!(default_count_tokens("日本語"), 3);
        assert_eq!(default_count_tokens("abcde"), 2);
        assert_eq!(default_count_tokens("日abcde"), 3);
        assert_eq!(default_count_tokens("한글"), 2);
        assert_eq!(default_count_tokens("カな"), 2);
        assert_eq!(default_count_tokens("éééé"), 1);
    }

    #[test]
    fn estimate_tokens_fast_ceil() {
        assert_eq!(estimate_tokens_fast("abcde"), 2);
        assert_eq!(estimate_tokens_fast(""), 0);
        assert_eq!(estimate_tokens_fast("日本語"), 1);
    }
}
