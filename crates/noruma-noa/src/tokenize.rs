//! Built-in token estimator.

use super::types::{CoreMessage, TokenCountFn};

/// One token per CJK scalar plus one per four other scalars.
pub fn default_count_tokens(text: &str) -> i64 {
    if text.is_empty() {
        return 0;
    }
    let (mut cjk, mut other) = (0i64, 0i64);
    for r in text.chars() {
        if is_cjk(r) {
            cjk += 1;
        } else {
            other += 1;
        }
    }
    cjk + ceil_div(other, 4)
}

/// Fast heuristic: `ceil(chars / 4)`.
pub fn estimate_tokens_fast(text: &str) -> i64 {
    ceil_div(text.chars().count() as i64, 4)
}

/// Counts tokens for `m` using `count` or [`default_count_tokens`].
pub fn count_message_tokens(m: &CoreMessage, count: Option<&TokenCountFn>) -> i64 {
    match count {
        Some(f) => f(&m.text),
        None => default_count_tokens(&m.text),
    }
}

pub(crate) fn counter(count: Option<&TokenCountFn>) -> impl Fn(&str) -> i64 + '_ {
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

fn ceil_div(n: i64, d: i64) -> i64 {
    if n <= 0 {
        return 0;
    }
    (n + d - 1) / d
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
