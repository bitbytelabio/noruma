//! Built-in token estimator.

use super::types::{CoreMessage, TokenCountFn};

/// Bytes looked at together when a text is not all ASCII.
const BLOCK: usize = 64;

/// One token per CJK scalar plus one per four other scalars.
#[must_use]
pub fn default_count_tokens(text: &str) -> u64 {
    if text.is_ascii() {
        return (text.len() as u64).div_ceil(4);
    }
    let bytes = text.as_bytes();
    // Two bytes of overlap, so that every character is whole in the block it starts in.
    let cjk: usize = (0..bytes.len())
        .step_by(BLOCK)
        .map(|at| &bytes[at..bytes.len().min(at + BLOCK + 2)])
        .filter(|block| !block.is_ascii())
        .map(|block| block.array_windows().filter(|&&w| is_cjk(w)).count())
        .sum();
    let other = text.chars().count() - cjk;
    cjk as u64 + (other as u64).div_ceil(4)
}

/// Fast heuristic: `ceil(chars / 4)`.
#[must_use]
pub fn estimate_tokens_fast(text: &str) -> u64 {
    (text.chars().count() as u64).div_ceil(4)
}

/// Counts tokens for `m` using `count` or [`default_count_tokens`].
#[must_use]
pub fn count_message_tokens(m: &CoreMessage, count: Option<&TokenCountFn>) -> u64 {
    counter(count)(&m.text)
}

pub(crate) fn counter(count: Option<&TokenCountFn>) -> impl Fn(&str) -> u64 + '_ {
    move |s| match count {
        Some(f) => f(s),
        None => default_count_tokens(s),
    }
}

/// Whether these UTF-8 bytes are one CJK character: U+3040 to U+30FF, U+4E00 to U+9FFF or U+AC00 to
/// U+D7AF.
///
/// UTF-8 sorts like the code points, and only a three-byte character starts with `E3` to `ED`, so
/// bytes from the middle of a character never match.
fn is_cjk([a, b, c]: [u8; 3]) -> bool {
    let r = u32::from_be_bytes([0, a, b, c]);
    (0xE4_B880..=0xE9_BFBF).contains(&r)
        || (0xE3_8180..=0xE3_83BF).contains(&r)
        || (0xEA_B080..=0xED_9EAF).contains(&r)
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
    fn counting_bytes_gives_the_same_tokens_as_counting_chars() {
        let by_char = |text: &str| {
            let is_cjk = |r: &char| {
                let r = u32::from(*r);
                (0x4E00..=0x9FFF).contains(&r)
                    || (0x3040..=0x30FF).contains(&r)
                    || (0xAC00..=0xD7AF).contains(&r)
            };
            let cjk = text.chars().filter(is_cjk).count();
            (cjk + (text.chars().count() - cjk).div_ceil(4)) as u64
        };
        let chars: Vec<char> = concat!(
            "a\u{7F}\u{80}é\u{7FF}\u{800}—\u{FFFD}\u{10000}😀\u{20000}\u{10FFFF}",
            "\u{303F}\u{3040}\u{30FF}\u{3100}",
            "\u{4DFF}\u{4E00}\u{9FFF}\u{A000}",
            "\u{ABFF}\u{AC00}\u{D7AF}\u{D7B0}",
        )
        .chars()
        .collect();
        for &r in &chars {
            // Every offset around the end of a block.
            for pad in 0..=BLOCK + 3 {
                let text = format!("{}{r}{r}{r}{}", "x".repeat(pad), "y".repeat(pad));
                assert_eq!(
                    default_count_tokens(&text),
                    by_char(&text),
                    "{r:?} after {pad}"
                );
            }
            for &next in &chars {
                let text = String::from_iter([r, next, 'z', next, r]).repeat(20);
                assert_eq!(
                    default_count_tokens(&text),
                    by_char(&text),
                    "{r:?} {next:?}"
                );
            }
        }
    }

    #[test]
    fn estimate_tokens_fast_ceil() {
        assert_eq!(estimate_tokens_fast("abcde"), 2);
        assert_eq!(estimate_tokens_fast(""), 0);
        assert_eq!(estimate_tokens_fast("日本語"), 1);
    }
}
