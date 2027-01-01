//! Finding CJK characters in UTF-8 without decoding it, proved with Verus
//! (`scripts/verus.sh -p noruma-noa`).
//!
//! The token estimate of every message rests on it, and a wrong one is silent: the context is
//! compressed too early or overflows.

use vstd::prelude::*;

verus! {

/// Han, Hiragana, Katakana and Hangul: a model takes about one token for each.
pub(crate) open spec fn is_cjk(r: u32) -> bool {
    0x3040 <= r <= 0x30ff || 0x4e00 <= r <= 0x9fff || 0xac00 <= r <= 0xd7af
}

/// The three bytes are the UTF-8 of the character `r`.
pub(crate) open spec fn encodes(a: u8, b: u8, c: u8, r: u32) -> bool {
    &&& 0x800 <= r <= 0xffff
    &&& a == 0xe0u32 | (r >> 12)
    &&& b == 0x80u32 | ((r >> 6) & 0x3f)
    &&& c == 0x80u32 | (r & 0x3f)
}

/// Whether a CJK character begins with these bytes, for bytes from anywhere in a text. It has no
/// branches, so the compiler looks at many places at once.
#[inline]
pub(crate) const fn starts_cjk(a: u8, b: u8, c: u8) -> (found: bool)
    ensures
        forall|r: u32| #[trigger] encodes(a, b, c, r) ==> found == is_cjk(r),
        // Only the first byte of a character of three bytes is in this range.
        found ==> 0xe3 <= a <= 0xed,
{
    let kana = (a == 0xe3) & (b >= 0x81) & (b <= 0x83);
    let han = ((a == 0xe4) & (b >= 0xb8)) | ((a >= 0xe5) & (a <= 0xe9));
    let hangul = ((a == 0xea) & (b >= 0xb0)) | ((a >= 0xeb) & (a <= 0xec)) | ((a == 0xed) & ((b
        < 0x9e) | ((b == 0x9e) & (c <= 0xaf))));
    let found = kana | han | hangul;
    assert(forall|r: u32| #[trigger]
        encodes(a, b, c, r) ==> found == is_cjk(r)) by {
        assert forall|r: u32| #[trigger] encodes(a, b, c, r) implies found == is_cjk(r) by {
            bytes_order(a, b, c, r);
        }
    }
    found
}

/// The bytes of a character are its digits to the base 64.
proof fn bytes_order(a: u8, b: u8, c: u8, r: u32)
    requires
        encodes(a, b, c, r),
    ensures
        r == (a - 0xe0) * 0x1000 + (b - 0x80) * 0x40 + (c - 0x80),
        0xe0 <= a <= 0xef,
        0x80 <= b <= 0xbf,
        0x80 <= c <= 0xbf,
{
    assert(0xe0u32 | (r >> 12) == 0xe0 + r / 0x1000 && r / 0x1000 <= 0xf) by (bit_vector)
        requires
            r <= 0xffff,
    ;
    assert(0x80u32 | ((r >> 6) & 0x3f) == 0x80 + r / 0x40 % 0x40) by (bit_vector);
    assert(0x80u32 | (r & 0x3f) == 0x80 + r % 0x40) by (bit_vector);
}

} // verus!
