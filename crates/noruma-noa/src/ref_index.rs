//! Reading a message ref, proved with Verus (`scripts/verus.sh -p noruma-noa`).
//!
//! Every ref of a session is read on every request, and a ref that is read wrong compresses
//! messages the model did not name.

use vstd::prelude::*;

verus! {

/// Minimum valid message ref index.
pub const MIN_REF_INDEX: usize = 1;

/// Maximum valid message ref index.
pub const MAX_REF_INDEX: usize = 99_999;

pub(crate) open spec fn is_digit(b: u8) -> bool {
    0x30 <= b <= 0x39
}

/// The number that `s` spells in decimal digits.
pub(crate) open spec fn number(s: Seq<u8>) -> int
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        number(s.drop_last()) * 10 + if is_digit(s.last()) {
            s.last() - 0x30
        } else {
            0
        }
    }
}

/// `s` is a ref to message `n`: an `m` of either case, then `n` in digits with any zeros in front.
pub(crate) open spec fn names(s: Seq<u8>, n: int) -> bool {
    &&& s.len() >= 2
    &&& s[0] == 0x6d || s[0] == 0x4d
    &&& forall|i: int| 1 <= i < s.len() ==> is_digit(#[trigger] s[i])
    &&& n == number(s.skip(1))
    &&& MIN_REF_INDEX <= n <= MAX_REF_INDEX
}

/// More digits never make a number smaller.
proof fn grows(s: Seq<u8>, k: int)
    requires
        0 <= k <= s.len(),
    ensures
        0 <= number(s.take(k)) <= number(s),
    decreases s.len(),
{
    if k == s.len() {
        assert(s.take(k) =~= s);
        if k > 0 {
            grows(s.drop_last(), k - 1);
        }
    } else {
        assert(s.drop_last().take(k) =~= s.take(k));
        grows(s.drop_last(), k);
    }
}

/// The index that the ref `s` names.
pub(crate) const fn read_ref(s: &[u8]) -> (r: Option<usize>)
    ensures
        match r {
            Some(n) => names(s@, n as int),
            None => forall|n: int| !names(s@, n),
        },
{
    if s.len() < 2 || (s[0] != b'm' && s[0] != b'M') {
        return None;
    }
    let mut n = 0usize;
    let mut i = 1usize;
    while i < s.len()
        invariant
            1 <= i <= s.len(),
            n <= MAX_REF_INDEX,
            n == number(s@.skip(1).take(i - 1)),
            forall|j: int| 1 <= j < i ==> is_digit(#[trigger] s@[j]),
        decreases s.len() - i,
    {
        let digit = s[i];
        if digit < b'0' || digit > b'9' {
            return None;
        }
        n = n * 10 + (digit - b'0') as usize;
        proof {
            let digits = s@.skip(1);
            assert(digits.take(i as int).drop_last() =~= digits.take(i - 1));
            assert(digits.take(i as int).last() == digit);
            grows(digits, i as int);
        }
        if n > MAX_REF_INDEX {
            return None;
        }
        i += 1;
    }
    assert(s@.skip(1).take(i - 1) =~= s@.skip(1));
    if n < MIN_REF_INDEX {
        None
    } else {
        Some(n)
    }
}

} // verus!
