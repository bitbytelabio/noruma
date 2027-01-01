//! The head of a [`crate::Frame`] and where a frame ends, proved with Verus
//! (`scripts/verus.sh -p noruma-toolcmd`).
//!
//! A mistake here is silent: after one wrong length the rest of the link is read as something
//! else.

use vstd::prelude::*;

verus! {

/// Bytes of a head: `u32 BE payload length | u8 kind | u32 BE call`.
pub(crate) const HEAD: usize = 9;

/// Largest payload of any frame, 4 MiB.
pub(crate) const MAX_PAYLOAD: u32 = 4_194_304;

/// What stands in front of a payload.
#[derive(Clone, Copy)]
pub(crate) struct Head {
    /// Bytes of the payload.
    pub len: u32,
    pub kind: u8,
    pub call: u32,
}

/// The number that four bytes from `at` on are, the largest digit first.
pub(crate) open spec fn number(b: Seq<u8>, at: int) -> int {
    b[at] * 0x100_0000 + b[at + 1] * 0x1_0000 + b[at + 2] * 0x100 + b[at + 3]
}

/// `b` is `h` on the wire.
pub(crate) open spec fn is_written(h: Head, b: Seq<u8>) -> bool {
    b.len() == HEAD && number(b, 0) == h.len && b[4] == h.kind && number(b, 5) == h.call
}

/// What is written can be read, and only as what it was.
proof fn one_head_one_writing(h: Head, other: Head, b: Seq<u8>, c: Seq<u8>)
    ensures
        is_written(h, b) && is_written(other, b) ==> h == other,
        is_written(h, b) && is_written(h, c) ==> b =~= c,
{
}

/// The four digits of `n` to the base 256, the largest first.
const fn digits(n: u32) -> (r: (u8, u8, u8, u8))
    ensures
        r.0 * 0x100_0000 + r.1 * 0x1_0000 + r.2 * 0x100 + r.3 == n,
{
    let (high, low) = (n / 0x1_0000, n % 0x1_0000);
    ((high / 0x100) as u8, (high % 0x100) as u8, (low / 0x100) as u8, (low % 0x100) as u8)
}

impl Head {
    pub(crate) const fn write(self) -> (r: [u8; 9])
        ensures
            is_written(self, r@),
    {
        let (l, c) = (digits(self.len), digits(self.call));
        [l.0, l.1, l.2, l.3, self.kind, c.0, c.1, c.2, c.3]
    }

    pub(crate) const fn read(b: &[u8; 9]) -> (r: Self)
        ensures
            is_written(r, b@),
    {
        Self {
            len: b[0] as u32 * 0x100_0000 + b[1] as u32 * 0x1_0000 + b[2] as u32 * 0x100
                + b[3] as u32,
            kind: b[4],
            call: b[5] as u32 * 0x100_0000 + b[6] as u32 * 0x1_0000 + b[7] as u32 * 0x100
                + b[8] as u32,
        }
    }

    /// Whether the frame of this head is among the first `there` bytes that begin with it.
    pub(crate) const fn cut(self, there: usize) -> (r: Cut)
        ensures
            match r {
                Cut::Whole { end } => self.len <= MAX_PAYLOAD && end == HEAD + self.len && end
                    <= there,
                Cut::Part => self.len <= MAX_PAYLOAD && there < HEAD + self.len,
                Cut::Bad => self.len > MAX_PAYLOAD,
            },
    {
        if self.len > MAX_PAYLOAD {
            return Cut::Bad;
        }
        let end = HEAD + self.len as usize;
        if end <= there {
            Cut::Whole { end }
        } else {
            Cut::Part
        }
    }
}

pub(crate) enum Cut {
    /// The frame ends before byte `end`.
    Whole { end: usize },
    /// More bytes have to come.
    Part,
    /// No frame is that long.
    Bad,
}

} // verus!
