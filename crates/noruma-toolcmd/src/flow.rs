//! How much may be under way on the link, proved with Verus
//! (`scripts/verus.sh -p noruma-toolcmd`).
//!
//! A byte that is counted wrong is silent: one too many given back and a client gets more than it
//! can hold, one too few and after some hours every call is refused or waits for ever.

use vstd::prelude::*;

verus! {

/// Bytes of an answer that may be under way to one client, 1 MiB. It asks for more as it writes
/// them out, so a client whose reader stands still holds up only its own answer.
pub const WINDOW: usize = 1_048_576;

/// Largest input of one call, 16 MiB: its arguments with the files and the standard input they
/// name.
pub const MAX_INPUT: usize = 16_777_216;

/// Input that all calls of a command may have sent and not finished, 64 MiB.
pub const MAX_PENDING_INPUT: usize = 67_108_864;

/// How many bytes of a window with `free` bytes left are free again once a client says that it
/// wrote out `acked`. A client that says too much gets no more than the window.
#[must_use]
pub fn refill(free: usize, acked: u32) -> (r: usize)
    ensures
        r <= acked,
        free <= WINDOW ==> free + r <= WINDOW,
        // None is lost when it says the truth.
        free + acked <= WINDOW ==> r == acked,
{
    let used = WINDOW.saturating_sub(free);
    if acked as usize <= used {
        acked as usize
    } else {
        used
    }
}

/// The input that the calls of a command hold together.
#[derive(Debug, Default)]
pub struct InputBudget {
    held: usize,
}

/// The input that one call holds, a part of the [`InputBudget`] it was taken from.
#[derive(Debug, Default)]
pub struct InputShare {
    held: usize,
}

impl InputShare {
    pub closed spec fn spec_held(self) -> int {
        self.held as int
    }

    #[must_use]
    pub fn held(&self) -> (r: usize)
        ensures
            r == self.spec_held(),
    {
        self.held
    }
}

impl InputBudget {
    pub closed spec fn spec_held(self) -> int {
        self.held as int
    }

    #[must_use]
    pub fn held(&self) -> (r: usize)
        ensures
            r == self.spec_held(),
    {
        self.held
    }

    /// Takes `len` more bytes for the call of `share`. `false` when it or all calls together
    /// would hold too much; then nothing is taken.
    #[must_use]
    pub fn take(&mut self, share: &mut InputShare, len: usize) -> (r: bool)
        ensures
            r <==> old(share).spec_held() + len <= MAX_INPUT && old(self).spec_held() + len
                <= MAX_PENDING_INPUT,
            final(self).spec_held() == old(self).spec_held() + if r { len as int } else { 0 },
            // What the other calls hold stays.
            final(self).spec_held() - final(share).spec_held() == old(self).spec_held() - old(share).spec_held(),
    {
        let fits = share.held <= MAX_INPUT && len <= MAX_INPUT - share.held && self.held
            <= MAX_PENDING_INPUT && len <= MAX_PENDING_INPUT - self.held;
        if fits {
            share.held += len;
            self.held += len;
        }
        fits
    }

    /// Gives back all that the call of `share` holds.
    pub fn release(&mut self, share: &mut InputShare)
        ensures
            final(share).spec_held() == 0,
            old(share).spec_held() <= old(self).spec_held() ==> final(self).spec_held() == old(
                self,
            ).spec_held() - old(share).spec_held(),
    {
        self.held = self.held.saturating_sub(share.held);
        share.held = 0;
    }
}

} // verus!
