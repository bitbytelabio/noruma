//! When to compact: the token thresholds of [`crate::Compactor`], proved with Verus
//! (`cargo verus verify -p noruma-compaction`).
//!
//! A wrong threshold is silent: the conversation overflows the window, or is compacted again and
//! again for no gain.

use vstd::prelude::*;

verus! {

/// Maximum token budget reserved for summary output.
pub(crate) const MAX_SUMMARY_RESERVATION: u64 = 20_000;
/// Recent compactable results MicroCompact always keeps.
pub(crate) const MICRO_KEEP_MIN: usize = 2;
/// MicroCompact clears old results in batches of this size.
pub(crate) const MICRO_BATCH: usize = 8;

pub(crate) open spec fn at_least_zero(n: int) -> int {
    if n < 0 {
        0
    } else {
        n
    }
}

/// The token room of a model.
#[derive(Clone, Copy)]
pub(crate) struct Window {
    /// The context window less the summary reservation.
    pub effective: u64,
}

/// Summary token reservation: `min(max_output_tokens, 20_000)`; `0` reserves the full `20_000`.
pub(crate) const fn reserved_for_summary(max_output_tokens: u64) -> (r: u64)
    ensures
        0 < r <= MAX_SUMMARY_RESERVATION,
        0 < max_output_tokens <= MAX_SUMMARY_RESERVATION ==> r == max_output_tokens,
        max_output_tokens == 0 || max_output_tokens > MAX_SUMMARY_RESERVATION ==> r
            == MAX_SUMMARY_RESERVATION,
{
    if max_output_tokens == 0 || max_output_tokens > MAX_SUMMARY_RESERVATION {
        MAX_SUMMARY_RESERVATION
    } else {
        max_output_tokens
    }
}

impl Window {
    /// 13k, 30k or 50k tokens by the size of the window, but at most an eighth of it.
    pub(crate) open spec fn spec_buffer(self) -> int {
        let tier = if self.effective >= 800_000 {
            50_000int
        } else if self.effective >= 400_000 {
            30_000
        } else {
            13_000
        };
        if tier < self.effective / 8 {
            tier
        } else {
            self.effective as int / 8
        }
    }

    pub(crate) const fn new(context_window: u64, max_output_tokens: u64) -> (r: Self)
        ensures
            // The summary always fits next to a full effective window.
            r.effective == at_least_zero(
                context_window - if 0 < max_output_tokens <= MAX_SUMMARY_RESERVATION {
                    max_output_tokens
                } else {
                    MAX_SUMMARY_RESERVATION
                },
            ),
    {
        let reserved = reserved_for_summary(max_output_tokens);
        Self { effective: context_window.saturating_sub(reserved) }
    }

    /// Room kept free below the effective window, so that the turn crossing the AutoCompact
    /// threshold still leaves a request the summarizer can extend.
    pub(crate) const fn buffer(self) -> (r: u64)
        ensures
            r == self.spec_buffer(),
    {
        let tier = if self.effective >= 800_000 {
            50_000
        } else if self.effective >= 400_000 {
            30_000
        } else {
            13_000
        };
        if tier < self.effective / 8 {
            tier
        } else {
            self.effective / 8
        }
    }

    pub(crate) const fn auto_threshold(self) -> (r: u64)
        ensures
            r == self.effective - self.spec_buffer(),
            // MicroCompact, the cheap step, always gets its turn first.
            self.effective as int * 6 / 10 <= r,
            self.effective >= 8 ==> r < self.effective,
    {
        self.effective - self.buffer()
    }

    pub(crate) const fn micro_threshold(self) -> (r: u64)
        ensures
            r <= self.effective as int * 6 / 10,
            self.effective <= u64::MAX / 6 ==> r == self.effective as int * 6 / 10,
    {
        self.effective.saturating_mul(6) / 10
    }

    /// The least a clear or a compaction must save. Both make the provider read the rest of the
    /// conversation at full price again.
    pub(crate) const fn min_saving(self) -> (r: u64)
        ensures
            r == self.effective / 5,
    {
        self.effective / 5
    }

    /// The size of a `tok`-token request grown by `growth`, but no size past the effective window
    /// unless it is past it already.
    pub(crate) const fn after_growth(self, tok: u64, growth: u64) -> (r: u64)
        ensures
            tok <= r,
            // Growth is demanded, so the same request is not compacted twice.
            growth > 0 && tok < u64::MAX ==> tok < r,
            tok < self.effective ==> r <= self.effective,
            r <= tok + growth,
    {
        let at = tok.saturating_add(growth);
        if tok < self.effective && at > self.effective {
            self.effective
        } else {
            at
        }
    }

    /// Where to compact again after a compaction left `left` tokens: at once past the threshold,
    /// or, when `left` is past it already, once there is enough to gain or the window is full.
    pub(crate) const fn next_attempt(self, left: u64) -> (r: u64)
        ensures
            // `0` stands for the threshold itself; past it, the answer lies past `left`.
            left < self.effective - self.spec_buffer() ==> r == 0,
            left >= self.effective - self.spec_buffer() ==> r >= left,
            r != 0 && self.effective >= 5 && left < u64::MAX ==> r > left,
            left < self.effective ==> r <= self.effective,
    {
        if left < self.auto_threshold() {
            0
        } else {
            self.after_growth(left, self.min_saving())
        }
    }
}

/// How many of `n` paired compactable results MicroCompact clears (oldest first): a multiple of
/// [`MICRO_BATCH`] that keeps at least [`MICRO_KEEP_MIN`] recent ones. Clearing in batches keeps
/// the request prefix byte-stable between batches; clearing one more result every turn changed
/// an old message each turn and broke the provider's prompt cache.
pub(crate) const fn micro_cleared_count(n: usize) -> (r: usize)
    ensures
        r <= n,
        r % MICRO_BATCH == 0,
        r > 0 ==> n - r >= MICRO_KEEP_MIN,
        // Never a whole batch behind.
        n - r < MICRO_KEEP_MIN + MICRO_BATCH,
{
    if n <= MICRO_KEEP_MIN {
        return 0;
    }
    (n - MICRO_KEEP_MIN) / MICRO_BATCH * MICRO_BATCH
}

} // verus!
