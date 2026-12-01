//! Go color.go: the `Color` values vt10x itself uses.

/// Go `DefaultFG`: the default foreground, kept apart from the 24-bit colors.
pub(super) const DEFAULT_FG: u32 = 1 << 24;

/// Go `DefaultBG`: the default background.
pub(super) const DEFAULT_BG: u32 = (1 << 24) + 1;

/// Go's `Color(v)` conversion of an `int`, which keeps the low 32 bits.
pub(super) fn color(v: i64) -> u32 {
    v as u32
}
