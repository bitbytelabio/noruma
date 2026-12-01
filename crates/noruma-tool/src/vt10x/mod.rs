//! Port of `github.com/hinshun/vt10x` (`v0.0.0-20220301184237-5011da428d02`), the in-memory VT10x
//! terminal emulator Norma's `tool/shell_session.go` renders PTY output with.
//!
//! Ported is everything `vt10x.New(vt10x.WithSize(cols, rows))`, `Write`, `Size`, `Cell` and
//! `Cursor` reach, quirks included: a rune split across two `Write` calls is lost, CSI bytes are
//! runes cut to their low byte, `ESC c` clears only a `min(cols, rows)` square, `CSI 0 S` still
//! blanks a line, Go's wrapping `int` arithmetic on huge CSI arguments, and so on. Left out is
//! what that API cannot observe: the pty and ioctl helpers, `Parse`, `Resize`, `Mode`, `Title`
//! (the title is never stored), the debug logger, the mutex and the change/dirty tracking.
//!
//! vt10x panics on the inputs below (index or slice bounds out of range, `makeslice`). This port
//! never panics: it skips the out-of-range access and carries on, so what follows is its own
//! behavior, not Go's:
//! - `CSI n @` (ICH) and `CSI n P` (DCH) with a negative `n`, or an `n` whose sum with the cursor
//!   column overflows `int`;
//! - on a terminal created with `cols < 1` or `rows < 1` (vt10x then reports a 0x0 size and puts
//!   the cursor at (-1, -1)): a printed character, `ESC H`, `CSI @`, `CSI P`, `CSI X`, `CSI g`
//!   with argument 0, `CSI K` with argument 0 to 2, and `CSI J` with argument 0 or 1;
//! - a size whose screen buffers cannot be allocated (Go: `makeslice: len out of range`, or the
//!   runtime dies out of memory): the terminal stays 0x0;
//! - `Cell` outside the screen, which returns the zero [`Glyph`] here.

use std::collections::HashMap;
use std::io;

mod color;
mod csi;
mod parse;
mod state;
mod str_escape;
mod vt;

/// Go `Glyph`: one screen cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Glyph {
    /// Go `Char` (`rune`); vt10x never stores `0` on screen.
    pub ch: i32,
    /// Go `Mode` (`int16`): attribute bits (reverse 1, underline 2, bold 4, gfx 8, italic 16,
    /// blink 32, wrap 64).
    pub mode: i16,
    /// Go `FG` (`Color`): 0-255 palette, 24-bit RGB, or `1 << 24` for the default foreground.
    pub fg: u32,
    /// Go `BG` (`Color`): 0-255 palette, 24-bit RGB, or `1 << 24 + 1` for the default background.
    pub bg: u32,
}

/// Go `Cursor`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cursor {
    /// Go `Attr`: what printed characters get.
    pub attr: Glyph,
    /// Go `X` (`int`).
    pub x: i64,
    /// Go `Y` (`int`).
    pub y: i64,
    /// Go `State` (`uint8`): wrap-next 2, origin mode 4.
    pub state: u8,
}

/// Go `line`.
type Line = Vec<Glyph>;

/// Go `terminal` (vt_posix.go) with the `State` it embeds (state.go): the emulator behind
/// `vt10x.Terminal`.
#[derive(Debug)]
pub struct Terminal {
    /// Go `w`: where replies (DSR, CPR, OSC color queries) go. `New` leaves it at
    /// `ioutil.Discard`, the only writer `Terminal::new` offers.
    w: io::Sink,
    cols: i64,
    rows: i64,
    lines: Vec<Line>,
    alt_lines: Vec<Line>,
    cur: Cursor,
    cur_saved: Cursor,
    /// Go `top`: first line of the scroll region.
    top: i64,
    /// Go `bottom`: last line of the scroll region.
    bottom: i64,
    /// Go `mode` (`ModeFlag`): the `MODE_*` bits.
    mode: u32,
    /// Go `state`: the parse function the next rune goes to.
    state: parse::ParseState,
    str: str_escape::StrEscape,
    csi: csi::CsiEscape,
    tabs: Vec<bool>,
    /// Go `colorOverride`: OSC 4/10 color changes, applied by `Cell`.
    color_override: HashMap<u32, u32>,
}
