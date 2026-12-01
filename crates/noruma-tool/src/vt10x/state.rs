//! Go state.go: the screen model and the `State` methods.

use std::ops::Range;

use super::color::{DEFAULT_BG, DEFAULT_FG, color};
use super::parse::ParseState;
use super::{Cursor, Glyph, Line, Terminal};

/// Go `tabspaces`: the distance between the default tab stops.
const TABSPACES: usize = 8;

// Go `attr*`: `Glyph.Mode` bits.
pub(super) const ATTR_REVERSE: i16 = 1 << 0;
pub(super) const ATTR_UNDERLINE: i16 = 1 << 1;
pub(super) const ATTR_BOLD: i16 = 1 << 2;
pub(super) const ATTR_GFX: i16 = 1 << 3;
pub(super) const ATTR_ITALIC: i16 = 1 << 4;
pub(super) const ATTR_BLINK: i16 = 1 << 5;
pub(super) const ATTR_WRAP: i16 = 1 << 6;

// Go `cursor*`: `Cursor.State` bits (`cursorDefault`, 1 << 0, is never used).
pub(super) const CURSOR_WRAP_NEXT: u8 = 1 << 1;
pub(super) const CURSOR_ORIGIN: u8 = 1 << 2;

// Go `Mode*`: `ModeFlag` bits (`ModeBlink`, 1 << 14, and `ModeFBlink`, 1 << 15, are never used).
pub(super) const MODE_WRAP: u32 = 1 << 0;
pub(super) const MODE_INSERT: u32 = 1 << 1;
pub(super) const MODE_APP_KEYPAD: u32 = 1 << 2;
pub(super) const MODE_ALT_SCREEN: u32 = 1 << 3;
pub(super) const MODE_CRLF: u32 = 1 << 4;
pub(super) const MODE_MOUSE_BUTTON: u32 = 1 << 5;
pub(super) const MODE_MOUSE_MOTION: u32 = 1 << 6;
pub(super) const MODE_REVERSE: u32 = 1 << 7;
pub(super) const MODE_KEYBOARD_LOCK: u32 = 1 << 8;
pub(super) const MODE_HIDE: u32 = 1 << 9;
pub(super) const MODE_ECHO: u32 = 1 << 10;
pub(super) const MODE_APP_CURSOR: u32 = 1 << 11;
pub(super) const MODE_MOUSE_SGR: u32 = 1 << 12;
pub(super) const MODE_8BIT: u32 = 1 << 13;
pub(super) const MODE_FOCUS: u32 = 1 << 16;
pub(super) const MODE_MOUSE_X10: u32 = 1 << 17;
pub(super) const MODE_MOUSE_MANY: u32 = 1 << 18;
pub(super) const MODE_MOUSE_MASK: u32 =
    MODE_MOUSE_BUTTON | MODE_MOUSE_MOTION | MODE_MOUSE_X10 | MODE_MOUSE_MANY;

/// Go `gfxCharTable` (from st, from rxvt): the DEC line-drawing glyphs for `A` (0x41) through `~`
/// (0x7e); `'\0'` keeps the character.
const GFX_CHAR_TABLE: [char; 62] = [
    '↑', '↓', '→', '←', '█', '▚', '☃', // A - G
    '\0', '\0', '\0', '\0', '\0', '\0', '\0', '\0', // H - O
    '\0', '\0', '\0', '\0', '\0', '\0', '\0', '\0', // P - W
    '\0', '\0', '\0', '\0', '\0', '\0', '\0', ' ', // X - _
    '◆', '▒', '␉', '␌', '␍', '␊', '°', '±', // ` - g
    '␤', '␋', '┘', '┐', '┌', '└', '┼', '⎺', // h - o
    '⎻', '─', '⎼', '⎽', '├', '┤', '┴', '┬', // p - w
    '│', '≤', '≥', 'π', '≠', '£', '·', // x - ~
];

impl Terminal {
    /// Go `(*State).Cell`: the glyph at column `x`, row `y`, its colors mapped through the OSC
    /// color overrides. Go panics outside the screen; this returns the zero `Glyph` there.
    pub fn cell(&self, x: i64, y: i64) -> Glyph {
        let Some(mut cell) = at(&self.lines, y).and_then(|line| at(line, x)).copied() else {
            return Glyph::default();
        };
        if let Some(&fg) = self.color_override.get(&cell.fg) {
            cell.fg = fg;
        }
        if let Some(&bg) = self.color_override.get(&cell.bg) {
            cell.bg = bg;
        }
        cell
    }

    /// Go `(*State).Cursor`: the cursor position, attributes and state bits.
    pub fn cursor(&self) -> Cursor {
        self.cur
    }

    /// Go `(*State).Size`: `(cols, rows)`, which is `(0, 0)` when `new` got a size below 1.
    pub fn size(&self) -> (i64, i64) {
        (self.cols, self.rows)
    }

    /// Go `t.lines[y][x]` as an assignable place; `None` where Go's index panics.
    pub(super) fn glyph_mut(&mut self, x: i64, y: i64) -> Option<&mut Glyph> {
        at_mut(&mut self.lines, y).and_then(|line| at_mut(line, x))
    }

    /// Go `t.tabs[x]` as an assignable place; `None` where Go's index panics.
    pub(super) fn tab_mut(&mut self, x: i64) -> Option<&mut bool> {
        at_mut(&mut self.tabs, x)
    }

    /// Go `saveCursor`.
    pub(super) fn save_cursor(&mut self) {
        self.cur_saved = self.cur;
    }

    /// Go `restoreCursor`: the saved cursor comes back clamped to the screen, wrap-next cleared.
    pub(super) fn restore_cursor(&mut self) {
        self.cur = self.cur_saved;
        self.move_to(self.cur.x, self.cur.y);
    }

    /// Go `put`: hands `c` to the current parse state.
    pub(super) fn put(&mut self, c: i32) {
        match self.state {
            ParseState::Parse => self.parse(c),
            ParseState::Esc => self.parse_esc(c),
            ParseState::EscCsi => self.parse_esc_csi(c),
            ParseState::EscStr => self.parse_esc_str(c),
            ParseState::EscStrEnd => self.parse_esc_str_end(c),
            ParseState::EscAltCharset => self.parse_esc_alt_charset(c),
            ParseState::EscTest => self.parse_esc_test(c),
        }
    }

    /// Go `putTab`: moves to the next (or previous) tab stop, or the last (first) column.
    pub(super) fn put_tab(&mut self, forward: bool) {
        let mut x = self.cur.x;
        if forward {
            if x == self.cols {
                return;
            }
            x += 1;
            while x < self.cols && !self.tab(x) {
                x += 1;
            }
        } else {
            if x == 0 {
                return;
            }
            x -= 1;
            while x > 0 && !self.tab(x) {
                x -= 1;
            }
        }
        self.move_to(x, self.cur.y);
    }

    /// Go `t.tabs[x]` for an `x` Go never indexes out of range.
    fn tab(&self, x: i64) -> bool {
        at(&self.tabs, x).copied().unwrap_or(false)
    }

    /// Go `newline`: down one line, scrolling the region up (the new line gets the default
    /// attributes) when the cursor is on its bottom line.
    pub(super) fn newline(&mut self, first_col: bool) {
        let mut y = self.cur.y;
        if y == self.bottom {
            let cur = self.cur;
            self.cur = default_cursor();
            self.scroll_up(self.top, 1);
            self.cur = cur;
        } else {
            y += 1;
        }
        if first_col {
            self.move_to(0, y);
        } else {
            self.move_to(self.cur.x, y);
        }
    }

    /// Go `setChar`: writes `c` with `attr` (Go passes `&t.cur.Attr`) at `(x, y)`, through the
    /// line-drawing table in gfx mode, bold brightening colors 0-7 and reverse swapping colors.
    pub(super) fn set_char(&mut self, c: i32, attr: Glyph, x: i64, y: i64) {
        let mut c = c;
        if attr.mode & ATTR_GFX != 0
            && (0x41..=0x7e).contains(&c)
            && let Some(&g) = usize::try_from(c - 0x41)
                .ok()
                .and_then(|i| GFX_CHAR_TABLE.get(i))
            && g != '\0'
        {
            c = g as i32;
        }
        let Some(cell) = self.glyph_mut(x, y) else {
            return;
        };
        *cell = attr;
        cell.ch = c;
        if attr.mode & ATTR_BOLD != 0 && attr.fg < 8 {
            cell.fg = attr.fg + 8;
        }
        if attr.mode & ATTR_REVERSE != 0 {
            cell.fg = attr.bg;
            cell.bg = attr.fg;
        }
    }

    /// Go `reset` (RIS and init): default cursor (also saved), tab stops every 8 columns, full
    /// scroll region, autowrap only. Go passes `(rows-1, cols-1)` as the corner `(x1, y1)` to
    /// `clear`, so only the top-left `min(cols, rows)` square is blanked.
    pub(super) fn reset(&mut self) {
        self.cur = default_cursor();
        self.save_cursor();
        self.tabs.fill(false);
        let stops = self.tabs.iter_mut().skip(TABSPACES).step_by(TABSPACES);
        for tab in stops {
            *tab = true;
        }
        self.top = 0;
        self.bottom = self.rows - 1;
        self.mode = MODE_WRAP;
        self.clear(0, 0, self.rows - 1, self.cols - 1);
        self.move_to(0, 0);
    }

    /// Go `resize`. Only `init` calls it, on the zero state (Go's exported `Resize` is not
    /// ported). Where the buffers cannot be allocated Go panics; this keeps the old state.
    pub(super) fn resize(&mut self, cols: i64, rows: i64) {
        if cols == self.cols && rows == self.rows {
            return;
        }
        if cols < 1 || rows < 1 {
            return;
        }
        let Some(mut lines) = make_screen(cols, rows) else {
            return;
        };
        let Some(mut alt_lines) = make_screen(cols, rows) else {
            return;
        };
        let Some(mut tabs) = make(cols, false) else {
            return;
        };
        let slide = self.cur.y - rows + 1;
        if slide > 0
            && let Ok(slide) = usize::try_from(slide)
        {
            // copy(t.lines, t.lines[slide:slide+rows]): the `rows` lines ending at the cursor
            // move to the top (only those are read below).
            for old in [&mut self.lines, &mut self.alt_lines] {
                if slide <= old.len() {
                    old.rotate_left(slide);
                }
            }
        }
        let minrows = rows.min(self.rows);
        let mincols = cols.min(self.cols);
        let copied = usize::try_from(minrows).unwrap_or(0);
        for (new, old) in [(&mut lines, &self.lines), (&mut alt_lines, &self.alt_lines)] {
            let kept = new.iter_mut().zip(old).take(copied);
            for (new, old) in kept {
                copy(new, old);
            }
        }
        copy(&mut tabs, &self.tabs);
        // Go then extends the tab stops into the new columns, but on the old `tabs` slice, so the
        // new stops stay unset (init's `reset` sets them).
        self.lines = lines;
        self.alt_lines = alt_lines;
        self.tabs = tabs;
        self.cols = cols;
        self.rows = rows;
        self.set_scroll(0, rows - 1);
        self.move_to(self.cur.x, self.cur.y);
        for _ in 0..2 {
            if mincols < cols && minrows > 0 {
                self.clear(mincols, 0, cols - 1, minrows - 1);
            }
            if cols > 0 && minrows < rows {
                self.clear(0, minrows, cols - 1, rows - 1);
            }
            self.swap_screen();
        }
    }

    /// Go `clear`: blanks the rectangle between the two corners (in any order, clamped to the
    /// screen) with `' '` in the cursor's attributes.
    pub(super) fn clear(&mut self, x0: i64, y0: i64, x1: i64, y1: i64) {
        let (x0, x1) = if x0 > x1 { (x1, x0) } else { (x0, x1) };
        let (y0, y1) = if y0 > y1 { (y1, y0) } else { (y0, y1) };
        let x0 = clamp(x0, 0, self.cols - 1);
        let x1 = clamp(x1, 0, self.cols - 1);
        let y0 = clamp(y0, 0, self.rows - 1);
        let y1 = clamp(y1, 0, self.rows - 1);
        let blank = Glyph {
            ch: i32::from(b' '),
            ..self.cur.attr
        };
        for y in y0..=y1 {
            let Some(line) = at_mut(&mut self.lines, y) else {
                continue;
            };
            for x in x0..=x1 {
                if let Some(cell) = at_mut(line, x) {
                    *cell = blank;
                }
            }
        }
    }

    /// Go `moveAbsTo`: `y` counts from the scroll region's top in origin mode.
    pub(super) fn move_abs_to(&mut self, x: i64, y: i64) {
        let mut y = y;
        if self.cur.state & CURSOR_ORIGIN != 0 {
            y = y.wrapping_add(self.top);
        }
        self.move_to(x, y);
    }

    /// Go `moveTo`: clamps to the screen (to the scroll region rows in origin mode) and clears
    /// wrap-next.
    pub(super) fn move_to(&mut self, x: i64, y: i64) {
        let (miny, maxy) = if self.cur.state & CURSOR_ORIGIN != 0 {
            (self.top, self.bottom)
        } else {
            (0, self.rows - 1)
        };
        let x = clamp(x, 0, self.cols - 1);
        let y = clamp(y, miny, maxy);
        self.cur.state &= !CURSOR_WRAP_NEXT;
        self.cur.x = x;
        self.cur.y = y;
    }

    /// Go `swapScreen`: exchanges the main and alternate line buffers and flips
    /// `ModeAltScreen`.
    pub(super) fn swap_screen(&mut self) {
        std::mem::swap(&mut self.lines, &mut self.alt_lines);
        self.mode ^= MODE_ALT_SCREEN;
    }

    /// Go `setScroll`: clamps both lines to the screen and orders them.
    pub(super) fn set_scroll(&mut self, top: i64, bottom: i64) {
        let top = clamp(top, 0, self.rows - 1);
        let bottom = clamp(bottom, 0, self.rows - 1);
        let (top, bottom) = if top > bottom {
            (bottom, top)
        } else {
            (top, bottom)
        };
        self.top = top;
        self.bottom = bottom;
    }

    /// Go `scrollDown`: moves lines `orig..=bottom` down by `n` (clamped), blanking the `n` lines
    /// at the bottom first. With `n == 0` Go still blanks line `bottom` (and `bottom + 1` when
    /// it is on screen).
    pub(super) fn scroll_down(&mut self, orig: i64, n: i64) {
        let n = clamp(n, 0, self.bottom - orig + 1);
        self.clear(0, self.bottom - n + 1, self.cols - 1, self.bottom);
        let mut i = self.bottom;
        while i >= orig + n {
            self.swap_lines(i, i - n);
            i -= 1;
        }
    }

    /// Go `scrollUp`: moves lines `orig..=bottom` up by `n` (clamped), blanking the `n` lines at
    /// `orig` first. With `n == 0` Go still blanks line `orig` (and `orig - 1` when it is on
    /// screen).
    pub(super) fn scroll_up(&mut self, orig: i64, n: i64) {
        let n = clamp(n, 0, self.bottom - orig + 1);
        self.clear(0, orig, self.cols - 1, orig + n - 1);
        let mut i = orig;
        while i <= self.bottom - n {
            self.swap_lines(i, i + n);
            i += 1;
        }
    }

    /// Go `t.lines[i], t.lines[j] = t.lines[j], t.lines[i]`.
    fn swap_lines(&mut self, i: i64, j: i64) {
        if let (Ok(i), Ok(j)) = (usize::try_from(i), usize::try_from(j))
            && i < self.lines.len()
            && j < self.lines.len()
        {
            self.lines.swap(i, j);
        }
    }

    /// Go `modMode`.
    fn mod_mode(&mut self, set: bool, bit: u32) {
        if set {
            self.mode |= bit;
        } else {
            self.mode &= !bit;
        }
    }

    /// Go `setMode`: `CSI ? Pm h/l` (`priv`) and `CSI Pm h/l`.
    pub(super) fn set_mode(&mut self, r#priv: bool, set: bool, args: &[i64]) {
        if r#priv {
            for &a in args {
                match a {
                    // DECCKM - cursor key
                    1 => self.mod_mode(set, MODE_APP_CURSOR),
                    // DECSCNM - reverse video
                    5 => self.mod_mode(set, MODE_REVERSE),
                    // DECOM - origin
                    6 => {
                        if set {
                            self.cur.state |= CURSOR_ORIGIN;
                        } else {
                            self.cur.state &= !CURSOR_ORIGIN;
                        }
                        self.move_abs_to(0, 0);
                    }
                    // DECAWM - auto wrap
                    7 => self.mod_mode(set, MODE_WRAP),
                    // Ignored: error, DECANM, DECCOLM, DECSCLM, DECARM, DECPFF, DECPEX, DECNRCM,
                    // att610.
                    0 | 2 | 3 | 4 | 8 | 18 | 19 | 42 | 12 => {}
                    // DECTCEM - text cursor enable mode
                    25 => self.mod_mode(!set, MODE_HIDE),
                    // X10 mouse compatibility mode
                    9 => {
                        self.mod_mode(false, MODE_MOUSE_MASK);
                        self.mod_mode(set, MODE_MOUSE_X10);
                    }
                    // report button press
                    1000 => {
                        self.mod_mode(false, MODE_MOUSE_MASK);
                        self.mod_mode(set, MODE_MOUSE_BUTTON);
                    }
                    // report motion on button press
                    1002 => {
                        self.mod_mode(false, MODE_MOUSE_MASK);
                        self.mod_mode(set, MODE_MOUSE_MOTION);
                    }
                    // enable all mouse motions
                    1003 => {
                        self.mod_mode(false, MODE_MOUSE_MASK);
                        self.mod_mode(set, MODE_MOUSE_MANY);
                    }
                    // send focus events to tty
                    1004 => self.mod_mode(set, MODE_FOCUS),
                    // extended reporting mode
                    1006 => self.mod_mode(set, MODE_MOUSE_SGR),
                    1034 => self.mod_mode(set, MODE_8BIT),
                    // 1049 = 1047 + 1048
                    1049 | 47 | 1047 => {
                        let alt = self.mode & MODE_ALT_SCREEN != 0;
                        if alt {
                            self.clear(0, 0, self.cols - 1, self.rows - 1);
                        }
                        if !set || !alt {
                            self.swap_screen();
                        }
                        // Go falls through into 1048 for 1049 only.
                        if a == 1049 {
                            self.save_or_restore_cursor(set);
                        }
                    }
                    1048 => self.save_or_restore_cursor(set),
                    // 1001 mouse highlight, 1005 utf8 mouse, 1015 urxvt mouse: not supported;
                    // anything else is unknown (Go logs it).
                    _ => {}
                }
            }
        } else {
            for &a in args {
                match a {
                    // KAM - keyboard action
                    2 => self.mod_mode(set, MODE_KEYBOARD_LOCK),
                    // IRM - insertion-replacement (Go logs "insert mode not implemented")
                    4 => self.mod_mode(set, MODE_INSERT),
                    // SRM - send/receive
                    12 => self.mod_mode(set, MODE_ECHO),
                    // LNM - linefeed/newline
                    20 => self.mod_mode(set, MODE_CRLF),
                    // 0 is ignored; 34 and 96 (right-to-left) are logged as not implemented,
                    // anything else as unknown.
                    _ => {}
                }
            }
        }
    }

    /// Go's `case 1048` of `setMode`.
    fn save_or_restore_cursor(&mut self, set: bool) {
        if set {
            self.save_cursor();
        } else {
            self.restore_cursor();
        }
    }

    /// Go `setAttr`: SGR, `CSI Pm m`; no argument means 0.
    pub(super) fn set_attr(&mut self, attr: &[i64]) {
        let attr: &[i64] = if attr.is_empty() { &[0] } else { attr };
        let mut i = 0;
        while let Some(&a) = attr.get(i) {
            match a {
                0 => {
                    self.cur.attr.mode &=
                        !(ATTR_REVERSE | ATTR_UNDERLINE | ATTR_BOLD | ATTR_ITALIC | ATTR_BLINK);
                    self.cur.attr.fg = DEFAULT_FG;
                    self.cur.attr.bg = DEFAULT_BG;
                }
                1 => self.cur.attr.mode |= ATTR_BOLD,
                3 => self.cur.attr.mode |= ATTR_ITALIC,
                4 => self.cur.attr.mode |= ATTR_UNDERLINE,
                // slow, rapid blink
                5 | 6 => self.cur.attr.mode |= ATTR_BLINK,
                7 => self.cur.attr.mode |= ATTR_REVERSE,
                21 | 22 => self.cur.attr.mode &= !ATTR_BOLD,
                23 => self.cur.attr.mode &= !ATTR_ITALIC,
                24 => self.cur.attr.mode &= !ATTR_UNDERLINE,
                25 | 26 => self.cur.attr.mode &= !ATTR_BLINK,
                27 => self.cur.attr.mode &= !ATTR_REVERSE,
                38 => {
                    if let Some(fg) = extended_color(attr, &mut i) {
                        self.cur.attr.fg = fg;
                    }
                }
                39 => self.cur.attr.fg = DEFAULT_FG,
                48 => {
                    if let Some(bg) = extended_color(attr, &mut i) {
                        self.cur.attr.bg = bg;
                    }
                }
                49 => self.cur.attr.bg = DEFAULT_BG,
                30..=37 => self.cur.attr.fg = color(a - 30),
                40..=47 => self.cur.attr.bg = color(a - 40),
                90..=97 => self.cur.attr.fg = color(a - 90 + 8),
                100..=107 => self.cur.attr.bg = color(a - 100 + 8),
                // Go logs "gfx attr %d unknown".
                _ => {}
            }
            i += 1;
        }
    }

    /// Go `insertBlanks`: ICH, `CSI n @`. Go panics (slice bounds) for a negative `n` and for an
    /// `n` that overflows `int` past the cursor; the line is left as is then.
    pub(super) fn insert_blanks(&mut self, n: i64) {
        let src = self.cur.x;
        let dst = src.wrapping_add(n);
        let size = self.cols.wrapping_sub(dst);
        if dst >= self.cols {
            self.clear(self.cur.x, self.cur.y, self.cols - 1, self.cur.y);
        } else {
            let Some(line) = at_mut(&mut self.lines, self.cur.y) else {
                return;
            };
            // copy(line[dst:dst+size], line[src:src+size])
            let (Some(to), Some(from)) = (
                slice_bounds(dst, dst.wrapping_add(size), line.len()),
                slice_bounds(src, src.wrapping_add(size), line.len()),
            ) else {
                return;
            };
            if to.len() == from.len() {
                line.copy_within(from, to.start);
            }
            self.clear(src, self.cur.y, dst - 1, self.cur.y);
        }
    }

    /// Go `insertBlankLines`: IL, `CSI n L`, a no-op outside the scroll region.
    pub(super) fn insert_blank_lines(&mut self, n: i64) {
        if self.cur.y < self.top || self.cur.y > self.bottom {
            return;
        }
        self.scroll_down(self.cur.y, n);
    }

    /// Go `deleteLines`: DL, `CSI n M`, a no-op outside the scroll region.
    pub(super) fn delete_lines(&mut self, n: i64) {
        if self.cur.y < self.top || self.cur.y > self.bottom {
            return;
        }
        self.scroll_up(self.cur.y, n);
    }

    /// Go `deleteChars`: DCH, `CSI n P`. Go panics (slice bounds) for a negative `n` and for an
    /// `n` that overflows `int` past the cursor; the line is left as is then. With `n == 0` Go
    /// blanks the last column.
    pub(super) fn delete_chars(&mut self, n: i64) {
        let src = self.cur.x.wrapping_add(n);
        let dst = self.cur.x;
        let size = self.cols.wrapping_sub(src);
        if src >= self.cols {
            self.clear(self.cur.x, self.cur.y, self.cols - 1, self.cur.y);
        } else {
            let Some(line) = at_mut(&mut self.lines, self.cur.y) else {
                return;
            };
            // copy(line[dst:dst+size], line[src:src+size])
            let (Some(to), Some(from)) = (
                slice_bounds(dst, dst.wrapping_add(size), line.len()),
                slice_bounds(src, src.wrapping_add(size), line.len()),
            ) else {
                return;
            };
            if to.len() == from.len() {
                line.copy_within(from, to.start);
            }
            self.clear(
                self.cols.wrapping_sub(n),
                self.cur.y,
                self.cols - 1,
                self.cur.y,
            );
        }
    }
}

/// Go `defaultCursor`: home, no attribute bits, default colors.
fn default_cursor() -> Cursor {
    Cursor {
        attr: Glyph {
            fg: DEFAULT_FG,
            bg: DEFAULT_BG,
            ..Glyph::default()
        },
        ..Cursor::default()
    }
}

/// The `38;5;n` / `38;2;r;g;b` (and `48;…`) tail of `setAttr` with `attr[*i]` being 38 or 48:
/// advances `*i` past the parameters it consumes, like Go, and returns the color when it is in
/// range.
fn extended_color(attr: &[i64], i: &mut usize) -> Option<u32> {
    if *i + 2 < attr.len() && attr.get(*i + 1) == Some(&5) {
        *i += 2;
        let v = *attr.get(*i)?;
        between(v, 0, 255).then(|| color(v))
    } else if *i + 4 < attr.len() && attr.get(*i + 1) == Some(&2) {
        *i += 4;
        let (r, g, b) = (*attr.get(*i - 2)?, *attr.get(*i - 1)?, *attr.get(*i)?);
        (between(r, 0, 255) && between(g, 0, 255) && between(b, 0, 255))
            .then(|| color((r << 16) | (g << 8) | b))
    } else {
        None
    }
}

/// Go `clamp`, which (unlike `i64::clamp`) accepts `min > max`: below `min` gives `min`,
/// anything else above `max` gives `max`.
pub(super) fn clamp(val: i64, min: i64, max: i64) -> i64 {
    if val < min {
        min
    } else if val > max {
        max
    } else {
        val
    }
}

/// Go `between`: `min <= val <= max`.
pub(super) fn between(val: i64, min: i64, max: i64) -> bool {
    (min..=max).contains(&val)
}

/// Go `s[i]` for an `int` index; `None` where Go's index panics.
fn at<T>(s: &[T], i: i64) -> Option<&T> {
    s.get(usize::try_from(i).ok()?)
}

/// Go `s[i]` as an assignable place; `None` where Go's index panics.
fn at_mut<T>(s: &mut [T], i: i64) -> Option<&mut T> {
    s.get_mut(usize::try_from(i).ok()?)
}

/// The range of Go's `s[lo:hi]` on a slice of capacity `cap`; `None` where Go panics.
fn slice_bounds(lo: i64, hi: i64, cap: usize) -> Option<Range<usize>> {
    let lo = usize::try_from(lo).ok()?;
    let hi = usize::try_from(hi).ok()?;
    (lo <= hi && hi <= cap).then_some(lo..hi)
}

/// Go `copy(dst, src)`: copies the first `min(len(dst), len(src))` elements.
fn copy<T: Copy>(dst: &mut [T], src: &[T]) {
    let n = dst.len().min(src.len());
    if let (Some(dst), Some(src)) = (dst.get_mut(..n), src.get(..n)) {
        dst.copy_from_slice(src);
    }
}

/// Go `make([]T, n)` filled with `v`; `None` where Go's `makeslice` panics or the allocation
/// fails (Go dies there too).
fn make<T: Clone>(n: i64, v: T) -> Option<Vec<T>> {
    let n = usize::try_from(n).ok()?;
    let mut s = Vec::new();
    s.try_reserve_exact(n).ok()?;
    s.resize(n, v);
    Some(s)
}

/// Go `make([]line, rows)` with `make(line, cols)` for each row.
fn make_screen(cols: i64, rows: i64) -> Option<Vec<Line>> {
    let mut lines = make(rows, Line::new())?;
    for line in &mut lines {
        *line = make(cols, Glyph::default())?;
    }
    Some(lines)
}
