//! Go csi.go: CSI (`ESC [`) sequences.

use std::io::Write as _;

use super::{Cursor, Terminal};

/// Go `csiEscape`: the bytes of the CSI sequence being read and, once it is complete, its
/// parsed form.
#[derive(Debug, Default)]
pub(super) struct CsiEscape {
    buf: Vec<u8>,
    args: Vec<i64>,
    mode: u8,
    r#priv: bool,
}

impl CsiEscape {
    /// Go `(*csiEscape).reset`.
    pub(super) fn reset(&mut self) {
        self.buf.clear();
        self.args.clear();
        self.mode = 0;
        self.r#priv = false;
    }

    /// Go `(*csiEscape).put`: appends `b` and reports whether the sequence is complete: `b` is a
    /// final byte (0x40-0x7e), or the buffer reached 256 bytes.
    pub(super) fn put(&mut self, b: u8) -> bool {
        self.buf.push(b);
        if (0x40..=0x7e).contains(&b) || self.buf.len() >= 256 {
            self.parse();
            return true;
        }
        false
    }

    /// Go `(*csiEscape).parse`: the last byte is the mode; a leading `?` marks a private
    /// sequence; the `;`-separated arguments are read with `strconv.Atoi` up to the first that
    /// fails.
    fn parse(&mut self) {
        let Some(&mode) = self.buf.last() else {
            return;
        };
        self.mode = mode;
        if self.buf.len() == 1 {
            return;
        }
        let mut s = self.buf.as_slice();
        self.args.clear();
        if let Some(rest) = s.strip_prefix(b"?") {
            self.r#priv = true;
            s = rest;
        }
        if let Some((_, rest)) = s.split_last() {
            s = rest;
        }
        for p in s.split(|&b| b == b';') {
            match atoi(p) {
                Some(i) => self.args.push(i),
                None => break,
            }
        }
    }

    /// Go `(*csiEscape).arg`: argument `i`, or `def` when there are fewer.
    fn arg(&self, i: usize, def: i64) -> i64 {
        self.args.get(i).copied().unwrap_or(def)
    }

    /// Go `(*csiEscape).maxarg`: argument `i`, at least `def`.
    fn maxarg(&self, i: usize, def: i64) -> i64 {
        self.arg(i, def).max(def)
    }
}

/// Go `strconv.Atoi` with 64-bit `int`: an optional sign and decimal digits, in range.
pub(super) fn atoi(s: &[u8]) -> Option<i64> {
    std::str::from_utf8(s).ok()?.parse().ok()
}

impl Terminal {
    /// Go `handleCSI`: runs the sequence `self.csi` holds. Arguments are Go `int`s, so the
    /// cursor arithmetic wraps on overflow as in Go.
    pub(super) fn handle_csi(&mut self) {
        // Go reads the sequence through `c := &t.csi`; nothing below touches `t.csi`.
        let c = std::mem::take(&mut self.csi);
        match c.mode {
            // ICH - insert <n> blank char
            b'@' => self.insert_blanks(c.arg(0, 1)),
            // CUU - cursor <n> up
            b'A' => self.move_to(self.cur.x, self.cur.y.wrapping_sub(c.maxarg(0, 1))),
            // CUD, VPR - cursor <n> down
            b'B' | b'e' => self.move_to(self.cur.x, self.cur.y.wrapping_add(c.maxarg(0, 1))),
            // DA - device attributes (Go has only a TODO)
            b'c' => {}
            // CUF, HPR - cursor <n> forward
            b'C' | b'a' => self.move_to(self.cur.x.wrapping_add(c.maxarg(0, 1)), self.cur.y),
            // CUB - cursor <n> backward
            b'D' => self.move_to(self.cur.x.wrapping_sub(c.maxarg(0, 1)), self.cur.y),
            // CNL - cursor <n> down and first col
            b'E' => self.move_to(0, self.cur.y.wrapping_add(c.arg(0, 1))),
            // CPL - cursor <n> up and first col
            b'F' => self.move_to(0, self.cur.y.wrapping_sub(c.arg(0, 1))),
            // TBC - tabulation clear: 0 the current stop, 3 all (others are unknown)
            b'g' => match c.arg(0, 0) {
                0 => {
                    if let Some(tab) = self.tab_mut(self.cur.x) {
                        *tab = false;
                    }
                }
                3 => self.tabs.fill(false),
                _ => {}
            },
            // CHA, HPA - move to <col>
            b'G' | b'`' => self.move_to(c.arg(0, 1).wrapping_sub(1), self.cur.y),
            // CUP, HVP - move to <row> <col>
            b'H' | b'f' => {
                self.move_abs_to(c.arg(1, 1).wrapping_sub(1), c.arg(0, 1).wrapping_sub(1));
            }
            // CHT - cursor forward tabulation <n> tab stops
            b'I' => self.put_tabs(c.arg(0, 1), /* forward= */ true),
            // ED - clear screen: 0 below, 1 above (Go skips line 0 when the cursor is on line
            // 1), 2 all; others are unknown
            b'J' => match c.arg(0, 0) {
                0 => {
                    self.clear(self.cur.x, self.cur.y, self.cols - 1, self.cur.y);
                    if self.cur.y < self.rows - 1 {
                        self.clear(0, self.cur.y + 1, self.cols - 1, self.rows - 1);
                    }
                }
                1 => {
                    if self.cur.y > 1 {
                        self.clear(0, 0, self.cols - 1, self.cur.y - 1);
                    }
                    self.clear(0, self.cur.y, self.cur.x, self.cur.y);
                }
                2 => self.clear(0, 0, self.cols - 1, self.rows - 1),
                _ => {}
            },
            // EL - clear line: 0 right, 1 left, 2 all
            b'K' => match c.arg(0, 0) {
                0 => self.clear(self.cur.x, self.cur.y, self.cols - 1, self.cur.y),
                1 => self.clear(0, self.cur.y, self.cur.x, self.cur.y),
                2 => self.clear(0, self.cur.y, self.cols - 1, self.cur.y),
                _ => {}
            },
            // SU - scroll <n> lines up
            b'S' => self.scroll_up(self.top, c.arg(0, 1)),
            // SD - scroll <n> lines down
            b'T' => self.scroll_down(self.top, c.arg(0, 1)),
            // IL - insert <n> blank lines
            b'L' => self.insert_blank_lines(c.arg(0, 1)),
            // RM - reset mode
            b'l' => self.set_mode(c.r#priv, /* set= */ false, &c.args),
            // DL - delete <n> lines
            b'M' => self.delete_lines(c.arg(0, 1)),
            // ECH - erase <n> chars
            b'X' => self.clear(
                self.cur.x,
                self.cur.y,
                self.cur.x.wrapping_add(c.arg(0, 1)).wrapping_sub(1),
                self.cur.y,
            ),
            // DCH - delete <n> chars
            b'P' => self.delete_chars(c.arg(0, 1)),
            // CBT - cursor backward tabulation <n> tab stops
            b'Z' => self.put_tabs(c.arg(0, 1), /* forward= */ false),
            // VPA - move to <row>
            b'd' => self.move_abs_to(self.cur.x, c.arg(0, 1).wrapping_sub(1)),
            // SM - set terminal mode
            b'h' => self.set_mode(c.r#priv, /* set= */ true, &c.args),
            // SGR - terminal attribute (color)
            b'm' => self.set_attr(&c.args),
            // DSR - device status report (5), CPR - cursor position report (6); the replies
            // go to the writer and Go ignores write errors.
            b'n' => match c.arg(0, 0) {
                5 => {
                    let _ = self.w.write_all(b"\x1b[0n");
                }
                6 => {
                    let _ = write!(self.w, "\x1b[{};{}R", self.cur.y + 1, self.cur.x + 1);
                }
                _ => {}
            },
            // DECSTBM - set scrolling region (the private form is unknown)
            b'r' => {
                if !c.r#priv {
                    self.set_scroll(
                        c.arg(0, 1).wrapping_sub(1),
                        c.arg(1, self.rows).wrapping_sub(1),
                    );
                    self.move_abs_to(0, 0);
                }
            }
            // DECSC - save cursor position (ANSI.SYS)
            b's' => self.save_cursor(),
            // DECRC - restore cursor position (ANSI.SYS)
            b'u' => self.restore_cursor(),
            // unknown CSI sequence (logged by Go)
            _ => {}
        }
        self.csi = c;
    }

    /// Go's CHT/CBT loop `for i := 0; i < n; i++ { t.putTab(forward) }`, which can run for hours
    /// on a huge `n`. Each tab's cursor depends only on the cursor before it, and within
    /// `cols + 2` tabs the cursor stops changing, or (on a zero-size terminal, where Go's clamp
    /// flips the row between 0 and -1) alternates between two states; the remaining tabs are
    /// skipped then, with the same result.
    fn put_tabs(&mut self, n: i64, forward: bool) {
        let mut i = 0;
        let mut two_back: Option<Cursor> = None;
        while i < n {
            let prev = self.cur;
            self.put_tab(forward);
            i += 1;
            if self.cur == prev {
                return;
            }
            if two_back == Some(self.cur) {
                if (n - i) % 2 == 1 {
                    self.cur = prev;
                }
                return;
            }
            two_back = Some(prev);
        }
    }
}
