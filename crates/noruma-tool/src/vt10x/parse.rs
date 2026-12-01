//! Go parse.go: the parser states and the C0 control codes.

use super::Terminal;
use super::state::{ATTR_GFX, ATTR_WRAP, CURSOR_WRAP_NEXT, MODE_APP_KEYPAD, MODE_CRLF, MODE_WRAP};

/// Go `parseState`: which `State` parse method gets the next rune.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParseState {
    /// `parse`: the ground state, printing.
    Parse,
    /// `parseEsc`: after `ESC`.
    Esc,
    /// `parseEscCSI`: collecting a CSI sequence.
    EscCsi,
    /// `parseEscStr`: collecting an OSC/DCS/APC/PM/title string.
    EscStr,
    /// `parseEscStrEnd`: after `ESC` inside a string.
    EscStrEnd,
    /// `parseEscAltCharset`: after `ESC (`.
    EscAltCharset,
    /// `parseEscTest`: after `ESC #`.
    EscTest,
}

/// Go `isControlCode`: C0 controls and DEL (not C1).
fn is_control_code(c: i32) -> bool {
    c < 0x20 || c == 0o177
}

impl Terminal {
    /// Go `parse`: prints `c` at the cursor. Control codes are handled instead, and the ones
    /// `handleControlCodes` does not know are printed as they are in gfx mode, else dropped.
    pub(super) fn parse(&mut self, c: i32) {
        if is_control_code(c)
            && (self.handle_control_codes(c) || self.cur.attr.mode & ATTR_GFX == 0)
        {
            return;
        }
        if self.mode & MODE_WRAP != 0 && self.cur.state & CURSOR_WRAP_NEXT != 0 {
            if let Some(cell) = self.glyph_mut(self.cur.x, self.cur.y) {
                cell.mode |= ATTR_WRAP;
            }
            self.newline(/* first_col= */ true);
        }
        // Go only logs "insert mode not implemented" when ModeInsert is set.
        self.set_char(c, self.cur.attr, self.cur.x, self.cur.y);
        if self.cur.x + 1 < self.cols {
            self.move_to(self.cur.x + 1, self.cur.y);
        } else {
            self.cur.state |= CURSOR_WRAP_NEXT;
        }
    }

    /// Go `parseEsc`: the rune after `ESC`.
    pub(super) fn parse_esc(&mut self, c: i32) {
        if self.handle_control_codes(c) {
            return;
        }
        let mut next = ParseState::Parse;
        match u8::try_from(c).ok() {
            Some(b'[') => next = ParseState::EscCsi,
            Some(b'#') => next = ParseState::EscTest,
            // DCS, APC, PM, OSC, and the old title set
            Some(b'P' | b'_' | b'^' | b']' | b'k') => {
                self.str.reset();
                self.str.typ = c;
                next = ParseState::EscStr;
            }
            // set primary charset G0
            Some(b'(') => next = ParseState::EscAltCharset,
            // G1, G2, G3 (ignored: the designator that follows is printed)
            Some(b')' | b'*' | b'+') => {}
            // IND - linefeed
            Some(b'D') => {
                if self.cur.y == self.bottom {
                    self.scroll_up(self.top, 1);
                } else {
                    self.move_to(self.cur.x, self.cur.y + 1);
                }
            }
            // NEL - next line
            Some(b'E') => self.newline(/* first_col= */ true),
            // HTS - horizontal tab stop
            Some(b'H') => {
                if let Some(tab) = self.tab_mut(self.cur.x) {
                    *tab = true;
                }
            }
            // RI - reverse index
            Some(b'M') => {
                if self.cur.y == self.top {
                    self.scroll_down(self.top, 1);
                } else {
                    self.move_to(self.cur.x, self.cur.y - 1);
                }
            }
            // RIS - reset to initial state
            Some(b'c') => self.reset(),
            // DECPAM - application keypad
            Some(b'=') => self.mode |= MODE_APP_KEYPAD,
            // DECPNM - normal keypad
            Some(b'>') => self.mode &= !MODE_APP_KEYPAD,
            // DECSC - save cursor
            Some(b'7') => self.save_cursor(),
            // DECRC - restore cursor
            Some(b'8') => self.restore_cursor(),
            // DECID (Go has only a TODO), ST, and unknown sequences (logged by Go)
            _ => {}
        }
        self.state = next;
    }

    /// Go `parseEscCSI`: collects the CSI bytes. A rune counts as its low byte (Go `byte(c)`), so
    /// for example `Ł` (U+0141) ends the sequence as `A`.
    pub(super) fn parse_esc_csi(&mut self, c: i32) {
        if self.handle_control_codes(c) {
            return;
        }
        if self.csi.put(c as u8) {
            self.state = ParseState::Parse;
            self.handle_csi();
        }
    }

    /// Go `parseEscStr`: collects a string until BEL or `ESC`; other control codes are kept.
    pub(super) fn parse_esc_str(&mut self, c: i32) {
        match c {
            0x1b => self.state = ParseState::EscStrEnd,
            // backwards compatibility to xterm
            0x07 => {
                self.state = ParseState::Parse;
                self.handle_str();
            }
            _ => self.str.put(c),
        }
    }

    /// Go `parseEscStrEnd`: `ESC \` ends the string; any other rune that is not a handled control
    /// code is dropped along with the string.
    pub(super) fn parse_esc_str_end(&mut self, c: i32) {
        if self.handle_control_codes(c) {
            return;
        }
        self.state = ParseState::Parse;
        if c == i32::from(b'\\') {
            self.handle_str();
        }
    }

    /// Go `parseEscAltCharset`: `ESC ( 0` turns the line-drawing set on, `ESC ( B` off.
    pub(super) fn parse_esc_alt_charset(&mut self, c: i32) {
        if self.handle_control_codes(c) {
            return;
        }
        match u8::try_from(c).ok() {
            // line drawing set
            Some(b'0') => self.cur.attr.mode |= ATTR_GFX,
            // USASCII
            Some(b'B') => self.cur.attr.mode &= !ATTR_GFX,
            // UK, multinational, Finnish, German (ignored) and unknown charsets (logged by Go)
            _ => {}
        }
        self.state = ParseState::Parse;
    }

    /// Go `parseEscTest`: `ESC # 8` (DECALN) fills the screen with `E` in the cursor's
    /// attributes.
    pub(super) fn parse_esc_test(&mut self, c: i32) {
        if self.handle_control_codes(c) {
            return;
        }
        if c == i32::from(b'8') {
            for y in 0..self.rows {
                for x in 0..self.cols {
                    self.set_char(i32::from(b'E'), self.cur.attr, x, y);
                }
            }
        }
        self.state = ParseState::Parse;
    }

    /// Go `handleControlCodes`: acts on the control codes vt10x knows and reports whether `c`
    /// was one.
    pub(super) fn handle_control_codes(&mut self, c: i32) -> bool {
        if !is_control_code(c) {
            return false;
        }
        match c {
            // HT
            0x09 => self.put_tab(/* forward= */ true),
            // BS
            0x08 => self.move_to(self.cur.x - 1, self.cur.y),
            // CR
            0x0d => self.move_to(0, self.cur.y),
            // LF, VT, FF: to the first column only in LNM mode
            0x0a..=0x0c => self.newline(self.mode & MODE_CRLF != 0),
            // BEL
            0x07 => {}
            // ESC
            0x1b => {
                self.csi.reset();
                self.state = ParseState::Esc;
            }
            // SO, SI: other charsets are not supported
            0x0e | 0x0f => {}
            // SUB, CAN: only the CSI buffer is reset, the parse state stays
            0x1a | 0x18 => self.csi.reset(),
            // ENQ, NUL, XON, XOFF, DEL (ignored)
            0x05 | 0x00 | 0x11 | 0x13 | 0x7f => {}
            _ => return false,
        }
        true
    }
}
