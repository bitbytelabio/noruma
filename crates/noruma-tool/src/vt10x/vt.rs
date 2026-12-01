//! Go vt.go (`New`, `WithSize`) and vt_posix.go (`newTerminal`, `init`, `Write`).

use std::collections::HashMap;
use std::io;

use super::color::{DEFAULT_BG, DEFAULT_FG};
use super::csi::CsiEscape;
use super::parse::ParseState;
use super::str_escape::StrEscape;
use super::{Cursor, Terminal};

impl Terminal {
    /// Go `vt10x.New(vt10x.WithSize(cols, rows))`, with Go's default writer `ioutil.Discard`.
    ///
    /// A `cols` or `rows` below 1 leaves Go's zero-size state: `size()` is `(0, 0)` and the
    /// cursor sits at (-1, -1).
    pub fn new(cols: i64, rows: i64) -> Terminal {
        // newTerminal(info) over newState(info.w)
        let mut t = Terminal {
            w: io::sink(),
            cols: 0,
            rows: 0,
            lines: Vec::new(),
            alt_lines: Vec::new(),
            cur: Cursor::default(),
            cur_saved: Cursor::default(),
            top: 0,
            bottom: 0,
            mode: 0,
            state: ParseState::Parse,
            str: StrEscape::default(),
            csi: CsiEscape::default(),
            tabs: Vec::new(),
            color_override: HashMap::new(),
        };
        t.init(cols, rows);
        t
    }

    /// Go `(*terminal).init`.
    fn init(&mut self, cols: i64, rows: i64) {
        self.state = ParseState::Parse;
        self.cur.attr.fg = DEFAULT_FG;
        self.cur.attr.bg = DEFAULT_BG;
        // Go `Resize`: `resize` under the lock (unlocking only resets the change flags).
        self.resize(cols, rows);
        self.reset();
    }

    /// Go `(*terminal).Write`: decodes `p` like `bytes.Reader.ReadRune` and parses every rune.
    /// An invalid byte reads as `(RuneError, 1)` and is skipped (a trailing one ends the call),
    /// and nothing carries over between calls, so a rune split across two writes is lost.
    pub fn write(&mut self, p: &[u8]) {
        for chunk in p.utf8_chunks() {
            for c in chunk.valid().chars() {
                self.put(c as i32);
            }
        }
    }
}
