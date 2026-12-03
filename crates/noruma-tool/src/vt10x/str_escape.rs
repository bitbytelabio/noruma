//! Go str.go: STR sequences, the string-argument escapes (OSC, DCS, APC, PM and the old
//! `ESC k` title).

use std::io::Write as _;

use super::Terminal;
use super::color::{DEFAULT_BG, DEFAULT_FG, color};
use super::csi::atoi;
use super::state::between;

/// Go `strEscape`: the string being read (at most 256 runes are kept) and, once it ended, its
/// `;`-separated arguments.
#[derive(Debug, Default)]
pub(super) struct StrEscape {
    /// Go `typ`: the rune after `ESC` that opened the string.
    pub(super) typ: i32,
    buf: Vec<i32>,
    args: Vec<String>,
}

impl StrEscape {
    /// Go `(*strEscape).reset`.
    pub(super) fn reset(&mut self) {
        self.typ = 0;
        self.buf.clear();
        self.args = Vec::new();
    }

    /// Go `(*strEscape).put`: runes past the 256th are dropped.
    pub(super) fn put(&mut self, c: i32) {
        if self.buf.len() < 256 {
            self.buf.push(c);
        }
    }

    /// Go `(*strEscape).parse`: `strings.Split(string(s.buf), ";")`.
    fn parse(&mut self) {
        // string([]rune) turns an invalid rune into U+FFFD (decoded runes are always valid).
        let s: String = self
            .buf
            .iter()
            .map(|&c| {
                u32::try_from(c)
                    .ok()
                    .and_then(char::from_u32)
                    .unwrap_or('\u{FFFD}')
            })
            .collect();
        self.args = s.split(';').map(str::to_owned).collect();
    }

    /// Go `(*strEscape).arg`: argument `i` read with `strconv.Atoi`, or `def` when it is missing
    /// or not a number.
    fn arg(&self, i: usize, def: i64) -> i64 {
        self.args
            .get(i)
            .and_then(|a| atoi(a.as_bytes()))
            .unwrap_or(def)
    }

    /// Go `(*strEscape).argString`: argument `i`, or `def` when it is missing.
    fn arg_string<'a>(&'a self, i: usize, def: &'a str) -> &'a str {
        self.args.get(i).map_or(def, String::as_str)
    }
}

impl Terminal {
    /// Go `handleSTR`: runs the string sequence that just ended. Only OSC 4 (set a palette
    /// color), 10 (set the default foreground) and 104 (reset a palette color) change state,
    /// through the color overrides `Cell` applies; OSC 11 (default background) is always
    /// rejected, since `1 << 24 + 1` is out of `setColorName`'s range. Queries (`?`) reply to
    /// the writer. Titles (OSC 0-2, `ESC k`) only feed Go's `Title()`, which is not ported; DCS,
    /// APC and PM are ignored.
    pub(super) fn handle_str(&mut self) {
        // Go reads the string through `s := &t.str`; nothing below touches `t.str`.
        let mut s = std::mem::take(&mut self.str);
        s.parse();
        if s.typ == i32::from(b']') {
            match s.arg(0, 0) {
                10 => {
                    if s.args.len() >= 2 {
                        let c = s.arg_string(1, "");
                        if c == "?" {
                            self.osc_color_response(i64::from(DEFAULT_FG), 10);
                        } else {
                            self.set_color_name(i64::from(DEFAULT_FG), Some(c));
                        }
                    }
                }
                11 => {
                    if s.args.len() >= 2 {
                        let c = s.arg_string(1, "");
                        if c == "?" {
                            self.osc_color_response(i64::from(DEFAULT_BG), 11);
                        } else {
                            self.set_color_name(i64::from(DEFAULT_BG), Some(c));
                        }
                    }
                }
                // color set; Go falls through into 104 with the color spec
                4 => {
                    if s.args.len() >= 3 {
                        self.osc_color(&s, Some(s.arg_string(2, "")));
                    }
                }
                // color reset
                104 => self.osc_color(&s, None),
                // 0, 1, 2 set the title; anything else is unknown (logged by Go)
                _ => {}
            }
        }
        self.str = s;
    }

    /// Go's `case 104` of `handleSTR`, reached with the color spec `p` from `case 4`.
    fn osc_color(&mut self, s: &StrEscape, p: Option<&str>) {
        let j = if s.args.len() > 1 { s.arg(1, 0) } else { -1 };
        if p == Some("?") {
            self.osc4_color_response(j);
        } else {
            self.set_color_name(j, p);
        }
    }

    /// Go `setColorName`: overrides color `j` (0 through `1 << 24`, the default foreground) with
    /// the color spec `p`, or drops its override when `p` is `None`. Go returns an error for a
    /// bad `j` or spec, which only gets logged; nothing changes then.
    fn set_color_name(&mut self, j: i64, p: Option<&str>) {
        if !between(j, 0, 1 << 24) {
            return;
        }
        match p {
            None => {
                self.color_override.remove(&color(j));
            }
            Some(p) => {
                if let Some((r, g, b)) = parse_color(p) {
                    self.color_override
                        .insert(color(j), color((r << 16) | (g << 8) | b));
                }
            }
        }
    }

    /// Go `oscColorResponse`: replies to an OSC 10/11 query with color `j` (after its override).
    fn osc_color_response(&mut self, j: i64, num: i64) {
        if j < 0 {
            return;
        }
        let j = self
            .color_override
            .get(&color(j))
            .map_or(j, |&k| i64::from(k));
        let (r, g, b) = rgb(j);
        // Go ignores write errors.
        let _ = write!(
            self.w,
            "\x1b]{num};rgb:{r:02x}{r:02x}/{g:02x}{g:02x}/{b:02x}{b:02x}\x07"
        );
    }

    /// Go `osc4ColorResponse`: replies to an OSC 4 query with color `j` (after its override).
    fn osc4_color_response(&mut self, j: i64) {
        if j < 0 {
            return;
        }
        let j = self
            .color_override
            .get(&color(j))
            .map_or(j, |&k| i64::from(k));
        let (r, g, b) = rgb(j);
        // Go ignores write errors.
        let _ = write!(
            self.w,
            "\x1b]4;{j};rgb:{r:02x}{r:02x}/{g:02x}{g:02x}/{b:02x}{b:02x}\x07"
        );
    }
}

/// Go `rgb`: the red, green and blue bytes of a 24-bit color.
fn rgb(j: i64) -> (i64, i64, i64) {
    ((j >> 16) & 0xff, (j >> 8) & 0xff, j & 0xff)
}

/// Go `parseColor`: `rgb:r/g/b` with 1 to 4 hex digits per channel (scaled to 0-255), or `#`
/// followed by 3, 6, 9 or 12 hex digits. Go lowercases the spec with `strings.ToLower` and cuts
/// the `#` form into three byte-equal parts of the lowercased text, signs and stray bytes
/// included; `None` stands for Go's error.
fn parse_color(p: &str) -> Option<(i64, i64, i64)> {
    if p.is_empty() {
        return None;
    }
    let low = p.to_lowercase();
    if let Some(low) = low.strip_prefix("rgb:") {
        let m = rgb_pattern(low)?;
        let base = match m[0].len() {
            1 => 15.0,
            2 => 255.0,
            3 => 4095.0,
            _ => 65535.0,
        };
        let mut rgb = [0; 3];
        for (out, hex) in rgb.iter_mut().zip(m) {
            let v = i64::from_str_radix(hex, 16).ok()?;
            *out = (v as f64 / base * 255.0).round() as i64;
        }
        let [r, g, b] = rgb;
        Some((r, g, b))
    } else if let Some(low) = low.strip_prefix('#') {
        let m = low.bytes().filter(is_hex_digit).count();
        if !one_of(m, &[3, 6, 9, 12]) {
            return None;
        }
        let adv = low.len() / 3;
        let low = low.as_bytes();
        let mut rgb = [0; 3];
        for (i, out) in rgb.iter_mut().enumerate() {
            let part = low.get(adv * i..adv * i + adv)?;
            // strconv.ParseInt(part, 16, 0): an optional sign and hex digits.
            let c = i64::from_str_radix(std::str::from_utf8(part).ok()?, 16).ok()?;
            *out = match adv {
                1 => c << 4,
                2 => c,
                3 => c >> 4,
                _ => c >> 8,
            };
        }
        let [r, g, b] = rgb;
        Some((r, g, b))
    } else {
        None
    }
}

/// Go `RGBPattern.FindAllStringSubmatch(low, -1)` yielding exactly one match: `low` is three
/// groups of the same number (1 to 4) of `[0-9a-f]` separated by `/`, and these are the groups.
fn rgb_pattern(low: &str) -> Option<[&str; 3]> {
    let mut parts = low.split('/');
    let groups = [parts.next()?, parts.next()?, parts.next()?];
    if parts.next().is_some() {
        return None;
    }
    let n = groups[0].len();
    let valid = (1..=4).contains(&n)
        && groups
            .iter()
            .all(|g| g.len() == n && g.bytes().all(|b| is_hex_digit(&b)));
    valid.then_some(groups)
}

/// Go regexp `[\da-f]`.
fn is_hex_digit(b: &u8) -> bool {
    b.is_ascii_digit() || (b'a'..=b'f').contains(b)
}

/// Go `oneOf`.
fn one_of(v: usize, is: &[usize]) -> bool {
    is.contains(&v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_color_rgb_forms() {
        assert_eq!(parse_color("rgb:f/f/f"), Some((255, 255, 255)));
        assert_eq!(parse_color("rgb:ff/00/80"), Some((255, 0, 128)));
        assert_eq!(parse_color("rgb:ffff/0000/8000"), Some((255, 0, 128)));
        assert_eq!(parse_color("RGB:FF/00/00"), Some((255, 0, 0)));
    }

    #[test]
    fn parse_color_rejects() {
        for p in [
            "rgb:ff/0/00",
            "rgb:fffff/0/0",
            "rgb:f/f",
            "#12345",
            "",
            "blue",
        ] {
            assert_eq!(parse_color(p), None, "{p}");
        }
    }

    #[test]
    fn parse_color_hash_forms() {
        assert_eq!(parse_color("#fff"), Some((240, 240, 240)));
        assert_eq!(parse_color("#ffffff"), Some((255, 255, 255)));
    }

    #[test]
    fn str_escape_put_cap_and_args() {
        let mut s = StrEscape::default();
        for _ in 0..300 {
            s.put(i32::from(b'x'));
        }
        assert_eq!(s.buf.len(), 256);

        let mut s = StrEscape::default();
        for c in "4;1;#fff".chars() {
            s.put(c as i32);
        }
        s.parse();
        assert_eq!(s.arg(1, 9), 1);
        assert_eq!(s.arg(5, 9), 9);
        assert_eq!(s.arg(2, 9), 9);
        assert_eq!(s.arg_string(5, "d"), "d");
        assert_eq!(s.arg_string(2, "d"), "#fff");
    }

    #[test]
    fn osc104_resets_override() {
        let mut t = Terminal::new(10, 2);
        t.write(b"\x1b]4;1;#fff\x07\x1b[31mX");
        assert_eq!(t.cell(0, 0).fg, 15_790_320);
        t.write(b"\x1b]104;1\x07");
        assert_eq!(t.cell(0, 0).fg, 1);
    }
}
