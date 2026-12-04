//! Line-ending, BOM, and fuzzy-comparison normalization shared by the edit engines.

use std::borrow::Cow;

use unicode_normalization::UnicodeNormalization as _;

/// The file's dominant line ending: CRLF when the first `\r\n` precedes the first bare `\n`.
pub fn detect_eol(text: &str) -> &'static str {
    match (text.find("\r\n"), text.find('\n')) {
        (Some(crlf), Some(lf)) if crlf < lf => "\r\n",
        _ => "\n",
    }
}

/// Converts CRLF and standalone CR to LF (matching `hashline::normalize::normalize_to_lf`).
pub fn to_lf(text: &str) -> Cow<'_, str> {
    if text.contains('\r') {
        Cow::Owned(text.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        Cow::Borrowed(text)
    }
}

/// Converts LF text back to `eol`.
pub fn restore_eol(text: &str, eol: &str) -> String {
    if eol == "\r\n" {
        text.replace('\n', "\r\n")
    } else {
        text.to_owned()
    }
}

/// Splits a leading UTF-8 BOM off `text`.
pub fn strip_bom(text: &str) -> (bool, &str) {
    match text.strip_prefix('\u{FEFF}') {
        Some(rest) => (true, rest),
        None => (false, text),
    }
}

/// A file's text split into its on-disk encoding details and LF-normalized body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decoded {
    pub bom: bool,
    pub eol: &'static str,
    pub text: String,
}

impl Decoded {
    /// Decodes raw file text: strips the BOM, records the EOL, normalizes to LF.
    pub fn new(raw: &str) -> Decoded {
        let (bom, rest) = strip_bom(raw);
        Decoded {
            bom,
            eol: detect_eol(rest),
            text: to_lf(rest).into_owned(),
        }
    }

    /// Re-encodes LF `text` with this file's BOM and line ending.
    pub fn encode(&self, text: &str) -> String {
        let body = restore_eol(text, self.eol);
        if self.bom {
            format!("\u{FEFF}{body}")
        } else {
            body
        }
    }
}

fn fold_char(c: char, out: &mut String) {
    match u32::from(c) {
        0x2010..=0x2015 | 0x2212 => out.push('-'),
        0x2018..=0x201B => out.push('\''),
        0x201C..=0x201F => out.push('"'),
        0xA0 | 0x2002..=0x200A | 0x202F | 0x205F | 0x3000 => out.push(' '),
        0x2260 => out.push_str("!="),
        0xBD => out.push_str("1/2"),
        0x200B..=0x200D | 0xFEFF => {}
        _ => out.push(c),
    }
}

/// Trimmed line with typographic punctuation and exotic spaces folded to ASCII, NFC-normalized.
pub fn fuzzy_norm(line: &str) -> Cow<'_, str> {
    let t = line.trim();
    if t.is_ascii() {
        return Cow::Borrowed(t);
    }
    let mut folded = String::with_capacity(t.len());
    for c in t.chars() {
        fold_char(c, &mut folded);
    }
    Cow::Owned(folded.nfc().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eol_and_bom() {
        assert_eq!(detect_eol("a\r\nb\n"), "\r\n");
        assert_eq!(detect_eol("a\nb\r\n"), "\n");
        assert_eq!(detect_eol("abc"), "\n");
        let d = Decoded::new("\u{FEFF}x\r\ny\r\n");
        assert!(d.bom);
        assert_eq!(d.text, "x\ny\n");
        assert_eq!(d.encode("x\nz\n"), "\u{FEFF}x\r\nz\r\n");
    }

    #[test]
    fn fuzzy_folds_typography() {
        assert_eq!(
            fuzzy_norm("  \u{201C}hi\u{201D} \u{2014} it\u{2019}s\u{00A0}ok "),
            "\"hi\" - it's ok"
        );
        assert_eq!(fuzzy_norm("a\u{200B}b \u{2260} \u{00BD}"), "ab != 1/2");
        assert_eq!(fuzzy_norm("  plain  "), "plain");
    }
}
