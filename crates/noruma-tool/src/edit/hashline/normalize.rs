//! Line-ending detection/round-trip and BOM stripping the patcher uses to canonicalize text
//! to LF before applying edits (port of omp hashline `normalize.ts`).

use std::borrow::Cow;

/// UTF-8 byte-order mark.
pub const BOM: &str = "\u{FEFF}";

/// The first line ending style in `content`; LF when neither is present.
pub fn detect_line_ending(content: &str) -> &'static str {
    match (content.find("\r\n"), content.find('\n')) {
        (Some(crlf), Some(lf)) if crlf < lf => "\r\n",
        _ => "\n",
    }
}

/// Normalizes every line ending (`\r\n` and lone `\r`) to LF.
pub fn normalize_to_lf(text: &str) -> Cow<'_, str> {
    if !text.contains('\r') {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else {
            out.push(c);
        }
    }
    Cow::Owned(out)
}

/// Re-encodes LF text with `ending`.
pub fn restore_line_endings(text: &str, ending: &str) -> String {
    if ending == "\r\n" {
        text.replace('\n', "\r\n")
    } else {
        text.to_owned()
    }
}

/// A leading BOM split off its text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BomResult<'a> {
    /// Either `""` or [`BOM`].
    pub bom: &'static str,
    pub text: &'a str,
}

/// Strips a UTF-8 BOM if present.
pub fn strip_bom(content: &str) -> BomResult<'_> {
    match content.strip_prefix(BOM) {
        Some(text) => BomResult { bom: BOM, text },
        None => BomResult {
            bom: "",
            text: content,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        assert_eq!(detect_line_ending("a\r\nb\n"), "\r\n");
        assert_eq!(detect_line_ending("a\nb\r\n"), "\n");
        assert_eq!(normalize_to_lf("a\r\nb\rc"), "a\nb\nc");
        assert_eq!(restore_line_endings("a\nb", "\r\n"), "a\r\nb");
        assert_eq!(strip_bom("\u{FEFF}x").text, "x");
    }
}
