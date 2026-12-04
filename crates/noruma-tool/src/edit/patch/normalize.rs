//! Port of omp `edit/normalize.ts` (whitespace, Unicode, and indentation helpers) plus the
//! JavaScript string semantics the patch engine relies on (`trim`, UTF-16 lengths).

use std::borrow::Cow;

use unicode_normalization::UnicodeNormalization as _;

/// JavaScript `String.prototype.trim` whitespace: WhiteSpace plus LineTerminator.
pub(crate) fn is_js_space(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r' | ' ' | '\u{A0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200A}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}'
                | '\u{FEFF}'
    )
}

/// JavaScript `trim()`.
pub(crate) fn trim(s: &str) -> &str {
    s.trim_matches(is_js_space)
}

/// JavaScript `trimStart()`.
pub(crate) fn trim_start(s: &str) -> &str {
    s.trim_start_matches(is_js_space)
}

/// JavaScript `trimEnd()`.
pub(crate) fn trim_end(s: &str) -> &str {
    s.trim_end_matches(is_js_space)
}

/// JavaScript `split(/\s+/)` without empty pieces.
pub(crate) fn split_js_space(s: &str) -> impl Iterator<Item = &str> {
    s.split(is_js_space).filter(|p| !p.is_empty())
}

/// JavaScript `.length`: UTF-16 code units.
pub(crate) fn utf16_len(s: &str) -> usize {
    if s.is_ascii() {
        s.len()
    } else {
        s.encode_utf16().count()
    }
}

/// JavaScript `slice(0, units)`. A surrogate pair cut in half yields U+FFFD, which is what the
/// lone surrogate JavaScript keeps there becomes once encoded as UTF-8.
pub(crate) fn utf16_prefix(s: &str, units: usize) -> Cow<'_, str> {
    let mut used = 0;
    for (i, c) in s.char_indices() {
        let next = used + c.len_utf16();
        if next > units {
            return if used < units {
                Cow::Owned(format!("{}\u{FFFD}", &s[..i]))
            } else {
                Cow::Borrowed(&s[..i])
            };
        }
        used = next;
    }
    Cow::Borrowed(s)
}

/// `line` cut to `max_len` UTF-16 units with a trailing `…` when longer.
pub(crate) fn truncate_line(line: &str, max_len: usize) -> Cow<'_, str> {
    if utf16_len(line) > max_len {
        Cow::Owned(format!(
            "{}…",
            utf16_prefix(line, max_len.saturating_sub(1))
        ))
    } else {
        Cow::Borrowed(line)
    }
}

/// omp `normalizeToLF`: CRLF and lone CR become LF.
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

/// Count leading whitespace characters (spaces and tabs) in a line.
pub fn count_leading_whitespace(line: &str) -> usize {
    line.bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count()
}

/// The leading whitespace (spaces and tabs) of a line.
pub fn leading_whitespace(line: &str) -> &str {
    &line[..count_leading_whitespace(line)]
}

fn is_non_empty_line(line: &str) -> bool {
    !trim(line).is_empty()
}

/// The indentation character used in text (space or tab).
pub fn detect_indent_char(text: &str) -> char {
    text.split('\n')
        .find_map(|line| leading_whitespace(line).chars().next())
        .unwrap_or(' ')
}

fn gcd(a: usize, b: usize) -> usize {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    x
}

struct IndentProfile<'a> {
    lines: Vec<&'a str>,
    indent_char: Option<char>,
    space_only: bool,
    tab_only: bool,
    mixed: bool,
    unit: usize,
    non_empty_count: usize,
}

fn build_indent_profile(text: &str) -> IndentProfile<'_> {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut indent_counts = Vec::new();
    let mut indent_char: Option<char> = None;
    let (mut space_only, mut tab_only, mut mixed) = (true, true, false);
    let mut non_empty_count = 0;
    for line in &lines {
        if !is_non_empty_line(line) {
            continue;
        }
        non_empty_count += 1;
        let indent = leading_whitespace(line);
        indent_counts.push(indent.len());
        let (has_space, has_tab) = (indent.contains(' '), indent.contains('\t'));
        if has_space {
            tab_only = false;
        }
        if has_tab {
            space_only = false;
        }
        if has_space && has_tab {
            mixed = true;
        }
        if let Some(current) = indent.chars().next() {
            match indent_char {
                None => indent_char = Some(current),
                Some(c) if c != current => mixed = true,
                Some(_) => {}
            }
        }
    }
    let mut unit = 0;
    if space_only && non_empty_count > 0 {
        unit = indent_counts
            .iter()
            .filter(|&&c| c != 0)
            .fold(0, |cur, &c| if cur == 0 { c } else { gcd(cur, c) });
    }
    if tab_only && non_empty_count > 0 {
        unit = 1;
    }
    IndentProfile {
        lines,
        indent_char,
        space_only,
        tab_only,
        mixed,
        unit,
        non_empty_count,
    }
}

/// Converts lines indented purely with tabs to `spaces_per_tab` spaces per tab.
pub fn convert_leading_tabs_to_spaces(text: &str, spaces_per_tab: usize) -> String {
    if spaces_per_tab == 0 {
        return text.to_owned();
    }
    text.split('\n')
        .map(|line| {
            let trimmed = trim_start(line);
            if trimmed.is_empty() {
                return line.to_owned();
            }
            let leading = leading_whitespace(line);
            if !leading.contains('\t') || leading.contains(' ') {
                return line.to_owned();
            }
            format!("{}{trimmed}", " ".repeat(leading.len() * spaces_per_tab))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn replace_unicode_character(c: char) -> &'static str {
    match u32::from(c) {
        0x2010..=0x2015 | 0x2212 => "-",
        0x2018..=0x201B => "'",
        0x201C..=0x201F => "\"",
        0xA0 | 0x2002..=0x200A | 0x202F | 0x205F | 0x3000 => " ",
        0x2260 => "!=",
        0xBD => "1/2",
        _ => "",
    }
}

/// omp `normalizeUnicode`: trims, folds typographic punctuation and exotic spaces, NFC.
pub fn normalize_unicode(s: &str) -> Cow<'_, str> {
    let trimmed = trim(s);
    if trimmed.is_ascii() {
        return Cow::Borrowed(trimmed);
    }
    let mut out = String::with_capacity(trimmed.len());
    for c in trimmed.chars() {
        match u32::from(c) {
            0xA0
            | 0xBD
            | 0x2002..=0x200D
            | 0x2010..=0x201F
            | 0x202F
            | 0x205F
            | 0x2212
            | 0x2260
            | 0x3000
            | 0xFEFF => out.push_str(replace_unicode_character(c)),
            _ => out.push(c),
        }
    }
    Cow::Owned(out.nfc().collect())
}

/// omp `normalizeForFuzzy`: trims, collapses runs of spaces/tabs, folds a few quote and dash
/// variants to ASCII.
pub fn normalize_for_fuzzy(line: &str) -> String {
    let trimmed = trim(line);
    let mut out = String::with_capacity(trimmed.len());
    let mut in_space = false;
    for c in trimmed.chars() {
        let c = match c {
            '"' | '\u{201E}' | '\u{201F}' | '\u{AB}' | '\u{BB}' => '"',
            '\'' | '\u{201A}' | '\u{201B}' | '`' | '\u{B4}' => '\'',
            '\u{2010}'..='\u{2014}' | '\u{2212}' => '-',
            c => c,
        };
        if c == ' ' || c == '\t' {
            if !in_space {
                out.push(' ');
                in_space = true;
            }
            continue;
        }
        in_space = false;
        out.push(c);
    }
    out
}

fn is_indentation_only_rewrite(old_text: &str, new_text: &str) -> bool {
    let old_lines: Vec<&str> = old_text.split('\n').collect();
    let new_lines: Vec<&str> = new_text.split('\n').collect();
    old_lines.len() == new_lines.len()
        && old_lines
            .iter()
            .zip(&new_lines)
            .all(|(o, n)| trim(o) == trim(n))
}

fn maybe_convert_tab_indentation(
    old: &IndentProfile<'_>,
    actual: &IndentProfile<'_>,
    new: &IndentProfile<'_>,
    new_text: &str,
) -> Option<String> {
    if !actual.space_only || !old.tab_only || !new.tab_only || actual.unit == 0 {
        return None;
    }
    for (old_line, actual_line) in old.lines.iter().zip(&actual.lines) {
        if !is_non_empty_line(old_line) || !is_non_empty_line(actual_line) {
            continue;
        }
        let old_indent = count_leading_whitespace(old_line);
        if old_indent == 0 {
            continue;
        }
        if count_leading_whitespace(actual_line) != old_indent * actual.unit {
            return None;
        }
    }
    Some(convert_leading_tabs_to_spaces(new_text, actual.unit))
}

fn compute_uniform_indent_delta(
    old: &IndentProfile<'_>,
    actual: &IndentProfile<'_>,
) -> Option<i64> {
    let deltas: Vec<i64> = old
        .lines
        .iter()
        .zip(&actual.lines)
        .filter(|(o, a)| is_non_empty_line(o) && is_non_empty_line(a))
        .map(|(o, a)| count_leading_whitespace(a) as i64 - count_leading_whitespace(o) as i64)
        .collect();
    let first = *deltas.first()?;
    deltas.iter().all(|&d| d == first).then_some(first)
}

/// Shifts one non-blank line by `delta` columns of `indent_char` (removal stops at its indent).
pub(crate) fn shift_line(line: &str, delta: i64, indent_char: char) -> String {
    if !is_non_empty_line(line) {
        return line.to_owned();
    }
    if delta > 0 {
        let mut out = String::with_capacity(line.len() + delta as usize);
        out.extend(std::iter::repeat_n(indent_char, delta as usize));
        out.push_str(line);
        return out;
    }
    let remove = (delta.unsigned_abs() as usize).min(count_leading_whitespace(line));
    line[remove..].to_owned()
}

/// Adjust `new_text` indentation by the delta between what was provided (`old_text`) and what
/// was actually matched (`actual_text`).
pub fn adjust_indentation(old_text: &str, actual_text: &str, new_text: &str) -> String {
    if old_text == actual_text || is_indentation_only_rewrite(old_text, new_text) {
        return new_text.to_owned();
    }
    let old = build_indent_profile(old_text);
    let actual = build_indent_profile(actual_text);
    let new = build_indent_profile(new_text);
    if [&old, &actual, &new].iter().any(|p| p.non_empty_count == 0) {
        return new_text.to_owned();
    }
    if [&old, &actual, &new].iter().any(|p| p.mixed) {
        return new_text.to_owned();
    }
    if let (Some(o), Some(a)) = (old.indent_char, actual.indent_char)
        && o != a
    {
        return maybe_convert_tab_indentation(&old, &actual, &new, new_text)
            .unwrap_or_else(|| new_text.to_owned());
    }
    let delta = match compute_uniform_indent_delta(&old, &actual) {
        Some(d) if d != 0 => d,
        _ => return new_text.to_owned(),
    };
    if let (Some(n), Some(a)) = (new.indent_char, actual.indent_char)
        && n != a
    {
        return new_text.to_owned();
    }
    let indent_char = actual
        .indent_char
        .or(old.indent_char)
        .unwrap_or_else(|| detect_indent_char(actual_text));
    new_text
        .split('\n')
        .map(|line| shift_line(line, delta, indent_char))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn js_string_semantics() {
        assert_eq!(trim("\u{FEFF}\u{A0} x \u{2028}"), "x");
        assert_eq!(trim("\u{85}x"), "\u{85}x");
        assert_eq!(utf16_len("a😀"), 3);
        assert_eq!(utf16_prefix("a😀b", 1), "a");
        assert_eq!(utf16_prefix("a😀b", 2), "a\u{FFFD}");
        assert_eq!(utf16_prefix("a😀b", 3), "a😀");
        assert_eq!(truncate_line("abcdef", 4), "abc…");
        assert_eq!(normalize_to_lf("a\r\nb\rc"), "a\nb\nc");
    }

    #[test]
    fn fuzzy_and_unicode_folding_match_omp() {
        assert_eq!(
            normalize_for_fuzzy("  a \t\u{2013}  \u{AB}b\u{BB} \u{201C} "),
            "a - \"b\" \u{201C}"
        );
        assert_eq!(normalize_unicode(" a\u{2016}\u{2013}\u{201C} "), "a-\"");
    }

    #[test]
    fn indentation_adjusts_by_uniform_delta() {
        assert_eq!(
            adjust_indentation("const x = 1;", "    const x = 1;", "const x = 42;"),
            "    const x = 42;"
        );
        assert_eq!(
            adjust_indentation("\tfoo\n\t\tbar", "    foo\n        bar", "\tfoo\n\t\tbaz"),
            "    foo\n        baz"
        );
    }
}
