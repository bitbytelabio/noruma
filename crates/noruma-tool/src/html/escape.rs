//! Port of the unescaping half of `escape.go`.

use super::entity::{ENTITY, ENTITY2, LONGEST_ENTITY_WITHOUT_SEMICOLON};

fn append_rune(out: &mut Vec<u8>, r: i32) {
    let ch = u32::try_from(r)
        .ok()
        .and_then(char::from_u32)
        .unwrap_or('\u{FFFD}');
    let mut buf = [0u8; 4];
    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
}

/// Go `replacementTable`: what the numeric references 0x80 to 0x9F decode to (the Windows-1252
/// meaning). 0x00 becomes U+FFFD in code; 0x0D stays U+000D.
const REPLACEMENT_TABLE: [i32; 32] = [
    0x20AC, // First entry is what 0x80 should be replaced with.
    0x0081, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039, 0x0152,
    0x008D, 0x017D, 0x008F, 0x0090, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC,
    0x2122, 0x0161, 0x203A, 0x0153, 0x009D, 0x017E, 0x0178, // Last entry is 0x9F.
];

/// Go `entity[name]`: the entity's rune, or 0 when `name` is not an entity.
fn entity(name: &[u8]) -> i32 {
    ENTITY
        .binary_search_by(|(k, _)| (*k).cmp(name))
        .map_or(0, |i| ENTITY[i].1)
}

/// Go `entity2[name]`: the entity's two runes, or `[0, 0]`.
fn entity2(name: &[u8]) -> [i32; 2] {
    ENTITY2
        .binary_search_by(|(k, _)| (*k).cmp(name))
        .map_or([0, 0], |i| ENTITY2[i].1)
}

/// Go `unescapeEntity`: decodes the entity like `&lt;` at the start of `s` (`s[0] == '&'`),
/// appending its bytes to `out`, and returns how many bytes of `s` it consumed. `attribute` is
/// whether `s` is in an attribute value.
//
// Go rewrites the buffer in place (`b[dst:]` from `b[src:]`); every entity's UTF-8 form is no
// longer than its escaped form (Go's TestEntityLength), so appending to a fresh buffer yields
// the same bytes.
fn unescape_entity(out: &mut Vec<u8>, s: &[u8], attribute: bool) -> usize {
    // https://html.spec.whatwg.org/multipage/syntax.html#consume-a-character-reference

    // i starts at 1 because we already know that s[0] == '&'.
    let mut i = 1;

    if s.len() <= 1 {
        out.push(s[0]);
        return 1;
    }

    if s[i] == b'#' {
        if s.len() <= 3 {
            // We need to have at least "&#.".
            out.push(s[0]);
            return 1;
        }
        i += 1;
        let mut c = s[i];
        let mut hex = false;
        if c == b'x' || c == b'X' {
            hex = true;
            i += 1;
        }

        // Go's rune arithmetic: int32, wrapping on overflow.
        let mut x: i32 = 0;
        while i < s.len() {
            c = s[i];
            i += 1;
            if hex {
                if c.is_ascii_digit() {
                    x = x
                        .wrapping_mul(16)
                        .wrapping_add(i32::from(c))
                        .wrapping_sub(i32::from(b'0'));
                    continue;
                } else if (b'a'..=b'f').contains(&c) {
                    x = x
                        .wrapping_mul(16)
                        .wrapping_add(i32::from(c))
                        .wrapping_sub(i32::from(b'a'))
                        .wrapping_add(10);
                    continue;
                } else if (b'A'..=b'F').contains(&c) {
                    x = x
                        .wrapping_mul(16)
                        .wrapping_add(i32::from(c))
                        .wrapping_sub(i32::from(b'A'))
                        .wrapping_add(10);
                    continue;
                }
            } else if c.is_ascii_digit() {
                x = x
                    .wrapping_mul(10)
                    .wrapping_add(i32::from(c))
                    .wrapping_sub(i32::from(b'0'));
                continue;
            }
            if c != b';' {
                i -= 1;
            }
            break;
        }

        if i <= 3 {
            // No characters matched.
            out.push(s[0]);
            return 1;
        }

        if (0x80..=0x9F).contains(&x) {
            // Replace characters from Windows-1252 with UTF-8 equivalents.
            x = REPLACEMENT_TABLE[(x - 0x80) as usize];
        } else if x == 0 || (0xD800..=0xDFFF).contains(&x) || x > 0x10FFFF {
            // Replace invalid characters with the replacement character.
            x = 0xFFFD;
        }

        append_rune(out, x);
        return i;
    }

    // Consume the maximum number of characters possible, with the
    // consumed characters matching one of the named references.

    while i < s.len() {
        let c = s[i];
        i += 1;
        // Lower-cased characters are more common in entities, so we check for them first.
        if c.is_ascii_lowercase() || c.is_ascii_uppercase() || c.is_ascii_digit() {
            continue;
        }
        if c != b';' {
            i -= 1;
        }
        break;
    }

    let entity_name = &s[1..i];
    // Go's two no-op branches: no name, or an attribute value's "&name=" without ';'.
    let no_op = entity_name.is_empty()
        || (attribute && entity_name[entity_name.len() - 1] != b';' && s.len() > i && s[i] == b'=');
    if !no_op {
        let x = entity(entity_name);
        if x != 0 {
            append_rune(out, x);
            return i;
        }
        let x = entity2(entity_name);
        if x[0] != 0 {
            append_rune(out, x[0]);
            append_rune(out, x[1]);
            return i;
        }
        if !attribute {
            let max_len = (entity_name.len() - 1).min(LONGEST_ENTITY_WITHOUT_SEMICOLON);
            for j in (2..=max_len).rev() {
                let x = entity(&entity_name[..j]);
                if x != 0 {
                    append_rune(out, x);
                    return j + 1;
                }
            }
        }
    }

    out.extend_from_slice(&s[..i]);
    i
}

/// Go `unescape`: decodes `b`'s entities, so that `a&lt;b` becomes `a<b`. `attribute` is whether
/// `b` is an attribute value.
pub(super) fn unescape(b: Vec<u8>, attribute: bool) -> Vec<u8> {
    let Some(first) = b.iter().position(|&c| c == b'&') else {
        return b;
    };
    let mut out = Vec::with_capacity(b.len());
    out.extend_from_slice(&b[..first]);
    let mut src = first;
    while src < b.len() {
        let c = b[src];
        if c == b'&' {
            src += unescape_entity(&mut out, &b[src..], attribute);
        } else {
            out.push(c);
            src += 1;
        }
    }
    out
}

/// Go `lower`: lower-cases the A-Z bytes of `b` in place.
pub(super) fn lower(b: &mut [u8]) {
    b.make_ascii_lowercase();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn un(s: &str, attr: bool) -> String {
        String::from_utf8(unescape(s.as_bytes().to_vec(), attr)).unwrap()
    }

    #[test]
    fn named_entities() {
        assert_eq!(un("a&lt;b&amp;c", false), "a<b&c");
        assert_eq!(un("&bogus;", false), "&bogus;");
        assert_eq!(un("&NotEqualTilde;", false), "\u{2242}\u{338}");
    }

    #[test]
    fn numeric_forms() {
        for s in ["&#65;", "&#x41;", "&#X41;"] {
            assert_eq!(un(s, false), "A", "{s}");
        }
        assert_eq!(un("&#128;", false), "€");
        for s in ["&#0;", "&#xD800;", "&#x110000;"] {
            assert_eq!(un(s, false), "\u{FFFD}", "{s}");
        }
    }

    #[test]
    fn incomplete_refs_pass_through() {
        for s in ["&#;", "&#xg", "&", "a&"] {
            assert_eq!(un(s, false), s);
        }
    }

    #[test]
    fn quirk_empty_hex_digits() {
        assert_eq!(un("&#x;", false), "\u{FFFD}");
    }

    #[test]
    fn semicolonless_prefix() {
        assert_eq!(un("&amp", false), "&");
        assert_eq!(un("&notit;", false), "¬it;");
        assert_eq!(un("&notit;", true), "&notit;");
    }

    #[test]
    fn attr_equals_rule() {
        assert_eq!(un("&amp=1", true), "&amp=1");
        assert_eq!(un("&amp=1", false), "&=1");
        assert_eq!(un("&amp;=1", true), "&=1");
    }

    #[test]
    fn no_ampersand_fast_path_and_lower() {
        assert_eq!(un("plain text", false), "plain text");
        let mut b = b"AbC-\xc3\x89".to_vec();
        lower(&mut b);
        assert_eq!(b, b"abc-\xc3\x89");
    }
}
