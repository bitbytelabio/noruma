//! Port of `doctype.go`.

use super::node::{Attribute, Node, NodeType};
use super::parse::{WHITESPACE, trim_left_whitespace};

fn to_lower(s: &[u8]) -> Vec<u8> {
    let mut out = String::with_capacity(s.len());
    for c in String::from_utf8_lossy(s).chars() {
        if c == 'İ' {
            out.push('i');
        } else {
            out.extend(c.to_lowercase());
        }
    }
    out.into_bytes()
}

fn equal_fold(a: &[u8], b: &str) -> bool {
    String::from_utf8_lossy(a).eq_ignore_ascii_case(b)
}

/// Go `parseDoctype`: parses a doctype token's data into a doctype node whose data is the name
/// and whose `public` and `system` attributes hold the identifiers present, and reports whether
/// the document is in quirks mode.
pub(super) fn parse_doctype(s: &[u8]) -> (Node, bool) {
    let mut n = Node::new(NodeType::Doctype);
    let mut quirks = false;

    // Find the name.
    let space = s
        .iter()
        .position(|c| WHITESPACE.contains(c))
        .unwrap_or(s.len());
    let name = &s[..space];
    // The comparison to "html" is case-sensitive.
    if name != b"html" {
        quirks = true;
    }
    n.data = to_lower(name);
    let mut s = trim_left_whitespace(&s[space..]);

    if s.len() < 6 {
        // It can't start with "PUBLIC" or "SYSTEM". Ignore the rest of the string.
        let quirks = quirks || !s.is_empty();
        return (n, quirks);
    }

    let mut key = to_lower(&s[..6]);
    s = &s[6..];
    while key == b"public" || key == b"system" {
        s = trim_left_whitespace(s);
        if s.is_empty() {
            break;
        }
        let quote = s[0];
        if quote != b'"' && quote != b'\'' {
            break;
        }
        s = &s[1..];
        let id;
        match s.iter().position(|&c| c == quote) {
            None => {
                id = s;
                s = b"";
            }
            Some(q) => {
                id = &s[..q];
                s = &s[q + 1..];
            }
        }
        n.attr.push(Attribute {
            namespace: Vec::new(),
            key: key.clone(),
            val: id.to_vec(),
        });
        key = if key == b"public" {
            b"system".to_vec()
        } else {
            Vec::new()
        };
    }

    if !key.is_empty() || !s.is_empty() {
        quirks = true;
    } else if let Some(first) = n.attr.first() {
        if first.key == b"public" {
            let public = to_lower(&first.val);
            match public.as_slice() {
                b"-//w3o//dtd w3 html strict 3.0//en//"
                | b"-/w3d/dtd html 4.0 transitional/en"
                | b"html" => quirks = true,
                _ => {
                    if QUIRKY_IDS.iter().any(|q| public.starts_with(q)) {
                        quirks = true;
                    }
                }
            }
            // The following two public IDs only cause quirks mode if there is no system ID.
            if n.attr.len() == 1
                && (public.starts_with(b"-//w3c//dtd html 4.01 frameset//")
                    || public.starts_with(b"-//w3c//dtd html 4.01 transitional//"))
            {
                quirks = true;
            }
        }
        if let Some(last_attr) = n.attr.last()
            && last_attr.key == b"system"
            && equal_fold(
                &last_attr.val,
                "http://www.ibm.com/data/dtd/v11/ibmxhtml1-transitional.dtd",
            )
        {
            quirks = true;
        }
    }

    (n, quirks)
}

/// Go `quirkyIDs`: the lower-case public doctype identifiers that put a document in quirks mode.
const QUIRKY_IDS: &[&[u8]] = &[
    b"+//silmaril//dtd html pro v0r11 19970101//",
    b"-//advasoft ltd//dtd html 3.0 aswedit + extensions//",
    b"-//as//dtd html 3.0 aswedit + extensions//",
    b"-//ietf//dtd html 2.0 level 1//",
    b"-//ietf//dtd html 2.0 level 2//",
    b"-//ietf//dtd html 2.0 strict level 1//",
    b"-//ietf//dtd html 2.0 strict level 2//",
    b"-//ietf//dtd html 2.0 strict//",
    b"-//ietf//dtd html 2.0//",
    b"-//ietf//dtd html 2.1e//",
    b"-//ietf//dtd html 3.0//",
    b"-//ietf//dtd html 3.2 final//",
    b"-//ietf//dtd html 3.2//",
    b"-//ietf//dtd html 3//",
    b"-//ietf//dtd html level 0//",
    b"-//ietf//dtd html level 1//",
    b"-//ietf//dtd html level 2//",
    b"-//ietf//dtd html level 3//",
    b"-//ietf//dtd html strict level 0//",
    b"-//ietf//dtd html strict level 1//",
    b"-//ietf//dtd html strict level 2//",
    b"-//ietf//dtd html strict level 3//",
    b"-//ietf//dtd html strict//",
    b"-//ietf//dtd html//",
    b"-//metrius//dtd metrius presentational//",
    b"-//microsoft//dtd internet explorer 2.0 html strict//",
    b"-//microsoft//dtd internet explorer 2.0 html//",
    b"-//microsoft//dtd internet explorer 2.0 tables//",
    b"-//microsoft//dtd internet explorer 3.0 html strict//",
    b"-//microsoft//dtd internet explorer 3.0 html//",
    b"-//microsoft//dtd internet explorer 3.0 tables//",
    b"-//netscape comm. corp.//dtd html//",
    b"-//netscape comm. corp.//dtd strict html//",
    b"-//o'reilly and associates//dtd html 2.0//",
    b"-//o'reilly and associates//dtd html extended 1.0//",
    b"-//o'reilly and associates//dtd html extended relaxed 1.0//",
    b"-//softquad software//dtd hotmetal pro 6.0::19990601::extensions to html 4.0//",
    b"-//softquad//dtd hotmetal pro 4.0::19971010::extensions to html 4.0//",
    b"-//spyglass//dtd html 2.0 extended//",
    b"-//sq//dtd html 2.0 hotmetal + extensions//",
    b"-//sun microsystems corp.//dtd hotjava html//",
    b"-//sun microsystems corp.//dtd hotjava strict html//",
    b"-//w3c//dtd html 3 1995-03-24//",
    b"-//w3c//dtd html 3.2 draft//",
    b"-//w3c//dtd html 3.2 final//",
    b"-//w3c//dtd html 3.2//",
    b"-//w3c//dtd html 3.2s draft//",
    b"-//w3c//dtd html 4.0 frameset//",
    b"-//w3c//dtd html 4.0 transitional//",
    b"-//w3c//dtd html experimental 19960712//",
    b"-//w3c//dtd html experimental 970421//",
    b"-//w3c//dtd w3 html//",
    b"-//w3o//dtd w3 html 3.0//",
    b"-//webtechs//dtd mozilla html 2.0//",
    b"-//webtechs//dtd mozilla html//",
];
