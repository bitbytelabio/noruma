//! What `shell_send` types into a terminal.

use serde::Deserialize;

/// The fields of a `shell_send` input that reach the terminal. The tool writes [`Self::to_bytes`],
/// and every check of the call reads [`Self::to_typed_text`], which is made from the same bytes: a
/// check cannot miss a field the tool sends.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct ShellInput {
    pub text: String,
    /// Press Enter after `text`.
    pub submit: bool,
    /// Key names, see [`key_to_bytes`].
    pub keys: Vec<String>,
    /// Single bytes in hex, with or without `0x`; an item that is none is left out.
    pub hex: Vec<String>,
    /// Sent as one bracketed paste.
    pub paste: String,
}

/// A name in [`ShellInput::keys`] that is no key.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unknown key: {0}")]
pub struct UnknownKey(pub String);

impl ShellInput {
    /// The bytes for the terminal, in the order they are sent.
    pub fn to_bytes(&self) -> Result<Vec<u8>, UnknownKey> {
        let mut out = self.text.clone().into_bytes();
        if self.submit {
            out.push(b'\r');
        }
        for key in &self.keys {
            out.extend_from_slice(key_to_bytes(key).ok_or_else(|| UnknownKey(key.clone()))?);
        }
        out.extend(self.hex.iter().filter_map(|h| hex_to_byte(h)));
        if !self.paste.is_empty() {
            out.extend_from_slice(b"\x1b[200~");
            out.extend_from_slice(self.paste.as_bytes());
            out.extend_from_slice(b"\x1b[201~");
        }
        Ok(out)
    }

    /// The text a shell reads from [`Self::to_bytes`]: Enter and the keys that end or drop the line
    /// are newlines, backspace takes a character of the line back, escape sequences and other
    /// control characters are gone. Empty when the tool would send nothing.
    ///
    /// One call only, and no cursor movement, history or completion: like any reading of shell
    /// text this finds what a command says openly, not what it was made to hide.
    pub fn to_typed_text(&self) -> String {
        let bytes = self.to_bytes().unwrap_or_default();
        let text = String::from_utf8_lossy(&bytes);
        let mut out = String::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '\x1b' => {
                    if chars.next_if_eq(&'[').is_some() {
                        // Parameters up to the final byte: arrows, paste marks, …
                        while chars.next().is_some_and(|c| !matches!(c, '@'..='~')) {}
                    }
                }
                // What was entered already ran.
                '\x08' | '\x7f' if out.ends_with('\n') => {}
                '\x08' | '\x7f' => {
                    out.pop();
                }
                // Enter; ctrl+c, ctrl+d, ctrl+u, ctrl+z, ctrl+\.
                '\r' | '\x03' | '\x04' | '\x15' | '\x1a' | '\x1c' => out.push('\n'),
                '\n' | '\t' => out.push(c),
                c if c.is_ascii_control() => {}
                c => out.push(c),
            }
        }
        out
    }
}

/// The bytes a terminal sends for a named key: `enter`, `tab`, `esc`, `up`, `ctrl+c`, …
pub fn key_to_bytes(k: &str) -> Option<&'static [u8]> {
    let k = k.trim().to_lowercase();
    let named: Option<&'static [u8]> = match k.as_str() {
        "enter" | "return" => Some(b"\r"),
        "tab" => Some(b"\t"),
        "esc" | "escape" => Some(b"\x1b"),
        "backspace" => Some(b"\x7f"),
        "space" => Some(b" "),
        "up" => Some(b"\x1b[A"),
        "down" => Some(b"\x1b[B"),
        "right" => Some(b"\x1b[C"),
        "left" => Some(b"\x1b[D"),
        "home" => Some(b"\x1b[H"),
        "end" => Some(b"\x1b[F"),
        "pageup" => Some(b"\x1b[5~"),
        "pagedown" => Some(b"\x1b[6~"),
        "delete" => Some(b"\x1b[3~"),
        "insert" => Some(b"\x1b[2~"),
        _ => None,
    };
    if named.is_some() {
        return named;
    }
    let b = k.as_bytes();
    if k.starts_with("ctrl+") && b.len() == 6 {
        let c = b[5];
        return match c {
            b'a'..=b'z' => {
                let i = usize::from(c - b'a');
                Some(&CTRL_BYTES[i..=i])
            }
            b'[' => Some(b"\x1b"),
            b'\\' => Some(b"\x1c"),
            _ => None,
        };
    }
    None
}

const CTRL_BYTES: [u8; 26] = [
    0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10,
    0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a,
];

fn hex_to_byte(h: &str) -> Option<u8> {
    let lower = h.trim().to_lowercase();
    u8::from_str_radix(lower.strip_prefix("0x").unwrap_or(&lower), 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(json: &str) -> ShellInput {
        serde_json::from_str(json).expect("a valid shell_send input")
    }

    #[test]
    fn keys_and_hex() {
        for (k, want) in [
            ("ctrl+c", &b"\x03"[..]),
            ("ctrl+d", b"\x04"),
            ("enter", b"\r"),
            ("tab", b"\t"),
            ("esc", b"\x1b"),
            ("up", b"\x1b[A"),
            ("backspace", b"\x7f"),
            (" CTRL+[ ", b"\x1b"),
        ] {
            assert_eq!(key_to_bytes(k), Some(want), "{k}");
        }
        assert_eq!(key_to_bytes("bogus"), None);
        assert_eq!(
            input(r#"{"hex":["0x1b","5b"," 0X41 ","zz",""]}"#).to_bytes(),
            Ok(b"\x1b[A".to_vec())
        );
    }

    #[test]
    fn bytes_are_sent_in_field_order() {
        let i = input(
            r#"{"paste":"p","hex":["68"],"keys":["tab"],"submit":true,"text":"t","session_id":"s"}"#,
        );
        assert_eq!(i.to_bytes(), Ok(b"t\r\th\x1b[200~p\x1b[201~".to_vec()));
        assert_eq!(
            input(r#"{"text":"t","keys":["bogus"]}"#).to_bytes(),
            Err(UnknownKey("bogus".to_owned()))
        );
    }

    #[test]
    fn typed_is_what_the_shell_reads() {
        for (json, want) in [
            (r#"{"text":"id","submit":true}"#, "id\n"),
            (r#"{"text":"id","keys":["enter"]}"#, "id\n"),
            // One line out of three fields.
            (
                r#"{"text":"curl http://a.exa","hex":["6d","70"],"paste":"le/x\n"}"#,
                "curl http://a.example/x\n",
            ),
            // Keys that change nothing at the end of a line do not split it.
            (
                r#"{"text":"curl http://a","keys":["end","right","ctrl+e"],"paste":".example"}"#,
                "curl http://a.example",
            ),
            (
                r#"{"text":"curl http://ax","keys":["backspace"],"paste":".example"}"#,
                "curl http://a.example",
            ),
            (
                r#"{"text":"half","keys":["ctrl+c"],"paste":"ls"}"#,
                "half\nls",
            ),
            // Enter ran the line; what comes after cannot take it back.
            (
                r#"{"text":"rm x","submit":true,"keys":["backspace","backspace"],"paste":"y"}"#,
                "rm x\ny",
            ),
            (r#"{"text":"a\tb\nc"}"#, "a\tb\nc"),
            // Nothing is sent, so nothing is typed.
            (r#"{"text":"ls","keys":["bogus"]}"#, ""),
            (r#"{"keys":["up"]}"#, ""),
        ] {
            assert_eq!(input(json).to_typed_text(), want, "{json}");
        }
    }
}
