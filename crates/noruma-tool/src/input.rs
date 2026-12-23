//! JSON decoding helpers for tool inputs.

use serde::de::DeserializeOwned;
use serde_json::value::RawValue;

use crate::error::{Result, ToolError};

/// Decodes a tool's raw JSON input into `T`. An integer may be written as `5.0`: JSON Schema, and
/// so [`crate::schema::validate_input`], counts that as an integer.
pub fn decode<T: DeserializeOwned>(input: &RawValue) -> Result<T> {
    serde_json::from_str(input.get())
        .or_else(|e| decode_integral_floats(input).ok_or(e))
        .map_err(ToolError::Json)
}

/// Decodes what parses from `input` (as [`decode`] does), falling back to `T::default()` on error.
pub fn decode_lenient<T: DeserializeOwned + Default>(input: &RawValue) -> T {
    decode(input).unwrap_or_default()
}

/// Decodes `input` with its integral floats written as integers, by the same strict rules: a
/// repeated key stays an error, or a check that reads the input before the tool could be shown
/// another value than the tool runs.
fn decode_integral_floats<T: DeserializeOwned>(input: &RawValue) -> Option<T> {
    serde_json::from_str(&integral_floats_to_integers(input.get())).ok()
}

/// `json` with every number that is a whole float (`5.0`, `1e3`) written as an integer.
fn integral_floats_to_integers(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    let mut rest = json;
    while let Some(at) = rest.find(|c: char| c == '"' || c == '-' || c.is_ascii_digit()) {
        let (before, from) = rest.split_at(at);
        out.push_str(before);
        let len = if from.starts_with('"') {
            string_len(from)
        } else {
            from.find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
                .unwrap_or(from.len())
        };
        let (token, after) = from.split_at(len);
        match whole_float(token) {
            Some(n) => out.push_str(&n.to_string()),
            None => out.push_str(token),
        }
        rest = after;
    }
    out.push_str(rest);
    out
}

/// Length of the JSON string literal `s` starts with, its quotes included.
fn string_len(s: &str) -> usize {
    let mut escaped = false;
    for (i, b) in s.bytes().enumerate().skip(1) {
        match b {
            _ if escaped => escaped = false,
            b'\\' => escaped = true,
            b'"' => return i + 1,
            _ => {}
        }
    }
    s.len()
}

/// The integer `token` stands for when it is a float without a fraction. Beyond 2^53 a float no
/// longer names one integer.
fn whole_float(token: &str) -> Option<i64> {
    if token.starts_with('"') || !token.contains(['.', 'e', 'E']) {
        return None;
    }
    let f: f64 = token.parse().ok()?;
    (f.fract() == 0.0 && f.abs() <= 9_007_199_254_740_992.0).then_some(f as i64)
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

    #[derive(Deserialize, Default, Debug, PartialEq)]
    #[serde(default)]
    struct In {
        n: i64,
        s: String,
    }

    fn raw(s: &str) -> Box<RawValue> {
        RawValue::from_string(s.to_owned()).unwrap()
    }

    #[test]
    fn input_decode() {
        assert_eq!(
            decode::<In>(&raw(r#"{"n":2}"#)).unwrap(),
            In {
                n: 2,
                s: String::new()
            }
        );
        assert!(matches!(
            decode::<In>(&raw(r#"{"n":"x"}"#)),
            Err(ToolError::Json(_))
        ));
        assert_eq!(
            decode_lenient::<In>(&raw(r#"{"n":"x","s":"kept?"}"#)),
            In::default()
        );
        let schema =
            crate::schema::map([("properties", serde_json::json!({"n": {"type": "integer"}}))]);
        let float = r#"{"n":30.0,"s":"ok"}"#;
        crate::schema::validate_input(Some(&schema), float).expect("30.0 is an integer");
        let want = In {
            n: 30,
            s: "ok".into(),
        };
        assert_eq!(decode::<In>(&raw(float)).unwrap(), want);
        assert_eq!(decode_lenient::<In>(&raw(float)), want);
        assert!(decode::<In>(&raw(r#"{"n":1.5}"#)).is_err());
        // Only numbers change, and what a strict reader refuses stays refused.
        let quoted = r#"{"n":-3e2,"s":"5.0 \"6.0\\"}"#;
        let got = decode::<In>(&raw(quoted)).unwrap();
        assert_eq!((got.n, got.s.as_str()), (-300, r#"5.0 "6.0\"#));
        for repeated in [r#"{"s":"a","s":"b"}"#, r#"{"n":5.0,"s":"a","s":"b"}"#] {
            assert!(decode::<In>(&raw(repeated)).is_err(), "{repeated}");
        }
        assert_eq!(
            decode_lenient::<In>(&raw(r#"{"s":"ok"}"#)),
            In {
                n: 0,
                s: "ok".into()
            }
        );
    }
}
