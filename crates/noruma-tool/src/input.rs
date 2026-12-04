//! JSON decoding helpers for tool inputs.

use serde::de::DeserializeOwned;
use serde_json::value::RawValue;

use crate::error::{Result, ToolError};

/// Decodes a tool's raw JSON input into `T`.
pub fn decode<T: DeserializeOwned>(input: &RawValue) -> Result<T> {
    serde_json::from_str(input.get()).map_err(ToolError::Json)
}

/// Decodes what parses from `input`, falling back to `T::default()` on error.
pub fn decode_lenient<T: DeserializeOwned + Default>(input: &RawValue) -> T {
    serde_json::from_str(input.get()).unwrap_or_default()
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
        assert_eq!(
            decode_lenient::<In>(&raw(r#"{"s":"ok"}"#)),
            In {
                n: 0,
                s: "ok".into()
            }
        );
    }
}
