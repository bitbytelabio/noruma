//! JSON decoding helpers for tool inputs.

use noruma_llm::context::{Error, errorf};
use serde::de::DeserializeOwned;
use serde_json::value::RawValue;

/// Decodes a tool's raw JSON input into `T`.
pub(crate) fn decode<T: DeserializeOwned>(input: &RawValue) -> Result<T, Error> {
    serde_json::from_str(input.get()).map_err(|e| errorf(e.to_string()))
}

/// Decodes what parses from `input`, falling back to `T::default()` on error.
pub(crate) fn decode_lenient<T: DeserializeOwned + Default>(input: &RawValue) -> T {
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
        assert!(
            !decode::<In>(&raw(r#"{"n":"x"}"#))
                .unwrap_err()
                .to_string()
                .is_empty()
        );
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
