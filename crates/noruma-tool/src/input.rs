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
