//! JSON decoders for MCP `tools/list` and `tools/call` responses.

use noruma_tool::schema::Schema;
use serde::Deserialize;
use serde_json::value::RawValue;

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct RemoteTool {
    pub(crate) name: String,
    pub(crate) description: String,
    #[serde(rename = "inputSchema")]
    pub(crate) input_schema: Option<Schema>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct ToolListResult {
    pub(crate) tools: Vec<RemoteTool>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Block {
    pub(crate) text: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct CallResult {
    pub(crate) content: Vec<Block>,
    #[serde(rename = "isError")]
    pub(crate) is_error: bool,
}

pub(crate) fn tool_list(raw: Option<&RawValue>) -> Result<ToolListResult, serde_json::Error> {
    let Some(raw) = raw else {
        return Ok(ToolListResult::default());
    };
    serde_json::from_str::<Option<ToolListResult>>(raw.get()).map(Option::unwrap_or_default)
}

pub(crate) fn call_result(raw: Option<&RawValue>) -> Result<CallResult, serde_json::Error> {
    let Some(raw) = raw else {
        return Ok(CallResult::default());
    };
    serde_json::from_str::<Option<CallResult>>(raw.get()).map(Option::unwrap_or_default)
}
