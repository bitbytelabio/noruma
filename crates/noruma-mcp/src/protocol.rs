//! Normative Model Context Protocol (MCP 2.0 / `2026-07-28`) wire types, constants, error codes,
//! capability structures, and decoders, with tolerant decoding for legacy MCP 1.x servers.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::fmt::{self, Write as _};

use noruma_llm::types::{ContentBlock as LlmContentBlock, RawJson};
use noruma_tool::helpers::capture;
use noruma_tool::schema::Schema;
use noruma_tool::tool::{ToolContext, ToolResult};
use serde::de::{self, DeserializeOwned};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::base64;
use crate::error::{McpError, Result};

/// Latest MCP 2.0 stateless protocol version (`2026-07-28`).
pub const PROTOCOL_VERSION_2_0: &str = "2026-07-28";
/// Legacy MCP 1.x anniversary revision (`2025-11-25`).
pub const PROTOCOL_VERSION_2025_11_25: &str = "2025-11-25";
/// Legacy MCP 1.x revision (`2025-06-18`).
pub const PROTOCOL_VERSION_2025_06_18: &str = "2025-06-18";
/// Legacy MCP 1.x revision (`2025-03-26`).
pub const PROTOCOL_VERSION_2025_03_26: &str = "2025-03-26";
/// Initial MCP 1.0 launch revision (`2024-11-05`).
pub const PROTOCOL_VERSION_2024_11_05: &str = "2024-11-05";

/// All MCP protocol versions supported by this client, newest first.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &[
    PROTOCOL_VERSION_2_0,
    PROTOCOL_VERSION_2025_11_25,
    PROTOCOL_VERSION_2025_06_18,
    PROTOCOL_VERSION_2025_03_26,
    PROTOCOL_VERSION_2024_11_05,
];

/// Legacy MCP 1.x versions negotiated via `initialize` + `notifications/initialized`, newest first.
pub const LEGACY_PROTOCOL_VERSIONS: &[&str] = &[
    PROTOCOL_VERSION_2025_11_25,
    PROTOCOL_VERSION_2025_06_18,
    PROTOCOL_VERSION_2025_03_26,
    PROTOCOL_VERSION_2024_11_05,
];

/// JSON-RPC version string.
pub const JSONRPC_VERSION: &str = "2.0";

/// Reserved `_meta` keys in MCP 2.0 (`2026-07-28`).
pub mod meta_key {
    pub const PROTOCOL_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
    pub const CLIENT_INFO: &str = "io.modelcontextprotocol/clientInfo";
    pub const CLIENT_CAPABILITIES: &str = "io.modelcontextprotocol/clientCapabilities";
    pub const SERVER_INFO: &str = "io.modelcontextprotocol/serverInfo";
    pub const SUBSCRIPTION_ID: &str = "io.modelcontextprotocol/subscriptionId";
    pub const LOG_LEVEL: &str = "io.modelcontextprotocol/logLevel";
    pub const PROGRESS_TOKEN: &str = "progressToken";
}

/// Official MCP 2.0 extension identifiers.
pub mod extension {
    pub const TASKS: &str = "io.modelcontextprotocol/tasks";
}

/// Canonical Streamable HTTP header names.
pub mod header {
    pub const PROTOCOL_VERSION: &str = "MCP-Protocol-Version";
    pub const METHOD: &str = "Mcp-Method";
    pub const NAME: &str = "Mcp-Name";
    pub const PARAM_PREFIX: &str = "Mcp-Param-";
    pub const LEGACY_SESSION_ID: &str = "Mcp-Session-Id";
}

/// JSON-RPC 2.0 and MCP `2026-07-28` protocol error codes.
pub mod error_code {
    pub const PARSE_ERROR: i64 = -32700;
    pub const INVALID_REQUEST: i64 = -32600;
    pub const METHOD_NOT_FOUND: i64 = -32601;
    pub const INVALID_PARAMS: i64 = -32602;
    pub const INTERNAL_ERROR: i64 = -32603;

    /// HTTP header/body mismatch (`400 Bad Request`).
    pub const HEADER_MISMATCH: i64 = -32020;
    /// Request requires a client capability absent from `_meta["io.modelcontextprotocol/clientCapabilities"]`.
    pub const MISSING_REQUIRED_CLIENT_CAPABILITY: i64 = -32021;
    /// Requested protocol version is unsupported by the server (`400 Bad Request`).
    pub const UNSUPPORTED_PROTOCOL_VERSION: i64 = -32022;
}

/// Polymorphic `Result.resultType` discriminator values.
pub mod result_type {
    pub const COMPLETE: &str = "complete";
    pub const INPUT_REQUIRED: &str = "input_required";
    pub const TASK: &str = "task";
}

/// Arbitrary `_meta` JSON object attached to requests, results, and notifications.
pub type MetaObject = Map<String, Value>;

// ---------------------------------------------------------------- JSON-RPC identifiers & errors

/// JSON-RPC 2.0 request identifier (`string | number`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RequestId {
    Int(i64),
    Str(String),
}

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RequestId::Int(n) => write!(f, "{n}"),
            RequestId::Str(s) => f.write_str(s),
        }
    }
}

impl From<i64> for RequestId {
    fn from(v: i64) -> Self {
        RequestId::Int(v)
    }
}

impl From<String> for RequestId {
    fn from(v: String) -> Self {
        RequestId::Str(v)
    }
}

impl From<&str> for RequestId {
    fn from(v: &str) -> Self {
        RequestId::Str(v.to_owned())
    }
}

/// Token correlating `notifications/progress` with an in-flight request.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ProgressToken {
    Int(i64),
    Str(String),
}

impl fmt::Display for ProgressToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProgressToken::Int(n) => write!(f, "{n}"),
            ProgressToken::Str(s) => f.write_str(s),
        }
    }
}

impl From<i64> for ProgressToken {
    fn from(v: i64) -> Self {
        ProgressToken::Int(v)
    }
}

impl From<String> for ProgressToken {
    fn from(v: String) -> Self {
        ProgressToken::Str(v)
    }
}

/// Structured payload attached to `-32022` (`UNSUPPORTED_PROTOCOL_VERSION`) errors.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UnsupportedProtocolVersionData {
    pub supported: Vec<String>,
    pub requested: String,
}

/// Structured payload attached to `-32021` (`MISSING_REQUIRED_CLIENT_CAPABILITY`) errors.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct MissingClientCapabilityData {
    pub required_capabilities: Value,
}

/// JSON-RPC error object returned by an MCP server.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error("mcp rpc error {code}: {message}")]
#[serde(default)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl RpcError {
    /// Returns `true` for `-32020` (`HEADER_MISMATCH`).
    pub fn is_header_mismatch(&self) -> bool {
        self.code == error_code::HEADER_MISMATCH
    }

    /// Returns `true` for `-32021` (`MISSING_REQUIRED_CLIENT_CAPABILITY`).
    pub fn is_missing_capability(&self) -> bool {
        self.code == error_code::MISSING_REQUIRED_CLIENT_CAPABILITY
    }

    /// Returns `true` for `-32022` (`UNSUPPORTED_PROTOCOL_VERSION`).
    pub fn is_unsupported_protocol_version(&self) -> bool {
        self.code == error_code::UNSUPPORTED_PROTOCOL_VERSION
    }

    /// Parses `-32022` `error.data` (`{ supported, requested }`).
    pub fn unsupported_version_info(&self) -> Option<UnsupportedProtocolVersionData> {
        if !self.is_unsupported_protocol_version() {
            return None;
        }
        let data = self.data.as_ref()?;
        serde_json::from_value(data.clone()).ok()
    }

    /// Parses `-32021` `error.data` (`{ requiredCapabilities }`).
    pub fn missing_capability_info(&self) -> Option<MissingClientCapabilityData> {
        if !self.is_missing_capability() {
            return None;
        }
        let data = self.data.as_ref()?;
        serde_json::from_value(data.clone()).ok()
    }
}

// ---------------------------------------------------------------- Protocol mode & caching

/// Protocol negotiation strategy configured on [`crate::mcp::ClientConfig`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ProtocolMode {
    /// Probe MCP 2.0 (`2026-07-28`) via `server/discover` and fall back to legacy 1.x if unsupported.
    #[default]
    Auto,
    /// Strictly speak MCP 2.0 (`2026-07-28`) stateless protocol without legacy fallback.
    Stateless2026,
    /// Force legacy 1.x `initialize` + `notifications/initialized` with the specified version string.
    Legacy(String),
}

/// Active protocol negotiated between client and server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NegotiatedProtocol {
    /// Stateless MCP 2.0 (`2026-07-28` or newer compatible stateless version).
    Stateless2026(String),
    /// Legacy stateful MCP 1.x (`2025-11-25`, `2025-06-18`, `2025-03-26`, `2024-11-05`).
    Legacy1x(String),
}

impl NegotiatedProtocol {
    /// Active protocol version string.
    pub fn version(&self) -> &str {
        match self {
            NegotiatedProtocol::Stateless2026(v) | NegotiatedProtocol::Legacy1x(v) => v,
        }
    }

    /// Whether the connection uses MCP 2.0 stateless per-request `_meta` and mirror headers.
    pub fn is_stateless_v2(&self) -> bool {
        matches!(self, NegotiatedProtocol::Stateless2026(_))
    }
}

/// Picks the highest version supported by both the client and `server_supported`.
pub fn select_protocol_version<'a>(
    client_supported: &'a [&'a str],
    server_supported: &[String],
) -> Option<&'a str> {
    client_supported
        .iter()
        .copied()
        .find(|v| server_supported.iter().any(|s| s == v))
}

/// Whether `version` uses the MCP 2.0 stateless protocol (`>= "2026-07-28"`).
pub fn is_stateless_v2_version(version: &str) -> bool {
    version >= PROTOCOL_VERSION_2_0
}

/// Whether a legacy 1.x version requires the `MCP-Protocol-Version` HTTP header (`>= "2025-06-18"`).
pub fn legacy_uses_protocol_header(version: &str) -> bool {
    version >= PROTOCOL_VERSION_2025_06_18
}

/// Scope controlling whether cached responses may be shared across authorization contexts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheScope {
    Public,
    #[default]
    Private,
}

fn default_complete() -> String {
    result_type::COMPLETE.to_owned()
}

// ---------------------------------------------------------------- Shared metadata & capabilities

/// Icon asset attached to implementations, tools, resources, and prompts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Icon {
    pub src: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sizes: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub theme: Option<String>,
}

/// Client or server identity metadata (`Implementation`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Implementation {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub website_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub icons: Option<Vec<Icon>>,
}

/// Content/resource audience & freshness annotations.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Annotations {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audience: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub priority: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_modified: Option<String>,
}

/// Client elicitation capability advertisement.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ElicitationCapabilities {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub form: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<Value>,
}

impl ElicitationCapabilities {
    /// Advertises both form and URL elicitation modes.
    pub fn both() -> Self {
        Self {
            form: Some(json!({})),
            url: Some(json!({})),
        }
    }

    /// Advertises form-mode elicitation only.
    pub fn form_only() -> Self {
        Self {
            form: Some(json!({})),
            url: None,
        }
    }

    /// Advertises URL-mode elicitation only.
    pub fn url_only() -> Self {
        Self {
            form: None,
            url: Some(json!({})),
        }
    }

    /// Whether neither mode is advertised.
    pub fn is_empty(&self) -> bool {
        self.form.is_none() && self.url.is_none()
    }
}

/// Client capabilities serialized into `_meta["io.modelcontextprotocol/clientCapabilities"]` (v2)
/// or `initialize.params.capabilities` (v1).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClientCapabilities {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub experimental: Option<BTreeMap<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roots: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elicitation: Option<ElicitationCapabilities>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extensions: Option<BTreeMap<String, Value>>,
}

/// Server tools capability flags.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ToolsCapability {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub list_changed: Option<bool>,
}

/// Server prompts capability flags.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PromptsCapability {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub list_changed: Option<bool>,
}

/// Server resources capability flags.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ResourcesCapability {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subscribe: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub list_changed: Option<bool>,
}

/// Capabilities advertised by an MCP server in `server/discover` (or legacy `initialize`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerCapabilities {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub experimental: Option<BTreeMap<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logging: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completions: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompts: Option<PromptsCapability>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resources: Option<ResourcesCapability>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<ToolsCapability>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extensions: Option<BTreeMap<String, Value>>,
}

impl ServerCapabilities {
    /// Returns `true` if the server advertises the `io.modelcontextprotocol/tasks` extension.
    pub fn supports_tasks(&self) -> bool {
        self.extensions
            .as_ref()
            .is_some_and(|m| m.contains_key(extension::TASKS))
    }
}

/// Response to `server/discover` (MCP 2.0).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct DiscoverResult {
    #[serde(default = "default_complete")]
    pub result_type: String,
    pub supported_versions: Vec<String>,
    pub capabilities: ServerCapabilities,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    pub ttl_ms: u64,
    pub cache_scope: CacheScope,
    /// Resolved server identity (populated from `_meta["io.modelcontextprotocol/serverInfo"]`,
    /// falling back to a top-level `serverInfo` field if present).
    #[serde(rename = "serverInfo", skip_serializing_if = "Option::is_none")]
    pub server_info: Option<Implementation>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

impl DiscoverResult {
    /// Extracts `serverInfo` from `_meta["io.modelcontextprotocol/serverInfo"]` into
    /// `self.server_info` if present.
    pub(crate) fn hydrate_server_info(&mut self) {
        if let Some(info) = self
            .meta
            .as_ref()
            .and_then(|m| m.get(meta_key::SERVER_INFO))
            .and_then(|v| serde_json::from_value::<Implementation>(v.clone()).ok())
        {
            self.server_info = Some(info);
        }
    }
}

/// Response to legacy MCP 1.x `initialize`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LegacyInitializeResult {
    pub protocol_version: String,
    pub capabilities: ServerCapabilities,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_info: Option<Implementation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
}

// ---------------------------------------------------------------- Tools

/// Tool task execution support policy (`Tool.execution.taskSupport`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskSupport {
    #[default]
    Forbidden,
    Optional,
    Required,
}

/// Tool execution metadata (`Tool.execution`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ToolExecution {
    #[serde(default)]
    pub task_support: TaskSupport,
}

/// Behavioral hints on a tool (`Tool.annotations`).
///
/// Per MCP `2026-07-28`, clients MUST treat annotations from untrusted servers with caution.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ToolAnnotations {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_only_hint: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub destructive_hint: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idempotent_hint: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub open_world_hint: Option<bool>,
}

/// MCP tool definition returned by `tools/list`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ToolDef {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_schema: Option<Schema>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_schema: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotations: Option<ToolAnnotations>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution: Option<ToolExecution>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub icons: Option<Vec<Icon>>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

impl ToolDef {
    /// Extracts validated `x-mcp-header` mappings (`property_name -> HeaderToken`) from
    /// `input_schema.properties`.
    ///
    /// Only primitive property types (`string`, `integer`, `boolean`) are projected. Header tokens
    /// must match RFC 9110 `1*tchar` and be case-insensitively unique across the tool.
    pub fn header_param_mappings(&self) -> Result<BTreeMap<String, String>> {
        let mut out = BTreeMap::new();
        let Some(schema) = &self.input_schema else {
            return Ok(out);
        };
        let Some(Value::Object(props)) = schema.get("properties") else {
            return Ok(out);
        };
        let mut seen_lower = HashSet::new();
        for (prop_name, prop_val) in props {
            let Value::Object(prop_obj) = prop_val else {
                continue;
            };
            let Some(hdr_val) = prop_obj.get("x-mcp-header") else {
                continue;
            };
            let Some(hdr_token) = hdr_val.as_str() else {
                return Err(McpError::Protocol(format!(
                    "mcp: tool {:?} property {:?} has non-string x-mcp-header",
                    self.name, prop_name
                )));
            };
            if !is_valid_header_token(hdr_token) {
                return Err(McpError::Protocol(format!(
                    "mcp: tool {:?} property {:?} has invalid x-mcp-header token {:?}",
                    self.name, prop_name, hdr_token
                )));
            }
            if !is_primitive_header_schema(prop_obj) {
                continue;
            }
            let lower = hdr_token.to_ascii_lowercase();
            if !seen_lower.insert(lower) {
                return Err(McpError::Protocol(format!(
                    "mcp: tool {:?} has duplicate x-mcp-header token {:?}",
                    self.name, hdr_token
                )));
            }
            out.insert(prop_name.clone(), hdr_token.to_owned());
        }
        Ok(out)
    }
}

/// Projects matching `arguments` fields into `(HeaderToken, StringValue)` pairs for
/// `Mcp-Param-{HeaderToken}` HTTP headers.
pub fn project_header_params(
    mappings: &BTreeMap<String, String>,
    arguments: &Value,
) -> Result<Vec<(String, String)>> {
    if mappings.is_empty() {
        return Ok(Vec::new());
    }
    let Some(obj) = arguments.as_object() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for (prop, token) in mappings {
        let Some(val) = obj.get(prop) else {
            continue;
        };
        let projected = match val {
            Value::Null => continue,
            Value::String(s) => s.clone(),
            Value::Bool(b) => b.to_string(),
            Value::Number(n) if n.is_i64() || n.is_u64() => n.to_string(),
            Value::Number(n)
                if n.as_f64()
                    .is_some_and(|f| f.fract() == 0.0 && f.is_finite()) =>
            {
                n.to_string()
            }
            _ => continue,
        };
        out.push((token.clone(), encode_header_value(&projected).into_owned()));
    }
    Ok(out)
}

/// RFC 9110 Section 5.1 `1*tchar` validation.
pub fn is_valid_header_token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}

/// Validates that a string is safe as an HTTP field-value (no CR, LF, NUL, or control bytes
/// other than HTAB).
pub fn is_valid_header_value(s: &str) -> bool {
    s.bytes().all(|b| b == b'\t' || (0x20..=0x7E).contains(&b))
}

/// `value` as `Mcp-Name` and `Mcp-Param-*` carry it: as is when it is plain ASCII, else (or when
/// it would read as an encoded one, or lose surrounding blanks) as `=?base64?...?=`.
pub(crate) fn encode_header_value(value: &str) -> Cow<'_, str> {
    let blank = |c| matches!(c, ' ' | '\t');
    if is_valid_header_value(value)
        && !value.starts_with(blank)
        && !value.ends_with(blank)
        && !(value.starts_with("=?base64?") && value.ends_with("?="))
    {
        return Cow::Borrowed(value);
    }
    Cow::Owned(format!("=?base64?{}?=", base64::encode(value.as_bytes())))
}

fn is_primitive_header_schema(prop: &Map<String, Value>) -> bool {
    match prop.get("type") {
        Some(Value::String(t)) => matches!(t.as_str(), "string" | "integer" | "boolean"),
        Some(Value::Array(arr)) => arr.iter().any(|v| {
            v.as_str()
                .is_some_and(|t| matches!(t, "string" | "integer" | "boolean"))
        }),
        _ => false,
    }
}

/// Paginated, cacheable response to `tools/list`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ListToolsResult {
    #[serde(default = "default_complete")]
    pub result_type: String,
    pub tools: Vec<ToolDef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
    pub ttl_ms: u64,
    pub cache_scope: CacheScope,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

// ---------------------------------------------------------------- Content blocks & tool results

/// Plain text content block.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextContent {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Annotations>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Base64-encoded image content block.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ImageContent {
    pub data: String,
    pub mime_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Annotations>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Base64-encoded audio content block.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AudioContent {
    pub data: String,
    pub mime_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Annotations>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Reference link to a server resource returned inside tool/prompt content.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ResourceLink {
    pub uri: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Annotations>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub icons: Option<Vec<Icon>>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Text resource contents.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextResourceContents {
    pub uri: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    pub text: String,
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Binary (base64) resource contents.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlobResourceContents {
    pub uri: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    pub blob: String,
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Resource contents union (`TextResourceContents | BlobResourceContents`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResourceContents {
    Text(TextResourceContents),
    Blob(BlobResourceContents),
}

/// Embedded resource content block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmbeddedResource {
    pub resource: ResourceContents,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Annotations>,
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// MCP content block union (`text`, `image`, `audio`, `resource_link`, `resource`, or unknown).
#[derive(Clone, Debug, PartialEq)]
pub enum ContentBlock {
    Text(TextContent),
    Image(ImageContent),
    Audio(AudioContent),
    ResourceLink(ResourceLink),
    Resource(EmbeddedResource),
    /// Forward-compatible fallback for unrecognized block types.
    Unknown(Value),
}

impl ContentBlock {
    /// Convenience constructor for a plain text block.
    pub fn text(s: impl Into<String>) -> Self {
        ContentBlock::Text(TextContent {
            text: s.into(),
            ..Default::default()
        })
    }

    /// Convenience constructor for a base64 image block.
    pub fn image(mime_type: impl Into<String>, data: impl Into<String>) -> Self {
        ContentBlock::Image(ImageContent {
            data: data.into(),
            mime_type: mime_type.into(),
            ..Default::default()
        })
    }
}

impl Serialize for ContentBlock {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        let v = match self {
            ContentBlock::Text(c) => {
                let mut m = to_object(c).map_err(serde::ser::Error::custom)?;
                m.insert("type".into(), Value::String("text".into()));
                Value::Object(m)
            }
            ContentBlock::Image(c) => {
                let mut m = to_object(c).map_err(serde::ser::Error::custom)?;
                m.insert("type".into(), Value::String("image".into()));
                Value::Object(m)
            }
            ContentBlock::Audio(c) => {
                let mut m = to_object(c).map_err(serde::ser::Error::custom)?;
                m.insert("type".into(), Value::String("audio".into()));
                Value::Object(m)
            }
            ContentBlock::ResourceLink(c) => {
                let mut m = to_object(c).map_err(serde::ser::Error::custom)?;
                m.insert("type".into(), Value::String("resource_link".into()));
                Value::Object(m)
            }
            ContentBlock::Resource(c) => {
                let mut m = to_object(c).map_err(serde::ser::Error::custom)?;
                m.insert("type".into(), Value::String("resource".into()));
                Value::Object(m)
            }
            ContentBlock::Unknown(v) => v.clone(),
        };
        v.serialize(s)
    }
}

fn to_object<T: Serialize>(v: &T) -> std::result::Result<Map<String, Value>, serde_json::Error> {
    match serde_json::to_value(v)? {
        Value::Object(m) => Ok(m),
        _ => Ok(Map::new()),
    }
}

impl<'de> Deserialize<'de> for ContentBlock {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let v = Value::deserialize(d)?;
        let typ = v.get("type").and_then(Value::as_str);
        match typ {
            Some("text") | None if v.get("text").is_some() || typ == Some("text") => {
                serde_json::from_value::<TextContent>(v)
                    .map(ContentBlock::Text)
                    .map_err(de::Error::custom)
            }
            Some("image") => serde_json::from_value::<ImageContent>(v)
                .map(ContentBlock::Image)
                .map_err(de::Error::custom),
            Some("audio") => serde_json::from_value::<AudioContent>(v)
                .map(ContentBlock::Audio)
                .map_err(de::Error::custom),
            Some("resource_link") => serde_json::from_value::<ResourceLink>(v)
                .map(ContentBlock::ResourceLink)
                .map_err(de::Error::custom),
            Some("resource") => serde_json::from_value::<EmbeddedResource>(v)
                .map(ContentBlock::Resource)
                .map_err(de::Error::custom),
            _ => Ok(ContentBlock::Unknown(v)),
        }
    }
}

/// Completed result of a `tools/call` invocation (`CallToolResult`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CallToolResult {
    #[serde(default = "default_complete")]
    pub result_type: String,
    pub content: Vec<ContentBlock>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_content: Option<Value>,
    pub is_error: bool,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Longest side of an image model providers accept, in pixels.
const MAX_IMAGE_SIDE: u32 = 8000;

/// Largest image shown to the model, in bytes; what `Read` shows too.
const MAX_IMAGE_BYTES: usize = 5 * 1024 * 1024;

/// The media type of a base64 image a model can be shown, or why it cannot. A request with an
/// image the provider refuses fails as a whole, and so does every later one of the conversation.
fn shown_image(data: &str) -> std::result::Result<&'static str, String> {
    let head = base64::decode_head(data, 256 << 10).ok_or("not valid base64")?;
    let (media_type, size) = match head.as_slice() {
        [0x89, b'P', b'N', b'G', ..] => ("image/png", png_size(&head)),
        [0xff, 0xd8, 0xff, ..] => ("image/jpeg", jpeg_size(&head)),
        [b'G', b'I', b'F', b'8', _, _, w0, w1, h0, h1, ..] => {
            let side = |a, b| u32::from(u16::from_le_bytes([a, b]));
            ("image/gif", Some((side(*w0, *w1), side(*h0, *h1))))
        }
        [
            b'R',
            b'I',
            b'F',
            b'F',
            _,
            _,
            _,
            _,
            b'W',
            b'E',
            b'B',
            b'P',
            ..,
        ] => ("image/webp", None),
        _ => return Err("not a PNG, JPEG, GIF or WebP image".into()),
    };
    let bytes = data.trim_end_matches('=').len() * 3 / 4;
    if bytes > MAX_IMAGE_BYTES {
        return Err(format!(
            "{bytes} bytes, over the limit of {MAX_IMAGE_BYTES}"
        ));
    }
    match size {
        Some((w, h)) if w.max(h) > MAX_IMAGE_SIDE => Err(format!(
            "{w}x{h} pixels, over the limit of {MAX_IMAGE_SIDE} per side"
        )),
        _ => Ok(media_type),
    }
}

fn png_size(data: &[u8]) -> Option<(u32, u32)> {
    let side = |at: usize| Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?));
    Some((side(16)?, side(20)?))
}

fn jpeg_size(data: &[u8]) -> Option<(u32, u32)> {
    let be16 = |at: usize| Some(u16::from_be_bytes(data.get(at..at + 2)?.try_into().ok()?));
    let mut at = 2;
    loop {
        let [0xff, marker] = *data.get(at..at + 2)? else {
            return None;
        };
        if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
            return Some((be16(at + 7)?.into(), be16(at + 5)?.into()));
        }
        at += 2 + usize::from(be16(at + 2)?);
    }
}

impl CallToolResult {
    /// Every text block's text, concatenated in order; other blocks are skipped.
    pub fn text(&self) -> String {
        self.content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::Text(t) => Some(t.text.as_str()),
                _ => None,
            })
            .collect()
    }

    /// Converts this MCP `CallToolResult` into a `noruma_tool::tool::ToolResult`, preserving
    /// text and image blocks and falling back to `structuredContent` JSON when no text block is
    /// present.
    pub fn into_tool_result(self, tc: Option<&ToolContext>) -> ToolResult {
        let mut blocks: Vec<LlmContentBlock> = Vec::new();
        let mut text_buf = String::new();
        let flush_text = |buf: &mut String, out: &mut Vec<LlmContentBlock>| {
            if !buf.is_empty() {
                let s = std::mem::take(buf);
                out.push(LlmContentBlock::text(capture(tc, &s)));
            }
        };

        let mut saw_text_or_data = false;
        for blk in self.content {
            match blk {
                ContentBlock::Text(t) => {
                    saw_text_or_data = true;
                    text_buf.push_str(&t.text);
                }
                ContentBlock::Image(mut img) => {
                    saw_text_or_data = true;
                    img.data.retain(|c| !c.is_ascii_whitespace());
                    match shown_image(&img.data) {
                        Ok(media_type) => {
                            flush_text(&mut text_buf, &mut blocks);
                            blocks.push(LlmContentBlock::image(json!({
                                "type": "base64",
                                "media_type": media_type,
                                "data": img.data,
                            })));
                        }
                        Err(why) => {
                            if !text_buf.is_empty() {
                                text_buf.push('\n');
                            }
                            let _ = write!(
                                text_buf,
                                "[image not shown: {why} ({}, {} base64 chars)]",
                                img.mime_type,
                                img.data.len()
                            );
                        }
                    }
                }
                ContentBlock::Audio(aud) => {
                    saw_text_or_data = true;
                    if !text_buf.is_empty() {
                        text_buf.push('\n');
                    }
                    let _ = write!(
                        text_buf,
                        "[audio: {} ({} base64 chars)]",
                        aud.mime_type,
                        aud.data.len()
                    );
                }
                ContentBlock::ResourceLink(link) => {
                    saw_text_or_data = true;
                    if !text_buf.is_empty() {
                        text_buf.push('\n');
                    }
                    let _ = write!(text_buf, "[resource_link: {}", link.uri);
                    if !link.name.is_empty() {
                        let _ = write!(text_buf, " ({})", link.name);
                    }
                    if let Some(desc) = &link.description
                        && !desc.is_empty()
                    {
                        let _ = write!(text_buf, " — {desc}");
                    }
                    text_buf.push(']');
                }
                ContentBlock::Resource(emb) => {
                    saw_text_or_data = true;
                    if !text_buf.is_empty() {
                        text_buf.push('\n');
                    }
                    match emb.resource {
                        ResourceContents::Text(t) => text_buf.push_str(&t.text),
                        ResourceContents::Blob(b) => {
                            let mime = b.mime_type.as_deref().unwrap_or("application/octet-stream");
                            let _ = write!(
                                text_buf,
                                "[resource: {} ({mime}, {} base64 chars)]",
                                b.uri,
                                b.blob.len()
                            );
                        }
                    }
                }
                ContentBlock::Unknown(v) => {
                    saw_text_or_data = true;
                    if !text_buf.is_empty() {
                        text_buf.push('\n');
                    }
                    let _ = write!(text_buf, "{v}");
                }
            }
        }

        if let Some(structured) = &self.structured_content
            && !saw_text_or_data
            && let Ok(s) = serde_json::to_string(structured)
        {
            text_buf.push_str(&s);
        }

        flush_text(&mut text_buf, &mut blocks);
        if blocks.is_empty() {
            blocks.push(LlmContentBlock::text(capture(tc, "")));
        }

        ToolResult {
            content: blocks,
            is_error: self.is_error,
            extra: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------- Resources, Prompts, Completions

/// Server resource descriptor (`Resource`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Resource {
    pub uri: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Annotations>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub icons: Option<Vec<Icon>>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// RFC 6570 URI template descriptor (`ResourceTemplate`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ResourceTemplate {
    pub uri_template: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Annotations>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub icons: Option<Vec<Icon>>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Response to `resources/list`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ListResourcesResult {
    #[serde(default = "default_complete")]
    pub result_type: String,
    pub resources: Vec<Resource>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
    pub ttl_ms: u64,
    pub cache_scope: CacheScope,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Response to `resources/templates/list`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ListResourceTemplatesResult {
    #[serde(default = "default_complete")]
    pub result_type: String,
    pub resource_templates: Vec<ResourceTemplate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
    pub ttl_ms: u64,
    pub cache_scope: CacheScope,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Response to `resources/read`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ReadResourceResult {
    #[serde(default = "default_complete")]
    pub result_type: String,
    pub contents: Vec<ResourceContents>,
    pub ttl_ms: u64,
    pub cache_scope: CacheScope,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Parameter descriptor on an MCP [`Prompt`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PromptArgument {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required: Option<bool>,
}

/// Server prompt template descriptor (`Prompt`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Prompt {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<Vec<PromptArgument>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub icons: Option<Vec<Icon>>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// One message returned by `prompts/get`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PromptMessage {
    pub role: String,
    pub content: ContentBlock,
}

/// Response to `prompts/list`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ListPromptsResult {
    #[serde(default = "default_complete")]
    pub result_type: String,
    pub prompts: Vec<Prompt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
    pub ttl_ms: u64,
    pub cache_scope: CacheScope,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Response to `prompts/get`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct GetPromptResult {
    #[serde(default = "default_complete")]
    pub result_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub messages: Vec<PromptMessage>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Reference target for `completion/complete`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum CompletionRef {
    #[serde(rename = "ref/prompt")]
    Prompt {
        name: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    #[serde(rename = "ref/resource")]
    Resource { uri: String },
}

/// Argument being completed in `completion/complete`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionArgument {
    pub name: String,
    pub value: String,
}

/// Previously resolved variable context for `completion/complete`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionContext {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub arguments: BTreeMap<String, String>,
}

/// Completion values returned inside [`CompleteResult`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Completion {
    pub values: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_more: Option<bool>,
}

/// Response to `completion/complete`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CompleteResult {
    #[serde(default = "default_complete")]
    pub result_type: String,
    pub completion: Completion,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

// ---------------------------------------------------------------- MRTR & Elicitation

/// User action taken in response to an elicitation request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ElicitAction {
    Accept,
    Decline,
    Cancel,
}

/// Form-mode or URL-mode elicitation request (`elicitation/create` params).
#[derive(Clone, Debug, PartialEq)]
pub enum ElicitRequest {
    Form {
        message: String,
        requested_schema: Schema,
    },
    Url {
        message: String,
        url: String,
    },
}

impl Serialize for ElicitRequest {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            ElicitRequest::Form {
                message,
                requested_schema,
            } => json!({
                "mode": "form",
                "message": message,
                "requestedSchema": requested_schema,
            })
            .serialize(s),
            ElicitRequest::Url { message, url } => json!({
                "mode": "url",
                "message": message,
                "url": url,
            })
            .serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for ElicitRequest {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let v = Value::deserialize(d)?;
        let mode = v.get("mode").and_then(Value::as_str);
        let message = v
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        match mode {
            Some("url") => {
                let url = v
                    .get("url")
                    .and_then(Value::as_str)
                    .ok_or_else(|| de::Error::missing_field("url"))?
                    .to_owned();
                Ok(ElicitRequest::Url { message, url })
            }
            Some("form") | None => {
                let requested_schema = match v.get("requestedSchema") {
                    Some(s) => serde_json::from_value(s.clone()).map_err(de::Error::custom)?,
                    None => Schema::new(),
                };
                Ok(ElicitRequest::Form {
                    message,
                    requested_schema,
                })
            }
            Some(other) => Err(de::Error::custom(format!(
                "unknown elicitation mode {other:?}"
            ))),
        }
    }
}

/// Client response to an elicitation request (`ElicitResult`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ElicitResult {
    pub action: ElicitAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<BTreeMap<String, Value>>,
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

impl ElicitResult {
    /// Accepts a form elicitation with submitted `content`.
    pub fn accept_form(content: BTreeMap<String, Value>) -> Self {
        Self {
            action: ElicitAction::Accept,
            content: Some(content),
            meta: None,
        }
    }

    /// Accepts a URL elicitation without form content.
    pub fn accept_url() -> Self {
        Self {
            action: ElicitAction::Accept,
            content: None,
            meta: None,
        }
    }

    /// Explicitly declines the elicitation.
    pub fn decline() -> Self {
        Self {
            action: ElicitAction::Decline,
            content: None,
            meta: None,
        }
    }

    /// Dismisses/cancels the elicitation without choosing.
    pub fn cancel() -> Self {
        Self {
            action: ElicitAction::Cancel,
            content: None,
            meta: None,
        }
    }
}

/// Server-initiated request embedded inside MRTR `inputRequests` or `tasks/get`.
#[derive(Clone, Debug, PartialEq)]
pub enum InputRequest {
    Elicit(ElicitRequest),
    /// Any other method (e.g., deprecated `sampling/createMessage` or `roots/list`).
    Raw {
        method: String,
        params: Value,
    },
}

impl Serialize for InputRequest {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            InputRequest::Elicit(req) => json!({
                "method": "elicitation/create",
                "params": req,
            })
            .serialize(s),
            InputRequest::Raw { method, params } => json!({
                "method": method,
                "params": params,
            })
            .serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for InputRequest {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let v = Value::deserialize(d)?;
        let method = v
            .get("method")
            .and_then(Value::as_str)
            .ok_or_else(|| de::Error::missing_field("method"))?
            .to_owned();
        let params = v
            .get("params")
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        if method == "elicitation/create" {
            let req = serde_json::from_value(params).map_err(de::Error::custom)?;
            Ok(InputRequest::Elicit(req))
        } else {
            Ok(InputRequest::Raw { method, params })
        }
    }
}

/// Client response entry placed in `inputResponses` for MRTR or `tasks/update`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum InputResponse {
    Elicit(ElicitResult),
    Raw(Value),
}

/// Intermediate MRTR result (`resultType: "input_required"`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct InputRequiredResult {
    pub result_type: String,
    pub input_requests: BTreeMap<String, InputRequest>,
    /// Opaque continuation token echoed verbatim by the client; never inspected or mutated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_state: Option<String>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

// ---------------------------------------------------------------- Tasks (`io.modelcontextprotocol/tasks`)

/// Lifecycle status of a background MCP task.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    #[default]
    Working,
    InputRequired,
    Completed,
    Failed,
    Cancelled,
}

impl TaskStatus {
    /// Whether the task has reached a terminal state.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            TaskStatus::Completed | TaskStatus::Failed | TaskStatus::Cancelled
        )
    }
}

/// Immediate task creation handle (`resultType: "task"`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CreateTaskResult {
    pub result_type: String,
    pub task_id: String,
    pub status: TaskStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_updated_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl_ms: Option<u64>,
    pub poll_interval_ms: u64,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<MetaObject>,
}

/// Response to `tasks/get` (and payload of `notifications/tasks`).
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct GetTaskResult {
    #[serde(default = "default_complete")]
    pub result_type: String,
    pub task_id: String,
    pub status: TaskStatus,
    pub status_message: Option<String>,
    pub created_at: Option<String>,
    pub last_updated_at: Option<String>,
    pub ttl_ms: Option<u64>,
    pub poll_interval_ms: u64,
    /// Inline result payload when `status == TaskStatus::Completed`.
    pub result: Option<RawJson>,
    /// Inline JSON-RPC error when `status == TaskStatus::Failed`.
    pub error: Option<RpcError>,
    /// Inline MRTR input requests when `status == TaskStatus::InputRequired`.
    pub input_requests: Option<BTreeMap<String, InputRequest>>,
    #[serde(rename = "_meta")]
    pub meta: Option<MetaObject>,
}

/// Polymorphic outcome returned by MRTR/task-capable operations (`tools/call`, `resources/read`,
/// `prompts/get`).
#[derive(Clone, Debug, PartialEq)]
pub enum CallOutcome<T> {
    Complete(T),
    InputRequired(InputRequiredResult),
    Task(CreateTaskResult),
}

/// Raw outcome of `tools/call`.
pub type ToolCallOutcome = CallOutcome<CallToolResult>;
/// Raw outcome of `resources/read`.
pub type ReadResourceOutcome = CallOutcome<ReadResourceResult>;
/// Raw outcome of `prompts/get`.
pub type GetPromptOutcome = CallOutcome<GetPromptResult>;

// ---------------------------------------------------------------- Subscriptions, progress, cancellation

/// Notification filter passed to `subscriptions/listen` and echoed in
/// `notifications/subscriptions/acknowledged`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SubscriptionFilter {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools_list_changed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompts_list_changed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resources_list_changed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_subscriptions: Option<Vec<String>>,
}

/// A notification delivered over a `subscriptions/listen` stream.
#[derive(Clone, Debug)]
pub enum SubscriptionEvent {
    ToolsListChanged,
    PromptsListChanged,
    ResourcesListChanged,
    ResourceUpdated { uri: String },
    TaskUpdated(Box<GetTaskResult>),
    LoggingMessage(Value),
    Other { method: String, params: Value },
}

/// Payload of `notifications/progress`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProgressNotification {
    pub progress_token: ProgressToken,
    pub progress: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// Payload of `notifications/cancelled`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CancelledNotification {
    pub request_id: RequestId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

// ---------------------------------------------------------------- Decoders

/// Decodes a JSON result value, treating `None` or `null` as `T::default()`.
pub(crate) fn decode_or_default<T: DeserializeOwned + Default>(
    raw: Option<&RawValue>,
) -> Result<T> {
    let Some(raw) = raw else {
        return Ok(T::default());
    };
    Ok(serde_json::from_str::<Option<T>>(raw.get())?.unwrap_or_default())
}

/// Decodes a `DiscoverResult` and hydrates `server_info` from `_meta["io.modelcontextprotocol/serverInfo"]`.
pub(crate) fn decode_discover(raw: Option<&RawValue>) -> Result<DiscoverResult> {
    let mut res: DiscoverResult = decode_or_default(raw)?;
    res.hydrate_server_info();
    Ok(res)
}

/// Decodes a polymorphic `CallOutcome<T>` based on `resultType` (defaulting absent `resultType`
/// to `"complete"` for legacy 1.x compatibility).
pub(crate) fn decode_outcome<T: DeserializeOwned + Default>(
    raw: Option<&RawValue>,
) -> Result<CallOutcome<T>> {
    let Some(raw) = raw else {
        return Ok(CallOutcome::Complete(T::default()));
    };
    let val: Value = serde_json::from_str(raw.get())?;
    if val.is_null() {
        return Ok(CallOutcome::Complete(T::default()));
    }
    let rt = val
        .get("resultType")
        .and_then(Value::as_str)
        .unwrap_or(result_type::COMPLETE);
    match rt {
        result_type::COMPLETE => Ok(CallOutcome::Complete(serde_json::from_value::<T>(val)?)),
        result_type::INPUT_REQUIRED => Ok(CallOutcome::InputRequired(serde_json::from_value::<
            InputRequiredResult,
        >(val)?)),
        result_type::TASK => Ok(CallOutcome::Task(
            serde_json::from_value::<CreateTaskResult>(val)?,
        )),
        other => Err(McpError::Protocol(format!(
            "mcp: unsupported resultType {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use noruma_tool::schema::{map, s};

    use super::*;

    #[test]
    fn error_code_helpers_parse_v2_error_data() {
        let ver_err: RpcError = serde_json::from_value(json!({
            "code": -32022,
            "message": "Unsupported protocol version",
            "data": {
                "supported": ["2026-07-28", "2025-11-25"],
                "requested": "1900-01-01"
            }
        }))
        .unwrap();
        assert!(ver_err.is_unsupported_protocol_version());
        let info = ver_err.unsupported_version_info().unwrap();
        assert_eq!(info.supported, vec!["2026-07-28", "2025-11-25"]);
        assert_eq!(info.requested, "1900-01-01");

        let cap_err: RpcError = serde_json::from_value(json!({
            "code": -32021,
            "message": "Missing client capability",
            "data": {
                "requiredCapabilities": { "elicitation": { "form": {} } }
            }
        }))
        .unwrap();
        assert!(cap_err.is_missing_capability());
        let cap_info = cap_err.missing_capability_info().unwrap();
        assert_eq!(
            cap_info.required_capabilities,
            json!({ "elicitation": { "form": {} } })
        );

        let hdr_err = RpcError {
            code: error_code::HEADER_MISMATCH,
            message: "mismatch".into(),
            data: None,
        };
        assert!(hdr_err.is_header_mismatch());
        assert_eq!(hdr_err.to_string(), "mcp rpc error -32020: mismatch");
    }

    #[test]
    fn discover_hydrates_server_info_from_meta() {
        let raw = RawValue::from_string(
            json!({
                "resultType": "complete",
                "supportedVersions": ["2026-07-28"],
                "capabilities": {
                    "tools": { "listChanged": true },
                    "extensions": { "io.modelcontextprotocol/tasks": {} }
                },
                "instructions": "Use wisely",
                "ttlMs": 60000,
                "cacheScope": "public",
                "_meta": {
                    "io.modelcontextprotocol/serverInfo": {
                        "name": "demo-server",
                        "version": "2.1.0"
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        let res = decode_discover(Some(&raw)).unwrap();
        assert_eq!(res.supported_versions, vec!["2026-07-28"]);
        assert_eq!(res.ttl_ms, 60_000);
        assert_eq!(res.cache_scope, CacheScope::Public);
        assert!(res.capabilities.supports_tasks());
        let si = res.server_info.unwrap();
        assert_eq!(si.name, "demo-server");
        assert_eq!(si.version, "2.1.0");
    }

    #[test]
    fn x_mcp_header_extraction_and_projection() {
        let tool = ToolDef {
            name: "query".into(),
            input_schema: Some(map([
                ("type", s("object")),
                (
                    "properties",
                    json!({
                        "region": { "type": "string", "x-mcp-header": "Region" },
                        "limit": { "type": "integer", "x-mcp-header": "Limit" },
                        "dryRun": { "type": "boolean", "x-mcp-header": "Dry-Run" },
                        "nested": { "type": "object", "x-mcp-header": "Ignored" }
                    }),
                ),
            ])),
            ..Default::default()
        };
        let mappings = tool.header_param_mappings().unwrap();
        assert_eq!(mappings.get("region").map(String::as_str), Some("Region"));
        assert_eq!(mappings.get("limit").map(String::as_str), Some("Limit"));
        assert_eq!(mappings.get("dryRun").map(String::as_str), Some("Dry-Run"));
        assert!(!mappings.contains_key("nested"));

        let projected = project_header_params(
            &mappings,
            &json!({ "region": "us-west1", "limit": 25, "dryRun": true }),
        )
        .unwrap();
        assert!(projected.contains(&("Region".into(), "us-west1".into())));
        assert!(projected.contains(&("Limit".into(), "25".into())));
        assert!(projected.contains(&("Dry-Run".into(), "true".into())));

        // A value HTTP cannot carry as it is goes base64-encoded.
        assert_eq!(
            project_header_params(&mappings, &json!({ "region": "line1\nline2" })).unwrap(),
            [(
                "Region".to_owned(),
                "=?base64?bGluZTEKbGluZTI=?=".to_owned()
            )]
        );

        // Reject case-insensitive duplicate header tokens.
        let dup_tool = ToolDef {
            name: "dup".into(),
            input_schema: Some(map([(
                "properties",
                json!({
                    "a": { "type": "string", "x-mcp-header": "Tenant" },
                    "b": { "type": "string", "x-mcp-header": "tenant" }
                }),
            )])),
            ..Default::default()
        };
        assert!(dup_tool.header_param_mappings().is_err());

        // Reject invalid RFC 9110 token.
        let bad_tool = ToolDef {
            name: "bad".into(),
            input_schema: Some(map([(
                "properties",
                json!({
                    "a": { "type": "string", "x-mcp-header": "Bad Header" }
                }),
            )])),
            ..Default::default()
        };
        assert!(bad_tool.header_param_mappings().is_err());
    }

    #[test]
    fn call_tool_result_converts_rich_blocks_and_structured_content() {
        let res: CallToolResult = serde_json::from_value(json!({
            "content": [
                { "type": "text", "text": "hello" },
                { "type": "image", "mimeType": "image/png", "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB" },
                { "type": "resource_link", "uri": "file:///a.txt", "name": "a.txt", "description": "doc" },
                { "type": "resource", "resource": { "uri": "file:///b.txt", "text": "body" } }
            ],
            "isError": false
        }))
        .unwrap();
        let tr = res.into_tool_result(None);
        assert!(!tr.is_error);
        assert_eq!(tr.content.len(), 3);
        assert_eq!(tr.content[0].as_text(), Some("hello"));
        assert!(matches!(
            &tr.content[1],
            LlmContentBlock::Image { source }
                if *source == json!({ "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB" })
        ));
        let tail = tr.content[2].as_text().expect("trailing text block");
        assert!(tail.contains("file:///a.txt"));
        assert!(tail.contains("body"));

        // Structured content fallback when content is empty.
        let structured: CallToolResult = serde_json::from_value(json!({
            "content": [],
            "structuredContent": { "count": 42 }
        }))
        .unwrap();
        let tr = structured.into_tool_result(None);
        assert_eq!(tr.flatten(), r#"{"count":42}"#);
    }

    #[test]
    fn decode_outcome_handles_complete_default_mrtr_and_task() {
        // Legacy result without resultType defaults to Complete.
        let raw =
            RawValue::from_string(r#"{"content":[{"type":"text","text":"ok"}]}"#.into()).unwrap();
        match decode_outcome::<CallToolResult>(Some(&raw)).unwrap() {
            CallOutcome::Complete(c) => assert_eq!(c.content.len(), 1),
            other => panic!("expected Complete, got {other:?}"),
        }

        // MRTR InputRequiredResult.
        let raw = RawValue::from_string(
            json!({
                "resultType": "input_required",
                "requestState": "opaque-hmac-token",
                "inputRequests": {
                    "confirm": {
                        "method": "elicitation/create",
                        "params": {
                            "mode": "form",
                            "message": "Proceed?",
                            "requestedSchema": {
                                "type": "object",
                                "properties": { "ok": { "type": "boolean" } }
                            }
                        }
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        match decode_outcome::<CallToolResult>(Some(&raw)).unwrap() {
            CallOutcome::InputRequired(ir) => {
                assert_eq!(ir.request_state.as_deref(), Some("opaque-hmac-token"));
                assert!(matches!(
                    ir.input_requests.get("confirm"),
                    Some(InputRequest::Elicit(ElicitRequest::Form { .. }))
                ));
            }
            other => panic!("expected InputRequired, got {other:?}"),
        }

        // Task CreateTaskResult.
        let raw = RawValue::from_string(
            json!({
                "resultType": "task",
                "taskId": "task-1",
                "status": "working",
                "pollIntervalMs": 250
            })
            .to_string(),
        )
        .unwrap();
        match decode_outcome::<CallToolResult>(Some(&raw)).unwrap() {
            CallOutcome::Task(t) => {
                assert_eq!(t.task_id, "task-1");
                assert_eq!(t.status, TaskStatus::Working);
                assert_eq!(t.poll_interval_ms, 250);
            }
            other => panic!("expected Task, got {other:?}"),
        }
    }
}
