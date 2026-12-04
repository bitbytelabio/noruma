//! Anthropic Messages API provider adapter, including Claude Code OAuth shaping.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, RwLock};

use bytes::Bytes;
use futures::future::BoxFuture;
use http::HeaderMap;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderName, HeaderValue, USER_AGENT};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use xxhash_rust::xxh64::xxh64;

use super::context::{BoxStream, Ctx, Error, errorf, wrap};
use super::credentials::{ResolvedKey, install_id, is_anthropic_oauth_token, sha256_hex};
use super::provider::{Completion, Core, Provider, join_system};
use super::retry::{BuiltRequest, do_stream};
use super::sse::SseScanner;
use super::types::{
    BLOCK_IMAGE, BLOCK_REDACTED_THINKING, BLOCK_TEXT, BLOCK_THINKING, BLOCK_TOOL_RESULT,
    BLOCK_TOOL_USE, CompletionRequest, ContentBlock, FORMAT_ANTHROPIC, JsonObject, Message,
    ROLE_ASSISTANT, ROLE_USER, RawJson, StreamEvent, ToolChoice, Usage, de_null_default,
    empty_raw_json, raw_json_or_empty, se, text_block,
};

/// Default Claude Code CLI version fallback (self-heals on `claude_code_version_too_old`).
pub const DEFAULT_CLAUDE_CODE_VERSION: &str = "2.1.326";
/// `@anthropic-ai/sdk` package version advertised in Stainless headers.
pub const CLAUDE_CODE_SDK_VERSION: &str = "0.128.0";

const CLAUDE_CODE_IDENTITY: &str = "You are Claude Code, Anthropic's official CLI for Claude.";
const CLAUDE_BILLING_PREFIX: &str = "x-anthropic-billing-header:";
const BILLING_SALT: &str = "59cf53e54c78";
const CCH_SEED: u64 = 0x4d65_9218_e32a_3268;
const CCH_PLACEHOLDER: &[u8] = b"cch=00000";
const BILLING_SYSTEM_MARKER: &[u8] =
    b"\"system\":[{\"type\":\"text\",\"text\":\"x-anthropic-billing-header:";
const CCH_SEARCH_WINDOW: usize = 150;

const OAUTH_AGENT_BETAS: &[&str] = &[
    "claude-code-20250219",
    "oauth-2025-04-20",
    "interleaved-thinking-2025-05-14",
    "thinking-token-count-2026-05-13",
    "context-management-2025-06-27",
    "prompt-caching-scope-2026-01-05",
];
const EFFORT_BETA: &str = "effort-2025-11-24";
const FALLBACK_CREDIT_BETA: &str = "fallback-credit-2026-06-01";

const UNPREFIXED_TOOLS: &[&str] = &["web_search", "code_execution", "text_editor", "computer"];

static ADOPTED_CC_VERSION: RwLock<Option<String>> = RwLock::new(None);
static REQUIRED_VERSION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)version (\d+\.\d+\.\d+) or newer is required").expect("static regex")
});

/// Returns the active Claude Code CLI version:
/// `NORUMA_CLAUDE_CODE_VERSION` env -> adopted version -> [`DEFAULT_CLAUDE_CODE_VERSION`].
pub fn claude_code_version() -> String {
    if let Ok(v) = std::env::var("NORUMA_CLAUDE_CODE_VERSION")
        && !v.trim().is_empty()
    {
        return v.trim().to_owned();
    }
    if let Ok(g) = ADOPTED_CC_VERSION.read()
        && let Some(v) = g.as_ref()
    {
        return v.clone();
    }
    DEFAULT_CLAUDE_CODE_VERSION.to_owned()
}

fn parse_semver(s: &str) -> Option<(u64, u64, u64)> {
    let mut parts = s.split('.');
    let a = parts.next()?.parse().ok()?;
    let b = parts.next()?.parse().ok()?;
    let c = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((a, b, c))
}

/// Adopts a newer required Claude Code version from an Anthropic `claude_code_version_too_old`
/// error response. Returns `true` when the caller should retry.
pub fn adopt_required_claude_code_version(body: &str, sent_version: &str) -> bool {
    if std::env::var("NORUMA_CLAUDE_CODE_VERSION")
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
    {
        return false;
    }
    if !body.contains("claude_code_version_too_old") {
        return false;
    }
    let Some(req_str) = REQUIRED_VERSION_RE
        .captures(body)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str())
    else {
        return false;
    };
    let (Some(req_v), Some(sent_v)) = (parse_semver(req_str), parse_semver(sent_version)) else {
        return false;
    };
    if req_v <= sent_v {
        return false;
    }
    if let Ok(mut g) = ADOPTED_CC_VERSION.write() {
        let replace = g
            .as_deref()
            .and_then(parse_semver)
            .is_none_or(|cur| req_v > cur);
        if replace {
            *g = Some(req_str.to_owned());
        }
        true
    } else {
        false
    }
}

pub(crate) struct AnthropicProvider(Arc<Core>);

#[derive(Serialize)]
struct SystemBlock {
    r#type: &'static str,
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<Value>,
}

#[derive(Serialize)]
struct Metadata {
    user_id: String,
}

#[derive(Serialize)]
struct AnthropicThinking<'a> {
    r#type: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    budget_tokens: Option<i64>,
}

#[derive(Serialize)]
struct AnthropicReq<'a> {
    model: &'a str,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    system: Vec<SystemBlock>,
    messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<AnthropicTool<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<Value>,
    max_tokens: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<i64>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stop_sequences: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<AnthropicThinking<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_config: Option<Effort<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<Metadata>,
    stream: bool,
}

#[derive(Serialize)]
pub(crate) struct TypeOnly<'a> {
    pub(crate) r#type: &'a str,
}

#[derive(Serialize)]
pub(crate) struct Effort<'a> {
    pub(crate) effort: &'a str,
}

#[derive(Serialize)]
struct AnthropicTool<'a> {
    name: String,
    description: &'a str,
    input_schema: &'a JsonObject,
}

impl AnthropicProvider {
    pub(crate) fn new(core: Core) -> AnthropicProvider {
        AnthropicProvider(Arc::new(core))
    }
}

fn is_unprefixed_tool(name: &str) -> bool {
    UNPREFIXED_TOOLS
        .iter()
        .any(|builtin| name.eq_ignore_ascii_case(builtin))
}

fn encode_tool_name(name: &str, oauth: bool) -> String {
    if !oauth || is_unprefixed_tool(name) {
        name.to_owned()
    } else {
        format!("_{name}")
    }
}

fn decode_tool_name(name: String, oauth: bool) -> String {
    if oauth && let Some(stripped) = name.strip_prefix('_') {
        stripped.to_owned()
    } else {
        name
    }
}

fn first_user_message_text(msgs: &[Message]) -> String {
    let Some(first_user) = msgs.iter().find(|m| m.role == ROLE_USER) else {
        return String::new();
    };
    first_user
        .blocks()
        .iter()
        .find(|b| b.r#type == BLOCK_TEXT && !b.text.trim().is_empty())
        .map(|b| b.text.clone())
        .unwrap_or_default()
}

fn create_billing_header(first_user_text: &str, version: &str) -> String {
    let chars: Vec<char> = first_user_text.chars().collect();
    let pick = |idx: usize| chars.get(idx).copied().unwrap_or('0');
    let k = format!("{}{}{}", pick(4), pick(7), pick(20));
    let digest = sha256_hex(format!("{BILLING_SALT}{k}{version}").as_bytes());
    let sfx = &digest[..3];
    format!("{CLAUDE_BILLING_PREFIX} cc_version={version}.{sfx}; cc_entrypoint=cli; cch=00000;")
}

fn patch_cch(body: &mut [u8]) {
    let Some(marker_idx) = body
        .windows(BILLING_SYSTEM_MARKER.len())
        .position(|w| w == BILLING_SYSTEM_MARKER)
    else {
        return;
    };
    let search_from = marker_idx + BILLING_SYSTEM_MARKER.len();
    let search_end = (search_from + CCH_SEARCH_WINDOW + CCH_PLACEHOLDER.len()).min(body.len());
    let Some(rel) = body[search_from..search_end]
        .windows(CCH_PLACEHOLDER.len())
        .position(|w| w == CCH_PLACEHOLDER)
    else {
        return;
    };
    let idx = search_from + rel;
    let hash = xxh64(body, CCH_SEED) & 0xfffff;
    let hex = format!("{hash:05x}");
    body[idx + 4..idx + 9].copy_from_slice(hex.as_bytes());
}

fn build_oauth_metadata_user_id(req: &CompletionRequest, key: &ResolvedKey) -> String {
    if !req.metadata_user_id.is_empty() {
        return req.metadata_user_id.clone();
    }
    let device_id = sha256_hex(format!("noruma-claude-device-id-v1:{}", install_id()).as_bytes());
    let session_id = if req.session_id.is_empty() {
        uuid::Uuid::new_v4().to_string()
    } else {
        req.session_id.clone()
    };
    let mut obj = serde_json::Map::new();
    obj.insert("device_id".into(), Value::String(device_id));
    obj.insert("session_id".into(), Value::String(session_id));
    if let Some(acct) = &key.account_id
        && !acct.is_empty()
    {
        obj.insert("account_uuid".into(), Value::String(acct.clone()));
    }
    Value::Object(obj).to_string()
}

fn encode_tool_choice(tc: &ToolChoice, oauth: bool) -> Value {
    match tc {
        ToolChoice::Auto => json!({ "type": "auto" }),
        ToolChoice::Any => json!({ "type": "any" }),
        ToolChoice::None => json!({ "type": "none" }),
        ToolChoice::Tool(name) => json!({ "type": "tool", "name": encode_tool_name(name, oauth) }),
    }
}

fn build_request(
    core: &Core,
    req: &CompletionRequest,
    key: &ResolvedKey,
    stream: bool,
) -> Result<BuiltRequest, Error> {
    let oauth = key.oauth || is_anthropic_oauth_token(&key.token);
    let mut max_tokens = if req.max_tokens == 0 {
        8192
    } else {
        req.max_tokens
    };
    let tool_choice = (!req.tools.is_empty())
        .then_some(req.tool_choice.as_ref())
        .flatten();
    // Anthropic rejects forced tool_choice (any / tool) when extended thinking is enabled.
    let forced_tool_choice = matches!(tool_choice, Some(ToolChoice::Any | ToolChoice::Tool(_)));
    let raw_thinking_type = if req.thinking.is_empty() {
        core.cfg.thinking_type.as_str()
    } else {
        req.thinking.as_str()
    };
    let thinking_type = if forced_tool_choice && matches!(raw_thinking_type, "enabled" | "adaptive")
    {
        ""
    } else {
        raw_thinking_type
    };
    let thinking_enabled = matches!(thinking_type, "enabled" | "adaptive");
    let thinking_budget = if thinking_type == "enabled" {
        let budget = if req.thinking_budget_tokens > 0 {
            req.thinking_budget_tokens.max(1024)
        } else {
            (max_tokens - 1).clamp(1024, 10_000)
        };
        if max_tokens <= budget {
            max_tokens = budget + 1;
        }
        Some(budget)
    } else {
        None
    };
    let effort = if raw_thinking_type == "disabled" {
        ""
    } else if req.reasoning_effort.is_empty() {
        core.cfg.reasoning_effort.as_str()
    } else {
        req.reasoning_effort.as_str()
    };

    let cc_version = oauth.then(claude_code_version);

    let mut system = Vec::new();
    if let Some(ver) = &cc_version {
        system.push(SystemBlock {
            r#type: "text",
            text: create_billing_header(&first_user_message_text(&req.messages), ver),
            cache_control: None,
        });
        system.push(SystemBlock {
            r#type: "text",
            text: CLAUDE_CODE_IDENTITY.to_owned(),
            cache_control: ephemeral(),
        });
    }
    let user_system = build_system(req, oauth);
    system.extend(user_system);

    let mut messages = prepare_anthropic_messages(&req.messages, thinking_enabled);
    if oauth {
        for m in &mut messages {
            if let Some(blocks) = &mut m.content {
                for b in blocks {
                    if b.r#type == BLOCK_TOOL_USE {
                        b.name = encode_tool_name(&b.name, true);
                    }
                }
            }
        }
    }

    let tools_vec: Vec<AnthropicTool<'_>> = req
        .tools
        .iter()
        .map(|t| AnthropicTool {
            name: encode_tool_name(&t.name, oauth),
            description: &t.description,
            input_schema: &t.input_schema,
        })
        .collect();
    let tools = if oauth || !tools_vec.is_empty() {
        Some(tools_vec)
    } else {
        None
    };

    let metadata = if oauth {
        Some(Metadata {
            user_id: build_oauth_metadata_user_id(req, key),
        })
    } else if !req.metadata_user_id.is_empty() {
        Some(Metadata {
            user_id: req.metadata_user_id.clone(),
        })
    } else {
        None
    };

    let body_struct = AnthropicReq {
        model: &core.cfg.model,
        system,
        messages,
        tools,
        tool_choice: tool_choice.map(|tc| encode_tool_choice(tc, oauth)),
        max_tokens,
        temperature: (!thinking_enabled).then_some(req.temperature).flatten(),
        top_p: (!thinking_enabled).then_some(req.top_p).flatten(),
        top_k: (!thinking_enabled).then_some(req.top_k).flatten(),
        stop_sequences: &req.stop,
        thinking: (!thinking_type.is_empty()).then_some(AnthropicThinking {
            r#type: thinking_type,
            budget_tokens: thinking_budget,
        }),
        output_config: (!effort.is_empty()).then_some(Effort { effort }),
        metadata,
        stream,
    };

    let mut bytes = serde_json::to_vec(&body_struct).map_err(|e| Box::new(e) as Error)?;
    if oauth {
        patch_cch(&mut bytes);
    }

    let base = core.cfg.base_url.trim_end_matches('/');
    let base = base.strip_suffix("/v1").unwrap_or(base);
    let url = if oauth {
        format!("{base}/v1/messages?beta=true")
    } else {
        format!("{base}/v1/messages")
    };

    let accept = if oauth || !stream {
        "application/json"
    } else {
        "text/event-stream"
    };
    let thinking_or_effort = thinking_enabled || !effort.is_empty();
    let headers = build_headers(
        core,
        req,
        key,
        oauth,
        cc_version.as_deref(),
        thinking_or_effort,
        !effort.is_empty(),
        accept,
    );

    Ok(BuiltRequest {
        url,
        headers,
        body: Bytes::from(bytes),
        sent_cc_version: cc_version,
    })
}

fn ephemeral() -> Option<Value> {
    Some(json!({ "type": "ephemeral" }))
}

fn is_oauth_boilerplate_segment(seg: &str) -> bool {
    let trimmed = seg.trim();
    trimmed.starts_with(CLAUDE_BILLING_PREFIX) || trimmed == CLAUDE_CODE_IDENTITY
}

fn build_system(req: &CompletionRequest, strip_oauth_boilerplate: bool) -> Vec<SystemBlock> {
    if req.system.is_empty() {
        return Vec::new();
    }
    let mut segments: Vec<String> = Vec::with_capacity(req.system.len());
    let mut boundary = req.dynamic_boundary;
    for (idx, seg) in req.system.iter().enumerate() {
        if strip_oauth_boilerplate && is_oauth_boilerplate_segment(seg) {
            if boundary > 0 && (idx as i64) < boundary {
                boundary -= 1;
            }
            continue;
        }
        segments.push(seg.clone());
    }
    if segments.is_empty() {
        return Vec::new();
    }
    let block = |text, cache_control| SystemBlock {
        r#type: "text",
        text,
        cache_control,
    };
    if boundary <= 0 {
        let joined = join_system(&segments);
        if joined.is_empty() {
            return Vec::new();
        }
        return vec![block(joined, None)];
    }
    match usize::try_from(boundary) {
        Ok(b) if b < segments.len() => {
            let mut out = Vec::new();
            let head = join_system(&segments[..b]);
            if !head.is_empty() {
                out.push(block(head, ephemeral()));
            }
            let tail = join_system(&segments[b..]);
            if !tail.is_empty() {
                out.push(block(tail, None));
            }
            out
        }
        _ => {
            let joined = join_system(&segments);
            if joined.is_empty() {
                return Vec::new();
            }
            vec![block(joined, ephemeral())]
        }
    }
}

fn insert_header(h: &mut HeaderMap, name: HeaderName, val: &str) {
    if let Ok(v) = HeaderValue::from_str(val) {
        h.insert(name, v);
    }
}

fn stainless_arch() -> &'static str {
    match std::env::consts::ARCH {
        "aarch64" => "arm64",
        "x86_64" => "x64",
        other => other,
    }
}

fn stainless_os() -> &'static str {
    match std::env::consts::OS {
        "macos" => "MacOS",
        "linux" => "Linux",
        "windows" => "Windows",
        other => other,
    }
}

fn merge_betas(base: &[&str], caller: &[&str], strip_context_1m: bool) -> String {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for b in base {
        let t = b.trim();
        if !t.is_empty()
            && !(strip_context_1m && t.starts_with("context-1m-"))
            && seen.insert(t.to_owned())
        {
            out.push(t.to_owned());
        }
    }
    for c in caller {
        for part in c.split(',') {
            let t = part.trim();
            if !t.is_empty()
                && !(strip_context_1m && t.starts_with("context-1m-"))
                && seen.insert(t.to_owned())
            {
                out.push(t.to_owned());
            }
        }
    }
    out.join(",")
}

#[allow(clippy::too_many_arguments)]
fn build_headers(
    core: &Core,
    req: &CompletionRequest,
    key: &ResolvedKey,
    oauth: bool,
    cc_version: Option<&str>,
    thinking_or_effort: bool,
    has_effort: bool,
    accept: &str,
) -> HeaderMap {
    let mut h = HeaderMap::new();
    let caller_betas: Vec<&str> = req
        .extra_headers
        .get_all("anthropic-beta")
        .iter()
        .filter_map(|v| v.to_str().ok())
        .collect();

    // Copy non-enforced extra headers first.
    for (k, v) in &req.extra_headers {
        let lower = k.as_str().to_ascii_lowercase();
        let skip = if oauth {
            matches!(
                lower.as_str(),
                "authorization"
                    | "x-api-key"
                    | "anthropic-beta"
                    | "anthropic-version"
                    | "content-type"
                    | "accept"
                    | "user-agent"
                    | "x-claude-code-session-id"
            )
        } else {
            matches!(
                lower.as_str(),
                "x-api-key" | "anthropic-beta" | "anthropic-version" | "content-type" | "accept"
            )
        };
        if skip {
            continue;
        }
        h.insert(k.clone(), v.clone());
    }

    h.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    insert_header(&mut h, ACCEPT, accept);

    if oauth {
        insert_header(&mut h, AUTHORIZATION, &format!("Bearer {}", key.token));
        h.insert(
            HeaderName::from_static("anthropic-version"),
            HeaderValue::from_static("2023-06-01"),
        );
        h.insert(
            HeaderName::from_static("anthropic-dangerous-direct-browser-access"),
            HeaderValue::from_static("true"),
        );
        h.insert(
            HeaderName::from_static("x-app"),
            HeaderValue::from_static("cli"),
        );
        let ver = cc_version.unwrap_or(DEFAULT_CLAUDE_CODE_VERSION);
        insert_header(
            &mut h,
            USER_AGENT,
            &format!("claude-cli/{ver} (external, cli)"),
        );
        if !req.session_id.is_empty() {
            insert_header(
                &mut h,
                HeaderName::from_static("x-claude-code-session-id"),
                &req.session_id,
            );
        }
        h.insert(
            HeaderName::from_static("x-stainless-lang"),
            HeaderValue::from_static("js"),
        );
        h.insert(
            HeaderName::from_static("x-stainless-package-version"),
            HeaderValue::from_static(CLAUDE_CODE_SDK_VERSION),
        );
        h.insert(
            HeaderName::from_static("x-stainless-retry-count"),
            HeaderValue::from_static("0"),
        );
        h.insert(
            HeaderName::from_static("x-stainless-runtime"),
            HeaderValue::from_static("node"),
        );
        h.insert(
            HeaderName::from_static("x-stainless-runtime-version"),
            HeaderValue::from_static("v26.12.1"),
        );
        h.insert(
            HeaderName::from_static("x-stainless-timeout"),
            HeaderValue::from_static("600"),
        );
        insert_header(
            &mut h,
            HeaderName::from_static("x-stainless-arch"),
            stainless_arch(),
        );
        insert_header(
            &mut h,
            HeaderName::from_static("x-stainless-os"),
            stainless_os(),
        );

        let mut base_betas: Vec<&str> = OAUTH_AGENT_BETAS.to_vec();
        if thinking_or_effort {
            base_betas.push(EFFORT_BETA);
        }
        base_betas.push(FALLBACK_CREDIT_BETA);
        let merged = merge_betas(&base_betas, &caller_betas, true);
        insert_header(&mut h, HeaderName::from_static("anthropic-beta"), &merged);
    } else {
        insert_header(&mut h, HeaderName::from_static("x-api-key"), &key.token);
        insert_header(
            &mut h,
            HeaderName::from_static("anthropic-version"),
            &core.cfg.api_version,
        );
        let mut base_betas: Vec<&str> = Vec::new();
        if has_effort {
            base_betas.push(EFFORT_BETA);
        }
        if !base_betas.is_empty() || !caller_betas.is_empty() {
            let merged = merge_betas(&base_betas, &caller_betas, false);
            if !merged.is_empty() {
                insert_header(&mut h, HeaderName::from_static("anthropic-beta"), &merged);
            }
        }
    }
    h
}

impl Provider for AnthropicProvider {
    fn stream(&self, ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        let (core, ctx) = (Arc::clone(&self.0), ctx.clone());
        Box::pin(async_stream::stream! {
            let build = |key: &ResolvedKey| build_request(&core, &req, key, true);
            let (resp, used_key) = match do_stream(
                &ctx,
                &core,
                FORMAT_ANTHROPIC,
                &req.session_id,
                build,
                "anthropic",
            )
            .await
            {
                Ok(r) => r,
                Err(e) => { yield Err(e); return; }
            };
            let oauth = used_key.oauth || is_anthropic_oauth_token(&used_key.token);
            let mut scan = SseScanner::new(resp.body);
            let mut state = AnthropicStreamState::default();
            loop {
                let frame = match scan.next().await {
                    Ok(Some(f)) => f,
                    Ok(None) => return,
                    Err(e) => { yield Err(e); return; }
                };
                if frame.data.is_empty() {
                    continue;
                }
                match state.parse_frame(&frame.event, &frame.data, oauth) {
                    Err(e) => { yield Err(e); return; }
                    Ok(Some(ev)) => {
                        let stop = ev.r#type == se::MESSAGE_STOP;
                        yield Ok(ev);
                        if stop {
                            return;
                        }
                    }
                    Ok(None) => {}
                }
            }
        })
    }

    fn complete<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, Result<Completion, Error>> {
        Box::pin(async move {
            let core = &self.0;
            let build = |key: &ResolvedKey| build_request(core, &req, key, false);
            let (mut resp, used_key) = do_stream(
                ctx,
                core,
                FORMAT_ANTHROPIC,
                &req.session_id,
                build,
                "anthropic",
            )
            .await?;
            let oauth = used_key.oauth || is_anthropic_oauth_token(&used_key.token);
            let (raw, err) = resp.read_all().await;
            if let Some(e) = err {
                return Err(e);
            }
            parse_response(&raw, oauth)
        })
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct AnthropicUsage {
    input_tokens: i64,
    output_tokens: i64,
    cache_read_input_tokens: i64,
    cache_creation_input_tokens: i64,
}

impl AnthropicUsage {
    fn norm(&self) -> Usage {
        Usage {
            input_tokens: self
                .input_tokens
                .wrapping_add(self.cache_read_input_tokens)
                .wrapping_add(self.cache_creation_input_tokens),
            output_tokens: self.output_tokens,
            cache_read_tokens: self.cache_read_input_tokens,
            cache_write_tokens: self.cache_creation_input_tokens,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RespBlock {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    #[serde(deserialize_with = "de_null_default")]
    text: String,
    #[serde(deserialize_with = "de_null_default")]
    thinking: String,
    #[serde(deserialize_with = "de_null_default")]
    signature: String,
    #[serde(deserialize_with = "de_null_default")]
    data: String,
    #[serde(deserialize_with = "de_null_default")]
    id: String,
    #[serde(deserialize_with = "de_null_default")]
    name: String,
    input: Option<RawJson>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ErrBody {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    #[serde(deserialize_with = "de_null_default")]
    message: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RespErr {
    #[serde(deserialize_with = "de_null_default")]
    message: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct AnthropicResponse {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    #[serde(deserialize_with = "de_null_default")]
    content: Vec<RespBlock>,
    #[serde(deserialize_with = "de_null_default")]
    stop_reason: String,
    usage: Option<AnthropicUsage>,
    error: Option<RespErr>,
}

/// Truncates `s` to at most `max` bytes on a UTF-8 char boundary, appending `…`.
pub(crate) fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_owned();
    }
    let cut = s
        .char_indices()
        .take_while(|(i, c)| *i + c.len_utf8() <= max)
        .last()
        .map_or(0, |(i, c)| i + c.len_utf8());
    let mut out = s[..cut].to_owned();
    out.push('…');
    out
}

/// Formats `prefix + truncate(raw, 500) + ")"`.
pub(crate) fn body_msg(prefix: String, raw: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw);
    format!("{prefix}{})", truncate(&text, 500))
}

fn parse_response(raw: &[u8], oauth: bool) -> Result<Completion, Error> {
    let r: AnthropicResponse = serde_json::from_slice(raw).map_err(|e| {
        wrap(
            body_msg(format!("anthropic: decode response: {e} (body: "), raw),
            Box::new(e),
        )
    })?;
    if r.error.is_some() || r.r#type == "error" {
        let msg = r
            .error
            .map_or_else(|| "error response".to_owned(), |e| e.message);
        return Err(errorf(format!("anthropic: {msg}")));
    }
    let usage = r
        .usage
        .as_ref()
        .map(AnthropicUsage::norm)
        .unwrap_or_default();
    let mut blocks = Vec::new();
    for b in r.content {
        match b.r#type.as_str() {
            BLOCK_TEXT if !b.text.is_empty() => blocks.push(text_block(b.text)),
            BLOCK_THINKING => blocks.push(ContentBlock {
                r#type: BLOCK_THINKING.into(),
                thinking: b.thinking,
                signature: b.signature,
                ..Default::default()
            }),
            BLOCK_REDACTED_THINKING => blocks.push(ContentBlock {
                r#type: BLOCK_REDACTED_THINKING.into(),
                data: b.data,
                ..Default::default()
            }),
            BLOCK_TOOL_USE => blocks.push(ContentBlock {
                r#type: BLOCK_TOOL_USE.into(),
                id: b.id,
                name: decode_tool_name(b.name, oauth),
                input: Some(b.input.unwrap_or_else(empty_raw_json)),
                ..Default::default()
            }),
            _ => {}
        }
    }
    Ok(Completion {
        message: Message {
            role: ROLE_ASSISTANT.into(),
            content: (!blocks.is_empty()).then_some(blocks),
        },
        stop_reason: r.stop_reason,
        usage,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FrameBlock {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    #[serde(deserialize_with = "de_null_default")]
    id: String,
    #[serde(deserialize_with = "de_null_default")]
    name: String,
    #[serde(deserialize_with = "de_null_default")]
    data: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FrameDelta {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    #[serde(deserialize_with = "de_null_default")]
    text: String,
    #[serde(deserialize_with = "de_null_default")]
    partial_json: String,
    #[serde(deserialize_with = "de_null_default")]
    thinking: String,
    #[serde(deserialize_with = "de_null_default")]
    signature: String,
    #[serde(deserialize_with = "de_null_default")]
    stop_reason: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FrameMessage {
    usage: Option<AnthropicUsage>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Frame {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    index: Option<i64>,
    #[serde(deserialize_with = "de_null_default")]
    content_block: FrameBlock,
    #[serde(deserialize_with = "de_null_default")]
    delta: FrameDelta,
    usage: Option<AnthropicUsage>,
    #[serde(deserialize_with = "de_null_default")]
    message: FrameMessage,
    error: Option<ErrBody>,
}

/// Per-stream Anthropic SSE state tracking `content_block` indices so parallel `tool_use` blocks
/// get distinct `tool_index` values and `server_tool_use` deltas never corrupt `tool_use` JSON.
#[derive(Default)]
struct AnthropicStreamState {
    tool_index_by_block: HashMap<i64, i64>,
    next_tool_index: i64,
    /// Fallback for synthetic frames that omit `index`: tracks whether the latest started block is
    /// a client `tool_use` block (and its assigned `tool_index`).
    active_unindexed_tool: Option<i64>,
}

impl AnthropicStreamState {
    fn parse_frame(
        &mut self,
        event: &str,
        data: &str,
        oauth: bool,
    ) -> Result<Option<StreamEvent>, Error> {
        let f = match serde_json::from_str::<Frame>(data) {
            Ok(f) => f,
            Err(_) => {
                if event == "error" {
                    return Err(errorf(format!("anthropic: {}", data.trim())));
                }
                return Ok(None);
            }
        };
        let kind = if f.r#type.is_empty() {
            event
        } else {
            f.r#type.as_str()
        };
        Ok(match kind {
            "message_start" => f.message.usage.map(|u| {
                let mut usage = u.norm();
                usage.output_tokens = 0;
                StreamEvent {
                    usage,
                    ..StreamEvent::of(se::MESSAGE_START)
                }
            }),
            "content_block_start" => match f.content_block.r#type.as_str() {
                BLOCK_TOOL_USE => {
                    let tool_index = self.next_tool_index;
                    self.next_tool_index += 1;
                    if let Some(block_idx) = f.index {
                        self.tool_index_by_block.insert(block_idx, tool_index);
                    }
                    self.active_unindexed_tool = Some(tool_index);
                    Some(StreamEvent {
                        tool_id: f.content_block.id,
                        tool_name: decode_tool_name(f.content_block.name, oauth),
                        tool_index,
                        ..StreamEvent::of(se::TOOL_USE_START)
                    })
                }
                BLOCK_REDACTED_THINKING => {
                    if let Some(block_idx) = f.index {
                        self.tool_index_by_block.remove(&block_idx);
                    }
                    self.active_unindexed_tool = None;
                    Some(StreamEvent::text(
                        se::REDACTED_THINKING,
                        f.content_block.data,
                    ))
                }
                _ => {
                    if let Some(block_idx) = f.index {
                        self.tool_index_by_block.remove(&block_idx);
                    }
                    self.active_unindexed_tool = None;
                    None
                }
            },
            "content_block_delta" => match f.delta.r#type.as_str() {
                "text_delta" => Some(StreamEvent::text(se::TEXT_DELTA, f.delta.text)),
                "thinking_delta" => Some(StreamEvent::text(se::THINKING_DELTA, f.delta.thinking)),
                "signature_delta" => {
                    Some(StreamEvent::text(se::THINKING_SIGNATURE, f.delta.signature))
                }
                "input_json_delta" => {
                    let tool_index = match f.index {
                        Some(block_idx) => self.tool_index_by_block.get(&block_idx).copied(),
                        None => self.active_unindexed_tool,
                    };
                    tool_index.map(|idx| StreamEvent {
                        tool_index: idx,
                        ..StreamEvent::text(se::TOOL_INPUT_JSON, f.delta.partial_json)
                    })
                }
                _ => None,
            },
            "content_block_stop" => {
                if let Some(block_idx) = f.index {
                    self.tool_index_by_block.remove(&block_idx);
                }
                self.active_unindexed_tool = None;
                None
            }
            "message_delta" => Some(StreamEvent {
                stop_reason: f.delta.stop_reason,
                usage: f
                    .usage
                    .as_ref()
                    .map(AnthropicUsage::norm)
                    .unwrap_or_default(),
                ..StreamEvent::of(se::MESSAGE_DELTA)
            }),
            "message_stop" => Some(StreamEvent::of(se::MESSAGE_STOP)),
            "error" => {
                let msg = match f.error {
                    Some(e) if !e.r#type.is_empty() && !e.message.is_empty() => {
                        format!("{}: {}", e.r#type, e.message)
                    }
                    Some(e) if !e.message.is_empty() => e.message,
                    Some(e) if !e.r#type.is_empty() => e.r#type,
                    _ => "stream error".to_owned(),
                };
                return Err(errorf(format!("anthropic: {msg}")));
            }
            _ => None,
        })
    }
}

fn is_valid_anthropic_thinking(b: &ContentBlock) -> bool {
    match b.r#type.as_str() {
        BLOCK_THINKING => {
            let sig = b.signature.trim();
            !sig.is_empty() && sig != "reasoning_content" && !sig.starts_with('{')
        }
        BLOCK_REDACTED_THINKING => !b.data.is_empty(),
        _ => false,
    }
}

fn sanitize_anthropic_block(
    mut b: ContentBlock,
    hoisted: &mut Vec<ContentBlock>,
) -> Option<ContentBlock> {
    b.thought_signature.clear();
    match b.r#type.as_str() {
        BLOCK_TEXT if b.text.is_empty() => None,
        BLOCK_TOOL_USE => {
            let raw = b
                .input
                .as_deref()
                .map(|r| raw_json_or_empty(r.get()))
                .unwrap_or_else(empty_raw_json);
            b.input = Some(raw);
            Some(b)
        }
        BLOCK_TOOL_RESULT => {
            let mut clean = Vec::with_capacity(b.content.len());
            for child in b.content {
                match child.r#type.as_str() {
                    BLOCK_TEXT if child.text.is_empty() => {}
                    BLOCK_IMAGE if b.is_error => hoisted.push(child),
                    _ => clean.push(child),
                }
            }
            if b.is_error && clean.is_empty() {
                clean.push(text_block("(tool returned an error with no details)"));
            }
            b.content = clean;
            Some(b)
        }
        _ => Some(b),
    }
}

fn filter_thinking_blocks(msgs: &[Message], thinking_enabled: bool) -> Vec<Message> {
    let is_thinking =
        |b: &ContentBlock| b.r#type == BLOCK_THINKING || b.r#type == BLOCK_REDACTED_THINKING;
    msgs.iter()
        .filter_map(|m| {
            let mut hoisted = Vec::new();
            let mut content: Vec<ContentBlock> = Vec::with_capacity(m.blocks().len());
            for b in m.blocks() {
                if is_thinking(b) {
                    if thinking_enabled && is_valid_anthropic_thinking(b) {
                        let mut c = b.clone();
                        c.thought_signature.clear();
                        content.push(c);
                    }
                    continue;
                }
                if let Some(clean) = sanitize_anthropic_block(b.clone(), &mut hoisted) {
                    content.push(clean);
                }
            }
            content.extend(hoisted);
            if content.is_empty() {
                return None;
            }
            Some(Message::new(m.role.clone(), content))
        })
        .collect()
}

fn merge_adjacent_same_role(msgs: Vec<Message>) -> Vec<Message> {
    let mut out: Vec<Message> = Vec::with_capacity(msgs.len());
    for m in msgs {
        if let Some(last) = out.last_mut()
            && last.role == m.role
        {
            last.content
                .get_or_insert_with(Vec::new)
                .extend(m.content.unwrap_or_default());
            continue;
        }
        out.push(m);
    }
    out
}

fn prepare_anthropic_messages(msgs: &[Message], thinking_enabled: bool) -> Vec<Message> {
    let mut merged = merge_adjacent_same_role(filter_thinking_blocks(msgs, thinking_enabled));
    if thinking_enabled {
        let is_thinking =
            |b: &ContentBlock| b.r#type == BLOCK_THINKING || b.r#type == BLOCK_REDACTED_THINKING;
        for m in &mut merged {
            if let Some(blocks) = &mut m.content {
                let (mut thinking, other): (Vec<ContentBlock>, Vec<ContentBlock>) =
                    std::mem::take(blocks).into_iter().partition(is_thinking);
                thinking.extend(other);
                *blocks = thinking;
            }
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use futures::StreamExt as _;

    use super::*;
    use crate::context::{HttpClient, Request, Response, RoundTripper};
    use crate::credentials::{CredentialResolver, KeyAttempt};
    use crate::provider::{Config, new_provider};
    use crate::types::{ROLE_USER, ToolSchema, tool_result_text, user_text};

    #[test]
    fn filter_and_merge() {
        let think = ContentBlock {
            r#type: BLOCK_THINKING.into(),
            thinking: "only thinking".into(),
            signature: "valid-sig".into(),
            ..Default::default()
        };
        let unsigned = ContentBlock {
            r#type: BLOCK_THINKING.into(),
            thinking: "unsigned".into(),
            ..Default::default()
        };
        let synthetic = ContentBlock {
            r#type: BLOCK_THINKING.into(),
            thinking: "chat".into(),
            signature: "reasoning_content".into(),
            ..Default::default()
        };
        let responses_json = ContentBlock {
            r#type: BLOCK_THINKING.into(),
            thinking: "resp".into(),
            signature: r#"{"type":"reasoning","id":"rs_1"}"#.into(),
            ..Default::default()
        };
        let msgs = vec![
            user_text("hi"),
            Message::new(
                ROLE_ASSISTANT,
                vec![think.clone(), unsigned, synthetic, responses_json],
            ),
            Message::new(ROLE_ASSISTANT, vec![]),
            user_text("bye"),
        ];
        assert_eq!(filter_thinking_blocks(&msgs, false).len(), 2);
        let kept = filter_thinking_blocks(&msgs, true);
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[1].blocks().len(), 1);
        assert_eq!(kept[1].blocks()[0].signature, "valid-sig");
        // Thinking blocks are re-partitioned ahead of text even after merging adjacent assistant turns.
        let merged_think = prepare_anthropic_messages(
            &[
                Message::new(ROLE_ASSISTANT, vec![text_block("first")]),
                Message::new(ROLE_USER, vec![text_block("")]),
                Message::new(ROLE_ASSISTANT, vec![think, text_block("second")]),
            ],
            true,
        );
        assert_eq!(merged_think.len(), 1);
        assert_eq!(merged_think[0].blocks()[0].r#type, BLOCK_THINKING);
        let history = vec![
            Message::new(ROLE_ASSISTANT, vec![text_block("calling")]),
            Message::new(ROLE_USER, vec![tool_result_text("c1", "file.txt", false)]),
            Message::new(ROLE_ASSISTANT, vec![]),
            user_text("continue"),
        ];
        let merged = merge_adjacent_same_role(filter_thinking_blocks(&history, false));
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[1].blocks().len(), 2);
    }

    struct ScriptedTransport {
        seen: Arc<Mutex<Vec<Request>>>,
        replies: Mutex<Vec<(u16, HeaderMap, Vec<u8>)>>,
    }

    impl RoundTripper for ScriptedTransport {
        fn round_trip<'a>(
            &'a self,
            _ctx: &'a Ctx,
            req: Request,
        ) -> BoxFuture<'a, Result<Response, Error>> {
            self.seen.lock().unwrap().push(req);
            let (status, header, body) = self.replies.lock().unwrap().remove(0);
            let stream = futures::stream::once(async move { Ok(Bytes::from(body)) }).boxed();
            Box::pin(async move {
                Ok(Response {
                    status,
                    header,
                    body: stream,
                })
            })
        }
    }

    #[tokio::test]
    async fn oauth_shaping_headers_system_cch_and_tool_prefix() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sse = concat!(
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_1\",\"name\":\"_Read\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"a\\\"}\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let transport = Arc::new(ScriptedTransport {
            seen: Arc::clone(&seen),
            replies: Mutex::new(vec![(200, HeaderMap::new(), sse.as_bytes().to_vec())]),
        });
        let p = new_provider(Config {
            format: FORMAT_ANTHROPIC.into(),
            base_url: "https://api.anthropic.com".into(),
            api_key: "sk-ant-oat01-secret".into(),
            model: "claude-sonnet-4-5".into(),
            http_client: Some(HttpClient::new(transport)),
            ..Config::default()
        })
        .unwrap();

        let mut extra = HeaderMap::new();
        extra.insert(
            HeaderName::from_static("anthropic-beta"),
            HeaderValue::from_static("context-1m-2025-08-07,custom-beta-1"),
        );
        let req = CompletionRequest {
            system: vec!["My system prompt".into()],
            messages: vec![user_text("hello world from noruma test")],
            tools: vec![
                ToolSchema {
                    name: "Read".into(),
                    description: "read".into(),
                    ..Default::default()
                },
                ToolSchema {
                    name: "web_search".into(),
                    description: "ws".into(),
                    ..Default::default()
                },
            ],
            session_id: "sess-123".into(),
            extra_headers: extra,
            ..Default::default()
        };

        let mut stream = p.stream(&Ctx::background(), req);
        let mut events = Vec::new();
        while let Some(ev) = stream.next().await {
            events.push(ev.unwrap());
        }
        // Tool prefix stripped on response.
        assert_eq!(events[0].tool_name, "Read");

        let sent = seen.lock().unwrap();
        assert_eq!(sent.len(), 1);
        let r = &sent[0];
        assert_eq!(
            r.url.as_str(),
            "https://api.anthropic.com/v1/messages?beta=true"
        );
        assert_eq!(
            r.header.get(AUTHORIZATION).and_then(|v| v.to_str().ok()),
            Some("Bearer sk-ant-oat01-secret")
        );
        assert!(r.header.get("x-api-key").is_none());
        assert_eq!(
            r.header.get("x-app").and_then(|v| v.to_str().ok()),
            Some("cli")
        );
        assert_eq!(
            r.header
                .get("x-claude-code-session-id")
                .and_then(|v| v.to_str().ok()),
            Some("sess-123")
        );
        let beta = r
            .header
            .get("anthropic-beta")
            .and_then(|v| v.to_str().ok())
            .unwrap();
        assert!(beta.contains("oauth-2025-04-20"));
        assert!(beta.contains("claude-code-20250219"));
        assert!(beta.contains("custom-beta-1"));
        assert!(!beta.contains("context-1m-"));

        let body_json: Value = serde_json::from_slice(&r.body).unwrap();
        let sys = body_json["system"].as_array().unwrap();
        assert_eq!(sys.len(), 3);
        let billing = sys[0]["text"].as_str().unwrap();
        assert!(billing.starts_with("x-anthropic-billing-header: cc_version="));
        assert!(
            !billing.contains("cch=00000"),
            "cch must be patched: {billing}"
        );
        assert_eq!(sys[1]["text"].as_str().unwrap(), CLAUDE_CODE_IDENTITY);
        assert_eq!(sys[2]["text"].as_str().unwrap(), "My system prompt");

        let tools = body_json["tools"].as_array().unwrap();
        assert_eq!(tools[0]["name"].as_str().unwrap(), "_Read");
        assert_eq!(tools[1]["name"].as_str().unwrap(), "web_search");
    }

    type ObservedHeaders = Arc<Mutex<Vec<(String, Option<i64>)>>>;

    struct RotatingResolver {
        keys: Mutex<Vec<ResolvedKey>>,
        observed: ObservedHeaders,
    }

    impl CredentialResolver for RotatingResolver {
        fn resolve<'a>(
            &'a self,
            _ctx: &'a Ctx,
            _provider: &'a str,
            _model: &'a str,
            _session_id: &'a str,
            attempt: KeyAttempt<'a>,
        ) -> BoxFuture<'a, Result<Option<ResolvedKey>, Error>> {
            let next = match attempt {
                KeyAttempt::Initial => {
                    let mut g = self.keys.lock().unwrap();
                    if g.is_empty() {
                        None
                    } else {
                        Some(g.remove(0))
                    }
                }
                KeyAttempt::AfterFailure {
                    last_chance: false, ..
                } => None,
                KeyAttempt::AfterFailure {
                    last_chance: true, ..
                } => {
                    let mut g = self.keys.lock().unwrap();
                    if g.is_empty() {
                        None
                    } else {
                        Some(g.remove(0))
                    }
                }
            };
            Box::pin(async move { Ok(next) })
        }

        fn observe_headers(
            &self,
            provider: &str,
            credential_id: Option<i64>,
            _headers: &HeaderMap,
        ) {
            self.observed
                .lock()
                .unwrap()
                .push((provider.to_owned(), credential_id));
        }
    }

    #[tokio::test]
    async fn retry_loop_rotates_on_429_and_observes_headers() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let observed = Arc::new(Mutex::new(Vec::new()));
        let transport = Arc::new(ScriptedTransport {
            seen: Arc::clone(&seen),
            replies: Mutex::new(vec![
                (429, HeaderMap::new(), b"rate limited".to_vec()),
                (
                    200,
                    HeaderMap::new(),
                    br#"{"type":"message","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}"#.to_vec(),
                ),
            ]),
        });
        let resolver = Arc::new(RotatingResolver {
            keys: Mutex::new(vec![
                ResolvedKey {
                    token: "sk-ant-oat01-first".into(),
                    credential_id: Some(1),
                    account_id: None,
                    oauth: true,
                },
                ResolvedKey {
                    token: "sk-ant-oat01-second".into(),
                    credential_id: Some(2),
                    account_id: None,
                    oauth: true,
                },
            ]),
            observed: Arc::clone(&observed),
        });
        let p = new_provider(Config {
            format: FORMAT_ANTHROPIC.into(),
            base_url: "https://api.anthropic.com".into(),
            model: "claude-sonnet-4-5".into(),
            credentials: Some(resolver),
            http_client: Some(HttpClient::new(transport)),
            max_retries: -1,
            ..Config::default()
        })
        .unwrap();

        let comp = p
            .complete(
                &Ctx::background(),
                CompletionRequest {
                    messages: vec![user_text("hi")],
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(comp.message.text(), "ok");
        let sent = seen.lock().unwrap();
        assert_eq!(sent.len(), 2);
        assert_eq!(
            sent[0]
                .header
                .get(AUTHORIZATION)
                .and_then(|v| v.to_str().ok()),
            Some("Bearer sk-ant-oat01-first")
        );
        assert_eq!(
            sent[1]
                .header
                .get(AUTHORIZATION)
                .and_then(|v| v.to_str().ok()),
            Some("Bearer sk-ant-oat01-second")
        );
        assert_eq!(
            *observed.lock().unwrap(),
            vec![("anthropic".to_owned(), Some(2))]
        );
    }

    #[test]
    fn oauth_tool_prefix_round_trips_leading_underscore_and_case_insensitive_builtins() {
        assert_eq!(encode_tool_name("_custom", true), "__custom");
        assert_eq!(decode_tool_name("__custom".into(), true), "_custom");
        assert_eq!(encode_tool_name("Read", true), "_Read");
        assert_eq!(decode_tool_name("_Read".into(), true), "Read");
        assert_eq!(encode_tool_name("Web_Search", true), "Web_Search");
    }

    #[tokio::test]
    async fn oauth_thinking_adaptive_keeps_blocks_and_disabled_omits_effort_beta() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let ok_body = br#"{"type":"message","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn"}"#.to_vec();
        let transport = Arc::new(ScriptedTransport {
            seen: Arc::clone(&seen),
            replies: Mutex::new(vec![
                (200, HeaderMap::new(), ok_body.clone()),
                (200, HeaderMap::new(), ok_body),
            ]),
        });
        let p = new_provider(Config {
            format: FORMAT_ANTHROPIC.into(),
            base_url: "https://api.anthropic.com".into(),
            api_key: "sk-ant-oat01-test".into(),
            model: "claude-sonnet-4-6".into(),
            http_client: Some(HttpClient::new(transport)),
            ..Config::default()
        })
        .unwrap();

        let think_block = ContentBlock {
            r#type: BLOCK_THINKING.into(),
            thinking: "hmm".into(),
            signature: "sig".into(),
            ..Default::default()
        };
        let req_adaptive = CompletionRequest {
            messages: vec![
                user_text("hi"),
                Message::new(ROLE_ASSISTANT, vec![think_block.clone(), text_block("ok")]),
                user_text("next"),
            ],
            thinking: "adaptive".into(),
            temperature: Some(0.5),
            ..Default::default()
        };
        let _ = p.complete(&Ctx::background(), req_adaptive).await.unwrap();

        let req_disabled = CompletionRequest {
            messages: vec![user_text("hi")],
            thinking: "disabled".into(),
            ..Default::default()
        };
        let _ = p.complete(&Ctx::background(), req_disabled).await.unwrap();

        let sent = seen.lock().unwrap();
        let b0: Value = serde_json::from_slice(&sent[0].body).unwrap();
        assert_eq!(b0["messages"][1]["content"][0]["type"], "thinking");
        assert!(
            b0.get("temperature").is_none(),
            "sampling dropped during thinking"
        );
        assert!(b0["tools"].as_array().unwrap().is_empty());
        assert!(
            sent[0]
                .header
                .get("anthropic-beta")
                .unwrap()
                .to_str()
                .unwrap()
                .contains(EFFORT_BETA)
        );
        assert!(sent[0].header.get("x-stainless-lang").is_some());
        assert!(sent[0].header.get("x-stainless-package-version").is_some());

        let beta1 = sent[1]
            .header
            .get("anthropic-beta")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(
            !beta1.contains(EFFORT_BETA),
            "disabled thinking must not add effort beta"
        );
    }

    #[test]
    fn parallel_tool_calls_track_distinct_indices_and_ignore_server_tool_use() {
        let mut st = AnthropicStreamState::default();
        let e1 = st
            .parse_frame(
                "content_block_start",
                r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t1","name":"Read"}}"#,
                false,
            )
            .unwrap()
            .unwrap();
        let d1 = st
            .parse_frame(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"a\":1}"}}"#,
                false,
            )
            .unwrap()
            .unwrap();
        let _ = st
            .parse_frame(
                "content_block_stop",
                r#"{"type":"content_block_stop","index":1}"#,
                false,
            )
            .unwrap();
        let s_start = st
            .parse_frame(
                "content_block_start",
                r#"{"type":"content_block_start","index":2,"content_block":{"type":"server_tool_use","id":"srv1","name":"web_search"}}"#,
                false,
            )
            .unwrap();
        assert!(s_start.is_none());
        let s_delta = st
            .parse_frame(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"x\"}"}}"#,
                false,
            )
            .unwrap();
        assert!(
            s_delta.is_none(),
            "server_tool_use delta must not leak into tool_use"
        );
        let e2 = st
            .parse_frame(
                "content_block_start",
                r#"{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"t2","name":"Glob"}}"#,
                false,
            )
            .unwrap()
            .unwrap();
        let d2 = st
            .parse_frame(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"b\":2}"}}"#,
                false,
            )
            .unwrap()
            .unwrap();
        assert_eq!(e1.tool_index, 0);
        assert_eq!(d1.tool_index, 0);
        assert_eq!(e2.tool_index, 1);
        assert_eq!(d2.tool_index, 1);
    }

    #[test]
    fn oauth_system_preserves_user_prompt_when_billing_header_present() {
        let req = CompletionRequest {
            system: vec![
                "x-anthropic-billing-header: cc_version=2.1; cch=abcde".into(),
                CLAUDE_CODE_IDENTITY.into(),
                "Real user system prompt".into(),
            ],
            ..Default::default()
        };
        let blocks = build_system(&req, true);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].text, "Real user system prompt");
    }
}
