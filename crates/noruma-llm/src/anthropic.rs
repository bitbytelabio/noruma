//! Anthropic Messages API provider adapter, including Claude Code OAuth shaping.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex, RwLock};

use bytes::Bytes;
use futures::future::BoxFuture;
use http::HeaderMap;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderName, HeaderValue, USER_AGENT};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use xxhash_rust::xxh64::xxh64;

use crate::boundary::paired_for_wire;
use crate::context::{BoxStream, Ctx, Response};
use crate::credentials::{ResolvedKey, install_id, is_anthropic_oauth_token, sha256_hex};
use crate::error::{LlmError, Result};
use crate::provider::{Completion, Core, Provider, RequestThinking, join_system};
use crate::rejected::LeftOut;
use crate::retry::{BuiltRequest, do_stream};
use crate::sse::SseScanner;
use crate::thinking::{
    ANTHROPIC_DEFAULT_BUDGETS, ANTHROPIC_MIN_BUDGET, DisablePolicy, OUTPUT_FALLBACK_BUFFER,
    ResolvedThinking, ThinkingControlMode, ThinkingLevel, adjust_max_tokens_for_thinking,
    claude_fixes_sampling, claude_thinks_by_default, map_anthropic_adaptive_effort,
};
use crate::types::{
    CacheRetention, CompletionRequest, ContentBlock, JsonObject, Message, ProviderFormat, RawJson,
    Role, StreamEvent, ToolChoice, Usage, de_null_default, empty_raw_json, raw_json_or_empty,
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
const EXTENDED_CACHE_TTL_BETA: &str = "extended-cache-ttl-2025-04-11";
const MAX_CACHE_BREAKPOINTS: usize = 4;
const MAX_MESSAGE_BREAKPOINTS: usize = 2;

const UNPREFIXED_TOOLS: &[&str] = &["web_search", "code_execution", "text_editor", "computer"];

static ADOPTED_CC_VERSION: RwLock<Option<String>> = RwLock::new(None);
static REQUIRED_VERSION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)version (\d+\.\d+\.\d+) or newer is required").expect("static regex")
});

/// Returns the active Claude Code CLI version:
/// `NORUMA_CLAUDE_CODE_VERSION` env -> adopted version -> [`DEFAULT_CLAUDE_CODE_VERSION`].
#[must_use]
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
    budget_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    display: Option<&'static str>,
}

#[derive(Serialize)]
struct AnthropicReq<'a> {
    model: &'a str,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    system: Vec<SystemBlock>,
    messages: Vec<AnthropicMessage<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<AnthropicTool<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<Value>,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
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
struct AnthropicMessage<'a> {
    role: &'a Role,
    content: Vec<AnthropicBlock<'a>>,
}

struct AnthropicBlock<'a> {
    block: &'a ContentBlock,
    cache_control: Option<&'a Value>,
}

impl Serialize for AnthropicBlock<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        let Some(cc) = self.cache_control else {
            return self.block.serialize(s);
        };
        let mut val = serde_json::to_value(self.block).map_err(serde::ser::Error::custom)?;
        if let Value::Object(ref mut map) = val {
            map.insert("cache_control".to_owned(), cc.clone());
        }
        val.serialize(s)
    }
}

#[derive(Serialize)]
struct Effort<'a> {
    effort: &'a str,
}

#[derive(Serialize)]
struct AnthropicTool<'a> {
    name: String,
    description: &'a str,
    input_schema: &'a JsonObject,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<Value>,
}

impl AnthropicProvider {
    pub(crate) fn new(core: Core) -> Self {
        Self(Arc::new(core))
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

fn first_user_message_text(msgs: &[Message]) -> &str {
    let Some(first_user) = msgs.iter().find(|m| m.role.is_user()) else {
        return "";
    };
    first_user
        .blocks()
        .iter()
        .filter_map(ContentBlock::as_text)
        .find(|t| !t.trim().is_empty())
        .unwrap_or("")
}

fn create_billing_header(first_user_text: &str, version: &str) -> String {
    let chars: Vec<char> = first_user_text.chars().take(21).collect();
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

fn build_oauth_metadata_user_id(req: &CompletionRequest, account_id: Option<&str>) -> String {
    if let Some(uid) = req.metadata_user_id.as_deref().filter(|s| !s.is_empty()) {
        return uid.to_owned();
    }
    let device_id = sha256_hex(format!("noruma-claude-device-id-v1:{}", install_id()).as_bytes());
    let session_id = req
        .session_id
        .as_deref()
        .filter(|s| !s.is_empty())
        .map_or_else(|| uuid::Uuid::new_v4().to_string(), str::to_owned);
    let mut obj = serde_json::Map::new();
    obj.insert("device_id".into(), Value::String(device_id));
    obj.insert("session_id".into(), Value::String(session_id));
    if let Some(acct) = account_id
        && !acct.is_empty()
    {
        obj.insert("account_uuid".into(), Value::String(acct.to_owned()));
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

/// What an encoded body depends on besides the request; the rest of a credential only reaches the
/// headers.
#[derive(PartialEq, Eq)]
struct BodyIdentity {
    /// The Claude Code version an OAuth body is shaped for; `None` for an API key.
    cc_version: Option<String>,
    /// The account named in an OAuth body's `metadata.user_id`.
    account_id: Option<String>,
}

impl BodyIdentity {
    fn of(key: &ResolvedKey) -> Self {
        let oauth = key.oauth || is_anthropic_oauth_token(&key.token);
        Self {
            cc_version: oauth.then(claude_code_version),
            account_id: key.account_id.clone().filter(|_| oauth),
        }
    }
}

/// An encoded request body and what the headers must agree on with it.
struct WireBody {
    identity: BodyIdentity,
    bytes: Bytes,
    thinking_enabled: bool,
    has_effort: bool,
    cache_retention: CacheRetention,
}

/// Sends `req`. Its body is encoded once and sent again as is on transient retries; a credential
/// or Claude Code version the body depends on encodes a new one, and so does thinking of the
/// history the endpoint refuses to read.
async fn send(
    ctx: &Ctx,
    core: &Core,
    req: &CompletionRequest,
    stream: bool,
) -> Result<(Response, ResolvedKey)> {
    let mut left_out = core
        .rejected
        .known(req.session_id.as_deref(), &req.messages);
    loop {
        let last = Mutex::new(None);
        let sent = do_stream(
            ctx,
            core,
            ProviderFormat::Anthropic,
            req.session_id.as_deref().unwrap_or(""),
            |key| build_request(core, req, &left_out, key, stream, &last),
            "anthropic",
        )
        .await;
        match sent {
            Err(err)
                if refuses_thinking(&err)
                    && core.rejected.reject_all(&mut left_out, &req.messages) =>
            {
                tracing::warn!(
                    model = core.cfg.model_for(req),
                    "[llm] the endpoint refused earlier thinking; sending the request without it"
                );
            }
            sent => return sent,
        }
    }
}

/// Whether `err` is a 400 about the signed thinking of the history: made by another provider,
/// or for a conversation that changed since.
fn refuses_thinking(err: &LlmError) -> bool {
    err.as_http_status().is_some_and(|h| {
        h.status == 400
            && h.body.contains("thinking` block")
            && ["Invalid `", "cannot be modified", "different conversation"]
                .iter()
                .any(|reason| h.body.contains(reason))
    })
}

/// The request for `key`, reusing the body in `last` when it was encoded for the same identity.
fn build_request(
    core: &Core,
    req: &CompletionRequest,
    left_out: &LeftOut<'_>,
    key: &ResolvedKey,
    stream: bool,
    last: &Mutex<Option<WireBody>>,
) -> Result<BuiltRequest> {
    let identity = BodyIdentity::of(key);
    let mut last = last.lock().expect("no code panics while encoding a body");
    let body = match last.take() {
        Some(body) if body.identity == identity => last.insert(body),
        _ => last.insert(build_body(core, req, left_out, identity, stream)?),
    };

    let cc_version = body.identity.cc_version.as_deref();
    let oauth = cc_version.is_some();
    let base = core.cfg.base_url_str().trim_end_matches('/');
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
    let headers = build_headers(
        core,
        req,
        key,
        oauth,
        cc_version,
        body.thinking_enabled || body.has_effort,
        body.has_effort,
        body.cache_retention == CacheRetention::Long,
        accept,
    );
    Ok(BuiltRequest {
        url,
        headers,
        body: body.bytes.clone(),
        sent_cc_version: body.identity.cc_version.clone(),
    })
}

fn build_body(
    core: &Core,
    req: &CompletionRequest,
    left_out: &LeftOut<'_>,
    identity: BodyIdentity,
    stream: bool,
) -> Result<WireBody> {
    let cc_version = identity.cc_version.as_deref();
    let oauth = cc_version.is_some();
    let mut max_tokens = req.max_tokens.unwrap_or(8192);
    let tool_choice = (!req.tools.is_empty())
        .then_some(req.tool_choice.as_ref())
        .flatten();
    let forced_tool_choice = matches!(tool_choice, Some(ToolChoice::Any | ToolChoice::Tool(_)));

    let RequestThinking {
        profile,
        unified_level,
        legacy_effort: legacy_effort_raw,
    } = core.cfg.request_thinking(req)?;
    let model = core.cfg.model_for(req);
    let raw_req_thinking = req.thinking.as_deref().filter(|s| !s.is_empty());
    let raw_cfg_thinking = core.cfg.thinking_type.as_deref().filter(|s| !s.is_empty());
    // Some models answer a raw `disabled` with a 400: the profile knows what they take instead.
    let translated_off = raw_req_thinking.or(raw_cfg_thinking) == Some("disabled")
        && matches!(
            profile.resolve(ThinkingLevel::Off),
            ResolvedThinking::Enabled { .. } | ResolvedThinking::Off(DisablePolicy::BetweenTools)
        );

    let mut thinking_type_str: Option<String> = None;
    let mut thinking_budget: Option<u32> = None;
    let mut thinking_display: Option<&'static str> = None;
    let mut effort_str: Option<String> = None;
    let mut thinking_enabled = false;

    // Unified ThinkingLevel path (or legacy `reasoning_effort` alone when no raw `thinking` is set).
    let effective_unified = unified_level.or_else(|| {
        if raw_req_thinking.is_none() && raw_cfg_thinking.is_none() {
            legacy_effort_raw.and_then(|s| s.parse::<ThinkingLevel>().ok())
        } else {
            translated_off.then_some(ThinkingLevel::Off)
        }
    });

    if let Some(level) = effective_unified {
        let boost_headroom = unified_level.is_some() || translated_off;
        match profile.resolve(level) {
            ResolvedThinking::Unsupported => {}
            ResolvedThinking::Off(policy) => match policy {
                DisablePolicy::ThinkingDisabled => {
                    thinking_type_str = Some("disabled".to_owned());
                }
                DisablePolicy::BetweenTools => {
                    thinking_type_str = Some("between_tools".to_owned());
                }
                _ => {}
            },
            ResolvedThinking::Enabled {
                level: clamped,
                forced_floor,
            } => {
                if !forced_tool_choice {
                    let budget_est = profile.resolve_budget(
                        clamped,
                        req.thinking_budget_tokens,
                        req.thinking_budgets.as_ref(),
                        core.cfg.thinking_budgets.as_ref(),
                        &ANTHROPIC_DEFAULT_BUDGETS,
                    );
                    match profile.mode {
                        ThinkingControlMode::AnthropicAdaptive => {
                            thinking_type_str = Some("adaptive".to_owned());
                            thinking_enabled = true;
                            if profile.supports_display {
                                let hide = req.hide_thinking_summary || forced_floor;
                                thinking_display =
                                    Some(if hide { "omitted" } else { "summarized" });
                            }
                            effort_str =
                                Some(map_anthropic_adaptive_effort(&profile, clamped).to_owned());
                            if boost_headroom {
                                max_tokens = match req.max_tokens {
                                    Some(base) => adjust_max_tokens_for_thinking(
                                        Some(base),
                                        profile.model_max_tokens,
                                        budget_est,
                                    )
                                    .unwrap_or(base),
                                    None => max_tokens
                                        .max(budget_est.saturating_add(OUTPUT_FALLBACK_BUFFER))
                                        .min(profile.model_max_tokens.unwrap_or(u32::MAX)),
                                };
                            }
                        }
                        ThinkingControlMode::Budget
                        | ThinkingControlMode::AnthropicBudgetEffort
                        | ThinkingControlMode::Effort
                        | ThinkingControlMode::GoogleLevel => {
                            let mut budget = budget_est.max(ANTHROPIC_MIN_BUDGET);
                            if boost_headroom {
                                max_tokens = match req.max_tokens {
                                    Some(base) => adjust_max_tokens_for_thinking(
                                        Some(base),
                                        profile.model_max_tokens,
                                        budget,
                                    )
                                    .unwrap_or(base),
                                    None => max_tokens
                                        .max(budget.saturating_add(OUTPUT_FALLBACK_BUFFER))
                                        .min(profile.model_max_tokens.unwrap_or(u32::MAX)),
                                };
                            }
                            if let Some(cap) = profile.model_max_tokens
                                && max_tokens == cap
                                && max_tokens < budget.saturating_add(OUTPUT_FALLBACK_BUFFER)
                            {
                                budget = max_tokens.saturating_sub(OUTPUT_FALLBACK_BUFFER);
                            }
                            if budget < ANTHROPIC_MIN_BUDGET {
                                thinking_type_str = Some("disabled".to_owned());
                            } else {
                                if max_tokens <= budget {
                                    max_tokens = budget.saturating_add(1);
                                }
                                thinking_type_str = Some("enabled".to_owned());
                                thinking_budget = Some(budget);
                                thinking_display = req.hide_thinking_summary.then_some("omitted");
                                thinking_enabled = true;
                                if profile.mode == ThinkingControlMode::AnthropicBudgetEffort {
                                    effort_str = Some(
                                        map_anthropic_adaptive_effort(&profile, clamped).to_owned(),
                                    );
                                }
                            }
                        }
                        ThinkingControlMode::Unsupported => {}
                    }
                }
            }
        }
    } else {
        // Legacy raw pass-through path (preserves auth-gateway `/v1/messages` exact semantics).
        let raw_thinking_type = raw_req_thinking.or(raw_cfg_thinking).unwrap_or("");
        let thinking_type =
            if forced_tool_choice && matches!(raw_thinking_type, "enabled" | "adaptive") {
                ""
            } else {
                raw_thinking_type
            };
        thinking_enabled = matches!(thinking_type, "enabled" | "adaptive");
        if !thinking_type.is_empty() {
            thinking_type_str = Some(thinking_type.to_owned());
        }
        if thinking_type == "enabled" {
            let budget = match req.thinking_budget_tokens {
                Some(b) if b > 0 => b.max(ANTHROPIC_MIN_BUDGET),
                _ => max_tokens
                    .saturating_sub(1)
                    .clamp(ANTHROPIC_MIN_BUDGET, 10_000),
            };
            if max_tokens <= budget {
                max_tokens = budget.saturating_add(1);
            }
            thinking_budget = Some(budget);
        }
        if raw_thinking_type != "disabled"
            && let Some(e) = legacy_effort_raw
        {
            effort_str = Some(e.to_owned());
        }
    }

    let cache_retention = req
        .cache_retention
        .or(core.cfg.cache_retention)
        .unwrap_or(CacheRetention::Short);
    let cc = cache_control_value(cache_retention);

    let user_system = build_system(req, oauth, cc.as_ref());
    let mut system = Vec::new();
    if let Some(ver) = cc_version {
        system.push(SystemBlock {
            r#type: "text",
            text: create_billing_header(first_user_message_text(&req.messages), ver),
            cache_control: None,
        });
        // When user_system carries a static breakpoint after the identity block, Anthropic caches
        // both in one breakpoint; only anchor on the identity block when user_system has none.
        let user_has_bp = user_system.iter().any(|b| b.cache_control.is_some());
        system.push(SystemBlock {
            r#type: "text",
            text: CLAUDE_CODE_IDENTITY.to_owned(),
            cache_control: if user_has_bp { None } else { cc.clone() },
        });
    }
    system.extend(user_system);

    let thinks =
        thinking_enabled || (thinking_type_str.is_none() && claude_thinks_by_default(model));
    let wire_msgs = paired_for_wire(&req.messages);
    let mut messages = prepare_anthropic_messages(&wire_msgs, thinks, left_out);
    if oauth {
        for m in &mut messages {
            for b in &mut m.content {
                if let ContentBlock::ToolUse { name, .. } = b {
                    *name = encode_tool_name(name, true);
                }
            }
        }
    }

    let mut tools_vec: Vec<AnthropicTool<'_>> = req
        .tools
        .iter()
        .map(|t| AnthropicTool {
            name: encode_tool_name(&t.name, oauth),
            description: &t.description,
            input_schema: &t.input_schema,
            cache_control: None,
        })
        .collect();
    if let Some(cc_val) = &cc
        && let Some(last) = tools_vec.last_mut()
    {
        last.cache_control = Some(cc_val.clone());
    }
    let head_bps = system.iter().filter(|b| b.cache_control.is_some()).count()
        + tools_vec
            .iter()
            .filter(|t| t.cache_control.is_some())
            .count();
    let msg_budget = MAX_CACHE_BREAKPOINTS
        .saturating_sub(head_bps)
        .min(MAX_MESSAGE_BREAKPOINTS);
    let wire_messages = build_wire_messages(&messages, cc.as_ref(), msg_budget);
    let tools = (oauth || !tools_vec.is_empty()).then_some(tools_vec);

    let metadata = if oauth {
        Some(Metadata {
            user_id: build_oauth_metadata_user_id(req, identity.account_id.as_deref()),
        })
    } else {
        req.metadata_user_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|uid| Metadata {
                user_id: uid.to_owned(),
            })
    };

    let sampling = !thinks && !claude_fixes_sampling(model);
    let body_struct = AnthropicReq {
        model,
        system,
        messages: wire_messages,
        tools,
        tool_choice: tool_choice.map(|tc| encode_tool_choice(tc, oauth)),
        max_tokens,
        temperature: sampling.then_some(req.temperature).flatten(),
        top_p: sampling.then_some(req.top_p).flatten(),
        top_k: sampling.then_some(req.top_k).flatten(),
        stop_sequences: &req.stop,
        thinking: thinking_type_str.as_deref().map(|t| AnthropicThinking {
            r#type: t,
            budget_tokens: thinking_budget,
            display: thinking_display,
        }),
        output_config: effort_str.as_deref().map(|effort| Effort { effort }),
        metadata,
        stream,
    };

    let mut bytes = serde_json::to_vec(&body_struct)?;
    if oauth {
        patch_cch(&mut bytes);
    }

    Ok(WireBody {
        bytes: Bytes::from(bytes),
        thinking_enabled,
        has_effort: effort_str.is_some(),
        cache_retention,
        identity,
    })
}

fn cache_control_value(retention: CacheRetention) -> Option<Value> {
    match retention {
        CacheRetention::None => None,
        CacheRetention::Short => Some(json!({ "type": "ephemeral" })),
        CacheRetention::Long => Some(json!({ "type": "ephemeral", "ttl": "1h" })),
    }
}

fn is_cacheable_block(block: &ContentBlock) -> bool {
    matches!(
        block,
        ContentBlock::Text { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::ToolUse { .. }
            | ContentBlock::ToolResult { .. }
    )
}

fn build_wire_messages<'a>(
    messages: &'a [Message],
    cc: Option<&'a Value>,
    budget: usize,
) -> Vec<AnthropicMessage<'a>> {
    let mut marked: Vec<(usize, usize)> = Vec::with_capacity(budget);
    if cc.is_some() && budget > 0 {
        for (mi, msg) in messages.iter().enumerate().rev() {
            if marked.len() >= budget {
                break;
            }
            if let Some(bi) = msg.blocks().iter().rposition(is_cacheable_block) {
                marked.push((mi, bi));
            }
        }
    }
    messages
        .iter()
        .enumerate()
        .map(|(mi, msg)| {
            let content = msg
                .blocks()
                .iter()
                .enumerate()
                .map(|(bi, block)| AnthropicBlock {
                    block,
                    cache_control: if marked.contains(&(mi, bi)) { cc } else { None },
                })
                .collect();
            AnthropicMessage {
                role: &msg.role,
                content,
            }
        })
        .collect()
}

fn is_oauth_boilerplate_segment(seg: &str) -> bool {
    let trimmed = seg.trim();
    trimmed.starts_with(CLAUDE_BILLING_PREFIX) || trimmed == CLAUDE_CODE_IDENTITY
}

fn build_system(
    req: &CompletionRequest,
    strip_oauth_boilerplate: bool,
    cc: Option<&Value>,
) -> Vec<SystemBlock> {
    if req.system.is_empty() {
        return Vec::new();
    }
    let mut segments: Vec<String> = Vec::with_capacity(req.system.len());
    let mut boundary = req.dynamic_boundary.unwrap_or(0);
    for (idx, seg) in req.system.iter().enumerate() {
        if strip_oauth_boilerplate && is_oauth_boilerplate_segment(seg) {
            if idx < boundary {
                boundary = boundary.saturating_sub(1);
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
    if boundary == 0 || boundary >= segments.len() {
        let joined = join_system(&segments);
        if joined.is_empty() {
            return Vec::new();
        }
        return vec![block(joined, cc.cloned())];
    }
    let mut out = Vec::new();
    let head = join_system(&segments[..boundary]);
    if !head.is_empty() {
        out.push(block(head, cc.cloned()));
    }
    let tail = join_system(&segments[boundary..]);
    if !tail.is_empty() {
        out.push(block(tail, None));
    }
    out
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
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out: Vec<&str> = Vec::new();
    for b in base {
        let t = b.trim();
        if !t.is_empty() && !(strip_context_1m && t.starts_with("context-1m-")) && seen.insert(t) {
            out.push(t);
        }
    }
    for c in caller {
        for part in c.split(',') {
            let t = part.trim();
            if !t.is_empty()
                && !(strip_context_1m && t.starts_with("context-1m-"))
                && seen.insert(t)
            {
                out.push(t);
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
    long_cache_ttl: bool,
    accept: &str,
) -> HeaderMap {
    let mut h = HeaderMap::new();
    let caller_betas: Vec<&str> = req
        .extra_headers
        .get_all("anthropic-beta")
        .iter()
        .filter_map(|v| v.to_str().ok())
        .collect();

    for (k, v) in &req.extra_headers {
        // http::HeaderName is already guaranteed lowercase ASCII.
        let name = k.as_str();
        let skip = if oauth {
            matches!(
                name,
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
                name,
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
        if let Some(sid) = req.session_id.as_deref().filter(|s| !s.is_empty()) {
            insert_header(
                &mut h,
                HeaderName::from_static("x-claude-code-session-id"),
                sid,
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
        if long_cache_ttl {
            base_betas.push(EXTENDED_CACHE_TTL_BETA);
        }
        base_betas.push(FALLBACK_CREDIT_BETA);
        let merged = merge_betas(&base_betas, &caller_betas, true);
        insert_header(&mut h, HeaderName::from_static("anthropic-beta"), &merged);
    } else {
        insert_header(&mut h, HeaderName::from_static("x-api-key"), &key.token);
        insert_header(
            &mut h,
            HeaderName::from_static("anthropic-version"),
            core.cfg.api_version_str(),
        );
        let mut base_betas: Vec<&str> = Vec::new();
        if has_effort {
            base_betas.push(EFFORT_BETA);
        }
        if long_cache_ttl {
            base_betas.push(EXTENDED_CACHE_TTL_BETA);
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
            let (resp, used_key) = match send(&ctx, &core, &req, true).await {
                Ok(r) => r,
                Err(e) => { yield Err(e); return; }
            };
            let oauth = used_key.oauth || is_anthropic_oauth_token(&used_key.token);
            let mut scan = SseScanner::new(resp.body);
            let mut state = AnthropicStreamState::default();
            loop {
                let frame = match scan.next().await {
                    Ok(Some(f)) => f,
                    // Some compatible endpoints leave `message_stop` out.
                    Ok(None) if state.stopping => { yield Ok(StreamEvent::MessageStop); return; }
                    Ok(None) => { yield Err(LlmError::unexpected_eof("anthropic")); return; }
                    Err(e) => { yield Err(e); return; }
                };
                if frame.data.is_empty() {
                    continue;
                }
                match state.parse_frame(&frame.event, &frame.data, oauth) {
                    Err(e) => { yield Err(e); return; }
                    Ok(Some(ev)) => {
                        let stop = ev.is_stop();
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
    ) -> BoxFuture<'a, Result<Completion>> {
        Box::pin(async move {
            let (mut resp, used_key) = send(ctx, &self.0, &req, false).await?;
            let oauth = used_key.oauth || is_anthropic_oauth_token(&used_key.token);
            let raw = resp.read_all().await?;
            parse_response(&raw, oauth)
        })
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct AnthropicUsage {
    #[serde(deserialize_with = "de_null_default")]
    input_tokens: u64,
    #[serde(deserialize_with = "de_null_default")]
    output_tokens: u64,
    #[serde(deserialize_with = "de_null_default")]
    cache_read_input_tokens: u64,
    #[serde(deserialize_with = "de_null_default")]
    cache_creation_input_tokens: u64,
}

impl AnthropicUsage {
    fn norm(&self) -> Usage {
        Usage {
            input_tokens: self
                .input_tokens
                .saturating_add(self.cache_read_input_tokens)
                .saturating_add(self.cache_creation_input_tokens),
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
    let cut = s.floor_char_boundary(max);
    let mut out = String::with_capacity(cut + 3);
    out.push_str(&s[..cut]);
    out.push('…');
    out
}

/// Formats `prefix + truncate(raw, 500) + ")"`.
pub(crate) fn body_msg(prefix: &str, raw: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw);
    format!("{prefix}{})", truncate(&text, 500))
}

fn parse_response(raw: &[u8], oauth: bool) -> Result<Completion> {
    let r: AnthropicResponse = serde_json::from_slice(raw).map_err(|e| {
        let msg = body_msg(&format!("anthropic: decode response: {e} (body: "), raw);
        LlmError::Json(e).with_context(msg)
    })?;
    if r.error.is_some() || r.r#type == "error" {
        let msg = r
            .error
            .map_or_else(|| "error response".to_owned(), |e| e.message);
        return Err(LlmError::provider("anthropic", msg));
    }
    let usage = r
        .usage
        .as_ref()
        .map(AnthropicUsage::norm)
        .unwrap_or_default();
    let mut blocks = Vec::with_capacity(r.content.len());
    for b in r.content {
        match b.r#type.as_str() {
            "text" if !b.text.is_empty() => blocks.push(ContentBlock::text(b.text)),
            "thinking" => blocks.push(ContentBlock::thinking(b.thinking, b.signature)),
            "redacted_thinking" => blocks.push(ContentBlock::redacted_thinking(b.data)),
            "tool_use" => blocks.push(ContentBlock::tool_use(
                b.id,
                decode_tool_name(b.name, oauth),
                Some(b.input.unwrap_or_else(empty_raw_json)),
            )),
            _ => {}
        }
    }
    Ok(Completion {
        message: Message::new(Role::Assistant, blocks),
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
    tool_index_by_block: HashMap<i64, usize>,
    next_tool_index: usize,
    active_unindexed_tool: Option<usize>,
    /// The last event ended a thinking block with its signature.
    signed_thinking: bool,
    /// Output tokens reported so far.
    output_tokens: u64,
    /// A stop reason arrived: the answer is complete.
    stopping: bool,
}

impl AnthropicStreamState {
    fn parse_frame(&mut self, event: &str, data: &str, oauth: bool) -> Result<Option<StreamEvent>> {
        let f = match serde_json::from_str::<Frame>(data) {
            Ok(f) => f,
            Err(_) => {
                if event == "error" {
                    return Err(LlmError::provider("anthropic", data.trim()));
                }
                return Ok(None);
            }
        };
        let kind = if f.r#type.is_empty() {
            event
        } else {
            f.r#type.as_str()
        };
        let after_signature = self.signed_thinking;
        if matches!(kind, "content_block_start" | "content_block_delta") {
            self.signed_thinking = f.delta.r#type == "signature_delta";
        }
        Ok(match kind {
            "message_start" => f.message.usage.map(|u| {
                let mut usage = u.norm();
                usage.output_tokens = 0;
                StreamEvent::MessageStart { usage }
            }),
            "content_block_start" => match f.content_block.r#type.as_str() {
                "tool_use" => {
                    let tool_index = self.next_tool_index;
                    self.next_tool_index += 1;
                    if let Some(block_idx) = f.index {
                        self.tool_index_by_block.insert(block_idx, tool_index);
                    }
                    self.active_unindexed_tool = Some(tool_index);
                    Some(StreamEvent::ToolUseStart {
                        index: tool_index,
                        id: f.content_block.id,
                        name: decode_tool_name(f.content_block.name, oauth),
                    })
                }
                "redacted_thinking" => {
                    if let Some(block_idx) = f.index {
                        self.tool_index_by_block.remove(&block_idx);
                    }
                    self.active_unindexed_tool = None;
                    Some(StreamEvent::RedactedThinking(f.content_block.data))
                }
                kind => {
                    if let Some(block_idx) = f.index {
                        self.tool_index_by_block.remove(&block_idx);
                    }
                    self.active_unindexed_tool = None;
                    // Tells two signatures without text between them apart.
                    (kind == "thinking" && after_signature)
                        .then(|| StreamEvent::ThinkingDelta(String::new()))
                }
            },
            "content_block_delta" => match f.delta.r#type.as_str() {
                "text_delta" => Some(StreamEvent::TextDelta(f.delta.text)),
                "thinking_delta" => Some(StreamEvent::ThinkingDelta(f.delta.thinking)),
                "signature_delta" => Some(StreamEvent::ThinkingSignature(f.delta.signature)),
                "input_json_delta" => {
                    let tool_index = match f.index {
                        Some(block_idx) => self.tool_index_by_block.get(&block_idx).copied(),
                        None => self.active_unindexed_tool,
                    };
                    tool_index.map(|index| StreamEvent::ToolInputJson {
                        index,
                        partial_json: f.delta.partial_json,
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
            "message_delta" => {
                let mut usage = f
                    .usage
                    .as_ref()
                    .map(AnthropicUsage::norm)
                    .unwrap_or_default();
                // The API reports the count so far, `StreamEvent` carries the increment.
                let total = usage.output_tokens.max(self.output_tokens);
                usage.output_tokens = total - self.output_tokens;
                self.output_tokens = total;
                self.stopping |= !f.delta.stop_reason.is_empty();
                Some(StreamEvent::MessageDelta {
                    stop_reason: (!f.delta.stop_reason.is_empty()).then_some(f.delta.stop_reason),
                    usage,
                })
            }
            "message_stop" => Some(StreamEvent::MessageStop),
            "error" => {
                let msg = match f.error {
                    Some(e) if !e.r#type.is_empty() && !e.message.is_empty() => {
                        format!("{}: {}", e.r#type, e.message)
                    }
                    Some(e) if !e.message.is_empty() => e.message,
                    Some(e) if !e.r#type.is_empty() => e.r#type,
                    _ => "stream error".to_owned(),
                };
                return Err(LlmError::provider("anthropic", msg));
            }
            _ => None,
        })
    }
}

fn is_valid_anthropic_thinking(b: &ContentBlock, left_out: &LeftOut<'_>) -> bool {
    match b {
        ContentBlock::Thinking { signature, .. } => {
            let sig = signature.trim();
            !sig.is_empty()
                && sig != "reasoning_content"
                && !sig.starts_with('{')
                && !left_out.contains(signature)
        }
        ContentBlock::RedactedThinking { data } => !data.is_empty() && !left_out.contains(data),
        _ => false,
    }
}

fn sanitize_anthropic_block(
    b: ContentBlock,
    hoisted: &mut Vec<ContentBlock>,
) -> Option<ContentBlock> {
    match b {
        ContentBlock::Text { text } if text.is_empty() => None,
        ContentBlock::ToolUse {
            id, name, input, ..
        } => {
            let raw = input
                .as_deref()
                .map_or_else(empty_raw_json, |r| raw_json_or_empty(r.get()));
            Some(ContentBlock::ToolUse {
                id,
                name,
                input: Some(raw),
                thought_signature: String::new(),
            })
        }
        ContentBlock::ToolResult {
            tool_use_id,
            content,
            is_error,
        } => {
            let mut clean = Vec::with_capacity(content.len());
            for child in content {
                match child {
                    ContentBlock::Text { ref text } if text.is_empty() => {}
                    ContentBlock::Image { .. } if is_error => hoisted.push(child),
                    other => clean.push(other),
                }
            }
            if is_error && clean.is_empty() {
                clean.push(ContentBlock::text(
                    "(tool returned an error with no details)",
                ));
            }
            Some(ContentBlock::ToolResult {
                tool_use_id,
                content: clean,
                is_error,
            })
        }
        other => Some(other),
    }
}

fn filter_thinking_blocks(
    msgs: &[Message],
    keep_thinking: bool,
    left_out: &LeftOut<'_>,
) -> Vec<Message> {
    msgs.iter()
        .filter_map(|m| {
            let mut hoisted = Vec::new();
            let mut content: Vec<ContentBlock> = Vec::with_capacity(m.blocks().len());
            for b in m.blocks() {
                if b.is_thinking() {
                    if keep_thinking && is_valid_anthropic_thinking(b, left_out) {
                        content.push(b.clone());
                    }
                    continue;
                }
                if let Some(clean) = sanitize_anthropic_block(b.clone(), &mut hoisted) {
                    content.push(clean);
                }
            }
            content.extend(hoisted);
            (!content.is_empty()).then(|| Message::new(m.role.clone(), content))
        })
        .collect()
}

fn merge_adjacent_same_role(msgs: Vec<Message>) -> Vec<Message> {
    let mut out: Vec<Message> = Vec::with_capacity(msgs.len());
    for m in msgs {
        if let Some(last) = out.last_mut()
            && last.role == m.role
        {
            last.content.extend(m.content);
            continue;
        }
        out.push(m);
    }
    out
}

/// The history as the Messages API takes it. Blocks keep their order: the API answers thinking
/// that was moved with a 400.
fn prepare_anthropic_messages(
    msgs: &[Message],
    keep_thinking: bool,
    left_out: &LeftOut<'_>,
) -> Vec<Message> {
    merge_adjacent_same_role(filter_thinking_blocks(msgs, keep_thinking, left_out))
}

#[cfg(test)]
mod tests {
    use futures::StreamExt as _;

    use super::*;
    use crate::context::{HttpClient, Request, RoundTripper};
    use crate::credentials::{CredentialResolver, KeyAttempt};
    use crate::provider::{ProviderConfig, RetryPolicy};
    use crate::types::ToolSchema;

    #[test]
    fn filter_and_merge() {
        let think = ContentBlock::thinking("only thinking", "valid-sig");
        let unsigned = ContentBlock::thinking("unsigned", "");
        let synthetic = ContentBlock::thinking("chat", "reasoning_content");
        let responses_json = ContentBlock::thinking("resp", r#"{"type":"reasoning","id":"rs_1"}"#);
        let msgs = vec![
            Message::user_text("hi"),
            Message::new(
                Role::Assistant,
                vec![think.clone(), unsigned, synthetic, responses_json],
            ),
            Message::new(Role::Assistant, vec![]),
            Message::user_text("bye"),
        ];
        let none = LeftOut::default();
        assert_eq!(filter_thinking_blocks(&msgs, false, &none).len(), 2);
        let kept = filter_thinking_blocks(&msgs, true, &none);
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[1].blocks().len(), 1);
        assert!(matches!(
            &kept[1].blocks()[0],
            ContentBlock::Thinking { signature, .. } if signature == "valid-sig"
        ));
        let merged_think = prepare_anthropic_messages(
            &[
                Message::new(Role::Assistant, vec![ContentBlock::text("first")]),
                Message::new(Role::User, vec![ContentBlock::text("")]),
                Message::new(Role::Assistant, vec![think, ContentBlock::text("second")]),
            ],
            true,
            &none,
        );
        assert_eq!(merged_think.len(), 1);
        assert!(merged_think[0].blocks()[1].is_thinking());
        let history = vec![
            Message::new(Role::Assistant, vec![ContentBlock::text("calling")]),
            Message::new(
                Role::User,
                vec![ContentBlock::tool_result_text("c1", "file.txt", false)],
            ),
            Message::new(Role::Assistant, vec![]),
            Message::user_text("continue"),
        ];
        let merged = merge_adjacent_same_role(filter_thinking_blocks(&history, false, &none));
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
        ) -> BoxFuture<'a, Result<Response>> {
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
        let p = ProviderConfig {
            format: ProviderFormat::Anthropic,
            base_url: Some("https://api.anthropic.com".into()),
            api_key: Some("sk-ant-oat01-secret".into()),
            model: "claude-sonnet-4-5".into(),
            http_client: Some(HttpClient::new(transport)),
            ..ProviderConfig::default()
        }
        .build()
        .unwrap();

        let mut extra = HeaderMap::new();
        extra.insert(
            HeaderName::from_static("anthropic-beta"),
            HeaderValue::from_static("context-1m-2025-08-07,custom-beta-1"),
        );
        let req = CompletionRequest {
            system: vec!["My system prompt".into()],
            messages: vec![Message::user_text("hello world from noruma test")],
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
            session_id: Some("sess-123".into()),
            extra_headers: extra,
            ..Default::default()
        };

        let mut stream = p.stream(&Ctx::background(), req);
        let mut events = Vec::new();
        while let Some(ev) = stream.next().await {
            events.push(ev.unwrap());
        }
        assert!(matches!(
            &events[0],
            StreamEvent::ToolUseStart { name, .. } if name == "Read"
        ));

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
        ) -> BoxFuture<'a, Result<Option<ResolvedKey>>> {
            let next = match attempt {
                KeyAttempt::Initial
                | KeyAttempt::AfterFailure {
                    last_chance: true, ..
                } => {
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
        let p = ProviderConfig {
            format: ProviderFormat::Anthropic,
            base_url: Some("https://api.anthropic.com".into()),
            model: "claude-sonnet-4-5".into(),
            credentials: Some(resolver),
            http_client: Some(HttpClient::new(transport)),
            retries: RetryPolicy::Disabled,
            ..ProviderConfig::default()
        }
        .build()
        .unwrap();

        let comp = p
            .complete(
                &Ctx::background(),
                CompletionRequest {
                    messages: vec![Message::user_text("hi")],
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
        let p = ProviderConfig {
            format: ProviderFormat::Anthropic,
            base_url: Some("https://api.anthropic.com".into()),
            api_key: Some("sk-ant-oat01-test".into()),
            model: "claude-sonnet-4-6".into(),
            http_client: Some(HttpClient::new(transport)),
            ..ProviderConfig::default()
        }
        .build()
        .unwrap();

        let think_block = ContentBlock::thinking("hmm", "sig");
        let req_adaptive = CompletionRequest {
            messages: vec![
                Message::user_text("hi"),
                Message::new(Role::Assistant, vec![think_block, ContentBlock::text("ok")]),
                Message::user_text("next"),
            ],
            thinking: Some("adaptive".into()),
            temperature: Some(0.5),
            ..Default::default()
        };
        let _ = p.complete(&Ctx::background(), req_adaptive).await.unwrap();

        let req_disabled = CompletionRequest {
            messages: vec![Message::user_text("hi")],
            thinking: Some("disabled".into()),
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
        assert!(matches!(e1, StreamEvent::ToolUseStart { index: 0, .. }));
        assert!(matches!(d1, StreamEvent::ToolInputJson { index: 0, .. }));
        assert!(matches!(e2, StreamEvent::ToolUseStart { index: 1, .. }));
        assert!(matches!(d2, StreamEvent::ToolInputJson { index: 1, .. }));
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
        let blocks = build_system(&req, true, None);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].text, "Real user system prompt");
    }

    fn count_cache_controls(v: &Value) -> usize {
        let mut n = 0;
        if let Some(arr) = v.get("system").and_then(Value::as_array) {
            n += arr
                .iter()
                .filter(|b| b.get("cache_control").is_some())
                .count();
        }
        if let Some(arr) = v.get("tools").and_then(Value::as_array) {
            n += arr
                .iter()
                .filter(|t| t.get("cache_control").is_some())
                .count();
        }
        if let Some(arr) = v.get("messages").and_then(Value::as_array) {
            for m in arr {
                if let Some(blocks) = m.get("content").and_then(Value::as_array) {
                    n += blocks
                        .iter()
                        .filter(|b| b.get("cache_control").is_some())
                        .count();
                }
            }
        }
        n
    }

    /// A request exercising every body field that depends on the credential kind.
    fn wire_request() -> CompletionRequest {
        CompletionRequest {
            system: vec!["static rules".into(), "dynamic notes".into()],
            dynamic_boundary: Some(1),
            messages: vec![
                Message::user_text("find the \"bug\" in src/a.rs"),
                Message::new(
                    Role::Assistant,
                    vec![
                        ContentBlock::thinking("hmm", "sig-1"),
                        ContentBlock::tool_use(
                            "t1",
                            "Read",
                            Some(raw_json_or_empty(
                                r#"{ "path": "src/a.rs",  "limit": 1.50 }"#,
                            )),
                        ),
                    ],
                ),
                Message::new(
                    Role::User,
                    vec![ContentBlock::tool_result_text("t1", "line\t1\n", false)],
                ),
            ],
            tools: vec![
                ToolSchema {
                    name: "Read".into(),
                    description: "read a file".into(),
                    ..Default::default()
                },
                ToolSchema {
                    name: "web_search".into(),
                    description: "search".into(),
                    ..Default::default()
                },
            ],
            thinking_level: Some(ThinkingLevel::High),
            max_tokens: Some(4096),
            cache_retention: Some(CacheRetention::Long),
            session_id: Some("sess-1".into()),
            ..Default::default()
        }
    }

    fn test_core(model: &str) -> Core {
        Core {
            cfg: ProviderConfig {
                base_url: Some("https://api.anthropic.com".into()),
                model: model.into(),
                ..ProviderConfig::default()
            },
            client: HttpClient::new(Arc::new(ScriptedTransport {
                seen: Arc::default(),
                replies: Mutex::default(),
            })),
            limiter: None,
            rejected: Default::default(),
        }
    }

    fn wire_key(token: &str, account_id: Option<&str>) -> ResolvedKey {
        ResolvedKey {
            token: token.into(),
            credential_id: None,
            account_id: account_id.map(str::to_owned),
            oauth: false,
        }
    }

    #[tokio::test]
    async fn transient_retries_resend_the_bytes_a_fresh_encoding_has() {
        for token in ["sk-ant-api03-test", "sk-ant-oat01-test"] {
            let ok = br#"{"type":"message","content":[{"type":"text","text":"ok"}]}"#;
            let seen = Arc::new(Mutex::new(Vec::new()));
            let mut core = test_core("claude-sonnet-4-6");
            core.cfg.api_key = Some(token.into());
            core.cfg.retry_interval = Some(std::time::Duration::from_nanos(1));
            core.client = HttpClient::new(Arc::new(ScriptedTransport {
                seen: Arc::clone(&seen),
                replies: Mutex::new(vec![
                    (503, HeaderMap::new(), b"overloaded".to_vec()),
                    (529, HeaderMap::new(), b"overloaded".to_vec()),
                    (200, HeaderMap::new(), ok.to_vec()),
                ]),
            }));
            AnthropicProvider::new(core)
                .complete(&Ctx::background(), wire_request())
                .await
                .unwrap();

            let fresh = build_request(
                &test_core("claude-sonnet-4-6"),
                &wire_request(),
                &LeftOut::default(),
                &wire_key(token, None),
                false,
                &Mutex::new(None),
            )
            .unwrap();
            let sent = seen.lock().unwrap();
            assert_eq!(sent.len(), 3);
            for r in sent.iter() {
                assert_eq!(r.body, fresh.body);
                assert_eq!(r.header, fresh.headers);
                assert_eq!(r.body.as_ptr(), sent[0].body.as_ptr(), "encoded again");
            }
        }
    }

    #[test]
    fn a_body_is_reused_only_for_the_identity_it_was_encoded_for() {
        let core = test_core("claude-sonnet-4-6");
        let build = |key: &ResolvedKey, last: &Mutex<Option<WireBody>>| {
            build_request(&core, &wire_request(), &LeftOut::default(), key, true, last).unwrap()
        };
        let last = Mutex::new(None);
        let first = build(&wire_key("sk-ant-oat01-a", Some("acct-1")), &last);

        let refreshed = build(&wire_key("sk-ant-oat01-b", Some("acct-1")), &last);
        assert_eq!(refreshed.body.as_ptr(), first.body.as_ptr());
        assert_ne!(refreshed.headers, first.headers, "the new token is sent");

        for key in [
            wire_key("sk-ant-oat01-c", Some("acct-2")),
            wire_key("sk-ant-api03-d", Some("acct-2")),
        ] {
            let got = build(&key, &last);
            assert_eq!(got.body, build(&key, &Mutex::new(None)).body);
            assert_ne!(got.body, first.body);
        }

        // An adopted Claude Code version changes the billing header and its hash.
        let key = wire_key("sk-ant-oat01-a", Some("acct-1"));
        let mut old = BodyIdentity::of(&key);
        old.cc_version = Some("1.0.0".into());
        let old = build_body(&core, &wire_request(), &LeftOut::default(), old, true).unwrap();
        let old_bytes = old.bytes.clone();
        let got = build(&key, &Mutex::new(Some(old)));
        assert_ne!(got.body, old_bytes);
        assert_eq!(got.body, first.body);
    }

    #[tokio::test]
    async fn cache_breakpoints_cover_tools_system_and_messages_within_four() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let ok_body = br#"{"type":"message","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":2}}"#;
        let transport = Arc::new(ScriptedTransport {
            seen: Arc::clone(&seen),
            replies: Mutex::new(vec![
                (200, HeaderMap::new(), ok_body.to_vec()),
                (200, HeaderMap::new(), ok_body.to_vec()),
                (200, HeaderMap::new(), ok_body.to_vec()),
            ]),
        });
        let p = ProviderConfig {
            format: ProviderFormat::Anthropic,
            base_url: Some("https://api.anthropic.com".into()),
            api_key: Some("sk-ant-api03-test".into()),
            model: "claude-sonnet-4-6".into(),
            http_client: Some(HttpClient::new(transport)),
            ..ProviderConfig::default()
        }
        .build()
        .unwrap();

        let base_req = CompletionRequest {
            system: vec!["static".into(), "dynamic".into()],
            dynamic_boundary: Some(1),
            tools: vec![
                ToolSchema {
                    name: "Read".into(),
                    description: "r".into(),
                    ..Default::default()
                },
                ToolSchema {
                    name: "Bash".into(),
                    description: "b".into(),
                    ..Default::default()
                },
            ],
            messages: vec![
                Message::user_text("u1"),
                Message::new(
                    Role::Assistant,
                    vec![
                        ContentBlock::thinking("hmm", "sig-1"),
                        ContentBlock::text("a1"),
                    ],
                ),
                Message::user_text("u2"),
                Message::new(
                    Role::Assistant,
                    vec![ContentBlock::thinking("only thinking", "sig-2")],
                ),
                Message::user_text("u3"),
            ],
            thinking: Some("enabled".into()),
            ..Default::default()
        };

        // 1. Default Short retention: 1 tool + 1 static system + 2 message breakpoints = 4.
        p.complete(&Ctx::background(), base_req.clone())
            .await
            .unwrap();
        // 2. Long retention adds ttl=1h and beta header.
        let mut long_req = base_req.clone();
        long_req.cache_retention = Some(CacheRetention::Long);
        p.complete(&Ctx::background(), long_req).await.unwrap();
        // 3. None retention removes every breakpoint.
        let mut none_req = base_req;
        none_req.cache_retention = Some(CacheRetention::None);
        p.complete(&Ctx::background(), none_req).await.unwrap();

        let sent = seen.lock().unwrap();
        assert_eq!(sent.len(), 3);

        let b0: Value = serde_json::from_slice(&sent[0].body).unwrap();
        assert_eq!(count_cache_controls(&b0), 4);
        assert!(b0["tools"][0].get("cache_control").is_none());
        assert_eq!(
            b0["tools"][1]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert_eq!(
            b0["system"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert!(b0["system"][1].get("cache_control").is_none());
        // Message 4 (u3) and Message 2 (u2) get breakpoints; Message 3 (thinking-only) is skipped.
        assert_eq!(
            b0["messages"][4]["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert!(
            b0["messages"][3]["content"][0]
                .get("cache_control")
                .is_none()
        );
        assert_eq!(
            b0["messages"][2]["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );

        let b1: Value = serde_json::from_slice(&sent[1].body).unwrap();
        assert_eq!(count_cache_controls(&b1), 4);
        assert_eq!(
            b1["tools"][1]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
        let beta1 = sent[1]
            .header
            .get("anthropic-beta")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(beta1.contains(EXTENDED_CACHE_TTL_BETA));

        let b2: Value = serde_json::from_slice(&sent[2].body).unwrap();
        assert_eq!(count_cache_controls(&b2), 0);
    }
}
