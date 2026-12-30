//! Native Google Gemini Generative Language API (`v1beta`) provider adapter.
//!
//! Speaks directly to `{base_url}/models/{model}:streamGenerateContent?alt=sse` (streaming)
//! and `{base_url}/models/{model}:generateContent` (non-streaming), handling native
//! `systemInstruction`, multimodal `inlineData`/`fileData`, `functionDeclarations` +
//! `functionCall`/`functionResponse`, Gemini `thought`/`thoughtSignature` replay,
//! `thinkingConfig` (`thinkingLevel` / `thinkingBudget`), `cachedContent`, and `usageMetadata`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bytes::Bytes;
use futures::future::BoxFuture;
use http::HeaderMap;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::anthropic::body_msg;
use crate::boundary::paired_for_wire;
use crate::context::{BoxStream, Ctx, Response};
use crate::credentials::ResolvedKey;
use crate::error::{LlmError, Result};
use crate::openai::wait_after_empty;
use crate::provider::{Completion, Core, Provider, RequestThinking, join_system};
use crate::rejected::LeftOut;
use crate::retry::{BuiltRequest, do_stream};
use crate::sse::SseScanner;
use crate::thinking::{
    DisablePolicy, GOOGLE_DEFAULT_BUDGETS, MIN_OUTPUT_TOKENS, ResolvedThinking,
    ThinkingControlMode, ThinkingLevel, adjust_max_tokens_for_thinking, map_google_thinking_level,
};
use crate::types::synth_suffix;
use crate::types::{
    CompletionRequest, ContentBlock, JsonObject, Message, ProviderFormat, Role, StreamEvent,
    ToolChoice, Usage, de_null_default, empty_raw_json, raw_json_or_empty,
};

/// Default Google Generative Language API base URL.
pub const GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Sentinel accepted by Gemini 3+ when replaying unsigned cross-provider tool calls.
pub const SKIP_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";

pub(crate) struct GeminiProvider(Arc<Core>);

impl GeminiProvider {
    pub(crate) fn new(core: Core) -> Self {
        Self(Arc::new(core))
    }
}

// ---------------------------------------------------------------- wire request types

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiRequest {
    contents: Vec<GeminiContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<GeminiContent>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<GeminiToolDecl>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_config: Option<GeminiToolConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generation_config: Option<GeminiGenerationConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cached_content: Option<String>,
}

#[derive(Serialize, Default, Clone)]
struct GeminiContent {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    parts: Vec<GeminiPart>,
}

#[derive(Serialize, Default, Clone)]
#[serde(rename_all = "camelCase")]
struct GeminiPart {
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thought: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thought_signature: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    inline_data: Option<GeminiInlineData>,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_data: Option<GeminiFileData>,
    #[serde(skip_serializing_if = "Option::is_none")]
    function_call: Option<GeminiFunctionCallOut>,
    #[serde(skip_serializing_if = "Option::is_none")]
    function_response: Option<GeminiFunctionResponseOut>,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct GeminiInlineData {
    mime_type: String,
    data: String,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct GeminiFileData {
    file_uri: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    mime_type: Option<String>,
}

#[derive(Serialize, Clone)]
struct GeminiFunctionCallOut {
    name: String,
    args: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
}

#[derive(Serialize, Clone)]
struct GeminiFunctionResponseOut {
    name: String,
    response: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    parts: Vec<GeminiPart>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiToolDecl {
    function_declarations: Vec<GeminiFunctionDecl>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiFunctionDecl {
    name: String,
    description: String,
    parameters_json_schema: Value,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiToolConfig {
    function_calling_config: GeminiFunctionCallingConfig,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiFunctionCallingConfig {
    mode: &'static str,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    allowed_function_names: Vec<String>,
}

#[derive(Serialize, Default)]
#[serde(rename_all = "camelCase")]
struct GeminiGenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    stop_sequences: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_config: Option<GeminiThinkingConfig>,
}

impl GeminiGenerationConfig {
    fn is_empty(&self) -> bool {
        self.max_output_tokens.is_none()
            && self.temperature.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.stop_sequences.is_empty()
            && self.thinking_config.is_none()
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiThinkingConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    include_thoughts: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_budget: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_level: Option<String>,
}

// ---------------------------------------------------------------- wire response types

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct GeminiResponse {
    #[serde(deserialize_with = "de_null_default")]
    candidates: Vec<GeminiCandidate>,
    usage_metadata: Option<GeminiUsage>,
    prompt_feedback: Option<GeminiPromptFeedback>,
    error: Option<GeminiErrorBody>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct GeminiCandidate {
    content: Option<GeminiRespContent>,
    #[serde(deserialize_with = "de_null_default")]
    finish_reason: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct GeminiRespContent {
    #[serde(deserialize_with = "de_null_default")]
    parts: Vec<GeminiRespPart>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct GeminiRespPart {
    text: Option<String>,
    thought: Option<bool>,
    #[serde(deserialize_with = "de_null_default")]
    thought_signature: String,
    function_call: Option<GeminiFunctionCallIn>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct GeminiFunctionCallIn {
    #[serde(deserialize_with = "de_null_default")]
    name: String,
    args: Option<Value>,
    #[serde(deserialize_with = "de_null_default")]
    id: String,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct GeminiUsage {
    #[serde(deserialize_with = "de_null_default")]
    prompt_token_count: u64,
    #[serde(deserialize_with = "de_null_default")]
    candidates_token_count: u64,
    #[serde(deserialize_with = "de_null_default")]
    thoughts_token_count: u64,
    #[serde(deserialize_with = "de_null_default")]
    total_token_count: u64,
    #[serde(deserialize_with = "de_null_default")]
    cached_content_token_count: u64,
}

impl GeminiUsage {
    fn norm(&self) -> Usage {
        let output = self
            .candidates_token_count
            .saturating_add(self.thoughts_token_count);
        let prompt = if self.prompt_token_count > 0 {
            self.prompt_token_count
        } else {
            self.total_token_count.saturating_sub(output)
        };
        let cache_read = self.cached_content_token_count.min(prompt);
        Usage {
            input_tokens: prompt,
            output_tokens: output,
            cache_read_tokens: cache_read,
            cache_write_tokens: 0,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct GeminiPromptFeedback {
    #[serde(deserialize_with = "de_null_default")]
    block_reason: String,
    #[serde(deserialize_with = "de_null_default")]
    block_reason_message: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct GeminiErrorBody {
    code: Option<i64>,
    #[serde(deserialize_with = "de_null_default")]
    message: String,
    #[serde(deserialize_with = "de_null_default")]
    status: String,
}

impl GeminiErrorBody {
    fn format(&self) -> String {
        match (self.code, !self.status.is_empty(), !self.message.is_empty()) {
            (Some(c), true, true) => format!("({c} {}) {}", self.status, self.message),
            (None, true, true) => format!("({}) {}", self.status, self.message),
            (Some(c), false, true) => format!("({c}) {}", self.message),
            (_, _, true) => self.message.clone(),
            (Some(c), true, false) => format!("{c} {}", self.status),
            (None, true, false) => self.status.clone(),
            _ => "stream error".to_owned(),
        }
    }
}

// ---------------------------------------------------------------- helpers

fn normalize_model(model: &str) -> &str {
    let trimmed = model.trim();
    trimmed.strip_prefix("models/").unwrap_or(trimmed)
}

fn gemini_major_version(model: &str) -> Option<u32> {
    let lower = model.to_ascii_lowercase();
    let idx = lower.find("gemini-")?;
    let rest = &lower[idx + "gemini-".len()..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

fn is_gemini_3_or_newer(model: &str) -> bool {
    gemini_major_version(model).is_some_and(|major| major >= 3)
}

/// Validates standard base64 syntax (Google `TYPE_BYTES` requirement for `thoughtSignature`).
fn is_valid_base64_signature(sig: &str) -> bool {
    let b = sig.as_bytes();
    if b.is_empty() || !b.len().is_multiple_of(4) {
        return false;
    }
    let pad = b.iter().rev().take_while(|&&c| c == b'=').count();
    if pad > 2 {
        return false;
    }
    b[..b.len() - pad]
        .iter()
        .all(|c| c.is_ascii_alphanumeric() || *c == b'+' || *c == b'/')
}

fn convert_image_part(source: &Value) -> Option<GeminiPart> {
    match source.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let mime_type = source
                .get("media_type")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("image/png")
                .to_owned();
            let data = source
                .get("data")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())?
                .to_owned();
            Some(GeminiPart {
                inline_data: Some(GeminiInlineData { mime_type, data }),
                ..Default::default()
            })
        }
        Some("url") => {
            let file_uri = source
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())?
                .to_owned();
            let mime_type = source
                .get("media_type")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            Some(GeminiPart {
                file_data: Some(GeminiFileData {
                    file_uri,
                    mime_type,
                }),
                ..Default::default()
            })
        }
        _ => None,
    }
}

fn sanitize_schema_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                if k == "$schema" {
                    continue;
                }
                out.insert(k.clone(), sanitize_schema_value(v));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sanitize_schema_value).collect()),
        other => other.clone(),
    }
}

fn sanitize_tool_schema(schema: &JsonObject) -> Value {
    if schema.is_empty() {
        return json!({ "type": "object", "properties": {} });
    }
    sanitize_schema_value(&Value::Object(schema.clone()))
}

fn resolve_gemini_thinking(
    core: &Core,
    req: &CompletionRequest,
    thinking: RequestThinking<'_>,
) -> (Option<GeminiThinkingConfig>, Option<u32>) {
    let RequestThinking {
        profile,
        unified_level,
        legacy_effort,
    } = thinking;
    let mut max_output_tokens = req.max_tokens;
    let thinking_type = req
        .thinking
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| core.cfg.thinking_type_str());
    let effort_str = legacy_effort.unwrap_or("");
    let explicit_budget = req.thinking_budget_tokens.filter(|&b| b > 0);

    let off_config = |policy: DisablePolicy| -> Option<GeminiThinkingConfig> {
        match policy {
            DisablePolicy::GoogleBudgetZero => Some(GeminiThinkingConfig {
                include_thoughts: Some(false),
                thinking_budget: Some(0),
                thinking_level: None,
            }),
            DisablePolicy::GoogleLowest => {
                let lowest = profile.lowest_effort().unwrap_or(ThinkingLevel::Minimal);
                Some(GeminiThinkingConfig {
                    include_thoughts: Some(false),
                    thinking_budget: None,
                    thinking_level: Some(map_google_thinking_level(lowest).to_owned()),
                })
            }
            _ => None,
        }
    };

    // Determine effective unified ThinkingLevel if set explicitly or via legacy fields.
    let parsed_legacy = if thinking_type == "disabled" || effort_str.eq_ignore_ascii_case("none") {
        Some(ThinkingLevel::Off)
    } else if !effort_str.is_empty() {
        effort_str.parse::<ThinkingLevel>().ok()
    } else {
        None
    };

    if let Some(level) = unified_level.or(parsed_legacy) {
        let boost_headroom = unified_level.is_some();
        match profile.resolve(level) {
            ResolvedThinking::Unsupported => return (None, max_output_tokens),
            ResolvedThinking::Off(policy) => return (off_config(policy), max_output_tokens),
            ResolvedThinking::Enabled {
                level: clamped,
                forced_floor,
            } => {
                let include_thoughts = Some(!forced_floor && !req.hide_thinking_summary);
                let use_level =
                    profile.mode == ThinkingControlMode::GoogleLevel && explicit_budget.is_none();
                let headroom = profile.resolve_budget(
                    clamped,
                    explicit_budget,
                    req.thinking_budgets.as_ref(),
                    core.cfg.thinking_budgets.as_ref(),
                    &GOOGLE_DEFAULT_BUDGETS,
                );
                if boost_headroom {
                    max_output_tokens = adjust_max_tokens_for_thinking(
                        max_output_tokens,
                        profile.model_max_tokens,
                        headroom,
                    );
                }
                if use_level {
                    return (
                        Some(GeminiThinkingConfig {
                            include_thoughts,
                            thinking_budget: None,
                            thinking_level: Some(map_google_thinking_level(clamped).to_owned()),
                        }),
                        max_output_tokens,
                    );
                }
                let mut budget = headroom;
                if let Some(max_out) = max_output_tokens
                    && max_out <= budget
                {
                    let shrunk = max_out.saturating_sub(MIN_OUTPUT_TOKENS);
                    if shrunk == 0 {
                        return (off_config(profile.disable), max_output_tokens);
                    }
                    budget = shrunk;
                }
                return (
                    Some(GeminiThinkingConfig {
                        include_thoughts,
                        thinking_budget: Some(budget),
                        thinking_level: None,
                    }),
                    max_output_tokens,
                );
            }
        }
    }

    // Fallback for raw `thinking: "enabled" | "adaptive"` or explicit `thinking_budget_tokens`
    // without an effort level.
    if matches!(thinking_type, "enabled" | "adaptive") || explicit_budget.is_some() {
        if profile.mode == ThinkingControlMode::Unsupported {
            return (None, max_output_tokens);
        }
        return (
            Some(GeminiThinkingConfig {
                include_thoughts: Some(!req.hide_thinking_summary),
                thinking_budget: explicit_budget,
                thinking_level: None,
            }),
            max_output_tokens,
        );
    }
    (None, max_output_tokens)
}

fn build_tool_config(tc: &ToolChoice) -> Option<GeminiToolConfig> {
    match tc {
        ToolChoice::Auto => None,
        ToolChoice::None => Some(GeminiToolConfig {
            function_calling_config: GeminiFunctionCallingConfig {
                mode: "NONE",
                allowed_function_names: Vec::new(),
            },
        }),
        ToolChoice::Any => Some(GeminiToolConfig {
            function_calling_config: GeminiFunctionCallingConfig {
                mode: "ANY",
                allowed_function_names: Vec::new(),
            },
        }),
        ToolChoice::Tool(name) => Some(GeminiToolConfig {
            function_calling_config: GeminiFunctionCallingConfig {
                mode: "ANY",
                allowed_function_names: vec![name.clone()],
            },
        }),
    }
}

fn convert_messages(msgs: &[Message], model: &str, left_out: &LeftOut<'_>) -> Vec<GeminiContent> {
    let usable = |sig: &str| is_valid_base64_signature(sig) && !left_out.contains(sig);
    let gemini_3_plus = is_gemini_3_or_newer(model);
    let mut contents: Vec<GeminiContent> = Vec::with_capacity(msgs.len());
    let mut call_names: HashMap<String, String> = HashMap::new();
    let mut call_ordinals: HashMap<String, usize> = HashMap::new();
    let mut next_ordinal = 0usize;

    let mut pending_tool_images: Vec<(Option<usize>, Vec<GeminiPart>)> = Vec::new();
    let flush_pending_images = |pending: &mut Vec<(Option<usize>, Vec<GeminiPart>)>,
                                out: &mut Vec<GeminiContent>| {
        if pending.is_empty() {
            return;
        }
        pending.sort_by_key(|(ord, _)| ord.unwrap_or(usize::MAX));
        let parts: Vec<GeminiPart> = pending.drain(..).flat_map(|(_, ps)| ps).collect();
        if !parts.is_empty() {
            out.push(GeminiContent {
                role: Some("user"),
                parts,
            });
        }
    };

    for m in msgs {
        if m.role.is_assistant() {
            flush_pending_images(&mut pending_tool_images, &mut contents);
            let mut parts: Vec<GeminiPart> = Vec::new();
            for b in m.blocks() {
                match b {
                    ContentBlock::Text { text } if !text.is_empty() => {
                        parts.push(GeminiPart {
                            text: Some(text.clone()),
                            ..Default::default()
                        });
                    }
                    ContentBlock::Thinking {
                        thinking,
                        signature,
                    } => {
                        let sig = usable(signature).then(|| signature.clone());
                        if thinking.trim().is_empty() && sig.is_none() {
                            continue;
                        }
                        parts.push(GeminiPart {
                            text: Some(thinking.clone()),
                            thought: Some(true),
                            thought_signature: sig,
                            ..Default::default()
                        });
                    }
                    ContentBlock::ToolUse {
                        id,
                        name,
                        input,
                        thought_signature,
                    } => {
                        if !id.is_empty() {
                            call_names.insert(id.clone(), name.clone());
                            call_ordinals.insert(id.clone(), next_ordinal);
                            next_ordinal += 1;
                        }
                        let args = input
                            .as_deref()
                            .and_then(|r| serde_json::from_str::<Value>(r.get()).ok())
                            .filter(Value::is_object)
                            .unwrap_or_else(|| json!({}));
                        let sig = if usable(thought_signature) {
                            Some(thought_signature.clone())
                        } else if gemini_3_plus {
                            Some(SKIP_THOUGHT_SIGNATURE.to_owned())
                        } else {
                            None
                        };
                        parts.push(GeminiPart {
                            thought_signature: sig,
                            function_call: Some(GeminiFunctionCallOut {
                                name: name.clone(),
                                args,
                                id: (!id.is_empty()).then(|| id.clone()),
                            }),
                            ..Default::default()
                        });
                    }
                    _ => {}
                }
            }
            if parts.is_empty() {
                continue;
            }
            if let Some(last) = contents.last_mut()
                && last.role == Some("model")
            {
                last.parts.extend(parts);
            } else {
                contents.push(GeminiContent {
                    role: Some("model"),
                    parts,
                });
            }
        } else if m.role.is_user() {
            let mut fn_resps: Vec<(Option<usize>, GeminiPart)> = Vec::new();
            let mut user_parts: Vec<GeminiPart> = Vec::new();

            for b in m.blocks() {
                match b {
                    ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    } => {
                        let name = call_names
                            .get(tool_use_id)
                            .cloned()
                            .unwrap_or_else(|| "unknown_tool".to_owned());
                        let ord = call_ordinals.get(tool_use_id).copied();
                        let mut text_chunks: Vec<&str> = Vec::new();
                        let mut img_parts: Vec<GeminiPart> = Vec::new();
                        for child in content {
                            match child {
                                ContentBlock::Text { text } if !text.is_empty() => {
                                    text_chunks.push(text.as_str());
                                }
                                ContentBlock::Image { source } => {
                                    if let Some(p) = convert_image_part(source) {
                                        img_parts.push(p);
                                    }
                                }
                                _ => {}
                            }
                        }
                        let text_out = if !text_chunks.is_empty() {
                            text_chunks.join("\n")
                        } else if !img_parts.is_empty() {
                            "(see attached image)".to_owned()
                        } else {
                            String::new()
                        };
                        let response = if *is_error {
                            json!({ "error": text_out })
                        } else {
                            json!({ "output": text_out })
                        };
                        let nested_parts = if gemini_3_plus {
                            std::mem::take(&mut img_parts)
                        } else {
                            if !img_parts.is_empty() {
                                let mut deferred = vec![GeminiPart {
                                    text: Some("Tool result image:".to_owned()),
                                    ..Default::default()
                                }];
                                deferred.extend(img_parts);
                                pending_tool_images.push((ord, deferred));
                            }
                            Vec::new()
                        };
                        fn_resps.push((
                            ord,
                            GeminiPart {
                                function_response: Some(GeminiFunctionResponseOut {
                                    name,
                                    response,
                                    id: (!tool_use_id.is_empty()).then(|| tool_use_id.clone()),
                                    parts: nested_parts,
                                }),
                                ..Default::default()
                            },
                        ));
                    }
                    ContentBlock::Text { text } if !text.is_empty() => {
                        user_parts.push(GeminiPart {
                            text: Some(text.clone()),
                            ..Default::default()
                        });
                    }
                    ContentBlock::Image { source } => {
                        if let Some(p) = convert_image_part(source) {
                            user_parts.push(p);
                        }
                    }
                    _ => {}
                }
            }

            if !fn_resps.is_empty() {
                let merge_into_prev = contents.last().is_some_and(|c| {
                    c.role == Some("user") && c.parts.iter().any(|p| p.function_response.is_some())
                });
                fn_resps.sort_by_key(|(ord, _)| ord.unwrap_or(usize::MAX));
                let parts: Vec<GeminiPart> = fn_resps.into_iter().map(|(_, p)| p).collect();
                if merge_into_prev {
                    if let Some(last) = contents.last_mut() {
                        last.parts.extend(parts);
                        last.parts.sort_by_key(|p| {
                            p.function_response
                                .as_ref()
                                .and_then(|fr| fr.id.as_deref())
                                .and_then(|id| call_ordinals.get(id).copied())
                                .unwrap_or(usize::MAX)
                        });
                    }
                } else {
                    contents.push(GeminiContent {
                        role: Some("user"),
                        parts,
                    });
                }
            }

            if !user_parts.is_empty() {
                flush_pending_images(&mut pending_tool_images, &mut contents);
                let merge_into_prev = contents.last().is_some_and(|c| {
                    c.role == Some("user") && c.parts.iter().all(|p| p.function_response.is_none())
                });
                if merge_into_prev {
                    if let Some(last) = contents.last_mut() {
                        last.parts.extend(user_parts);
                    }
                } else {
                    contents.push(GeminiContent {
                        role: Some("user"),
                        parts: user_parts,
                    });
                }
            }
        }
    }
    flush_pending_images(&mut pending_tool_images, &mut contents);
    contents
}

fn build_body(core: &Core, req: &CompletionRequest, left_out: &LeftOut<'_>) -> Result<Bytes> {
    let model = normalize_model(core.cfg.model_for(req));
    let system_text = join_system(&req.system);
    let system_instruction = (!system_text.is_empty()).then(|| GeminiContent {
        role: None,
        parts: vec![GeminiPart {
            text: Some(system_text),
            ..Default::default()
        }],
    });
    let tools = if req.tools.is_empty() {
        Vec::new()
    } else {
        vec![GeminiToolDecl {
            function_declarations: req
                .tools
                .iter()
                .map(|t| GeminiFunctionDecl {
                    name: t.name.clone(),
                    description: t.description.clone(),
                    parameters_json_schema: sanitize_tool_schema(&t.input_schema),
                })
                .collect(),
        }]
    };
    let tool_config = (!req.tools.is_empty())
        .then_some(req.tool_choice.as_ref())
        .flatten()
        .and_then(build_tool_config);

    let cached_content = match req.cached_content.as_deref() {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(LlmError::provider(
                    "gemini",
                    "cached_content must not be blank",
                ));
            }
            let mut incompatible = Vec::new();
            if system_instruction.is_some() {
                incompatible.push("systemInstruction");
            }
            if !tools.is_empty() {
                incompatible.push("tools");
            }
            if tool_config.is_some() {
                incompatible.push("toolConfig");
            }
            if !incompatible.is_empty() {
                return Err(LlmError::provider(
                    "gemini",
                    format!(
                        "cached_content cannot be combined with request-level {}",
                        incompatible.join(", ")
                    ),
                ));
            }
            Some(trimmed.to_owned())
        }
        None => None,
    };

    let (thinking_config, max_output_tokens) =
        resolve_gemini_thinking(core, req, core.cfg.request_thinking(req)?);
    let gen_cfg = GeminiGenerationConfig {
        max_output_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        stop_sequences: req.stop.clone(),
        thinking_config,
    };
    let generation_config = (!gen_cfg.is_empty()).then_some(gen_cfg);
    let wire_msgs = paired_for_wire(&req.messages);
    let contents = convert_messages(&wire_msgs, model, left_out);

    let body = GeminiRequest {
        contents,
        system_instruction,
        tools,
        tool_config,
        generation_config,
        cached_content,
    };
    Ok(Bytes::from(serde_json::to_vec(&body)?))
}

fn build_url(core: &Core, req: &CompletionRequest, stream: bool) -> String {
    let base = core.cfg.base_url_str().trim_end_matches('/');
    let model = normalize_model(core.cfg.model_for(req));
    if stream {
        format!("{base}/models/{model}:streamGenerateContent?alt=sse")
    } else {
        format!("{base}/models/{model}:generateContent")
    }
}

fn build_headers(req: &CompletionRequest, key: &ResolvedKey, accept: &str) -> HeaderMap {
    let mut h = HeaderMap::new();
    for (k, v) in &req.extra_headers {
        let name = k.as_str();
        if matches!(
            name,
            "authorization" | "x-goog-api-key" | "content-type" | "accept"
        ) {
            continue;
        }
        h.insert(k.clone(), v.clone());
    }
    h.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if let Ok(v) = HeaderValue::from_str(accept) {
        h.insert(ACCEPT, v);
    }
    if !key.token.is_empty() {
        if key.oauth {
            if let Ok(v) = HeaderValue::from_str(&format!("Bearer {}", key.token)) {
                h.insert(AUTHORIZATION, v);
            }
        } else if let Ok(v) = HeaderValue::from_str(&key.token) {
            h.insert(HeaderName::from_static("x-goog-api-key"), v);
        }
    }
    h
}

/// Sends `req`; when the endpoint refuses a thought signature of the history (another provider
/// made it), sends it again without the signatures.
async fn send(ctx: &Ctx, core: &Core, req: &CompletionRequest, stream: bool) -> Result<Response> {
    let url = build_url(core, req, stream);
    let accept = if stream {
        "text/event-stream"
    } else {
        "application/json"
    };
    let mut left_out = core
        .rejected
        .known(req.session_id.as_deref(), &req.messages);
    loop {
        let body = build_body(core, req, &left_out)?;
        let build = |key: &ResolvedKey| {
            Ok(BuiltRequest {
                url: url.clone(),
                headers: build_headers(req, key, accept),
                body: body.clone(),
                sent_cc_version: None,
            })
        };
        let sent = do_stream(
            ctx,
            core,
            ProviderFormat::Gemini,
            req.session_id.as_deref().unwrap_or(""),
            build,
            "gemini",
        )
        .await;
        match sent {
            Err(err)
                if refuses_signature(&err)
                    && core.rejected.reject_all(&mut left_out, &req.messages) =>
            {
                tracing::warn!(
                    model = core.cfg.model_for(req),
                    "[llm] the endpoint refused a thought signature; sending the request without"
                );
            }
            sent => return sent.map(|(resp, _)| resp),
        }
    }
}

/// Whether `err` is a 400 about a thought signature of the history.
fn refuses_signature(err: &LlmError) -> bool {
    err.as_http_status().is_some_and(|h| {
        let body = h.body.to_ascii_lowercase();
        h.status == 400
            && (body.contains("thought signature") || body.contains("thought_signature"))
    })
}

fn map_finish_reason(reason: &str, saw_tool_use: bool) -> Result<String> {
    match reason {
        "STOP" => Ok(if saw_tool_use {
            "tool_use".to_owned()
        } else {
            "end_turn".to_owned()
        }),
        "MAX_TOKENS" | "CONTINUATION" => Ok("max_tokens".to_owned()),
        "" => Ok(String::new()),
        other => Err(LlmError::provider(
            "gemini",
            format!("generation failed with finish_reason: {other}"),
        )),
    }
}

fn is_empty_response_retryable(stop_reason: &str) -> bool {
    stop_reason.is_empty() || stop_reason == "end_turn"
}

#[derive(Default)]
struct StreamState {
    next_tool_index: usize,
    seen_tool_ids: HashSet<String>,
    saw_tool_use: bool,
    emitted_meaningful: bool,
    last_block_was_thinking: bool,
    stop_reason: String,
    usage: Usage,
}

impl StreamState {
    fn decode_chunk(&mut self, data: &str) -> Result<Vec<StreamEvent>> {
        let resp: GeminiResponse = serde_json::from_str(data).map_err(|e| {
            let msg = format!("gemini: decode chunk: {e}");
            LlmError::Json(e).with_context(msg)
        })?;
        self.apply_response(resp)
    }

    fn apply_response(&mut self, resp: GeminiResponse) -> Result<Vec<StreamEvent>> {
        if let Some(err) = resp.error {
            return Err(LlmError::provider("gemini", err.format()));
        }
        if resp.candidates.is_empty()
            && let Some(fb) = &resp.prompt_feedback
            && !fb.block_reason.is_empty()
        {
            let msg = if fb.block_reason_message.is_empty() {
                format!("request blocked ({})", fb.block_reason)
            } else {
                format!(
                    "request blocked ({}): {}",
                    fb.block_reason, fb.block_reason_message
                )
            };
            return Err(LlmError::provider("gemini", msg));
        }

        let mut events = Vec::new();
        if let Some(cand) = resp.candidates.into_iter().next() {
            if let Some(content) = cand.content {
                for part in content.parts {
                    self.apply_part(part, &mut events);
                }
            }
            if !cand.finish_reason.is_empty() {
                let mapped = map_finish_reason(&cand.finish_reason, self.saw_tool_use)?;
                if !mapped.is_empty() {
                    self.stop_reason = mapped;
                }
            }
        }
        if let Some(u) = resp.usage_metadata {
            self.usage = u.norm();
        }
        Ok(events)
    }

    fn apply_part(&mut self, part: GeminiRespPart, out: &mut Vec<StreamEvent>) {
        let is_thought = part.thought == Some(true);
        if is_thought {
            self.last_block_was_thinking = true;
            if let Some(t) = part.text
                && !t.is_empty()
            {
                out.push(StreamEvent::ThinkingDelta(t));
            }
            if !part.thought_signature.is_empty() {
                out.push(StreamEvent::ThinkingSignature(part.thought_signature));
            }
            return;
        }

        if let Some(fc) = part.function_call {
            self.last_block_was_thinking = false;
            self.saw_tool_use = true;
            self.emitted_meaningful = true;
            let idx = self.next_tool_index;
            self.next_tool_index += 1;
            let id = if !fc.id.is_empty() && !self.seen_tool_ids.contains(&fc.id) {
                fc.id
            } else {
                let base = if fc.name.is_empty() {
                    "tool"
                } else {
                    fc.name.as_str()
                };
                format!("call_{base}_{}", synth_suffix())
            };
            self.seen_tool_ids.insert(id.clone());
            let args_json = match fc.args {
                Some(v) if v.is_object() => {
                    serde_json::to_string(&v).unwrap_or_else(|_| "{}".to_owned())
                }
                _ => "{}".to_owned(),
            };
            out.push(StreamEvent::ToolUseStart {
                index: idx,
                id,
                name: fc.name,
            });
            out.push(StreamEvent::ToolInputJson {
                index: idx,
                partial_json: args_json,
            });
            if !part.thought_signature.is_empty() {
                out.push(StreamEvent::ToolUseSignature {
                    index: idx,
                    signature: part.thought_signature,
                });
            }
            return;
        }

        if let Some(text) = part.text {
            if !text.is_empty() {
                self.last_block_was_thinking = false;
                if !text.trim().is_empty() {
                    self.emitted_meaningful = true;
                }
                out.push(StreamEvent::TextDelta(text));
            } else if !part.thought_signature.is_empty() && self.last_block_was_thinking {
                out.push(StreamEvent::ThinkingSignature(part.thought_signature));
            }
        }
    }
}

fn parse_complete_response(raw: &[u8]) -> Result<Completion> {
    let resp: GeminiResponse = serde_json::from_slice(raw).map_err(|e| {
        let msg = body_msg(&format!("gemini: decode response: {e} (body: "), raw);
        LlmError::Json(e).with_context(msg)
    })?;
    if let Some(err) = resp.error {
        return Err(LlmError::provider("gemini", err.format()));
    }
    if resp.candidates.is_empty()
        && let Some(fb) = &resp.prompt_feedback
        && !fb.block_reason.is_empty()
    {
        let msg = if fb.block_reason_message.is_empty() {
            format!("request blocked ({})", fb.block_reason)
        } else {
            format!(
                "request blocked ({}): {}",
                fb.block_reason, fb.block_reason_message
            )
        };
        return Err(LlmError::provider("gemini", msg));
    }

    let usage = resp
        .usage_metadata
        .as_ref()
        .map(GeminiUsage::norm)
        .unwrap_or_default();
    let mut blocks: Vec<ContentBlock> = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut saw_tool_use = false;
    let mut stop_reason = String::new();

    if let Some(cand) = resp.candidates.into_iter().next() {
        if let Some(content) = cand.content {
            for part in content.parts {
                if part.thought == Some(true) {
                    let text = part.text.unwrap_or_default();
                    if !text.is_empty() || !part.thought_signature.is_empty() {
                        blocks.push(ContentBlock::thinking(text, part.thought_signature));
                    }
                    continue;
                }
                if let Some(fc) = part.function_call {
                    saw_tool_use = true;
                    let id = if !fc.id.is_empty() && !seen_ids.contains(&fc.id) {
                        fc.id
                    } else {
                        let base = if fc.name.is_empty() {
                            "tool"
                        } else {
                            fc.name.as_str()
                        };
                        format!("call_{base}_{}", synth_suffix())
                    };
                    seen_ids.insert(id.clone());
                    let raw_args = fc
                        .args
                        .filter(Value::is_object)
                        .and_then(|v| serde_json::to_string(&v).ok())
                        .map_or_else(empty_raw_json, |s| raw_json_or_empty(&s));
                    blocks.push(ContentBlock::ToolUse {
                        id,
                        name: fc.name,
                        input: Some(raw_args),
                        thought_signature: part.thought_signature,
                    });
                    continue;
                }
                if let Some(text) = part.text {
                    if !text.is_empty() {
                        blocks.push(ContentBlock::text(text));
                    } else if !part.thought_signature.is_empty()
                        && let Some(ContentBlock::Thinking { signature, .. }) = blocks.last_mut()
                        && signature.is_empty()
                    {
                        *signature = part.thought_signature;
                    }
                }
            }
        }
        if !cand.finish_reason.is_empty() {
            stop_reason = map_finish_reason(&cand.finish_reason, saw_tool_use)?;
        }
    }

    Ok(Completion {
        message: Message::new(Role::Assistant, blocks),
        stop_reason,
        usage,
    })
}

fn has_meaningful_completion(c: &Completion) -> bool {
    c.message.blocks().iter().any(|b| match b {
        ContentBlock::ToolUse { .. } => true,
        ContentBlock::Text { text } => !text.trim().is_empty(),
        _ => false,
    })
}

// ---------------------------------------------------------------- Provider impl

impl Provider for GeminiProvider {
    fn stream(&self, ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        let (core, ctx) = (Arc::clone(&self.0), ctx.clone());
        Box::pin(async_stream::stream! {
            let mut attempt: u32 = 0;
            loop {
                let resp = match send(&ctx, &core, &req, true).await {
                    Ok(r) => r,
                    Err(e) => { yield Err(e); return; }
                };
                let mut scan = SseScanner::new(resp.body);
                let mut state = StreamState::default();
                let mut yielded_any = false;
                loop {
                    let frame = match scan.next().await {
                        Ok(Some(f)) => f,
                        Ok(None) => break,
                        Err(e) => { yield Err(e); return; }
                    };
                    let data = frame.data.trim();
                    if data.is_empty() {
                        continue;
                    }
                    let events = match state.decode_chunk(data) {
                        Ok(evs) => evs,
                        Err(e) => { yield Err(e); return; }
                    };
                    for ev in events {
                        yielded_any = true;
                        yield Ok(ev);
                    }
                }
                drop(scan);

                if !yielded_any
                    && !state.emitted_meaningful
                    && is_empty_response_retryable(&state.stop_reason)
                    && attempt < core.cfg.resolved_empty_retries()
                {
                    if !wait_after_empty(&ctx, &core.cfg, "gemini", &state.stop_reason, attempt).await {
                        yield Err(ctx.into_error());
                        return;
                    }
                    attempt += 1;
                    continue;
                }
                if state.stop_reason.is_empty() {
                    yield Err(LlmError::unexpected_eof("gemini"));
                    return;
                }

                yield Ok(StreamEvent::MessageDelta {
                    stop_reason: (!state.stop_reason.is_empty()).then_some(state.stop_reason),
                    usage: state.usage,
                });
                yield Ok(StreamEvent::MessageStop);
                return;
            }
        })
    }

    fn complete<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, Result<Completion>> {
        Box::pin(async move {
            let core = &self.0;
            let mut attempt: u32 = 0;
            loop {
                let mut resp = send(ctx, core, &req, false).await?;
                let raw = resp.read_all().await?;
                let comp = parse_complete_response(&raw)?;
                if !has_meaningful_completion(&comp)
                    && is_empty_response_retryable(&comp.stop_reason)
                    && attempt < core.cfg.resolved_empty_retries()
                {
                    if !wait_after_empty(ctx, &core.cfg, "gemini", &comp.stop_reason, attempt).await
                    {
                        return Err(ctx.into_error());
                    }
                    attempt += 1;
                    continue;
                }
                return Ok(comp);
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::Duration;

    use futures::StreamExt as _;

    use super::*;
    use crate::accumulate::Accumulator;
    use crate::context::{HttpClient, Request, Response, RoundTripper};
    use crate::provider::{ProviderConfig, RetryPolicy};
    use crate::types::ToolSchema;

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
            Box::pin(async move {
                Ok(Response {
                    status,
                    header,
                    body: futures::stream::once(async move { Ok(Bytes::from(body)) }).boxed(),
                })
            })
        }
    }

    fn provider_with(
        model: &str,
        api_key: &str,
        replies: Vec<(u16, HeaderMap, Vec<u8>)>,
    ) -> (Arc<dyn Provider>, Arc<Mutex<Vec<Request>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let transport = Arc::new(ScriptedTransport {
            seen: Arc::clone(&seen),
            replies: Mutex::new(replies),
        });
        let p = ProviderConfig {
            format: ProviderFormat::Gemini,
            base_url: Some(GEMINI_BASE_URL.to_owned()),
            api_key: Some(api_key.to_owned()),
            model: model.to_owned(),
            http_client: Some(HttpClient::new(transport)),
            retries: RetryPolicy::Disabled,
            empty_response_interval: Some(Duration::from_millis(1)),
            ..ProviderConfig::default()
        }
        .build()
        .unwrap();
        (p, seen)
    }

    #[tokio::test]
    async fn streams_thinking_tools_signatures_and_usage() {
        let sse = concat!(
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"plan\"},{\"thought\":true,\"text\":\"\",\"thoughtSignature\":\"QUJDRA==\"}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Checking.\"}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"id\":\"fc_1\",\"name\":\"Read\",\"args\":{\"path\":\"a.rs\"}},\"thoughtSignature\":\"V1hZWg==\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":120,\"candidatesTokenCount\":25,\"thoughtsTokenCount\":15,\"cachedContentTokenCount\":80,\"totalTokenCount\":160}}\n\n",
        );
        let (p, seen) = provider_with(
            "models/gemini-3-pro",
            "gm-test-key",
            vec![(200, HeaderMap::new(), sse.as_bytes().to_vec())],
        );

        let req = CompletionRequest {
            system: vec!["Be concise.".into()],
            messages: vec![Message::user_text("inspect a.rs")],
            tools: vec![ToolSchema {
                name: "Read".into(),
                description: "read a file".into(),
                input_schema: serde_json::from_value(json!({
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }))
                .unwrap(),
            }],
            tool_choice: Some(ToolChoice::Tool("Read".into())),
            max_tokens: Some(4096),
            temperature: Some(0.2),
            top_p: Some(0.9),
            top_k: Some(40),
            stop: vec!["END".into()],
            reasoning_effort: Some("high".into()),
            ..Default::default()
        };

        let mut acc = Accumulator::new();
        let mut s = p.stream(&Ctx::background(), req);
        while let Some(ev) = s.next().await {
            acc.add_owned(ev.unwrap());
        }
        let (msg, stop_reason, usage) = acc.finish();

        assert_eq!(stop_reason, "tool_use");
        assert_eq!(
            usage,
            Usage {
                input_tokens: 120,
                output_tokens: 40,
                cache_read_tokens: 80,
                cache_write_tokens: 0,
            }
        );
        assert_eq!(msg.blocks().len(), 3);
        assert_eq!(msg.blocks()[0], ContentBlock::thinking("plan", "QUJDRA=="));
        assert_eq!(msg.blocks()[1], ContentBlock::text("Checking."));
        match &msg.blocks()[2] {
            ContentBlock::ToolUse {
                id,
                name,
                input,
                thought_signature,
            } => {
                assert_eq!(id, "fc_1");
                assert_eq!(name, "Read");
                assert_eq!(
                    serde_json::from_str::<Value>(input.as_deref().unwrap().get()).unwrap(),
                    json!({ "path": "a.rs" })
                );
                assert_eq!(thought_signature, "V1hZWg==");
            }
            other => panic!("expected tool_use, got {other:?}"),
        }

        let sent = seen.lock().unwrap();
        assert_eq!(
            sent[0].url.as_str(),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3-pro:streamGenerateContent?alt=sse"
        );
        assert_eq!(
            sent[0]
                .header
                .get("x-goog-api-key")
                .and_then(|v| v.to_str().ok()),
            Some("gm-test-key")
        );
        let body: Value = serde_json::from_slice(&sent[0].body).unwrap();
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "Be concise.");
        assert!(
            body["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]
                .get("$schema")
                .is_none()
        );
        assert_eq!(
            body["toolConfig"]["functionCallingConfig"],
            json!({ "mode": "ANY", "allowedFunctionNames": ["Read"] })
        );
        assert_eq!(
            body["generationConfig"]["thinkingConfig"],
            json!({ "includeThoughts": true, "thinkingLevel": "HIGH" })
        );
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 4096);
    }

    #[tokio::test]
    async fn replays_signatures_orders_tool_results_and_handles_multimodal_versions() {
        let ok = br#"{"candidates":[{"content":{"role":"model","parts":[{"text":"done"}]},"finishReason":"STOP"}]}"#;

        // 1. Gemini 3+: unsigned tool call gets skip sentinel; image nests inside functionResponse.parts.
        let (p3, seen3) = provider_with(
            "gemini-3-flash",
            "k",
            vec![(200, HeaderMap::new(), ok.to_vec())],
        );
        let history = vec![
            Message::user_text("go"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::thinking("anthropic thought", "not-base64!"),
                    ContentBlock::ToolUse {
                        id: "c1".into(),
                        name: "Read".into(),
                        input: Some(raw_json_or_empty(r#"{"path":"img.png"}"#)),
                        thought_signature: String::new(),
                    },
                    ContentBlock::ToolUse {
                        id: "c2".into(),
                        name: "Glob".into(),
                        input: Some(raw_json_or_empty(r#"{"pattern":"*.rs"}"#)),
                        thought_signature: "QUJDRA==".into(),
                    },
                ],
            ),
            // Out-of-order tool results should be sorted back to c1 then c2.
            Message::new(
                Role::User,
                vec![
                    ContentBlock::tool_result_text("c2", "a.rs", false),
                    ContentBlock::tool_result(
                        "c1",
                        vec![
                            ContentBlock::text("loaded"),
                            ContentBlock::image(json!({
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "iVBORw=="
                            })),
                        ],
                        false,
                    ),
                ],
            ),
        ];
        let comp = p3
            .complete(
                &Ctx::background(),
                CompletionRequest {
                    messages: history.clone(),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(comp.message.text(), "done");
        let b3: Value = serde_json::from_slice(&seen3.lock().unwrap()[0].body).unwrap();
        let model_parts = b3["contents"][1]["parts"].as_array().unwrap();
        assert!(
            model_parts[0].get("thoughtSignature").is_none(),
            "non-base64 signature must be stripped"
        );
        assert_eq!(model_parts[1]["thoughtSignature"], SKIP_THOUGHT_SIGNATURE);
        assert_eq!(model_parts[2]["thoughtSignature"], "QUJDRA==");

        let resp_parts = b3["contents"][2]["parts"].as_array().unwrap();
        assert_eq!(resp_parts[0]["functionResponse"]["name"], "Read");
        assert_eq!(
            resp_parts[0]["functionResponse"]["parts"][0]["inlineData"]["mimeType"],
            "image/png"
        );
        assert_eq!(resp_parts[1]["functionResponse"]["name"], "Glob");

        // 2. Gemini 2.5: no skip sentinel; tool image deferred to a trailing user turn.
        let (p2, seen2) = provider_with(
            "gemini-2.5-pro",
            "k",
            vec![(200, HeaderMap::new(), ok.to_vec())],
        );
        p2.complete(
            &Ctx::background(),
            CompletionRequest {
                messages: history,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let b2: Value = serde_json::from_slice(&seen2.lock().unwrap()[0].body).unwrap();
        assert!(
            b2["contents"][1]["parts"][1]
                .get("thoughtSignature")
                .is_none()
        );
        assert!(
            b2["contents"][2]["parts"][0]["functionResponse"]
                .get("parts")
                .is_none()
        );
        assert_eq!(b2["contents"][3]["role"], "user");
        assert_eq!(
            b2["contents"][3]["parts"][1]["inlineData"]["mimeType"],
            "image/png"
        );
    }

    #[tokio::test]
    async fn retries_empty_stream_and_surfaces_safety_and_inband_errors() {
        let empty = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"\"}]},\"finishReason\":\"STOP\"}]}\n\n";
        let real = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"recovered\"}]},\"finishReason\":\"STOP\"}]}\n\n";
        let (p, seen) = provider_with(
            "gemini-2.5-flash",
            "k",
            vec![
                (200, HeaderMap::new(), empty.as_bytes().to_vec()),
                (200, HeaderMap::new(), real.as_bytes().to_vec()),
            ],
        );
        let mut acc = Accumulator::new();
        let mut s = p.stream(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                ..Default::default()
            },
        );
        while let Some(ev) = s.next().await {
            acc.add_owned(ev.unwrap());
        }
        assert_eq!(acc.into_message().text(), "recovered");
        assert_eq!(seen.lock().unwrap().len(), 2);

        // In-band error frame
        let err_sse = "data: {\"error\":{\"code\":429,\"status\":\"RESOURCE_EXHAUSTED\",\"message\":\"quota\"}}\n\n";
        let (p_err, _) = provider_with(
            "gemini-2.5-flash",
            "k",
            vec![(200, HeaderMap::new(), err_sse.as_bytes().to_vec())],
        );
        let mut s = p_err.stream(
            &Ctx::background(),
            CompletionRequest {
                messages: vec![Message::user_text("hi")],
                ..Default::default()
            },
        );
        let first = s.next().await.unwrap();
        let msg = first.unwrap_err().to_string();
        assert!(msg.contains("RESOURCE_EXHAUSTED") && msg.contains("quota"));

        // Safety finish_reason
        let safety =
            br#"{"candidates":[{"content":{"role":"model","parts":[]},"finishReason":"SAFETY"}]}"#;
        let (p_safe, _) = provider_with(
            "gemini-2.5-flash",
            "k",
            vec![(200, HeaderMap::new(), safety.to_vec())],
        );
        let err = p_safe
            .complete(
                &Ctx::background(),
                CompletionRequest {
                    messages: vec![Message::user_text("hi")],
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("SAFETY"));
    }

    #[tokio::test]
    async fn cached_content_rejects_incompatible_fields() {
        let (p, _) = provider_with("gemini-2.5-pro", "k", vec![]);
        let err = p
            .complete(
                &Ctx::background(),
                CompletionRequest {
                    system: vec!["sys".into()],
                    cached_content: Some("cachedContents/abc".into()),
                    messages: vec![Message::user_text("hi")],
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("systemInstruction"));
    }
}
