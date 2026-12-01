//! Shared input conversion, tool encoding, and SSE frame parsing for OpenAI Responses and Codex.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::context::{Error, errorf};
use super::openai::flatten_text;
use super::types::{
    BLOCK_IMAGE, BLOCK_TEXT, BLOCK_TOOL_RESULT, BLOCK_TOOL_USE, JsonObject, Message, StreamEvent,
    ToolChoice, Usage, de_null_default, se,
};

#[derive(Serialize)]
pub(crate) struct OrTool<'a> {
    pub(crate) r#type: &'static str,
    pub(crate) name: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    pub(crate) description: &'a str,
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    pub(crate) parameters: &'a JsonObject,
}

#[derive(Serialize, Default)]
pub(crate) struct InputItem {
    #[serde(skip_serializing_if = "str::is_empty")]
    pub(crate) r#type: &'static str,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) content: Option<Value>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) call_id: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) name: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) arguments: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) output: String,
}

pub(crate) fn image_source_to_url(source: &Value) -> Option<String> {
    match source.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let mt = source
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("image/png");
            let data = source.get("data").and_then(Value::as_str)?;
            Some(format!("data:{mt};base64,{data}"))
        }
        Some("url") => source.get("url").and_then(Value::as_str).map(str::to_owned),
        _ => None,
    }
}

pub(crate) fn encode_responses_tool_choice(tc: &ToolChoice) -> Value {
    match tc {
        ToolChoice::Auto => Value::String("auto".into()),
        ToolChoice::Any => Value::String("required".into()),
        ToolChoice::None => Value::String("none".into()),
        ToolChoice::Tool(name) => json!({ "type": "function", "name": name }),
    }
}

fn sanitize_call_id(id: &str, max_len: Option<usize>) -> String {
    match max_len {
        Some(max) if id.len() > max => {
            let cut = id
                .char_indices()
                .take_while(|(i, c)| *i + c.len_utf8() <= max)
                .last()
                .map_or(0, |(i, c)| i + c.len_utf8());
            id[..cut].to_owned()
        }
        _ => id.to_owned(),
    }
}

/// Converts provider-neutral messages into Responses API input items.
/// If `call_id_max_len` is set (Codex: 64), call ids are truncated to fit.
pub(crate) fn to_responses_input(
    msgs: &[Message],
    call_id_max_len: Option<usize>,
) -> Option<Vec<InputItem>> {
    let mut out = Vec::new();
    for m in msgs {
        let mut text = String::new();
        let mut parts: Vec<Value> = Vec::new();
        let mut has_image = false;

        let flush = |text: &mut String,
                     parts: &mut Vec<Value>,
                     has_image: &mut bool,
                     out: &mut Vec<InputItem>| {
            if *has_image {
                if !text.is_empty() {
                    parts.push(json!({
                        "type": if m.role == "assistant" { "output_text" } else { "input_text" },
                        "text": std::mem::take(text),
                    }));
                }
                if !parts.is_empty() {
                    out.push(InputItem {
                        role: m.role.clone(),
                        content: Some(Value::Array(std::mem::take(parts))),
                        ..Default::default()
                    });
                }
                *has_image = false;
            } else if !text.is_empty() {
                out.push(InputItem {
                    role: m.role.clone(),
                    content: Some(Value::String(std::mem::take(text))),
                    ..Default::default()
                });
            }
        };

        for b in m.blocks() {
            match b.r#type.as_str() {
                BLOCK_TEXT => {
                    if has_image {
                        if !b.text.is_empty() {
                            parts.push(json!({
                                "type": if m.role == "assistant" { "output_text" } else { "input_text" },
                                "text": b.text,
                            }));
                        }
                    } else {
                        text.push_str(&b.text);
                    }
                }
                BLOCK_IMAGE => {
                    if let Some(src) = &b.source
                        && let Some(url) = image_source_to_url(src)
                    {
                        if !has_image {
                            has_image = true;
                            if !text.is_empty() {
                                parts.push(json!({
                                    "type": if m.role == "assistant" { "output_text" } else { "input_text" },
                                    "text": std::mem::take(&mut text),
                                }));
                            }
                        }
                        parts.push(json!({
                            "type": "input_image",
                            "image_url": url,
                        }));
                    }
                }
                BLOCK_TOOL_USE => {
                    flush(&mut text, &mut parts, &mut has_image, &mut out);
                    let args = b.input.as_deref().map_or("", |r| r.get());
                    out.push(InputItem {
                        r#type: "function_call",
                        call_id: sanitize_call_id(&b.id, call_id_max_len),
                        name: b.name.clone(),
                        arguments: if args.trim().is_empty() {
                            "{}".into()
                        } else {
                            args.to_owned()
                        },
                        ..Default::default()
                    });
                }
                BLOCK_TOOL_RESULT => {
                    flush(&mut text, &mut parts, &mut has_image, &mut out);
                    out.push(InputItem {
                        r#type: "function_call_output",
                        call_id: sanitize_call_id(&b.tool_use_id, call_id_max_len),
                        output: flatten_text(&b.content),
                        ..Default::default()
                    });
                }
                _ => {}
            }
        }
        flush(&mut text, &mut parts, &mut has_image, &mut out);
    }
    (!out.is_empty()).then_some(out)
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct CachedDetails {
    pub(crate) cached_tokens: i64,
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct OrUsage {
    pub(crate) input_tokens: i64,
    pub(crate) output_tokens: i64,
    #[serde(deserialize_with = "de_null_default")]
    pub(crate) input_tokens_details: CachedDetails,
}

impl OrUsage {
    pub(crate) fn norm(&self) -> Usage {
        Usage {
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            cache_read_tokens: self.input_tokens_details.cached_tokens,
            cache_write_tokens: 0,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct Reason {
    #[serde(deserialize_with = "de_null_default")]
    pub(crate) reason: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct ErrMsg {
    #[serde(deserialize_with = "de_null_default")]
    pub(crate) message: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FrameItem {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    #[serde(deserialize_with = "de_null_default")]
    call_id: String,
    #[serde(deserialize_with = "de_null_default")]
    name: String,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FrameResponse {
    incomplete_details: Option<Reason>,
    usage: Option<OrUsage>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Frame {
    #[serde(deserialize_with = "de_null_default")]
    r#type: String,
    #[serde(deserialize_with = "de_null_default")]
    item: FrameItem,
    #[serde(deserialize_with = "de_null_default")]
    delta: String,
    #[serde(deserialize_with = "de_null_default")]
    response: FrameResponse,
    error: Option<ErrMsg>,
}

pub(crate) fn parse_responses_frame(
    event: &str,
    data: &str,
    err_prefix: &str,
) -> Result<Option<StreamEvent>, Error> {
    let Ok(f) = serde_json::from_str::<Frame>(data) else {
        return Ok(None);
    };
    let kind = if event.is_empty() {
        f.r#type.as_str()
    } else {
        event
    };
    Ok(match kind {
        "response.output_item.added" if f.item.r#type == "function_call" => Some(StreamEvent {
            tool_id: f.item.call_id,
            tool_name: f.item.name,
            ..StreamEvent::of(se::TOOL_USE_START)
        }),
        "response.output_text.delta" if !f.delta.is_empty() => {
            Some(StreamEvent::text(se::TEXT_DELTA, f.delta))
        }
        "response.reasoning_summary_text.delta" | "response.reasoning_text.delta"
            if !f.delta.is_empty() =>
        {
            Some(StreamEvent::text(se::THINKING_DELTA, f.delta))
        }
        "response.function_call_arguments.delta" if !f.delta.is_empty() => {
            Some(StreamEvent::text(se::TOOL_INPUT_JSON, f.delta))
        }
        "response.completed" | "response.incomplete" => {
            let max = f
                .response
                .incomplete_details
                .is_some_and(|d| d.reason == "max_output_tokens");
            Some(StreamEvent {
                stop_reason: if max { "max_tokens" } else { "end_turn" }.into(),
                usage: f
                    .response
                    .usage
                    .as_ref()
                    .map(OrUsage::norm)
                    .unwrap_or_default(),
                ..StreamEvent::of(se::MESSAGE_DELTA)
            })
        }
        "response.failed" | "error" => {
            let msg = f
                .error
                .map_or_else(|| "stream error".to_owned(), |e| e.message);
            return Err(errorf(format!("{err_prefix}: {msg}")));
        }
        _ => None,
    })
}
