//! Session key extraction and deterministic fallback derivation.

use http::HeaderMap;
use noruma_llm::CompletionRequest;
use serde_json::Value;
use uuid::Uuid;

const CACHE_KEY_HEADERS: &[&str] = &[
    "x-prompt-cache-key",
    "x-claude-code-session-id",
    "x-session-affinity",
    "session-id",
    "session_id",
    "thread-id",
    "conversation_id",
    "x-session-id",
    "x-conversation-id",
];

/// Resolves a prompt-cache / credential-stickiness session key from request body and headers,
/// falling back to a deterministic UUIDv5 over `(model, system, tools, first_message)`.
pub fn resolve_session_key(
    body: &Value,
    headers: &HeaderMap,
    model: &str,
    req: &CompletionRequest,
    scoped_prefix: Option<&str>,
) -> String {
    let base = extract_client_session_key(body, headers)
        .unwrap_or_else(|| derive_deterministic_session_key(model, req));
    match scoped_prefix {
        Some(prefix) if !prefix.is_empty() => format!("{prefix}:{base}"),
        _ => base,
    }
}

/// Extracts an explicit client session key according to gateway precedence.
pub fn extract_client_session_key(body: &Value, headers: &HeaderMap) -> Option<String> {
    if let Some(root) = body.as_object() {
        if let Some(k) = non_empty_str(root.get("prompt_cache_key")) {
            return Some(k.to_owned());
        }
        if let Some(meta) = root.get("metadata").and_then(Value::as_object) {
            for field in ["prompt_cache_key", "session_id", "conversation_id"] {
                if let Some(k) = non_empty_str(meta.get(field)) {
                    return Some(k.to_owned());
                }
            }
            if let Some(user_id) = non_empty_str(meta.get("user_id"))
                && let Some(sid) = extract_claude_metadata_session_id(user_id)
            {
                return Some(sid);
            }
        }
    }

    for name in CACHE_KEY_HEADERS {
        if let Some(val) = headers
            .get(*name)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(val.to_owned());
        }
    }
    None
}

/// Parses Claude Code's `metadata.user_id` (JSON object with `session_id`, or legacy `_session_<id>`).
fn extract_claude_metadata_session_id(user_id: &str) -> Option<String> {
    if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(user_id)
        && let Some(sid) = non_empty_str(obj.get("session_id"))
    {
        return Some(sid.to_owned());
    }
    if let Some((_, rest)) = user_id.rsplit_once("_session_") {
        let trimmed = rest.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    None
}

/// Derives `Uuid::new_v5(NAMESPACE_OID, model + "\0" + system + "\0" + tools_json + "\0" + first_msg_json)`.
pub fn derive_deterministic_session_key(model: &str, req: &CompletionRequest) -> String {
    let system = req.system.join("\n\n");
    let tools_json = if req.tools.is_empty() {
        String::new()
    } else {
        serde_json::to_string(&req.tools).unwrap_or_default()
    };
    let first_msg_json = req
        .messages
        .first()
        .and_then(|m| serde_json::to_string(m).ok())
        .unwrap_or_default();
    let seed = format!("{model}\0{system}\0{tools_json}\0{first_msg_json}");
    Uuid::new_v5(&Uuid::NAMESPACE_OID, seed.as_bytes()).to_string()
}

fn non_empty_str(v: Option<&Value>) -> Option<&str> {
    v.and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

#[cfg(test)]
mod tests {
    use noruma_llm::Message;
    use serde_json::json;

    use super::*;

    #[test]
    fn precedence_prefers_body_then_metadata_then_headers_then_uuid_v5() {
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", "hdr-sess".parse().unwrap());

        let req = CompletionRequest {
            system: vec!["sys".into()],
            messages: vec![Message::user_text("hi")],
            ..Default::default()
        };

        let body = json!({
            "prompt_cache_key": "body-key",
            "metadata": { "session_id": "meta-sess" }
        });
        assert_eq!(
            resolve_session_key(&body, &headers, "claude-sonnet-4-6", &req, None),
            "body-key"
        );

        let body = json!({
            "metadata": { "user_id": r#"{"session_id":"claude-json-sess"}"# }
        });
        assert_eq!(
            resolve_session_key(&body, &headers, "claude-sonnet-4-6", &req, None),
            "claude-json-sess"
        );

        let empty = json!({});
        assert_eq!(
            resolve_session_key(&empty, &headers, "claude-sonnet-4-6", &req, Some("pref")),
            "pref:hdr-sess"
        );

        let derived_1 =
            resolve_session_key(&empty, &HeaderMap::new(), "claude-sonnet-4-6", &req, None);
        let derived_2 =
            resolve_session_key(&empty, &HeaderMap::new(), "claude-sonnet-4-6", &req, None);
        assert_eq!(derived_1, derived_2);
        assert!(Uuid::parse_str(&derived_1).is_ok());
    }
}
