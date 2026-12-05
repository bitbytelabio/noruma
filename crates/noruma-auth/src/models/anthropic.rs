//! Live model list of a Claude (OAuth) account from `GET /v1/models`.

use std::collections::HashSet;
use std::time::Duration;

use noruma_llm::anthropic::claude_code_version;
use serde_json::Value;

use super::{DiscoveredModel, bundled_row, default_dims};
use crate::error::{AuthError, Result};
use crate::store::{AuthProvider, OAuthCredential};
use crate::usage::claude::BETAS;

/// Pages followed at most (1000 models per page).
const MAX_PAGES: usize = 5;

/// Fetches the models `cred` may use from `{api_base}/v1/models`, following `has_more`.
///
/// - `Err(..)` ONLY for auth rejections (401/402/403).
/// - `Ok(None)` for transport errors, other statuses, bad JSON, or an empty list.
pub async fn fetch(
    http: &reqwest::Client,
    api_base: &str,
    cred: &OAuthCredential,
) -> Result<Option<Vec<DiscoveredModel>>> {
    if cred.access.is_empty() {
        return Ok(None);
    }
    let base = api_base.trim_end_matches('/');
    let ua = format!("claude-cli/{} (external, cli)", claude_code_version());
    let mut models: Vec<DiscoveredModel> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut after: Option<String> = None;
    for _ in 0..MAX_PAGES {
        let mut url = format!("{base}/v1/models?limit=1000");
        if let Some(id) = &after {
            url.push_str("&after_id=");
            url.push_str(id);
        }
        let resp = match http
            .get(&url)
            .header("authorization", format!("Bearer {}", cred.access))
            .header("anthropic-version", "2023-06-01")
            .header("anthropic-beta", BETAS)
            .header("anthropic-dangerous-direct-browser-access", "true")
            .header("accept", "application/json")
            .header("user-agent", &ua)
            .timeout(Duration::from_secs(15))
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                tracing::debug!(%e, "claude models request error");
                return Ok(None);
            }
        };
        let code = resp.status().as_u16();
        if matches!(code, 401..=403) {
            return Err(AuthError::oauth(format!(
                "claude model list rejected: http {code}"
            )));
        }
        if !resp.status().is_success() {
            return Ok(None);
        }
        let Ok(body) = resp.json::<Value>().await else {
            return Ok(None);
        };
        let Some(page) = parse_body(&body) else {
            break;
        };
        models.extend(page.into_iter().filter(|m| seen.insert(m.id.clone())));
        after = (body.get("has_more").and_then(Value::as_bool) == Some(true))
            .then(|| {
                body.get("last_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .flatten();
        if after.is_none() {
            break;
        }
    }
    Ok((!models.is_empty()).then_some(models))
}

/// Parses one `/v1/models` page; `None` when `data` is missing or not an array.
#[must_use]
pub fn parse_body(body: &Value) -> Option<Vec<DiscoveredModel>> {
    let list = body.get("data")?.as_array()?;
    let (def_ctx, def_max) = default_dims(AuthProvider::Anthropic);
    let models = list
        .iter()
        .filter(|e| e.get("type").is_none_or(|t| t.as_str() == Some("model")))
        .filter_map(|e| {
            let id = e.get("id")?.as_str().filter(|s| !s.is_empty())?;
            let bundled = bundled_row(AuthProvider::Anthropic, id);
            let positive = |k: &str| e.get(k).and_then(Value::as_u64).filter(|&n| n > 0);
            Some(DiscoveredModel {
                id: id.to_owned(),
                display_name: e
                    .get("display_name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .or(bundled.map(|(name, ..)| name))
                    .unwrap_or(id)
                    .to_owned(),
                context_window: positive("max_input_tokens")
                    .or(bundled.map(|(_, c, _)| c))
                    .unwrap_or(def_ctx),
                max_output_tokens: positive("max_tokens")
                    .or(bundled.map(|(.., m)| m))
                    .unwrap_or(def_max),
            })
        })
        .collect();
    Some(models)
}
