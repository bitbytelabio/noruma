//! Live model list of a ChatGPT (Codex) account, ported from omp `discovery/codex.ts`.

use std::collections::HashSet;
use std::time::Duration;

use noruma_llm::openai_codex::{
    CODEX_BASE_URL, CODEX_CLIENT_VERSION, CODEX_ORIGINATOR, codex_account_id_from_jwt,
};
use serde_json::Value;

use super::{DiscoveredModel, bundled_row};
use crate::error::{AuthError, Result};
use crate::store::{AuthProvider, OAuthCredential};

/// Codex slugs served with a 1M context window whatever the response says.
const GPT_5_6_1M_SLUGS: [&str; 3] = ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"];
const DEFAULT_CONTEXT: u64 = 272_000;
const MAX_OUTPUT: u64 = 128_000;

/// Fetches the models `cred` may use from `{backend_base}/codex/models` (and, off the official
/// backend, `{backend_base}/models`).
///
/// - `Err(..)` ONLY for auth rejections (401/402/403).
/// - `Ok(None)` for transport errors, other statuses, bad JSON, or an empty list.
pub async fn fetch(
    http: &reqwest::Client,
    backend_base: &str,
    cred: &OAuthCredential,
) -> Result<Option<Vec<DiscoveredModel>>> {
    if cred.access.is_empty() {
        return Ok(None);
    }
    let base = backend_base.trim_end_matches('/');
    // On the official backend `/models` is the ChatGPT-web roster, not the Codex one.
    let paths: &[&str] = if base == CODEX_BASE_URL {
        &["/codex/models"]
    } else {
        &["/codex/models", "/models"]
    };
    let account_id = cred
        .account_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| codex_account_id_from_jwt(&cred.access));

    for path in paths {
        let url = format!("{base}{path}?client_version={CODEX_CLIENT_VERSION}");
        let mut req = http
            .get(&url)
            .header("authorization", format!("Bearer {}", cred.access))
            .header("originator", CODEX_ORIGINATOR)
            .header("version", CODEX_CLIENT_VERSION)
            .header("accept", "application/json")
            .header(
                "user-agent",
                format!("noruma/{}", env!("CARGO_PKG_VERSION")),
            )
            .timeout(Duration::from_secs(15));
        if let Some(account) = &account_id {
            req = req.header("chatgpt-account-id", account);
        }
        let resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                tracing::debug!(%e, path, "codex models request error");
                continue;
            }
        };
        let code = resp.status().as_u16();
        if matches!(code, 401..=403) {
            return Err(AuthError::oauth(format!(
                "codex model list rejected: http {code}"
            )));
        }
        if !resp.status().is_success() {
            continue;
        }
        let Ok(value) = resp.json::<Value>().await else {
            continue;
        };
        if let Some(models) = parse_body(&value) {
            return Ok(Some(models));
        }
    }
    Ok(None)
}

/// Parses a Codex `/codex/models` (or `/models`) body; `None` when it holds no usable model.
#[must_use]
pub fn parse_body(body: &Value) -> Option<Vec<DiscoveredModel>> {
    let list = body
        .get("models")
        .or_else(|| body.get("data"))?
        .as_array()?;
    let mut rows: Vec<(f64, DiscoveredModel)> = Vec::with_capacity(list.len());
    let mut listed: HashSet<&str> = HashSet::with_capacity(list.len());
    let mut workers: Vec<(f64, &str)> = Vec::new();
    for entry in list {
        let Some(slug) = non_empty(entry.get("slug")).or_else(|| non_empty(entry.get("id"))) else {
            continue;
        };
        if entry
            .get("visibility")
            .and_then(Value::as_str)
            .is_some_and(|v| v.eq_ignore_ascii_case("hide") || v.eq_ignore_ascii_case("hidden"))
        {
            continue;
        }
        let priority = entry
            .get("priority")
            .and_then(Value::as_f64)
            .filter(|p| p.is_finite())
            .unwrap_or(f64::MAX);
        let context = entry
            .get("context_window")
            .and_then(Value::as_u64)
            .filter(|&c| c > 0);
        rows.push((
            priority,
            model(slug, non_empty(entry.get("display_name")), context),
        ));
        listed.insert(slug);
        if let Some(plain) = slug.strip_suffix("-wm")
            && bundled_row(AuthProvider::OpenAiCodex, plain).is_some()
        {
            workers.push((priority, plain));
        }
    }
    // A worker slug also unlocks its plain id when the response does not list it.
    for (priority, plain) in workers {
        if listed.insert(plain) {
            rows.push((priority, model(plain, None, None)));
        }
    }
    rows.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.id.cmp(&b.1.id)));
    let mut seen = HashSet::with_capacity(rows.len());
    let models: Vec<DiscoveredModel> = rows
        .into_iter()
        .map(|(_, m)| m)
        .filter(|m| seen.insert(m.id.clone()))
        .collect();
    (!models.is_empty()).then_some(models)
}

fn model(slug: &str, display_name: Option<&str>, context: Option<u64>) -> DiscoveredModel {
    let bundled = bundled_row(AuthProvider::OpenAiCodex, slug);
    let display_name = bundled
        .map(|(name, ..)| name)
        .or(display_name)
        .unwrap_or(slug);
    let mut context_window = context
        .or(bundled.map(|(_, ctx, _)| ctx))
        .unwrap_or(DEFAULT_CONTEXT);
    if GPT_5_6_1M_SLUGS.contains(&slug) {
        context_window = context_window.max(1_000_000);
    }
    if let Some(maximum) = noruma_llm::openai_codex::context_window(slug, true) {
        context_window = context_window.max(maximum);
    }
    DiscoveredModel {
        id: slug.to_owned(),
        display_name: display_name.to_owned(),
        context_window,
        max_output_tokens: MAX_OUTPUT.min(context_window),
    }
}

fn non_empty(v: Option<&Value>) -> Option<&str> {
    v.and_then(Value::as_str).filter(|s| !s.is_empty())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn worker_slug_adds_bundled_plain_id() {
        let body = json!({ "models": [
            { "slug": "gpt-6-sol-wm", "priority": 1 },
            { "slug": "gpt-unknown-wm", "priority": 2 },
        ]});
        let models = parse_body(&body).expect("models");
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["gpt-6-sol", "gpt-6-sol-wm", "gpt-unknown-wm"]);
        assert_eq!(models[0].display_name, "GPT-6 Sol");
        assert_eq!(models[0].context_window, 272_000);
    }

    #[test]
    fn worker_slug_does_not_duplicate_listed_plain_id() {
        let body = json!({ "models": [
            { "slug": "gpt-6-sol-wm", "priority": 1 },
            { "slug": "gpt-6-sol", "display_name": "x", "context_window": 300000, "priority": 5 },
        ]});
        let models = parse_body(&body).expect("models");
        assert_eq!(models.len(), 2);
        let plain = models.iter().find(|m| m.id == "gpt-6-sol").expect("plain");
        assert_eq!(plain.context_window, 300_000);
    }

    #[test]
    fn gpt_5_6_slugs_floor_to_1m_context() {
        let body = json!({ "data": [
            { "id": "gpt-5.6-sol", "context_window": 400000 },
            { "id": "gpt-x", "context_window": 64000 },
        ]});
        let models = parse_body(&body).expect("models");
        let sol = models.iter().find(|m| m.id == "gpt-5.6-sol").expect("sol");
        assert_eq!(
            (sol.context_window, sol.max_output_tokens),
            (1_000_000, 128_000)
        );
        let x = models.iter().find(|m| m.id == "gpt-x").expect("x");
        assert_eq!((x.context_window, x.max_output_tokens), (64_000, 64_000));
    }

    #[test]
    fn empty_or_malformed_body_is_none() {
        assert!(parse_body(&json!({ "models": [] })).is_none());
        assert!(parse_body(&json!({ "models": {} })).is_none());
        assert!(
            parse_body(&json!({ "models": [{ "slug": "a", "visibility": "HIDDEN" }] })).is_none()
        );
    }
}
