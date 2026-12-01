//! OpenAI Codex (ChatGPT OAuth) usage fetcher and rate-limit header ingestion.

use std::time::Duration;

use noruma_llm::openai_codex::{CODEX_CLIENT_VERSION, CODEX_ORIGINATOR};
use serde_json::{Map, Value};

use super::{LimitScope, LimitUnit, UsageLimit, UsageReport, label_from_window, slugify, status_from_fraction};
use crate::store::{OAuthCredential, now_ms};

/// ChatGPT backend base.
pub const DEFAULT_BACKEND_BASE: &str = "https://chatgpt.com/backend-api";
/// Usage endpoint path, relative to the backend base.
pub const USAGE_PATH: &str = "/api/codex/usage";
/// Backoff after a soft usage failure.
pub const FAILURE_BACKOFF_MS: i64 = 10_000;

const MAX_ATTEMPTS: u32 = 2;
const BASE_RETRY_DELAY_MS: u64 = 400;

/// Primary (short) window id.
pub const ID_PRIMARY: &str = "openai-codex:primary";
/// Secondary (weekly) window id.
pub const ID_SECONDARY: &str = "openai-codex:secondary";
/// Spark (Codex mini) window id.
pub const ID_SPARK: &str = "openai-codex:spark";
/// Spend cap id.
pub const ID_SPEND_CAP: &str = "openai-codex:spend-cap";

/// Fetches the account usage report.
///
/// `Ok(None)` is a soft failure: back off for [`FAILURE_BACKOFF_MS`] and reuse the cache.
pub async fn fetch(
    http: &reqwest::Client,
    backend_base: &str,
    cred: &OAuthCredential,
) -> Result<Option<UsageReport>, String> {
    let base = backend_base.trim_end_matches('/');
    let url = format!("{base}{USAGE_PATH}");
    for attempt in 0..MAX_ATTEMPTS {
        if attempt > 0 {
            tokio::time::sleep(Duration::from_millis(BASE_RETRY_DELAY_MS)).await;
        }
        let mut req = http
            .get(&url)
            .header("authorization", format!("Bearer {}", cred.access))
            .header(
                "user-agent",
                format!("{CODEX_ORIGINATOR}/{CODEX_CLIENT_VERSION} (noruma)"),
            )
            .header("originator", CODEX_ORIGINATOR)
            .header("accept", "application/json")
            .timeout(Duration::from_secs(20));
        if let Some(account) = cred.account_id.as_deref().filter(|a| !a.trim().is_empty()) {
            req = req.header("chatgpt-account-id", account);
        }
        let resp = match req.send().await {
            Ok(r) => r,
            Err(_) if attempt + 1 < MAX_ATTEMPTS => continue,
            Err(e) => return Err(format!("codex usage request: {e}")),
        };
        let status = resp.status();
        if matches!(status.as_u16(), 401 | 403) {
            return Err(format!("codex usage rejected: http {}", status.as_u16()));
        }
        if !status.is_success() {
            return Ok(None);
        }
        let body = match resp.text().await {
            Ok(t) => t,
            Err(_) if attempt + 1 < MAX_ATTEMPTS => continue,
            Err(e) => return Err(format!("codex usage body: {e}")),
        };
        let value: Value = match serde_json::from_str(&body) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        return Ok(Some(parse_body(&value, now_ms())));
    }
    Ok(None)
}

/// Parses a Codex usage body into a report.
pub fn parse_body(body: &Value, now: i64) -> UsageReport {
    let mut limits = Vec::new();
    let mut metadata = Map::new();

    if let Some(plan) = body.get("plan_type").and_then(Value::as_str) {
        metadata.insert("planType".to_owned(), Value::String(plan.to_owned()));
    }
    if let Some(rate_limit) = body.get("rate_limit") {
        if let Some(allowed) = rate_limit.get("allowed").and_then(Value::as_bool) {
            metadata.insert("allowed".to_owned(), Value::Bool(allowed));
        }
        if let Some(reached) = rate_limit.get("limit_reached").and_then(Value::as_bool) {
            metadata.insert("limitReached".to_owned(), Value::Bool(reached));
        }
        if let Some(window) = rate_limit.get("primary_window") {
            push_window(&mut limits, window, ID_PRIMARY, "primary");
        }
        if let Some(window) = rate_limit.get("secondary_window") {
            push_window(&mut limits, window, ID_SECONDARY, "weekly");
        }
    }

    if let Some(entries) = body.get("additional_rate_limits").and_then(Value::as_array) {
        for entry in entries {
            let name = entry
                .get("limit_name")
                .and_then(Value::as_str)
                .or_else(|| entry.get("metered_feature").and_then(Value::as_str))
                .unwrap_or("additional");
            let feature = entry
                .get("metered_feature")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_ascii_lowercase();
            let slug = if feature.contains("bengalfox") || name.to_ascii_lowercase().contains("spark") {
                "spark".to_owned()
            } else {
                slugify(name)
            };
            let Some(rate_limit) = entry.get("rate_limit") else {
                continue;
            };
            if let Some(window) = rate_limit.get("primary_window") {
                push_window(&mut limits, window, &format!("openai-codex:{slug}"), name);
            }
            if let Some(window) = rate_limit.get("secondary_window") {
                push_window(
                    &mut limits,
                    window,
                    &format!("openai-codex:{slug}:weekly"),
                    name,
                );
            }
        }
    }

    if let Some(spend) = body.get("spend_control")
        && let Some(limit) = spend.get("individual_limit")
        && let (Some(limit_amount), Some(used_amount)) = (number(limit.get("limit")), number(limit.get("used")))
        && limit_amount > 0.0
    {
        let used_fraction = (used_amount / limit_amount).clamp(0.0, 4.0);
        limits.push(UsageLimit {
            id: ID_SPEND_CAP.to_owned(),
            label: "spend cap".to_owned(),
            scope: LimitScope::Shared,
            used_fraction: Some(used_fraction),
            window_ms: None,
            resets_at_ms: limit.get("reset_at").and_then(Value::as_i64).map(|s| s * 1000),
            unit: LimitUnit::Credits,
            status: status_from_fraction(used_fraction),
            tier: None,
        });
    }

    let overage = body.get("credit_overage");
    metadata.insert(
        "creditOverage".to_owned(),
        Value::Bool(
            overage
                .and_then(|o| o.get("status"))
                .and_then(Value::as_str)
                .is_some_and(|s| !matches!(s, "disabled" | "none")),
        ),
    );

    UsageReport {
        fetched_at_ms: now,
        limits,
        metadata,
    }
}

fn push_window(limits: &mut Vec<UsageLimit>, window: &Value, id: &str, label: &str) {
    let used = window
        .get("used_percent")
        .and_then(Value::as_f64)
        .or_else(|| window.get("usedFraction").and_then(Value::as_f64).map(|f| f * 100.0));
    let Some(used) = used else { return };
    let used_fraction = (used / 100.0).clamp(0.0, 4.0);
    let seconds = window
        .get("limit_window_seconds")
        .and_then(Value::as_i64)
        .or_else(|| window.get("window_minutes").and_then(Value::as_i64).map(|m| m * 60));
    let resets_at_ms = window
        .get("reset_at")
        .and_then(Value::as_i64)
        .map(|s| if s > 1_000_000_000_000 { s } else { s * 1000 })
        .or_else(|| {
            window
                .get("reset_after_seconds")
                .and_then(Value::as_i64)
                .map(|s| now_ms() + s * 1000)
        });
    limits.push(UsageLimit {
        id: id.to_owned(),
        label: seconds.map_or_else(|| label.to_owned(), label_from_window),
        scope: LimitScope::Shared,
        used_fraction: Some(used_fraction),
        window_ms: seconds.map(|s| s * 1000),
        resets_at_ms,
        unit: LimitUnit::Percent,
        status: status_from_fraction(used_fraction),
        tier: None,
    });
}

fn number(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// Limits from Codex response headers; `None` when no header is present.
pub fn ingest_headers(headers: &http::HeaderMap) -> Option<Vec<UsageLimit>> {
    let mut out = Vec::new();
    push_header(headers, &mut out, "x-codex-primary", ID_PRIMARY, "primary");
    push_header(headers, &mut out, "x-codex-secondary", ID_SECONDARY, "weekly");
    (!out.is_empty()).then_some(out)
}

fn push_header(
    headers: &http::HeaderMap,
    out: &mut Vec<UsageLimit>,
    prefix: &str,
    id: &str,
    label: &str,
) {
    let used = headers
        .get(format!("{prefix}-used-percent"))
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok());
    let Some(used) = used else { return };
    let used_fraction = (used / 100.0).clamp(0.0, 4.0);
    let seconds = headers
        .get(format!("{prefix}-window-minutes"))
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<i64>().ok())
        .map(|m| m * 60);
    let resets_at_ms = headers
        .get(format!("{prefix}-reset-at"))
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<i64>().ok())
        .map(|s| if s > 1_000_000_000_000 { s } else { s * 1000 });
    out.push(UsageLimit {
        id: id.to_owned(),
        label: seconds.map_or_else(|| label.to_owned(), label_from_window),
        scope: LimitScope::Shared,
        used_fraction: Some(used_fraction),
        window_ms: seconds.map(|s| s * 1000),
        resets_at_ms,
        unit: LimitUnit::Percent,
        status: status_from_fraction(used_fraction),
        tier: None,
    });
}
