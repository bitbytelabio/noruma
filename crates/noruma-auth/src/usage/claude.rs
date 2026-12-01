//! Claude Code Max usage/quota fetcher and rate-limit header ingestion.

use std::time::Duration;

use chrono::DateTime;
use noruma_llm::anthropic::claude_code_version;
use serde_json::{Map, Value};

use super::{LimitScope, LimitStatus, LimitUnit, UsageLimit, UsageReport, slugify, status_from_fraction};
use crate::store::{OAuthCredential, now_ms};

/// Public Anthropic API base.
pub const DEFAULT_API_BASE: &str = "https://api.anthropic.com";
/// OAuth usage endpoint path.
pub const USAGE_PATH: &str = "/api/oauth/usage";
/// Beta flags Claude Code sends with OAuth requests.
pub const BETAS: &str = "claude-code-20250219,oauth-2025-04-20,interleaved-thinking-2025-05-14,redact-thinking-2026-02-12,context-management-2025-06-27,prompt-caching-scope-2026-01-05,advanced-tool-use-2025-11-20,effort-2025-11-24,extended-cache-ttl-2025-04-11";
/// Backoff after a soft usage failure.
pub const FAILURE_BACKOFF_MS: i64 = 60_000;

/// Shared 5-hour window id.
pub const ID_FIVE_HOUR: &str = "anthropic:5h";
/// Shared weekly window id.
pub const ID_SEVEN_DAY: &str = "anthropic:7d";
/// Extra-usage / spend bucket id.
pub const ID_EXTRA: &str = "anthropic:extra";
/// Tier window for the Fable gate.
pub const ID_SEVEN_DAY_OI: &str = "anthropic:7d:fable";

const MAX_ATTEMPTS: u32 = 3;
const BASE_RETRY_DELAY_MS: u64 = 500;
const FIVE_HOUR_MS: i64 = 5 * 3_600_000;
const SEVEN_DAY_MS: i64 = 7 * 86_400_000;

/// Fetches the account usage report.
///
/// `Ok(None)` is a soft failure (rate limited, 5xx after retries, unparsable body):
/// callers should back off for [`FAILURE_BACKOFF_MS`] and reuse the cached report.
pub async fn fetch(
    http: &reqwest::Client,
    api_base: &str,
    cred: &OAuthCredential,
) -> Result<Option<UsageReport>, String> {
    let base = api_base.trim_end_matches('/');
    let url = format!("{base}{USAGE_PATH}");
    let mut last_status = None;
    for attempt in 0..MAX_ATTEMPTS {
        if attempt > 0 {
            tokio::time::sleep(Duration::from_millis(
                BASE_RETRY_DELAY_MS << (attempt - 1),
            ))
            .await;
        }
        let resp = match http
            .get(&url)
            .header("authorization", format!("Bearer {}", cred.access))
            .header("anthropic-version", "2023-06-01")
            .header("anthropic-beta", BETAS)
            .header(
                "user-agent",
                format!("claude-cli/{} (external, cli)", claude_code_version()),
            )
            .header("x-app", "cli")
            .header("accept", "application/json")
            .timeout(Duration::from_secs(30))
            .send()
            .await
        {
            Ok(r) => r,
            Err(_) if attempt + 1 < MAX_ATTEMPTS => continue,
            Err(e) => return Err(format!("claude usage request: {e}")),
        };
        let status = resp.status();
        last_status = Some(status.as_u16());
        if matches!(status.as_u16(), 401 | 403) {
            return Err(format!("claude usage rejected: http {}", status.as_u16()));
        }
        if !status.is_success() {
            if matches!(status.as_u16(), 429 | 500 | 502 | 503 | 504) && attempt + 1 < MAX_ATTEMPTS {
                continue;
            }
            return Ok(None);
        }
        let body = match resp.text().await {
            Ok(t) => t,
            Err(_) if attempt + 1 < MAX_ATTEMPTS => continue,
            Err(e) => return Err(format!("claude usage body: {e}")),
        };
        let value: Value = match serde_json::from_str(&body) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        return Ok(Some(parse_body(&value, now_ms())));
    }
    tracing::debug!(?last_status, "claude usage: retries exhausted");
    Ok(None)
}

/// Parses an OAuth usage body into a report.
pub fn parse_body(body: &Value, now: i64) -> UsageReport {
    let mut limits = Vec::new();

    let five_hour = body.get("five_hour");
    let seven_day = body.get("seven_day");
    let mut window_five = five_hour.and_then(|b| bucket_limit(b, ID_FIVE_HOUR, LimitScope::Shared, FIVE_HOUR_MS));
    let mut window_seven = seven_day.and_then(|b| bucket_limit(b, ID_SEVEN_DAY, LimitScope::Shared, SEVEN_DAY_MS));

    let mut scoped = Vec::new();
    if let Some(entries) = body.get("limits").and_then(Value::as_array) {
        for entry in entries {
            let kind = entry.get("kind").and_then(Value::as_str).unwrap_or_default();
            match kind {
                "session" if window_five.is_none() => {
                    window_five = scoped_from_entry(entry, ID_FIVE_HOUR, LimitScope::Shared, None, "5h");
                }
                "weekly_all" if window_seven.is_none() => {
                    window_seven = scoped_from_entry(entry, ID_SEVEN_DAY, LimitScope::Shared, None, "7d");
                }
                "weekly_scoped" => {
                    let display = entry
                        .pointer("/scope/model/display_name")
                        .and_then(Value::as_str)
                        .or_else(|| entry.get("display_name").and_then(Value::as_str))
                        .unwrap_or("scoped");
                    let slug = slugify(display);
                    if slug.is_empty() {
                        continue;
                    }
                    let id = format!("{ID_SEVEN_DAY}:{slug}");
                    if let Some(limit) =
                        scoped_from_entry(entry, &id, LimitScope::Tier, Some(slug.clone()), display)
                    {
                        scoped.push(limit);
                    }
                }
                _ => {}
            }
        }
    }

    if let Some(l) = window_five {
        limits.push(l);
    }
    if let Some(l) = window_seven {
        limits.push(l);
    }
    limits.extend(scoped);

    let mut metadata = Map::new();
    if let Some(meta) = body.get("metadata") {
        if let Some(obj) = meta.as_object() {
            metadata.extend(obj.clone());
        }
        if let Some(gates) = meta.get("inactiveSharedGates").and_then(Value::as_array) {
            let active: Vec<String> = gates
                .iter()
                .filter_map(Value::as_str)
                .map(slugify)
                .filter(|s| !s.is_empty())
                .collect();
            for slug in &active {
                match limits.iter_mut().find(|l| l.tier.as_deref() == Some(slug)) {
                    Some(l) => {
                        l.used_fraction = Some(1.0);
                        l.status = LimitStatus::Exhausted;
                    }
                    None => limits.push(UsageLimit {
                        id: format!("{ID_SEVEN_DAY}:{slug}"),
                        label: slug.clone(),
                        scope: LimitScope::Tier,
                        used_fraction: Some(1.0),
                        window_ms: Some(SEVEN_DAY_MS),
                        resets_at_ms: None,
                        unit: LimitUnit::Percent,
                        status: LimitStatus::Exhausted,
                        tier: Some(slug.clone()),
                    }),
                }
            }
            metadata.insert(
                "inactiveSharedGates".to_owned(),
                Value::Array(active.into_iter().map(Value::String).collect()),
            );
        }
    }

    if let Some(extra) = spend_limit(body) {
        limits.push(extra);
    }

    UsageReport {
        fetched_at_ms: now,
        limits,
        metadata,
    }
}

fn bucket_limit(bucket: &Value, id: &str, scope: LimitScope, window_ms: i64) -> Option<UsageLimit> {
    let used = bucket.get("utilization").and_then(Value::as_f64)?;
    let used_fraction = (used / 100.0).clamp(0.0, 4.0);
    Some(UsageLimit {
        id: id.to_owned(),
        label: super::label_from_window(window_ms / 1000),
        scope,
        used_fraction: Some(used_fraction),
        window_ms: Some(window_ms),
        resets_at_ms: bucket.get("resets_at").and_then(Value::as_str).and_then(iso_ms),
        unit: LimitUnit::Percent,
        status: status_from_fraction(used_fraction),
        tier: None,
    })
}

fn scoped_from_entry(
    entry: &Value,
    id: &str,
    scope: LimitScope,
    tier: Option<String>,
    label: &str,
) -> Option<UsageLimit> {
    let used = entry.get("percent").and_then(Value::as_f64)?;
    let used_fraction = (used / 100.0).clamp(0.0, 4.0);
    Some(UsageLimit {
        id: id.to_owned(),
        label: label.to_owned(),
        scope,
        used_fraction: Some(used_fraction),
        window_ms: None,
        resets_at_ms: entry.get("resets_at").and_then(Value::as_str).and_then(iso_ms),
        unit: LimitUnit::Percent,
        status: status_from_fraction(used_fraction),
        tier,
    })
}

/// Reads `spend` (USD) first, else `extra_usage` (credits).
fn spend_limit(body: &Value) -> Option<UsageLimit> {
    if let Some(spend) = body.get("spend") {
        let used = spend.get("used");
        let limit = spend.get("limit");
        let used_amount = money(used);
        let limit_amount = money(limit);
        if let (Some(used_amount), Some(limit_amount)) = (used_amount, limit_amount)
            && limit_amount > 0.0
        {
            let used_fraction = (used_amount / limit_amount).clamp(0.0, 4.0);
            return Some(UsageLimit {
                id: ID_EXTRA.to_owned(),
                label: "Extra usage".to_owned(),
                scope: LimitScope::Shared,
                used_fraction: Some(used_fraction),
                window_ms: None,
                resets_at_ms: spend.get("resets_at").and_then(Value::as_str).and_then(iso_ms),
                unit: LimitUnit::Usd,
                status: status_from_fraction(used_fraction),
                tier: None,
            });
        }
    }
    let extra = body.get("extra_usage")?;
    if !extra.get("is_enabled").and_then(Value::as_bool).unwrap_or(true) {
        return None;
    }
    let used = extra.get("used_credits").and_then(Value::as_f64)?;
    let limit = extra.get("monthly_limit").and_then(Value::as_f64)?;
    if limit <= 0.0 {
        return None;
    }
    let used_fraction = (used / limit).clamp(0.0, 4.0);
    Some(UsageLimit {
        id: ID_EXTRA.to_owned(),
        label: "Extra usage".to_owned(),
        scope: LimitScope::Shared,
        used_fraction: Some(used_fraction),
        window_ms: None,
        resets_at_ms: None,
        unit: LimitUnit::Credits,
        status: status_from_fraction(used_fraction),
        tier: None,
    })
}

fn money(v: Option<&Value>) -> Option<f64> {
    let v = v?;
    let minor = v.get("amount_minor").and_then(Value::as_f64)?;
    let exponent = v.get("exponent").and_then(Value::as_i64).unwrap_or(2);
    Some(minor / 10f64.powi(i32::try_from(exponent).ok()?))
}

fn iso_ms(s: &str) -> Option<i64> {
    DateTime::parse_from_rfc3339(s).ok().map(|d| d.timestamp_millis())
}

/// Limits from Claude Code response headers; `None` when no header is present.
pub fn ingest_headers(headers: &http::HeaderMap) -> Option<Vec<UsageLimit>> {
    let mut out = Vec::new();
    push_header(headers, &mut out, "anthropic-ratelimit-unified-5h", ID_FIVE_HOUR, "5h", LimitScope::Shared, None);
    push_header(headers, &mut out, "anthropic-ratelimit-unified-7d", ID_SEVEN_DAY, "7d", LimitScope::Shared, None);
    push_header(
        headers,
        &mut out,
        "anthropic-ratelimit-unified-7d_oi",
        ID_SEVEN_DAY_OI,
        "fable",
        LimitScope::Tier,
        Some("fable".to_owned()),
    );
    (!out.is_empty()).then_some(out)
}

#[allow(clippy::too_many_arguments)]
fn push_header(
    headers: &http::HeaderMap,
    out: &mut Vec<UsageLimit>,
    prefix: &str,
    id: &str,
    label: &str,
    scope: LimitScope,
    tier: Option<String>,
) {
    let util = headers
        .get(format!("{prefix}-utilization"))
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok());
    let Some(util) = util else { return };
    let used_fraction = util.clamp(0.0, 4.0);
    let resets_at_ms = headers
        .get(format!("{prefix}-reset"))
        .and_then(|v| v.to_str().ok())
        .and_then(parse_reset);
    out.push(UsageLimit {
        id: id.to_owned(),
        label: label.to_owned(),
        scope,
        used_fraction: Some(used_fraction),
        window_ms: None,
        resets_at_ms,
        unit: LimitUnit::Percent,
        status: status_from_fraction(used_fraction),
        tier,
    });
}

fn parse_reset(raw: &str) -> Option<i64> {
    let n: i64 = raw.trim().parse().ok()?;
    if n > 1_000_000_000_000 { Some(n) } else { Some(n * 1000) }
}
