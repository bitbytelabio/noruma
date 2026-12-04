//! Claude Code Max usage/quota fetcher and rate-limit header ingestion.

use std::collections::HashSet;
use std::time::Duration;

use chrono::DateTime;
use noruma_llm::anthropic::claude_code_version;
use serde_json::{Map, Value};

use super::{
    LimitScope, LimitStatus, LimitUnit, UsageLimit, UsageReport, slugify, status_from_fraction,
};
use crate::error::{AuthError, Result};
use crate::store::{AuthProvider, OAuthCredential, now_ms};

/// Public Anthropic API base.
pub const DEFAULT_API_BASE: &str = "https://api.anthropic.com";
/// OAuth usage endpoint path.
pub const USAGE_PATH: &str = "/api/oauth/usage";
/// Beta flags Claude Code sends with OAuth usage requests.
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
/// 5 hours in milliseconds.
pub const FIVE_HOUR_MS: i64 = 5 * 3_600_000;
/// 7 days in milliseconds.
pub const SEVEN_DAY_MS: i64 = 7 * 86_400_000;

/// Fetches the account usage report.
///
/// - `Err(..)` is returned ONLY for auth rejections (401/403).
/// - `Ok(None)` is a soft failure (429, 5xx after retries, transport error, unparsable/empty body):
///   callers back off for [`FAILURE_BACKOFF_MS`] and reuse the last-good cached report.
pub async fn fetch(
    http: &reqwest::Client,
    api_base: &str,
    cred: &OAuthCredential,
) -> Result<Option<UsageReport>> {
    let base = api_base.trim_end_matches('/');
    let url = format!("{base}{USAGE_PATH}");
    let mut last_status = None;
    let ua = format!("claude-cli/{} (external, cli)", claude_code_version());

    for attempt in 0..MAX_ATTEMPTS {
        let resp = match http
            .get(&url)
            .header("accept", "application/json, text/plain, */*")
            .header("content-type", "application/json")
            .header("user-agent", &ua)
            .header("authorization", format!("Bearer {}", cred.access))
            .header("anthropic-beta", BETAS)
            .timeout(Duration::from_secs(30))
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                tracing::debug!(attempt, %e, "claude usage request error");
                if attempt + 1 < MAX_ATTEMPTS {
                    tokio::time::sleep(Duration::from_millis(BASE_RETRY_DELAY_MS << attempt)).await;
                    continue;
                }
                return Ok(None);
            }
        };
        let status = resp.status();
        let code = status.as_u16();
        last_status = Some(code);

        if matches!(code, 401 | 403) {
            return Err(AuthError::oauth(format!(
                "claude usage rejected: http {code}"
            )));
        }
        // 429 is NOT retried: the usage endpoint is IP-rate-limited, so retrying deepens throttling.
        if code == 429 || matches!(code, 404 | 405 | 410 | 501) {
            return Ok(None);
        }
        if !status.is_success() {
            let retryable = matches!(code, 408 | 500 | 502 | 503 | 504);
            if retryable && attempt + 1 < MAX_ATTEMPTS {
                let retry_after = resp
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                let delay = retry_delay_ms(attempt, retry_after.as_deref());
                tokio::time::sleep(Duration::from_millis(delay)).await;
                continue;
            }
            return Ok(None);
        }
        let body = match resp.text().await {
            Ok(t) => t,
            Err(e) => {
                tracing::debug!(attempt, %e, "claude usage body error");
                if attempt + 1 < MAX_ATTEMPTS {
                    tokio::time::sleep(Duration::from_millis(BASE_RETRY_DELAY_MS << attempt)).await;
                    continue;
                }
                return Ok(None);
            }
        };
        if body.trim().is_empty() {
            return Ok(None);
        }
        let value: Value = match serde_json::from_str(&body) {
            Ok(v) => v,
            Err(_) => {
                if attempt + 1 < MAX_ATTEMPTS {
                    tokio::time::sleep(Duration::from_millis(BASE_RETRY_DELAY_MS << attempt)).await;
                    continue;
                }
                return Ok(None);
            }
        };
        if let Some(report) = parse_body(&value, now_ms()) {
            return Ok(Some(report));
        }
        return Ok(None);
    }
    tracing::debug!(?last_status, "claude usage: retries exhausted");
    Ok(None)
}

fn retry_delay_ms(attempt: u32, retry_after: Option<&str>) -> u64 {
    let baseline = BASE_RETRY_DELAY_MS << attempt;
    let Some(raw) = retry_after.map(str::trim).filter(|s| !s.is_empty()) else {
        return baseline;
    };
    if let Ok(secs) = raw.parse::<f64>()
        && secs.is_finite()
        && secs >= 0.0
    {
        return baseline.max((secs * 1000.0) as u64);
    }
    if let Ok(dt) = DateTime::parse_from_rfc2822(raw) {
        let delta = (dt.timestamp_millis() - now_ms()).max(0) as u64;
        return baseline.max(delta);
    }
    baseline
}

/// Parses an OAuth usage body into a report. Returns `None` when the body contains no usage data.
pub fn parse_body(body: &Value, now: i64) -> Option<UsageReport> {
    let obj = body.as_object()?;
    let mut limits = Vec::new();

    let mut window_five = obj.get("five_hour").and_then(|b| {
        bucket_limit(
            b,
            ID_FIVE_HOUR,
            "5h",
            LimitScope {
                shared: true,
                window_id: "5h".to_owned(),
                tier: None,
            },
            FIVE_HOUR_MS,
        )
    });
    let mut window_seven = obj.get("seven_day").and_then(|b| {
        bucket_limit(
            b,
            ID_SEVEN_DAY,
            "7d",
            LimitScope {
                shared: true,
                window_id: "7d".to_owned(),
                tier: None,
            },
            SEVEN_DAY_MS,
        )
    });

    let legacy_opus = obj.get("seven_day_opus").and_then(|b| {
        bucket_limit(
            b,
            "anthropic:7d:opus",
            "Claude 7 Day (Opus)",
            LimitScope {
                shared: false,
                window_id: "7d".to_owned(),
                tier: Some("opus".to_owned()),
            },
            SEVEN_DAY_MS,
        )
    });
    let legacy_sonnet = obj.get("seven_day_sonnet").and_then(|b| {
        bucket_limit(
            b,
            "anthropic:7d:sonnet",
            "Claude 7 Day (Sonnet)",
            LimitScope {
                shared: false,
                window_id: "7d".to_owned(),
                tier: Some("sonnet".to_owned()),
            },
            SEVEN_DAY_MS,
        )
    });

    let mut scoped = Vec::new();
    let mut seen_slugs = HashSet::new();
    let mut has_session_row = false;
    let mut has_weekly_all_row = false;

    let listed_array = obj.get("limits").and_then(Value::as_array);
    if let Some(entries) = listed_array {
        for entry in entries {
            let Some(kind) = entry.get("kind").and_then(Value::as_str) else {
                continue;
            };
            match kind {
                "session" => {
                    has_session_row = true;
                    if window_five.is_none() {
                        window_five = scoped_from_entry(
                            entry,
                            ID_FIVE_HOUR,
                            "5h",
                            LimitScope {
                                shared: true,
                                window_id: "5h".to_owned(),
                                tier: None,
                            },
                            FIVE_HOUR_MS,
                        );
                    }
                }
                "weekly_all" => {
                    has_weekly_all_row = true;
                    if window_seven.is_none() {
                        window_seven = scoped_from_entry(
                            entry,
                            ID_SEVEN_DAY,
                            "7d",
                            LimitScope {
                                shared: true,
                                window_id: "7d".to_owned(),
                                tier: None,
                            },
                            SEVEN_DAY_MS,
                        );
                    }
                }
                "weekly_scoped" => {
                    let Some(display) = entry
                        .pointer("/scope/model/display_name")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        continue;
                    };
                    let slug = slugify(display);
                    if slug.is_empty() || !seen_slugs.insert(slug.clone()) {
                        continue;
                    }
                    let id = format!("{ID_SEVEN_DAY}:{slug}");
                    if let Some(limit) = scoped_from_entry(
                        entry,
                        &id,
                        &format!("Claude 7 Day ({display})"),
                        LimitScope {
                            shared: false,
                            window_id: "7d".to_owned(),
                            tier: Some(slug),
                        },
                        SEVEN_DAY_MS,
                    ) {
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
    if let Some(l) = legacy_opus
        && !seen_slugs.contains("opus")
    {
        limits.push(l);
    }
    if let Some(l) = legacy_sonnet
        && !seen_slugs.contains("sonnet")
    {
        limits.push(l);
    }
    limits.extend(scoped);

    if let Some(extra) = spend_limit(obj) {
        limits.push(extra);
    }

    // Shared gates positively declared inactive by the live payload:
    // `limits` is an array, the legacy field is present and `null`, and `limits[]` has no row of that kind.
    let mut inactive_gates = Vec::new();
    if listed_array.is_some() {
        if obj.get("five_hour").is_some_and(Value::is_null) && !has_session_row {
            inactive_gates.push(Value::String("5h".to_owned()));
        }
        if obj.get("seven_day").is_some_and(Value::is_null) && !has_weekly_all_row {
            inactive_gates.push(Value::String("7d".to_owned()));
        }
    }

    if limits.is_empty() {
        return None;
    }

    let mut metadata = Map::new();
    if !inactive_gates.is_empty() {
        metadata.insert(
            "inactiveSharedGates".to_owned(),
            Value::Array(inactive_gates),
        );
    }

    Some(UsageReport {
        provider: AuthProvider::Anthropic.as_str().to_owned(),
        fetched_at_ms: now,
        limits,
        metadata,
    })
}

/// True when `report` accounts for every Claude shared gate (`5h` and `7d`), either via a
/// reported shared window or via `metadata.inactiveSharedGates`.
pub fn covers_shared_gates(report: &UsageReport) -> bool {
    let inactive = report
        .metadata
        .get("inactiveSharedGates")
        .and_then(Value::as_array);
    ["5h", "7d"].iter().all(|wid| {
        report
            .limits
            .iter()
            .any(|l| l.scope.shared && l.scope.window_id == *wid)
            || inactive.is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some(*wid)))
    })
}

fn bucket_limit(
    bucket: &Value,
    id: &str,
    label: &str,
    scope: LimitScope,
    window_ms: i64,
) -> Option<UsageLimit> {
    let used = bucket.get("utilization").and_then(Value::as_f64)?;
    if !used.is_finite() {
        return None;
    }
    let used_fraction = (used / 100.0).clamp(0.0, 1.0);
    Some(UsageLimit {
        id: id.to_owned(),
        label: label.to_owned(),
        scope,
        used_fraction: Some(used_fraction),
        window_ms: Some(window_ms),
        resets_at_ms: bucket
            .get("resets_at")
            .and_then(Value::as_str)
            .and_then(iso_ms),
        unit: LimitUnit::Percent,
        status: status_from_fraction(used_fraction),
    })
}

fn scoped_from_entry(
    entry: &Value,
    id: &str,
    label: &str,
    scope: LimitScope,
    window_ms: i64,
) -> Option<UsageLimit> {
    let used = entry.get("percent").and_then(Value::as_f64)?;
    if !used.is_finite() {
        return None;
    }
    let used_fraction = (used / 100.0).clamp(0.0, 1.0);
    Some(UsageLimit {
        id: id.to_owned(),
        label: label.to_owned(),
        scope,
        used_fraction: Some(used_fraction),
        window_ms: Some(window_ms),
        resets_at_ms: entry
            .get("resets_at")
            .and_then(Value::as_str)
            .and_then(iso_ms),
        unit: LimitUnit::Percent,
        status: status_from_fraction(used_fraction),
    })
}

/// Parses `spend` (USD) when present (overriding `extra_usage`), else legacy `extra_usage`.
fn spend_limit(obj: &Map<String, Value>) -> Option<UsageLimit> {
    match obj.get("spend") {
        Some(spend) if !spend.is_null() => parse_spend_extra_usage(spend),
        _ => obj.get("extra_usage").and_then(parse_legacy_extra_usage),
    }
}

fn parse_dollar_amount(
    amount_minor: Option<&Value>,
    exponent: Option<i64>,
    currency: Option<&Value>,
    currency_required: bool,
) -> Option<f64> {
    let minor = amount_minor?.as_i64()?;
    if minor < 0 {
        return None;
    }
    let exp = exponent?;
    if !(0..=12).contains(&exp) {
        return None;
    }
    match currency {
        None if currency_required => return None,
        Some(v) if !v.as_str().is_some_and(|c| c.eq_ignore_ascii_case("USD")) => return None,
        None | Some(_) => {}
    }
    let dollars = (minor as f64) / 10f64.powi(exp as i32);
    dollars.is_finite().then_some(dollars)
}

fn parse_spend_extra_usage(spend: &Value) -> Option<UsageLimit> {
    let obj = spend.as_object()?;
    if obj.get("enabled").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    if !obj.contains_key("limit") {
        return None;
    }
    let used_obj = obj.get("used")?.as_object()?;
    let used = parse_dollar_amount(
        used_obj.get("amount_minor"),
        used_obj.get("exponent").and_then(Value::as_i64),
        used_obj.get("currency"),
        true,
    )?;
    let resets_at_ms = obj
        .get("resets_at")
        .and_then(Value::as_str)
        .and_then(iso_ms);
    let limit_val = obj.get("limit")?;
    let (used_fraction, status) = if limit_val.is_null() {
        (None, LimitStatus::Ok)
    } else {
        let lim_obj = limit_val.as_object()?;
        let limit = parse_dollar_amount(
            lim_obj.get("amount_minor"),
            lim_obj.get("exponent").and_then(Value::as_i64),
            lim_obj.get("currency"),
            true,
        )?;
        if limit <= 0.0 {
            return None;
        }
        let frac = (used / limit).clamp(0.0, 1.0);
        let st = if used >= limit {
            LimitStatus::Exhausted
        } else {
            status_from_fraction(frac)
        };
        (Some(frac), st)
    };
    Some(UsageLimit {
        id: ID_EXTRA.to_owned(),
        label: "Claude Extra Usage".to_owned(),
        scope: LimitScope {
            shared: false,
            window_id: "extra".to_owned(),
            tier: None,
        },
        used_fraction,
        window_ms: None,
        resets_at_ms,
        unit: LimitUnit::Usd,
        status,
    })
}

fn parse_legacy_extra_usage(extra: &Value) -> Option<UsageLimit> {
    let obj = extra.as_object()?;
    if obj.get("is_enabled").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    if !obj.contains_key("monthly_limit") {
        return None;
    }
    let decimal_places = obj
        .get("decimal_places")
        .and_then(Value::as_i64)
        .unwrap_or(2);
    let used = parse_dollar_amount(
        obj.get("used_credits"),
        Some(decimal_places),
        obj.get("currency"),
        false,
    )?;
    let limit_val = obj.get("monthly_limit")?;
    let (used_fraction, status) = if limit_val.is_null() {
        (None, LimitStatus::Ok)
    } else {
        let limit = parse_dollar_amount(
            Some(limit_val),
            Some(decimal_places),
            obj.get("currency"),
            false,
        )?;
        if limit <= 0.0 {
            return None;
        }
        let frac = (used / limit).clamp(0.0, 1.0);
        let st = if used >= limit {
            LimitStatus::Exhausted
        } else {
            status_from_fraction(frac)
        };
        (Some(frac), st)
    };
    Some(UsageLimit {
        id: ID_EXTRA.to_owned(),
        label: "Claude Extra Usage".to_owned(),
        scope: LimitScope {
            shared: false,
            window_id: "extra".to_owned(),
            tier: None,
        },
        used_fraction,
        window_ms: None,
        resets_at_ms: None,
        unit: LimitUnit::Usd,
        status,
    })
}

fn iso_ms(s: &str) -> Option<i64> {
    DateTime::parse_from_rfc3339(s)
        .ok()
        .map(|d| d.timestamp_millis())
}

/// Limits from Claude Code response headers; `None` when no header is present.
pub fn ingest_headers(headers: &http::HeaderMap) -> Option<Vec<UsageLimit>> {
    let mut out = Vec::new();
    push_header(
        headers,
        &mut out,
        "anthropic-ratelimit-unified-5h-utilization",
        "anthropic-ratelimit-unified-5h-reset",
        ID_FIVE_HOUR,
        "5h",
        LimitScope {
            shared: true,
            window_id: "5h".to_owned(),
            tier: None,
        },
        FIVE_HOUR_MS,
    );
    push_header(
        headers,
        &mut out,
        "anthropic-ratelimit-unified-7d-utilization",
        "anthropic-ratelimit-unified-7d-reset",
        ID_SEVEN_DAY,
        "7d",
        LimitScope {
            shared: true,
            window_id: "7d".to_owned(),
            tier: None,
        },
        SEVEN_DAY_MS,
    );
    push_header(
        headers,
        &mut out,
        "anthropic-ratelimit-unified-7d_oi-utilization",
        "anthropic-ratelimit-unified-7d_oi-reset",
        ID_SEVEN_DAY_OI,
        "Claude 7 Day (Fable)",
        LimitScope {
            shared: false,
            window_id: "7d".to_owned(),
            tier: Some("fable".to_owned()),
        },
        SEVEN_DAY_MS,
    );
    (!out.is_empty()).then_some(out)
}

#[allow(clippy::too_many_arguments)]
fn push_header(
    headers: &http::HeaderMap,
    out: &mut Vec<UsageLimit>,
    util_header: &str,
    reset_header: &str,
    id: &str,
    label: &str,
    scope: LimitScope,
    window_ms: i64,
) {
    let util = headers
        .get(util_header)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite());
    let Some(util) = util else { return };
    let used_fraction = util.clamp(0.0, 1.0);
    let resets_at_ms = headers
        .get(reset_header)
        .and_then(|v| v.to_str().ok())
        .and_then(parse_reset);
    out.push(UsageLimit {
        id: id.to_owned(),
        label: label.to_owned(),
        scope,
        used_fraction: Some(used_fraction),
        window_ms: Some(window_ms),
        resets_at_ms,
        unit: LimitUnit::Percent,
        status: status_from_fraction(used_fraction),
    });
}

fn parse_reset(raw: &str) -> Option<i64> {
    let n: i64 = raw.trim().parse().ok()?;
    if n <= 0 {
        return None;
    }
    if n > 1_000_000_000_000 {
        Some(n)
    } else {
        Some(n * 1000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const NOW: i64 = 1_700_000_000_000;

    fn headers(pairs: &[(&'static str, &str)]) -> http::HeaderMap {
        let mut h = http::HeaderMap::new();
        for (name, value) in pairs {
            h.insert(*name, value.parse().unwrap());
        }
        h
    }

    fn gate() -> Value {
        json!({"utilization": 10.0})
    }

    fn extra(body: &Value) -> Option<UsageLimit> {
        parse_body(body, NOW).and_then(|r| r.limit(ID_EXTRA).cloned())
    }

    fn usd(minor: i64) -> Value {
        json!({"amount_minor": minor, "exponent": 2, "currency": "USD"})
    }

    fn spend(spend: &Value) -> Option<UsageLimit> {
        extra(&json!({"five_hour": gate(), "spend": spend}))
    }

    fn legacy(extra_usage: &Value) -> Option<UsageLimit> {
        extra(&json!({"five_hour": gate(), "extra_usage": extra_usage}))
    }

    #[test]
    fn retry_delay_baseline_and_retry_after() {
        assert_eq!(retry_delay_ms(0, None), 500);
        assert_eq!(retry_delay_ms(2, None), 2000);
        assert_eq!(retry_delay_ms(0, Some("3")), 3000);
        assert_eq!(retry_delay_ms(0, Some("0.1")), 500);
        for raw in ["-5", "inf", "NaN", "garbage", "", "  "] {
            assert_eq!(retry_delay_ms(0, Some(raw)), 500, "{raw:?}");
        }
        assert_eq!(
            retry_delay_ms(1, Some("Tue, 14 Nov 2023 22:13:20 GMT")),
            1000
        );
    }

    #[test]
    fn parse_reset_units() {
        assert_eq!(parse_reset("0"), None);
        assert_eq!(parse_reset("-1"), None);
        assert_eq!(parse_reset("abc"), None);
        assert_eq!(parse_reset("1999999999"), Some(1_999_999_999_000));
        assert_eq!(parse_reset("1000000000001"), Some(1_000_000_000_001));
        assert_eq!(parse_reset("1000000000000"), Some(1_000_000_000_000_000));
    }

    #[test]
    fn header_utilization_validation() {
        const U: &str = "anthropic-ratelimit-unified-5h-utilization";
        const R: &str = "anthropic-ratelimit-unified-5h-reset";
        for raw in ["abc", "NaN"] {
            assert!(ingest_headers(&headers(&[(U, raw)])).is_none(), "{raw}");
        }
        assert!(ingest_headers(&headers(&[(R, "1999999999")])).is_none());
        assert!(ingest_headers(&http::HeaderMap::new()).is_none());

        let l = &ingest_headers(&headers(&[(U, "1.7")])).unwrap()[0];
        assert_eq!(l.used_fraction, Some(1.0));
        assert_eq!(l.status, LimitStatus::Exhausted);

        let l = &ingest_headers(&headers(&[(U, "-0.2")])).unwrap()[0];
        assert_eq!(l.used_fraction, Some(0.0));

        let l = &ingest_headers(&headers(&[(U, " 0.5 "), (R, "bad")])).unwrap()[0];
        assert_eq!(l.id, ID_FIVE_HOUR);
        assert_eq!(l.used_fraction, Some(0.5));
        assert_eq!(l.resets_at_ms, None);
    }

    #[test]
    fn body_clamps_and_rejects() {
        let r = parse_body(
            &json!({"five_hour": {"utilization": 150.0}, "seven_day": {"utilization": -5.0}}),
            NOW,
        )
        .unwrap();
        assert_eq!(r.limit(ID_FIVE_HOUR).unwrap().used_fraction, Some(1.0));
        assert_eq!(r.limit(ID_SEVEN_DAY).unwrap().used_fraction, Some(0.0));

        assert!(parse_body(&json!([]), NOW).is_none());
        assert!(parse_body(&json!({}), NOW).is_none());
        assert!(parse_body(&json!({"five_hour": {}}), NOW).is_none());

        let r = parse_body(
            &json!({"five_hour": {"utilization": 10.0, "resets_at": "not a date"}}),
            NOW,
        )
        .unwrap();
        assert_eq!(r.limit(ID_FIVE_HOUR).unwrap().resets_at_ms, None);

        let null_gates = json!({"five_hour": null, "seven_day": null, "limits": []});
        assert!(parse_body(&null_gates, NOW).is_none());

        let with_spend = json!({
            "five_hour": null,
            "seven_day": null,
            "limits": [],
            "spend": {"enabled": true, "used": usd(100), "limit": usd(1000)},
        });
        let r = parse_body(&with_spend, NOW).unwrap();
        assert_eq!(r.metadata["inactiveSharedGates"], json!(["5h", "7d"]));
        assert!(r.limit(ID_EXTRA).is_some());
    }

    #[test]
    fn limits_array_precedence_and_dedupe() {
        let body = json!({
            "five_hour": {"utilization": 10.0},
            "seven_day_opus": {"utilization": 70.0},
            "limits": [
                {"kind": "session", "percent": 90.0},
                {"kind": "weekly_scoped", "percent": 40.0, "scope": {"model": {"display_name": "Opus"}}},
                {"kind": "weekly_scoped", "percent": 50.0, "scope": {"model": {"display_name": "opus"}}},
                {"kind": "weekly_scoped", "percent": 60.0, "scope": {"model": {"display_name": "  "}}},
                {"kind": "weekly_scoped", "percent": 60.0, "scope": {"model": {}}},
            ],
        });
        let r = parse_body(&body, NOW).unwrap();
        assert_eq!(r.limit(ID_FIVE_HOUR).unwrap().used_fraction, Some(0.1));
        let opus: Vec<_> = r
            .limits
            .iter()
            .filter(|l| l.id == "anthropic:7d:opus")
            .collect();
        assert_eq!(opus.len(), 1);
        assert!((opus[0].used_fraction.unwrap() - 0.4).abs() < 1e-9);
        assert_eq!(opus[0].label, "Claude 7 Day (Opus)");
        assert_eq!(r.limits.len(), 2);
    }

    #[test]
    fn spend_rejections() {
        let ok = spend(&json!({"enabled": true, "used": usd(2500), "limit": usd(5000)})).unwrap();
        assert_eq!(ok.used_fraction, Some(0.5));
        assert_eq!(ok.status, LimitStatus::Ok);
        assert_eq!(ok.unit, LimitUnit::Usd);

        let rejected = [
            json!({"enabled": true, "used": usd(2500), "limit": {"amount_minor": 0}}),
            json!({"enabled": true, "used": usd(2500), "limit": {"amount_minor": 0, "exponent": 2, "currency": "USD"}}),
            json!({"enabled": true, "used": {"amount_minor": 2500, "exponent": 2, "currency": "EUR"}, "limit": usd(5000)}),
            json!({"enabled": true, "used": {"amount_minor": 2500, "exponent": 2}, "limit": usd(5000)}),
            json!({"enabled": true, "used": usd(-1), "limit": usd(5000)}),
            json!({"enabled": true, "used": {"amount_minor": 2500, "exponent": 13, "currency": "USD"}, "limit": usd(5000)}),
            json!({"used": usd(2500), "limit": usd(5000)}),
            json!({"enabled": true, "used": usd(2500)}),
        ];
        for s in rejected {
            assert!(spend(&s).is_none(), "{s}");
        }

        let unlimited =
            spend(&json!({"enabled": true, "used": usd(2500), "limit": null})).unwrap();
        assert_eq!(unlimited.used_fraction, None);
        assert_eq!(unlimited.status, LimitStatus::Ok);

        let warn = spend(&json!({"enabled": true, "used": usd(4500), "limit": usd(5000)})).unwrap();
        assert!((warn.used_fraction.unwrap() - 0.9).abs() < 1e-9);
        assert_eq!(warn.status, LimitStatus::Warning);
    }

    #[test]
    fn legacy_extra_edges() {
        let l = legacy(&json!({"is_enabled": true, "used_credits": 250, "monthly_limit": 1000}))
            .unwrap();
        assert!((l.used_fraction.unwrap() - 0.25).abs() < 1e-9);

        let usd_ok = legacy(
            &json!({"is_enabled": true, "used_credits": 250, "monthly_limit": 1000, "currency": "usd"}),
        );
        assert!(usd_ok.is_some());
        let eur = legacy(
            &json!({"is_enabled": true, "used_credits": 250, "monthly_limit": 1000, "currency": "EUR"}),
        );
        assert!(eur.is_none());

        let null_limit =
            legacy(&json!({"is_enabled": true, "used_credits": 250, "monthly_limit": null}))
                .unwrap();
        assert_eq!(null_limit.used_fraction, None);

        assert!(
            legacy(&json!({"is_enabled": true, "used_credits": 250, "monthly_limit": 0})).is_none()
        );
        assert!(
            legacy(&json!({"is_enabled": true, "used_credits": 2.5, "monthly_limit": 1000}))
                .is_none()
        );
    }

    #[test]
    fn covers_shared_gates_variants() {
        let gate = |wid: &str, shared: bool| UsageLimit {
            scope: LimitScope {
                shared,
                window_id: wid.to_owned(),
                tier: None,
            },
            ..UsageLimit::default()
        };
        let mut r = UsageReport {
            limits: vec![gate("5h", true)],
            ..UsageReport::default()
        };
        assert!(!covers_shared_gates(&r));
        r.metadata
            .insert("inactiveSharedGates".to_owned(), json!(["7d"]));
        assert!(covers_shared_gates(&r));

        let r = UsageReport {
            limits: vec![gate("5h", true), gate("7d", false)],
            ..UsageReport::default()
        };
        assert!(!covers_shared_gates(&r));
        assert!(!covers_shared_gates(&UsageReport::default()));
    }
}
