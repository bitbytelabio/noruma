//! OpenAI Codex (ChatGPT OAuth) usage fetcher and rate-limit header ingestion.

use std::time::Duration;

use noruma_llm::openai_codex::{CODEX_BASE_URL, codex_account_id_from_jwt};
use serde_json::{Map, Value, json};

use super::{
    LimitScope, LimitStatus, LimitUnit, UsageLimit, UsageReport, label_from_window, slugify,
    status_from_fraction,
};
use crate::store::{OAuthCredential, PROVIDER_OPENAI_CODEX, now_ms};

/// ChatGPT backend base.
pub const DEFAULT_BACKEND_BASE: &str = CODEX_BASE_URL;
/// Usage endpoint path, relative to the backend base (`https://chatgpt.com/backend-api/wham/usage`).
pub const USAGE_PATH: &str = "/wham/usage";
/// Backoff after a soft usage failure.
pub const FAILURE_BACKOFF_MS: i64 = 10_000;

/// Primary (short) window id.
pub const ID_PRIMARY: &str = "openai-codex:primary";
/// Secondary (weekly) window id.
pub const ID_SECONDARY: &str = "openai-codex:secondary";
/// Spend cap id (credit-billed Business/Enterprise seats or overage cap).
pub const ID_SPEND_CAP: &str = "openai-codex:spend-cap";

/// Fetches the account usage report from `{backend_base}/wham/usage`.
///
/// - `Err(..)` is returned ONLY for auth rejections (401/403).
/// - `Ok(None)` is a soft failure (other HTTP statuses, transport error, unparsable/empty body).
pub async fn fetch(
    http: &reqwest::Client,
    backend_base: &str,
    cred: &OAuthCredential,
) -> Result<Option<UsageReport>, String> {
    let now = now_ms();
    if cred.access.is_empty() {
        return Ok(None);
    }
    let base = backend_base.trim_end_matches('/');
    let url = format!("{base}{USAGE_PATH}");
    let account_id = cred
        .account_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| codex_account_id_from_jwt(&cred.access));

    let mut req = http
        .get(&url)
        .header("authorization", format!("Bearer {}", cred.access))
        .header(
            "user-agent",
            format!("noruma/{}", env!("CARGO_PKG_VERSION")),
        )
        .header("accept", "application/json")
        .timeout(Duration::from_secs(20));
    if let Some(account) = account_id {
        req = req.header("chatgpt-account-id", account);
    }
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            tracing::debug!(%e, "codex usage request error");
            return Ok(None);
        }
    };
    let status = resp.status();
    let code = status.as_u16();
    if matches!(code, 401 | 403) {
        return Err(format!("codex usage rejected: http {code}"));
    }
    if !status.is_success() {
        return Ok(None);
    }
    let Ok(body) = resp.text().await else {
        return Ok(None);
    };
    let Ok(value) = serde_json::from_str::<Value>(&body) else {
        return Ok(None);
    };
    Ok(parse_body(&value, now))
}

struct ParsedSpendCap {
    used_fraction: Option<f64>,
    reached: Option<bool>,
    resets_at_ms: Option<i64>,
}

fn parse_spend_cap(body: &Value, now: i64) -> Option<ParsedSpendCap> {
    let spend = body.get("spend_control")?.as_object()?;
    let ind = spend.get("individual_limit")?.as_object()?;
    let used = number(ind.get("used"));
    let limit = number(ind.get("limit"));
    let remaining = number(ind.get("remaining"));
    let used_percent = number(ind.get("used_percent"));
    let raw_fraction = if let (Some(u), Some(l)) = (used, limit)
        && l > 0.0
    {
        Some(u / l)
    } else if let Some(pct) = used_percent {
        Some(pct / 100.0)
    } else if let Some(rem) = remaining
        && rem <= 0.0
    {
        Some(1.0)
    } else {
        None
    };
    if used.is_none() && limit.is_none() && remaining.is_none() && raw_fraction.is_none() {
        return None;
    }
    let resets_at_ms = resolve_reset(
        ind.get("reset_at").and_then(Value::as_i64),
        ind.get("reset_after_seconds").and_then(Value::as_i64),
        now,
    );
    Some(ParsedSpendCap {
        used_fraction: raw_fraction.map(|f| f.clamp(0.0, 1.0)),
        reached: spend.get("reached").and_then(Value::as_bool),
        resets_at_ms,
    })
}

fn has_plan_credit_overage(
    body: &Value,
    plan_limit_reached: Option<bool>,
    spend_cap: Option<&ParsedSpendCap>,
) -> bool {
    if plan_limit_reached != Some(true) {
        return false;
    }
    let Some(credits) = body.get("credits").and_then(Value::as_object) else {
        return false;
    };
    let unlimited = credits.get("unlimited").and_then(Value::as_bool) == Some(true);
    let has_credits = credits.get("has_credits").and_then(Value::as_bool) == Some(true);
    if !unlimited && !has_credits {
        return false;
    }
    if credits
        .get("overage_limit_reached")
        .and_then(Value::as_bool)
        == Some(true)
    {
        return false;
    }
    if body
        .get("spend_control")
        .and_then(|s| s.get("reached"))
        .and_then(Value::as_bool)
        == Some(true)
    {
        return false;
    }
    if let Some(cap) = spend_cap
        && cap.reached.is_none()
        && cap.used_fraction.unwrap_or(0.0) >= 1.0
    {
        return false;
    }
    true
}

fn is_request_allowed(
    allowed: Option<bool>,
    limit_reached: Option<bool>,
    credit_overage: bool,
) -> bool {
    if credit_overage && limit_reached == Some(true) {
        return true;
    }
    allowed == Some(true) && limit_reached == Some(false)
}

fn status_with_verdict(used_fraction: f64, explicitly_allowed: bool) -> LimitStatus {
    let st = status_from_fraction(used_fraction);
    if st == LimitStatus::Exhausted && explicitly_allowed {
        LimitStatus::Warning
    } else {
        st
    }
}

/// Parses a Codex `/wham/usage` body into a report. Returns `None` if no quota info is present.
pub fn parse_body(body: &Value, now: i64) -> Option<UsageReport> {
    let obj = body.as_object()?;
    let rate_limit = obj.get("rate_limit").and_then(Value::as_object);
    let additional_raw = obj
        .get("additional_rate_limits")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let spend_cap = parse_spend_cap(body, now);

    if rate_limit.is_none() && additional_raw.is_empty() && spend_cap.is_none() {
        return None;
    }

    let mut limits = Vec::new();
    let mut metadata = Map::new();
    let mut meter_states = Map::new();

    if let Some(plan) = obj.get("plan_type").and_then(Value::as_str) {
        metadata.insert("planType".to_owned(), Value::String(plan.to_owned()));
    }

    let plan_allowed = rate_limit.and_then(|rl| rl.get("allowed").and_then(Value::as_bool));
    let plan_limit_reached =
        rate_limit.and_then(|rl| rl.get("limit_reached").and_then(Value::as_bool));
    let credit_overage = has_plan_credit_overage(body, plan_limit_reached, spend_cap.as_ref());

    let (eff_allowed, eff_limit_reached) = if rate_limit.is_some() {
        if credit_overage {
            (Some(true), Some(false))
        } else {
            (plan_allowed, plan_limit_reached)
        }
    } else if let Some(ref cap) = spend_cap {
        (cap.reached.map(|r| !r), cap.reached)
    } else {
        (None, None)
    };

    if let Some(a) = eff_allowed {
        metadata.insert("allowed".to_owned(), Value::Bool(a));
    }
    if let Some(lr) = eff_limit_reached {
        metadata.insert("limitReached".to_owned(), Value::Bool(lr));
    }
    metadata.insert("creditOverage".to_owned(), Value::Bool(credit_overage));
    meter_states.insert(
        "chat".to_owned(),
        meter_state_json(eff_allowed, eff_limit_reached),
    );

    if let Some(rl) = rate_limit {
        let explicitly_allowed =
            is_request_allowed(plan_allowed, plan_limit_reached, credit_overage);
        if let Some(window) = rl.get("primary_window").filter(|w| !w.is_null()) {
            push_window(
                &mut limits,
                window,
                ID_PRIMARY,
                "primary",
                None,
                explicitly_allowed,
                now,
            );
        }
        if let Some(window) = rl.get("secondary_window").filter(|w| !w.is_null()) {
            push_window(
                &mut limits,
                window,
                ID_SECONDARY,
                "secondary",
                None,
                explicitly_allowed,
                now,
            );
        }
    }

    for entry in additional_raw {
        let Some(eobj) = entry.as_object() else {
            continue;
        };
        let Some(rl) = eobj.get("rate_limit").and_then(Value::as_object) else {
            continue;
        };
        let limit_name = eobj.get("limit_name").and_then(Value::as_str);
        let metered_feature = eobj.get("metered_feature").and_then(Value::as_str);
        let slug = additional_slug(limit_name, metered_feature);
        let display_name = additional_display_name(&slug, limit_name);
        let extra_allowed = rl.get("allowed").and_then(Value::as_bool);
        let extra_limit_reached = rl.get("limit_reached").and_then(Value::as_bool);
        // Plan credits do NOT fund separate metered features like Spark.
        let extra_explicitly_allowed =
            is_request_allowed(extra_allowed, extra_limit_reached, false);
        meter_states.insert(
            slug.clone(),
            meter_state_json(extra_allowed, extra_limit_reached),
        );
        if let Some(window) = rl.get("primary_window").filter(|w| !w.is_null()) {
            push_window(
                &mut limits,
                window,
                &format!("openai-codex:{slug}:primary"),
                "primary",
                Some((&slug, &display_name)),
                extra_explicitly_allowed,
                now,
            );
        }
        if let Some(window) = rl.get("secondary_window").filter(|w| !w.is_null()) {
            push_window(
                &mut limits,
                window,
                &format!("openai-codex:{slug}:secondary"),
                "secondary",
                Some((&slug, &display_name)),
                extra_explicitly_allowed,
                now,
            );
        }
    }

    if let Some(cap) = spend_cap {
        let status = match cap.reached {
            Some(true) => LimitStatus::Exhausted,
            Some(false) => cap
                .used_fraction
                .map_or(LimitStatus::Ok, |f| status_with_verdict(f, true)),
            None => cap
                .used_fraction
                .map_or(LimitStatus::Ok, status_from_fraction),
        };
        limits.push(UsageLimit {
            id: ID_SPEND_CAP.to_owned(),
            label: "Spend cap".to_owned(),
            scope: LimitScope {
                shared: true,
                window_id: "spend-cap".to_owned(),
                tier: Some("credits".to_owned()),
            },
            used_fraction: cap.used_fraction,
            window_ms: None,
            resets_at_ms: cap.resets_at_ms,
            unit: LimitUnit::Credits,
            status,
        });
    }

    if limits.is_empty() && eff_allowed.is_none() && eff_limit_reached.is_none() {
        return None;
    }

    metadata.insert("meterStates".to_owned(), Value::Object(meter_states));

    Some(UsageReport {
        provider: PROVIDER_OPENAI_CODEX.to_owned(),
        fetched_at_ms: now,
        limits,
        metadata,
    })
}

fn meter_state_json(allowed: Option<bool>, limit_reached: Option<bool>) -> Value {
    let mut m = Map::new();
    if let Some(a) = allowed {
        m.insert("allowed".to_owned(), Value::Bool(a));
    }
    if let Some(lr) = limit_reached {
        m.insert("limitReached".to_owned(), Value::Bool(lr));
    }
    Value::Object(m)
}

fn additional_slug(limit_name: Option<&str>, metered_feature: Option<&str>) -> String {
    let probe = format!(
        "{} {}",
        limit_name.unwrap_or_default(),
        metered_feature.unwrap_or_default()
    )
    .to_ascii_lowercase();
    if probe.contains("spark") || probe.contains("bengalfox") {
        return "spark".to_owned();
    }
    let source = metered_feature
        .or(limit_name)
        .unwrap_or("extra")
        .to_ascii_lowercase();
    let stripped = source
        .strip_prefix("codex_")
        .or_else(|| source.strip_prefix("codex-"))
        .unwrap_or(&source);
    let slug = slugify(stripped);
    if slug.is_empty() {
        "extra".to_owned()
    } else {
        slug
    }
}

fn additional_display_name(slug: &str, limit_name: Option<&str>) -> String {
    if slug == "spark" {
        return "Spark".to_owned();
    }
    if let Some(name) = limit_name
        && !name.trim().is_empty()
    {
        return name.trim().to_owned();
    }
    slug.to_owned()
}

fn resolve_reset(reset_at: Option<i64>, reset_after_seconds: Option<i64>, now: i64) -> Option<i64> {
    if let Some(ts) = reset_at
        && ts > 0
    {
        return Some(if ts > 1_000_000_000_000 {
            ts
        } else {
            ts * 1000
        });
    }
    reset_after_seconds
        .filter(|&s| s >= 0)
        .map(|s| now + s * 1000)
}

#[allow(clippy::too_many_arguments)]
fn push_window(
    limits: &mut Vec<UsageLimit>,
    window: &Value,
    id: &str,
    fallback_window_id: &str,
    tier_info: Option<(&str, &str)>,
    explicitly_allowed: bool,
    now: i64,
) {
    let used = window
        .get("used_percent")
        .and_then(Value::as_f64)
        .or_else(|| {
            window
                .get("usedFraction")
                .and_then(Value::as_f64)
                .map(|f| f * 100.0)
        });
    let Some(used) = used.filter(|v| v.is_finite()) else {
        return;
    };
    let used_fraction = (used / 100.0).clamp(0.0, 1.0);
    let seconds = window
        .get("limit_window_seconds")
        .and_then(Value::as_i64)
        .or_else(|| {
            window
                .get("window_minutes")
                .and_then(Value::as_i64)
                .map(|m| m * 60)
        });
    let resets_at_ms = resolve_reset(
        window.get("reset_at").and_then(Value::as_i64),
        window.get("reset_after_seconds").and_then(Value::as_i64),
        now,
    );
    let window_id = seconds.map_or_else(|| fallback_window_id.to_owned(), label_from_window);
    let label = match tier_info {
        Some((_, display)) => format!("{window_id} ({display})"),
        None => window_id.clone(),
    };
    limits.push(UsageLimit {
        id: id.to_owned(),
        label,
        scope: LimitScope {
            shared: true,
            window_id,
            tier: tier_info.map(|(slug, _)| slug.to_owned()),
        },
        used_fraction: Some(used_fraction),
        window_ms: seconds.map(|s| s * 1000),
        resets_at_ms,
        unit: LimitUnit::Percent,
        status: status_with_verdict(used_fraction, explicitly_allowed),
    });
}

fn number(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64().filter(|f| f.is_finite()),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|f| f.is_finite()),
        _ => None,
    }
}

/// Limits from Codex response headers; `None` when no header is present.
///
/// Pass `response_status = Some(200)` for 2xx responses so a 100% header on a succeeded request
/// stays `Warning` instead of marking the account `Exhausted`.
pub fn ingest_headers(
    headers: &http::HeaderMap,
    response_status: Option<u16>,
) -> Option<Vec<UsageLimit>> {
    let explicitly_allowed = response_status.is_some_and(|s| (200..300).contains(&s));
    let mut out = Vec::new();
    push_header(
        headers,
        &mut out,
        "x-codex-primary",
        ID_PRIMARY,
        "primary",
        explicitly_allowed,
    );
    push_header(
        headers,
        &mut out,
        "x-codex-secondary",
        ID_SECONDARY,
        "secondary",
        explicitly_allowed,
    );
    (!out.is_empty()).then_some(out)
}

fn push_header(
    headers: &http::HeaderMap,
    out: &mut Vec<UsageLimit>,
    prefix: &str,
    id: &str,
    fallback_window_id: &str,
    explicitly_allowed: bool,
) {
    let used = headers
        .get(format!("{prefix}-used-percent"))
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite());
    let Some(used) = used else { return };
    let used_fraction = (used / 100.0).clamp(0.0, 1.0);
    let seconds = headers
        .get(format!("{prefix}-window-minutes"))
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<i64>().ok())
        .map(|m| m * 60);
    let resets_at_ms = headers
        .get(format!("{prefix}-reset-at"))
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<i64>().ok())
        .filter(|&s| s > 0)
        .map(|s| if s > 1_000_000_000_000 { s } else { s * 1000 });
    let window_id = seconds.map_or_else(|| fallback_window_id.to_owned(), label_from_window);
    out.push(UsageLimit {
        id: id.to_owned(),
        label: window_id.clone(),
        scope: LimitScope {
            shared: true,
            window_id,
            tier: None,
        },
        used_fraction: Some(used_fraction),
        window_ms: seconds.map(|s| s * 1000),
        resets_at_ms,
        unit: LimitUnit::Percent,
        status: status_with_verdict(used_fraction, explicitly_allowed),
    });
}

/// True when `report` carries primary or secondary plan windows (so `spend-cap` is display-only).
pub fn has_plan_windows(report: &UsageReport) -> bool {
    report
        .limits
        .iter()
        .any(|l| l.id == ID_PRIMARY || l.id == ID_SECONDARY)
}

/// Returns a metadata marker JSON value representing header-sourced reports.
pub(crate) fn header_report_metadata() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("source".to_owned(), json!("ratelimit-headers"));
    m
}
