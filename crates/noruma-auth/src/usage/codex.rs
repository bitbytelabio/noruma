//! OpenAI Codex (ChatGPT OAuth) usage fetcher and rate-limit header ingestion.

use std::time::Duration;

use noruma_llm::openai_codex::{CODEX_BASE_URL, codex_account_id_from_jwt};
use serde_json::{Map, Value, json};

use super::{
    LimitScope, LimitStatus, LimitUnit, UsageLimit, UsageReport, label_from_window, slugify,
    status_from_fraction,
};
use crate::contains_ascii_ignore_case;
use crate::error::{AuthError, Result};
use crate::store::{AuthProvider, OAuthCredential, now_ms};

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
) -> Result<Option<UsageReport>> {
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
        return Err(AuthError::oauth(format!(
            "codex usage rejected: http {code}"
        )));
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
        provider: AuthProvider::OpenAiCodex.as_str().to_owned(),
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
    let matches_spark = |s: &str| {
        contains_ascii_ignore_case(s, "spark") || contains_ascii_ignore_case(s, "bengalfox")
    };
    if limit_name.is_some_and(matches_spark) || metered_feature.is_some_and(matches_spark) {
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
        "x-codex-primary-used-percent",
        "x-codex-primary-window-minutes",
        "x-codex-primary-reset-at",
        ID_PRIMARY,
        "primary",
        explicitly_allowed,
    );
    push_header(
        headers,
        &mut out,
        "x-codex-secondary-used-percent",
        "x-codex-secondary-window-minutes",
        "x-codex-secondary-reset-at",
        ID_SECONDARY,
        "secondary",
        explicitly_allowed,
    );
    (!out.is_empty()).then_some(out)
}

#[allow(clippy::too_many_arguments)]
fn push_header(
    headers: &http::HeaderMap,
    out: &mut Vec<UsageLimit>,
    used_header: &str,
    window_header: &str,
    reset_header: &str,
    id: &str,
    fallback_window_id: &str,
    explicitly_allowed: bool,
) {
    let used = headers
        .get(used_header)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite());
    let Some(used) = used else { return };
    let used_fraction = (used / 100.0).clamp(0.0, 1.0);
    let seconds = headers
        .get(window_header)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<i64>().ok())
        .map(|m| m * 60);
    let resets_at_ms = headers
        .get(reset_header)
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

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: i64 = 1_700_000_000_000;

    fn headers(pairs: &[(&'static str, &str)]) -> http::HeaderMap {
        let mut h = http::HeaderMap::new();
        for (name, value) in pairs {
            h.insert(*name, value.parse().unwrap());
        }
        h
    }

    fn cap(spend: &Value) -> Option<ParsedSpendCap> {
        parse_spend_cap(&json!({"spend_control": spend}), NOW)
    }

    fn cap_fraction(ind: &Value) -> Option<f64> {
        cap(&json!({"individual_limit": ind})).and_then(|c| c.used_fraction)
    }

    #[test]
    fn resolve_reset_units_and_fallbacks() {
        assert_eq!(
            resolve_reset(Some(1_700_000_000), None, NOW),
            Some(1_700_000_000_000)
        );
        assert_eq!(
            resolve_reset(Some(1_700_000_000_001), None, NOW),
            Some(1_700_000_000_001)
        );
        assert_eq!(resolve_reset(Some(0), Some(5), NOW), Some(NOW + 5000));
        assert_eq!(resolve_reset(None, Some(-1), NOW), None);
        assert_eq!(resolve_reset(None, None, NOW), None);
    }

    #[test]
    fn number_accepts_numeric_strings() {
        assert_eq!(number(Some(&json!("12.5"))), Some(12.5));
        assert_eq!(number(Some(&json!(" 3 "))), Some(3.0));
        assert_eq!(number(Some(&json!(7))), Some(7.0));
        assert_eq!(number(Some(&json!("x"))), None);
        assert_eq!(number(Some(&json!(true))), None);
        assert_eq!(number(Some(&Value::Null)), None);
        assert_eq!(number(None), None);
    }

    #[test]
    fn additional_slug_rules() {
        assert_eq!(additional_slug(Some("GPT-5.3-Codex-Spark"), None), "spark");
        assert_eq!(additional_slug(None, Some("codex_bengalfox")), "spark");
        assert_eq!(additional_slug(Some("Foo Bar"), Some("codex_baz")), "baz");
        assert_eq!(
            additional_slug(None, Some("codex-other_thing")),
            "other-thing"
        );
        assert_eq!(additional_slug(None, None), "extra");
        assert_eq!(additional_slug(None, Some("___")), "extra");
    }

    #[test]
    fn display_name() {
        assert_eq!(additional_display_name("spark", Some("whatever")), "Spark");
        assert_eq!(additional_display_name("baz", Some("   ")), "baz");
        assert_eq!(additional_display_name("baz", None), "baz");
        assert_eq!(
            additional_display_name("baz", Some("  Baz Limit ")),
            "Baz Limit"
        );
    }

    #[test]
    fn spend_cap_fraction_precedence() {
        assert_eq!(
            cap_fraction(&json!({"used": 5, "limit": 10, "used_percent": 90})),
            Some(0.5)
        );
        assert_eq!(
            cap_fraction(&json!({"used": 5, "limit": 0, "used_percent": 90})),
            Some(0.9)
        );
        assert_eq!(cap_fraction(&json!({"remaining": 0})), Some(1.0));
        assert_eq!(cap_fraction(&json!({"remaining": 5})), None);
        assert!(cap(&json!({"individual_limit": {"remaining": 5}})).is_some());
        assert_eq!(
            cap_fraction(&json!({"used": "2", "limit": "8"})),
            Some(0.25)
        );
        assert_eq!(cap_fraction(&json!({"used": 20, "limit": 10})), Some(1.0));
        assert!(cap(&json!({"individual_limit": {}})).is_none());
        assert!(cap(&json!({"reached": true})).is_none());
    }

    #[test]
    fn credit_overage_gates() {
        let credits = json!({"credits": {"has_credits": true}});
        assert!(has_plan_credit_overage(&credits, Some(true), None));
        assert!(!has_plan_credit_overage(&credits, Some(false), None));
        assert!(!has_plan_credit_overage(&credits, None, None));
        assert!(has_plan_credit_overage(
            &json!({"credits": {"unlimited": true}}),
            Some(true),
            None
        ));
        assert!(!has_plan_credit_overage(
            &json!({"credits": {"unlimited": false, "has_credits": false}}),
            Some(true),
            None
        ));
        assert!(!has_plan_credit_overage(&json!({}), Some(true), None));
        assert!(!has_plan_credit_overage(
            &json!({"credits": {"has_credits": true, "overage_limit_reached": true}}),
            Some(true),
            None
        ));
        assert!(!has_plan_credit_overage(
            &json!({"credits": {"has_credits": true}, "spend_control": {"reached": true}}),
            Some(true),
            None
        ));

        let spent_unknown = ParsedSpendCap {
            used_fraction: Some(1.0),
            reached: None,
            resets_at_ms: None,
        };
        assert!(!has_plan_credit_overage(
            &credits,
            Some(true),
            Some(&spent_unknown)
        ));
        let spent_not_reached = ParsedSpendCap {
            used_fraction: Some(1.0),
            reached: Some(false),
            resets_at_ms: None,
        };
        assert!(has_plan_credit_overage(
            &credits,
            Some(true),
            Some(&spent_not_reached)
        ));
    }

    #[test]
    fn parse_body_edges() {
        assert!(parse_body(&json!({}), NOW).is_none());
        assert!(parse_body(&json!({"rate_limit": {}}), NOW).is_none());

        let r = parse_body(
            &json!({"rate_limit": {"allowed": true, "limit_reached": false}}),
            NOW,
        )
        .unwrap();
        assert!(r.limits.is_empty());
        assert_eq!(
            r.metadata["meterStates"]["chat"],
            json!({"allowed": true, "limitReached": false})
        );

        let r = parse_body(
            &json!({"spend_control": {"reached": true, "individual_limit": {"used": 5, "limit": 10}}}),
            NOW,
        )
        .unwrap();
        assert_eq!(r.metadata["allowed"], json!(false));
        assert_eq!(r.metadata["limitReached"], json!(true));
        assert_eq!(
            r.limit(ID_SPEND_CAP).unwrap().status,
            LimitStatus::Exhausted
        );

        let r = parse_body(
            &json!({"rate_limit": {
                "allowed": true,
                "limit_reached": false,
                "primary_window": null,
                "secondary_window": {"window_minutes": 300},
            }}),
            NOW,
        )
        .unwrap();
        assert!(r.limits.is_empty());

        let r = parse_body(
            &json!({"rate_limit": {
                "primary_window": {"usedFraction": 0.5, "window_minutes": 300},
                "secondary_window": {"used_percent": 250},
            }}),
            NOW,
        )
        .unwrap();
        let p = r.limit(ID_PRIMARY).unwrap();
        assert_eq!(p.used_fraction, Some(0.5));
        assert_eq!(p.window_ms, Some(18_000_000));
        assert_eq!(p.scope.window_id, "5h");
        assert_eq!(r.limit(ID_SECONDARY).unwrap().used_fraction, Some(1.0));

        let r = parse_body(
            &json!({"additional_rate_limits": [
                5,
                {"limit_name": "no rate limit"},
                {
                    "limit_name": "Foo Limit",
                    "metered_feature": "codex_foo",
                    "rate_limit": {"primary_window": {"used_percent": 10, "window_minutes": 300}},
                },
            ]}),
            NOW,
        )
        .unwrap();
        assert_eq!(r.limits.len(), 1);
        let l = &r.limits[0];
        assert_eq!(l.id, "openai-codex:foo:primary");
        assert_eq!(l.label, "5h (Foo Limit)");
        assert_eq!(l.scope.tier.as_deref(), Some("foo"));
    }

    #[test]
    fn codex_headers_status_and_fallbacks() {
        const P: &str = "x-codex-primary-used-percent";
        const W: &str = "x-codex-primary-window-minutes";
        const R: &str = "x-codex-primary-reset-at";
        let full = headers(&[(P, "100")]);
        for (status, expected) in [
            (Some(429), LimitStatus::Exhausted),
            (None, LimitStatus::Exhausted),
            (Some(200), LimitStatus::Warning),
            (Some(299), LimitStatus::Warning),
            (Some(300), LimitStatus::Exhausted),
        ] {
            assert_eq!(
                ingest_headers(&full, status).unwrap()[0].status,
                expected,
                "{status:?}"
            );
        }

        let l = &ingest_headers(&headers(&[(P, "10")]), None).unwrap()[0];
        assert_eq!(l.label, "primary");
        assert_eq!(l.window_ms, None);

        let l = &ingest_headers(&headers(&[(P, "10"), (W, "300"), (R, "1700000000")]), None)
            .unwrap()[0];
        assert_eq!(l.label, "5h");
        assert_eq!(l.resets_at_ms, Some(1_700_000_000_000));
        let l = &ingest_headers(&headers(&[(P, "10"), (R, "1700000000123")]), None).unwrap()[0];
        assert_eq!(l.resets_at_ms, Some(1_700_000_000_123));

        assert!(ingest_headers(&headers(&[(P, "NaN")]), None).is_none());
        assert!(ingest_headers(&headers(&[(P, "garbage")]), None).is_none());
        assert!(ingest_headers(&http::HeaderMap::new(), None).is_none());
    }
}
