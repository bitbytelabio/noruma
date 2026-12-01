//! Usage body and header parsing for Claude and Codex against real omp payloads.

use noruma_auth::usage::{
    LimitStatus, LimitUnit, claude, codex, label_from_window, slugify, status_from_fraction,
};
use serde_json::{Value, json};

fn fixture(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    let raw = std::fs::read_to_string(&path).expect("read fixture");
    serde_json::from_str(&raw).expect("parse fixture json")
}

#[test]
fn claude_fixture_maps_windows_scoped_tier_and_spend() {
    let body = fixture("claude_usage.json");
    let report = claude::parse_body(&body, 1_000).expect("report");
    assert_eq!(report.provider, "anthropic");
    assert_eq!(report.fetched_at_ms, 1_000);
    assert!(claude::covers_shared_gates(&report));

    let five = report.limit("anthropic:5h").expect("5h window");
    assert!((five.used_fraction.unwrap() - 0.17).abs() < 1e-9);
    assert!(five.scope.shared);
    assert_eq!(five.scope.window_id, "5h");
    assert_eq!(five.window_ms, Some(claude::FIVE_HOUR_MS));

    let week = report.limit("anthropic:7d").expect("7d window");
    assert!((week.used_fraction.unwrap() - 0.75).abs() < 1e-9);
    assert!(week.scope.shared);
    assert_eq!(week.window_ms, Some(claude::SEVEN_DAY_MS));

    let fable = report
        .limit("anthropic:7d:fable")
        .expect("scoped fable tier");
    assert!(!fable.scope.shared);
    assert_eq!(fable.scope.tier.as_deref(), Some("fable"));
    assert_eq!(fable.status, LimitStatus::Exhausted);
    assert_eq!(fable.window_ms, Some(claude::SEVEN_DAY_MS));

    let extra = report.limit("anthropic:extra").expect("spend");
    assert!(!extra.scope.shared);
    assert_eq!(extra.unit, LimitUnit::Usd);
    assert!((extra.used_fraction.unwrap() - 0.75).abs() < 1e-9);
}

#[test]
fn claude_inactive_shared_gates_and_limits_fallback() {
    let body = json!({
        "five_hour": null,
        "seven_day": null,
        "limits": [
            { "kind": "weekly_all", "percent": 40.0, "is_active": false }
        ]
    });
    let report = claude::parse_body(&body, 2_000).expect("report");
    assert!(report.limit("anthropic:5h").is_none());
    let seven = report.limit("anthropic:7d").expect("7d from limits[]");
    assert!((seven.used_fraction.unwrap() - 0.4).abs() < 1e-9);
    // Only five_hour was null with no `session` row -> inactiveSharedGates = ["5h"].
    assert_eq!(
        report.metadata.get("inactiveSharedGates"),
        Some(&json!(["5h"]))
    );
    assert!(claude::covers_shared_gates(&report));
}

#[test]
fn claude_extra_usage_fallback_and_disabled_spend() {
    // Non-null `spend` with enabled: false overrides legacy `extra_usage` and produces no extra limit.
    let disabled_spend = json!({
        "five_hour": { "utilization": 10 },
        "spend": { "enabled": false },
        "extra_usage": { "is_enabled": true, "monthly_limit": 5000, "used_credits": 2500 }
    });
    let r1 = claude::parse_body(&disabled_spend, 1_000).expect("r1");
    assert!(r1.limit("anthropic:extra").is_none());

    // Absent `spend` falls back to `extra_usage` when `is_enabled: true`.
    let legacy = json!({
        "extra_usage": { "is_enabled": true, "monthly_limit": 5000, "used_credits": 5000 }
    });
    let r2 = claude::parse_body(&legacy, 2_000).expect("r2");
    let extra = r2.limit("anthropic:extra").expect("extra");
    assert_eq!(extra.unit, LimitUnit::Usd);
    assert_eq!(extra.status, LimitStatus::Exhausted);
    assert!((extra.used_fraction.unwrap() - 1.0).abs() < 1e-9);
}

#[test]
fn claude_headers_map_five_seven_and_fable() {
    let mut headers = http::HeaderMap::new();
    headers.insert(
        "anthropic-ratelimit-unified-5h-utilization",
        "0.42".parse().unwrap(),
    );
    headers.insert(
        "anthropic-ratelimit-unified-5h-reset",
        "2000000000".parse().unwrap(),
    );
    headers.insert(
        "anthropic-ratelimit-unified-7d_oi-utilization",
        "0.9".parse().unwrap(),
    );
    let limits = claude::ingest_headers(&headers).expect("headers");
    let five = limits.iter().find(|l| l.id == "anthropic:5h").expect("5h");
    assert!((five.used_fraction.unwrap() - 0.42).abs() < 1e-9);
    assert_eq!(five.resets_at_ms, Some(2_000_000_000_000));
    assert_eq!(five.window_ms, Some(claude::FIVE_HOUR_MS));
    let tier = limits
        .iter()
        .find(|l| l.id == "anthropic:7d:fable")
        .expect("tier");
    assert_eq!(tier.scope.tier.as_deref(), Some("fable"));
    assert_eq!(tier.status, LimitStatus::Warning);
}

#[test]
fn codex_fixture_maps_main_and_spark_windows() {
    let body = fixture("codex_usage.json");
    let report = codex::parse_body(&body, 5_000).expect("report");
    assert_eq!(report.provider, "openai-codex");
    assert_eq!(report.metadata.get("planType").unwrap(), "pro");
    assert_eq!(report.metadata.get("allowed").unwrap(), true);
    assert_eq!(report.metadata.get("limitReached").unwrap(), false);
    assert_eq!(report.metadata.get("creditOverage").unwrap(), false);

    let ids: Vec<&str> = report.limits.iter().map(|l| l.id.as_str()).collect();
    assert_eq!(
        ids,
        vec![
            "openai-codex:primary",
            "openai-codex:secondary",
            "openai-codex:spark:primary",
            "openai-codex:spark:secondary",
        ]
    );
    // 17940s -> 5h, 604740s -> 7d.
    assert_eq!(report.limits[0].scope.window_id, "5h");
    assert_eq!(report.limits[1].scope.window_id, "7d");
    assert!((report.limits[0].used_fraction.unwrap() - 0.04).abs() < 1e-9);
    assert!((report.limits[2].used_fraction.unwrap() - 0.17).abs() < 1e-9);
    assert_eq!(report.limits[2].scope.tier.as_deref(), Some("spark"));
    assert!((report.limits[3].used_fraction.unwrap() - 0.61).abs() < 1e-9);
}

#[test]
fn codex_credit_overage_keeps_plan_serving_but_not_spark() {
    let body = fixture("codex_credit_overage.json");
    let report = codex::parse_body(&body, 5_000).expect("report");
    assert_eq!(report.metadata.get("creditOverage").unwrap(), true);
    assert_eq!(report.metadata.get("allowed").unwrap(), true);
    assert_eq!(report.metadata.get("limitReached").unwrap(), false);
    assert_eq!(
        report.limit("openai-codex:primary").unwrap().status,
        LimitStatus::Warning
    );
    assert_eq!(
        report.limit("openai-codex:spark:primary").unwrap().status,
        LimitStatus::Exhausted
    );

    // Exhausted credits or tripped spend_control turns credit_overage off.
    let mut blocked = body.clone();
    blocked["credits"]["overage_limit_reached"] = json!(true);
    let r2 = codex::parse_body(&blocked, 5_000).expect("r2");
    assert_eq!(r2.metadata.get("creditOverage").unwrap(), false);
    assert_eq!(
        r2.limit("openai-codex:primary").unwrap().status,
        LimitStatus::Exhausted
    );
}

#[test]
fn codex_spend_cap_seat_uses_reached_verdict() {
    let body = fixture("codex_spend_cap.json");
    let report = codex::parse_body(&body, 5_000).expect("report");
    assert_eq!(report.limits.len(), 1);
    let cap = report.limit("openai-codex:spend-cap").expect("spend cap");
    assert_eq!(cap.unit, LimitUnit::Credits);
    assert!((cap.used_fraction.unwrap() - 0.9).abs() < 1e-9);
    // Backend reported `reached: true` below 100%, so status MUST be Exhausted.
    assert_eq!(cap.status, LimitStatus::Exhausted);
    assert_eq!(report.metadata.get("allowed").unwrap(), false);
    assert_eq!(report.metadata.get("limitReached").unwrap(), true);
}

#[test]
fn codex_team_allowed_at_100_percent_stays_warning() {
    let mut body = fixture("codex_usage.json");
    body["plan_type"] = json!("team");
    body["rate_limit"]["secondary_window"]["used_percent"] = json!(100);
    let report = codex::parse_body(&body, 5_000).expect("report");
    assert_eq!(
        report.limit("openai-codex:secondary").unwrap().status,
        LimitStatus::Warning
    );
}

#[test]
fn codex_headers_and_shared_helpers() {
    let mut headers = http::HeaderMap::new();
    headers.insert("x-codex-primary-used-percent", "100".parse().unwrap());
    headers.insert("x-codex-primary-window-minutes", "300".parse().unwrap());
    headers.insert("x-codex-secondary-used-percent", "80".parse().unwrap());
    headers.insert("x-codex-secondary-window-minutes", "10080".parse().unwrap());
    // 2xx response downgrades 100% header to Warning.
    let limits = codex::ingest_headers(&headers, Some(200)).expect("headers");
    assert_eq!(limits[0].label, "5h");
    assert_eq!(limits[0].status, LimitStatus::Warning);
    assert_eq!(limits[1].label, "7d");

    assert_eq!(status_from_fraction(0.0), LimitStatus::Ok);
    assert_eq!(status_from_fraction(0.85), LimitStatus::Ok);
    assert_eq!(status_from_fraction(0.90), LimitStatus::Warning);
    assert_eq!(status_from_fraction(1.0), LimitStatus::Exhausted);
    assert_eq!(slugify("Claude Opus 4.5 (1M)"), "claude-opus-4-5-1m");
    assert_eq!(label_from_window(17_940), "5h");
    assert_eq!(label_from_window(604_740), "7d");
    assert_eq!(label_from_window(5_400), "90m");
}
