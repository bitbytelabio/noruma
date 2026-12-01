//! Usage body and header parsing for Claude and Codex.

use serde_json::json;
use noruma_auth::usage::{LimitScope, LimitStatus, LimitUnit, claude, codex};

#[test]
fn claude_body_maps_windows_scoped_tiers_and_spend() {
    let body = json!({
        "five_hour": { "utilization": 12.5, "resets_at": "2026-12-02T10:30:00Z" },
        "seven_day": { "utilization": 40.0, "resets_at": "2026-12-08T00:00:00Z" },
        "seven_day_opus": { "utilization": 90.0 },
        "limits": [
            { "kind": "weekly_scoped", "percent": 100.0,
              "scope": { "model": { "display_name": "Claude Opus 4.5" } } }
        ],
        "spend": {
            "used": { "amount_minor": 750, "exponent": 2, "currency": "USD" },
            "limit": { "amount_minor": 1000, "exponent": 2, "currency": "USD" }
        },
        "metadata": { "inactiveSharedGates": ["mythos"] }
    });
    let report = claude::parse_body(&body, 1_000);
    assert_eq!(report.fetched_at_ms, 1_000);

    let five = report.limit("anthropic:5h").expect("5h window");
    assert!((five.used_fraction.unwrap() - 0.125).abs() < 1e-9);
    assert_eq!(five.scope, LimitScope::Shared);
    assert_eq!(five.resets_at_ms, Some(1_796_207_400_000));

    let week = report.limit("anthropic:7d").expect("7d window");
    assert!((week.used_fraction.unwrap() - 0.4).abs() < 1e-9);

    let opus = report.limit("anthropic:7d:claude-opus-4-5").expect("scoped tier");
    assert_eq!(opus.scope, LimitScope::Tier);
    assert_eq!(opus.status, LimitStatus::Exhausted);

    // `inactiveSharedGates` marks the named gate exhausted even without a matching limit.
    let mythos = report.limit("anthropic:7d:mythos").expect("inactive gate");
    assert_eq!(mythos.status, LimitStatus::Exhausted);

    let extra = report.limit("anthropic:extra").expect("spend");
    assert_eq!(extra.unit, LimitUnit::Usd);
    assert!((extra.used_fraction.unwrap() - 0.75).abs() < 1e-9);
}

#[test]
fn claude_extra_usage_falls_back_to_credits() {
    let body = json!({
        "extra_usage": { "is_enabled": true, "monthly_limit": 1000, "used_credits": 250 }
    });
    let report = claude::parse_body(&body, 2_000);
    let extra = report.limit("anthropic:extra").expect("credits bucket");
    assert_eq!(extra.unit, LimitUnit::Credits);
    assert!((extra.used_fraction.unwrap() - 0.25).abs() < 1e-9);
}

#[test]
fn claude_headers_map_five_and_tier_windows() {
    let mut headers = http::HeaderMap::new();
    headers.insert("anthropic-ratelimit-unified-5h-utilization", "0.42".parse().unwrap());
    headers.insert("anthropic-ratelimit-unified-5h-reset", "2000000000".parse().unwrap());
    headers.insert("anthropic-ratelimit-unified-7d_oi-utilization", "0.9".parse().unwrap());
    let limits = claude::ingest_headers(&headers).expect("headers");
    let five = limits.iter().find(|l| l.id == "anthropic:5h").expect("5h");
    assert!((five.used_fraction.unwrap() - 0.42).abs() < 1e-9);
    assert_eq!(five.resets_at_ms, Some(2_000_000_000_000));
    let tier = limits.iter().find(|l| l.id == "anthropic:7d:fable").expect("tier");
    assert_eq!(tier.tier.as_deref(), Some("fable"));
    assert_eq!(tier.status, LimitStatus::Warning);
}

#[test]
fn codex_body_maps_windows_spark_and_spend_cap() {
    let body = json!({
        "plan_type": "plus",
        "rate_limit": {
            "allowed": true,
            "limit_reached": false,
            "primary_window": { "used_percent": 0, "limit_window_seconds": 18000, "reset_at": 2_000_000_000 },
            "secondary_window": { "used_percent": 100, "limit_window_seconds": 604800, "reset_at": 2_000_500_000 }
        },
        "additional_rate_limits": [{
            "limit_name": "GPT-5.3-Codex-Spark",
            "metered_feature": "codex_bengalfox",
            "rate_limit": { "primary_window": { "used_percent": 50, "limit_window_seconds": 18000 } }
        }],
        "spend_control": { "individual_limit": { "limit": "1000", "used": "250", "reset_at": 2_000_600_000 } },
        "credit_overage": { "status": "enabled" }
    });
    let report = codex::parse_body(&body, 5_000);

    let primary = report.limit("openai-codex:primary").expect("primary");
    assert!((primary.used_fraction.unwrap()).abs() < 1e-9);
    assert_eq!(primary.label, "5h");
    assert_eq!(primary.resets_at_ms, Some(2_000_000_000_000));

    let secondary = report.limit("openai-codex:secondary").expect("secondary");
    assert_eq!(secondary.status, LimitStatus::Exhausted);
    assert_eq!(secondary.label, "7d");

    let spark = report.limit("openai-codex:spark").expect("spark");
    assert!((spark.used_fraction.unwrap() - 0.5).abs() < 1e-9);

    let cap = report.limit("openai-codex:spend-cap").expect("spend cap");
    assert_eq!(cap.unit, LimitUnit::Credits);
    assert!((cap.used_fraction.unwrap() - 0.25).abs() < 1e-9);

    assert_eq!(report.metadata.get("planType").unwrap(), "plus");
    assert_eq!(report.metadata.get("creditOverage").unwrap(), true);
}

#[test]
fn codex_headers_map_primary_and_secondary() {
    let mut headers = http::HeaderMap::new();
    headers.insert("x-codex-primary-used-percent", "25".parse().unwrap());
    headers.insert("x-codex-primary-window-minutes", "300".parse().unwrap());
    headers.insert("x-codex-secondary-used-percent", "80".parse().unwrap());
    headers.insert("x-codex-secondary-window-minutes", "10080".parse().unwrap());
    let limits = codex::ingest_headers(&headers).expect("headers");
    assert_eq!(limits.len(), 2);
    assert_eq!(limits[0].label, "5h");
    assert_eq!(limits[0].window_ms, Some(18_000_000));
    assert_eq!(limits[1].label, "7d");
}

#[test]
fn status_thresholds() {
    assert_eq!(noruma_auth::usage::status_from_fraction(0.0), LimitStatus::Ok);
    assert_eq!(noruma_auth::usage::status_from_fraction(0.85), LimitStatus::Warning);
    assert_eq!(noruma_auth::usage::status_from_fraction(1.0), LimitStatus::Exhausted);
    assert_eq!(noruma_auth::usage::slugify("Claude Opus 4.5 (1M)"), "claude-opus-4-5-1m");
    assert_eq!(noruma_auth::usage::label_from_window(18_000), "5h");
    assert_eq!(noruma_auth::usage::label_from_window(604_800), "7d");
    assert_eq!(noruma_auth::usage::label_from_window(5_400), "90m");
}
