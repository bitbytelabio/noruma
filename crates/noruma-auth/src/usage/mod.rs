//! Usage/quota models, Claude & Codex usage fetchers, header ingestion, and cache.

pub mod cache;
pub mod claude;
pub mod codex;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Scope identifying which part of a plan a quota limit belongs to.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct LimitScope {
    /// True for account-wide shared windows (e.g., Claude 5h/7d, Codex chat windows).
    pub shared: bool,
    /// Window identifier (`"5h"`, `"7d"`, `"extra"`, `"spend-cap"`, …).
    pub window_id: String,
    /// Optional model/feature tier (`"fable"`, `"mythos"`, `"opus"`, `"sonnet"`, `"spark"`, `"credits"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
}

/// How close a limit is to its ceiling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitStatus {
    /// Under the warning threshold.
    #[default]
    Ok,
    /// At or above the warning threshold (≥ 0.9), below the ceiling (or 100% while still allowed).
    Warning,
    /// At or above the ceiling (≥ 1.0) and gating requests.
    Exhausted,
}

/// Unit in which a limit is expressed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitUnit {
    /// Fraction of a window.
    #[default]
    Percent,
    /// US dollars.
    Usd,
    /// Provider credits.
    Credits,
}

/// One quota window or spend bucket.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UsageLimit {
    /// Stable id (`anthropic:5h`, `openai-codex:secondary`, …).
    pub id: String,
    /// Human label (`5h`, `7d`, `5h (Spark)`, …).
    pub label: String,
    /// Plan segment the limit belongs to.
    pub scope: LimitScope,
    /// Fraction used, 0.0–1.0.
    pub used_fraction: Option<f64>,
    /// Reset time in milliseconds since the Unix epoch.
    pub resets_at_ms: Option<i64>,
    /// Window length in milliseconds when known.
    pub window_ms: Option<i64>,
    /// Derived status.
    pub status: LimitStatus,
    /// Unit of `used_fraction`.
    pub unit: LimitUnit,
}

/// A provider usage snapshot.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UsageReport {
    /// Provider name (`"anthropic"` or `"openai-codex"`).
    pub provider: String,
    /// When the report was fetched, in milliseconds since the Unix epoch.
    pub fetched_at_ms: i64,
    /// Limits observed for the account.
    pub limits: Vec<UsageLimit>,
    /// Provider metadata (plan type, allowed flags, inactiveSharedGates, meterStates, …).
    pub metadata: Map<String, Value>,
}

impl UsageReport {
    /// Returns the limit with `id`, if present.
    pub fn limit(&self, id: &str) -> Option<&UsageLimit> {
        self.limits.iter().find(|l| l.id == id)
    }

    /// Returns the most-consumed shared limit, if any.
    pub fn most_used_shared(&self) -> Option<&UsageLimit> {
        self.limits
            .iter()
            .filter(|l| l.scope.shared)
            .max_by(|a, b| {
                a.used_fraction
                    .unwrap_or(0.0)
                    .total_cmp(&b.used_fraction.unwrap_or(0.0))
            })
    }
}

/// Status for a used fraction: exhausted at ≥ 1.0, warning at ≥ 0.9.
pub fn status_from_fraction(used: f64) -> LimitStatus {
    if used >= 1.0 {
        LimitStatus::Exhausted
    } else if used >= 0.9 {
        LimitStatus::Warning
    } else {
        LimitStatus::Ok
    }
}

/// Lowercases `name` and turns every run of non-alphanumerics into one `-`.
pub fn slugify(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_dash = true;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

/// Renders a window length as `90m`, `5h`, or `7d`.
///
/// Tolerates small rounding offsets (e.g., Codex's `17940`s → `5h`, `604740`s → `7d`).
pub fn label_from_window(seconds: i64) -> String {
    if seconds <= 0 {
        return "window".to_owned();
    }
    if seconds >= 86_000 {
        let days = ((seconds as f64) / 86_400.0).round() as i64;
        if (seconds - days * 86_400).abs() <= 600 {
            return format!("{days}d");
        }
    }
    if seconds >= 3_540 {
        let hours = ((seconds as f64) / 3_600.0).round() as i64;
        if (seconds - hours * 3_600).abs() <= 120 {
            return format!("{hours}h");
        }
    }
    let minutes = (seconds + 59) / 60;
    format!("{minutes}m")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shared(id: &str, used: Option<f64>, is_shared: bool) -> UsageLimit {
        UsageLimit {
            id: id.to_owned(),
            scope: LimitScope {
                shared: is_shared,
                ..LimitScope::default()
            },
            used_fraction: used,
            ..UsageLimit::default()
        }
    }

    #[test]
    fn slugify_edges() {
        assert_eq!(slugify(""), "");
        assert_eq!(slugify("---"), "");
        assert_eq!(slugify("!!"), "");
        assert_eq!(slugify("Café"), "caf");
        assert_eq!(slugify("a  b"), "a-b");
        assert_eq!(slugify("--A"), "a");
    }

    #[test]
    fn label_from_window_boundaries() {
        assert_eq!(label_from_window(0), "window");
        assert_eq!(label_from_window(-5), "window");
        assert_eq!(label_from_window(59), "1m");
        assert_eq!(label_from_window(61), "2m");
        assert_eq!(label_from_window(3540), "1h");
        assert_eq!(label_from_window(3539), "59m");
        assert_eq!(label_from_window(7200), "2h");
        assert_eq!(label_from_window(86_000), "1d");
        assert_eq!(label_from_window(87_001), "1451m");
    }

    #[test]
    fn status_from_fraction_nan_and_edges() {
        assert_eq!(status_from_fraction(f64::NAN), LimitStatus::Ok);
        assert_eq!(status_from_fraction(0.899_999_9), LimitStatus::Ok);
        assert_eq!(status_from_fraction(0.9), LimitStatus::Warning);
        assert_eq!(status_from_fraction(1.0), LimitStatus::Exhausted);
    }

    #[test]
    fn most_used_shared_ignores_unshared_and_treats_none_as_zero() {
        let report = UsageReport {
            limits: vec![
                shared("tier", Some(0.99), false),
                shared("none", None, true),
                shared("low", Some(0.1), true),
            ],
            ..UsageReport::default()
        };
        assert_eq!(
            report.most_used_shared().map(|l| l.id.as_str()),
            Some("low")
        );
        assert!(UsageReport::default().most_used_shared().is_none());
    }

    #[test]
    fn limit_scope_serde_camel_case() {
        let scope = LimitScope {
            shared: true,
            window_id: "5h".to_owned(),
            tier: None,
        };
        let v = serde_json::to_value(&scope).unwrap();
        assert_eq!(v, serde_json::json!({"shared": true, "windowId": "5h"}));
        let parsed: UsageReport = serde_json::from_str("{}").unwrap();
        assert_eq!(parsed, UsageReport::default());
    }
}
