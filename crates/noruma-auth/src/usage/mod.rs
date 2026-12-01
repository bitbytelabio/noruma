//! Usage/quota models, Claude & Codex usage fetchers, header ingestion, and cache.

pub mod cache;
pub mod claude;
pub mod codex;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Which part of the plan a limit belongs to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitScope {
    /// A window every model shares (5h, 7d).
    Shared,
    /// A per-model window.
    #[default]
    Model,
    /// A per-tier window (Claude `7d_oi`).
    Tier,
}

/// How close a limit is to its ceiling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitStatus {
    /// Under the warning threshold.
    #[default]
    Ok,
    /// At or above the warning threshold, below the ceiling.
    Warning,
    /// At or above the ceiling.
    Exhausted,
}

/// Unit in which a limit is expressed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitUnit {
    /// Fraction of a window.
    #[default]
    Percent,
    /// Provider credits.
    Credits,
    /// US dollars.
    Usd,
}

/// One quota window or spend bucket.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UsageLimit {
    /// Stable id (`anthropic:5h`, `openai-codex:secondary`, …).
    pub id: String,
    /// Human label (`5h`, `Weekly (Opus)`).
    pub label: String,
    /// Plan segment the limit belongs to.
    pub scope: LimitScope,
    /// Fraction used, 0.0–1.0.
    pub used_fraction: Option<f64>,
    /// Window length in milliseconds when known.
    pub window_ms: Option<i64>,
    /// Reset time in milliseconds since the Unix epoch.
    pub resets_at_ms: Option<i64>,
    /// Unit of `used_fraction`.
    pub unit: LimitUnit,
    /// Derived status.
    pub status: LimitStatus,
    /// Tier slug for `LimitScope::Tier`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
}

/// A provider usage snapshot.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UsageReport {
    /// When the report was fetched, in milliseconds since the Unix epoch.
    pub fetched_at_ms: i64,
    /// Limits observed for the account.
    pub limits: Vec<UsageLimit>,
    /// Provider metadata (plan type, allowed flags, …).
    pub metadata: Map<String, Value>,
}

impl UsageReport {
    /// Returns the limit with `id`, if present.
    pub fn limit(&self, id: &str) -> Option<&UsageLimit> {
        self.limits.iter().find(|l| l.id == id)
    }

    /// Returns the most-consumed limit among `scope`.
    pub fn most_used(&self, scope: LimitScope) -> Option<&UsageLimit> {
        self.limits
            .iter()
            .filter(|l| l.scope == scope)
            .max_by(|a, b| {
                a.used_fraction
                    .unwrap_or(0.0)
                    .total_cmp(&b.used_fraction.unwrap_or(0.0))
            })
    }
}

/// Status for a used fraction: exhausted at ≥ 1.0, warning at ≥ 0.85.
pub fn status_from_fraction(used: f64) -> LimitStatus {
    if used >= 1.0 {
        LimitStatus::Exhausted
    } else if used >= 0.85 {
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
pub fn label_from_window(seconds: i64) -> String {
    if seconds <= 0 {
        return "window".to_owned();
    }
    let minutes = (seconds + 59) / 60;
    if seconds % 86_400 == 0 {
        format!("{}d", seconds / 86_400)
    } else if seconds % 3_600 == 0 {
        format!("{}h", seconds / 3_600)
    } else {
        format!("{minutes}m")
    }
}
