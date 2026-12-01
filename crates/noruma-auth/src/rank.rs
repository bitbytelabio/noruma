//! Account ranking: a 12-step comparator over blocks, plan windows, reserve, and drain urgency.

use std::cmp::Ordering;

use crate::store::{Account, PROVIDER_ANTHROPIC, PROVIDER_OPENAI_CODEX};
use crate::usage::{LimitStatus, UsageLimit, UsageReport, claude, codex};

/// Plan gating is inactive because the gateway has no model plan catalog.
pub const PLAN_GATE_ACTIVE: bool = false;

const METRIC_EPSILON: f64 = 1e-9;
const CLAUDE_PRIMARY_DEFAULT_MS: i64 = 5 * 3_600_000;
const CLAUDE_SECONDARY_DEFAULT_MS: i64 = 7 * 86_400_000;
const CODEX_PRIMARY_DEFAULT_MS: i64 = 3_600_000;
const CODEX_SECONDARY_DEFAULT_MS: i64 = 7 * 86_400_000;
const FIVE_HOURS_MS: i64 = 5 * 3_600_000;
const PRIMARY_HOT_FRACTION: f64 = 0.85;
const RESERVE_USED_THRESHOLD: f64 = 0.90;

/// Normalized Codex subscription plan class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodexPlanClass {
    Pro,
    Paid,
    Free,
    Unknown,
}

/// Normalizes a Codex `plan_type` string into `Pro`, `Paid`, `Free`, or `Unknown`.
pub fn normalize_codex_plan_type(plan_type: &str) -> CodexPlanClass {
    let normalized = plan_type
        .trim()
        .to_ascii_lowercase()
        .replace([' ', '-'], "_");
    let stripped = normalized.strip_prefix("chatgpt_").unwrap_or(&normalized);
    if stripped.is_empty() {
        return CodexPlanClass::Unknown;
    }
    if stripped == "prolite" || stripped == "pro_lite" {
        return CodexPlanClass::Paid;
    }
    let tokens: Vec<&str> = stripped.split('_').collect();
    if tokens.iter().any(|t| matches!(*t, "pro" | "promax")) {
        return CodexPlanClass::Pro;
    }
    if tokens.iter().any(|t| {
        matches!(
            *t,
            "plus"
                | "team"
                | "business"
                | "enterprise"
                | "edu"
                | "education"
                | "teacher"
                | "teachers"
                | "health"
                | "gov"
                | "government"
        )
    }) {
        return CodexPlanClass::Paid;
    }
    if tokens.iter().any(|t| matches!(*t, "free" | "go")) {
        return CodexPlanClass::Free;
    }
    CodexPlanClass::Unknown
}

/// A candidate account with its latest usage and block state.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// Redacted account summary.
    pub account: Account,
    /// Latest usage report (fetched or header-merged).
    pub usage: Option<UsageReport>,
    /// Candidate position after initial ordering, used as final tie-break.
    pub order_pos: i64,
    /// Latest block deadline across applicable scopes, if any.
    pub blocked_until: Option<i64>,
    /// Scope that produced the block, for diagnostics.
    pub blocked_scope: Option<String>,
}

/// Values derived from one candidate and used by the 12-step comparator.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    /// A block is in force.
    pub blocked: bool,
    /// Renewable plan allowance is spent (used ≥ 1.0 even if credit overage still serves).
    pub allowance_spent: bool,
    /// Any scoped window has ≤ 10% remaining (used ≥ 0.90).
    pub in_reserve: bool,
    /// Codex priority boost: 5h primary at 0% used (or uncapped chat primary).
    pub priority_boost: bool,
    /// At least one scoped plan window is known.
    pub measured: bool,
    /// Primary window used fraction (defaults to 0.5 when absent for comparison).
    pub primary_used: Option<f64>,
    /// Secondary window used fraction (defaults to 0.5 when absent for comparison).
    pub secondary_used: Option<f64>,
    /// Secondary required headroom drain per hour until reset.
    pub secondary_drain: f64,
    /// Primary required headroom drain per hour until reset.
    pub primary_drain: f64,
}

fn claude_model_family(model: &str) -> Option<&'static str> {
    let lower = model.to_ascii_lowercase();
    if lower.contains("fable") {
        Some("fable")
    } else if lower.contains("mythos") {
        Some("mythos")
    } else if lower.contains("opus") {
        Some("opus")
    } else if lower.contains("sonnet") {
        Some("sonnet")
    } else {
        None
    }
}

pub(crate) fn is_codex_spark(model: &str) -> bool {
    model.to_ascii_lowercase().contains("spark")
}

/// Returns the quota limits in `report` that apply to `(provider, model)`.
pub fn scoped_limits<'a>(
    provider: &str,
    model: &str,
    report: &'a UsageReport,
) -> Vec<&'a UsageLimit> {
    if provider == PROVIDER_ANTHROPIC {
        let family = claude_model_family(model);
        if matches!(family, Some("fable" | "mythos")) {
            let scoped_weekly: Vec<&UsageLimit> = report
                .limits
                .iter()
                .filter(|l| {
                    !l.scope.shared
                        && matches!(l.scope.tier.as_deref(), Some("fable" | "mythos"))
                        && (l.scope.window_id.is_empty() || l.scope.window_id == "7d")
                })
                .collect();
            let labelled: Vec<&UsageLimit> = scoped_weekly
                .iter()
                .copied()
                .filter(|l| l.scope.tier.as_deref() == family)
                .collect();
            let active_tiers = if labelled.is_empty() {
                scoped_weekly
            } else {
                labelled
            };
            return report
                .limits
                .iter()
                .filter(|l| l.scope.shared || active_tiers.iter().any(|t| std::ptr::eq(*t, *l)))
                .collect();
        }
        report
            .limits
            .iter()
            .filter(|l| l.scope.shared || (family.is_some() && l.scope.tier.as_deref() == family))
            .collect()
    } else {
        let spark = is_codex_spark(model);
        let has_plan = codex::has_plan_windows(report);
        report
            .limits
            .iter()
            .filter(|l| {
                if spark {
                    l.id.starts_with("openai-codex:spark:")
                } else if has_plan {
                    l.id == codex::ID_PRIMARY || l.id == codex::ID_SECONDARY
                } else {
                    l.id == codex::ID_SPEND_CAP
                }
            })
            .collect()
    }
}

/// Returns true if any scoped limit in `report` is currently `Exhausted` (and not already reset).
pub fn scoped_exhausted_reset_ms(
    provider: &str,
    model: &str,
    report: &UsageReport,
    now: i64,
) -> Option<Option<i64>> {
    let mut any_exhausted = false;
    let mut latest_reset: Option<i64> = None;
    for l in scoped_limits(provider, model, report) {
        if let Some(reset) = l.resets_at_ms
            && reset <= now
        {
            continue;
        }
        if l.status == LimitStatus::Exhausted {
            any_exhausted = true;
            if let Some(reset) = l.resets_at_ms {
                latest_reset = Some(latest_reset.map_or(reset, |cur| cur.max(reset)));
            }
        }
    }
    any_exhausted.then_some(latest_reset)
}

/// True when any scoped non-expired limit in `report` has spent its renewable allowance (`used >= 1.0`).
pub fn is_allowance_spent(provider: &str, model: &str, report: &UsageReport, now: i64) -> bool {
    scoped_limits(provider, model, report).iter().any(|l| {
        if let Some(reset) = l.resets_at_ms
            && reset <= now
        {
            return false;
        }
        l.status == LimitStatus::Exhausted || l.used_fraction.is_some_and(|u| u >= 1.0)
    })
}

fn find_windows<'a>(
    provider: &str,
    model: &str,
    report: &'a UsageReport,
    now: i64,
) -> (Option<&'a UsageLimit>, Option<&'a UsageLimit>) {
    let scoped = scoped_limits(provider, model, report);
    if provider == PROVIDER_ANTHROPIC {
        let primary = scoped
            .iter()
            .copied()
            .find(|l| l.id == claude::ID_FIVE_HOUR);
        let secondary = scoped
            .iter()
            .copied()
            .filter(|l| l.scope.window_id == "7d" || l.id.starts_with(claude::ID_SEVEN_DAY))
            .max_by(|a, b| compare_claude_pressure(a, b, now));
        (primary, secondary)
    } else {
        let find_slot = |slot: &str, fallback_wid: &str| -> Option<&'a UsageLimit> {
            scoped
                .iter()
                .copied()
                .find(|l| l.id == format!("openai-codex:{slot}"))
                .or_else(|| {
                    scoped
                        .iter()
                        .copied()
                        .find(|l| l.id.ends_with(&format!(":{slot}")))
                })
                .or_else(|| {
                    scoped
                        .iter()
                        .copied()
                        .find(|l| l.scope.window_id.eq_ignore_ascii_case(fallback_wid))
                })
        };
        let raw_primary = find_slot("primary", "1h");
        let raw_secondary = find_slot("secondary", "7d");
        // Codex can report a single weekly meter in its primary slot; treat it as secondary.
        if raw_primary.is_some_and(|l| l.scope.window_id.eq_ignore_ascii_case("7d")) {
            (None, raw_secondary.or(raw_primary))
        } else {
            (raw_primary, raw_secondary)
        }
    }
}

fn compare_claude_pressure(a: &UsageLimit, b: &UsageLimit, now: i64) -> Ordering {
    let rate = |l: &UsageLimit| -> f64 {
        let used = l.used_fraction.unwrap_or(0.5).clamp(0.0, 1.0);
        let duration = l
            .window_ms
            .filter(|&d| d > 0)
            .unwrap_or(CLAUDE_SECONDARY_DEFAULT_MS);
        let Some(reset) = l.resets_at_ms else {
            return used;
        };
        let remaining = (reset - now).clamp(0, duration);
        let elapsed = duration - remaining;
        if elapsed <= 0 {
            return used;
        }
        used / (elapsed as f64 / 3_600_000.0)
    };
    let ra = rate(a);
    let rb = rate(b);
    let c = compare_metric(ra, rb);
    if c != Ordering::Equal {
        return c;
    }
    compare_metric(
        a.used_fraction.unwrap_or(0.5),
        b.used_fraction.unwrap_or(0.5),
    )
}

fn has_codex_priority_boost(
    model: &str,
    primary: Option<&UsageLimit>,
    secondary: Option<&UsageLimit>,
) -> bool {
    let Some(p) = primary else {
        // Uncapped chat primary window (weekly-only plan) gets the boost; Spark never does.
        return secondary.is_some() && !is_codex_spark(model);
    };
    let is_5h = p.scope.window_id.eq_ignore_ascii_case("5h")
        || p.window_ms
            .is_some_and(|ms| (ms - FIVE_HOURS_MS).abs() <= 60_000);
    is_5h && p.used_fraction.is_some_and(|u| u <= 0.0)
}

/// Computes the ranking metrics for `candidate` under `(provider, model)`.
pub fn metrics(provider: &str, model: &str, candidate: &Candidate, now: i64) -> Metrics {
    let (primary_default, secondary_default) = if provider == PROVIDER_ANTHROPIC {
        (CLAUDE_PRIMARY_DEFAULT_MS, CLAUDE_SECONDARY_DEFAULT_MS)
    } else {
        (CODEX_PRIMARY_DEFAULT_MS, CODEX_SECONDARY_DEFAULT_MS)
    };

    let (primary, secondary) = candidate
        .usage
        .as_ref()
        .map_or((None, None), |u| find_windows(provider, model, u, now));

    let allowance_spent = candidate
        .usage
        .as_ref()
        .is_some_and(|u| is_allowance_spent(provider, model, u, now));

    let in_reserve = candidate.usage.as_ref().is_some_and(|u| {
        scoped_limits(provider, model, u).iter().any(|l| {
            if let Some(reset) = l.resets_at_ms
                && reset <= now
            {
                return false;
            }
            l.used_fraction
                .is_some_and(|used| used >= RESERVE_USED_THRESHOLD)
        })
    });

    let priority_boost =
        provider == PROVIDER_OPENAI_CODEX && has_codex_priority_boost(model, primary, secondary);

    let measured = primary.is_some()
        || secondary.is_some()
        || candidate
            .usage
            .as_ref()
            .is_some_and(|u| !scoped_limits(provider, model, u).is_empty());

    Metrics {
        blocked: candidate.blocked_until.is_some_and(|until| until > now),
        allowance_spent,
        in_reserve,
        priority_boost,
        measured,
        primary_used: primary.and_then(|l| l.used_fraction),
        secondary_used: secondary.and_then(|l| l.used_fraction),
        secondary_drain: required_drain(secondary, secondary_default, now),
        primary_drain: required_drain(primary, primary_default, now),
    }
}

/// Required headroom drain rate per hour: `(1 - used) / max(remaining_ms, 60_000)h`.
/// Missing `used_fraction` defaults to `0.5`; missing window length uses `fallback_window_ms`.
pub fn required_drain(limit: Option<&UsageLimit>, fallback_window_ms: i64, now: i64) -> f64 {
    let used = limit
        .and_then(|l| l.used_fraction)
        .filter(|u| u.is_finite())
        .map_or(0.5, |u| u.clamp(0.0, 1.0));
    let duration_ms = limit
        .and_then(|l| l.window_ms)
        .filter(|&d| d > 0)
        .unwrap_or(fallback_window_ms);
    let remaining_ms = limit
        .and_then(|l| l.resets_at_ms)
        .map(|reset| (reset - now).clamp(0, duration_ms))
        .unwrap_or(duration_ms);
    let hours = (remaining_ms.max(60_000) as f64) / 3_600_000.0;
    (1.0 - used).max(0.0) / hours
}

fn compare_metric(left: f64, right: f64) -> Ordering {
    if left == right {
        return Ordering::Equal;
    }
    if !left.is_finite() || !right.is_finite() {
        return left.total_cmp(&right);
    }
    let delta = left - right;
    let tolerance = METRIC_EPSILON.max(left.abs().max(right.abs()) * 1e-6);
    if delta.abs() <= tolerance {
        Ordering::Equal
    } else if delta < 0.0 {
        Ordering::Less
    } else {
        Ordering::Greater
    }
}

/// Sorts `candidates` best-first for `(provider, model)` and returns them.
pub fn rank(provider: &str, model: &str, candidates: Vec<Candidate>, now: i64) -> Vec<Candidate> {
    let mut decorated: Vec<(Metrics, Candidate)> = candidates
        .into_iter()
        .map(|c| (metrics(provider, model, &c, now), c))
        .collect();
    decorated.sort_by(|(am, a), (bm, b)| compare(am, a, bm, b));
    decorated.into_iter().map(|(_, c)| c).collect()
}

fn compare(am: &Metrics, a: &Candidate, bm: &Metrics, b: &Candidate) -> Ordering {
    // 1. Unblocked first; among blocked, earliest deadline first, then order_pos.
    if am.blocked != bm.blocked {
        return am.blocked.cmp(&bm.blocked);
    }
    if am.blocked && bm.blocked {
        let ord = a
            .blocked_until
            .unwrap_or(i64::MAX)
            .cmp(&b.blocked_until.unwrap_or(i64::MAX));
        return if ord != Ordering::Equal {
            ord
        } else {
            a.order_pos.cmp(&b.order_pos)
        };
    }

    // 2. Plan-gate priority (Codex only): inactive while PLAN_GATE_ACTIVE is false.
    // 3. Renewable allowance spent (e.g. drawing paid credit overage) goes last.
    // 4. Reserve (≤10% remaining) goes last.
    // 5. Priority boost (Codex untouched 5h primary or uncapped primary) goes first.
    // 6. Primary used ≥ 0.85 goes last.
    // 7. Measured before unmeasured.
    // 8. Secondary required drain descending.
    // 9. Secondary used ascending (missing = 0.5).
    // 10. Primary required drain descending.
    // 11. Primary used ascending (missing = 0.5).
    // 12. Order position.
    let a_primary_used = am.primary_used.unwrap_or(0.5);
    let b_primary_used = bm.primary_used.unwrap_or(0.5);
    let a_secondary_used = am.secondary_used.unwrap_or(0.5);
    let b_secondary_used = bm.secondary_used.unwrap_or(0.5);

    am.allowance_spent
        .cmp(&bm.allowance_spent)
        .then(am.in_reserve.cmp(&bm.in_reserve))
        .then(bm.priority_boost.cmp(&am.priority_boost))
        .then(
            (a_primary_used >= PRIMARY_HOT_FRACTION).cmp(&(b_primary_used >= PRIMARY_HOT_FRACTION)),
        )
        .then(bm.measured.cmp(&am.measured))
        .then_with(|| compare_metric(bm.secondary_drain, am.secondary_drain))
        .then_with(|| compare_metric(a_secondary_used, b_secondary_used))
        .then_with(|| compare_metric(bm.primary_drain, am.primary_drain))
        .then_with(|| compare_metric(a_primary_used, b_primary_used))
        .then(a.order_pos.cmp(&b.order_pos))
}
