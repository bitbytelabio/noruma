//! Account ranking: a 12-step comparator over plan windows and spend.

use crate::store::Account;
use crate::usage::{LimitScope, LimitStatus, LimitUnit, UsageLimit, UsageReport, claude, codex};

/// Version keys newer than the cached one can appear for pinned clients.
pub const PLAN_GATE_ACTIVE: bool = false;

/// A candidate account with its latest usage and block state.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// Redacted account summary.
    pub account: Account,
    /// Latest usage report, header-only or fetched.
    pub usage: Option<UsageReport>,
    /// Insertion order, used as the final tie-break.
    pub order_pos: i64,
    /// Latest block deadline, if any.
    pub blocked_until: Option<i64>,
    /// Scope that produced the block, for diagnostics.
    pub blocked_scope: Option<String>,
}

/// Values derived from one candidate and used by the comparator.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    /// A block is in force.
    pub blocked: bool,
    /// A shared or tier window is exhausted.
    pub allowance_spent: bool,
    /// The primary window has under 10% remaining.
    pub in_reserve: bool,
    /// Codex primary window is untouched.
    pub priority_boost: bool,
    /// At least one plan window is known.
    pub measured: bool,
    /// Primary window used fraction.
    pub primary_used: Option<f64>,
    /// Secondary window used fraction.
    pub secondary_used: Option<f64>,
    /// Secondary headroom per hour until reset.
    pub secondary_drain: f64,
    /// Primary headroom per hour until reset.
    pub primary_drain: f64,
}

/// Computes the ranking metrics for `candidate`.
pub fn metrics(provider: &str, candidate: &Candidate, now: i64) -> Metrics {
    let primary = candidate
        .usage
        .as_ref()
        .and_then(|u| u.limit(primary_id(provider)));
    let secondary = candidate
        .usage
        .as_ref()
        .and_then(|u| secondary_limit(provider, u));
    let allowance_spent = candidate.usage.as_ref().is_some_and(|u| {
        u.limits.iter().any(|l| {
            l.unit == LimitUnit::Percent
                && l.scope != LimitScope::Model
                && l.status == LimitStatus::Exhausted
        })
    });
    let primary_used = primary.and_then(|l| l.used_fraction);
    Metrics {
        blocked: candidate.blocked_until.is_some_and(|until| until > now),
        allowance_spent,
        in_reserve: primary_used.is_some_and(|used| used >= 0.9),
        priority_boost: provider == crate::store::PROVIDER_OPENAI_CODEX
            && primary_used.is_some_and(|used| used <= 0.0),
        measured: primary.is_some() || secondary.is_some(),
        primary_used,
        secondary_used: secondary.and_then(|l| l.used_fraction),
        secondary_drain: required_drain(secondary, now).unwrap_or(0.0),
        primary_drain: required_drain(primary, now).unwrap_or(0.0),
    }
}

fn primary_id(provider: &str) -> &'static str {
    if provider == crate::store::PROVIDER_ANTHROPIC {
        claude::ID_FIVE_HOUR
    } else {
        codex::ID_PRIMARY
    }
}

fn secondary_limit<'a>(provider: &str, report: &'a UsageReport) -> Option<&'a UsageLimit> {
    if provider == crate::store::PROVIDER_ANTHROPIC {
        // The most pressured weekly window, shared or tier-scoped.
        report
            .limits
            .iter()
            .filter(|l| l.id.starts_with(claude::ID_SEVEN_DAY))
            .max_by(|a, b| {
                a.used_fraction
                    .unwrap_or(0.0)
                    .total_cmp(&b.used_fraction.unwrap_or(0.0))
            })
    } else {
        report.limit(codex::ID_SECONDARY)
    }
}

/// Headroom per hour until reset; a missing window is unknown.
fn required_drain(limit: Option<&UsageLimit>, now: i64) -> Option<f64> {
    let limit = limit?;
    let used = limit.used_fraction.unwrap_or(0.5);
    let remaining_ms = limit
        .resets_at_ms
        .map(|reset| (reset - now).max(0))
        .or(limit.window_ms)
        .unwrap_or(0);
    let hours = (remaining_ms.max(60_000) as f64) / 3_600_000.0;
    Some((1.0 - used).max(0.0) / hours)
}

/// Sorts `candidates` best-first and returns them.
pub fn rank(provider: &str, candidates: Vec<Candidate>, now: i64) -> Vec<Candidate> {
    let mut decorated: Vec<(Metrics, Candidate)> = candidates
        .into_iter()
        .map(|c| (metrics(provider, &c, now), c))
        .collect();
    decorated.sort_by(|(am, a), (bm, b)| compare(am, a, bm, b));
    decorated.into_iter().map(|(_, c)| c).collect()
}

fn compare(am: &Metrics, a: &Candidate, bm: &Metrics, b: &Candidate) -> std::cmp::Ordering {
    // 1. Unblocked first; among blocked, the soonest deadline first.
    am.blocked
        .cmp(&bm.blocked)
        .then_with(|| match (am.blocked, bm.blocked) {
            (true, true) => a
                .blocked_until
                .unwrap_or(i64::MAX)
                .cmp(&b.blocked_until.unwrap_or(i64::MAX)),
            _ => std::cmp::Ordering::Equal,
        })
        // 2. Plan-gate priority (Codex only) is inactive while `PLAN_GATE_ACTIVE` is false.
        .then(std::cmp::Ordering::Equal)
        // 3. Accounts drawing on paid overage go last.
        .then(am.allowance_spent.cmp(&bm.allowance_spent))
        // 4. Reserve (under 10% primary remaining) goes last.
        .then(am.in_reserve.cmp(&bm.in_reserve))
        // 5. An untouched Codex primary window gets a boost.
        .then(bm.priority_boost.cmp(&am.priority_boost))
        // 6. Primary windows at or above 85% go last.
        .then_with(|| {
            let a_high = am.primary_used.is_some_and(|u| u >= 0.85);
            let b_high = bm.primary_used.is_some_and(|u| u >= 0.85);
            a_high.cmp(&b_high)
        })
        // 7. Measured accounts before unmeasured ones.
        .then(bm.measured.cmp(&am.measured))
        // 8. Higher secondary drain first (heaviest weekly burn).
        .then_with(|| bm.secondary_drain.total_cmp(&am.secondary_drain))
        // 9. Lower secondary usage first.
        .then_with(|| match (am.secondary_used, bm.secondary_used) {
            (Some(x), Some(y)) => x.total_cmp(&y),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        })
        // 10. Higher primary drain first.
        .then_with(|| bm.primary_drain.total_cmp(&am.primary_drain))
        // 11. Lower primary usage first.
        .then_with(|| match (am.primary_used, bm.primary_used) {
            (Some(x), Some(y)) => x.total_cmp(&y),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        })
        // 12. Stable in-store order.
        .then(a.order_pos.cmp(&b.order_pos))
}
