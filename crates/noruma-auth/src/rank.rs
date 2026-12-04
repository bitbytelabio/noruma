//! Account ranking: a 12-step comparator over blocks, plan windows, reserve, and drain urgency.

use std::cmp::Ordering;

use crate::contains_ascii_ignore_case;
use crate::store::{Account, AuthProvider};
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
    let stripped = normalized.trim_prefix("chatgpt_");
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
    if contains_ascii_ignore_case(model, "fable") {
        Some("fable")
    } else if contains_ascii_ignore_case(model, "mythos") {
        Some("mythos")
    } else if contains_ascii_ignore_case(model, "opus") {
        Some("opus")
    } else if contains_ascii_ignore_case(model, "sonnet") {
        Some("sonnet")
    } else {
        None
    }
}

pub(crate) fn is_codex_spark(model: &str) -> bool {
    contains_ascii_ignore_case(model, "spark")
}

/// Returns the quota limits in `report` that apply to `(provider, model)`.
#[must_use]
pub fn scoped_limits<'a>(
    provider: AuthProvider,
    model: &str,
    report: &'a UsageReport,
) -> Vec<&'a UsageLimit> {
    match provider {
        AuthProvider::Anthropic => {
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
                .filter(|l| {
                    l.scope.shared || (family.is_some() && l.scope.tier.as_deref() == family)
                })
                .collect()
        }
        AuthProvider::OpenAiCodex => {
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
}

/// Returns `Some(latest_reset)` if any scoped limit in `report` is currently `Exhausted`
/// (and not already reset).
#[must_use]
pub fn scoped_exhausted_reset_ms(
    provider: AuthProvider,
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

fn allowance_spent_in(scoped: &[&UsageLimit], now: i64) -> bool {
    scoped.iter().any(|l| {
        if let Some(reset) = l.resets_at_ms
            && reset <= now
        {
            return false;
        }
        l.status == LimitStatus::Exhausted || l.used_fraction.is_some_and(|u| u >= 1.0)
    })
}

/// True when any scoped non-expired limit in `report` has spent its renewable allowance (`used >= 1.0`).
#[must_use]
pub fn is_allowance_spent(
    provider: AuthProvider,
    model: &str,
    report: &UsageReport,
    now: i64,
) -> bool {
    allowance_spent_in(&scoped_limits(provider, model, report), now)
}

fn find_windows_in<'a>(
    provider: AuthProvider,
    scoped: &[&'a UsageLimit],
    now: i64,
) -> (Option<&'a UsageLimit>, Option<&'a UsageLimit>) {
    match provider {
        AuthProvider::Anthropic => {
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
        }
        AuthProvider::OpenAiCodex => {
            let find_slot =
                |exact_id: &str, suffix: &str, fallback_wid: &str| -> Option<&'a UsageLimit> {
                    scoped
                        .iter()
                        .copied()
                        .find(|l| l.id == exact_id)
                        .or_else(|| scoped.iter().copied().find(|l| l.id.ends_with(suffix)))
                        .or_else(|| {
                            scoped
                                .iter()
                                .copied()
                                .find(|l| l.scope.window_id.eq_ignore_ascii_case(fallback_wid))
                        })
                };
            let raw_primary = find_slot(codex::ID_PRIMARY, ":primary", "1h");
            let raw_secondary = find_slot(codex::ID_SECONDARY, ":secondary", "7d");
            // Codex can report a single weekly meter in its primary slot; treat it as secondary.
            if raw_primary.is_some_and(|l| l.scope.window_id.eq_ignore_ascii_case("7d")) {
                (None, raw_secondary.or(raw_primary))
            } else {
                (raw_primary, raw_secondary)
            }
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
#[must_use]
pub fn metrics(provider: AuthProvider, model: &str, candidate: &Candidate, now: i64) -> Metrics {
    let (primary_default, secondary_default) = match provider {
        AuthProvider::Anthropic => (CLAUDE_PRIMARY_DEFAULT_MS, CLAUDE_SECONDARY_DEFAULT_MS),
        AuthProvider::OpenAiCodex => (CODEX_PRIMARY_DEFAULT_MS, CODEX_SECONDARY_DEFAULT_MS),
    };

    let scoped = candidate
        .usage
        .as_ref()
        .map(|u| scoped_limits(provider, model, u));
    let scoped_slice = scoped.as_deref().unwrap_or(&[]);

    let (primary, secondary) = if scoped.is_some() {
        find_windows_in(provider, scoped_slice, now)
    } else {
        (None, None)
    };

    let allowance_spent = allowance_spent_in(scoped_slice, now);

    let in_reserve = scoped_slice.iter().any(|l| {
        if let Some(reset) = l.resets_at_ms
            && reset <= now
        {
            return false;
        }
        l.used_fraction
            .is_some_and(|used| used >= RESERVE_USED_THRESHOLD)
    });

    let priority_boost = provider == AuthProvider::OpenAiCodex
        && has_codex_priority_boost(model, primary, secondary);

    let measured = primary.is_some() || secondary.is_some() || !scoped_slice.is_empty();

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
#[must_use]
pub fn rank(
    provider: AuthProvider,
    model: &str,
    candidates: Vec<Candidate>,
    now: i64,
) -> Vec<Candidate> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usage::{LimitScope, LimitUnit, status_from_fraction};

    const NOW: i64 = 1_000_000;

    fn account(id: i64, provider: AuthProvider) -> Account {
        Account {
            id,
            provider,
            identity_key: format!("account:{id}"),
            email: None,
            account_id: None,
            org_id: None,
            org_name: None,
            expires: 0,
            disabled_cause: None,
        }
    }

    fn limit(
        id: &str,
        shared: bool,
        window_id: &str,
        tier: Option<&str>,
        used: f64,
        window_ms: Option<i64>,
        reset_ms: Option<i64>,
    ) -> UsageLimit {
        UsageLimit {
            id: id.to_owned(),
            label: window_id.to_owned(),
            scope: LimitScope {
                shared,
                window_id: window_id.to_owned(),
                tier: tier.map(str::to_owned),
            },
            used_fraction: Some(used),
            window_ms,
            resets_at_ms: reset_ms,
            unit: LimitUnit::Percent,
            status: status_from_fraction(used),
        }
    }

    fn codex_limit(
        id: &str,
        window_id: &str,
        window_ms: i64,
        used: f64,
        reset_ms: Option<i64>,
    ) -> UsageLimit {
        limit(id, true, window_id, None, used, Some(window_ms), reset_ms)
    }

    fn report(provider: AuthProvider, limits: Vec<UsageLimit>) -> UsageReport {
        UsageReport {
            provider: provider.as_str().to_owned(),
            fetched_at_ms: 1_000,
            limits,
            metadata: Default::default(),
        }
    }

    fn candidate(
        id: i64,
        provider: AuthProvider,
        order_pos: i64,
        limits: Vec<UsageLimit>,
        blocked_until: Option<i64>,
    ) -> Candidate {
        Candidate {
            account: account(id, provider),
            usage: Some(report(provider, limits)),
            order_pos,
            blocked_until,
            blocked_scope: None,
        }
    }

    fn codex_candidate(
        id: i64,
        order_pos: i64,
        primary: Option<f64>,
        secondary: Option<f64>,
        blocked_until: Option<i64>,
    ) -> Candidate {
        let mut limits = Vec::new();
        if let Some(used) = primary {
            limits.push(codex_limit(
                codex::ID_PRIMARY,
                "5h",
                5 * 3_600_000,
                used,
                Some(4_000_000),
            ));
        }
        if let Some(used) = secondary {
            limits.push(codex_limit(
                codex::ID_SECONDARY,
                "7d",
                7 * 86_400_000,
                used,
                Some(9_000_000),
            ));
        }
        candidate(
            id,
            AuthProvider::OpenAiCodex,
            order_pos,
            limits,
            blocked_until,
        )
    }

    fn ids(candidates: Vec<Candidate>) -> Vec<i64> {
        candidates.into_iter().map(|c| c.account.id).collect()
    }

    fn limit_ids(limits: Vec<&UsageLimit>) -> Vec<&str> {
        limits.into_iter().map(|l| l.id.as_str()).collect()
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn required_drain_defaults_and_clamps() {
        let now = 10_000_000;
        assert!(close(required_drain(None, 3_600_000, now), 0.5));

        let l = limit(
            "x",
            true,
            "5h",
            None,
            0.2,
            Some(5 * 3_600_000),
            Some(now + 3_600_000),
        );
        assert!(close(required_drain(Some(&l), 1, now), 0.8));

        // Past reset: remaining is floored at 60s.
        let l = limit(
            "x",
            true,
            "5h",
            None,
            0.5,
            Some(5 * 3_600_000),
            Some(now - 1),
        );
        assert!(close(required_drain(Some(&l), 1, now), 30.0));

        // Reset beyond the window is clamped to the window length.
        let l = limit(
            "x",
            true,
            "1h",
            None,
            0.5,
            Some(3_600_000),
            Some(now + 36_000_000),
        );
        assert!(close(required_drain(Some(&l), 1, now), 0.5));

        // Zero window uses the fallback.
        let l = limit("x", true, "1h", None, 0.5, Some(0), None);
        assert!(close(required_drain(Some(&l), 2 * 3_600_000, now), 0.25));

        let l = limit("x", true, "1h", None, 1.5, Some(3_600_000), None);
        assert!(close(required_drain(Some(&l), 1, now), 0.0));
    }

    #[test]
    fn scoped_exhausted_reset_ms_variants() {
        let model = "claude-sonnet-4";
        let ok = report(
            AuthProvider::Anthropic,
            vec![limit(
                "anthropic:5h",
                true,
                "5h",
                None,
                0.3,
                None,
                Some(NOW + 10),
            )],
        );
        assert_eq!(
            scoped_exhausted_reset_ms(AuthProvider::Anthropic, model, &ok, NOW),
            None
        );

        let no_reset = report(
            AuthProvider::Anthropic,
            vec![limit("anthropic:5h", true, "5h", None, 1.0, None, None)],
        );
        assert_eq!(
            scoped_exhausted_reset_ms(AuthProvider::Anthropic, model, &no_reset, NOW),
            Some(None)
        );

        let two = report(
            AuthProvider::Anthropic,
            vec![
                limit("anthropic:5h", true, "5h", None, 1.0, None, Some(NOW + 10)),
                limit("anthropic:7d", true, "7d", None, 1.0, None, Some(NOW + 20)),
            ],
        );
        assert_eq!(
            scoped_exhausted_reset_ms(AuthProvider::Anthropic, model, &two, NOW),
            Some(Some(NOW + 20))
        );

        let expired = report(
            AuthProvider::Anthropic,
            vec![
                limit("anthropic:5h", true, "5h", None, 1.0, None, Some(NOW)),
                limit("anthropic:7d", true, "7d", None, 1.0, None, Some(NOW - 5)),
            ],
        );
        assert_eq!(
            scoped_exhausted_reset_ms(AuthProvider::Anthropic, model, &expired, NOW),
            None
        );
    }

    #[test]
    fn allowance_spent_via_fraction_ignores_expired() {
        let mut l = limit("anthropic:5h", true, "5h", None, 1.0, None, Some(NOW + 1));
        l.status = LimitStatus::Warning;
        let r = report(AuthProvider::Anthropic, vec![l.clone()]);
        assert!(is_allowance_spent(
            AuthProvider::Anthropic,
            "claude-opus",
            &r,
            NOW
        ));

        l.resets_at_ms = Some(NOW);
        let r = report(AuthProvider::Anthropic, vec![l]);
        assert!(!is_allowance_spent(
            AuthProvider::Anthropic,
            "claude-opus",
            &r,
            NOW
        ));
    }

    #[test]
    fn scoped_limits_claude_families() {
        let r = report(
            AuthProvider::Anthropic,
            vec![
                limit("anthropic:5h", true, "5h", None, 0.1, None, None),
                limit("anthropic:7d", true, "7d", None, 0.1, None, None),
                limit(
                    "anthropic:7d:sonnet",
                    false,
                    "7d",
                    Some("sonnet"),
                    0.1,
                    None,
                    None,
                ),
                limit(
                    "anthropic:7d:opus",
                    false,
                    "7d",
                    Some("opus"),
                    0.1,
                    None,
                    None,
                ),
            ],
        );
        assert_eq!(
            limit_ids(scoped_limits(
                AuthProvider::Anthropic,
                "claude-sonnet-4-5",
                &r
            )),
            ["anthropic:5h", "anthropic:7d", "anthropic:7d:sonnet"]
        );
        assert_eq!(
            limit_ids(scoped_limits(
                AuthProvider::Anthropic,
                "claude-haiku-4-5",
                &r
            )),
            ["anthropic:5h", "anthropic:7d"]
        );

        // Fable with only a mythos weekly row falls back to that row.
        let r = report(
            AuthProvider::Anthropic,
            vec![
                limit("anthropic:5h", true, "5h", None, 0.1, None, None),
                limit(
                    "anthropic:7d:mythos",
                    false,
                    "7d",
                    Some("mythos"),
                    0.1,
                    None,
                    None,
                ),
            ],
        );
        assert_eq!(
            limit_ids(scoped_limits(AuthProvider::Anthropic, "claude-fable-1", &r)),
            ["anthropic:5h", "anthropic:7d:mythos"]
        );

        // A tier row with a 5h window is not a weekly tier gate.
        let r = report(
            AuthProvider::Anthropic,
            vec![
                limit("anthropic:5h", true, "5h", None, 0.1, None, None),
                limit(
                    "anthropic:5h:fable",
                    false,
                    "5h",
                    Some("fable"),
                    0.1,
                    None,
                    None,
                ),
                limit(
                    "anthropic:7d:fable",
                    false,
                    "7d",
                    Some("fable"),
                    0.1,
                    None,
                    None,
                ),
            ],
        );
        assert_eq!(
            limit_ids(scoped_limits(AuthProvider::Anthropic, "claude-fable-1", &r)),
            ["anthropic:5h", "anthropic:7d:fable"]
        );
    }

    #[test]
    fn scoped_limits_codex_selection() {
        let spend = codex_limit(codex::ID_SPEND_CAP, "spend-cap", 0, 0.1, None);
        let r = report(
            AuthProvider::OpenAiCodex,
            vec![
                codex_limit(codex::ID_PRIMARY, "5h", 1, 0.1, None),
                codex_limit(codex::ID_SECONDARY, "7d", 1, 0.1, None),
                codex_limit("openai-codex:spark:primary", "5h", 1, 0.1, None),
                spend.clone(),
            ],
        );
        assert_eq!(
            limit_ids(scoped_limits(
                AuthProvider::OpenAiCodex,
                "gpt-5.3-codex-spark",
                &r
            )),
            ["openai-codex:spark:primary"]
        );
        assert_eq!(
            limit_ids(scoped_limits(
                AuthProvider::OpenAiCodex,
                "gpt-5.3-codex",
                &r
            )),
            [codex::ID_PRIMARY, codex::ID_SECONDARY]
        );

        let r = report(AuthProvider::OpenAiCodex, vec![spend]);
        assert_eq!(
            limit_ids(scoped_limits(
                AuthProvider::OpenAiCodex,
                "gpt-5.3-codex",
                &r
            )),
            [codex::ID_SPEND_CAP]
        );
    }

    #[test]
    fn codex_weekly_only_primary_is_secondary_and_boosted() {
        let c = candidate(
            1,
            AuthProvider::OpenAiCodex,
            0,
            vec![codex_limit(
                codex::ID_PRIMARY,
                "7d",
                7 * 86_400_000,
                0.4,
                Some(NOW + 1),
            )],
            None,
        );
        let m = metrics(AuthProvider::OpenAiCodex, "gpt-5.3-codex", &c, NOW);
        assert_eq!(m.primary_used, None);
        assert_eq!(m.secondary_used, Some(0.4));
        assert!(m.priority_boost);

        let c = candidate(
            1,
            AuthProvider::OpenAiCodex,
            0,
            vec![codex_limit(
                "openai-codex:spark:primary",
                "7d",
                7 * 86_400_000,
                0.4,
                Some(NOW + 1),
            )],
            None,
        );
        let m = metrics(AuthProvider::OpenAiCodex, "gpt-5.3-codex-spark", &c, NOW);
        assert_eq!(m.primary_used, None);
        assert_eq!(m.secondary_used, Some(0.4));
        assert!(!m.priority_boost);
    }

    #[test]
    fn reserve_and_blocked_boundaries() {
        let model = "gpt-5.3-codex";
        let m = metrics(
            AuthProvider::OpenAiCodex,
            model,
            &codex_candidate(1, 0, Some(0.1), Some(0.90), None),
            NOW,
        );
        assert!(m.in_reserve);
        let m = metrics(
            AuthProvider::OpenAiCodex,
            model,
            &codex_candidate(1, 0, Some(0.1), Some(0.89), None),
            NOW,
        );
        assert!(!m.in_reserve);

        let m = metrics(
            AuthProvider::OpenAiCodex,
            model,
            &codex_candidate(1, 0, Some(0.1), Some(0.1), Some(NOW)),
            NOW,
        );
        assert!(!m.blocked);
        let m = metrics(
            AuthProvider::OpenAiCodex,
            model,
            &codex_candidate(1, 0, Some(0.1), Some(0.1), Some(NOW + 1)),
            NOW,
        );
        assert!(m.blocked);
    }

    #[test]
    fn rank_ties_within_epsilon_fall_to_order_pos() {
        let ranked = rank(
            AuthProvider::OpenAiCodex,
            "gpt-5.3-codex",
            vec![
                codex_candidate(10, 1, Some(0.3), Some(0.5), None),
                codex_candidate(20, 0, Some(0.3), Some(0.500_000_000_1), None),
            ],
            NOW,
        );
        assert_eq!(ids(ranked), [20, 10]);
    }

    #[test]
    fn blocked_equal_deadline_uses_order_pos() {
        let ranked = rank(
            AuthProvider::OpenAiCodex,
            "gpt-5.3-codex",
            vec![
                codex_candidate(10, 1, Some(0.3), Some(0.1), Some(NOW + 100)),
                codex_candidate(20, 0, Some(0.3), Some(0.9), Some(NOW + 100)),
            ],
            NOW,
        );
        assert_eq!(ids(ranked), [20, 10]);
    }

    #[test]
    fn hot_primary_threshold_is_inclusive() {
        let model = "gpt-5.3-codex";
        // A has the better secondary but a hot (0.85) primary, so it ranks last.
        let ranked = rank(
            AuthProvider::OpenAiCodex,
            model,
            vec![
                codex_candidate(1, 0, Some(0.85), Some(0.1), None),
                codex_candidate(2, 1, Some(0.8499), Some(0.5), None),
            ],
            NOW,
        );
        assert_eq!(ids(ranked), [2, 1]);

        // 0.8499 is not hot: the better secondary wins.
        let ranked = rank(
            AuthProvider::OpenAiCodex,
            model,
            vec![
                codex_candidate(1, 1, Some(0.8499), Some(0.1), None),
                codex_candidate(2, 0, Some(0.8), Some(0.5), None),
            ],
            NOW,
        );
        assert_eq!(ids(ranked), [1, 2]);
    }

    #[test]
    fn claude_secondary_picks_highest_pressure() {
        let now = 100 * 86_400_000;
        let c = candidate(
            1,
            AuthProvider::Anthropic,
            0,
            vec![
                limit(
                    claude::ID_SEVEN_DAY,
                    true,
                    "7d",
                    None,
                    0.3,
                    Some(7 * 86_400_000),
                    Some(now + 6 * 86_400_000),
                ),
                limit(
                    claude::ID_SEVEN_DAY_OI,
                    false,
                    "7d",
                    Some("fable"),
                    0.5,
                    Some(7 * 86_400_000),
                    Some(now + 86_400_000),
                ),
            ],
            None,
        );
        let m = metrics(AuthProvider::Anthropic, "claude-fable-1", &c, now);
        assert_eq!(m.secondary_used, Some(0.3));
    }

    #[test]
    fn plan_type_edges() {
        assert_eq!(normalize_codex_plan_type(""), CodexPlanClass::Unknown);
        assert_eq!(
            normalize_codex_plan_type("chatgpt_"),
            CodexPlanClass::Unknown
        );
        assert_eq!(
            normalize_codex_plan_type("ChatGPT Pro Lite"),
            CodexPlanClass::Paid
        );
        assert_eq!(normalize_codex_plan_type("pro-max"), CodexPlanClass::Pro);
        assert_eq!(normalize_codex_plan_type("free_plus"), CodexPlanClass::Paid);
        assert_eq!(
            normalize_codex_plan_type("professional"),
            CodexPlanClass::Unknown
        );
    }
}
