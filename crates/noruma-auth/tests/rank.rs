//! Comparator ordering across blocks, spend, reserve, and window pressure.

use noruma_auth::rank::{Candidate, metrics, rank};
use noruma_auth::store::Account;
use noruma_auth::usage::{LimitScope, LimitUnit, UsageLimit, UsageReport, status_from_fraction};

fn account(id: i64) -> Account {
    Account {
        id,
        provider: "openai-codex".to_owned(),
        identity_key: format!("account:{id}"),
        email: None,
        account_id: None,
        org_id: None,
        org_name: None,
        expires: 0,
        disabled_cause: None,
    }
}

fn limit(id: &str, used: f64, reset_ms: Option<i64>) -> UsageLimit {
    UsageLimit {
        id: id.to_owned(),
        label: id.to_owned(),
        scope: LimitScope::Shared,
        used_fraction: Some(used),
        window_ms: Some(604_800_000),
        resets_at_ms: reset_ms,
        unit: LimitUnit::Percent,
        status: status_from_fraction(used),
        tier: None,
    }
}

fn candidate(
    id: i64,
    order_pos: i64,
    primary: Option<f64>,
    secondary: Option<f64>,
    blocked_until: Option<i64>,
) -> Candidate {
    let mut limits = Vec::new();
    if let Some(used) = primary {
        limits.push(limit("openai-codex:primary", used, Some(4_000_000)));
    }
    if let Some(used) = secondary {
        limits.push(limit("openai-codex:secondary", used, Some(9_000_000)));
    }
    Candidate {
        account: account(id),
        usage: Some(UsageReport {
            fetched_at_ms: 1_000,
            limits,
            metadata: Default::default(),
        }),
        order_pos,
        blocked_until,
        blocked_scope: None,
    }
}

fn ids(candidates: Vec<Candidate>) -> Vec<i64> {
    candidates.into_iter().map(|c| c.account.id).collect()
}

#[test]
fn unblocked_accounts_rank_before_blocked_ones() {
    let ranked = rank(
        "openai-codex",
        vec![
            candidate(1, 0, Some(0.0), None, Some(2_000_000)),
            candidate(2, 1, Some(0.5), None, None),
        ],
        1_000_000,
    );
    assert_eq!(ids(ranked), vec![2, 1]);
}

#[test]
fn exhausted_allowance_goes_last() {
    let mut spent = candidate(1, 0, Some(0.0), Some(1.0), None);
    spent.usage.as_mut().unwrap().metadata.insert("x".into(), true.into());
    let free = candidate(2, 1, Some(0.6), Some(0.1), None);
    let ranked = rank("openai-codex", vec![spent, free], 1_000_000);
    assert_eq!(ids(ranked), vec![2, 1]);
}

#[test]
fn reserve_accounts_go_last() {
    let ranked = rank(
        "openai-codex",
        vec![
            candidate(1, 0, Some(0.95), None, None),
            candidate(2, 1, Some(0.5), None, None),
        ],
        1_000_000,
    );
    assert_eq!(ids(ranked), vec![2, 1]);
}

#[test]
fn untouched_primary_gets_the_boost() {
    let ranked = rank(
        "openai-codex",
        vec![
            candidate(1, 0, Some(0.3), None, None),
            candidate(2, 1, Some(0.0), None, None),
        ],
        1_000_000,
    );
    assert_eq!(ids(ranked), vec![2, 1]);
}

#[test]
fn unmeasured_accounts_rank_after_measured_ones() {
    let unmeasured = Candidate {
        account: account(1),
        usage: None,
        order_pos: 0,
        blocked_until: None,
        blocked_scope: None,
    };
    let measured = candidate(2, 1, Some(0.4), None, None);
    assert_eq!(
        ids(rank("openai-codex", vec![unmeasured, measured], 1_000_000)),
        vec![2, 1]
    );
}

#[test]
fn higher_secondary_drain_wins() {
    // Both at 50% weekly, but account 1 resets sooner, so it must burn its headroom faster.
    let mut soon = candidate(1, 0, Some(0.1), Some(0.5), None);
    soon.usage.as_mut().unwrap().limits[1].resets_at_ms = Some(1_000_000 + 3_600_000);
    let mut later = candidate(2, 1, Some(0.1), Some(0.5), None);
    later.usage.as_mut().unwrap().limits[1].resets_at_ms = Some(1_000_000 + 72 * 3_600_000);
    let ranked = rank("openai-codex", vec![later, soon], 1_000_000);
    assert_eq!(ids(ranked), vec![1, 2]);
}

#[test]
fn metrics_mark_blocked_and_reserve() {
    let now = 1_000_000;
    let blocked = candidate(1, 0, Some(0.2), None, Some(now + 1));
    assert!(metrics("openai-codex", &blocked, now).blocked);

    let reserve = candidate(2, 0, Some(0.9), None, None);
    let m = metrics("openai-codex", &reserve, now);
    assert!(m.in_reserve);
    assert!(!m.blocked);
    assert_eq!(m.primary_used, Some(0.9));
    assert!(m.secondary_drain.abs() < 1e-12);
}
