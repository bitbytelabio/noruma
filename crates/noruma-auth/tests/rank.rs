//! Comparator ordering across all 12 ranking steps, model scoping, and Codex plan classes.

use noruma_auth::AuthProvider;
use noruma_auth::rank::{Candidate, CodexPlanClass, metrics, normalize_codex_plan_type, rank};
use noruma_auth::store::Account;
use noruma_auth::usage::{
    LimitScope, LimitStatus, LimitUnit, UsageLimit, UsageReport, status_from_fraction,
};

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

fn codex_limit(
    id: &str,
    window_id: &str,
    window_ms: i64,
    used: f64,
    reset_ms: Option<i64>,
) -> UsageLimit {
    UsageLimit {
        id: id.to_owned(),
        label: window_id.to_owned(),
        scope: LimitScope {
            shared: true,
            window_id: window_id.to_owned(),
            tier: None,
        },
        used_fraction: Some(used),
        window_ms: Some(window_ms),
        resets_at_ms: reset_ms,
        unit: LimitUnit::Percent,
        status: status_from_fraction(used),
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
            "openai-codex:primary",
            "5h",
            5 * 3_600_000,
            used,
            Some(4_000_000),
        ));
    }
    if let Some(used) = secondary {
        limits.push(codex_limit(
            "openai-codex:secondary",
            "7d",
            7 * 86_400_000,
            used,
            Some(9_000_000),
        ));
    }
    Candidate {
        account: account(id, AuthProvider::OpenAiCodex),
        usage: Some(UsageReport {
            provider: AuthProvider::OpenAiCodex.as_str().to_owned(),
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
fn blocked_accounts_rank_last_ordered_by_earliest_deadline() {
    let ranked = rank(
        AuthProvider::OpenAiCodex,
        "gpt-5.3-codex",
        vec![
            codex_candidate(1, 0, Some(0.0), None, Some(5_000_000)),
            codex_candidate(2, 1, Some(0.5), None, None),
            codex_candidate(3, 2, Some(0.9), None, Some(2_000_000)),
        ],
        1_000_000,
    );
    assert_eq!(ids(ranked), vec![2, 3, 1]);
}

#[test]
fn credit_overage_allowance_spent_ranks_behind_renewable_allowance() {
    let mut overage = codex_candidate(1, 0, Some(1.0), Some(0.1), None);
    // Credit overage downgrades status to Warning, yet used_fraction == 1.0 -> allowance_spent!
    overage.usage.as_mut().unwrap().limits[0].status = LimitStatus::Warning;
    let renewable = codex_candidate(2, 1, Some(0.6), Some(0.2), None);
    let ranked = rank(
        AuthProvider::OpenAiCodex,
        "gpt-5.3-codex",
        vec![overage, renewable],
        1_000_000,
    );
    assert_eq!(ids(ranked), vec![2, 1]);
}

#[test]
fn reserve_checks_both_primary_and_secondary() {
    let reserve_secondary = codex_candidate(1, 0, Some(0.2), Some(0.92), None);
    let healthy = codex_candidate(2, 1, Some(0.5), Some(0.5), None);
    let ranked = rank(
        AuthProvider::OpenAiCodex,
        "gpt-5.3-codex",
        vec![reserve_secondary, healthy],
        1_000_000,
    );
    assert_eq!(ids(ranked), vec![2, 1]);
}

#[test]
fn priority_boost_requires_five_hour_primary_window() {
    let mut one_hour_zero = codex_candidate(1, 0, Some(0.0), Some(0.3), None);
    one_hour_zero.usage.as_mut().unwrap().limits[0]
        .scope
        .window_id = "1h".into();
    one_hour_zero.usage.as_mut().unwrap().limits[0].window_ms = Some(3_600_000);
    let five_hour_zero = codex_candidate(2, 1, Some(0.0), Some(0.3), None);

    assert!(
        !metrics(
            AuthProvider::OpenAiCodex,
            "gpt-5.3-codex",
            &one_hour_zero,
            1_000_000
        )
        .priority_boost
    );
    assert!(
        metrics(
            AuthProvider::OpenAiCodex,
            "gpt-5.3-codex",
            &five_hour_zero,
            1_000_000
        )
        .priority_boost
    );

    let ranked = rank(
        AuthProvider::OpenAiCodex,
        "gpt-5.3-codex",
        vec![one_hour_zero, five_hour_zero],
        1_000_000,
    );
    assert_eq!(ids(ranked), vec![2, 1]);
}

#[test]
fn hot_primary_ge_85_demotes_behind_cooler_sibling() {
    let hot = codex_candidate(1, 0, Some(0.86), Some(0.1), None);
    let cool = codex_candidate(2, 1, Some(0.40), Some(0.5), None);
    let ranked = rank(
        AuthProvider::OpenAiCodex,
        "gpt-5.3-codex",
        vec![hot, cool],
        1_000_000,
    );
    assert_eq!(ids(ranked), vec![2, 1]);
}

#[test]
fn measured_outranks_unmeasured_and_higher_drain_wins() {
    let unmeasured = Candidate {
        account: account(1, AuthProvider::OpenAiCodex),
        usage: None,
        order_pos: 0,
        blocked_until: None,
        blocked_scope: None,
    };
    let mut soon = codex_candidate(2, 1, Some(0.1), Some(0.5), None);
    soon.usage.as_mut().unwrap().limits[1].resets_at_ms = Some(1_000_000 + 3_600_000);
    let mut later = codex_candidate(3, 2, Some(0.1), Some(0.5), None);
    later.usage.as_mut().unwrap().limits[1].resets_at_ms = Some(1_000_000 + 72 * 3_600_000);

    let ranked = rank(
        AuthProvider::OpenAiCodex,
        "gpt-5.3-codex",
        vec![unmeasured, later, soon],
        1_000_000,
    );
    assert_eq!(ids(ranked), vec![2, 3, 1]);
}

#[test]
fn claude_fable_exhaustion_does_not_penalize_sonnet() {
    let mut fable_spent = Candidate {
        account: account(1, AuthProvider::Anthropic),
        usage: Some(UsageReport {
            provider: "anthropic".into(),
            fetched_at_ms: 1_000,
            limits: vec![
                UsageLimit {
                    id: "anthropic:5h".into(),
                    label: "5h".into(),
                    scope: LimitScope {
                        shared: true,
                        window_id: "5h".into(),
                        tier: None,
                    },
                    used_fraction: Some(0.1),
                    window_ms: Some(5 * 3_600_000),
                    resets_at_ms: Some(2_000_000),
                    status: LimitStatus::Ok,
                    unit: LimitUnit::Percent,
                },
                UsageLimit {
                    id: "anthropic:7d".into(),
                    label: "7d".into(),
                    scope: LimitScope {
                        shared: true,
                        window_id: "7d".into(),
                        tier: None,
                    },
                    used_fraction: Some(0.2),
                    window_ms: Some(7 * 86_400_000),
                    resets_at_ms: Some(10_000_000),
                    status: LimitStatus::Ok,
                    unit: LimitUnit::Percent,
                },
                UsageLimit {
                    id: "anthropic:7d:fable".into(),
                    label: "Fable".into(),
                    scope: LimitScope {
                        shared: false,
                        window_id: "7d".into(),
                        tier: Some("fable".into()),
                    },
                    used_fraction: Some(1.0),
                    window_ms: Some(7 * 86_400_000),
                    resets_at_ms: Some(10_000_000),
                    status: LimitStatus::Exhausted,
                    unit: LimitUnit::Percent,
                },
            ],
            metadata: Default::default(),
        }),
        order_pos: 0,
        blocked_until: None,
        blocked_scope: None,
    };
    let clean = Candidate {
        account: account(2, AuthProvider::Anthropic),
        usage: Some(UsageReport {
            provider: "anthropic".into(),
            fetched_at_ms: 1_000,
            limits: vec![
                UsageLimit {
                    id: "anthropic:5h".into(),
                    label: "5h".into(),
                    scope: LimitScope {
                        shared: true,
                        window_id: "5h".into(),
                        tier: None,
                    },
                    used_fraction: Some(0.5),
                    window_ms: Some(5 * 3_600_000),
                    resets_at_ms: Some(2_000_000),
                    status: LimitStatus::Ok,
                    unit: LimitUnit::Percent,
                },
                UsageLimit {
                    id: "anthropic:7d".into(),
                    label: "7d".into(),
                    scope: LimitScope {
                        shared: true,
                        window_id: "7d".into(),
                        tier: None,
                    },
                    used_fraction: Some(0.6),
                    window_ms: Some(7 * 86_400_000),
                    resets_at_ms: Some(10_000_000),
                    status: LimitStatus::Ok,
                    unit: LimitUnit::Percent,
                },
            ],
            metadata: Default::default(),
        }),
        order_pos: 1,
        blocked_until: None,
        blocked_scope: None,
    };

    // For Fable/Mythos, account 1 has allowance_spent -> account 2 wins.
    let for_fable = rank(
        AuthProvider::Anthropic,
        "claude-fable-5",
        vec![fable_spent.clone(), clean.clone()],
        1_000_000,
    );
    assert_eq!(ids(for_fable), vec![2, 1]);
    let for_mythos = rank(
        AuthProvider::Anthropic,
        "claude-mythos-5",
        vec![fable_spent.clone(), clean.clone()],
        1_000_000,
    );
    assert_eq!(ids(for_mythos), vec![2, 1]);

    // For Sonnet, Fable tier is irrelevant -> account 1 (less used) wins!
    fable_spent.order_pos = 0;
    let for_sonnet = rank(
        AuthProvider::Anthropic,
        "claude-sonnet-4-6",
        vec![fable_spent, clean],
        1_000_000,
    );
    assert_eq!(ids(for_sonnet), vec![1, 2]);
}

#[test]
fn codex_plan_type_normalization() {
    assert_eq!(normalize_codex_plan_type("pro"), CodexPlanClass::Pro);
    assert_eq!(
        normalize_codex_plan_type("chatgpt_promax"),
        CodexPlanClass::Pro
    );
    assert_eq!(normalize_codex_plan_type("pro_lite"), CodexPlanClass::Paid);
    assert_eq!(normalize_codex_plan_type("plus"), CodexPlanClass::Paid);
    assert_eq!(
        normalize_codex_plan_type("enterprise"),
        CodexPlanClass::Paid
    );
    assert_eq!(normalize_codex_plan_type("free"), CodexPlanClass::Free);
    assert_eq!(normalize_codex_plan_type("go"), CodexPlanClass::Free);
    assert_eq!(
        normalize_codex_plan_type("mystery"),
        CodexPlanClass::Unknown
    );
}
