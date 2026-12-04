//! Block scopes with longest-wins semantics and self-healing.

use serde_json::Value;

use crate::rank::{is_codex_spark, scoped_limits};
use crate::store::{PROVIDER_ANTHROPIC, PROVIDER_OPENAI_CODEX, Store};
use crate::usage::{LimitStatus, UsageReport, claude, codex};

/// Scope for authentication failures (never healed by usage reports).
pub const SCOPE_AUTH: &str = "auth";
/// Scope for organization-level OAuth policy denials (7-day block, never cleared by refresh).
pub const SCOPE_OAUTH_ORG_POLICY: &str = "oauth-org-policy";
/// Legacy shared scope for Codex (read by all Codex requests, never written for new 429s).
pub const SCOPE_SHARED: &str = "shared";
/// Scope for Codex ChatGPT models.
pub const SCOPE_CHAT: &str = "chat";
/// Scope for Codex Spark models.
pub const SCOPE_SPARK: &str = "spark";
/// A fresh report younger than this may heal blocks.
pub const HEAL_WINDOW_MS: i64 = 5 * 60_000;
/// Blocks younger than this are never healed (the probe cooldown).
pub const PROBE_AFTER_MS: i64 = 5 * 60_000;

/// Persisted block state helper.
#[derive(Clone, Copy, Debug, Default)]
pub struct BlockStore;

impl BlockStore {
    /// Creates an empty block helper.
    pub fn new() -> BlockStore {
        BlockStore
    }

    /// Returns the furthest block deadline across `""`, `"auth"`, and all `scopes`.
    pub async fn blocked_until(
        &self,
        store: &Store,
        provider: &str,
        credential_id: i64,
        scopes: &[String],
    ) -> Option<i64> {
        let rows = store.blocks_load(&provider_key(provider)).await.ok()?;
        let mut best: Option<i64> = None;
        for row in rows.iter().filter(|r| r.credential_id == credential_id) {
            let relevant = row.block_scope.is_empty()
                || row.block_scope == SCOPE_AUTH
                || row.block_scope == SCOPE_OAUTH_ORG_POLICY
                || scopes.contains(&row.block_scope);
            if relevant {
                best = Some(best.map_or(row.blocked_until_ms, |b| b.max(row.blocked_until_ms)));
            }
        }
        best
    }

    /// Returns true if `credential_id` has an active auth, org-policy, or model-policy block
    /// (as opposed to a rate-limit/usage block) at `now_ms`.
    pub async fn has_hard_block(
        &self,
        store: &Store,
        provider: &str,
        credential_id: i64,
        model: &str,
        now_ms: i64,
    ) -> bool {
        let Ok(rows) = store.blocks_load(&provider_key(provider)).await else {
            return false;
        };
        let model_scope = if model.is_empty() {
            None
        } else {
            Some(format!("model-policy:{model}"))
        };
        rows.iter()
            .filter(|r| r.credential_id == credential_id && r.blocked_until_ms > now_ms)
            .any(|r| {
                r.block_scope == SCOPE_AUTH
                    || r.block_scope == SCOPE_OAUTH_ORG_POLICY
                    || model_scope.as_deref() == Some(r.block_scope.as_str())
            })
    }

    /// Records a block scope until `until_ms`, keeping the longest deadline.
    pub async fn mark(
        &self,
        store: &Store,
        credential_id: i64,
        provider: &str,
        scope: &str,
        until_ms: i64,
    ) {
        let _ = store
            .blocks_upsert(credential_id, &provider_key(provider), scope, until_ms)
            .await;
    }

    /// Clears the `"auth"` block for `credential_id` (e.g. after a successful refresh).
    pub async fn clear_auth(&self, store: &Store, credential_id: i64, provider: &str) {
        let _ = store
            .blocks_delete_scope(credential_id, &provider_key(provider), SCOPE_AUTH)
            .await;
    }

    /// Clears all blocks for `credential_id` (e.g. after a fresh interactive re-login).
    pub async fn clear_all(&self, store: &Store, credential_id: i64, provider: &str) {
        let _ = store
            .blocks_delete_for_credential(credential_id, &provider_key(provider))
            .await;
    }

    /// Clears scopes a fresh usage report (≤ 5 min old) proves healthy, never within
    /// [`PROBE_AFTER_MS`] of a mark, and never heals `"auth"` or `"model-policy:*"`.
    pub async fn heal(
        &self,
        store: &Store,
        provider: &str,
        credential_id: i64,
        report: &UsageReport,
        now: i64,
    ) {
        if now - report.fetched_at_ms > HEAL_WINDOW_MS {
            return;
        }
        let Ok(rows) = store.blocks_load(&provider_key(provider)).await else {
            return;
        };
        let eval_time = now.min(report.fetched_at_ms);
        for row in rows.iter().filter(|r| r.credential_id == credential_id) {
            let scope = row.block_scope.as_str();
            if scope == SCOPE_AUTH || scope.starts_with("model-policy:") {
                continue;
            }
            let probe_after = row.updated_at * 1000 + PROBE_AFTER_MS;
            if probe_after > eval_time {
                continue;
            }
            if scope_proven_healthy(provider, report, scope, now) {
                let _ = store
                    .blocks_delete_scope(credential_id, &provider_key(provider), scope)
                    .await;
            }
        }
    }
}

/// Provider key used for the block table (`<provider>:oauth`).
pub fn provider_key(provider: &str) -> String {
    format!("{provider}:oauth")
}

/// Single scope written when a request for `(provider, model)` hits a rate/usage limit.
///
/// Never writes `"shared"` or `"model-policy:*"` so Spark/Chat and Fable/Opus stay isolated
/// and self-healing works.
pub fn rate_limit_write_scope(provider: &str, model: &str) -> String {
    let lower = model.to_ascii_lowercase();
    if provider == PROVIDER_ANTHROPIC {
        if lower.contains("fable") {
            "tier:fable".to_owned()
        } else if lower.contains("mythos") {
            "tier:mythos".to_owned()
        } else {
            String::new()
        }
    } else if provider == PROVIDER_OPENAI_CODEX {
        if is_codex_spark(model) {
            SCOPE_SPARK.to_owned()
        } else {
            SCOPE_CHAT.to_owned()
        }
    } else {
        String::new()
    }
}

/// All scopes checked (in addition to `""` and `"auth"`) when testing whether a candidate is
/// blocked for `(provider, model)`.
pub fn request_scopes(provider: &str, model: &str) -> Vec<String> {
    let lower = model.to_ascii_lowercase();
    let mut scopes = Vec::new();
    if provider == PROVIDER_ANTHROPIC {
        if lower.contains("fable") {
            scopes.push("tier:fable".to_owned());
        } else if lower.contains("mythos") {
            scopes.push("tier:mythos".to_owned());
        }
    } else if provider == PROVIDER_OPENAI_CODEX {
        scopes.push(if is_codex_spark(model) {
            SCOPE_SPARK.to_owned()
        } else {
            SCOPE_CHAT.to_owned()
        });
        scopes.push(SCOPE_SHARED.to_owned());
    }
    if !model.is_empty() {
        scopes.push(format!("model-policy:{model}"));
    }
    scopes
}

fn is_header_only_report(report: &UsageReport) -> bool {
    report.metadata.get("source").and_then(Value::as_str) == Some("ratelimit-headers")
}

/// Returns `true` only when `report` affirmatively proves `scope` has headroom (not exhausted).
pub fn scope_proven_healthy(provider: &str, report: &UsageReport, scope: &str, now: i64) -> bool {
    if scope == SCOPE_AUTH || scope.starts_with("model-policy:") {
        return false;
    }
    let has_exhausted = |limits: &[&crate::usage::UsageLimit]| {
        limits.iter().any(|l| {
            let expired = l.resets_at_ms.is_some_and(|r| r <= now);
            !expired && l.status == LimitStatus::Exhausted
        })
    };

    if provider == PROVIDER_ANTHROPIC {
        if is_header_only_report(report) || !claude::covers_shared_gates(report) {
            return false;
        }
        match scope {
            "" => {
                let gates: Vec<_> = report
                    .limits
                    .iter()
                    .filter(|l| l.scope.shared || l.scope.tier.is_some())
                    .collect();
                !has_exhausted(&gates)
            }
            "tier:fable" | "tier:mythos" => {
                let model = if scope == "tier:fable" {
                    "claude-fable"
                } else {
                    "claude-mythos"
                };
                let gates = scoped_limits(PROVIDER_ANTHROPIC, model, report);
                let has_tier_row = gates.iter().any(|l| !l.scope.shared);
                has_tier_row && !has_exhausted(&gates)
            }
            _ => false,
        }
    } else if provider == PROVIDER_OPENAI_CODEX {
        let meta = &report.metadata;
        let chat_allowed = meta.get("allowed").and_then(Value::as_bool) == Some(true)
            && meta.get("limitReached").and_then(Value::as_bool) == Some(false);
        match scope {
            SCOPE_CHAT => {
                let limits = scoped_limits(PROVIDER_OPENAI_CODEX, "gpt-5.3-codex", report);
                chat_allowed && !has_exhausted(&limits)
            }
            SCOPE_SPARK => {
                let spark_state = meta
                    .get("meterStates")
                    .and_then(|m| m.get("spark"))
                    .and_then(Value::as_object);
                let spark_allowed = spark_state
                    .and_then(|s| s.get("allowed"))
                    .and_then(Value::as_bool)
                    == Some(true)
                    && spark_state
                        .and_then(|s| s.get("limitReached"))
                        .and_then(Value::as_bool)
                        == Some(false);
                let limits = scoped_limits(PROVIDER_OPENAI_CODEX, "gpt-5.3-codex-spark", report);
                spark_allowed && !limits.is_empty() && !has_exhausted(&limits)
            }
            "" | SCOPE_SHARED => {
                let has_plan = codex::has_plan_windows(report);
                let gating: Vec<_> = report
                    .limits
                    .iter()
                    .filter(|l| !has_plan || l.id != codex::ID_SPEND_CAP)
                    .collect();
                chat_allowed && !has_exhausted(&gating)
            }
            _ => false,
        }
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usage::{LimitScope, UsageLimit, status_from_fraction};

    const NOW: i64 = 1_000_000;

    fn lim(id: &str, shared: bool, window_id: &str, tier: Option<&str>, used: f64) -> UsageLimit {
        UsageLimit {
            id: id.to_owned(),
            label: window_id.to_owned(),
            scope: LimitScope {
                shared,
                window_id: window_id.to_owned(),
                tier: tier.map(str::to_owned),
            },
            used_fraction: Some(used),
            status: status_from_fraction(used),
            ..UsageLimit::default()
        }
    }

    fn meta(v: Value) -> serde_json::Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    fn report(provider: &str, limits: Vec<UsageLimit>, metadata: Value) -> UsageReport {
        UsageReport {
            provider: provider.to_owned(),
            fetched_at_ms: NOW,
            limits,
            metadata: meta(metadata),
        }
    }

    fn claude_gates() -> Vec<UsageLimit> {
        vec![
            lim(claude::ID_FIVE_HOUR, true, "5h", None, 0.2),
            lim(claude::ID_SEVEN_DAY, true, "7d", None, 0.2),
        ]
    }

    #[test]
    fn write_scope_matrix() {
        let a = PROVIDER_ANTHROPIC;
        let c = PROVIDER_OPENAI_CODEX;
        assert_eq!(rate_limit_write_scope(a, "claude-fable-1"), "tier:fable");
        assert_eq!(rate_limit_write_scope(a, "claude-mythos-1"), "tier:mythos");
        assert_eq!(rate_limit_write_scope(a, "claude-opus-4"), "");
        assert_eq!(rate_limit_write_scope(a, "claude-sonnet-4"), "");
        assert_eq!(rate_limit_write_scope(a, "Claude-FABLE"), "tier:fable");
        assert_eq!(rate_limit_write_scope(c, "gpt-5.3-codex-spark"), "spark");
        assert_eq!(rate_limit_write_scope(c, "gpt-5.3-codex"), "chat");
        assert_eq!(rate_limit_write_scope("other", "gpt-5.3-codex"), "");
    }

    #[test]
    fn request_scopes_matrix() {
        assert_eq!(
            request_scopes(PROVIDER_OPENAI_CODEX, "gpt-5"),
            ["chat", "shared", "model-policy:gpt-5"]
        );
        assert_eq!(
            request_scopes(PROVIDER_OPENAI_CODEX, "gpt-spark"),
            ["spark", "shared", "model-policy:gpt-spark"]
        );
        assert_eq!(
            request_scopes(PROVIDER_ANTHROPIC, "claude-fable"),
            ["tier:fable", "model-policy:claude-fable"]
        );
        assert_eq!(
            request_scopes(PROVIDER_ANTHROPIC, "claude-sonnet"),
            ["model-policy:claude-sonnet"]
        );
        assert_eq!(
            request_scopes(PROVIDER_OPENAI_CODEX, ""),
            ["chat", "shared"]
        );
        assert!(request_scopes(PROVIDER_ANTHROPIC, "").is_empty());
    }

    #[test]
    fn healthy_never_for_auth_or_model_policy() {
        let r = report(PROVIDER_ANTHROPIC, claude_gates(), serde_json::json!({}));
        assert!(scope_proven_healthy(PROVIDER_ANTHROPIC, &r, "", NOW));
        assert!(!scope_proven_healthy(
            PROVIDER_ANTHROPIC,
            &r,
            SCOPE_AUTH,
            NOW
        ));
        assert!(!scope_proven_healthy(
            PROVIDER_ANTHROPIC,
            &r,
            "model-policy:x",
            NOW
        ));
        let r = report(
            PROVIDER_OPENAI_CODEX,
            vec![],
            serde_json::json!({"allowed": true, "limitReached": false}),
        );
        assert!(!scope_proven_healthy(
            PROVIDER_OPENAI_CODEX,
            &r,
            SCOPE_AUTH,
            NOW
        ));
        assert!(!scope_proven_healthy(
            PROVIDER_OPENAI_CODEX,
            &r,
            "model-policy:x",
            NOW
        ));
    }

    #[test]
    fn anthropic_healthy_requires_gate_coverage_and_non_header_report() {
        let only_5h = report(
            PROVIDER_ANTHROPIC,
            vec![lim(claude::ID_FIVE_HOUR, true, "5h", None, 0.2)],
            serde_json::json!({}),
        );
        assert!(!scope_proven_healthy(PROVIDER_ANTHROPIC, &only_5h, "", NOW));

        let header_only = report(
            PROVIDER_ANTHROPIC,
            claude_gates(),
            serde_json::json!({"source": "ratelimit-headers"}),
        );
        assert!(!scope_proven_healthy(
            PROVIDER_ANTHROPIC,
            &header_only,
            "",
            NOW
        ));

        let full = report(PROVIDER_ANTHROPIC, claude_gates(), serde_json::json!({}));
        assert!(scope_proven_healthy(PROVIDER_ANTHROPIC, &full, "", NOW));
        assert!(!scope_proven_healthy(
            PROVIDER_ANTHROPIC,
            &full,
            "tier:unknown",
            NOW
        ));

        let mut limits = claude_gates();
        limits.push(lim("anthropic:7d:opus", false, "7d", Some("opus"), 1.0));
        let tier_exhausted = report(PROVIDER_ANTHROPIC, limits, serde_json::json!({}));
        assert!(!scope_proven_healthy(
            PROVIDER_ANTHROPIC,
            &tier_exhausted,
            "",
            NOW
        ));
    }

    #[test]
    fn header_only_report_not_trusted_for_healing() {
        let r = UsageReport {
            provider: PROVIDER_ANTHROPIC.to_owned(),
            fetched_at_ms: NOW,
            limits: claude_gates(),
            metadata: codex::header_report_metadata(),
        };
        assert!(!scope_proven_healthy(PROVIDER_ANTHROPIC, &r, "", NOW));
    }

    #[test]
    fn anthropic_tier_scope_needs_tier_row() {
        let r = report(PROVIDER_ANTHROPIC, claude_gates(), serde_json::json!({}));
        assert!(!scope_proven_healthy(
            PROVIDER_ANTHROPIC,
            &r,
            "tier:fable",
            NOW
        ));

        let mut limits = claude_gates();
        limits.push(lim(
            claude::ID_SEVEN_DAY_OI,
            false,
            "7d",
            Some("fable"),
            0.3,
        ));
        let r = report(PROVIDER_ANTHROPIC, limits.clone(), serde_json::json!({}));
        assert!(scope_proven_healthy(
            PROVIDER_ANTHROPIC,
            &r,
            "tier:fable",
            NOW
        ));

        let last = limits.len() - 1;
        limits[last] = lim(claude::ID_SEVEN_DAY_OI, false, "7d", Some("fable"), 1.0);
        let r = report(PROVIDER_ANTHROPIC, limits.clone(), serde_json::json!({}));
        assert!(!scope_proven_healthy(
            PROVIDER_ANTHROPIC,
            &r,
            "tier:fable",
            NOW
        ));

        // An Exhausted row whose reset has passed counts as healthy.
        limits[last].resets_at_ms = Some(NOW);
        let r = report(PROVIDER_ANTHROPIC, limits, serde_json::json!({}));
        assert!(scope_proven_healthy(
            PROVIDER_ANTHROPIC,
            &r,
            "tier:fable",
            NOW
        ));
    }

    #[test]
    fn codex_chat_vs_spark_health() {
        let p = PROVIDER_OPENAI_CODEX;
        let plan = vec![
            lim(codex::ID_PRIMARY, true, "5h", None, 0.2),
            lim(codex::ID_SECONDARY, true, "7d", None, 0.2),
        ];
        let allowed = serde_json::json!({"allowed": true, "limitReached": false});

        let r = report(p, plan.clone(), allowed.clone());
        assert!(scope_proven_healthy(p, &r, SCOPE_CHAT, NOW));
        let r = report(p, plan.clone(), serde_json::json!({"allowed": true}));
        assert!(!scope_proven_healthy(p, &r, SCOPE_CHAT, NOW));
        let mut exhausted = plan.clone();
        exhausted[1] = lim(codex::ID_SECONDARY, true, "7d", None, 1.0);
        let r = report(p, exhausted, allowed.clone());
        assert!(!scope_proven_healthy(p, &r, SCOPE_CHAT, NOW));

        // Spark needs its meter state plus at least one spark limit.
        let spark_meta = serde_json::json!({
            "allowed": true,
            "limitReached": false,
            "meterStates": {"spark": {"allowed": true, "limitReached": false}},
        });
        let r = report(p, plan.clone(), spark_meta.clone());
        assert!(!scope_proven_healthy(p, &r, SCOPE_SPARK, NOW));
        let mut with_spark = plan.clone();
        with_spark.push(lim(
            "openai-codex:spark:primary",
            true,
            "5h",
            Some("spark"),
            0.2,
        ));
        let r = report(p, with_spark.clone(), allowed.clone());
        assert!(!scope_proven_healthy(p, &r, SCOPE_SPARK, NOW));
        let r = report(p, with_spark, spark_meta.clone());
        assert!(scope_proven_healthy(p, &r, SCOPE_SPARK, NOW));

        // Exhausted spark leaves chat healthy.
        let mut spark_out = plan.clone();
        spark_out.push(lim(
            "openai-codex:spark:primary",
            true,
            "5h",
            Some("spark"),
            1.0,
        ));
        let r = report(p, spark_out, spark_meta);
        assert!(!scope_proven_healthy(p, &r, SCOPE_SPARK, NOW));
        assert!(scope_proven_healthy(p, &r, SCOPE_CHAT, NOW));

        // "" and "shared" ignore an exhausted spend cap when plan windows exist.
        let mut capped = plan;
        capped.push(lim(
            codex::ID_SPEND_CAP,
            true,
            "spend-cap",
            Some("credits"),
            1.0,
        ));
        let r = report(p, capped, allowed.clone());
        assert!(scope_proven_healthy(p, &r, "", NOW));
        assert!(scope_proven_healthy(p, &r, SCOPE_SHARED, NOW));
        let cap_only = vec![lim(
            codex::ID_SPEND_CAP,
            true,
            "spend-cap",
            Some("credits"),
            1.0,
        )];
        let r = report(p, cap_only, allowed);
        assert!(!scope_proven_healthy(p, &r, "", NOW));
    }

    #[test]
    fn unknown_provider_never_healthy() {
        let r = report(
            "other",
            claude_gates(),
            serde_json::json!({"allowed": true}),
        );
        assert!(!scope_proven_healthy("other", &r, "", NOW));
    }
}
