//! Block scopes with longest-wins semantics and self-healing.

use serde_json::Value;

use crate::rank::{is_codex_spark, scoped_limits};
use crate::store::{PROVIDER_ANTHROPIC, PROVIDER_OPENAI_CODEX, Store};
use crate::usage::{LimitStatus, UsageReport, claude, codex};

/// Scope for authentication failures (never healed by usage reports).
pub const SCOPE_AUTH: &str = "auth";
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
                || scopes.contains(&row.block_scope);
            if relevant {
                best = Some(best.map_or(row.blocked_until_ms, |b| b.max(row.blocked_until_ms)));
            }
        }
        best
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
