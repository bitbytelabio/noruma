//! Block scopes with longest-wins semantics and self-healing.

use crate::store::Store;
use crate::usage::{LimitStatus, LimitUnit, UsageLimit, UsageReport, claude, codex};

/// Scope for authentication failures.
pub const SCOPE_AUTH: &str = "auth";
/// Scope for the shared request pool.
pub const SCOPE_SHARED: &str = "shared";
/// Scope for Codex ChatGPT models.
pub const SCOPE_CHAT: &str = "chat";
/// Scope for Codex Spark.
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

    /// Returns the furthest block deadline across the unscoped, auth, and request scopes.
    pub fn blocked_until(
        &self,
        store: &Store,
        provider: &str,
        credential_id: i64,
        scopes: &[String],
    ) -> Option<i64> {
        let rows = store.blocks_load(&provider_key(provider)).ok()?;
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
    pub fn mark(
        &self,
        store: &Store,
        credential_id: i64,
        provider: &str,
        scope: &str,
        until_ms: i64,
    ) {
        let _ = store.blocks_upsert(credential_id, &provider_key(provider), scope, until_ms);
    }

    /// Clears scopes a fresh report proves healthy, never within [`PROBE_AFTER_MS`] of a mark.
    pub fn heal(
        &self,
        store: &Store,
        provider: &str,
        credential_id: i64,
        report: &UsageReport,
        scopes: &[String],
        now: i64,
    ) {
        if now - report.fetched_at_ms > HEAL_WINDOW_MS {
            return;
        }
        let Ok(rows) = store.blocks_load(&provider_key(provider)) else {
            return;
        };
        let mut candidates: Vec<&str> = scopes.iter().map(String::as_str).collect();
        candidates.push("");
        for scope in candidates {
            if scope == SCOPE_AUTH || exhausted_in_scope(provider, report, scope) {
                continue;
            }
            let fresh_mark = rows.iter().any(|r| {
                r.credential_id == credential_id
                    && r.block_scope == scope
                    && now - r.updated_at * 1000 < PROBE_AFTER_MS
            });
            if !fresh_mark {
                let _ = store.blocks_delete_scope(credential_id, &provider_key(provider), scope);
            }
        }
    }
}

/// Provider key used for the block table (`<provider>:oauth`).
pub fn provider_key(provider: &str) -> String {
    format!("{provider}:oauth")
}

/// Block scopes that apply to a request for `model`.
pub fn request_scopes(provider: &str, model: &str) -> Vec<String> {
    let lower = model.to_ascii_lowercase();
    let mut scopes = vec![SCOPE_SHARED.to_owned()];
    if provider == crate::store::PROVIDER_ANTHROPIC {
        for tier in ["fable", "mythos"] {
            if lower.contains(tier) {
                scopes.push(format!("tier:{tier}"));
            }
        }
    } else if provider == crate::store::PROVIDER_OPENAI_CODEX {
        scopes.push(if lower.contains("spark") {
            SCOPE_SPARK.to_owned()
        } else {
            SCOPE_CHAT.to_owned()
        });
    }
    scopes.push(format!("model-policy:{model}"));
    scopes
}

/// True when `report` shows an exhausted window inside `scope`.
pub fn exhausted_in_scope(_provider: &str, report: &UsageReport, scope: &str) -> bool {
    let exhausted = |l: &&UsageLimit| {
        l.unit == LimitUnit::Percent && l.status == LimitStatus::Exhausted
    };
    match scope {
        "" | SCOPE_SHARED => report
            .limits
            .iter()
            .filter(exhausted)
            .any(|l| l.id != claude::ID_EXTRA && l.id != codex::ID_SPEND_CAP),
        SCOPE_AUTH => false,
        SCOPE_CHAT => report
            .limits
            .iter()
            .filter(exhausted)
            .any(|l| l.id == codex::ID_PRIMARY || l.id == codex::ID_SECONDARY),
        SCOPE_SPARK => report
            .limits
            .iter()
            .filter(exhausted)
            .any(|l| l.id.contains(":spark")),
        other if other.starts_with("tier:") => {
            let tier = &other[5..];
            report
                .limits
                .iter()
                .filter(exhausted)
                .any(|l| l.tier.as_deref() == Some(tier))
        }
        // Usage bodies never describe a model policy, so such blocks are never healed by one.
        other if other.starts_with("model-policy:") => true,
        _ => report.limits.iter().filter(exhausted).any(|_| true),
    }
}
