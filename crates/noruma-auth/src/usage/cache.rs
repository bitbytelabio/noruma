//! Usage report cache: 5-minute TTL with ±25% jitter, 24-hour last-good, failure cooldowns,
//! and in-place header snapshot merging.

use getrandom::fill as random_fill;

use super::{LimitStatus, UsageLimit, UsageReport};
use crate::store::Store;

/// Successful report TTL (5 minutes ± 25% jitter).
pub const REPORT_TTL_MS: i64 = 5 * 60_000;
/// Last-good report retention (24 hours).
pub const LAST_GOOD_TTL_MS: i64 = 24 * 3_600_000;
/// Minimum gap between header snapshot writes for one account unless exhausted.
pub const HEADER_SNAPSHOT_INTERVAL_MS: i64 = 60_000;

fn report_key(provider: &str, id: i64) -> String {
    format!("usage_cache:{provider}:{id}")
}

fn last_good_key(provider: &str, id: i64) -> String {
    format!("usage_last_good:{provider}:{id}")
}

fn failure_key(provider: &str, id: i64) -> String {
    format!("usage_failure:{provider}:{id}")
}

fn header_stamp_key(provider: &str, id: i64) -> String {
    format!("usage_headers_at:{provider}:{id}")
}

/// Jitter factor in `0.75..=1.25`.
fn jitter() -> f64 {
    let mut buf = [0u8; 8];
    if random_fill(&mut buf).is_err() {
        return 1.0;
    }
    let raw = u64::from_le_bytes(buf);
    0.75 + (raw as f64 / u64::MAX as f64) * 0.5
}

/// Returns the fresh cached report (within its 5-minute ±25% TTL), or `None` if expired.
pub async fn fresh_report(store: &Store, provider: &str, id: i64, now: i64) -> Option<UsageReport> {
    store
        .cache_get(&report_key(provider, id), now)
        .await
        .and_then(|raw| serde_json::from_str::<UsageReport>(&raw).ok())
}

/// Returns the 24-hour last-good fallback report, if any.
pub async fn last_good_report(
    store: &Store,
    provider: &str,
    id: i64,
    now: i64,
) -> Option<UsageReport> {
    store
        .cache_get(&last_good_key(provider, id), now)
        .await
        .and_then(|raw| serde_json::from_str::<UsageReport>(&raw).ok())
}

/// Returns the fresh cached report if available, otherwise falls back to the 24h last-good report.
pub async fn report(store: &Store, provider: &str, id: i64, now: i64) -> Option<UsageReport> {
    match fresh_report(store, provider, id, now).await {
        Some(rep) => Some(rep),
        None => last_good_report(store, provider, id, now).await,
    }
}

/// Stores a fetched report under the jittered 5-minute TTL and as 24-hour last-good.
pub async fn put(store: &Store, provider: &str, id: i64, report: &UsageReport, now: i64) {
    let Ok(json) = serde_json::to_string(report) else {
        return;
    };
    let ttl = (REPORT_TTL_MS as f64 * jitter()) as i64;
    store
        .cache_set(&report_key(provider, id), &json, now + ttl)
        .await;
    store
        .cache_set(&last_good_key(provider, id), &json, now + LAST_GOOD_TTL_MS)
        .await;
}

/// Removes the fresh report, forcing the next lookup to refetch.
pub async fn invalidate(store: &Store, provider: &str, id: i64) {
    store.cache_delete(&report_key(provider, id)).await;
}

/// Purges both fresh and last-good cached reports (called on 401/403 auth rejection).
pub async fn purge(store: &Store, provider: &str, id: i64) {
    store.cache_delete(&report_key(provider, id)).await;
    store.cache_delete(&last_good_key(provider, id)).await;
}

/// True when a soft failure happened within the provider's cooldown.
pub async fn failed_recently(store: &Store, provider: &str, id: i64, now: i64) -> bool {
    store
        .cache_get(&failure_key(provider, id), now)
        .await
        .is_some()
}

/// Records a soft failure for the provider's cooldown window (60s Claude / 10s Codex).
pub async fn mark_failed(store: &Store, provider: &str, id: i64, now: i64) {
    let cooldown = if provider == crate::store::PROVIDER_ANTHROPIC {
        super::claude::FAILURE_BACKOFF_MS
    } else {
        super::codex::FAILURE_BACKOFF_MS
    };
    store
        .cache_set(&failure_key(provider, id), "1", now + cooldown)
        .await;
}

/// Merges header-derived limits directly into the cached report by limit id without extending
/// or invalidating the fresh cache TTL.
///
/// Throttled to at most once per 60 seconds per credential unless an incoming limit is `Exhausted`.
pub async fn ingest_headers(
    store: &Store,
    provider: &str,
    id: i64,
    limits: &[UsageLimit],
    now: i64,
) {
    if limits.is_empty() {
        return;
    }
    let exhausted = limits.iter().any(|l| l.status == LimitStatus::Exhausted);
    if !exhausted
        && store
            .cache_get(&header_stamp_key(provider, id), now)
            .await
            .is_some()
    {
        return;
    }

    let fresh_entry = store
        .cache_get_with_expiry(&report_key(provider, id), now)
        .await;
    let last_good_entry = store
        .cache_get_with_expiry(&last_good_key(provider, id), now)
        .await;

    let (mut base_report, fresh_exp) = if let Some((raw, exp)) = fresh_entry
        && let Ok(r) = serde_json::from_str::<UsageReport>(&raw)
    {
        (r, Some(exp))
    } else if let Some((raw, _)) = last_good_entry
        && let Ok(r) = serde_json::from_str::<UsageReport>(&raw)
    {
        (r, None)
    } else {
        (
            UsageReport {
                provider: provider.to_owned(),
                fetched_at_ms: now,
                limits: Vec::new(),
                metadata: super::codex::header_report_metadata(),
            },
            None,
        )
    };

    merge_limits(&mut base_report.limits, limits);
    base_report.fetched_at_ms = base_report.fetched_at_ms.max(now);

    let Ok(json) = serde_json::to_string(&base_report) else {
        return;
    };
    // Preserve the remaining fresh TTL (never extend or invalidate it).
    if let Some(exp) = fresh_exp {
        store.cache_set(&report_key(provider, id), &json, exp).await;
    }
    store
        .cache_set(&last_good_key(provider, id), &json, now + LAST_GOOD_TTL_MS)
        .await;
    store
        .cache_set(
            &header_stamp_key(provider, id),
            "1",
            now + HEADER_SNAPSHOT_INTERVAL_MS,
        )
        .await;
}

fn merge_limits(target: &mut Vec<UsageLimit>, incoming: &[UsageLimit]) {
    for limit in incoming {
        match target.iter_mut().find(|existing| existing.id == limit.id) {
            Some(existing) => {
                let carried_reset = limit.resets_at_ms.or(existing.resets_at_ms);
                let carried_window = limit.window_ms.or(existing.window_ms);
                *existing = limit.clone();
                existing.resets_at_ms = carried_reset;
                existing.window_ms = carried_window;
            }
            None => target.push(limit.clone()),
        }
    }
}
