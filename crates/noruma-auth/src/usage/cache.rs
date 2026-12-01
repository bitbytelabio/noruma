//! Usage report cache: 5-minute TTL with jitter, 24-hour last-good, failure cooldowns,
//! and header snapshot merging.

use getrandom::fill as random_fill;
use serde_json::Value;

use super::{LimitStatus, UsageLimit, UsageReport};
use crate::store::Store;

/// Successful report TTL.
pub const REPORT_TTL_MS: i64 = 5 * 60_000;
/// Last-good report retention.
pub const LAST_GOOD_TTL_MS: i64 = 24 * 3_600_000;
/// Minimum gap between header snapshots for one account.
pub const HEADER_SNAPSHOT_INTERVAL_MS: i64 = 60_000;
/// Header snapshots (merged) are kept this long.
pub const HEADER_SNAPSHOT_TTL_MS: i64 = 24 * 3_600_000;

fn report_key(provider: &str, id: i64) -> String {
    format!("usage_cache:{provider}:{id}")
}

fn last_good_key(provider: &str, id: i64) -> String {
    format!("usage_last_good:{provider}:{id}")
}

fn failure_key(provider: &str, id: i64) -> String {
    format!("usage_failure:{provider}:{id}")
}

fn header_key(provider: &str, id: i64) -> String {
    format!("usage_headers:{provider}:{id}")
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

/// Returns the cached report (fresh or within the last-good window).
pub fn report(store: &Store, provider: &str, id: i64, now: i64) -> Option<UsageReport> {
    let cached = store
        .cache_get(&report_key(provider, id), now)
        .and_then(|raw| serde_json::from_str::<UsageReport>(&raw).ok());
    if cached.is_some() {
        return cached;
    }
    store
        .cache_get(&last_good_key(provider, id), now)
        .and_then(|raw| serde_json::from_str::<UsageReport>(&raw).ok())
}

/// Stores a fetched report under the jittered TTL and as last-good.
pub fn put(store: &Store, provider: &str, id: i64, report: &UsageReport, now: i64) {
    let Ok(json) = serde_json::to_string(report) else {
        return;
    };
    let ttl = (REPORT_TTL_MS as f64 * jitter()) as i64;
    store.cache_set(&report_key(provider, id), &json, now + ttl);
    store.cache_set(
        &last_good_key(provider, id),
        &json,
        now + LAST_GOOD_TTL_MS,
    );
}

/// Removes the fresh report, forcing the next lookup to refetch.
pub fn invalidate(store: &Store, provider: &str, id: i64) {
    store.cache_delete(&report_key(provider, id));
}

/// True when a soft failure happened within the provider's cooldown.
pub fn failed_recently(store: &Store, provider: &str, id: i64, now: i64) -> bool {
    store.cache_get(&failure_key(provider, id), now).is_some()
}

/// Records a soft failure for the provider's cooldown window.
pub fn mark_failed(store: &Store, provider: &str, id: i64, now: i64) {
    let cooldown = if provider == crate::store::PROVIDER_ANTHROPIC {
        super::claude::FAILURE_BACKOFF_MS
    } else {
        super::codex::FAILURE_BACKOFF_MS
    };
    store.cache_set(&failure_key(provider, id), "1", now + cooldown);
}

/// Merges header-derived limits into the stored snapshot.
///
/// Snapshots are written at most once per [`HEADER_SNAPSHOT_INTERVAL_MS`] unless the
/// incoming limits report an exhausted window.
pub fn ingest_headers(store: &Store, provider: &str, id: i64, limits: &[UsageLimit], now: i64) {
    if limits.is_empty() {
        return;
    }
    let exhausted = limits
        .iter()
        .any(|l| l.status == LimitStatus::Exhausted);
    if !exhausted && store.cache_get(&header_stamp_key(provider, id), now).is_some() {
        return;
    }
    let merged = merge_snapshot(store, provider, id, limits, now);
    let Ok(json) = serde_json::to_string(&merged) else {
        return;
    };
    store.cache_set(
        &header_key(provider, id),
        &json,
        now + HEADER_SNAPSHOT_TTL_MS,
    );
    store.cache_set(
        &header_stamp_key(provider, id),
        "1",
        now + HEADER_SNAPSHOT_INTERVAL_MS,
    );
}

/// Returns the stored header snapshot for one account.
pub fn header_snapshot(store: &Store, provider: &str, id: i64, now: i64) -> Vec<UsageLimit> {
    store
        .cache_get(&header_key(provider, id), now)
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| serde_json::from_value::<Vec<UsageLimit>>(v).ok())
        .unwrap_or_default()
}

fn merge_snapshot(
    store: &Store,
    provider: &str,
    id: i64,
    limits: &[UsageLimit],
    now: i64,
) -> Vec<UsageLimit> {
    let mut merged = header_snapshot(store, provider, id, now);
    for limit in limits {
        match merged
            .iter_mut()
            .find(|existing| existing.id == limit.id)
        {
            Some(existing) => {
                // A window without an observed reset is carried over from the first snapshot.
                let carried = limit.resets_at_ms.or(existing.resets_at_ms);
                *existing = limit.clone();
                existing.resets_at_ms = carried;
            }
            None => merged.push(limit.clone()),
        }
    }
    merged
}
