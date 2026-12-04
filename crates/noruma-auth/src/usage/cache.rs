//! Usage report cache: 5-minute TTL with ±25% jitter, 24-hour last-good, failure cooldowns,
//! and in-place header snapshot merging.

use getrandom::fill as random_fill;

use super::{LimitStatus, UsageLimit, UsageReport};
use crate::store::{AuthProvider, Store};

/// Successful report TTL (5 minutes ± 25% jitter).
pub const REPORT_TTL_MS: i64 = 5 * 60_000;
/// Last-good report retention (24 hours).
pub const LAST_GOOD_TTL_MS: i64 = 24 * 3_600_000;
/// Minimum gap between header snapshot writes for one account unless exhausted.
pub const HEADER_SNAPSHOT_INTERVAL_MS: i64 = 60_000;

fn report_key(provider: AuthProvider, id: i64) -> String {
    format!("usage_cache:{provider}:{id}")
}

fn last_good_key(provider: AuthProvider, id: i64) -> String {
    format!("usage_last_good:{provider}:{id}")
}

fn failure_key(provider: AuthProvider, id: i64) -> String {
    format!("usage_failure:{provider}:{id}")
}

fn header_stamp_key(provider: AuthProvider, id: i64) -> String {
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
pub async fn fresh_report(
    store: &Store,
    provider: AuthProvider,
    id: i64,
    now: i64,
) -> Option<UsageReport> {
    store
        .cache_get(&report_key(provider, id), now)
        .await
        .and_then(|raw| serde_json::from_str::<UsageReport>(&raw).ok())
}

/// Returns the 24-hour last-good fallback report, if any.
pub async fn last_good_report(
    store: &Store,
    provider: AuthProvider,
    id: i64,
    now: i64,
) -> Option<UsageReport> {
    store
        .cache_get(&last_good_key(provider, id), now)
        .await
        .and_then(|raw| serde_json::from_str::<UsageReport>(&raw).ok())
}

/// Returns the fresh cached report if available, otherwise falls back to the 24h last-good report.
pub async fn report(
    store: &Store,
    provider: AuthProvider,
    id: i64,
    now: i64,
) -> Option<UsageReport> {
    match fresh_report(store, provider, id, now).await {
        Some(rep) => Some(rep),
        None => last_good_report(store, provider, id, now).await,
    }
}

/// Stores a fetched report under the jittered 5-minute TTL and as 24-hour last-good.
pub async fn put(store: &Store, provider: AuthProvider, id: i64, report: &UsageReport, now: i64) {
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
pub async fn invalidate(store: &Store, provider: AuthProvider, id: i64) {
    store.cache_delete(&report_key(provider, id)).await;
}

/// Purges both fresh and last-good cached reports (called on 401/403 auth rejection).
pub async fn purge(store: &Store, provider: AuthProvider, id: i64) {
    store.cache_delete(&report_key(provider, id)).await;
    store.cache_delete(&last_good_key(provider, id)).await;
}

/// True when a soft failure happened within the provider's cooldown.
pub async fn failed_recently(store: &Store, provider: AuthProvider, id: i64, now: i64) -> bool {
    store
        .cache_get(&failure_key(provider, id), now)
        .await
        .is_some()
}

/// Records a soft failure for the provider's cooldown window (60s Claude / 10s Codex).
pub async fn mark_failed(store: &Store, provider: AuthProvider, id: i64, now: i64) {
    let cooldown = match provider {
        AuthProvider::Anthropic => super::claude::FAILURE_BACKOFF_MS,
        AuthProvider::OpenAiCodex => super::codex::FAILURE_BACKOFF_MS,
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
    provider: AuthProvider,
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

    let (mut base_report, fresh_exp, last_good_exp, is_fresh_or_header_only) =
        if let Some((raw, exp)) = fresh_entry
            && let Ok(r) = serde_json::from_str::<UsageReport>(&raw)
        {
            (r, Some(exp), now + LAST_GOOD_TTL_MS, true)
        } else if let Some((raw, exp)) = last_good_entry
            && let Ok(r) = serde_json::from_str::<UsageReport>(&raw)
        {
            // Keep the original `fetched_at_ms` and TTL of the stale full report so header-only
            // merges never disguise 24h-old metadata as freshly verified for `blocks.heal`.
            (r, None, exp, false)
        } else {
            (
                UsageReport {
                    provider: provider.as_str().to_owned(),
                    fetched_at_ms: now,
                    limits: Vec::new(),
                    metadata: super::codex::header_report_metadata(),
                },
                None,
                now + LAST_GOOD_TTL_MS,
                true,
            )
        };

    merge_limits(&mut base_report.limits, limits);
    if is_fresh_or_header_only {
        base_report.fetched_at_ms = base_report.fetched_at_ms.max(now);
    }

    let Ok(json) = serde_json::to_string(&base_report) else {
        return;
    };
    // Preserve the remaining fresh TTL (never extend or invalidate it).
    if let Some(exp) = fresh_exp {
        store.cache_set(&report_key(provider, id), &json, exp).await;
    }
    store
        .cache_set(&last_good_key(provider, id), &json, last_good_exp)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usage::status_from_fraction;
    use std::path::PathBuf;

    const NOW: i64 = 1_700_000_000_000;
    const P: AuthProvider = AuthProvider::OpenAiCodex;

    async fn temp_store(name: &str) -> (Store, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "noruma-auth-cache-{name}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let store = Store::open(&dir).await.expect("open store");
        (store, dir)
    }

    fn limit(id: &str, used: f64, reset: Option<i64>, window: Option<i64>) -> UsageLimit {
        UsageLimit {
            id: id.to_owned(),
            used_fraction: Some(used),
            resets_at_ms: reset,
            window_ms: window,
            status: status_from_fraction(used),
            ..UsageLimit::default()
        }
    }

    fn sample_report() -> UsageReport {
        UsageReport {
            provider: P.as_str().to_owned(),
            fetched_at_ms: NOW,
            limits: vec![limit("a", 0.1, Some(NOW + 1_000), Some(5_000))],
            metadata: Default::default(),
        }
    }

    #[test]
    fn merge_limits_carries_reset_and_window() {
        let mut target = vec![limit("a", 0.1, Some(10), Some(20))];
        merge_limits(&mut target, &[limit("a", 0.95, None, None)]);
        assert_eq!(target.len(), 1);
        assert_eq!(target[0].used_fraction, Some(0.95));
        assert_eq!(target[0].status, LimitStatus::Warning);
        assert_eq!(target[0].resets_at_ms, Some(10));
        assert_eq!(target[0].window_ms, Some(20));

        merge_limits(&mut target, &[limit("a", 0.5, Some(99), None)]);
        assert_eq!(target[0].resets_at_ms, Some(99));
        assert_eq!(target[0].window_ms, Some(20));

        merge_limits(&mut target, &[limit("b", 0.2, None, None)]);
        assert_eq!(target.len(), 2);
        assert_eq!(target[1].id, "b");

        let before = target.clone();
        merge_limits(&mut target, &[]);
        assert_eq!(target, before);
    }

    #[test]
    fn jitter_stays_in_band() {
        for _ in 0..1000 {
            let j = jitter();
            assert!((0.75..=1.25).contains(&j), "{j}");
        }
    }

    #[tokio::test]
    async fn put_ttl_and_last_good() {
        let (store, dir) = temp_store("ttl").await;
        put(&store, P, 1, &sample_report(), NOW).await;
        assert!(fresh_report(&store, P, 1, NOW + 224_000).await.is_some());
        assert!(fresh_report(&store, P, 1, NOW + 376_000).await.is_none());
        assert_eq!(
            report(&store, P, 1, NOW + 23 * 3_600_000).await,
            Some(sample_report())
        );
        assert!(
            last_good_report(&store, P, 1, NOW + 25 * 3_600_000)
                .await
                .is_none()
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn invalidate_keeps_last_good_purge_removes_both() {
        let (store, dir) = temp_store("purge").await;
        put(&store, P, 1, &sample_report(), NOW).await;
        invalidate(&store, P, 1).await;
        assert!(fresh_report(&store, P, 1, NOW).await.is_none());
        assert!(last_good_report(&store, P, 1, NOW).await.is_some());
        assert!(report(&store, P, 1, NOW).await.is_some());

        put(&store, P, 1, &sample_report(), NOW).await;
        purge(&store, P, 1).await;
        assert!(fresh_report(&store, P, 1, NOW).await.is_none());
        assert!(last_good_report(&store, P, 1, NOW).await.is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn mark_failed_cooldown_per_provider() {
        let (store, dir) = temp_store("failed").await;
        mark_failed(&store, AuthProvider::Anthropic, 1, NOW).await;
        mark_failed(&store, AuthProvider::OpenAiCodex, 1, NOW).await;
        assert!(failed_recently(&store, AuthProvider::Anthropic, 1, NOW + 59_000).await);
        assert!(!failed_recently(&store, AuthProvider::Anthropic, 1, NOW + 61_000).await);
        assert!(failed_recently(&store, AuthProvider::OpenAiCodex, 1, NOW + 9_000).await);
        assert!(!failed_recently(&store, AuthProvider::OpenAiCodex, 1, NOW + 11_000).await);
        assert!(!failed_recently(&store, AuthProvider::OpenAiCodex, 2, NOW).await);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn ingest_headers_throttle_and_exhausted_bypass() {
        let (store, dir) = temp_store("throttle").await;
        let used =
            |r: Option<UsageReport>| r.and_then(|r| r.limit("a").and_then(|l| l.used_fraction));

        ingest_headers(&store, P, 1, &[], NOW).await;
        assert!(last_good_report(&store, P, 1, NOW).await.is_none());

        ingest_headers(&store, P, 1, &[limit("a", 0.1, None, None)], NOW).await;
        assert_eq!(used(last_good_report(&store, P, 1, NOW).await), Some(0.1));

        ingest_headers(&store, P, 1, &[limit("a", 0.2, None, None)], NOW + 30_000).await;
        assert_eq!(used(last_good_report(&store, P, 1, NOW).await), Some(0.1));

        ingest_headers(&store, P, 1, &[limit("a", 1.0, None, None)], NOW + 31_000).await;
        assert_eq!(used(last_good_report(&store, P, 1, NOW).await), Some(1.0));

        // After the 60s throttle window, a non-exhausted snapshot applies again.
        ingest_headers(&store, P, 1, &[limit("a", 0.3, None, None)], NOW + 92_000).await;
        assert_eq!(used(last_good_report(&store, P, 1, NOW).await), Some(0.3));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn ingest_headers_preserves_fresh_ttl() {
        let (store, dir) = temp_store("fresh").await;
        put(&store, P, 1, &sample_report(), NOW).await;
        let key = report_key(P, 1);
        let (_, exp_before) = store.cache_get_with_expiry(&key, NOW).await.unwrap();

        ingest_headers(&store, P, 1, &[limit("a", 0.4, None, None)], NOW - 5).await;
        let (raw, exp_after) = store.cache_get_with_expiry(&key, NOW).await.unwrap();
        assert_eq!(exp_after, exp_before);
        let merged: UsageReport = serde_json::from_str(&raw).unwrap();
        assert_eq!(merged.fetched_at_ms, NOW);
        let a = merged.limit("a").unwrap();
        assert_eq!(a.used_fraction, Some(0.4));
        assert_eq!(a.resets_at_ms, Some(NOW + 1_000));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn ingest_headers_without_cache_creates_header_only_report() {
        let (store, dir) = temp_store("headeronly").await;
        ingest_headers(&store, P, 1, &[limit("a", 0.4, None, None)], NOW).await;
        assert!(fresh_report(&store, P, 1, NOW).await.is_none());
        let lg = last_good_report(&store, P, 1, NOW).await.unwrap();
        assert_eq!(lg.metadata["source"], "ratelimit-headers");
        assert_eq!(lg.provider, P.as_str());
        assert_eq!(lg.fetched_at_ms, NOW);
        assert_eq!(lg.limits.len(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn ingest_headers_does_not_refresh_stale_last_good_timestamp_or_ttl() {
        let (store, dir) = temp_store("stale_lg").await;
        let base_t = NOW + 1_000_000;
        let stale = UsageReport {
            provider: P.as_str().to_owned(),
            fetched_at_ms: base_t,
            limits: vec![limit("a", 0.1, None, None)],
            metadata: serde_json::Map::new(),
        };
        put(&store, P, 2, &stale, base_t).await;
        let after_fresh_ttl = base_t + 10 * 60_000;
        assert!(fresh_report(&store, P, 2, after_fresh_ttl).await.is_none());
        ingest_headers(
            &store,
            P,
            2,
            &[limit("a", 0.5, None, None)],
            after_fresh_ttl,
        )
        .await;
        let rep = last_good_report(&store, P, 2, after_fresh_ttl)
            .await
            .expect("last good still present");
        assert_eq!(rep.fetched_at_ms, base_t);
        assert!(
            last_good_report(&store, P, 2, base_t + LAST_GOOD_TTL_MS + 1)
                .await
                .is_none()
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
