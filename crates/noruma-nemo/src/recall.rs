//! Standard hybrid recall (FTS + morphological lexical + dense cosine + recency + importance,
//! multiplied by veracity & degradation tier weights), preview clipping, and 5-minute Enhanced
//! Recall Cache.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use lru::LruCache;

use crate::config::{NemoConfig, WeightsConfig};
use crate::embeddings::cosine_similarity;
use crate::lexical::lexical_coverage;
use crate::store::{NemoStore, now_ms};
use crate::types::{EpisodicMemoryRow, RecallHit, RecallOptions, StoreKind, WorkingMemoryRow};

const ENHANCED_CACHE_TTL: Duration = Duration::from_secs(300);
const ENHANCED_CACHE_CAP: usize = 256;
const RECENCY_HALF_LIFE_MS: f64 = 7.0 * 24.0 * 3_600_000.0; // 7 days

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RecallCacheKey {
    pub bank: String,
    pub query: String,
    pub limit: usize,
    pub channel: Option<String>,
    pub include_facts: bool,
    pub include_invalidated: bool,
    pub polyphonic: bool,
    pub content_preview_chars: usize,
    pub time_bucket: i64,
}

struct CachedRecall {
    inserted_at: Instant,
    hits: Vec<RecallHit>,
}

/// 5-minute option-keyed cache for `recall_enhanced`, invalidated per bank on any mutation.
pub(crate) struct EnhancedRecallCache {
    inner: Mutex<LruCache<RecallCacheKey, CachedRecall>>,
}

impl Default for EnhancedRecallCache {
    fn default() -> Self {
        Self {
            inner: Mutex::new(LruCache::new(
                NonZeroUsize::new(ENHANCED_CACHE_CAP).expect("non-zero cache capacity"),
            )),
        }
    }
}

impl EnhancedRecallCache {
    pub(crate) fn get(&self, key: &RecallCacheKey) -> Option<Vec<RecallHit>> {
        let mut g = self.inner.lock().expect("recall cache lock");
        if let Some(entry) = g.get(key) {
            if entry.inserted_at.elapsed() <= ENHANCED_CACHE_TTL {
                return Some(entry.hits.clone());
            }
            g.pop(key);
        }
        None
    }

    pub(crate) fn put(&self, key: RecallCacheKey, hits: Vec<RecallHit>) {
        let mut g = self.inner.lock().expect("recall cache lock");
        g.put(
            key,
            CachedRecall {
                inserted_at: Instant::now(),
                hits,
            },
        );
    }

    pub(crate) fn invalidate_bank(&self, bank: &str) {
        let mut g = self.inner.lock().expect("recall cache lock");
        let keys: Vec<RecallCacheKey> = g
            .iter()
            .filter(|(k, _)| k.bank == bank)
            .map(|(k, _)| k.clone())
            .collect();
        for k in keys {
            g.pop(&k);
        }
    }

    pub(crate) fn clear_all(&self) {
        let mut g = self.inner.lock().expect("recall cache lock");
        g.clear();
    }
}

/// Clips content at `max_chars` (appending `…`), setting `(clipped, truncated, full_length)`.
/// `max_chars == 0` disables clipping.
pub fn clip_preview(content: &str, max_chars: usize) -> (String, bool, usize) {
    let full_len = content.chars().count();
    if max_chars == 0 || full_len <= max_chars {
        return (content.to_owned(), false, full_len);
    }
    let clipped: String = content.chars().take(max_chars).collect();
    (format!("{clipped}…"), true, full_len)
}

/// Computes exponential recency score in `(0.0, 1.0]` with a 7-day half-life.
pub(crate) fn recency_score(created_at_ms: i64, now: i64) -> f64 {
    let age = (now - created_at_ms).max(0) as f64;
    (-std::f64::consts::LN_2 * (age / RECENCY_HALF_LIFE_MS)).exp()
}

/// Loaded bank data reused across standard hybrid and polyphonic voices.
pub(crate) struct BankRecallData {
    pub working: Vec<WorkingMemoryRow>,
    pub episodic: Vec<EpisodicMemoryRow>,
    pub embeddings: HashMap<(StoreKind, String), Vec<f32>>,
    pub fts_working: HashMap<String, f64>,
    pub fts_episodic: HashMap<String, f64>,
}

pub(crate) async fn load_bank_recall_data(
    store: &NemoStore,
    cfg: &NemoConfig,
    bank: &str,
    query: &str,
    opts: &RecallOptions,
) -> Result<BankRecallData, String> {
    let working = store
        .list_working(bank, opts.include_invalidated, opts.channel.as_deref())
        .await?;
    let episodic = store
        .list_episodic(bank, opts.include_invalidated, opts.channel.as_deref())
        .await?;

    let fts_limit = (opts.limit.max(8) * 8).min(256);
    let fts_w_raw = store
        .fts_search_working(bank, query, &cfg.synonyms, fts_limit)
        .await
        .unwrap_or_default();
    let fts_e_raw = store
        .fts_search_episodic(bank, query, &cfg.synonyms, fts_limit)
        .await
        .unwrap_or_default();

    let embeddings = store
        .list_embeddings(bank)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|e| ((e.store_kind, e.memory_id), e.vector))
        .collect();

    Ok(BankRecallData {
        working,
        episodic,
        embeddings,
        fts_working: normalize_score_map(fts_w_raw),
        fts_episodic: normalize_score_map(fts_e_raw),
    })
}

fn normalize_score_map(pairs: Vec<(String, f64)>) -> HashMap<String, f64> {
    let max = pairs.iter().map(|(_, s)| *s).fold(0.0f64, f64::max);
    let mut map = HashMap::with_capacity(pairs.len());
    for (id, s) in pairs {
        let norm = if max > 0.0 {
            (s / max).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let entry = map.entry(id).or_insert(0.0);
        if norm > *entry {
            *entry = norm;
        }
    }
    map
}

/// Computes the standard veracity/tier-weighted hybrid ranking over loaded working & episodic rows.
pub(crate) fn rank_standard_hybrid(
    data: &BankRecallData,
    cfg: &NemoConfig,
    weights: &WeightsConfig,
    query: &str,
    query_vec: Option<&[f32]>,
    now: i64,
    preview_chars: usize,
) -> Vec<RecallHit> {
    let mut hits = Vec::new();
    let has_dense = query_vec.is_some();

    for w in &data.working {
        let fts = data.fts_working.get(&w.id).copied().unwrap_or(0.0);
        let lex = lexical_coverage(query, &w.content, &cfg.synonyms);
        let dense = query_vec
            .and_then(|qv| {
                data.embeddings
                    .get(&(StoreKind::Working, w.id.clone()))
                    .map(|dv| cosine_similarity(qv, dv).max(0.0))
            })
            .unwrap_or(0.0);

        // Require at least some lexical or dense relevance signal when query is non-empty.
        if !query.trim().is_empty() && fts <= 0.0 && lex <= 0.0 && dense < 0.25 {
            continue;
        }

        let rec = recency_score(w.created_at, now);
        let imp = w.importance.clamp(0.0, 1.0);
        let base = if has_dense {
            0.35 * dense + 0.30 * lex + 0.15 * fts + 0.10 * rec + 0.10 * imp
        } else {
            0.50 * lex + 0.25 * fts + 0.125 * rec + 0.125 * imp
        };
        let score = base * w.veracity.weight(weights);
        if score <= 0.0 {
            continue;
        }
        let (preview, truncated, full_length) = clip_preview(&w.content, preview_chars);
        hits.push(RecallHit {
            id: w.id.clone(),
            bank: w.bank.clone(),
            store_kind: StoreKind::Working,
            content: preview,
            truncated,
            full_length,
            score,
            source: w.source.clone(),
            veracity: w.veracity,
            tier: None,
            fact_id: None,
            created_at: w.created_at,
        });
    }

    for ep in &data.episodic {
        let searchable = if ep.summary.is_empty() {
            ep.content.as_str()
        } else {
            ep.summary.as_str()
        };
        let fts = data.fts_episodic.get(&ep.id).copied().unwrap_or(0.0);
        let lex = lexical_coverage(query, searchable, &cfg.synonyms)
            .max(lexical_coverage(query, &ep.content, &cfg.synonyms) * 0.9);
        let dense = query_vec
            .and_then(|qv| {
                data.embeddings
                    .get(&(StoreKind::Episodic, ep.id.clone()))
                    .map(|dv| cosine_similarity(qv, dv).max(0.0))
            })
            .unwrap_or(0.0);

        if !query.trim().is_empty() && fts <= 0.0 && lex <= 0.0 && dense < 0.25 {
            continue;
        }

        let rec = recency_score(ep.created_at, now);
        let imp = ep.importance.clamp(0.0, 1.0);
        let base = if has_dense {
            0.35 * dense + 0.30 * lex + 0.15 * fts + 0.10 * rec + 0.10 * imp
        } else {
            0.50 * lex + 0.25 * fts + 0.125 * rec + 0.125 * imp
        };
        let score = base * ep.veracity.weight(weights) * weights.tier_weight(ep.tier);
        if score <= 0.0 {
            continue;
        }
        let body = if ep.summary.is_empty() {
            ep.content.as_str()
        } else {
            ep.summary.as_str()
        };
        let (preview, truncated, full_length) = clip_preview(body, preview_chars);
        hits.push(RecallHit {
            id: ep.id.clone(),
            bank: ep.bank.clone(),
            store_kind: StoreKind::Episodic,
            content: preview,
            truncated,
            full_length,
            score,
            source: ep.source.clone(),
            veracity: ep.veracity,
            tier: Some(ep.tier),
            fact_id: None,
            created_at: ep.created_at,
        });
    }

    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.created_at.cmp(&a.created_at))
            .then_with(|| a.id.cmp(&b.id))
    });
    hits
}

/// Runs standard hybrid recall for a single bank.
pub(crate) async fn run_standard_recall(
    store: &NemoStore,
    cfg: &NemoConfig,
    bank: &str,
    query: &str,
    query_vec: Option<&[f32]>,
    opts: &RecallOptions,
) -> Result<Vec<RecallHit>, String> {
    let data = load_bank_recall_data(store, cfg, bank, query, opts).await?;
    let weights = cfg.effective_weights();
    let now = opts.now_ms.unwrap_or_else(now_ms);
    let preview_chars = opts
        .content_preview_chars
        .unwrap_or(cfg.content_preview_chars);
    let mut hits = rank_standard_hybrid(&data, cfg, &weights, query, query_vec, now, preview_chars);
    if opts.limit > 0 {
        hits.truncate(opts.limit);
    }
    Ok(hits)
}
