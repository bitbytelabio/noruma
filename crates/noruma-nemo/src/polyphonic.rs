//! Polyphonic Recall: 5-voice Reciprocal Rank Fusion (RRF, `k = 60`) combining:
//! 1. `hybrid` voice (veracity & degradation tier weighted)
//! 2. `vector` voice (pure dense cosine similarity)
//! 3. `graph` voice (bounded BFS over `EpisodicGraph`)
//! 4. `fact` voice (`nemo_consolidated_facts` + `nemo_facts`, normalized by lexical coverage and
//!    mapped back to source memory IDs while preserving `fact_id`)
//! 5. `temporal` voice (timestamp recency & temporal literal matching).

use std::collections::HashMap;

use chrono::{DateTime, Utc};

use crate::config::NemoConfig;
use crate::embeddings::cosine_similarity;
use crate::graph::find_related_memories;
use crate::lexical::{lexical_coverage, tokenize};
use crate::recall::{
    BankRecallData, clip_preview, load_bank_recall_data, rank_standard_hybrid, recency_score,
};
use crate::store::{NemoStore, now_ms};
use crate::types::{RecallHit, RecallOptions, StoreKind};

const RRF_K: f64 = 60.0;

#[derive(Clone, PartialEq, Eq, Hash)]
struct MemKey {
    store_kind: StoreKind,
    id: String,
}

/// Runs 5-voice RRF Polyphonic Recall over `bank`.
pub(crate) async fn run_polyphonic_recall(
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

    // Index all loaded rows so every voice can materialize full `RecallHit` metadata.
    let mut working_by_id = HashMap::with_capacity(data.working.len());
    for w in &data.working {
        working_by_id.insert(w.id.clone(), w);
    }
    let mut episodic_by_id = HashMap::with_capacity(data.episodic.len());
    for e in &data.episodic {
        episodic_by_id.insert(e.id.clone(), e);
    }

    // Voice 1: hybrid (veracity + tier weighted).
    let hybrid_hits =
        rank_standard_hybrid(&data, cfg, &weights, query, query_vec, now, preview_chars);
    let voice_hybrid: Vec<MemKey> = hybrid_hits
        .iter()
        .map(|h| MemKey {
            store_kind: h.store_kind,
            id: h.id.clone(),
        })
        .collect();

    // Voice 2: vector (dense cosine without veracity multipliers).
    let voice_vector = rank_vector_voice(&data, query_vec);

    // Voice 3: graph (bounded BFS over EpisodicGraph seeded from query participants + top hybrid hits).
    let seed_ids: Vec<String> = hybrid_hits.iter().take(6).map(|h| h.id.clone()).collect();
    let graph_raw = find_related_memories(store, bank, query, &seed_ids)
        .await
        .unwrap_or_default();
    let voice_graph: Vec<MemKey> = graph_raw
        .into_iter()
        .filter_map(|(id, _)| {
            if working_by_id.contains_key(&id) {
                Some(MemKey {
                    store_kind: StoreKind::Working,
                    id,
                })
            } else if episodic_by_id.contains_key(&id) {
                Some(MemKey {
                    store_kind: StoreKind::Episodic,
                    id,
                })
            } else {
                None
            }
        })
        .collect();

    // Voice 4: fact (consolidated_facts + facts normalized by lexical coverage, mapped back to source memory).
    let (voice_fact, fact_by_mem) = if opts.include_facts {
        rank_fact_voice(store, cfg, bank, query, &working_by_id, &episodic_by_id).await
    } else {
        (Vec::new(), HashMap::new())
    };

    // Voice 5: temporal (temporal keyword / date match + recency for lexically/graph relevant rows).
    let voice_temporal = rank_temporal_voice(&data, query, now);

    // Fuse all 5 voices with Reciprocal Rank Fusion (1 / (k + rank)).
    let mut rrf_scores: HashMap<MemKey, f64> = HashMap::new();
    for (voice, weight) in [
        (&voice_hybrid, 1.25),
        (&voice_vector, 1.0),
        (&voice_graph, 1.0),
        (&voice_fact, 1.0),
        (&voice_temporal, 0.75),
    ] {
        for (rank, key) in voice.iter().enumerate() {
            let contrib = weight / (RRF_K + (rank + 1) as f64);
            *rrf_scores.entry(key.clone()).or_insert(0.0) += contrib;
        }
    }

    let mut out = Vec::with_capacity(rrf_scores.len());
    for (key, score) in rrf_scores {
        let attached_fact = fact_by_mem.get(&key.id).cloned();
        match key.store_kind {
            StoreKind::Working => {
                if let Some(w) = working_by_id.get(&key.id) {
                    let (preview, truncated, full_length) = clip_preview(&w.content, preview_chars);
                    out.push(RecallHit {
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
                        fact_id: attached_fact,
                        created_at: w.created_at,
                    });
                }
            }
            StoreKind::Episodic => {
                if let Some(ep) = episodic_by_id.get(&key.id) {
                    let body = if ep.summary.is_empty() {
                        ep.content.as_str()
                    } else {
                        ep.summary.as_str()
                    };
                    let (preview, truncated, full_length) = clip_preview(body, preview_chars);
                    out.push(RecallHit {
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
                        fact_id: attached_fact,
                        created_at: ep.created_at,
                    });
                }
            }
            StoreKind::Fact => {}
        }
    }

    out.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.created_at.cmp(&a.created_at))
            .then_with(|| a.id.cmp(&b.id))
    });
    if opts.limit > 0 {
        out.truncate(opts.limit);
    }
    Ok(out)
}

fn rank_vector_voice(data: &BankRecallData, query_vec: Option<&[f32]>) -> Vec<MemKey> {
    let Some(qv) = query_vec else {
        return Vec::new();
    };
    let mut scored: Vec<(MemKey, f64)> = Vec::new();
    for w in &data.working {
        if let Some(dv) = data.embeddings.get(&(StoreKind::Working, w.id.clone())) {
            let s = cosine_similarity(qv, dv);
            if s >= 0.25 {
                scored.push((
                    MemKey {
                        store_kind: StoreKind::Working,
                        id: w.id.clone(),
                    },
                    s,
                ));
            }
        }
    }
    for ep in &data.episodic {
        if let Some(dv) = data.embeddings.get(&(StoreKind::Episodic, ep.id.clone())) {
            let s = cosine_similarity(qv, dv);
            if s >= 0.25 {
                scored.push((
                    MemKey {
                        store_kind: StoreKind::Episodic,
                        id: ep.id.clone(),
                    },
                    s,
                ));
            }
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.into_iter().map(|(k, _)| k).collect()
}

async fn rank_fact_voice(
    store: &NemoStore,
    cfg: &NemoConfig,
    bank: &str,
    query: &str,
    working_by_id: &HashMap<String, &crate::types::WorkingMemoryRow>,
    episodic_by_id: &HashMap<String, &crate::types::EpisodicMemoryRow>,
) -> (Vec<MemKey>, HashMap<String, String>) {
    let q_tokens = tokenize(query);
    if q_tokens.is_empty() {
        return (Vec::new(), HashMap::new());
    }

    let mut best_by_source: HashMap<MemKey, (f64, String)> = HashMap::new();

    let cfacts = store
        .list_consolidated_facts(bank)
        .await
        .unwrap_or_default();
    for cf in cfacts {
        let cov = lexical_coverage(query, &cf.content, &cfg.synonyms);
        // Normalize confidence by lexical coverage (OMP #2441 & #15512).
        if cov <= 0.0 {
            continue;
        }
        let score = cov
            * cf.confidence.clamp(0.1, 1.0)
            * (1.0 + 0.1 * (cf.support_count.max(1) - 1) as f64);
        let key = if working_by_id.contains_key(&cf.source_memory_id) {
            MemKey {
                store_kind: StoreKind::Working,
                id: cf.source_memory_id.clone(),
            }
        } else if episodic_by_id.contains_key(&cf.source_memory_id) {
            MemKey {
                store_kind: StoreKind::Episodic,
                id: cf.source_memory_id.clone(),
            }
        } else {
            continue;
        };
        let entry = best_by_source
            .entry(key)
            .or_insert_with(|| (0.0, cf.id.clone()));
        if score > entry.0 {
            *entry = (score, cf.id);
        }
    }

    let raw_facts = store.list_facts(bank).await.unwrap_or_default();
    for f in raw_facts {
        let cov = lexical_coverage(query, &f.content, &cfg.synonyms);
        if cov <= 0.0 {
            continue;
        }
        let score = cov * f.confidence.clamp(0.1, 1.0) * 0.9;
        let key = if working_by_id.contains_key(&f.source_memory_id) {
            MemKey {
                store_kind: StoreKind::Working,
                id: f.source_memory_id.clone(),
            }
        } else if episodic_by_id.contains_key(&f.source_memory_id) {
            MemKey {
                store_kind: StoreKind::Episodic,
                id: f.source_memory_id.clone(),
            }
        } else {
            continue;
        };
        let entry = best_by_source
            .entry(key)
            .or_insert_with(|| (0.0, f.id.clone()));
        if score > entry.0 {
            *entry = (score, f.id);
        }
    }

    let mut ranked: Vec<(MemKey, f64, String)> = best_by_source
        .into_iter()
        .map(|(k, (s, fid))| (k, s, fid))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut fact_by_mem = HashMap::new();
    let mut keys = Vec::with_capacity(ranked.len());
    for (k, _, fid) in ranked {
        fact_by_mem.insert(k.id.clone(), fid);
        keys.push(k);
    }
    (keys, fact_by_mem)
}

fn rank_temporal_voice(data: &BankRecallData, query: &str, now: i64) -> Vec<MemKey> {
    let lower = query.to_lowercase();
    let temporal_cue = lower.contains("today")
        || lower.contains("yesterday")
        || lower.contains("recent")
        || lower.contains("last ")
        || lower.contains("hôm nay")
        || lower.contains("hôm qua")
        || lower.contains("gần đây")
        || lower.contains("202");

    let mut scored: Vec<(MemKey, f64)> = Vec::new();
    for w in &data.working {
        let date_str = DateTime::<Utc>::from_timestamp_millis(w.created_at)
            .map(|dt| dt.format("%Y-%m-%d").to_string())
            .unwrap_or_default();
        let date_hit = !date_str.is_empty() && lower.contains(&date_str);
        if !temporal_cue && !date_hit {
            continue;
        }
        let s = recency_score(w.created_at, now) + if date_hit { 1.0 } else { 0.0 };
        scored.push((
            MemKey {
                store_kind: StoreKind::Working,
                id: w.id.clone(),
            },
            s,
        ));
    }
    for ep in &data.episodic {
        let date_str = DateTime::<Utc>::from_timestamp_millis(ep.created_at)
            .map(|dt| dt.format("%Y-%m-%d").to_string())
            .unwrap_or_default();
        let date_hit = !date_str.is_empty() && lower.contains(&date_str);
        if !temporal_cue && !date_hit {
            continue;
        }
        let s = recency_score(ep.created_at, now) + if date_hit { 1.0 } else { 0.0 };
        scored.push((
            MemKey {
                store_kind: StoreKind::Episodic,
                id: ep.id.clone(),
            },
            s,
        ));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.into_iter().map(|(k, _)| k).collect()
}
