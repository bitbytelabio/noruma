//! Polyphonic Recall: 5-voice Reciprocal Rank Fusion (RRF, `k = 60`) combining:
//! 1. `hybrid` voice (veracity & degradation tier weighted)
//! 2. `vector` voice (pure dense cosine similarity)
//! 3. `graph` voice (bounded BFS over `EpisodicGraph`)
//! 4. `fact` voice (`nemo_consolidated_facts` + `nemo_facts`, normalized by lexical coverage and
//!    mapped back to source memory IDs while preserving `fact_id`)
//! 5. `temporal` voice (timestamp recency & temporal literal matching).

use std::collections::HashMap;
use std::sync::LazyLock;

use chrono::{DateTime, Utc};
use regex::Regex;

use crate::config::NemoConfig;
use crate::embeddings::cosine_similarity;
use crate::graph::find_related_memories;
use crate::lexical::{lexical_coverage, tokenize};
use crate::recall::{
    BankRecallData, clip_preview, load_bank_recall_data, rank_standard_hybrid, recency_score,
};
use crate::store::{NemoStore, now_ms};
use crate::types::{RecallHit, RecallOptions, StoreKind, Veracity};

const RRF_K: f64 = 60.0;
const TEMPORAL_VOICE_CAP: usize = 32;

static YEAR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:19|20)\d{2}\b").expect("valid year regex"));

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

    // Index eligible (non-contradicted) loaded rows so no voice can resurrect `Veracity::False`.
    let mut working_by_id = HashMap::with_capacity(data.working.len());
    for w in &data.working {
        if w.veracity != Veracity::False {
            working_by_id.insert(w.id.clone(), w);
        }
    }
    let mut episodic_by_id = HashMap::with_capacity(data.episodic.len());
    for e in &data.episodic {
        if e.veracity != Veracity::False {
            episodic_by_id.insert(e.id.clone(), e);
        }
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
        if w.veracity == Veracity::False {
            continue;
        }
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
        if ep.veracity == Veracity::False {
            continue;
        }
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
        || YEAR_RE.is_match(&lower);

    let mut scored: Vec<(MemKey, f64)> = Vec::new();
    for w in &data.working {
        if w.veracity == Veracity::False {
            continue;
        }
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
        if ep.veracity == Veracity::False {
            continue;
        }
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
    scored.truncate(TEMPORAL_VOICE_CAP);
    scored.into_iter().map(|(k, _)| k).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{ep, mem_cfg, mem_nemo, wm};
    use crate::types::{ExtractedBundle, FactRow, RememberOptions};
    use noruma_llm::context::Ctx;

    const NOW: i64 = 1_700_000_000_000;
    const DAY_MS: i64 = 24 * 3_600_000;

    fn data(
        working: Vec<crate::types::WorkingMemoryRow>,
        episodic: Vec<crate::types::EpisodicMemoryRow>,
    ) -> BankRecallData {
        BankRecallData {
            working,
            episodic,
            embeddings: HashMap::new(),
            fts_working: HashMap::new(),
            fts_episodic: HashMap::new(),
        }
    }

    fn ids(keys: &[MemKey]) -> Vec<&str> {
        keys.iter().map(|k| k.id.as_str()).collect()
    }

    #[test]
    fn vector_voice_threshold_and_order() {
        let mut d = data(
            vec![
                wm("w1", "b", "x", NOW),
                wm("w2", "b", "y", NOW),
                wm("w3", "b", "z", NOW),
            ],
            vec![ep("e1", "b", "x", 1, NOW)],
        );
        d.embeddings
            .insert((StoreKind::Working, "w1".into()), vec![1.0, 0.0]);
        // cos = 1/sqrt(1+24) = 0.2 (dropped)
        d.embeddings
            .insert((StoreKind::Working, "w2".into()), vec![1.0, 24f32.sqrt()]);
        // cos = 0.5 (kept)
        d.embeddings
            .insert((StoreKind::Episodic, "e1".into()), vec![1.0, 3f32.sqrt()]);
        assert!(rank_vector_voice(&d, None).is_empty());
        let ranked = rank_vector_voice(&d, Some(&[1.0, 0.0]));
        assert_eq!(ids(&ranked), ["w1", "e1"]);
        assert_eq!(ranked[1].store_kind, StoreKind::Episodic);
    }

    #[test]
    fn temporal_voice_cues() {
        let d = data(
            vec![wm("w1", "b", "x", NOW)],
            vec![ep("e1", "b", "y", 1, NOW)],
        );
        assert!(rank_temporal_voice(&d, "redis cache", NOW).is_empty());
        assert!(rank_temporal_voice(&d, "what did we do lastweek", NOW).is_empty());
        for q in [
            "today",
            "what happened last week",
            "hôm qua",
            "Recent changes",
        ] {
            assert_eq!(rank_temporal_voice(&d, q, NOW).len(), 2, "{q}");
        }
    }

    #[test]
    fn temporal_date_literal_boost() {
        let now = NOW + 7 * DAY_MS;
        let d = data(
            vec![wm("fresh", "b", "x", now), wm("old", "b", "y", NOW)],
            vec![],
        );
        // `NOW` is 2023-11-14 UTC: date hit adds +1.0 to recency 0.5.
        let ranked = rank_temporal_voice(&d, "what happened on 2023-11-14", now);
        assert_eq!(ranked[0].id, "old");
    }

    async fn two_memories(nemo: &crate::nemo::Nemo, ctx: &Ctx) -> (String, String) {
        let mut ids = Vec::new();
        for (content, importance) in [("redis cache one", 0.9), ("redis cache two", 0.1)] {
            ids.push(
                nemo.remember(
                    ctx,
                    content,
                    RememberOptions {
                        importance,
                        extract_facts: false,
                        created_at_ms: Some(NOW),
                        ..RememberOptions::default()
                    },
                )
                .await
                .expect("remember"),
            );
        }
        (ids.remove(0), ids.remove(0))
    }

    fn opts(limit: usize, include_facts: bool) -> RecallOptions {
        RecallOptions {
            limit,
            include_facts,
            now_ms: Some(NOW),
            ..RecallOptions::default()
        }
    }

    #[tokio::test]
    async fn rrf_score_values() {
        let ctx = Ctx::background();
        let cfg = mem_cfg();
        let nemo = mem_nemo(cfg.clone()).await;
        let (w1, w2) = two_memories(&nemo, &ctx).await;
        let store = nemo.beam().store();

        let hits = run_polyphonic_recall(store, &cfg, "default", "redis", None, &opts(8, false))
            .await
            .expect("recall");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, w1);
        assert_eq!(hits[1].id, w2);
        assert!((hits[0].score - 1.25 / 61.0).abs() < 1e-9);
        assert!((hits[1].score - 1.25 / 62.0).abs() < 1e-9);
        assert!(hits.iter().all(|h| h.fact_id.is_none()));

        let one = run_polyphonic_recall(store, &cfg, "default", "redis", None, &opts(1, false))
            .await
            .expect("recall");
        assert_eq!(one.len(), 1);
    }

    #[tokio::test]
    async fn rrf_fact_voice_attaches_fact_id() {
        let ctx = Ctx::background();
        let cfg = mem_cfg();
        let nemo = mem_nemo(cfg.clone()).await;
        let (w1, w2) = two_memories(&nemo, &ctx).await;
        let store = nemo.beam().store();
        let fact = |id: &str, src: &str| FactRow {
            id: id.to_owned(),
            bank: "default".to_owned(),
            source_memory_id: src.to_owned(),
            content: "redis is fast".to_owned(),
            category: "fact".to_owned(),
            confidence: 0.9,
            created_at: NOW,
            ..FactRow::default()
        };
        store
            .insert_extracted_bundle(
                "default",
                &ExtractedBundle {
                    facts: vec![fact("fact_1", &w1), fact("fact_ghost", "wm_ghost")],
                    ..ExtractedBundle::default()
                },
            )
            .await
            .expect("insert facts");

        let hits = run_polyphonic_recall(store, &cfg, "default", "redis", None, &opts(8, true))
            .await
            .expect("recall");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, w1);
        assert_eq!(hits[0].fact_id.as_deref(), Some("fact_1"));
        assert!((hits[0].score - (1.25 / 61.0 + 1.0 / 61.0)).abs() < 1e-9);
        assert_eq!(hits[1].id, w2);
        assert_eq!(hits[1].fact_id, None);
    }

    #[tokio::test]
    async fn polyphonic_excludes_false_veracity_and_tightens_temporal_cue() {
        let cfg = mem_cfg();
        let nemo = mem_nemo(cfg.clone()).await;
        let store = nemo.beam().store();

        let mut false_row = wm("wm_false", "default", "redis cache false", NOW);
        false_row.veracity = Veracity::False;
        store.insert_working(&false_row).await.unwrap();
        let true_row = wm("wm_true", "default", "redis cache true", NOW);
        store.insert_working(&true_row).await.unwrap();

        let hits = run_polyphonic_recall(
            store,
            &cfg,
            "default",
            "recent redis cache",
            None,
            &opts(8, true),
        )
        .await
        .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "wm_true");

        // Substring "202" in non-year contexts must not trigger temporal voice, while 4-digit year does.
        let many: Vec<_> = (0..50)
            .map(|i| wm(&format!("w{i}"), "b", "x", NOW - i * 1_000))
            .collect();
        let d = data(many, vec![]);
        assert!(rank_temporal_voice(&d, "HTTP 202 accepted on port 20200", NOW).is_empty());
        let year_hits = rank_temporal_voice(&d, "migrated in 2024", NOW);
        assert_eq!(year_hits.len(), TEMPORAL_VOICE_CAP);
    }
}
