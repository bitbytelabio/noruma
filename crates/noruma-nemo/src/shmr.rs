//! SHMR (Semantic Harmony Memory Reconciliation) clustering and belief harmonization.
//!
//! Reuses precomputed dense embeddings from `nemo_memory_embeddings` or batch-embeds via the active
//! [`Embedder`], falling back deterministically to [`HashedBowEmbedder`] (matching OMP v15.11.4).

use std::collections::HashMap;
use std::sync::Arc;

use noruma_llm::context::Ctx;
use uuid::Uuid;

use crate::embeddings::{EmbedInputKind, Embedder, HashedBowEmbedder, cosine_similarity};
use crate::types::{ConsolidatedFactRow, FactRow, WorkingMemoryRow};

const CLUSTER_SIMILARITY_THRESHOLD: f64 = 0.45;

/// Resolves embeddings for candidate items: reuses precomputed vectors when present, batch-embeds
/// remaining texts via `embedder`, and falls back deterministically to `HashedBowEmbedder`.
pub async fn resolve_vectors(
    ctx: &Ctx,
    embedder: Option<&Arc<dyn Embedder>>,
    precomputed: &HashMap<String, Vec<f32>>,
    items: &[(String, String)],
) -> Vec<Vec<f32>> {
    let mut out: Vec<Option<Vec<f32>>> = vec![None; items.len()];
    let mut missing_idx = Vec::new();
    let mut missing_texts = Vec::new();

    for (i, (id, text)) in items.iter().enumerate() {
        if let Some(v) = precomputed.get(id)
            && !v.is_empty()
        {
            out[i] = Some(v.clone());
        } else {
            missing_idx.push(i);
            missing_texts.push(text.clone());
        }
    }

    if !missing_texts.is_empty() {
        let computed = if let Some(emb) = embedder {
            emb.embed_batch(ctx, &missing_texts, EmbedInputKind::Passage)
                .await
                .ok()
                .filter(|v| v.len() == missing_texts.len())
        } else {
            None
        };
        match computed {
            Some(vecs) => {
                for (slot, v) in missing_idx.into_iter().zip(vecs) {
                    out[slot] = Some(v);
                }
            }
            None => {
                for (slot, text) in missing_idx.into_iter().zip(missing_texts) {
                    out[slot] = Some(HashedBowEmbedder::embed_text(&text));
                }
            }
        }
    }

    out.into_iter()
        .enumerate()
        .map(|(i, v)| v.unwrap_or_else(|| HashedBowEmbedder::embed_text(&items[i].1)))
        .collect()
}

/// Clusters working-memory rows greedily by cosine similarity against cluster centroids.
pub async fn cluster_working_memories(
    ctx: &Ctx,
    embedder: Option<&Arc<dyn Embedder>>,
    precomputed: &HashMap<String, Vec<f32>>,
    rows: &[WorkingMemoryRow],
) -> Vec<Vec<usize>> {
    if rows.is_empty() {
        return Vec::new();
    }
    let items: Vec<(String, String)> = rows
        .iter()
        .map(|r| (r.id.clone(), r.content.clone()))
        .collect();
    let vecs = resolve_vectors(ctx, embedder, precomputed, &items).await;

    let mut clusters: Vec<Vec<usize>> = Vec::new();
    let mut centroids: Vec<Vec<f32>> = Vec::new();

    for (idx, vec) in vecs.into_iter().enumerate() {
        let mut best: Option<(usize, f64)> = None;
        for (ci, cent) in centroids.iter().enumerate() {
            let sim = cosine_similarity(&vec, cent);
            if sim >= CLUSTER_SIMILARITY_THRESHOLD && best.is_none_or(|(_, b)| sim > b) {
                best = Some((ci, sim));
            }
        }
        if let Some((ci, _)) = best {
            clusters[ci].push(idx);
            let n = clusters[ci].len() as f32;
            let len = centroids[ci].len().max(vec.len());
            centroids[ci].resize(len, 0.0);
            for (d, val) in centroids[ci].iter_mut().enumerate() {
                let nv = vec.get(d).copied().unwrap_or(0.0);
                *val = (*val * (n - 1.0) + nv) / n;
            }
        } else {
            clusters.push(vec![idx]);
            centroids.push(vec);
        }
    }

    clusters
}

/// Computes average pairwise cosine harmony score in `[0.0, 1.0]` for a group of vectors.
pub fn compute_harmony_score(vectors: &[Vec<f32>]) -> f64 {
    if vectors.len() <= 1 {
        return 1.0;
    }
    let mut sum = 0.0;
    let mut pairs = 0usize;
    for i in 0..vectors.len() {
        for j in (i + 1)..vectors.len() {
            sum += cosine_similarity(&vectors[i], &vectors[j]).max(0.0);
            pairs += 1;
        }
    }
    if pairs == 0 {
        1.0
    } else {
        (sum / pairs as f64).clamp(0.0, 1.0)
    }
}

/// Harmonizes raw extracted facts into deduplicated `ConsolidatedFactRow`s, boosting confidence
/// and `support_count` when semantically aligned facts corroborate each other.
pub async fn harmonize_facts(
    ctx: &Ctx,
    embedder: Option<&Arc<dyn Embedder>>,
    bank: &str,
    facts: &[FactRow],
    now_ms: i64,
) -> Vec<ConsolidatedFactRow> {
    if facts.is_empty() {
        return Vec::new();
    }
    let items: Vec<(String, String)> = facts
        .iter()
        .map(|f| (f.id.clone(), f.content.clone()))
        .collect();
    let vecs = resolve_vectors(ctx, embedder, &HashMap::new(), &items).await;

    let mut groups: Vec<(Vec<usize>, Vec<f32>)> = Vec::new();
    for (idx, vec) in vecs.into_iter().enumerate() {
        let mut matched = None;
        for (gi, (_, rep)) in groups.iter().enumerate() {
            if cosine_similarity(&vec, rep) >= 0.78 {
                matched = Some(gi);
                break;
            }
        }
        if let Some(gi) = matched {
            groups[gi].0.push(idx);
        } else {
            groups.push((vec![idx], vec));
        }
    }

    let mut out = Vec::with_capacity(groups.len());
    for (member_indices, _) in groups {
        let rep = &facts[member_indices[0]];
        let support = i64::try_from(member_indices.len()).unwrap_or(1);
        let avg_conf: f64 = member_indices
            .iter()
            .map(|&i| facts[i].confidence)
            .sum::<f64>()
            / member_indices.len() as f64;
        let boosted_conf = (avg_conf + 0.05 * (support - 1) as f64).min(1.0);
        out.push(ConsolidatedFactRow {
            id: format!("cfact_{}", Uuid::new_v4().simple()),
            bank: bank.to_owned(),
            source_memory_id: rep.source_memory_id.clone(),
            subject: rep.subject.clone(),
            predicate: rep.predicate.clone(),
            object: rep.object.clone(),
            content: rep.content.clone(),
            confidence: boosted_conf,
            support_count: support,
            updated_at: now_ms,
        });
    }
    out
}
