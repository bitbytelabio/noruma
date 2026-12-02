//! Consolidation (`sleep` / `consolidate_to_episodic`): promotes aged working memories into
//! tiered episodic memories, harmonizes facts via SHMR, populates `EpisodicGraph` unconditionally,
//! and trims expired working-memory rows (preserving `imported` rows).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use noruma_llm::context::Ctx;
use serde_json::json;
use uuid::Uuid;

use crate::config::NemoConfig;
use crate::embeddings::{EmbedInputKind, Embedder};
use crate::extraction::{LlmClient, extract_structured};
use crate::graph;
use crate::shmr::{cluster_working_memories, harmonize_facts};
use crate::store::{NemoStore, now_ms};
use crate::types::{
    EmbeddingRow, EpisodicMemoryRow, SleepReport, StoreKind, Veracity, WorkingMemoryRow,
};

const DEFAULT_CONSOLIDATION_PROMPT: &str = r#"Consolidate the following {memory_count} working memories from source "{source}" into one concise, faithful episodic summary preserving concrete decisions, symbols, paths, preferences, and constraints.

Memories:
{memories}

Concise episodic memory:"#;

const MS_PER_HOUR: i64 = 3_600_000;
const TIER2_AGE_MS: i64 = 7 * 24 * MS_PER_HOUR;
const TIER3_AGE_MS: i64 = 30 * 24 * MS_PER_HOUR;

/// Runs consolidation (`sleep`) on a single bank.
///
/// Unless `force == true`, respects OMP's age gate: only unconsolidated working memories older
/// than `floor(working_memory_ttl_hours / 2)` hours are promoted.
#[allow(clippy::too_many_arguments)]
pub async fn consolidate_bank(
    ctx: &Ctx,
    store: &NemoStore,
    cfg: &NemoConfig,
    llm: &LlmClient,
    embedder: Option<&Arc<dyn Embedder>>,
    bank: &str,
    force: bool,
    reference_now_ms: Option<i64>,
) -> Result<SleepReport, String> {
    let now = reference_now_ms.unwrap_or_else(now_ms);
    let age_gate_hours = (cfg.working_memory_ttl_hours / 2).max(1);
    let cutoff = (!force)
        .then_some(now.saturating_sub(i64::try_from(age_gate_hours).unwrap_or(12) * MS_PER_HOUR));

    let candidates = store.list_unconsolidated_working(bank, cutoff).await?;
    let mut report = SleepReport {
        bank: bank.to_owned(),
        ..SleepReport::default()
    };

    if !candidates.is_empty() {
        let existing_embs = store.list_embeddings(bank).await.unwrap_or_default();
        let precomputed: HashMap<String, Vec<f32>> = existing_embs
            .into_iter()
            .filter(|e| e.store_kind == StoreKind::Working)
            .map(|e| (e.memory_id, e.vector))
            .collect();

        let clusters = cluster_working_memories(ctx, embedder, &precomputed, &candidates).await;
        let mut promoted_ids = Vec::new();

        for cluster in clusters {
            let group: Vec<&WorkingMemoryRow> = cluster.iter().map(|&i| &candidates[i]).collect();
            let ep_id = format!("ep_{}", Uuid::new_v4().simple());
            let source_ids: Vec<String> = group.iter().map(|r| r.id.clone()).collect();
            let source_label = group
                .first()
                .map_or("consolidation", |r| r.source.as_str())
                .to_owned();
            let channel = group
                .first()
                .map_or("default", |r| r.channel.as_str())
                .to_owned();
            let max_imp = group.iter().map(|r| r.importance).fold(0.5f64, f64::max);
            let veracity = pick_cluster_veracity(&group);

            let combined = group
                .iter()
                .map(|r| format!("- {}", r.content.trim()))
                .collect::<Vec<_>>()
                .join("\n");
            let summary = summarize_cluster(
                ctx,
                llm,
                cfg.consolidation_prompt.as_deref(),
                &combined,
                &source_label,
                group.len(),
            )
            .await;

            let ep = EpisodicMemoryRow {
                id: ep_id.clone(),
                bank: bank.to_owned(),
                content: combined.clone(),
                summary: summary.clone(),
                source: source_label,
                channel,
                tier: 1,
                importance: max_imp,
                veracity,
                source_ids: source_ids.clone(),
                metadata: json!({ "cluster_size": group.len() }),
                created_at: now,
                updated_at: now,
                valid_until: None,
                superseded_by: None,
            };
            store.insert_episodic(&ep).await?;
            report.created_episodic += 1;

            // Embed newly created episodic memory (when embedder is configured).
            let mut ep_vec: Option<Vec<f32>> = None;
            if let Some(emb) = embedder
                && let Ok(mut vecs) = emb
                    .embed_batch(ctx, std::slice::from_ref(&summary), EmbedInputKind::Passage)
                    .await
                && let Some(v) = vecs.pop()
            {
                let dims = i32::try_from(v.len()).unwrap_or(0);
                let _ = store
                    .upsert_embedding(&EmbeddingRow {
                        bank: bank.to_owned(),
                        memory_id: ep_id.clone(),
                        store_kind: StoreKind::Episodic,
                        model: emb.model_name().to_owned(),
                        dims,
                        vector: v.clone(),
                        updated_at: now,
                    })
                    .await;
                ep_vec = Some(v);
            }

            // Extract facts & unconditionally populate EpisodicGraph (fixes OMP #2435).
            let bundle = extract_structured(
                ctx,
                llm,
                cfg.extraction_prompt.as_deref(),
                bank,
                &ep_id,
                &summary,
                now,
            )
            .await;
            let _ = store.insert_extracted_bundle(bank, &bundle).await;
            if graph::ingest_memory(
                store,
                bank,
                &ep_id,
                StoreKind::Episodic,
                &summary,
                &bundle.entities,
                &bundle.locations,
                &bundle.time_scope,
                ep_vec.as_deref(),
            )
            .await
            .is_ok()
            {
                report.graph_ingested += 1;
            }

            promoted_ids.extend(source_ids);
        }

        store
            .mark_working_consolidated(bank, &promoted_ids, now)
            .await?;
        report.promoted_working = promoted_ids.len();
    }

    // Harmonize bank facts into `nemo_consolidated_facts` via SHMR.
    let all_facts = store.list_facts(bank).await.unwrap_or_default();
    let existing_cfacts = store
        .list_consolidated_facts(bank)
        .await
        .unwrap_or_default();
    let existing_keys: HashSet<String> = existing_cfacts
        .iter()
        .map(|c| c.content.to_lowercase())
        .collect();
    let fresh_facts: Vec<_> = all_facts
        .into_iter()
        .filter(|f| !existing_keys.contains(&f.content.to_lowercase()))
        .collect();
    if !fresh_facts.is_empty() {
        let harmonized = harmonize_facts(ctx, embedder, bank, &fresh_facts, now).await;
        for cf in &harmonized {
            let _ = store.upsert_consolidated_fact(cf).await;
        }
        report.consolidated_facts = harmonized.len();
    }

    // Age existing episodic tiers (tier 1 -> 2 after 7d, tier 2 -> 3 after 30d).
    report.aged_episodic = store
        .age_episodic_tiers(
            bank,
            now.saturating_sub(TIER2_AGE_MS),
            now.saturating_sub(TIER3_AGE_MS),
        )
        .await?;

    // TTL trim of consolidated working rows older than working_memory_ttl_hours (skips `imported`).
    let ttl_cutoff =
        now.saturating_sub(i64::try_from(cfg.working_memory_ttl_hours).unwrap_or(24) * MS_PER_HOUR);
    report.trimmed_working = store.trim_expired_working(bank, ttl_cutoff).await?;

    Ok(report)
}

async fn summarize_cluster(
    ctx: &Ctx,
    llm: &LlmClient,
    custom_prompt: Option<&str>,
    combined: &str,
    source: &str,
    memory_count: usize,
) -> String {
    if llm.is_available() {
        let tmpl = custom_prompt.unwrap_or(DEFAULT_CONSOLIDATION_PROMPT);
        let prompt = tmpl
            .replace("{memories}", combined)
            .replace("{source}", source)
            .replace("{memory_count}", &memory_count.to_string());
        if let Ok(reply) = llm.complete(ctx, prompt, 512, 0.2).await {
            let trimmed = reply.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
    }
    // Deterministic fallback summary.
    let single_line: String = combined
        .lines()
        .map(|l| l.trim_start_matches("- ").trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" | ");
    single_line.chars().take(600).collect()
}

fn pick_cluster_veracity(group: &[&WorkingMemoryRow]) -> Veracity {
    if group.iter().any(|r| r.veracity == Veracity::Stated) {
        Veracity::Stated
    } else if group.iter().any(|r| r.veracity == Veracity::True) {
        Veracity::True
    } else if group.iter().any(|r| r.veracity == Veracity::Imported) {
        Veracity::Imported
    } else if group.iter().any(|r| r.veracity == Veracity::Tool) {
        Veracity::Tool
    } else {
        Veracity::Inferred
    }
}
