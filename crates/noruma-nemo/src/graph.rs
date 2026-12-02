//! Episodic Graph (`nemo_gists` + `nemo_graph_edges`) with bounded BFS traversal
//! (<= 16 seeds, 1 batched SQL query per hop, <= 64 related memories returned).

use std::collections::{HashMap, HashSet};

use serde_json::json;
use uuid::Uuid;

use crate::embeddings::cosine_similarity;
use crate::lexical::{extract_entities, tokenize};
use crate::store::{NemoStore, now_ms};
use crate::types::{GistRow, GraphEdgeRow, StoreKind};

/// Hard BFS seed cap (matches OMP v18.4.4 fix for dense graphs).
pub const MAX_GRAPH_SEEDS: usize = 16;
/// Hard returned memory cap from graph traversal.
pub const MAX_GRAPH_RESULTS: usize = 64;
/// Maximum graph traversal hops.
pub const MAX_GRAPH_HOPS: usize = 2;

const SIMILARITY_EDGE_THRESHOLD: f64 = 0.55;
const MAX_SIMILARITY_NEIGHBORS: usize = 4;
const TEMPORAL_WINDOW_MS: i64 = 3_600_000; // 1 hour

/// Ingests a memory (working or episodic) into `EpisodicGraph`:
/// 1. Writes a `nemo_gists` row with participants, locations, time_scope, and summary.
/// 2. Creates `gist -> memory` (`ctx`) edge.
/// 3. Creates `entity -> memory` edges for extracted participants.
/// 4. Creates cross-memory `similarity`, `entity`, and `temporal` edges against recent gists/vectors.
#[allow(clippy::too_many_arguments)]
pub async fn ingest_memory(
    store: &NemoStore,
    bank: &str,
    memory_id: &str,
    store_kind: StoreKind,
    content: &str,
    participants: &[String],
    locations: &[String],
    time_scope: &str,
    embedding: Option<&[f32]>,
) -> Result<String, String> {
    let ts = now_ms();
    let gist_id = format!("gist_{}", Uuid::new_v4().simple());
    let summary: String = content.trim().chars().take(240).collect();

    let mut clean_parts: Vec<String> = participants
        .iter()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    if clean_parts.is_empty() {
        clean_parts = extract_entities(content);
    }

    let gist = GistRow {
        id: gist_id.clone(),
        bank: bank.to_owned(),
        memory_id: memory_id.to_owned(),
        store_kind,
        participants: clean_parts.clone(),
        locations: locations.to_vec(),
        time_scope: time_scope.to_owned(),
        summary,
        created_at: ts,
    };
    store.insert_gist(&gist).await?;

    let mut edges = Vec::new();
    // gist -> memory ctx edge
    edges.push(GraphEdgeRow {
        id: format!("edge_{}", Uuid::new_v4().simple()),
        bank: bank.to_owned(),
        src_id: gist_id.clone(),
        src_kind: "gist".to_owned(),
        dst_id: memory_id.to_owned(),
        dst_kind: store_kind.as_str().to_owned(),
        edge_type: "ctx".to_owned(),
        weight: 1.0,
        metadata: json!({}),
        created_at: ts,
    });

    // Participant / entity edges
    let part_lowers: HashSet<String> = clean_parts.iter().map(|p| p.to_lowercase()).collect();
    for p in &clean_parts {
        let ent_node = format!("ent:{}", p.to_lowercase());
        edges.push(GraphEdgeRow {
            id: format!("edge_{}", Uuid::new_v4().simple()),
            bank: bank.to_owned(),
            src_id: ent_node,
            src_kind: "entity".to_owned(),
            dst_id: memory_id.to_owned(),
            dst_kind: store_kind.as_str().to_owned(),
            edge_type: "entity".to_owned(),
            weight: 0.9,
            metadata: json!({ "label": p }),
            created_at: ts,
        });
    }

    // Cross-memory entity & temporal links against existing gists in this bank
    let existing_gists = store.list_gists(bank).await.unwrap_or_default();
    let mut linked_targets = HashSet::new();
    for other in existing_gists.iter().take(64) {
        if other.memory_id == memory_id {
            continue;
        }
        let shared_entities = other
            .participants
            .iter()
            .filter(|p| part_lowers.contains(&p.to_lowercase()))
            .count();
        if shared_entities > 0 && linked_targets.insert((other.memory_id.clone(), "entity")) {
            edges.push(GraphEdgeRow {
                id: format!("edge_{}", Uuid::new_v4().simple()),
                bank: bank.to_owned(),
                src_id: memory_id.to_owned(),
                src_kind: store_kind.as_str().to_owned(),
                dst_id: other.memory_id.clone(),
                dst_kind: other.store_kind.as_str().to_owned(),
                edge_type: "entity".to_owned(),
                weight: (0.6 + 0.1 * shared_entities as f64).min(1.0),
                metadata: json!({ "shared_entities": shared_entities }),
                created_at: ts,
            });
        }
        if (ts - other.created_at).abs() <= TEMPORAL_WINDOW_MS
            && linked_targets.insert((other.memory_id.clone(), "temporal"))
        {
            edges.push(GraphEdgeRow {
                id: format!("edge_{}", Uuid::new_v4().simple()),
                bank: bank.to_owned(),
                src_id: memory_id.to_owned(),
                src_kind: store_kind.as_str().to_owned(),
                dst_id: other.memory_id.clone(),
                dst_kind: other.store_kind.as_str().to_owned(),
                edge_type: "temporal".to_owned(),
                weight: 0.5,
                metadata: json!({}),
                created_at: ts,
            });
        }
    }

    // Cross-memory similarity edges when a dense embedding is available
    if let Some(vec) = embedding
        && let Ok(all_embs) = store.list_embeddings(bank).await
    {
        let mut sims: Vec<(String, StoreKind, f64)> = all_embs
            .into_iter()
            .filter(|e| e.memory_id != memory_id)
            .map(|e| {
                let s = cosine_similarity(vec, &e.vector);
                (e.memory_id, e.store_kind, s)
            })
            .filter(|(_, _, s)| *s >= SIMILARITY_EDGE_THRESHOLD)
            .collect();
        sims.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (other_id, other_kind, sim) in sims.into_iter().take(MAX_SIMILARITY_NEIGHBORS) {
            edges.push(GraphEdgeRow {
                id: format!("edge_{}", Uuid::new_v4().simple()),
                bank: bank.to_owned(),
                src_id: memory_id.to_owned(),
                src_kind: store_kind.as_str().to_owned(),
                dst_id: other_id,
                dst_kind: other_kind.as_str().to_owned(),
                edge_type: "similarity".to_owned(),
                weight: sim,
                metadata: json!({}),
                created_at: ts,
            });
        }
    }

    store.insert_graph_edges(&edges).await?;
    Ok(gist_id)
}

/// Finds gists matching query participants/entities (Unicode-aware multi-word matching).
pub async fn find_gists_by_participant(
    store: &NemoStore,
    bank: &str,
    query: &str,
) -> Result<Vec<GistRow>, String> {
    let query_lower = query.to_lowercase();
    let q_entities: HashSet<String> = extract_entities(query)
        .into_iter()
        .map(|e| e.to_lowercase())
        .collect();
    let q_tokens: HashSet<String> = tokenize(query).into_iter().collect();

    if q_entities.is_empty() && q_tokens.is_empty() {
        return Ok(Vec::new());
    }

    let gists = store.list_gists(bank).await?;
    let mut matched = Vec::new();
    for g in gists {
        let hit = g.participants.iter().any(|p| {
            let pl = p.to_lowercase();
            if q_entities.contains(&pl) || (pl.chars().count() >= 3 && query_lower.contains(&pl)) {
                return true;
            }
            let p_toks = tokenize(&pl);
            !p_toks.is_empty() && p_toks.iter().all(|pt| q_tokens.contains(pt))
        });
        if hit {
            matched.push(g);
        }
    }
    Ok(matched)
}

/// Runs bounded BFS over `EpisodicGraph` (<= 16 seeds, 1 batched edge query per hop, <= 64
/// memories returned), returning `(memory_id, graph_score)` sorted descending.
pub async fn find_related_memories(
    store: &NemoStore,
    bank: &str,
    query: &str,
    seed_memory_ids: &[String],
) -> Result<Vec<(String, f64)>, String> {
    let matched_gists = find_gists_by_participant(store, bank, query).await?;

    let mut seeds: Vec<String> = Vec::new();
    let mut seen_nodes: HashSet<String> = HashSet::new();
    let mut scores: HashMap<String, f64> = HashMap::new();

    for g in &matched_gists {
        if seeds.len() >= MAX_GRAPH_SEEDS {
            break;
        }
        if seen_nodes.insert(g.id.clone()) {
            seeds.push(g.id.clone());
        }
        let entry = scores.entry(g.memory_id.clone()).or_insert(0.0);
        *entry = (*entry).max(1.0);
    }

    for ent in extract_entities(query) {
        if seeds.len() >= MAX_GRAPH_SEEDS {
            break;
        }
        let node = format!("ent:{}", ent.to_lowercase());
        if seen_nodes.insert(node.clone()) {
            seeds.push(node);
        }
    }

    for mid in seed_memory_ids {
        if seeds.len() >= MAX_GRAPH_SEEDS {
            break;
        }
        if seen_nodes.insert(mid.clone()) {
            seeds.push(mid.clone());
        }
    }

    if seeds.is_empty() {
        return Ok(Vec::new());
    }

    let mut frontier = seeds;
    let mut decay = 0.85f64;

    for _hop in 0..MAX_GRAPH_HOPS {
        if frontier.is_empty() || scores.len() >= MAX_GRAPH_RESULTS {
            break;
        }
        // Exactly ONE batched edge query per BFS hop.
        let edges = store.fetch_edges_for_nodes(bank, &frontier).await?;
        let frontier_set: HashSet<&str> = frontier.iter().map(String::as_str).collect();
        let mut next_frontier = Vec::new();

        for edge in edges {
            let (neighbor_id, neighbor_kind) = if frontier_set.contains(edge.src_id.as_str()) {
                (&edge.dst_id, &edge.dst_kind)
            } else {
                (&edge.src_id, &edge.src_kind)
            };

            let w = (edge.weight * decay).max(0.05);
            if neighbor_kind == "working" || neighbor_kind == "episodic" {
                let entry = scores.entry(neighbor_id.clone()).or_insert(0.0);
                if w > *entry {
                    *entry = w;
                }
            }
            if seen_nodes.insert(neighbor_id.clone()) && next_frontier.len() < MAX_GRAPH_SEEDS {
                next_frontier.push(neighbor_id.clone());
            }
        }
        frontier = next_frontier;
        decay *= 0.65;
    }

    let mut ranked: Vec<(String, f64)> = scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(MAX_GRAPH_RESULTS);
    Ok(ranked)
}
