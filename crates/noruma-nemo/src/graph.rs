//! Episodic Graph (`nemo_gists` + `nemo_graph_edges`) with bounded BFS traversal
//! (<= 16 seeds, 1 batched SQL query per hop, <= 64 related memories returned).

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::json;
use uuid::Uuid;

use crate::embeddings::cosine_similarity;
use crate::error::Result;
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
) -> Result<String> {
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
    let part_lowers: FxHashSet<String> = clean_parts.iter().map(|p| p.to_lowercase()).collect();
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
    let mut linked_targets = FxHashSet::default();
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
) -> Result<Vec<GistRow>> {
    let query_lower = query.to_lowercase();
    let q_entities: FxHashSet<String> = extract_entities(query)
        .into_iter()
        .map(|e| e.to_lowercase())
        .collect();
    let q_tokens: FxHashSet<String> = tokenize(query).into_iter().collect();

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
) -> Result<Vec<(String, f64)>> {
    let matched_gists = find_gists_by_participant(store, bank, query).await?;

    let mut seeds: Vec<String> = Vec::new();
    let mut seen_nodes: FxHashSet<String> = FxHashSet::default();
    let mut scores: FxHashMap<String, f64> = FxHashMap::default();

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
        let frontier_set: FxHashSet<&str> = frontier.iter().map(String::as_str).collect();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::mem_store;
    use crate::types::EmbeddingRow;

    async fn edges_of(store: &NemoStore, bank: &str, node: &str) -> Vec<GraphEdgeRow> {
        store
            .fetch_edges_for_nodes(bank, &[node.to_owned()])
            .await
            .expect("fetch edges")
    }

    fn edge(src: &str, src_kind: &str, dst: &str, dst_kind: &str, weight: f64) -> GraphEdgeRow {
        GraphEdgeRow {
            id: format!("edge_{src}_{dst}"),
            bank: "b".into(),
            src_id: src.into(),
            src_kind: src_kind.into(),
            dst_id: dst.into(),
            dst_kind: dst_kind.into(),
            edge_type: "entity".into(),
            weight,
            metadata: json!({}),
            created_at: 0,
        }
    }

    fn gist(id: &str, bank: &str, memory_id: &str, participants: &[&str]) -> GistRow {
        GistRow {
            id: id.into(),
            bank: bank.into(),
            memory_id: memory_id.into(),
            participants: participants.iter().map(|p| (*p).to_owned()).collect(),
            ..GistRow::default()
        }
    }

    async fn ingest(store: &NemoStore, id: &str, content: &str, parts: &[&str]) -> String {
        let parts: Vec<String> = parts.iter().map(|p| (*p).to_owned()).collect();
        ingest_memory(
            store,
            "b",
            id,
            StoreKind::Working,
            content,
            &parts,
            &[],
            "",
            None,
        )
        .await
        .expect("ingest")
    }

    #[tokio::test]
    async fn ingest_participants_cleaned_or_extracted() {
        let store = mem_store().await;
        let gist_id = ingest(&store, "m1", "some note", &[" ", "Bob "]).await;
        let gists = store.list_gists("b").await.unwrap();
        assert_eq!(gists.len(), 1);
        assert_eq!(gists[0].id, gist_id);
        assert_eq!(gists[0].participants, vec!["Bob".to_owned()]);

        let edges = edges_of(&store, "b", "m1").await;
        assert_eq!(edges.len(), 2);
        let ctx_edge = edges
            .iter()
            .find(|e| e.edge_type == "ctx")
            .expect("ctx edge");
        assert_eq!(ctx_edge.src_id, gist_id);
        assert_eq!(ctx_edge.src_kind, "gist");
        assert_eq!(ctx_edge.dst_kind, "working");
        assert!((ctx_edge.weight - 1.0).abs() < 1e-9);
        let ent = edges
            .iter()
            .find(|e| e.edge_type == "entity")
            .expect("entity edge");
        assert_eq!(ent.src_id, "ent:bob");
        assert!((ent.weight - 0.9).abs() < 1e-9);

        let other = mem_store().await;
        let long = format!("Alice met Carol {}", "y".repeat(300));
        ingest(&other, "m2", &long, &[]).await;
        let g = &other.list_gists("b").await.unwrap()[0];
        assert_eq!(g.participants, vec!["Alice".to_owned(), "Carol".to_owned()]);
        assert_eq!(g.summary.chars().count(), 240);
    }

    #[tokio::test]
    async fn ingest_cross_links() {
        let store = mem_store().await;
        ingest(&store, "m_a", "first", &["Bob", "Eve"]).await;
        ingest(&store, "m_b", "second", &["bob", "eve", "Zed"]).await;
        let edges = edges_of(&store, "b", "m_b").await;
        let cross: Vec<&GraphEdgeRow> = edges
            .iter()
            .filter(|e| e.src_id == "m_b" && e.dst_id == "m_a")
            .collect();
        let ent = cross
            .iter()
            .find(|e| e.edge_type == "entity")
            .expect("entity link");
        assert!((ent.weight - 0.8).abs() < 1e-9, "{}", ent.weight);
        assert_eq!(ent.metadata["shared_entities"], 2);
        let temporal = cross
            .iter()
            .find(|e| e.edge_type == "temporal")
            .expect("temporal link");
        assert!((temporal.weight - 0.5).abs() < 1e-9);

        ingest(&store, "m_a", "first again", &["Bob"]).await;
        let self_edges = edges_of(&store, "b", "m_a")
            .await
            .into_iter()
            .filter(|e| e.src_id == "m_a" && e.dst_id == "m_a")
            .count();
        assert_eq!(self_edges, 0);
    }

    #[tokio::test]
    async fn ingest_similarity_edges() {
        let store = mem_store().await;
        let tails = [0.1f32, 0.3, 0.5, 0.7, 0.9, 2.0];
        for (i, t) in tails.iter().enumerate() {
            store
                .upsert_embedding(&EmbeddingRow {
                    bank: "b".into(),
                    memory_id: format!("e{i}"),
                    store_kind: StoreKind::Working,
                    model: "m".into(),
                    dims: 2,
                    vector: vec![1.0, *t],
                    updated_at: 0,
                })
                .await
                .unwrap();
        }
        let q = [1.0f32, 0.0];
        ingest_memory(
            &store,
            "b",
            "new",
            StoreKind::Working,
            "lowercase text",
            &[],
            &[],
            "",
            Some(&q),
        )
        .await
        .unwrap();
        let mut sims: Vec<GraphEdgeRow> = edges_of(&store, "b", "new")
            .await
            .into_iter()
            .filter(|e| e.edge_type == "similarity")
            .collect();
        sims.sort_by(|a, b| b.weight.total_cmp(&a.weight));
        let got: Vec<&str> = sims.iter().map(|e| e.dst_id.as_str()).collect();
        assert_eq!(got, ["e0", "e1", "e2", "e3"]);
        for e in &sims {
            let i: usize = e.dst_id[1..].parse().unwrap();
            let want = cosine_similarity(&q, &[1.0, tails[i]]);
            assert!((e.weight - want).abs() < 1e-9);
            assert!(e.weight >= SIMILARITY_EDGE_THRESHOLD);
        }
    }

    #[tokio::test]
    async fn find_gists_stopword_query_empty() {
        let store = mem_store().await;
        store
            .insert_gist(&gist("g1", "b", "m1", &["the"]))
            .await
            .unwrap();
        assert!(
            find_gists_by_participant(&store, "b", "the of")
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn find_gists_matching_modes() {
        let store = mem_store().await;
        store
            .insert_gist(&gist("g_hn", "b", "m1", &["Hà Nội"]))
            .await
            .unwrap();
        store
            .insert_gist(&gist("g_ai", "b", "m2", &["AI"]))
            .await
            .unwrap();
        store
            .insert_gist(&gist("g_ng", "b", "m3", &["Nguyễn Văn A"]))
            .await
            .unwrap();
        store
            .insert_gist(&gist("g_x", "other", "m4", &["Hà Nội"]))
            .await
            .unwrap();

        let hit = |q: &'static str| {
            let store = store.clone();
            async move {
                let mut ids: Vec<String> = find_gists_by_participant(&store, "b", q)
                    .await
                    .unwrap()
                    .into_iter()
                    .map(|g| g.id)
                    .collect();
                ids.sort();
                ids
            }
        };
        assert_eq!(hit("hà nội weather").await, ["g_hn"]);
        assert!(hit("paint").await.is_empty());
        assert_eq!(hit("meeting with văn nguyễn").await, ["g_ng"]);
    }

    #[tokio::test]
    async fn bfs_decay_and_ordering() {
        let store = mem_store().await;
        store
            .insert_graph_edges(&[
                edge("m_a", "working", "m_b", "working", 0.8),
                edge("m_b", "working", "m_c", "working", 0.8),
                edge("m_x", "working", "m_y", "working", 0.01),
                edge("m_p", "working", "g1", "gist", 0.9),
                edge("g1", "gist", "m_q", "working", 0.9),
                edge("m_t", "working", "m_t2", "working", 0.5),
                edge("m_t", "working", "m_t1", "working", 0.5),
            ])
            .await
            .unwrap();
        let related = |seed: &'static str| {
            let store = store.clone();
            async move {
                find_related_memories(&store, "b", "", &[seed.to_owned()])
                    .await
                    .unwrap()
            }
        };
        let score =
            |r: &[(String, f64)], id: &str| r.iter().find(|(i, _)| i == id).map(|(_, s)| *s);

        let r = related("m_a").await;
        assert_eq!(r[0].0, "m_b");
        assert!((r[0].1 - 0.8 * 0.85).abs() < 1e-9);
        assert!((score(&r, "m_c").unwrap() - 0.8 * 0.85 * 0.65).abs() < 1e-9);

        let r = related("m_x").await;
        assert!((score(&r, "m_y").unwrap() - 0.05).abs() < 1e-9);

        let r = related("m_p").await;
        assert!(score(&r, "g1").is_none());
        assert!((score(&r, "m_q").unwrap() - 0.9 * 0.85 * 0.65).abs() < 1e-9);

        let r = related("m_t").await;
        let ties: Vec<&str> = r.iter().map(|(i, _)| i.as_str()).collect();
        assert_eq!(&ties[..2], ["m_t1", "m_t2"]);

        store
            .insert_gist(&gist("g_z", "b", "m_z", &["Zed"]))
            .await
            .unwrap();
        let r = find_related_memories(&store, "b", "Zed", &[])
            .await
            .unwrap();
        assert!((score(&r, "m_z").unwrap() - 1.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn bfs_empty_seeds() {
        let store = mem_store().await;
        assert!(
            find_related_memories(&store, "b", "", &[])
                .await
                .unwrap()
                .is_empty()
        );
    }
}
