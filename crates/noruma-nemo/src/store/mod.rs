//! Dual async SQLx storage abstraction (`sqlite` FTS5 + WAL and `postgres` schema-isolated
//! `TSVECTOR`/`GIN`) for `noruma-nemo`.

#[cfg(not(any(feature = "sqlite", feature = "postgres")))]
compile_error!(
    "noruma-nemo requires at least one database backend feature: `sqlite` or `postgres`"
);

#[cfg(feature = "postgres")]
pub(crate) mod postgres;
#[cfg(feature = "sqlite")]
pub(crate) mod sqlite;

use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::config::ResolvedDatabase;
use crate::error::Result;
use crate::types::{
    AnnotationRow, BankStats, ConsolidatedFactRow, DiagnoseReport, EmbeddingRow, EpisodicMemoryRow,
    ExtractedBundle, FactRow, GistRow, GraphEdgeRow, ScratchpadEntry, StoreKind, WorkingMemoryRow,
};

#[derive(Default)]
pub(crate) struct WorkingUpdate {
    pub updated: bool,
    pub removed_facts: bool,
}
/// Tables audited by `diagnose()`.
pub const REQUIRED_TABLES: &[&str] = &[
    "nemo_schema_version",
    "nemo_working_memory",
    "nemo_episodic_memory",
    "nemo_memory_embeddings",
    "nemo_facts",
    "nemo_consolidated_facts",
    "nemo_triples",
    "nemo_preferences",
    "nemo_instructions",
    "nemo_timelines",
    "nemo_kg",
    "nemo_gists",
    "nemo_graph_edges",
    "nemo_annotations",
    "nemo_scratchpad",
];

/// Required columns per core table audited by `diagnose()`.
pub const REQUIRED_COLUMNS: &[(&str, &[&str])] = &[
    (
        "nemo_working_memory",
        &[
            "id",
            "bank",
            "content",
            "source",
            "channel",
            "memory_type",
            "importance",
            "veracity",
            "metadata_json",
            "created_at",
            "updated_at",
            "consolidated_at",
            "valid_until",
            "superseded_by",
        ],
    ),
    (
        "nemo_episodic_memory",
        &[
            "id",
            "bank",
            "content",
            "summary",
            "source",
            "channel",
            "tier",
            "importance",
            "veracity",
            "source_ids_json",
            "metadata_json",
            "created_at",
            "updated_at",
            "valid_until",
            "superseded_by",
        ],
    ),
    (
        "nemo_memory_embeddings",
        &[
            "bank",
            "memory_id",
            "store_kind",
            "model",
            "dims",
            "embedding_json",
            "updated_at",
        ],
    ),
    (
        "nemo_facts",
        &[
            "id",
            "bank",
            "source_memory_id",
            "subject",
            "predicate",
            "object",
            "content",
            "category",
            "confidence",
            "created_at",
        ],
    ),
    (
        "nemo_gists",
        &[
            "id",
            "bank",
            "memory_id",
            "store_kind",
            "participants_json",
            "locations_json",
            "time_scope",
            "summary",
            "created_at",
        ],
    ),
    (
        "nemo_graph_edges",
        &[
            "id",
            "bank",
            "src_id",
            "src_kind",
            "dst_id",
            "dst_kind",
            "edge_type",
            "weight",
            "metadata_json",
            "created_at",
        ],
    ),
];

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

pub(crate) fn parse_json_or_empty(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|_| Value::Object(Default::default()))
}

pub(crate) fn parse_string_vec(raw: &str) -> Vec<String> {
    serde_json::from_str(raw).unwrap_or_default()
}

pub(crate) fn parse_f32_vec(raw: &str) -> Vec<f32> {
    serde_json::from_str(raw).unwrap_or_default()
}

/// Active SQLx backend dispatch for `noruma-nemo`.
#[derive(Clone)]
pub enum NemoStore {
    #[cfg(feature = "sqlite")]
    Sqlite(sqlite::SqliteNemoStore),
    #[cfg(feature = "postgres")]
    Postgres(postgres::PgNemoStore),
}

impl NemoStore {
    /// Connects to the resolved SQLite or PostgreSQL database and runs idempotent migrations.
    pub async fn open(resolved: &ResolvedDatabase) -> Result<Self> {
        match resolved {
            ResolvedDatabase::Sqlite {
                path,
                url,
                max_connections,
                acquire_timeout,
                auto_migrate,
            } => {
                #[cfg(feature = "sqlite")]
                {
                    let s = sqlite::SqliteNemoStore::connect(
                        path.as_deref(),
                        url.as_deref(),
                        *max_connections,
                        *acquire_timeout,
                        *auto_migrate,
                    )
                    .await?;
                    Ok(NemoStore::Sqlite(s))
                }
                #[cfg(not(feature = "sqlite"))]
                {
                    let _ = (path, url, max_connections, acquire_timeout, auto_migrate);
                    Err(crate::error::NemoError::unsupported_backend(
                        "noruma-nemo was built without the `sqlite` feature",
                    ))
                }
            }
            ResolvedDatabase::Postgres {
                dsn,
                schema,
                max_connections,
                acquire_timeout,
                auto_migrate,
            } => {
                #[cfg(feature = "postgres")]
                {
                    let s = postgres::PgNemoStore::connect(
                        dsn,
                        schema,
                        *max_connections,
                        *acquire_timeout,
                        *auto_migrate,
                    )
                    .await?;
                    Ok(NemoStore::Postgres(s))
                }
                #[cfg(not(feature = "postgres"))]
                {
                    let _ = (dsn, schema, max_connections, acquire_timeout, auto_migrate);
                    Err(crate::error::NemoError::unsupported_backend(
                        "noruma-nemo was built without the `postgres` feature",
                    ))
                }
            }
        }
    }

    /// Wraps an existing SQLite pool (useful for custom hosts or in-memory tests).
    #[cfg(feature = "sqlite")]
    pub async fn from_sqlite_pool(pool: sqlx::SqlitePool, auto_migrate: bool) -> Result<Self> {
        let s = sqlite::SqliteNemoStore::from_pool(pool, auto_migrate).await?;
        Ok(NemoStore::Sqlite(s))
    }

    /// Wraps an existing host `PgPool` with explicit schema qualification (never mutates
    /// `search_path`).
    #[cfg(feature = "postgres")]
    pub async fn from_pg_pool(
        pool: sqlx::PgPool,
        schema: &str,
        auto_migrate: bool,
    ) -> Result<Self> {
        let validated = crate::config::validate_pg_schema(schema)?;
        let s = postgres::PgNemoStore::from_pool(pool, &validated, auto_migrate).await?;
        Ok(NemoStore::Postgres(s))
    }

    pub fn backend_name(&self) -> &'static str {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(_) => "sqlite",
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(_) => "postgres",
        }
    }

    pub async fn insert_working(&self, row: &WorkingMemoryRow) -> Result<()> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.insert_working(row).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.insert_working(row).await,
        }
    }

    pub async fn get_working(&self, bank: &str, id: &str) -> Result<Option<WorkingMemoryRow>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.get_working(bank, id).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.get_working(bank, id).await,
        }
    }

    pub async fn list_working(
        &self,
        bank: &str,
        include_invalidated: bool,
        channel: Option<&str>,
    ) -> Result<Vec<WorkingMemoryRow>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.list_working(bank, include_invalidated, channel).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.list_working(bank, include_invalidated, channel).await,
        }
    }

    pub async fn list_unconsolidated_working(
        &self,
        bank: &str,
        older_than_ms: Option<i64>,
    ) -> Result<Vec<WorkingMemoryRow>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.list_unconsolidated_working(bank, older_than_ms).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.list_unconsolidated_working(bank, older_than_ms).await,
        }
    }

    pub async fn update_working(
        &self,
        bank: &str,
        id: &str,
        content: Option<&str>,
        importance: Option<f64>,
        updated_at: i64,
    ) -> Result<bool> {
        Ok(self
            .update_with_facts(bank, id, content, importance, updated_at)
            .await?
            .updated)
    }
    pub(crate) async fn update_with_facts(
        &self,
        bank: &str,
        id: &str,
        content: Option<&str>,
        importance: Option<f64>,
        updated_at: i64,
    ) -> Result<WorkingUpdate> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => {
                s.update_working(bank, id, content, importance, updated_at)
                    .await
            }
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => {
                p.update_working(bank, id, content, importance, updated_at)
                    .await
            }
        }
    }

    pub async fn mark_working_consolidated(
        &self,
        bank: &str,
        ids: &[String],
        consolidated_at: i64,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => {
                s.mark_working_consolidated(bank, ids, consolidated_at)
                    .await
            }
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => {
                p.mark_working_consolidated(bank, ids, consolidated_at)
                    .await
            }
        }
    }

    pub async fn invalidate_working(
        &self,
        bank: &str,
        id: &str,
        valid_until: i64,
        replacement_id: Option<&str>,
    ) -> Result<bool> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => {
                s.invalidate_working(bank, id, valid_until, replacement_id)
                    .await
            }
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => {
                p.invalidate_working(bank, id, valid_until, replacement_id)
                    .await
            }
        }
    }

    pub async fn forget_working_cascade(&self, bank: &str, id: &str) -> Result<bool> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.forget_working_cascade(bank, id).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.forget_working_cascade(bank, id).await,
        }
    }

    pub async fn trim_expired_working(&self, bank: &str, cutoff_ms: i64) -> Result<usize> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.trim_expired_working(bank, cutoff_ms).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.trim_expired_working(bank, cutoff_ms).await,
        }
    }

    pub async fn fts_search_working(
        &self,
        bank: &str,
        query: &str,
        synonyms: &std::collections::HashMap<String, Vec<String>>,
        limit: usize,
    ) -> Result<Vec<(String, f64)>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.fts_search_working(bank, query, synonyms, limit).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.fts_search_working(bank, query, synonyms, limit).await,
        }
    }

    pub async fn insert_episodic(&self, row: &EpisodicMemoryRow) -> Result<()> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.insert_episodic(row).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.insert_episodic(row).await,
        }
    }

    pub async fn get_episodic(&self, bank: &str, id: &str) -> Result<Option<EpisodicMemoryRow>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.get_episodic(bank, id).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.get_episodic(bank, id).await,
        }
    }

    pub async fn list_episodic(
        &self,
        bank: &str,
        include_invalidated: bool,
        channel: Option<&str>,
    ) -> Result<Vec<EpisodicMemoryRow>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.list_episodic(bank, include_invalidated, channel).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.list_episodic(bank, include_invalidated, channel).await,
        }
    }

    pub async fn invalidate_episodic(
        &self,
        bank: &str,
        id: &str,
        valid_until: i64,
        replacement_id: Option<&str>,
    ) -> Result<bool> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => {
                s.invalidate_episodic(bank, id, valid_until, replacement_id)
                    .await
            }
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => {
                p.invalidate_episodic(bank, id, valid_until, replacement_id)
                    .await
            }
        }
    }

    pub async fn age_episodic_tiers(
        &self,
        bank: &str,
        tier2_cutoff_ms: i64,
        tier3_cutoff_ms: i64,
    ) -> Result<usize> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => {
                s.age_episodic_tiers(bank, tier2_cutoff_ms, tier3_cutoff_ms)
                    .await
            }
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => {
                p.age_episodic_tiers(bank, tier2_cutoff_ms, tier3_cutoff_ms)
                    .await
            }
        }
    }

    pub async fn fts_search_episodic(
        &self,
        bank: &str,
        query: &str,
        synonyms: &std::collections::HashMap<String, Vec<String>>,
        limit: usize,
    ) -> Result<Vec<(String, f64)>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.fts_search_episodic(bank, query, synonyms, limit).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.fts_search_episodic(bank, query, synonyms, limit).await,
        }
    }

    pub async fn upsert_embedding(&self, row: &EmbeddingRow) -> Result<()> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.upsert_embedding(row).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.upsert_embedding(row).await,
        }
    }

    pub async fn list_embeddings(&self, bank: &str) -> Result<Vec<EmbeddingRow>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.list_embeddings(bank).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.list_embeddings(bank).await,
        }
    }

    pub async fn list_embeddings_mismatched_model(
        &self,
        bank: &str,
        expected_model: &str,
    ) -> Result<Vec<(String, StoreKind)>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => {
                s.list_embeddings_mismatched_model(bank, expected_model)
                    .await
            }
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => {
                p.list_embeddings_mismatched_model(bank, expected_model)
                    .await
            }
        }
    }

    pub async fn insert_extracted_bundle(
        &self,
        bank: &str,
        bundle: &ExtractedBundle,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.insert_extracted_bundle(bank, bundle).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.insert_extracted_bundle(bank, bundle).await,
        }
    }

    pub async fn get_fact(&self, bank: &str, id: &str) -> Result<Option<FactRow>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.get_fact(bank, id).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.get_fact(bank, id).await,
        }
    }

    pub async fn list_facts(&self, bank: &str) -> Result<Vec<FactRow>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.list_facts(bank).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.list_facts(bank).await,
        }
    }

    pub async fn fts_search_facts(
        &self,
        bank: &str,
        query: &str,
        synonyms: &std::collections::HashMap<String, Vec<String>>,
        limit: usize,
    ) -> Result<Vec<(String, f64)>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.fts_search_facts(bank, query, synonyms, limit).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.fts_search_facts(bank, query, synonyms, limit).await,
        }
    }

    pub async fn upsert_consolidated_fact(&self, row: &ConsolidatedFactRow) -> Result<()> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.upsert_consolidated_fact(row).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.upsert_consolidated_fact(row).await,
        }
    }

    pub async fn list_consolidated_facts(&self, bank: &str) -> Result<Vec<ConsolidatedFactRow>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.list_consolidated_facts(bank).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.list_consolidated_facts(bank).await,
        }
    }

    pub async fn insert_gist(&self, row: &GistRow) -> Result<()> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.insert_gist(row).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.insert_gist(row).await,
        }
    }

    pub async fn insert_graph_edges(&self, edges: &[GraphEdgeRow]) -> Result<()> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.insert_graph_edges(edges).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.insert_graph_edges(edges).await,
        }
    }

    pub async fn list_gists(&self, bank: &str) -> Result<Vec<GistRow>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.list_gists(bank).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.list_gists(bank).await,
        }
    }

    pub async fn fetch_edges_for_nodes(
        &self,
        bank: &str,
        node_ids: &[String],
    ) -> Result<Vec<GraphEdgeRow>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.fetch_edges_for_nodes(bank, node_ids).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.fetch_edges_for_nodes(bank, node_ids).await,
        }
    }

    pub async fn insert_annotation(&self, row: &AnnotationRow) -> Result<()> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.insert_annotation(row).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.insert_annotation(row).await,
        }
    }

    pub async fn list_annotations(&self, bank: &str) -> Result<Vec<AnnotationRow>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.list_annotations(bank).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.list_annotations(bank).await,
        }
    }

    pub async fn scratchpad_read(&self, bank: &str, key: &str) -> Result<Option<ScratchpadEntry>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.scratchpad_read(bank, key).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.scratchpad_read(bank, key).await,
        }
    }

    pub async fn list_scratchpad(&self, bank: &str) -> Result<Vec<ScratchpadEntry>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.list_scratchpad(bank).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.list_scratchpad(bank).await,
        }
    }

    pub async fn scratchpad_write(&self, entry: &ScratchpadEntry) -> Result<()> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.scratchpad_write(entry).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.scratchpad_write(entry).await,
        }
    }

    pub async fn scratchpad_clear(&self, bank: &str, key: Option<&str>) -> Result<usize> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.scratchpad_clear(bank, key).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.scratchpad_clear(bank, key).await,
        }
    }

    pub async fn list_banks(&self) -> Result<Vec<String>> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.list_banks().await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.list_banks().await,
        }
    }

    pub async fn clear_bank(&self, bank: &str) -> Result<()> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.clear_bank(bank).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.clear_bank(bank).await,
        }
    }

    pub async fn stats(&self, bank: &str, embedding_model: &str) -> Result<BankStats> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.stats(bank, embedding_model).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.stats(bank, embedding_model).await,
        }
    }

    pub async fn diagnose(&self, expected_embedding_model: Option<&str>) -> Result<DiagnoseReport> {
        match self {
            #[cfg(feature = "sqlite")]
            NemoStore::Sqlite(s) => s.diagnose(expected_embedding_model).await,
            #[cfg(feature = "postgres")]
            NemoStore::Postgres(p) => p.diagnose(expected_embedding_model).await,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_helpers_fall_back() {
        assert_eq!(parse_json_or_empty("not json"), serde_json::json!({}));
        assert_eq!(parse_json_or_empty("[1]"), serde_json::json!([1]));
        assert!(parse_string_vec("garbage").is_empty());
        assert_eq!(parse_string_vec(r#"["a"]"#), vec!["a".to_owned()]);
        assert!(parse_f32_vec(r#"["x"]"#).is_empty());
        assert_eq!(parse_f32_vec("[1.5,2]"), vec![1.5f32, 2.0]);
    }
}
