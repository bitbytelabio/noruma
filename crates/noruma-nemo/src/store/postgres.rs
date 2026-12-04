//! PostgreSQL SQLx storage backend for `noruma-nemo` (explicit schema qualification without
//! mutating `search_path`, dedicated advisory lock for idempotent migrations, `TSVECTOR` + `GIN`
//! `'simple'` full-text search, and transactional cascade deletes).

use std::collections::{HashMap, HashSet};
use std::str::FromStr as _;
use std::time::Duration;

use sqlx::postgres::{PgConnectOptions, PgPool, PgPoolOptions, PgRow, PgSslMode};
use sqlx::{AssertSqlSafe, Row as _};

use crate::config::{DEFAULT_POSTGRES_SCHEMA, redact_dsn};
use crate::lexical::build_pg_tsquery;
use crate::types::{
    AnnotationRow, BankStats, ConsolidatedFactRow, DiagnoseCheck, DiagnoseReport, EmbeddingRow,
    EpisodicMemoryRow, ExtractedBundle, FactRow, GistRow, GraphEdgeRow, ScratchpadEntry, StoreKind,
    Veracity, WorkingMemoryRow,
};

use super::{
    REQUIRED_COLUMNS, REQUIRED_TABLES, parse_f32_vec, parse_json_or_empty, parse_string_vec,
};

/// Advisory lock key for `noruma-nemo` PostgreSQL schema initialization.
/// Deliberately distinct from `noruma-auth` (`0x4E4F_5255_4D41_0001`) and Fujin (`7_337_741_001`).
const PG_NEMO_SCHEMA_LOCK_KEY: i64 = 0x4E4F_5255_4D41_0002;

#[derive(Clone)]
pub struct PgNemoStore {
    pool: PgPool,
    /// Validated PostgreSQL identifier (`^[a-zA-Z_][a-zA-Z0-9_]{0,62}$`).
    schema: String,
}

impl PgNemoStore {
    pub(crate) async fn connect(
        dsn: &str,
        schema: &str,
        max_connections: u32,
        acquire_timeout: Duration,
        auto_migrate: bool,
    ) -> Result<Self, String> {
        let opts = parse_pg_connect_options(dsn)?;
        let pool = PgPoolOptions::new()
            .max_connections(max_connections)
            .acquire_timeout(acquire_timeout)
            .connect_with(opts)
            .await
            .map_err(|e| format!("connect nemo postgres ({}): {e}", redact_dsn(dsn)))?;
        Self::from_pool(pool, schema, auto_migrate).await
    }

    pub(crate) async fn from_pool(
        pool: PgPool,
        schema: &str,
        auto_migrate: bool,
    ) -> Result<Self, String> {
        let store = Self {
            pool,
            schema: schema.to_owned(),
        };
        if auto_migrate {
            store.init_schema().await?;
        }
        Ok(store)
    }

    fn q(&self, table: &str) -> String {
        format!("\"{}\".{table}", self.schema)
    }

    async fn init_schema(&self) -> Result<(), String> {
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("begin postgres tx for nemo schema: {e}"))?;

        sqlx::query("SELECT pg_advisory_xact_lock($1)")
            .bind(PG_NEMO_SCHEMA_LOCK_KEY)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("postgres nemo schema advisory lock: {e}"))?;

        self.apply_schema_locked(&mut tx).await?;

        tx.commit()
            .await
            .map_err(|e| format!("commit postgres nemo schema: {e}"))?;
        Ok(())
    }

    async fn apply_schema_locked(&self, conn: &mut sqlx::PgConnection) -> Result<(), String> {
        let s = &self.schema;
        let create_schema = if s != DEFAULT_POSTGRES_SCHEMA {
            format!("CREATE SCHEMA IF NOT EXISTS \"{s}\";\n")
        } else {
            String::new()
        };
        let ddl = format!(
            "{create_schema}\
CREATE TABLE IF NOT EXISTS \"{s}\".nemo_schema_version (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL
);
INSERT INTO \"{s}\".nemo_schema_version (id, version) VALUES (1, 1)
    ON CONFLICT (id) DO NOTHING;

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_working_memory (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    content TEXT NOT NULL,
    content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED,
    source TEXT NOT NULL DEFAULT 'session',
    channel TEXT NOT NULL DEFAULT 'default',
    memory_type TEXT NOT NULL DEFAULT 'note',
    importance DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    veracity TEXT NOT NULL DEFAULT 'unknown',
    metadata_json TEXT NOT NULL DEFAULT '{{}}',
    created_at BIGINT NOT NULL,
    updated_at BIGINT NOT NULL,
    consolidated_at BIGINT DEFAULT NULL,
    valid_until BIGINT DEFAULT NULL,
    superseded_by TEXT DEFAULT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_working_bank_created ON \"{s}\".nemo_working_memory(bank, created_at);
CREATE INDEX IF NOT EXISTS idx_nemo_working_bank_cons ON \"{s}\".nemo_working_memory(bank, consolidated_at);
CREATE INDEX IF NOT EXISTS idx_nemo_working_tsv ON \"{s}\".nemo_working_memory USING GIN(content_tsv);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_episodic_memory (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    content TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', summary || ' ' || content)) STORED,
    source TEXT NOT NULL DEFAULT 'consolidation',
    channel TEXT NOT NULL DEFAULT 'default',
    tier INTEGER NOT NULL DEFAULT 1,
    importance DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    veracity TEXT NOT NULL DEFAULT 'inferred',
    source_ids_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{{}}',
    created_at BIGINT NOT NULL,
    updated_at BIGINT NOT NULL,
    valid_until BIGINT DEFAULT NULL,
    superseded_by TEXT DEFAULT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_episodic_bank_tier ON \"{s}\".nemo_episodic_memory(bank, tier, created_at);
CREATE INDEX IF NOT EXISTS idx_nemo_episodic_tsv ON \"{s}\".nemo_episodic_memory USING GIN(content_tsv);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_memory_embeddings (
    bank TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    store_kind TEXT NOT NULL,
    model TEXT NOT NULL,
    dims INTEGER NOT NULL,
    embedding_json TEXT NOT NULL,
    updated_at BIGINT NOT NULL,
    PRIMARY KEY (bank, memory_id, store_kind)
);
CREATE INDEX IF NOT EXISTS idx_nemo_embeddings_bank_model ON \"{s}\".nemo_memory_embeddings(bank, model);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_facts (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT '',
    predicate TEXT NOT NULL DEFAULT '',
    object TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED,
    category TEXT NOT NULL DEFAULT 'fact',
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.7,
    created_at BIGINT NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_facts_bank_src ON \"{s}\".nemo_facts(bank, source_memory_id);
CREATE INDEX IF NOT EXISTS idx_nemo_facts_tsv ON \"{s}\".nemo_facts USING GIN(content_tsv);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_consolidated_facts (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT '',
    predicate TEXT NOT NULL DEFAULT '',
    object TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.7,
    support_count BIGINT NOT NULL DEFAULT 1,
    updated_at BIGINT NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_cfacts_bank_src ON \"{s}\".nemo_consolidated_facts(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_triples (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.7,
    created_at BIGINT NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_triples_bank_src ON \"{s}\".nemo_triples(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_preferences (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.7,
    created_at BIGINT NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_prefs_bank_src ON \"{s}\".nemo_preferences(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_instructions (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    rule TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'project',
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.7,
    created_at BIGINT NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_insts_bank_src ON \"{s}\".nemo_instructions(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_timelines (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    event_time TEXT NOT NULL,
    description TEXT NOT NULL,
    created_at BIGINT NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_timelines_bank_src ON \"{s}\".nemo_timelines(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_kg (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    entity TEXT NOT NULL,
    entity_type TEXT NOT NULL DEFAULT 'entity',
    relation TEXT NOT NULL DEFAULT 'related_to',
    target TEXT NOT NULL DEFAULT '',
    created_at BIGINT NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_kg_bank_src ON \"{s}\".nemo_kg(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_gists (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    store_kind TEXT NOT NULL,
    participants_json TEXT NOT NULL DEFAULT '[]',
    locations_json TEXT NOT NULL DEFAULT '[]',
    time_scope TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    created_at BIGINT NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_gists_bank_mem ON \"{s}\".nemo_gists(bank, memory_id);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_graph_edges (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    src_id TEXT NOT NULL,
    src_kind TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    dst_kind TEXT NOT NULL,
    edge_type TEXT NOT NULL,
    weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    metadata_json TEXT NOT NULL DEFAULT '{{}}',
    created_at BIGINT NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_edges_bank_src ON \"{s}\".nemo_graph_edges(bank, src_id);
CREATE INDEX IF NOT EXISTS idx_nemo_edges_bank_dst ON \"{s}\".nemo_graph_edges(bank, dst_id);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_annotations (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    created_at BIGINT NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_annotations_bank_mem ON \"{s}\".nemo_annotations(bank, memory_id);

CREATE TABLE IF NOT EXISTS \"{s}\".nemo_scratchpad (
    bank TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    updated_at BIGINT NOT NULL,
    PRIMARY KEY (bank, key)
);
"
        );
        sqlx::raw_sql(AssertSqlSafe(ddl))
            .execute(&mut *conn)
            .await
            .map_err(|e| format!("init postgres nemo schema \"{s}\": {e}"))?;
        Ok(())
    }

    pub(crate) async fn insert_working(&self, row: &WorkingMemoryRow) -> Result<(), String> {
        let tbl = self.q("nemo_working_memory");
        let meta = serde_json::to_string(&row.metadata).unwrap_or_else(|_| "{}".to_owned());
        sqlx::query(AssertSqlSafe(format!(
            "INSERT INTO {tbl}
             (id, bank, content, source, channel, memory_type, importance, veracity, metadata_json,
              created_at, updated_at, consolidated_at, valid_until, superseded_by)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
             ON CONFLICT (bank, id) DO UPDATE SET
               content = EXCLUDED.content,
               source = EXCLUDED.source,
               channel = EXCLUDED.channel,
               memory_type = EXCLUDED.memory_type,
               importance = EXCLUDED.importance,
               veracity = EXCLUDED.veracity,
               metadata_json = EXCLUDED.metadata_json,
               updated_at = EXCLUDED.updated_at,
               consolidated_at = EXCLUDED.consolidated_at,
               valid_until = EXCLUDED.valid_until,
               superseded_by = EXCLUDED.superseded_by"
        )))
        .bind(&row.id)
        .bind(&row.bank)
        .bind(&row.content)
        .bind(&row.source)
        .bind(&row.channel)
        .bind(&row.memory_type)
        .bind(row.importance)
        .bind(row.veracity.as_str())
        .bind(&meta)
        .bind(row.created_at)
        .bind(row.updated_at)
        .bind(row.consolidated_at)
        .bind(row.valid_until)
        .bind(&row.superseded_by)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg insert working: {e}"))?;
        Ok(())
    }

    pub(crate) async fn get_working(
        &self,
        bank: &str,
        id: &str,
    ) -> Result<Option<WorkingMemoryRow>, String> {
        let tbl = self.q("nemo_working_memory");
        let row = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, bank, content, source, channel, memory_type, importance, veracity,
                    metadata_json, created_at, updated_at, consolidated_at, valid_until, superseded_by
             FROM {tbl} WHERE bank = $1 AND id = $2"
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| format!("pg get working: {e}"))?;
        row.as_ref().map(map_working_row).transpose()
    }

    pub(crate) async fn list_working(
        &self,
        bank: &str,
        include_invalidated: bool,
        channel: Option<&str>,
    ) -> Result<Vec<WorkingMemoryRow>, String> {
        let tbl = self.q("nemo_working_memory");
        let mut sql = format!(
            "SELECT id, bank, content, source, channel, memory_type, importance, veracity,
                    metadata_json, created_at, updated_at, consolidated_at, valid_until, superseded_by
             FROM {tbl} WHERE bank = $1"
        );
        if !include_invalidated {
            sql.push_str(" AND valid_until IS NULL");
        }
        if channel.is_some() {
            sql.push_str(" AND channel = $2");
        }
        sql.push_str(" ORDER BY created_at DESC");
        let mut q = sqlx::query(AssertSqlSafe(sql)).bind(bank);
        if let Some(ch) = channel {
            q = q.bind(ch);
        }
        let rows = q
            .fetch_all(&self.pool)
            .await
            .map_err(|e| format!("pg list working: {e}"))?;
        rows.iter().map(map_working_row).collect()
    }

    pub(crate) async fn list_unconsolidated_working(
        &self,
        bank: &str,
        older_than_ms: Option<i64>,
    ) -> Result<Vec<WorkingMemoryRow>, String> {
        let tbl = self.q("nemo_working_memory");
        let rows = if let Some(cutoff) = older_than_ms {
            sqlx::query(AssertSqlSafe(format!(
                "SELECT id, bank, content, source, channel, memory_type, importance, veracity,
                        metadata_json, created_at, updated_at, consolidated_at, valid_until, superseded_by
                 FROM {tbl}
                 WHERE bank = $1 AND consolidated_at IS NULL AND valid_until IS NULL AND created_at <= $2
                 ORDER BY created_at ASC"
            )))
            .bind(bank)
            .bind(cutoff)
            .fetch_all(&self.pool)
            .await
        } else {
            sqlx::query(AssertSqlSafe(format!(
                "SELECT id, bank, content, source, channel, memory_type, importance, veracity,
                        metadata_json, created_at, updated_at, consolidated_at, valid_until, superseded_by
                 FROM {tbl}
                 WHERE bank = $1 AND consolidated_at IS NULL AND valid_until IS NULL
                 ORDER BY created_at ASC"
            )))
            .bind(bank)
            .fetch_all(&self.pool)
            .await
        }
        .map_err(|e| format!("pg list unconsolidated working: {e}"))?;
        rows.iter().map(map_working_row).collect()
    }

    pub(crate) async fn update_working(
        &self,
        bank: &str,
        id: &str,
        content: Option<&str>,
        importance: Option<f64>,
        updated_at: i64,
    ) -> Result<bool, String> {
        let Some(existing) = self.get_working(bank, id).await? else {
            return Ok(false);
        };
        let tbl = self.q("nemo_working_memory");
        let res = sqlx::query(AssertSqlSafe(format!(
            "UPDATE {tbl} SET content = $1, importance = $2, updated_at = $3
             WHERE bank = $4 AND id = $5"
        )))
        .bind(content.unwrap_or(&existing.content))
        .bind(importance.unwrap_or(existing.importance))
        .bind(updated_at)
        .bind(bank)
        .bind(id)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg update working: {e}"))?;
        Ok(res.rows_affected() > 0)
    }

    pub(crate) async fn mark_working_consolidated(
        &self,
        bank: &str,
        ids: &[String],
        consolidated_at: i64,
    ) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        let tbl = self.q("nemo_working_memory");
        sqlx::query(AssertSqlSafe(format!(
            "UPDATE {tbl} SET consolidated_at = $1 WHERE bank = $2 AND id = ANY($3)"
        )))
        .bind(consolidated_at)
        .bind(bank)
        .bind(ids)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg mark working consolidated: {e}"))?;
        Ok(())
    }

    pub(crate) async fn invalidate_working(
        &self,
        bank: &str,
        id: &str,
        valid_until: i64,
        replacement_id: Option<&str>,
    ) -> Result<bool, String> {
        let tbl = self.q("nemo_working_memory");
        let res = sqlx::query(AssertSqlSafe(format!(
            "UPDATE {tbl} SET valid_until = $1, superseded_by = $2, updated_at = $1
             WHERE bank = $3 AND id = $4"
        )))
        .bind(valid_until)
        .bind(replacement_id)
        .bind(bank)
        .bind(id)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg invalidate working: {e}"))?;
        Ok(res.rows_affected() > 0)
    }

    pub(crate) async fn forget_working_cascade(
        &self,
        bank: &str,
        id: &str,
    ) -> Result<bool, String> {
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("pg begin tx forget_working: {e}"))?;
        let deleted = self.delete_working_cascade_tx(&mut tx, bank, id).await?;
        tx.commit()
            .await
            .map_err(|e| format!("pg commit forget_working: {e}"))?;
        Ok(deleted)
    }

    pub(crate) async fn trim_expired_working(
        &self,
        bank: &str,
        cutoff_ms: i64,
    ) -> Result<usize, String> {
        let tbl = self.q("nemo_working_memory");
        let ids: Vec<String> = sqlx::query_scalar(AssertSqlSafe(format!(
            "SELECT id FROM {tbl}
             WHERE bank = $1 AND consolidated_at IS NOT NULL AND created_at < $2 AND veracity != 'imported'"
        )))
        .bind(bank)
        .bind(cutoff_ms)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg select expired working: {e}"))?;
        if ids.is_empty() {
            return Ok(0);
        }
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("pg begin tx trim_expired: {e}"))?;
        let mut removed = 0usize;
        for id in &ids {
            if self.delete_working_cascade_tx(&mut tx, bank, id).await? {
                removed += 1;
            }
        }
        tx.commit()
            .await
            .map_err(|e| format!("pg commit trim_expired: {e}"))?;
        Ok(removed)
    }

    async fn delete_working_cascade_tx(
        &self,
        tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
        bank: &str,
        id: &str,
    ) -> Result<bool, String> {
        let tbl_w = self.q("nemo_working_memory");
        let res = sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {tbl_w} WHERE bank = $1 AND id = $2"
        )))
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("pg delete working: {e}"))?;
        if res.rows_affected() == 0 {
            return Ok(false);
        }

        let tbl_emb = self.q("nemo_memory_embeddings");
        sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {tbl_emb} WHERE bank = $1 AND memory_id = $2 AND store_kind = 'working'"
        )))
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("pg cascade embeddings: {e}"))?;

        for tname in [
            "nemo_facts",
            "nemo_consolidated_facts",
            "nemo_triples",
            "nemo_preferences",
            "nemo_instructions",
            "nemo_timelines",
            "nemo_kg",
        ] {
            let tbl = self.q(tname);
            sqlx::query(AssertSqlSafe(format!(
                "DELETE FROM {tbl} WHERE bank = $1 AND source_memory_id = $2"
            )))
            .bind(bank)
            .bind(id)
            .execute(&mut **tx)
            .await
            .map_err(|e| format!("pg cascade {tname}: {e}"))?;
        }

        let tbl_gists = self.q("nemo_gists");
        let tbl_edges = self.q("nemo_graph_edges");
        let gist_ids: Vec<String> = sqlx::query_scalar(AssertSqlSafe(format!(
            "SELECT id FROM {tbl_gists} WHERE bank = $1 AND memory_id = $2"
        )))
        .bind(bank)
        .bind(id)
        .fetch_all(&mut **tx)
        .await
        .map_err(|e| format!("pg select gist ids: {e}"))?;
        if !gist_ids.is_empty() {
            sqlx::query(AssertSqlSafe(format!(
                "DELETE FROM {tbl_edges} WHERE bank = $1 AND (src_id = ANY($2) OR dst_id = ANY($2))"
            )))
            .bind(bank)
            .bind(&gist_ids)
            .execute(&mut **tx)
            .await
            .map_err(|e| format!("pg cascade gist edges: {e}"))?;
        }
        sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {tbl_gists} WHERE bank = $1 AND memory_id = $2"
        )))
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("pg cascade gists: {e}"))?;

        sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {tbl_edges} WHERE bank = $1 AND (src_id = $2 OR dst_id = $2)"
        )))
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("pg cascade memory edges: {e}"))?;

        let tbl_ann = self.q("nemo_annotations");
        sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {tbl_ann} WHERE bank = $1 AND memory_id = $2"
        )))
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("pg cascade annotations: {e}"))?;

        Ok(true)
    }

    pub(crate) async fn fts_search_working(
        &self,
        bank: &str,
        query: &str,
        synonyms: &HashMap<String, Vec<String>>,
        limit: usize,
    ) -> Result<Vec<(String, f64)>, String> {
        let Some(tsq) = build_pg_tsquery(query, synonyms) else {
            return Ok(Vec::new());
        };
        let tbl = self.q("nemo_working_memory");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, CAST(ts_rank_cd(content_tsv, to_tsquery('simple', $2)) AS DOUBLE PRECISION) AS rank
             FROM {tbl}
             WHERE bank = $1 AND valid_until IS NULL AND content_tsv @@ to_tsquery('simple', $2)
             ORDER BY rank DESC
             LIMIT $3"
        )))
        .bind(bank)
        .bind(&tsq)
        .bind(i64::try_from(limit).unwrap_or(64))
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg fts working: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| (r.get::<String, _>("id"), r.get::<f64, _>("rank").max(0.0)))
            .collect())
    }

    pub(crate) async fn insert_episodic(&self, row: &EpisodicMemoryRow) -> Result<(), String> {
        let tbl = self.q("nemo_episodic_memory");
        let sids = serde_json::to_string(&row.source_ids).unwrap_or_else(|_| "[]".to_owned());
        let meta = serde_json::to_string(&row.metadata).unwrap_or_else(|_| "{}".to_owned());
        sqlx::query(AssertSqlSafe(format!(
            "INSERT INTO {tbl}
             (id, bank, content, summary, source, channel, tier, importance, veracity,
              source_ids_json, metadata_json, created_at, updated_at, valid_until, superseded_by)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)
             ON CONFLICT (bank, id) DO UPDATE SET
               content = EXCLUDED.content,
               summary = EXCLUDED.summary,
               tier = EXCLUDED.tier,
               importance = EXCLUDED.importance,
               veracity = EXCLUDED.veracity,
               source_ids_json = EXCLUDED.source_ids_json,
               metadata_json = EXCLUDED.metadata_json,
               updated_at = EXCLUDED.updated_at,
               valid_until = EXCLUDED.valid_until,
               superseded_by = EXCLUDED.superseded_by"
        )))
        .bind(&row.id)
        .bind(&row.bank)
        .bind(&row.content)
        .bind(&row.summary)
        .bind(&row.source)
        .bind(&row.channel)
        .bind(row.tier)
        .bind(row.importance)
        .bind(row.veracity.as_str())
        .bind(&sids)
        .bind(&meta)
        .bind(row.created_at)
        .bind(row.updated_at)
        .bind(row.valid_until)
        .bind(&row.superseded_by)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg insert episodic: {e}"))?;
        Ok(())
    }

    pub(crate) async fn get_episodic(
        &self,
        bank: &str,
        id: &str,
    ) -> Result<Option<EpisodicMemoryRow>, String> {
        let tbl = self.q("nemo_episodic_memory");
        let row = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, bank, content, summary, source, channel, tier, importance, veracity,
                    source_ids_json, metadata_json, created_at, updated_at, valid_until, superseded_by
             FROM {tbl} WHERE bank = $1 AND id = $2"
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| format!("pg get episodic: {e}"))?;
        row.as_ref().map(map_episodic_row).transpose()
    }

    pub(crate) async fn list_episodic(
        &self,
        bank: &str,
        include_invalidated: bool,
        channel: Option<&str>,
    ) -> Result<Vec<EpisodicMemoryRow>, String> {
        let tbl = self.q("nemo_episodic_memory");
        let mut sql = format!(
            "SELECT id, bank, content, summary, source, channel, tier, importance, veracity,
                    source_ids_json, metadata_json, created_at, updated_at, valid_until, superseded_by
             FROM {tbl} WHERE bank = $1"
        );
        if !include_invalidated {
            sql.push_str(" AND valid_until IS NULL");
        }
        if channel.is_some() {
            sql.push_str(" AND channel = $2");
        }
        sql.push_str(" ORDER BY created_at DESC");
        let mut q = sqlx::query(AssertSqlSafe(sql)).bind(bank);
        if let Some(ch) = channel {
            q = q.bind(ch);
        }
        let rows = q
            .fetch_all(&self.pool)
            .await
            .map_err(|e| format!("pg list episodic: {e}"))?;
        rows.iter().map(map_episodic_row).collect()
    }

    pub(crate) async fn invalidate_episodic(
        &self,
        bank: &str,
        id: &str,
        valid_until: i64,
        replacement_id: Option<&str>,
    ) -> Result<bool, String> {
        let tbl = self.q("nemo_episodic_memory");
        let res = sqlx::query(AssertSqlSafe(format!(
            "UPDATE {tbl} SET valid_until = $1, superseded_by = $2, updated_at = $1
             WHERE bank = $3 AND id = $4"
        )))
        .bind(valid_until)
        .bind(replacement_id)
        .bind(bank)
        .bind(id)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg invalidate episodic: {e}"))?;
        Ok(res.rows_affected() > 0)
    }

    pub(crate) async fn age_episodic_tiers(
        &self,
        bank: &str,
        tier2_cutoff_ms: i64,
        tier3_cutoff_ms: i64,
    ) -> Result<usize, String> {
        let tbl = self.q("nemo_episodic_memory");
        let r3 = sqlx::query(AssertSqlSafe(format!(
            "UPDATE {tbl} SET tier = 3
             WHERE bank = $1 AND valid_until IS NULL AND tier < 3 AND created_at <= $2"
        )))
        .bind(bank)
        .bind(tier3_cutoff_ms)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg age tier 3: {e}"))?;
        let r2 = sqlx::query(AssertSqlSafe(format!(
            "UPDATE {tbl} SET tier = 2
             WHERE bank = $1 AND valid_until IS NULL AND tier < 2 AND created_at <= $2"
        )))
        .bind(bank)
        .bind(tier2_cutoff_ms)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg age tier 2: {e}"))?;
        Ok(usize::try_from(r2.rows_affected() + r3.rows_affected()).unwrap_or(0))
    }

    pub(crate) async fn fts_search_episodic(
        &self,
        bank: &str,
        query: &str,
        synonyms: &HashMap<String, Vec<String>>,
        limit: usize,
    ) -> Result<Vec<(String, f64)>, String> {
        let Some(tsq) = build_pg_tsquery(query, synonyms) else {
            return Ok(Vec::new());
        };
        let tbl = self.q("nemo_episodic_memory");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, CAST(ts_rank_cd(content_tsv, to_tsquery('simple', $2)) AS DOUBLE PRECISION) AS rank
             FROM {tbl}
             WHERE bank = $1 AND valid_until IS NULL AND content_tsv @@ to_tsquery('simple', $2)
             ORDER BY rank DESC
             LIMIT $3"
        )))
        .bind(bank)
        .bind(&tsq)
        .bind(i64::try_from(limit).unwrap_or(64))
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg fts episodic: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| (r.get::<String, _>("id"), r.get::<f64, _>("rank").max(0.0)))
            .collect())
    }

    pub(crate) async fn upsert_embedding(&self, row: &EmbeddingRow) -> Result<(), String> {
        let tbl = self.q("nemo_memory_embeddings");
        let json = serde_json::to_string(&row.vector).unwrap_or_else(|_| "[]".to_owned());
        sqlx::query(AssertSqlSafe(format!(
            "INSERT INTO {tbl}
             (bank, memory_id, store_kind, model, dims, embedding_json, updated_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7)
             ON CONFLICT (bank, memory_id, store_kind) DO UPDATE SET
               model = EXCLUDED.model,
               dims = EXCLUDED.dims,
               embedding_json = EXCLUDED.embedding_json,
               updated_at = EXCLUDED.updated_at"
        )))
        .bind(&row.bank)
        .bind(&row.memory_id)
        .bind(row.store_kind.as_str())
        .bind(&row.model)
        .bind(row.dims)
        .bind(&json)
        .bind(row.updated_at)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg upsert embedding: {e}"))?;
        Ok(())
    }

    pub(crate) async fn list_embeddings(&self, bank: &str) -> Result<Vec<EmbeddingRow>, String> {
        let tbl = self.q("nemo_memory_embeddings");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT bank, memory_id, store_kind, model, dims, embedding_json, updated_at
             FROM {tbl} WHERE bank = $1"
        )))
        .bind(bank)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg list embeddings: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let kind_s: String = r.get("store_kind");
                let json: String = r.get("embedding_json");
                EmbeddingRow {
                    bank: r.get("bank"),
                    memory_id: r.get("memory_id"),
                    store_kind: StoreKind::parse(&kind_s).unwrap_or(StoreKind::Working),
                    model: r.get("model"),
                    dims: r.get("dims"),
                    vector: parse_f32_vec(&json),
                    updated_at: r.get("updated_at"),
                }
            })
            .collect())
    }

    pub(crate) async fn list_embeddings_mismatched_model(
        &self,
        bank: &str,
        expected_model: &str,
    ) -> Result<Vec<(String, StoreKind)>, String> {
        let tbl = self.q("nemo_memory_embeddings");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT memory_id, store_kind FROM {tbl} WHERE bank = $1 AND model != $2"
        )))
        .bind(bank)
        .bind(expected_model)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg list mismatched embeddings: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let id: String = r.get("memory_id");
                let k: String = r.get("store_kind");
                (id, StoreKind::parse(&k).unwrap_or(StoreKind::Working))
            })
            .collect())
    }

    pub(crate) async fn insert_extracted_bundle(
        &self,
        bank: &str,
        bundle: &ExtractedBundle,
    ) -> Result<(), String> {
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("pg begin tx insert_extracted_bundle: {e}"))?;

        let tbl_facts = self.q("nemo_facts");
        for f in &bundle.facts {
            sqlx::query(AssertSqlSafe(format!(
                "INSERT INTO {tbl_facts}
                 (id, bank, source_memory_id, subject, predicate, object, content, category, confidence, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                 ON CONFLICT (bank, id) DO UPDATE SET
                   source_memory_id = EXCLUDED.source_memory_id,
                   subject = EXCLUDED.subject,
                   predicate = EXCLUDED.predicate,
                   object = EXCLUDED.object,
                   content = EXCLUDED.content,
                   category = EXCLUDED.category,
                   confidence = EXCLUDED.confidence,
                   created_at = EXCLUDED.created_at"
            )))
            .bind(&f.id)
            .bind(bank)
            .bind(&f.source_memory_id)
            .bind(&f.subject)
            .bind(&f.predicate)
            .bind(&f.object)
            .bind(&f.content)
            .bind(&f.category)
            .bind(f.confidence)
            .bind(f.created_at)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("pg insert fact: {e}"))?;
        }
        let tbl_triples = self.q("nemo_triples");
        for t in &bundle.triples {
            sqlx::query(AssertSqlSafe(format!(
                "INSERT INTO {tbl_triples}
                 (id, bank, source_memory_id, subject, predicate, object, confidence, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                 ON CONFLICT (bank, id) DO UPDATE SET
                   source_memory_id = EXCLUDED.source_memory_id,
                   subject = EXCLUDED.subject,
                   predicate = EXCLUDED.predicate,
                   object = EXCLUDED.object,
                   confidence = EXCLUDED.confidence,
                   created_at = EXCLUDED.created_at"
            )))
            .bind(&t.id)
            .bind(bank)
            .bind(&t.source_memory_id)
            .bind(&t.subject)
            .bind(&t.predicate)
            .bind(&t.object)
            .bind(t.confidence)
            .bind(t.created_at)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("pg insert triple: {e}"))?;
        }
        let tbl_prefs = self.q("nemo_preferences");
        for p in &bundle.preferences {
            sqlx::query(AssertSqlSafe(format!(
                "INSERT INTO {tbl_prefs}
                 (id, bank, source_memory_id, key, value, confidence, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7)
                 ON CONFLICT (bank, id) DO UPDATE SET
                   source_memory_id = EXCLUDED.source_memory_id,
                   key = EXCLUDED.key,
                   value = EXCLUDED.value,
                   confidence = EXCLUDED.confidence,
                   created_at = EXCLUDED.created_at"
            )))
            .bind(&p.id)
            .bind(bank)
            .bind(&p.source_memory_id)
            .bind(&p.key)
            .bind(&p.value)
            .bind(p.confidence)
            .bind(p.created_at)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("pg insert pref: {e}"))?;
        }
        let tbl_inst = self.q("nemo_instructions");
        for inst in &bundle.instructions {
            sqlx::query(AssertSqlSafe(format!(
                "INSERT INTO {tbl_inst}
                 (id, bank, source_memory_id, rule, scope, confidence, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7)
                 ON CONFLICT (bank, id) DO UPDATE SET
                   source_memory_id = EXCLUDED.source_memory_id,
                   rule = EXCLUDED.rule,
                   scope = EXCLUDED.scope,
                   confidence = EXCLUDED.confidence,
                   created_at = EXCLUDED.created_at"
            )))
            .bind(&inst.id)
            .bind(bank)
            .bind(&inst.source_memory_id)
            .bind(&inst.rule)
            .bind(&inst.scope)
            .bind(inst.confidence)
            .bind(inst.created_at)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("pg insert instruction: {e}"))?;
        }
        let tbl_tl = self.q("nemo_timelines");
        for tl in &bundle.timelines {
            sqlx::query(AssertSqlSafe(format!(
                "INSERT INTO {tbl_tl}
                 (id, bank, source_memory_id, event_time, description, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6)
                 ON CONFLICT (bank, id) DO UPDATE SET
                   source_memory_id = EXCLUDED.source_memory_id,
                   event_time = EXCLUDED.event_time,
                   description = EXCLUDED.description,
                   created_at = EXCLUDED.created_at"
            )))
            .bind(&tl.id)
            .bind(bank)
            .bind(&tl.source_memory_id)
            .bind(&tl.event_time)
            .bind(&tl.description)
            .bind(tl.created_at)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("pg insert timeline: {e}"))?;
        }
        let tbl_kg = self.q("nemo_kg");
        for kg in &bundle.kg {
            sqlx::query(AssertSqlSafe(format!(
                "INSERT INTO {tbl_kg}
                 (id, bank, source_memory_id, entity, entity_type, relation, target, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                 ON CONFLICT (bank, id) DO UPDATE SET
                   source_memory_id = EXCLUDED.source_memory_id,
                   entity = EXCLUDED.entity,
                   entity_type = EXCLUDED.entity_type,
                   relation = EXCLUDED.relation,
                   target = EXCLUDED.target,
                   created_at = EXCLUDED.created_at"
            )))
            .bind(&kg.id)
            .bind(bank)
            .bind(&kg.source_memory_id)
            .bind(&kg.entity)
            .bind(&kg.entity_type)
            .bind(&kg.relation)
            .bind(&kg.target)
            .bind(kg.created_at)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("pg insert kg: {e}"))?;
        }

        tx.commit()
            .await
            .map_err(|e| format!("pg commit insert_extracted_bundle: {e}"))
    }

    pub(crate) async fn get_fact(&self, bank: &str, id: &str) -> Result<Option<FactRow>, String> {
        let tbl = self.q("nemo_facts");
        let row = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, bank, source_memory_id, subject, predicate, object, content, category, confidence, created_at
             FROM {tbl} WHERE bank = $1 AND id = $2"
        )))
        .bind(bank)
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| format!("pg get fact: {e}"))?;
        Ok(row.map(|r| map_fact_row(&r)))
    }

    pub(crate) async fn list_facts(&self, bank: &str) -> Result<Vec<FactRow>, String> {
        let tbl = self.q("nemo_facts");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, bank, source_memory_id, subject, predicate, object, content, category, confidence, created_at
             FROM {tbl} WHERE bank = $1 ORDER BY created_at DESC"
        )))
        .bind(bank)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg list facts: {e}"))?;
        Ok(rows.iter().map(map_fact_row).collect())
    }

    pub(crate) async fn fts_search_facts(
        &self,
        bank: &str,
        query: &str,
        synonyms: &HashMap<String, Vec<String>>,
        limit: usize,
    ) -> Result<Vec<(String, f64)>, String> {
        let Some(tsq) = build_pg_tsquery(query, synonyms) else {
            return Ok(Vec::new());
        };
        let tbl = self.q("nemo_facts");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, CAST(ts_rank_cd(content_tsv, to_tsquery('simple', $2)) AS DOUBLE PRECISION) AS rank
             FROM {tbl}
             WHERE bank = $1 AND content_tsv @@ to_tsquery('simple', $2)
             ORDER BY rank DESC
             LIMIT $3"
        )))
        .bind(bank)
        .bind(&tsq)
        .bind(i64::try_from(limit).unwrap_or(64))
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg fts facts: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| (r.get::<String, _>("id"), r.get::<f64, _>("rank").max(0.0)))
            .collect())
    }

    pub(crate) async fn upsert_consolidated_fact(
        &self,
        row: &ConsolidatedFactRow,
    ) -> Result<(), String> {
        let tbl = self.q("nemo_consolidated_facts");
        sqlx::query(AssertSqlSafe(format!(
            "INSERT INTO {tbl}
             (id, bank, source_memory_id, subject, predicate, object, content, confidence, support_count, updated_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
             ON CONFLICT (bank, id) DO UPDATE SET
               content = EXCLUDED.content,
               confidence = EXCLUDED.confidence,
               support_count = EXCLUDED.support_count,
               updated_at = EXCLUDED.updated_at"
        )))
        .bind(&row.id)
        .bind(&row.bank)
        .bind(&row.source_memory_id)
        .bind(&row.subject)
        .bind(&row.predicate)
        .bind(&row.object)
        .bind(&row.content)
        .bind(row.confidence)
        .bind(row.support_count)
        .bind(row.updated_at)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg upsert consolidated fact: {e}"))?;
        Ok(())
    }

    pub(crate) async fn list_consolidated_facts(
        &self,
        bank: &str,
    ) -> Result<Vec<ConsolidatedFactRow>, String> {
        let tbl = self.q("nemo_consolidated_facts");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, bank, source_memory_id, subject, predicate, object, content, confidence, support_count, updated_at
             FROM {tbl} WHERE bank = $1 ORDER BY updated_at DESC"
        )))
        .bind(bank)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg list consolidated facts: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| ConsolidatedFactRow {
                id: r.get("id"),
                bank: r.get("bank"),
                source_memory_id: r.get("source_memory_id"),
                subject: r.get("subject"),
                predicate: r.get("predicate"),
                object: r.get("object"),
                content: r.get("content"),
                confidence: r.get("confidence"),
                support_count: r.get("support_count"),
                updated_at: r.get("updated_at"),
            })
            .collect())
    }

    pub(crate) async fn insert_gist(&self, row: &GistRow) -> Result<(), String> {
        let tbl = self.q("nemo_gists");
        let parts = serde_json::to_string(&row.participants).unwrap_or_else(|_| "[]".to_owned());
        let locs = serde_json::to_string(&row.locations).unwrap_or_else(|_| "[]".to_owned());
        sqlx::query(AssertSqlSafe(format!(
            "INSERT INTO {tbl}
             (id, bank, memory_id, store_kind, participants_json, locations_json, time_scope, summary, created_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
             ON CONFLICT (bank, id) DO UPDATE SET
               participants_json = EXCLUDED.participants_json,
               locations_json = EXCLUDED.locations_json,
               time_scope = EXCLUDED.time_scope,
               summary = EXCLUDED.summary"
        )))
        .bind(&row.id)
        .bind(&row.bank)
        .bind(&row.memory_id)
        .bind(row.store_kind.as_str())
        .bind(&parts)
        .bind(&locs)
        .bind(&row.time_scope)
        .bind(&row.summary)
        .bind(row.created_at)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg insert gist: {e}"))?;
        Ok(())
    }

    pub(crate) async fn insert_graph_edges(&self, edges: &[GraphEdgeRow]) -> Result<(), String> {
        if edges.is_empty() {
            return Ok(());
        }
        let tbl = self.q("nemo_graph_edges");
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("pg begin tx insert_graph_edges: {e}"))?;
        for e in edges {
            let meta = serde_json::to_string(&e.metadata).unwrap_or_else(|_| "{}".to_owned());
            sqlx::query(AssertSqlSafe(format!(
                "INSERT INTO {tbl}
                 (id, bank, src_id, src_kind, dst_id, dst_kind, edge_type, weight, metadata_json, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                 ON CONFLICT (bank, id) DO UPDATE SET
                   weight = EXCLUDED.weight,
                   metadata_json = EXCLUDED.metadata_json"
            )))
            .bind(&e.id)
            .bind(&e.bank)
            .bind(&e.src_id)
            .bind(&e.src_kind)
            .bind(&e.dst_id)
            .bind(&e.dst_kind)
            .bind(&e.edge_type)
            .bind(e.weight)
            .bind(&meta)
            .bind(e.created_at)
            .execute(&mut *tx)
            .await
            .map_err(|err| format!("pg insert graph edge: {err}"))?;
        }
        tx.commit()
            .await
            .map_err(|e| format!("pg commit insert_graph_edges: {e}"))
    }

    pub(crate) async fn list_gists(&self, bank: &str) -> Result<Vec<GistRow>, String> {
        let tbl = self.q("nemo_gists");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, bank, memory_id, store_kind, participants_json, locations_json, time_scope, summary, created_at
             FROM {tbl} WHERE bank = $1 ORDER BY created_at DESC"
        )))
        .bind(bank)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg list gists: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let kind_s: String = r.get("store_kind");
                let p_s: String = r.get("participants_json");
                let l_s: String = r.get("locations_json");
                GistRow {
                    id: r.get("id"),
                    bank: r.get("bank"),
                    memory_id: r.get("memory_id"),
                    store_kind: StoreKind::parse(&kind_s).unwrap_or(StoreKind::Working),
                    participants: parse_string_vec(&p_s),
                    locations: parse_string_vec(&l_s),
                    time_scope: r.get("time_scope"),
                    summary: r.get("summary"),
                    created_at: r.get("created_at"),
                }
            })
            .collect())
    }

    pub(crate) async fn fetch_edges_for_nodes(
        &self,
        bank: &str,
        node_ids: &[String],
    ) -> Result<Vec<GraphEdgeRow>, String> {
        if node_ids.is_empty() {
            return Ok(Vec::new());
        }
        let tbl = self.q("nemo_graph_edges");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, bank, src_id, src_kind, dst_id, dst_kind, edge_type, weight, metadata_json, created_at
             FROM {tbl}
             WHERE bank = $1 AND (src_id = ANY($2) OR dst_id = ANY($2))"
        )))
        .bind(bank)
        .bind(node_ids)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg fetch edges: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let meta_s: String = r.get("metadata_json");
                GraphEdgeRow {
                    id: r.get("id"),
                    bank: r.get("bank"),
                    src_id: r.get("src_id"),
                    src_kind: r.get("src_kind"),
                    dst_id: r.get("dst_id"),
                    dst_kind: r.get("dst_kind"),
                    edge_type: r.get("edge_type"),
                    weight: r.get("weight"),
                    metadata: parse_json_or_empty(&meta_s),
                    created_at: r.get("created_at"),
                }
            })
            .collect())
    }

    pub(crate) async fn insert_annotation(&self, row: &AnnotationRow) -> Result<(), String> {
        let tbl = self.q("nemo_annotations");
        sqlx::query(AssertSqlSafe(format!(
            "INSERT INTO {tbl} (id, bank, memory_id, key, value, created_at)
             VALUES ($1, $2, $3, $4, $5, $6)
             ON CONFLICT (bank, id) DO UPDATE SET value = EXCLUDED.value"
        )))
        .bind(&row.id)
        .bind(&row.bank)
        .bind(&row.memory_id)
        .bind(&row.key)
        .bind(&row.value)
        .bind(row.created_at)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg insert annotation: {e}"))?;
        Ok(())
    }

    pub(crate) async fn list_annotations(&self, bank: &str) -> Result<Vec<AnnotationRow>, String> {
        let tbl = self.q("nemo_annotations");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT id, bank, memory_id, key, value, created_at
             FROM {tbl} WHERE bank = $1 ORDER BY created_at DESC"
        )))
        .bind(bank)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg list annotations: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| AnnotationRow {
                id: r.get("id"),
                bank: r.get("bank"),
                memory_id: r.get("memory_id"),
                key: r.get("key"),
                value: r.get("value"),
                created_at: r.get("created_at"),
            })
            .collect())
    }

    pub(crate) async fn scratchpad_read(
        &self,
        bank: &str,
        key: &str,
    ) -> Result<Option<ScratchpadEntry>, String> {
        let tbl = self.q("nemo_scratchpad");
        let row = sqlx::query(AssertSqlSafe(format!(
            "SELECT bank, key, value, updated_at FROM {tbl} WHERE bank = $1 AND key = $2"
        )))
        .bind(bank)
        .bind(key)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| format!("pg scratchpad read: {e}"))?;
        Ok(row.map(|r| ScratchpadEntry {
            bank: r.get("bank"),
            key: r.get("key"),
            value: r.get("value"),
            updated_at: r.get("updated_at"),
        }))
    }

    pub(crate) async fn list_scratchpad(&self, bank: &str) -> Result<Vec<ScratchpadEntry>, String> {
        let tbl = self.q("nemo_scratchpad");
        let rows = sqlx::query(AssertSqlSafe(format!(
            "SELECT bank, key, value, updated_at FROM {tbl} WHERE bank = $1 ORDER BY key ASC"
        )))
        .bind(bank)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg list scratchpad: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| ScratchpadEntry {
                bank: r.get("bank"),
                key: r.get("key"),
                value: r.get("value"),
                updated_at: r.get("updated_at"),
            })
            .collect())
    }

    pub(crate) async fn scratchpad_write(&self, entry: &ScratchpadEntry) -> Result<(), String> {
        let tbl = self.q("nemo_scratchpad");
        sqlx::query(AssertSqlSafe(format!(
            "INSERT INTO {tbl} (bank, key, value, updated_at)
             VALUES ($1, $2, $3, $4)
             ON CONFLICT (bank, key) DO UPDATE SET
               value = EXCLUDED.value,
               updated_at = EXCLUDED.updated_at"
        )))
        .bind(&entry.bank)
        .bind(&entry.key)
        .bind(&entry.value)
        .bind(entry.updated_at)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("pg scratchpad write: {e}"))?;
        Ok(())
    }

    pub(crate) async fn scratchpad_clear(
        &self,
        bank: &str,
        key: Option<&str>,
    ) -> Result<usize, String> {
        let tbl = self.q("nemo_scratchpad");
        let res = if let Some(k) = key {
            sqlx::query(AssertSqlSafe(format!(
                "DELETE FROM {tbl} WHERE bank = $1 AND key = $2"
            )))
            .bind(bank)
            .bind(k)
            .execute(&self.pool)
            .await
        } else {
            sqlx::query(AssertSqlSafe(format!("DELETE FROM {tbl} WHERE bank = $1")))
                .bind(bank)
                .execute(&self.pool)
                .await
        }
        .map_err(|e| format!("pg scratchpad clear: {e}"))?;
        Ok(usize::try_from(res.rows_affected()).unwrap_or(0))
    }

    pub(crate) async fn list_banks(&self) -> Result<Vec<String>, String> {
        let w = self.q("nemo_working_memory");
        let e = self.q("nemo_episodic_memory");
        let sp = self.q("nemo_scratchpad");
        let rows: Vec<String> = sqlx::query_scalar(AssertSqlSafe(format!(
            "SELECT DISTINCT bank FROM {w}
             UNION SELECT DISTINCT bank FROM {e}
             UNION SELECT DISTINCT bank FROM {sp}
             ORDER BY bank ASC"
        )))
        .fetch_all(&self.pool)
        .await
        .map_err(|err| format!("pg list banks: {err}"))?;
        Ok(rows)
    }

    pub(crate) async fn clear_bank(&self, bank: &str) -> Result<(), String> {
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("pg begin tx clear_bank: {e}"))?;
        for tname in [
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
        ] {
            let tbl = self.q(tname);
            sqlx::query(AssertSqlSafe(format!("DELETE FROM {tbl} WHERE bank = $1")))
                .bind(bank)
                .execute(&mut *tx)
                .await
                .map_err(|e| format!("pg clear {tname}: {e}"))?;
        }
        tx.commit()
            .await
            .map_err(|e| format!("pg commit clear_bank: {e}"))
    }

    pub(crate) async fn stats(
        &self,
        bank: &str,
        embedding_model: &str,
    ) -> Result<BankStats, String> {
        let cnt = |tname: &'static str| async move {
            let tbl = self.q(tname);
            sqlx::query_scalar::<_, i64>(AssertSqlSafe(format!(
                "SELECT COUNT(*) FROM {tbl} WHERE bank = $1"
            )))
            .bind(bank)
            .fetch_one(&self.pool)
            .await
            .map_err(|e| format!("pg count {tname}: {e}"))
        };
        Ok(BankStats {
            bank: bank.to_owned(),
            backend: "postgres".to_owned(),
            embedding_model: embedding_model.to_owned(),
            working_count: cnt("nemo_working_memory").await?,
            episodic_count: cnt("nemo_episodic_memory").await?,
            facts_count: cnt("nemo_facts").await?,
            consolidated_facts_count: cnt("nemo_consolidated_facts").await?,
            triples_count: cnt("nemo_triples").await?,
            gists_count: cnt("nemo_gists").await?,
            graph_edges_count: cnt("nemo_graph_edges").await?,
            embeddings_count: cnt("nemo_memory_embeddings").await?,
            annotations_count: cnt("nemo_annotations").await?,
            scratchpad_count: cnt("nemo_scratchpad").await?,
        })
    }

    pub(crate) async fn diagnose(
        &self,
        expected_embedding_model: Option<&str>,
    ) -> Result<DiagnoseReport, String> {
        let mut checks = Vec::new();
        let mut all_ok = true;

        let ping: i32 = sqlx::query_scalar("SELECT 1")
            .fetch_one(&self.pool)
            .await
            .map_err(|e| format!("pg ping: {e}"))?;
        let ping_ok = ping == 1;
        all_ok &= ping_ok;
        checks.push(DiagnoseCheck {
            category: "db".into(),
            name: "connectivity".into(),
            status: if ping_ok { "OK" } else { "FAIL" }.into(),
            detail: format!("schema={}", self.schema),
        });

        let tables: HashSet<String> = sqlx::query_scalar(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = $1",
        )
        .bind(&self.schema)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("pg inspect tables: {e}"))?
        .into_iter()
        .collect();

        for &tbl in REQUIRED_TABLES {
            let present = tables.contains(tbl);
            all_ok &= present;
            checks.push(DiagnoseCheck {
                category: "schema".into(),
                name: format!("table:{tbl}"),
                status: if present { "OK" } else { "MISSING" }.into(),
                detail: String::new(),
            });
        }

        for &(tbl, req_cols) in REQUIRED_COLUMNS {
            if !tables.contains(tbl) {
                continue;
            }
            let present: HashSet<String> = sqlx::query_scalar(
                "SELECT column_name FROM information_schema.columns
                 WHERE table_schema = $1 AND table_name = $2",
            )
            .bind(&self.schema)
            .bind(tbl)
            .fetch_all(&self.pool)
            .await
            .map_err(|e| format!("pg inspect columns {tbl}: {e}"))?
            .into_iter()
            .collect();
            let missing: Vec<&str> = req_cols
                .iter()
                .copied()
                .filter(|c| !present.contains(*c))
                .collect();
            let col_ok = missing.is_empty();
            all_ok &= col_ok;
            checks.push(DiagnoseCheck {
                category: "schema".into(),
                name: format!("columns:{tbl}"),
                status: if col_ok { "OK" } else { "MISSING" }.into(),
                detail: if col_ok {
                    format!("{} columns", present.len())
                } else {
                    format!("missing={}", missing.join(","))
                },
            });
        }

        for tname in [
            "nemo_working_memory",
            "nemo_episodic_memory",
            "nemo_scratchpad",
            "nemo_triples",
            "nemo_annotations",
        ] {
            let tbl = self.q(tname);
            let count: i64 =
                sqlx::query_scalar(AssertSqlSafe(format!("SELECT COUNT(*) FROM {tbl}")))
                    .fetch_one(&self.pool)
                    .await
                    .unwrap_or(-1);
            checks.push(DiagnoseCheck {
                category: "counts".into(),
                name: format!("{tname}_count"),
                status: if count >= 0 { "OK" } else { "ERROR" }.into(),
                detail: count.to_string(),
            });
        }

        if let Some(expected) = expected_embedding_model {
            let tbl = self.q("nemo_memory_embeddings");
            let drift: i64 = sqlx::query_scalar(AssertSqlSafe(format!(
                "SELECT COUNT(*) FROM {tbl} WHERE model != $1"
            )))
            .bind(expected)
            .fetch_one(&self.pool)
            .await
            .unwrap_or(0);
            checks.push(DiagnoseCheck {
                category: "embeddings".into(),
                name: "model_drift".into(),
                status: if drift == 0 { "OK" } else { "WARN" }.into(),
                detail: format!("{drift} stale embeddings (expected model={expected})"),
            });
        }

        Ok(DiagnoseReport {
            backend: "postgres".to_owned(),
            ok: all_ok,
            checks,
        })
    }
}

fn parse_pg_connect_options(dsn: &str) -> Result<PgConnectOptions, String> {
    let trimmed = dsn.trim();
    if trimmed.starts_with("postgres://") || trimmed.starts_with("postgresql://") {
        return PgConnectOptions::from_str(trimmed)
            .map_err(|e| format!("parse postgres url ({}): {e}", redact_dsn(trimmed)));
    }
    let mut opts = PgConnectOptions::new();
    for pair in split_libpq_kv(trimmed)? {
        let (k, v) = pair;
        match k.to_ascii_lowercase().as_str() {
            "host" | "hostaddr" => opts = opts.host(&v),
            "port" => {
                let p: u16 = v
                    .parse()
                    .map_err(|e| format!("invalid postgres port {v:?}: {e}"))?;
                opts = opts.port(p);
            }
            "user" => opts = opts.username(&v),
            "password" => opts = opts.password(&v),
            "dbname" => opts = opts.database(&v),
            "sslmode" => {
                let mode = match v.to_ascii_lowercase().as_str() {
                    "disable" => PgSslMode::Disable,
                    "allow" => PgSslMode::Allow,
                    "prefer" => PgSslMode::Prefer,
                    "require" => PgSslMode::Require,
                    "verify-ca" => PgSslMode::VerifyCa,
                    "verify-full" => PgSslMode::VerifyFull,
                    other => return Err(format!("unsupported postgres sslmode {other:?}")),
                };
                opts = opts.ssl_mode(mode);
            }
            _ => {}
        }
    }
    Ok(opts)
}

fn split_libpq_kv(raw: &str) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    let chars: Vec<char> = raw.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let k_start = i;
        while i < chars.len() && chars[i] != '=' && !chars[i].is_whitespace() {
            i += 1;
        }
        let key: String = chars[k_start..i].iter().collect();
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() || chars[i] != '=' {
            return Err(format!("invalid libpq dsn near {key:?}"));
        }
        i += 1;
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        let val = if i < chars.len() && (chars[i] == '\'' || chars[i] == '"') {
            let quote = chars[i];
            i += 1;
            let mut buf = String::new();
            while i < chars.len() && chars[i] != quote {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 1;
                }
                buf.push(chars[i]);
                i += 1;
            }
            if i < chars.len() {
                i += 1;
            }
            buf
        } else {
            let v_start = i;
            while i < chars.len() && !chars[i].is_whitespace() {
                i += 1;
            }
            chars[v_start..i].iter().collect()
        };
        out.push((key, val));
    }
    Ok(out)
}

fn map_working_row(r: &PgRow) -> Result<WorkingMemoryRow, String> {
    let ver: String = r.get("veracity");
    let meta: String = r.get("metadata_json");
    Ok(WorkingMemoryRow {
        id: r.get("id"),
        bank: r.get("bank"),
        content: r.get("content"),
        source: r.get("source"),
        channel: r.get("channel"),
        memory_type: r.get("memory_type"),
        importance: r.get("importance"),
        veracity: Veracity::parse(&ver),
        metadata: parse_json_or_empty(&meta),
        created_at: r.get("created_at"),
        updated_at: r.get("updated_at"),
        consolidated_at: r.get("consolidated_at"),
        valid_until: r.get("valid_until"),
        superseded_by: r.get("superseded_by"),
    })
}

fn map_episodic_row(r: &PgRow) -> Result<EpisodicMemoryRow, String> {
    let ver: String = r.get("veracity");
    let sids: String = r.get("source_ids_json");
    let meta: String = r.get("metadata_json");
    Ok(EpisodicMemoryRow {
        id: r.get("id"),
        bank: r.get("bank"),
        content: r.get("content"),
        summary: r.get("summary"),
        source: r.get("source"),
        channel: r.get("channel"),
        tier: r.get("tier"),
        importance: r.get("importance"),
        veracity: Veracity::parse(&ver),
        source_ids: parse_string_vec(&sids),
        metadata: parse_json_or_empty(&meta),
        created_at: r.get("created_at"),
        updated_at: r.get("updated_at"),
        valid_until: r.get("valid_until"),
        superseded_by: r.get("superseded_by"),
    })
}

fn map_fact_row(r: &PgRow) -> FactRow {
    FactRow {
        id: r.get("id"),
        bank: r.get("bank"),
        source_memory_id: r.get("source_memory_id"),
        subject: r.get("subject"),
        predicate: r.get("predicate"),
        object: r.get("object"),
        content: r.get("content"),
        category: r.get("category"),
        confidence: r.get("confidence"),
        created_at: r.get("created_at"),
    }
}
