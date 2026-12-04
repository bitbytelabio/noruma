//! SQLite SQLx storage backend for `noruma-nemo` (WAL, `0700`/`0600` permissions, FTS5 full-text
//! indexes, transactional cascade deletes, and `PRAGMA integrity_check` diagnostics).

use std::collections::{HashMap, HashSet};
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _, PermissionsExt as _};
use std::path::Path;
use std::str::FromStr as _;
use std::time::Duration;

use sqlx::sqlite::{
    SqliteConnectOptions, SqliteJournalMode, SqlitePool, SqlitePoolOptions, SqliteRow,
    SqliteSynchronous,
};
use sqlx::{AssertSqlSafe, Row as _};

use crate::lexical::build_sqlite_fts_query;
use crate::types::{
    AnnotationRow, BankStats, ConsolidatedFactRow, DiagnoseCheck, DiagnoseReport, EmbeddingRow,
    EpisodicMemoryRow, ExtractedBundle, FactRow, GistRow, GraphEdgeRow, ScratchpadEntry, StoreKind,
    Veracity, WorkingMemoryRow,
};

use super::{
    REQUIRED_COLUMNS, REQUIRED_TABLES, parse_f32_vec, parse_json_or_empty, parse_string_vec,
};

const SQLITE_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS nemo_schema_version (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL
);
INSERT OR IGNORE INTO nemo_schema_version (id, version) VALUES (1, 1);

CREATE TABLE IF NOT EXISTS nemo_working_memory (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'session',
    channel TEXT NOT NULL DEFAULT 'default',
    memory_type TEXT NOT NULL DEFAULT 'note',
    importance REAL NOT NULL DEFAULT 0.5,
    veracity TEXT NOT NULL DEFAULT 'unknown',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    consolidated_at INTEGER DEFAULT NULL,
    valid_until INTEGER DEFAULT NULL,
    superseded_by TEXT DEFAULT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_working_bank_created ON nemo_working_memory(bank, created_at);
CREATE INDEX IF NOT EXISTS idx_nemo_working_bank_cons ON nemo_working_memory(bank, consolidated_at);

CREATE TABLE IF NOT EXISTS nemo_episodic_memory (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    content TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'consolidation',
    channel TEXT NOT NULL DEFAULT 'default',
    tier INTEGER NOT NULL DEFAULT 1,
    importance REAL NOT NULL DEFAULT 0.5,
    veracity TEXT NOT NULL DEFAULT 'inferred',
    source_ids_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    valid_until INTEGER DEFAULT NULL,
    superseded_by TEXT DEFAULT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_episodic_bank_tier ON nemo_episodic_memory(bank, tier, created_at);

CREATE TABLE IF NOT EXISTS nemo_memory_embeddings (
    bank TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    store_kind TEXT NOT NULL,
    model TEXT NOT NULL,
    dims INTEGER NOT NULL,
    embedding_json TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (bank, memory_id, store_kind)
);
CREATE INDEX IF NOT EXISTS idx_nemo_embeddings_bank_model ON nemo_memory_embeddings(bank, model);

CREATE TABLE IF NOT EXISTS nemo_facts (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT '',
    predicate TEXT NOT NULL DEFAULT '',
    object TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'fact',
    confidence REAL NOT NULL DEFAULT 0.7,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_facts_bank_src ON nemo_facts(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS nemo_consolidated_facts (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT '',
    predicate TEXT NOT NULL DEFAULT '',
    object TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.7,
    support_count INTEGER NOT NULL DEFAULT 1,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_cfacts_bank_src ON nemo_consolidated_facts(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS nemo_triples (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.7,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_triples_bank_src ON nemo_triples(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS nemo_preferences (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.7,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_prefs_bank_src ON nemo_preferences(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS nemo_instructions (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    rule TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'project',
    confidence REAL NOT NULL DEFAULT 0.7,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_insts_bank_src ON nemo_instructions(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS nemo_timelines (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    event_time TEXT NOT NULL,
    description TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_timelines_bank_src ON nemo_timelines(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS nemo_kg (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    source_memory_id TEXT NOT NULL,
    entity TEXT NOT NULL,
    entity_type TEXT NOT NULL DEFAULT 'entity',
    relation TEXT NOT NULL DEFAULT 'related_to',
    target TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_kg_bank_src ON nemo_kg(bank, source_memory_id);

CREATE TABLE IF NOT EXISTS nemo_gists (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    store_kind TEXT NOT NULL,
    participants_json TEXT NOT NULL DEFAULT '[]',
    locations_json TEXT NOT NULL DEFAULT '[]',
    time_scope TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_gists_bank_mem ON nemo_gists(bank, memory_id);

CREATE TABLE IF NOT EXISTS nemo_graph_edges (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    src_id TEXT NOT NULL,
    src_kind TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    dst_kind TEXT NOT NULL,
    edge_type TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_edges_bank_src ON nemo_graph_edges(bank, src_id);
CREATE INDEX IF NOT EXISTS idx_nemo_edges_bank_dst ON nemo_graph_edges(bank, dst_id);

CREATE TABLE IF NOT EXISTS nemo_annotations (
    id TEXT NOT NULL,
    bank TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (bank, id)
);
CREATE INDEX IF NOT EXISTS idx_nemo_annotations_bank_mem ON nemo_annotations(bank, memory_id);

CREATE TABLE IF NOT EXISTS nemo_scratchpad (
    bank TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (bank, key)
);

CREATE VIRTUAL TABLE IF NOT EXISTS nemo_working_fts USING fts5(
    bank UNINDEXED,
    memory_id UNINDEXED,
    content,
    tokenize = 'unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS nemo_episodic_fts USING fts5(
    bank UNINDEXED,
    memory_id UNINDEXED,
    content,
    tokenize = 'unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS nemo_facts_fts USING fts5(
    bank UNINDEXED,
    fact_id UNINDEXED,
    content,
    tokenize = 'unicode61'
);
"#;

#[derive(Clone)]
pub struct SqliteNemoStore {
    pool: SqlitePool,
}

impl SqliteNemoStore {
    pub(crate) async fn connect(
        path: Option<&Path>,
        url: Option<&str>,
        max_connections: u32,
        acquire_timeout: Duration,
        auto_migrate: bool,
    ) -> Result<Self, String> {
        let mut opts = if let Some(raw_url) = url {
            SqliteConnectOptions::from_str(raw_url)
                .map_err(|e| format!("parse sqlite url {raw_url:?}: {e}"))?
        } else if let Some(p) = path {
            prepare_sqlite_file(p)?;
            SqliteConnectOptions::new().filename(p)
        } else {
            SqliteConnectOptions::from_str("sqlite::memory:")
                .map_err(|e| format!("sqlite memory options: {e}"))?
        };

        let is_memory =
            url.is_some_and(|u| u.contains(":memory:")) || (url.is_none() && path.is_none());
        opts = opts
            .create_if_missing(true)
            .synchronous(SqliteSynchronous::Normal)
            .busy_timeout(Duration::from_secs(5));
        if !is_memory {
            opts = opts.journal_mode(SqliteJournalMode::Wal);
        }

        let pool = SqlitePoolOptions::new()
            .max_connections(if is_memory { 1 } else { max_connections })
            .acquire_timeout(acquire_timeout)
            .connect_with(opts)
            .await
            .map_err(|e| format!("open nemo sqlite: {e}"))?;

        #[cfg(unix)]
        if let Some(p) = path {
            let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o600));
        }

        Self::from_pool(pool, auto_migrate).await
    }

    pub(crate) async fn from_pool(pool: SqlitePool, auto_migrate: bool) -> Result<Self, String> {
        let store = Self { pool };
        if auto_migrate {
            store.init_schema().await?;
        }
        Ok(store)
    }

    async fn init_schema(&self) -> Result<(), String> {
        let mut conn = self
            .pool
            .acquire()
            .await
            .map_err(|e| format!("acquire sqlite conn for nemo schema: {e}"))?;
        sqlx::raw_sql(SQLITE_SCHEMA_SQL)
            .execute(&mut *conn)
            .await
            .map_err(|e| format!("init nemo sqlite schema: {e}"))?;
        Ok(())
    }

    pub(crate) async fn insert_working(&self, row: &WorkingMemoryRow) -> Result<(), String> {
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("begin tx insert_working: {e}"))?;
        let meta = serde_json::to_string(&row.metadata).unwrap_or_else(|_| "{}".to_owned());
        sqlx::query(
            "INSERT OR REPLACE INTO nemo_working_memory
             (id, bank, content, source, channel, memory_type, importance, veracity, metadata_json,
              created_at, updated_at, consolidated_at, valid_until, superseded_by)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
        )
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
        .execute(&mut *tx)
        .await
        .map_err(|e| format!("insert working memory: {e}"))?;

        sqlx::query("DELETE FROM nemo_working_fts WHERE bank = ?1 AND memory_id = ?2")
            .bind(&row.bank)
            .bind(&row.id)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("delete working fts: {e}"))?;
        sqlx::query("INSERT INTO nemo_working_fts (bank, memory_id, content) VALUES (?1, ?2, ?3)")
            .bind(&row.bank)
            .bind(&row.id)
            .bind(&row.content)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("insert working fts: {e}"))?;

        tx.commit()
            .await
            .map_err(|e| format!("commit insert_working: {e}"))
    }

    pub(crate) async fn get_working(
        &self,
        bank: &str,
        id: &str,
    ) -> Result<Option<WorkingMemoryRow>, String> {
        let row = sqlx::query(
            "SELECT id, bank, content, source, channel, memory_type, importance, veracity,
                    metadata_json, created_at, updated_at, consolidated_at, valid_until, superseded_by
             FROM nemo_working_memory WHERE bank = ?1 AND id = ?2",
        )
        .bind(bank)
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| format!("get working memory: {e}"))?;
        row.as_ref().map(map_working_row).transpose()
    }

    pub(crate) async fn list_working(
        &self,
        bank: &str,
        include_invalidated: bool,
        channel: Option<&str>,
    ) -> Result<Vec<WorkingMemoryRow>, String> {
        let mut sql = String::from(
            "SELECT id, bank, content, source, channel, memory_type, importance, veracity,
                    metadata_json, created_at, updated_at, consolidated_at, valid_until, superseded_by
             FROM nemo_working_memory WHERE bank = ?1",
        );
        if !include_invalidated {
            sql.push_str(" AND valid_until IS NULL");
        }
        if channel.is_some() {
            sql.push_str(" AND channel = ?2");
        }
        sql.push_str(" ORDER BY created_at DESC");

        let mut q = sqlx::query(AssertSqlSafe(sql)).bind(bank);
        if let Some(ch) = channel {
            q = q.bind(ch);
        }
        let rows = q
            .fetch_all(&self.pool)
            .await
            .map_err(|e| format!("list working memory: {e}"))?;
        rows.iter().map(map_working_row).collect()
    }

    pub(crate) async fn list_unconsolidated_working(
        &self,
        bank: &str,
        older_than_ms: Option<i64>,
    ) -> Result<Vec<WorkingMemoryRow>, String> {
        let rows = if let Some(cutoff) = older_than_ms {
            sqlx::query(
                "SELECT id, bank, content, source, channel, memory_type, importance, veracity,
                        metadata_json, created_at, updated_at, consolidated_at, valid_until, superseded_by
                 FROM nemo_working_memory
                 WHERE bank = ?1 AND consolidated_at IS NULL AND valid_until IS NULL AND created_at <= ?2
                 ORDER BY created_at ASC",
            )
            .bind(bank)
            .bind(cutoff)
            .fetch_all(&self.pool)
            .await
        } else {
            sqlx::query(
                "SELECT id, bank, content, source, channel, memory_type, importance, veracity,
                        metadata_json, created_at, updated_at, consolidated_at, valid_until, superseded_by
                 FROM nemo_working_memory
                 WHERE bank = ?1 AND consolidated_at IS NULL AND valid_until IS NULL
                 ORDER BY created_at ASC",
            )
            .bind(bank)
            .fetch_all(&self.pool)
            .await
        }
        .map_err(|e| format!("list unconsolidated working: {e}"))?;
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
        let new_content = content.unwrap_or(&existing.content);
        let new_imp = importance.unwrap_or(existing.importance);
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("begin tx update_working: {e}"))?;
        let res = sqlx::query(
            "UPDATE nemo_working_memory SET content = ?1, importance = ?2, updated_at = ?3
             WHERE bank = ?4 AND id = ?5",
        )
        .bind(new_content)
        .bind(new_imp)
        .bind(updated_at)
        .bind(bank)
        .bind(id)
        .execute(&mut *tx)
        .await
        .map_err(|e| format!("update working memory: {e}"))?;

        if content.is_some() {
            sqlx::query("DELETE FROM nemo_working_fts WHERE bank = ?1 AND memory_id = ?2")
                .bind(bank)
                .bind(id)
                .execute(&mut *tx)
                .await
                .map_err(|e| format!("delete working fts: {e}"))?;
            sqlx::query(
                "INSERT INTO nemo_working_fts (bank, memory_id, content) VALUES (?1, ?2, ?3)",
            )
            .bind(bank)
            .bind(id)
            .bind(new_content)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("reinsert working fts: {e}"))?;
        }
        tx.commit()
            .await
            .map_err(|e| format!("commit update_working: {e}"))?;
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
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("begin tx mark_working_consolidated: {e}"))?;
        for id in ids {
            sqlx::query(
                "UPDATE nemo_working_memory SET consolidated_at = ?1 WHERE bank = ?2 AND id = ?3",
            )
            .bind(consolidated_at)
            .bind(bank)
            .bind(id)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("mark working consolidated: {e}"))?;
        }
        tx.commit()
            .await
            .map_err(|e| format!("commit mark_working_consolidated: {e}"))
    }

    pub(crate) async fn invalidate_working(
        &self,
        bank: &str,
        id: &str,
        valid_until: i64,
        replacement_id: Option<&str>,
    ) -> Result<bool, String> {
        let res = sqlx::query(
            "UPDATE nemo_working_memory SET valid_until = ?1, superseded_by = ?2, updated_at = ?1
             WHERE bank = ?3 AND id = ?4",
        )
        .bind(valid_until)
        .bind(replacement_id)
        .bind(bank)
        .bind(id)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("invalidate working: {e}"))?;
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
            .map_err(|e| format!("begin tx forget_working: {e}"))?;
        let deleted = delete_working_cascade_tx(&mut tx, bank, id).await?;
        tx.commit()
            .await
            .map_err(|e| format!("commit forget_working: {e}"))?;
        Ok(deleted)
    }

    pub(crate) async fn trim_expired_working(
        &self,
        bank: &str,
        cutoff_ms: i64,
    ) -> Result<usize, String> {
        let ids: Vec<String> = sqlx::query_scalar(
            "SELECT id FROM nemo_working_memory
             WHERE bank = ?1 AND consolidated_at IS NOT NULL AND created_at < ?2 AND veracity != 'imported'",
        )
        .bind(bank)
        .bind(cutoff_ms)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("select expired working: {e}"))?;
        if ids.is_empty() {
            return Ok(0);
        }
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("begin tx trim_expired: {e}"))?;
        let mut removed = 0usize;
        for id in &ids {
            if delete_working_cascade_tx(&mut tx, bank, id).await? {
                removed += 1;
            }
        }
        tx.commit()
            .await
            .map_err(|e| format!("commit trim_expired: {e}"))?;
        Ok(removed)
    }

    pub(crate) async fn fts_search_working(
        &self,
        bank: &str,
        query: &str,
        synonyms: &HashMap<String, Vec<String>>,
        limit: usize,
    ) -> Result<Vec<(String, f64)>, String> {
        let Some(fts_q) = build_sqlite_fts_query(query, synonyms) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query(
            "SELECT nemo_working_fts.memory_id AS memory_id, bm25(nemo_working_fts) AS rank
             FROM nemo_working_fts
             JOIN nemo_working_memory m
               ON m.bank = nemo_working_fts.bank AND m.id = nemo_working_fts.memory_id
             WHERE nemo_working_fts.bank = ?1
               AND m.valid_until IS NULL
               AND nemo_working_fts MATCH ?2
             ORDER BY rank ASC
             LIMIT ?3",
        )
        .bind(bank)
        .bind(&fts_q)
        .bind(i64::try_from(limit).unwrap_or(64))
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("fts search working: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let id: String = r.get("memory_id");
                let bm25: f64 = r.get("rank");
                // SQLite bm25() returns negative scores (more negative = better match).
                (id, (-bm25).max(0.0))
            })
            .collect())
    }

    pub(crate) async fn insert_episodic(&self, row: &EpisodicMemoryRow) -> Result<(), String> {
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("begin tx insert_episodic: {e}"))?;
        let src_ids = serde_json::to_string(&row.source_ids).unwrap_or_else(|_| "[]".to_owned());
        let meta = serde_json::to_string(&row.metadata).unwrap_or_else(|_| "{}".to_owned());
        sqlx::query(
            "INSERT OR REPLACE INTO nemo_episodic_memory
             (id, bank, content, summary, source, channel, tier, importance, veracity,
              source_ids_json, metadata_json, created_at, updated_at, valid_until, superseded_by)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
        )
        .bind(&row.id)
        .bind(&row.bank)
        .bind(&row.content)
        .bind(&row.summary)
        .bind(&row.source)
        .bind(&row.channel)
        .bind(row.tier)
        .bind(row.importance)
        .bind(row.veracity.as_str())
        .bind(&src_ids)
        .bind(&meta)
        .bind(row.created_at)
        .bind(row.updated_at)
        .bind(row.valid_until)
        .bind(&row.superseded_by)
        .execute(&mut *tx)
        .await
        .map_err(|e| format!("insert episodic: {e}"))?;

        sqlx::query("DELETE FROM nemo_episodic_fts WHERE bank = ?1 AND memory_id = ?2")
            .bind(&row.bank)
            .bind(&row.id)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("delete episodic fts: {e}"))?;
        let fts_text = if row.summary.is_empty() {
            row.content.clone()
        } else {
            format!("{}\n{}", row.summary, row.content)
        };
        sqlx::query("INSERT INTO nemo_episodic_fts (bank, memory_id, content) VALUES (?1, ?2, ?3)")
            .bind(&row.bank)
            .bind(&row.id)
            .bind(&fts_text)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("insert episodic fts: {e}"))?;
        tx.commit()
            .await
            .map_err(|e| format!("commit insert_episodic: {e}"))
    }

    pub(crate) async fn get_episodic(
        &self,
        bank: &str,
        id: &str,
    ) -> Result<Option<EpisodicMemoryRow>, String> {
        let row = sqlx::query(
            "SELECT id, bank, content, summary, source, channel, tier, importance, veracity,
                    source_ids_json, metadata_json, created_at, updated_at, valid_until, superseded_by
             FROM nemo_episodic_memory WHERE bank = ?1 AND id = ?2",
        )
        .bind(bank)
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| format!("get episodic: {e}"))?;
        row.as_ref().map(map_episodic_row).transpose()
    }

    pub(crate) async fn list_episodic(
        &self,
        bank: &str,
        include_invalidated: bool,
        channel: Option<&str>,
    ) -> Result<Vec<EpisodicMemoryRow>, String> {
        let mut sql = String::from(
            "SELECT id, bank, content, summary, source, channel, tier, importance, veracity,
                    source_ids_json, metadata_json, created_at, updated_at, valid_until, superseded_by
             FROM nemo_episodic_memory WHERE bank = ?1",
        );
        if !include_invalidated {
            sql.push_str(" AND valid_until IS NULL");
        }
        if channel.is_some() {
            sql.push_str(" AND channel = ?2");
        }
        sql.push_str(" ORDER BY created_at DESC");

        let mut q = sqlx::query(AssertSqlSafe(sql)).bind(bank);
        if let Some(ch) = channel {
            q = q.bind(ch);
        }
        let rows = q
            .fetch_all(&self.pool)
            .await
            .map_err(|e| format!("list episodic: {e}"))?;
        rows.iter().map(map_episodic_row).collect()
    }

    pub(crate) async fn invalidate_episodic(
        &self,
        bank: &str,
        id: &str,
        valid_until: i64,
        replacement_id: Option<&str>,
    ) -> Result<bool, String> {
        let res = sqlx::query(
            "UPDATE nemo_episodic_memory SET valid_until = ?1, superseded_by = ?2, updated_at = ?1
             WHERE bank = ?3 AND id = ?4",
        )
        .bind(valid_until)
        .bind(replacement_id)
        .bind(bank)
        .bind(id)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("invalidate episodic: {e}"))?;
        Ok(res.rows_affected() > 0)
    }

    pub(crate) async fn age_episodic_tiers(
        &self,
        bank: &str,
        tier2_cutoff_ms: i64,
        tier3_cutoff_ms: i64,
    ) -> Result<usize, String> {
        let r3 = sqlx::query(
            "UPDATE nemo_episodic_memory SET tier = 3
             WHERE bank = ?1 AND valid_until IS NULL AND tier < 3 AND created_at <= ?2",
        )
        .bind(bank)
        .bind(tier3_cutoff_ms)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("age episodic tier 3: {e}"))?;
        let r2 = sqlx::query(
            "UPDATE nemo_episodic_memory SET tier = 2
             WHERE bank = ?1 AND valid_until IS NULL AND tier < 2 AND created_at <= ?2",
        )
        .bind(bank)
        .bind(tier2_cutoff_ms)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("age episodic tier 2: {e}"))?;
        Ok(usize::try_from(r2.rows_affected() + r3.rows_affected()).unwrap_or(0))
    }

    pub(crate) async fn fts_search_episodic(
        &self,
        bank: &str,
        query: &str,
        synonyms: &HashMap<String, Vec<String>>,
        limit: usize,
    ) -> Result<Vec<(String, f64)>, String> {
        let Some(fts_q) = build_sqlite_fts_query(query, synonyms) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query(
            "SELECT nemo_episodic_fts.memory_id AS memory_id, bm25(nemo_episodic_fts) AS rank
             FROM nemo_episodic_fts
             JOIN nemo_episodic_memory m
               ON m.bank = nemo_episodic_fts.bank AND m.id = nemo_episodic_fts.memory_id
             WHERE nemo_episodic_fts.bank = ?1
               AND m.valid_until IS NULL
               AND nemo_episodic_fts MATCH ?2
             ORDER BY rank ASC
             LIMIT ?3",
        )
        .bind(bank)
        .bind(&fts_q)
        .bind(i64::try_from(limit).unwrap_or(64))
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("fts search episodic: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let id: String = r.get("memory_id");
                let bm25: f64 = r.get("rank");
                (id, (-bm25).max(0.0))
            })
            .collect())
    }

    pub(crate) async fn upsert_embedding(&self, row: &EmbeddingRow) -> Result<(), String> {
        let json = serde_json::to_string(&row.vector).unwrap_or_else(|_| "[]".to_owned());
        sqlx::query(
            "INSERT OR REPLACE INTO nemo_memory_embeddings
             (bank, memory_id, store_kind, model, dims, embedding_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        )
        .bind(&row.bank)
        .bind(&row.memory_id)
        .bind(row.store_kind.as_str())
        .bind(&row.model)
        .bind(row.dims)
        .bind(&json)
        .bind(row.updated_at)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("upsert embedding: {e}"))?;
        Ok(())
    }

    pub(crate) async fn list_embeddings(&self, bank: &str) -> Result<Vec<EmbeddingRow>, String> {
        let rows = sqlx::query(
            "SELECT bank, memory_id, store_kind, model, dims, embedding_json, updated_at
             FROM nemo_memory_embeddings WHERE bank = ?1",
        )
        .bind(bank)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("list embeddings: {e}"))?;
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
        let rows = sqlx::query(
            "SELECT memory_id, store_kind FROM nemo_memory_embeddings
             WHERE bank = ?1 AND model != ?2",
        )
        .bind(bank)
        .bind(expected_model)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("list mismatched embeddings: {e}"))?;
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
            .map_err(|e| format!("begin tx insert_extracted_bundle: {e}"))?;

        for f in &bundle.facts {
            sqlx::query(
                "INSERT OR REPLACE INTO nemo_facts
                 (id, bank, source_memory_id, subject, predicate, object, content, category, confidence, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            )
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
            .map_err(|e| format!("insert fact: {e}"))?;

            sqlx::query("DELETE FROM nemo_facts_fts WHERE bank = ?1 AND fact_id = ?2")
                .bind(bank)
                .bind(&f.id)
                .execute(&mut *tx)
                .await
                .map_err(|e| format!("delete fact fts: {e}"))?;
            sqlx::query("INSERT INTO nemo_facts_fts (bank, fact_id, content) VALUES (?1, ?2, ?3)")
                .bind(bank)
                .bind(&f.id)
                .bind(&f.content)
                .execute(&mut *tx)
                .await
                .map_err(|e| format!("insert fact fts: {e}"))?;
        }
        for t in &bundle.triples {
            sqlx::query(
                "INSERT OR REPLACE INTO nemo_triples
                 (id, bank, source_memory_id, subject, predicate, object, confidence, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            )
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
            .map_err(|e| format!("insert triple: {e}"))?;
        }
        for p in &bundle.preferences {
            sqlx::query(
                "INSERT OR REPLACE INTO nemo_preferences
                 (id, bank, source_memory_id, key, value, confidence, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )
            .bind(&p.id)
            .bind(bank)
            .bind(&p.source_memory_id)
            .bind(&p.key)
            .bind(&p.value)
            .bind(p.confidence)
            .bind(p.created_at)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("insert preference: {e}"))?;
        }
        for inst in &bundle.instructions {
            sqlx::query(
                "INSERT OR REPLACE INTO nemo_instructions
                 (id, bank, source_memory_id, rule, scope, confidence, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )
            .bind(&inst.id)
            .bind(bank)
            .bind(&inst.source_memory_id)
            .bind(&inst.rule)
            .bind(&inst.scope)
            .bind(inst.confidence)
            .bind(inst.created_at)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("insert instruction: {e}"))?;
        }
        for tl in &bundle.timelines {
            sqlx::query(
                "INSERT OR REPLACE INTO nemo_timelines
                 (id, bank, source_memory_id, event_time, description, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )
            .bind(&tl.id)
            .bind(bank)
            .bind(&tl.source_memory_id)
            .bind(&tl.event_time)
            .bind(&tl.description)
            .bind(tl.created_at)
            .execute(&mut *tx)
            .await
            .map_err(|e| format!("insert timeline: {e}"))?;
        }
        for kg in &bundle.kg {
            sqlx::query(
                "INSERT OR REPLACE INTO nemo_kg
                 (id, bank, source_memory_id, entity, entity_type, relation, target, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            )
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
            .map_err(|e| format!("insert kg: {e}"))?;
        }

        tx.commit()
            .await
            .map_err(|e| format!("commit insert_extracted_bundle: {e}"))
    }

    pub(crate) async fn get_fact(&self, bank: &str, id: &str) -> Result<Option<FactRow>, String> {
        let row = sqlx::query(
            "SELECT id, bank, source_memory_id, subject, predicate, object, content, category, confidence, created_at
             FROM nemo_facts WHERE bank = ?1 AND id = ?2",
        )
        .bind(bank)
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| format!("get fact: {e}"))?;
        Ok(row.map(|r| map_fact_row(&r)))
    }

    pub(crate) async fn list_facts(&self, bank: &str) -> Result<Vec<FactRow>, String> {
        let rows = sqlx::query(
            "SELECT id, bank, source_memory_id, subject, predicate, object, content, category, confidence, created_at
             FROM nemo_facts WHERE bank = ?1 ORDER BY created_at DESC",
        )
        .bind(bank)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("list facts: {e}"))?;
        Ok(rows.iter().map(map_fact_row).collect())
    }

    pub(crate) async fn fts_search_facts(
        &self,
        bank: &str,
        query: &str,
        synonyms: &HashMap<String, Vec<String>>,
        limit: usize,
    ) -> Result<Vec<(String, f64)>, String> {
        let Some(fts_q) = build_sqlite_fts_query(query, synonyms) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query(
            "SELECT fact_id, bm25(nemo_facts_fts) AS rank
             FROM nemo_facts_fts
             WHERE bank = ?1 AND nemo_facts_fts MATCH ?2
             ORDER BY rank ASC
             LIMIT ?3",
        )
        .bind(bank)
        .bind(&fts_q)
        .bind(i64::try_from(limit).unwrap_or(64))
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("fts search facts: {e}"))?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let id: String = r.get("fact_id");
                let bm25: f64 = r.get("rank");
                (id, (-bm25).max(0.0))
            })
            .collect())
    }

    pub(crate) async fn upsert_consolidated_fact(
        &self,
        row: &ConsolidatedFactRow,
    ) -> Result<(), String> {
        sqlx::query(
            "INSERT OR REPLACE INTO nemo_consolidated_facts
             (id, bank, source_memory_id, subject, predicate, object, content, confidence, support_count, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
        )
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
        .map_err(|e| format!("upsert consolidated fact: {e}"))?;
        Ok(())
    }

    pub(crate) async fn list_consolidated_facts(
        &self,
        bank: &str,
    ) -> Result<Vec<ConsolidatedFactRow>, String> {
        let rows = sqlx::query(
            "SELECT id, bank, source_memory_id, subject, predicate, object, content, confidence, support_count, updated_at
             FROM nemo_consolidated_facts WHERE bank = ?1 ORDER BY updated_at DESC",
        )
        .bind(bank)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("list consolidated facts: {e}"))?;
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
        let parts = serde_json::to_string(&row.participants).unwrap_or_else(|_| "[]".to_owned());
        let locs = serde_json::to_string(&row.locations).unwrap_or_else(|_| "[]".to_owned());
        sqlx::query(
            "INSERT OR REPLACE INTO nemo_gists
             (id, bank, memory_id, store_kind, participants_json, locations_json, time_scope, summary, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        )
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
        .map_err(|e| format!("insert gist: {e}"))?;
        Ok(())
    }

    pub(crate) async fn insert_graph_edges(&self, edges: &[GraphEdgeRow]) -> Result<(), String> {
        if edges.is_empty() {
            return Ok(());
        }
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("begin tx insert_graph_edges: {e}"))?;
        for e in edges {
            let meta = serde_json::to_string(&e.metadata).unwrap_or_else(|_| "{}".to_owned());
            sqlx::query(
                "INSERT OR REPLACE INTO nemo_graph_edges
                 (id, bank, src_id, src_kind, dst_id, dst_kind, edge_type, weight, metadata_json, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            )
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
            .map_err(|err| format!("insert graph edge: {err}"))?;
        }
        tx.commit()
            .await
            .map_err(|e| format!("commit insert_graph_edges: {e}"))
    }

    pub(crate) async fn list_gists(&self, bank: &str) -> Result<Vec<GistRow>, String> {
        let rows = sqlx::query(
            "SELECT id, bank, memory_id, store_kind, participants_json, locations_json, time_scope, summary, created_at
             FROM nemo_gists WHERE bank = ?1 ORDER BY created_at DESC",
        )
        .bind(bank)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("list gists: {e}"))?;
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
        let ph: String = (0..node_ids.len())
            .map(|i| format!("?{}", i + 2))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT id, bank, src_id, src_kind, dst_id, dst_kind, edge_type, weight, metadata_json, created_at
             FROM nemo_graph_edges
             WHERE bank = ?1 AND (src_id IN ({ph}) OR dst_id IN ({ph}))"
        );
        let mut q = sqlx::query(AssertSqlSafe(sql)).bind(bank);
        for id in node_ids {
            q = q.bind(id);
        }
        let rows = q
            .fetch_all(&self.pool)
            .await
            .map_err(|e| format!("fetch edges: {e}"))?;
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
        sqlx::query(
            "INSERT OR REPLACE INTO nemo_annotations (id, bank, memory_id, key, value, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )
        .bind(&row.id)
        .bind(&row.bank)
        .bind(&row.memory_id)
        .bind(&row.key)
        .bind(&row.value)
        .bind(row.created_at)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("insert annotation: {e}"))?;
        Ok(())
    }

    pub(crate) async fn list_annotations(&self, bank: &str) -> Result<Vec<AnnotationRow>, String> {
        let rows = sqlx::query(
            "SELECT id, bank, memory_id, key, value, created_at
             FROM nemo_annotations WHERE bank = ?1 ORDER BY created_at DESC",
        )
        .bind(bank)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("list annotations: {e}"))?;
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
        let row = sqlx::query(
            "SELECT bank, key, value, updated_at FROM nemo_scratchpad WHERE bank = ?1 AND key = ?2",
        )
        .bind(bank)
        .bind(key)
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| format!("scratchpad read: {e}"))?;
        Ok(row.map(|r| ScratchpadEntry {
            bank: r.get("bank"),
            key: r.get("key"),
            value: r.get("value"),
            updated_at: r.get("updated_at"),
        }))
    }

    pub(crate) async fn list_scratchpad(&self, bank: &str) -> Result<Vec<ScratchpadEntry>, String> {
        let rows = sqlx::query(
            "SELECT bank, key, value, updated_at
             FROM nemo_scratchpad WHERE bank = ?1 ORDER BY key ASC",
        )
        .bind(bank)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("list scratchpad: {e}"))?;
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
        sqlx::query(
            "INSERT OR REPLACE INTO nemo_scratchpad (bank, key, value, updated_at)
             VALUES (?1, ?2, ?3, ?4)",
        )
        .bind(&entry.bank)
        .bind(&entry.key)
        .bind(&entry.value)
        .bind(entry.updated_at)
        .execute(&self.pool)
        .await
        .map_err(|e| format!("scratchpad write: {e}"))?;
        Ok(())
    }

    pub(crate) async fn scratchpad_clear(
        &self,
        bank: &str,
        key: Option<&str>,
    ) -> Result<usize, String> {
        let res = if let Some(k) = key {
            sqlx::query("DELETE FROM nemo_scratchpad WHERE bank = ?1 AND key = ?2")
                .bind(bank)
                .bind(k)
                .execute(&self.pool)
                .await
        } else {
            sqlx::query("DELETE FROM nemo_scratchpad WHERE bank = ?1")
                .bind(bank)
                .execute(&self.pool)
                .await
        }
        .map_err(|e| format!("scratchpad clear: {e}"))?;
        Ok(usize::try_from(res.rows_affected()).unwrap_or(0))
    }

    pub(crate) async fn list_banks(&self) -> Result<Vec<String>, String> {
        let rows: Vec<String> = sqlx::query_scalar(
            "SELECT DISTINCT bank FROM nemo_working_memory
             UNION SELECT DISTINCT bank FROM nemo_episodic_memory
             UNION SELECT DISTINCT bank FROM nemo_scratchpad
             ORDER BY bank ASC",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(|e| format!("list banks: {e}"))?;
        Ok(rows)
    }

    pub(crate) async fn clear_bank(&self, bank: &str) -> Result<(), String> {
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| format!("begin tx clear_bank: {e}"))?;
        for tbl in [
            "nemo_working_fts",
            "nemo_episodic_fts",
            "nemo_facts_fts",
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
            sqlx::query(AssertSqlSafe(format!("DELETE FROM {tbl} WHERE bank = ?1")))
                .bind(bank)
                .execute(&mut *tx)
                .await
                .map_err(|e| format!("clear {tbl}: {e}"))?;
        }
        tx.commit()
            .await
            .map_err(|e| format!("commit clear_bank: {e}"))
    }

    pub(crate) async fn stats(
        &self,
        bank: &str,
        embedding_model: &str,
    ) -> Result<BankStats, String> {
        let cnt = |tbl: &'static str| async move {
            sqlx::query_scalar::<_, i64>(AssertSqlSafe(format!(
                "SELECT COUNT(*) FROM {tbl} WHERE bank = ?1"
            )))
            .bind(bank)
            .fetch_one(&self.pool)
            .await
            .map_err(|e| format!("count {tbl}: {e}"))
        };
        Ok(BankStats {
            bank: bank.to_owned(),
            backend: "sqlite".to_owned(),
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

        let integrity: String = sqlx::query_scalar("PRAGMA integrity_check")
            .fetch_one(&self.pool)
            .await
            .map_err(|e| format!("sqlite integrity_check: {e}"))?;
        let int_ok = integrity.eq_ignore_ascii_case("ok");
        all_ok &= int_ok;
        checks.push(DiagnoseCheck {
            category: "db".into(),
            name: "integrity_check".into(),
            status: if int_ok { "OK" } else { "FAIL" }.into(),
            detail: integrity,
        });

        let tables: HashSet<String> =
            sqlx::query_scalar("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")
                .fetch_all(&self.pool)
                .await
                .map_err(|e| format!("inspect sqlite tables: {e}"))?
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
            let rows = sqlx::query(AssertSqlSafe(format!("PRAGMA table_info({tbl})")))
                .fetch_all(&self.pool)
                .await
                .map_err(|e| format!("inspect columns {tbl}: {e}"))?;
            let present: HashSet<String> = rows.into_iter().map(|r| r.get("name")).collect();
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

        for tbl in [
            "nemo_working_memory",
            "nemo_episodic_memory",
            "nemo_scratchpad",
            "nemo_triples",
            "nemo_annotations",
        ] {
            let count: i64 =
                sqlx::query_scalar(AssertSqlSafe(format!("SELECT COUNT(*) FROM {tbl}")))
                    .fetch_one(&self.pool)
                    .await
                    .unwrap_or(-1);
            checks.push(DiagnoseCheck {
                category: "counts".into(),
                name: format!("{tbl}_count"),
                status: if count >= 0 { "OK" } else { "ERROR" }.into(),
                detail: count.to_string(),
            });
        }

        if let Some(expected) = expected_embedding_model {
            let drift: i64 =
                sqlx::query_scalar("SELECT COUNT(*) FROM nemo_memory_embeddings WHERE model != ?1")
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
            backend: "sqlite".to_owned(),
            ok: all_ok,
            checks,
        })
    }
}

async fn delete_working_cascade_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    bank: &str,
    id: &str,
) -> Result<bool, String> {
    let res = sqlx::query("DELETE FROM nemo_working_memory WHERE bank = ?1 AND id = ?2")
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("delete working memory: {e}"))?;
    if res.rows_affected() == 0 {
        return Ok(false);
    }

    sqlx::query("DELETE FROM nemo_working_fts WHERE bank = ?1 AND memory_id = ?2")
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("cascade working fts: {e}"))?;

    sqlx::query(
        "DELETE FROM nemo_memory_embeddings WHERE bank = ?1 AND memory_id = ?2 AND store_kind = 'working'",
    )
    .bind(bank)
    .bind(id)
    .execute(&mut **tx)
    .await
    .map_err(|e| format!("cascade embeddings: {e}"))?;

    // Delete facts FTS entries belonging to this working memory before deleting fact rows.
    let fact_ids: Vec<String> =
        sqlx::query_scalar("SELECT id FROM nemo_facts WHERE bank = ?1 AND source_memory_id = ?2")
            .bind(bank)
            .bind(id)
            .fetch_all(&mut **tx)
            .await
            .map_err(|e| format!("select cascade fact ids: {e}"))?;
    for fid in &fact_ids {
        sqlx::query("DELETE FROM nemo_facts_fts WHERE bank = ?1 AND fact_id = ?2")
            .bind(bank)
            .bind(fid)
            .execute(&mut **tx)
            .await
            .map_err(|e| format!("cascade facts fts: {e}"))?;
    }

    for tbl in [
        "nemo_facts",
        "nemo_consolidated_facts",
        "nemo_triples",
        "nemo_preferences",
        "nemo_instructions",
        "nemo_timelines",
        "nemo_kg",
    ] {
        sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM {tbl} WHERE bank = ?1 AND source_memory_id = ?2"
        )))
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("cascade {tbl}: {e}"))?;
    }

    let gist_ids: Vec<String> =
        sqlx::query_scalar("SELECT id FROM nemo_gists WHERE bank = ?1 AND memory_id = ?2")
            .bind(bank)
            .bind(id)
            .fetch_all(&mut **tx)
            .await
            .map_err(|e| format!("select cascade gist ids: {e}"))?;
    for gid in &gist_ids {
        sqlx::query(
            "DELETE FROM nemo_graph_edges WHERE bank = ?1 AND (src_id = ?2 OR dst_id = ?2)",
        )
        .bind(bank)
        .bind(gid)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("cascade gist edges: {e}"))?;
    }

    sqlx::query("DELETE FROM nemo_gists WHERE bank = ?1 AND memory_id = ?2")
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("cascade gists: {e}"))?;

    sqlx::query("DELETE FROM nemo_graph_edges WHERE bank = ?1 AND (src_id = ?2 OR dst_id = ?2)")
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("cascade memory edges: {e}"))?;

    sqlx::query("DELETE FROM nemo_annotations WHERE bank = ?1 AND memory_id = ?2")
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(|e| format!("cascade annotations: {e}"))?;

    Ok(true)
}

fn prepare_sqlite_file(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        #[cfg(unix)]
        {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        #[cfg(not(unix))]
        {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    if !path.exists() {
        #[cfg(unix)]
        {
            fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(false)
                .mode(0o600)
                .open(path)
                .map_err(|e| format!("create {}: {e}", path.display()))?;
        }
        #[cfg(not(unix))]
        {
            fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(false)
                .open(path)
                .map_err(|e| format!("create {}: {e}", path.display()))?;
        }
    }
    Ok(())
}

fn map_working_row(r: &SqliteRow) -> Result<WorkingMemoryRow, String> {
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

fn map_episodic_row(r: &SqliteRow) -> Result<EpisodicMemoryRow, String> {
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

fn map_fact_row(r: &SqliteRow) -> FactRow {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{ep, wm};

    #[tokio::test]
    async fn sqlite_connect_none_none_is_in_memory_and_fts_filters_invalidated() {
        let store = SqliteNemoStore::connect(None, None, 5, Duration::from_secs(5), true)
            .await
            .expect("in-memory connect");
        let w1 = wm("w1", "b", "walrus telemetry active", 100);
        let w2 = wm("w2", "b", "walrus telemetry stale", 100);
        store.insert_working(&w1).await.unwrap();
        store.insert_working(&w2).await.unwrap();
        store
            .invalidate_working("b", "w2", 200, Some("w1"))
            .await
            .unwrap();

        let hits = store
            .fts_search_working("b", "walrus", &HashMap::new(), 10)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, "w1");

        let e1 = ep("e1", "b", "narwhal episode active", 1, 100);
        let e2 = ep("e2", "b", "narwhal episode stale", 1, 100);
        store.insert_episodic(&e1).await.unwrap();
        store.insert_episodic(&e2).await.unwrap();
        store
            .invalidate_episodic("b", "e2", 200, Some("e1"))
            .await
            .unwrap();

        let ehits = store
            .fts_search_episodic("b", "narwhal", &HashMap::new(), 10)
            .await
            .unwrap();
        assert_eq!(ehits.len(), 1);
        assert_eq!(ehits[0].0, "e1");
    }
}
