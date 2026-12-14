//! SQLite backend: WAL journal, `BEGIN IMMEDIATE` appends so concurrent writers on one file
//! queue on the write lock instead of failing their read-then-write transaction.

use std::fs;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _};
use std::path::Path;
use std::time::Duration;

use sqlx::AssertSqlSafe;
use sqlx::sqlite::{
    SqliteConnectOptions, SqliteJournalMode, SqlitePool, SqlitePoolOptions, SqliteSynchronous,
};
use tokio::runtime::Handle;

use super::{Head, HeadTuple, Row, advance, chunks, db_err, record_placeholders};
use crate::error::{Result, TranscriptError};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS transcript_schema_version (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL
);
INSERT OR IGNORE INTO transcript_schema_version (id, version) VALUES (1, 2);
CREATE TABLE IF NOT EXISTS transcript_chains (
    session_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    created_at_ms BIGINT NOT NULL,
    updated_at_ms BIGINT NOT NULL,
    records BIGINT NOT NULL,
    boundary_seq BIGINT NOT NULL,
    last_uuid TEXT NOT NULL,
    usage TEXT NOT NULL,
    injected_rules TEXT NOT NULL,
    preview TEXT NOT NULL,
    parent_session TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    model_recorded BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (session_id, agent_id)
);
CREATE INDEX IF NOT EXISTS idx_transcript_chains_recent
    ON transcript_chains (agent_id, updated_at_ms);
CREATE TABLE IF NOT EXISTS transcript_records (
    session_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    seq BIGINT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (session_id, agent_id, seq)
);
";

const SELECT_HEAD: &str = "SELECT created_at_ms, updated_at_ms, records, boundary_seq, last_uuid, \
     usage, injected_rules, preview, parent_session, model, model_recorded \
     FROM transcript_chains WHERE session_id = ?1 AND agent_id = ?2";

const UPSERT_HEAD: &str = "INSERT INTO transcript_chains (session_id, agent_id, created_at_ms, \
     updated_at_ms, records, boundary_seq, last_uuid, usage, injected_rules, preview, \
     parent_session, model, model_recorded) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13) \
     ON CONFLICT (session_id, agent_id) DO UPDATE SET updated_at_ms = excluded.updated_at_ms, \
     records = excluded.records, boundary_seq = excluded.boundary_seq, \
     last_uuid = excluded.last_uuid, usage = excluded.usage, \
     injected_rules = excluded.injected_rules, preview = excluded.preview, \
     parent_session = excluded.parent_session, model = excluded.model, model_recorded = excluded.model_recorded";

type ListTuple = (
    String,
    i64,
    i64,
    i64,
    i64,
    String,
    String,
    String,
    String,
    String,
    String,
    bool,
);

#[derive(Clone)]
pub(crate) struct SqliteStore {
    pool: SqlitePool,
    pub(crate) rt: Handle,
}

impl SqliteStore {
    pub(crate) async fn open(path: &Path) -> Result<Self> {
        prepare_sqlite_file(path)?;
        let opts = SqliteConnectOptions::new()
            .filename(path)
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .synchronous(SqliteSynchronous::Normal)
            .busy_timeout(Duration::from_secs(5));
        let pool = SqlitePoolOptions::new()
            .max_connections(4)
            .connect_with(opts)
            .await
            .map_err(|e| db_err("open sqlite", e))?;
        Self::from_pool(pool).await
    }

    pub(crate) async fn from_pool(pool: SqlitePool) -> Result<Self> {
        sqlx::raw_sql(SCHEMA)
            .execute(&pool)
            .await
            .map_err(|e| db_err("apply sqlite schema", e))?;
        migrate_chain_columns(&pool)
            .await
            .map_err(|e| db_err("migrate sqlite schema", e))?;
        Ok(Self {
            pool,
            rt: Handle::current(),
        })
    }

    pub(crate) async fn head(
        &self,
        session_id: &str,
        agent_id: &str,
    ) -> std::result::Result<Option<HeadTuple>, sqlx::Error> {
        sqlx::query_as(SELECT_HEAD)
            .bind(session_id)
            .bind(agent_id)
            .fetch_optional(&self.pool)
            .await
    }

    pub(crate) async fn append_rows(
        &self,
        session_id: &str,
        agent_id: &str,
        rows: &[Row],
        only_if_empty: bool,
    ) -> Result<bool> {
        let err = |e| db_err("append", e);
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await.map_err(err)?;
        let fetched = sqlx::query_as::<_, HeadTuple>(SELECT_HEAD)
            .bind(session_id)
            .bind(agent_id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(err)?
            .map(Head::from_tuple)
            .transpose()?;
        if only_if_empty && fetched.is_some() {
            return Ok(false);
        }
        let (next, base) = advance(fetched, rows);
        for (first, chunk) in chunks(rows, base) {
            let sql = format!(
                "INSERT INTO transcript_records (session_id, agent_id, seq, payload) VALUES {}",
                record_placeholders(chunk.len(), false)
            );
            let mut q = sqlx::query(AssertSqlSafe(sql));
            for (seq, row) in (first..).zip(chunk) {
                q = q
                    .bind(session_id)
                    .bind(agent_id)
                    .bind(seq)
                    .bind(row.payload.as_str());
            }
            q.execute(&mut *tx).await.map_err(err)?;
        }
        let (usage, rules) = next.encoded();
        sqlx::query(UPSERT_HEAD)
            .bind(session_id)
            .bind(agent_id)
            .bind(next.created_at_ms)
            .bind(next.updated_at_ms)
            .bind(next.records)
            .bind(next.boundary_seq)
            .bind(next.last_uuid.as_str())
            .bind(usage)
            .bind(rules)
            .bind(next.preview.as_str())
            .bind(next.parent_session.as_str())
            .bind(next.model.as_str())
            .bind(next.model_recorded)
            .execute(&mut *tx)
            .await
            .map_err(err)?;
        tx.commit().await.map_err(err)?;
        Ok(true)
    }

    /// Payloads of a chain with `seq > after_seq`, in order.
    pub(crate) async fn payloads(
        &self,
        session_id: &str,
        agent_id: &str,
        after_seq: i64,
    ) -> std::result::Result<Vec<String>, sqlx::Error> {
        sqlx::query_scalar(
            "SELECT payload FROM transcript_records \
             WHERE session_id = ?1 AND agent_id = ?2 AND seq > ?3 ORDER BY seq",
        )
        .bind(session_id)
        .bind(agent_id)
        .bind(after_seq)
        .fetch_all(&self.pool)
        .await
    }

    pub(crate) async fn checkpoint_page(
        &self,
        session_id: &str,
        after: i64,
    ) -> std::result::Result<Vec<(i64, String)>, sqlx::Error> {
        sqlx::query_as("SELECT seq, payload FROM transcript_records WHERE session_id = ?1 AND agent_id = '' AND seq > ?2 AND json_extract(payload,'$.type') IN ('checkpoint','rewind') ORDER BY seq LIMIT 16")
            .bind(session_id).bind(after).fetch_all(&self.pool).await
    }

    pub(crate) async fn agent_ids(
        &self,
        session_id: &str,
    ) -> std::result::Result<Vec<String>, sqlx::Error> {
        sqlx::query_scalar(
            "SELECT agent_id FROM transcript_chains \
             WHERE session_id = ?1 AND agent_id <> '' ORDER BY agent_id",
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await
    }

    pub(crate) async fn list(
        &self,
        limit: i64,
    ) -> std::result::Result<Vec<(String, HeadTuple)>, sqlx::Error> {
        let rows: Vec<ListTuple> = sqlx::query_as(
            "SELECT session_id, created_at_ms, updated_at_ms, records, boundary_seq, last_uuid, \
             usage, injected_rules, preview, parent_session, model, model_recorded FROM transcript_chains \
             WHERE agent_id = '' ORDER BY updated_at_ms DESC LIMIT ?1",
        )
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|t| {
                (
                    t.0,
                    (t.1, t.2, t.3, t.4, t.5, t.6, t.7, t.8, t.9, t.10, t.11),
                )
            })
            .collect())
    }
}

/// Adds `transcript_chains.model` to a v1 database. `BEGIN IMMEDIATE` serializes concurrent
/// openers, so the column is added exactly once (SQLite has no `ADD COLUMN IF NOT EXISTS`).
async fn migrate_chain_columns(pool: &SqlitePool) -> std::result::Result<(), sqlx::Error> {
    let mut tx = pool.begin_with("BEGIN IMMEDIATE").await?;
    let has_model: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM pragma_table_info('transcript_chains') WHERE name = 'model'",
    )
    .fetch_one(&mut *tx)
    .await?;
    if has_model == 0 {
        sqlx::query("ALTER TABLE transcript_chains ADD COLUMN model TEXT NOT NULL DEFAULT ''")
            .execute(&mut *tx)
            .await?;
    }
    let has_flag: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM pragma_table_info('transcript_chains') WHERE name='model_recorded'",
    )
    .fetch_one(&mut *tx)
    .await?;
    if has_flag == 0 {
        sqlx::query("ALTER TABLE transcript_chains ADD COLUMN model_recorded BOOLEAN NOT NULL DEFAULT FALSE").execute(&mut *tx).await?;
    }
    sqlx::query("UPDATE transcript_schema_version SET version = 3 WHERE id = 1 AND version < 3")
        .execute(&mut *tx)
        .await?;
    tx.commit().await
}

/// Creates the parent directory (`0700`) and the database file (`0600`) before SQLite does.
fn prepare_sqlite_file(path: &Path) -> Result<()> {
    let io_err = |what: &str, p: &Path, e: std::io::Error| {
        TranscriptError::Io(e).with_context(format!("transcript: {what} {}", p.display()))
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let mut b = fs::DirBuilder::new();
        b.recursive(true);
        #[cfg(unix)]
        b.mode(0o700);
        b.create(parent).map_err(|e| io_err("mkdir", parent, e))?;
    }
    if !path.exists() {
        let mut o = fs::OpenOptions::new();
        o.create(true).write(true).truncate(false);
        #[cfg(unix)]
        o.mode(0o600);
        o.open(path).map_err(|e| io_err("create", path, e))?;
    }
    Ok(())
}
