//! PostgreSQL backend: tables always qualified with a validated schema (`search_path` is never
//! touched), DDL applied under a dedicated advisory lock.

use std::str::FromStr as _;
use std::time::Duration;

use sqlx::AssertSqlSafe;
use sqlx::postgres::{PgConnectOptions, PgPool, PgPoolOptions};
use tokio::runtime::Handle;

use super::{HEAD_COLUMNS, Head, HeadTuple, Row, advance, chunks, db_err, record_placeholders};
use crate::error::{Result, TranscriptError};

/// Advisory lock key for transcript schema initialization; distinct from `noruma-auth`
/// (`…0001`) and `noruma-nemo` (`…0002`).
const PG_TRANSCRIPT_SCHEMA_LOCK_KEY: i64 = 0x4E4F_5255_4D41_0003;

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
pub(crate) struct PgStore {
    pool: PgPool,
    /// Validated identifier (`[A-Za-z_][A-Za-z0-9_]{0,62}`).
    schema: String,
    pub(crate) rt: Handle,
}

/// `""` → `public`; otherwise a plain identifier of at most 63 chars.
fn valid_schema(schema: &str) -> Result<&str> {
    if schema.is_empty() {
        return Ok("public");
    }
    let mut chars = schema.chars();
    let ok = schema.len() <= 63
        && chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if ok {
        Ok(schema)
    } else {
        Err(TranscriptError::InvalidInput(format!(
            "transcript: invalid PostgreSQL schema {schema:?}"
        )))
    }
}

impl PgStore {
    pub(crate) async fn open(dsn: &str, schema: &str) -> Result<Self> {
        valid_schema(schema)?;
        // Parse errors may quote the DSN, password included: never forward them.
        let opts = PgConnectOptions::from_str(dsn.trim()).map_err(|_| {
            TranscriptError::InvalidInput("transcript: invalid PostgreSQL DSN".into())
        })?;
        let pool = PgPoolOptions::new()
            .max_connections(5)
            .acquire_timeout(Duration::from_secs(30))
            .connect_with(opts)
            .await
            .map_err(|e| db_err("connect postgres", e))?;
        Self::from_pool(pool, schema).await
    }

    pub(crate) async fn from_pool(pool: PgPool, schema: &str) -> Result<Self> {
        let store = Self {
            pool,
            schema: valid_schema(schema)?.to_owned(),
            rt: Handle::current(),
        };
        store.init_schema().await?;
        Ok(store)
    }

    fn q(&self, table: &str) -> String {
        format!("\"{}\".{table}", self.schema)
    }

    async fn init_schema(&self) -> Result<()> {
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| db_err("begin postgres schema tx", e))?;
        sqlx::query("SELECT pg_advisory_xact_lock($1)")
            .bind(PG_TRANSCRIPT_SCHEMA_LOCK_KEY)
            .execute(&mut *tx)
            .await
            .map_err(|e| db_err("postgres schema advisory lock", e))?;
        sqlx::raw_sql(AssertSqlSafe(self.ddl()))
            .execute(&mut *tx)
            .await
            .map_err(|e| db_err("apply postgres schema", e))?;
        tx.commit()
            .await
            .map_err(|e| db_err("commit postgres schema", e))?;
        Ok(())
    }

    fn ddl(&self) -> String {
        let s = &self.schema;
        let create_schema = if s == "public" {
            String::new()
        } else {
            format!("CREATE SCHEMA IF NOT EXISTS \"{s}\";\n")
        };
        format!(
            "{create_schema}\
CREATE TABLE IF NOT EXISTS \"{s}\".transcript_schema_version (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL
);
INSERT INTO \"{s}\".transcript_schema_version (id, version) VALUES (1, 2)
    ON CONFLICT (id) DO NOTHING;
CREATE TABLE IF NOT EXISTS \"{s}\".transcript_chains (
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
    PRIMARY KEY (session_id, agent_id)
);
ALTER TABLE \"{s}\".transcript_chains ADD COLUMN IF NOT EXISTS model TEXT NOT NULL DEFAULT '';
ALTER TABLE \"{s}\".transcript_chains ADD COLUMN IF NOT EXISTS model_recorded BOOLEAN NOT NULL DEFAULT FALSE;
UPDATE \"{s}\".transcript_schema_version SET version = 3 WHERE id = 1 AND version < 3;
CREATE INDEX IF NOT EXISTS idx_transcript_chains_recent
    ON \"{s}\".transcript_chains (agent_id, updated_at_ms);
CREATE TABLE IF NOT EXISTS \"{s}\".transcript_records (
    session_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    seq BIGINT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (session_id, agent_id, seq)
);
"
        )
    }

    fn select_head(&self) -> String {
        format!(
            "SELECT {HEAD_COLUMNS} FROM {} WHERE session_id = $1 AND agent_id = $2",
            self.q("transcript_chains")
        )
    }

    pub(crate) async fn head(
        &self,
        session_id: &str,
        agent_id: &str,
    ) -> std::result::Result<Option<HeadTuple>, sqlx::Error> {
        sqlx::query_as(AssertSqlSafe(self.select_head()))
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
        let mut tx = self.pool.begin().await.map_err(err)?;
        // Serialize appends per (schema, session_id, agent_id) so concurrent writers cannot
        // read the same `records` count and collide on the `(session_id, agent_id, seq)` PK.
        // Length-prefixed so the key is unambiguous without a NUL separator: Postgres `text`
        // rejects 0x00 (SQLSTATE 22021).
        let (schema, len) = (&self.schema, session_id.len());
        let lock_key = format!("{schema}:{len}:{session_id}:{agent_id}");
        sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
            .bind(&lock_key)
            .execute(&mut *tx)
            .await
            .map_err(err)?;
        let fetched = sqlx::query_as::<_, HeadTuple>(AssertSqlSafe(self.select_head()))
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
        let records = self.q("transcript_records");
        for (first, chunk) in chunks(rows, base) {
            let sql = format!(
                "INSERT INTO {records} (session_id, agent_id, seq, payload) VALUES {}",
                record_placeholders(chunk.len(), true)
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
        let upsert = format!(
            "INSERT INTO {} (session_id, agent_id, created_at_ms, updated_at_ms, records, \
             boundary_seq, last_uuid, usage, injected_rules, preview, parent_session, model, model_recorded) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13) \
             ON CONFLICT (session_id, agent_id) DO UPDATE SET \
             updated_at_ms = EXCLUDED.updated_at_ms, records = EXCLUDED.records, \
             boundary_seq = EXCLUDED.boundary_seq, last_uuid = EXCLUDED.last_uuid, \
             usage = EXCLUDED.usage, injected_rules = EXCLUDED.injected_rules, \
             preview = EXCLUDED.preview, parent_session = EXCLUDED.parent_session, \
             model = EXCLUDED.model, model_recorded = EXCLUDED.model_recorded",
            self.q("transcript_chains")
        );
        sqlx::query(AssertSqlSafe(upsert))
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
        sqlx::query_scalar(AssertSqlSafe(format!(
            "SELECT payload FROM {} WHERE session_id = $1 AND agent_id = $2 AND seq > $3 \
             ORDER BY seq",
            self.q("transcript_records")
        )))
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
        sqlx::query_as(AssertSqlSafe(format!("SELECT seq, payload FROM {} WHERE session_id = $1 AND agent_id = '' AND seq > $2 AND payload::json->>'type' IN ('checkpoint','rewind') ORDER BY seq LIMIT 16",self.q("transcript_records"))))
            .bind(session_id).bind(after).fetch_all(&self.pool).await
    }

    pub(crate) async fn agent_ids(
        &self,
        session_id: &str,
    ) -> std::result::Result<Vec<String>, sqlx::Error> {
        sqlx::query_scalar(AssertSqlSafe(format!(
            "SELECT agent_id FROM {} WHERE session_id = $1 AND agent_id <> '' ORDER BY agent_id",
            self.q("transcript_chains")
        )))
        .bind(session_id)
        .fetch_all(&self.pool)
        .await
    }

    pub(crate) async fn list(
        &self,
        limit: i64,
    ) -> std::result::Result<Vec<(String, HeadTuple)>, sqlx::Error> {
        let rows: Vec<ListTuple> = sqlx::query_as(AssertSqlSafe(format!(
            "SELECT session_id, {HEAD_COLUMNS} FROM {} WHERE agent_id = '' \
             ORDER BY updated_at_ms DESC LIMIT $1",
            self.q("transcript_chains")
        )))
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

#[cfg(test)]
mod tests {
    use super::valid_schema;

    #[test]
    fn schema_names_are_plain_identifiers() {
        assert_eq!(valid_schema("").unwrap(), "public");
        assert_eq!(valid_schema("_t9").unwrap(), "_t9");
        assert!(valid_schema(&"a".repeat(63)).is_ok());
        for bad in ["9a", "a-b", "a\"b", "a b", "é", &"a".repeat(64)] {
            assert!(valid_schema(bad).is_err(), "{bad:?} must be rejected");
        }
    }
}
