//! SQL backends (SQLite, PostgreSQL). Each record is stored as its JSON line in
//! `transcript_records`; `transcript_chains` keeps one summary row per chain (record count,
//! latest boundary, usage, injected rules, preview) so resume and listing never scan history.

#[cfg(feature = "postgres")]
pub(crate) mod postgres;
#[cfg(feature = "sqlite")]
pub(crate) mod sqlite;

use std::sync::{Arc, Mutex};

use chrono::{DateTime, Utc};
use noruma_llm::context::{self, Error};
use noruma_llm::types::Usage;
use tokio::runtime::Handle;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::oneshot;

use crate::jsonl::MsgProbe;
use crate::transcript::{
    LoadError, Record, Resumed, SessionInfo, SharedError, TYPE_BOUNDARY, TYPE_MESSAGE, TYPE_MODEL,
    TYPE_TTSR_INJECTION, latch, lock, preview_of, push_rules,
};

/// Rows a writer's drain task gathers into one transaction (a single `Op::Rows` is never split).
const BATCH_ROWS: usize = 512;
/// Rows per multi-row `INSERT` (4 binds each).
const INSERT_CHUNK: usize = 500;

/// One record ready for insertion plus what the chain summary needs from it.
pub(crate) struct Row {
    pub(crate) boundary: bool,
    pub(crate) uuid: String,
    pub(crate) payload: String,
    pub(crate) ts_ms: i64,
    pub(crate) usage: Option<Usage>,
    pub(crate) rules: Vec<String>,
    pub(crate) preview: String,
    pub(crate) parent_session: String,
    /// Model key; `Some` only for model records.
    pub(crate) model: Option<String>,
}

/// The `transcript_chains` row of one chain.
#[derive(Clone)]
pub(crate) struct Head {
    created_at_ms: i64,
    updated_at_ms: i64,
    records: i64,
    /// Seq of the latest boundary record, `-1` when none.
    boundary_seq: i64,
    last_uuid: String,
    usage: Usage,
    rules: Vec<String>,
    preview: String,
    parent_session: String,
    /// Key of the latest model record, `""` when none.
    model: String,
}

/// `transcript_chains` columns in [`HEAD_COLUMNS`] order.
pub(crate) type HeadTuple = (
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
);

/// Column list matching [`HeadTuple`].
#[cfg(feature = "postgres")]
pub(crate) const HEAD_COLUMNS: &str = "created_at_ms, updated_at_ms, records, boundary_seq, \
     last_uuid, usage, injected_rules, preview, parent_session, model";

fn decode_err(what: &str, e: serde_json::Error) -> Error {
    context::wrap(format!("transcript: corrupt {what}: {e}"), Box::new(e))
}

pub(crate) fn db_err(op: &str, e: sqlx::Error) -> Error {
    context::wrap(format!("transcript: {op}: {e}"), Box::new(e))
}

impl Head {
    fn fresh() -> Head {
        Head {
            created_at_ms: 0,
            updated_at_ms: 0,
            records: 0,
            boundary_seq: -1,
            last_uuid: String::new(),
            usage: Usage::default(),
            rules: Vec::new(),
            preview: String::new(),
            parent_session: String::new(),
            model: String::new(),
        }
    }

    pub(crate) fn from_tuple(t: HeadTuple) -> Result<Head, Error> {
        let (created_at_ms, updated_at_ms, records, boundary_seq, last_uuid, usage, rules) =
            (t.0, t.1, t.2, t.3, t.4, t.5, t.6);
        Ok(Head {
            created_at_ms,
            updated_at_ms,
            records,
            boundary_seq,
            last_uuid,
            usage: serde_json::from_str(&usage).map_err(|e| decode_err("chain usage", e))?,
            rules: serde_json::from_str(&rules).map_err(|e| decode_err("chain rules", e))?,
            preview: t.7,
            parent_session: t.8,
            model: t.9,
        })
    }

    /// The head columns as bound by the upsert, after `session_id` and `agent_id`.
    pub(crate) fn encoded(&self) -> (String, String) {
        (
            serde_json::to_string(&self.usage).expect("Usage serializes"),
            serde_json::to_string(&self.rules).expect("string list serializes"),
        )
    }

    /// Folds `rows` into the summary; returns the seq of the first row.
    fn apply(&mut self, rows: &[Row]) -> i64 {
        let base = self.records;
        let mut seq = base;
        for row in rows {
            if seq == 0 {
                self.created_at_ms = row.ts_ms;
            }
            self.updated_at_ms = row.ts_ms;
            if row.boundary {
                self.boundary_seq = seq;
            }
            if let Some(u) = row.usage {
                self.usage.add(u);
            }
            push_rules(&mut self.rules, &row.rules);
            if self.preview.is_empty() && !row.preview.is_empty() {
                self.preview.clone_from(&row.preview);
            }
            if !row.parent_session.is_empty() {
                self.parent_session.clone_from(&row.parent_session);
            }
            if let Some(m) = &row.model {
                self.model.clone_from(m);
            }
            self.last_uuid.clone_from(&row.uuid);
            seq += 1;
        }
        self.records = seq;
        base
    }

    fn info(self, session_id: String) -> SessionInfo {
        SessionInfo {
            session_id,
            created_at_ms: self.created_at_ms,
            updated_at_ms: self.updated_at_ms,
            records: u64::try_from(self.records).unwrap_or_default(),
            preview: self.preview,
            usage: self.usage,
            parent_session: self.parent_session,
        }
    }
}

/// Work for a writer's drain task.
pub(crate) enum Op {
    /// Records of one writer call, stored in one transaction.
    Rows(Vec<Row>),
    /// Answered once every earlier op is stored (or failed).
    Flush(oneshot::Sender<()>),
}

/// An SQL database holding transcripts.
#[derive(Clone)]
pub(crate) enum SqlStore {
    #[cfg(feature = "sqlite")]
    Sqlite(sqlite::SqliteStore),
    #[cfg(feature = "postgres")]
    Postgres(postgres::PgStore),
}

impl SqlStore {
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            #[cfg(feature = "sqlite")]
            SqlStore::Sqlite(_) => "sqlite",
            #[cfg(feature = "postgres")]
            SqlStore::Postgres(_) => "postgres",
        }
    }

    fn rt(&self) -> &Handle {
        match self {
            #[cfg(feature = "sqlite")]
            SqlStore::Sqlite(s) => &s.rt,
            #[cfg(feature = "postgres")]
            SqlStore::Postgres(s) => &s.rt,
        }
    }

    async fn head(&self, session_id: &str, agent_id: &str) -> Result<Option<Head>, Error> {
        let t = match self {
            #[cfg(feature = "sqlite")]
            SqlStore::Sqlite(s) => s.head(session_id, agent_id).await,
            #[cfg(feature = "postgres")]
            SqlStore::Postgres(s) => s.head(session_id, agent_id).await,
        }
        .map_err(|e| db_err("read chain", e))?;
        t.map(Head::from_tuple).transpose()
    }

    /// Stores `rows` after the chain's current end in one serialized transaction. Always reads
    /// the latest chain head inside the transaction so external writers cannot cause PK collisions
    /// or lost summary updates.
    async fn append_rows(
        &self,
        session_id: &str,
        agent_id: &str,
        rows: &[Row],
        only_if_empty: bool,
    ) -> Result<bool, Error> {
        match self {
            #[cfg(feature = "sqlite")]
            SqlStore::Sqlite(s) => {
                s.append_rows(session_id, agent_id, rows, only_if_empty)
                    .await
            }
            #[cfg(feature = "postgres")]
            SqlStore::Postgres(s) => {
                s.append_rows(session_id, agent_id, rows, only_if_empty)
                    .await
            }
        }
    }

    fn encode_records(agent_id: &str, recs: &[Record]) -> Result<Vec<Row>, Error> {
        let mut preview_sent = !agent_id.is_empty();
        let mut rows = Vec::with_capacity(recs.len());
        for r in recs {
            let mut preview = String::new();
            if !preview_sent
                && r.r#type == TYPE_MESSAGE
                && let Some(m) = &r.message
                && m.role == noruma_llm::types::ROLE_USER
            {
                preview = preview_of(m);
                preview_sent = !preview.is_empty();
            }
            rows.push(Row {
                boundary: r.r#type == TYPE_BOUNDARY,
                uuid: r.uuid.clone(),
                payload: serde_json::to_string(r).map_err(|e| Box::new(e) as Error)?,
                ts_ms: DateTime::parse_from_rfc3339(&r.timestamp)
                    .map_or_else(|_| Utc::now().timestamp_millis(), |t| t.timestamp_millis()),
                usage: r.usage,
                rules: if r.r#type == TYPE_TTSR_INJECTION {
                    r.injected_rules.clone()
                } else {
                    Vec::new()
                },
                preview,
                parent_session: r.parent_session.clone(),
                model: (r.r#type == TYPE_MODEL).then(|| r.model.clone()),
            });
        }
        Ok(rows)
    }

    /// Appends `recs` unchanged.
    pub(crate) async fn append(
        &self,
        session_id: &str,
        agent_id: &str,
        recs: &[Record],
    ) -> Result<(), Error> {
        if recs.is_empty() {
            return Ok(());
        }
        let rows = Self::encode_records(agent_id, recs)?;
        self.append_rows(session_id, agent_id, &rows, false).await?;
        Ok(())
    }

    /// Atomically appends `recs` only if `(session_id, agent_id)` has no records yet.
    pub(crate) async fn append_if_empty(
        &self,
        session_id: &str,
        agent_id: &str,
        recs: &[Record],
    ) -> Result<bool, Error> {
        if recs.is_empty() {
            return Ok(false);
        }
        let rows = Self::encode_records(agent_id, recs)?;
        self.append_rows(session_id, agent_id, &rows, true).await
    }

    pub(crate) async fn load(
        &self,
        session_id: &str,
        agent_id: &str,
    ) -> Result<Vec<Record>, LoadError> {
        let fail = |err| LoadError {
            records: Vec::new(),
            err,
        };
        let payloads = match self {
            #[cfg(feature = "sqlite")]
            SqlStore::Sqlite(s) => s.payloads(session_id, agent_id, -1).await,
            #[cfg(feature = "postgres")]
            SqlStore::Postgres(s) => s.payloads(session_id, agent_id, -1).await,
        }
        .map_err(|e| fail(db_err("load", e)))?;
        payloads
            .iter()
            .map(|p| serde_json::from_str(p).map_err(|e| fail(decode_err("record", e))))
            .collect()
    }

    pub(crate) async fn resume(&self, session_id: &str) -> Result<Resumed, Error> {
        let Some(head) = self.head(session_id, "").await? else {
            return Ok(Resumed::default());
        };
        let payloads = match self {
            #[cfg(feature = "sqlite")]
            SqlStore::Sqlite(s) => s.payloads(session_id, "", head.boundary_seq).await,
            #[cfg(feature = "postgres")]
            SqlStore::Postgres(s) => s.payloads(session_id, "", head.boundary_seq).await,
        }
        .map_err(|e| db_err("resume", e))?;
        let mut messages = Vec::with_capacity(payloads.len());
        for p in &payloads {
            let probe: MsgProbe = serde_json::from_str(p).map_err(|e| decode_err("record", e))?;
            messages.extend(probe.message);
        }
        Ok(Resumed {
            messages,
            usage: head.usage,
            injected_rules: head.rules,
            last_uuid: head.last_uuid,
            model: head.model,
        })
    }

    pub(crate) async fn agent_ids(&self, session_id: &str) -> Result<Vec<String>, Error> {
        match self {
            #[cfg(feature = "sqlite")]
            SqlStore::Sqlite(s) => s.agent_ids(session_id).await,
            #[cfg(feature = "postgres")]
            SqlStore::Postgres(s) => s.agent_ids(session_id).await,
        }
        .map_err(|e| db_err("list subagents", e))
    }

    pub(crate) async fn list(&self, limit: usize) -> Result<Vec<SessionInfo>, Error> {
        let limit = if limit == 0 {
            i64::MAX
        } else {
            i64::try_from(limit).unwrap_or(i64::MAX)
        };
        let rows = match self {
            #[cfg(feature = "sqlite")]
            SqlStore::Sqlite(s) => s.list(limit).await,
            #[cfg(feature = "postgres")]
            SqlStore::Postgres(s) => s.list(limit).await,
        }
        .map_err(|e| db_err("list sessions", e))?;
        rows.into_iter()
            .map(|(sid, t)| Head::from_tuple(t).map(|h| h.info(sid)))
            .collect()
    }

    /// Starts the drain task of one writer; it ends once the sender is dropped and drained.
    pub(crate) fn spawn_writer(
        &self,
        session_id: &str,
        agent_id: &str,
        err: Arc<Mutex<Option<SharedError>>>,
    ) -> UnboundedSender<Op> {
        let (tx, rx) = mpsc::unbounded_channel();
        let task = drain(
            self.clone(),
            session_id.to_owned(),
            agent_id.to_owned(),
            rx,
            err,
        );
        self.rt().spawn(task);
        tx
    }
}

async fn drain(
    store: SqlStore,
    session_id: String,
    agent_id: String,
    mut rx: UnboundedReceiver<Op>,
    err: Arc<Mutex<Option<SharedError>>>,
) {
    let mut rows = Vec::new();
    let mut flushes = Vec::new();
    while let Some(op) = rx.recv().await {
        let mut next = Some(op);
        while let Some(op) = next {
            match op {
                Op::Rows(mut r) => rows.append(&mut r),
                Op::Flush(done) => flushes.push(done),
            }
            next = if rows.len() < BATCH_ROWS {
                rx.try_recv().ok()
            } else {
                None
            };
        }
        if !rows.is_empty() {
            if lock(&err).is_none()
                && let Err(e) = store
                    .append_rows(&session_id, &agent_id, &rows, false)
                    .await
            {
                latch(&err, e);
            }
            rows.clear();
        }
        for done in flushes.drain(..) {
            let _ = done.send(());
        }
    }
}

/// `(?, ?, ?, ?), …` or `($1, $2, $3, $4), …` for `n` record rows.
pub(crate) fn record_placeholders(n: usize, numbered: bool) -> String {
    let mut s = String::with_capacity(n * 20);
    for i in 0..n {
        if i > 0 {
            s.push_str(", ");
        }
        if numbered {
            let b = i * 4;
            s.push_str(&format!("(${}, ${}, ${}, ${})", b + 1, b + 2, b + 3, b + 4));
        } else {
            s.push_str("(?, ?, ?, ?)");
        }
    }
    s
}

/// Splits `rows` into insert chunks, each paired with the seq of its first row.
pub(crate) fn chunks(rows: &[Row], base: i64) -> impl Iterator<Item = (i64, &[Row])> {
    rows.chunks(INSERT_CHUNK).scan(base, |seq, c| {
        let first = *seq;
        *seq += i64::try_from(c.len()).expect("chunk length fits i64");
        Some((first, c))
    })
}

/// The summary after `rows`, and the seq of the first row.
pub(crate) fn advance(fetched: Option<Head>, rows: &[Row]) -> (Head, i64) {
    let mut next = fetched.unwrap_or_else(Head::fresh);
    let base = next.apply(rows);
    (next, base)
}
