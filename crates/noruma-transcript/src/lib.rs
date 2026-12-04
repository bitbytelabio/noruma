//! Session transcript storage, writer and resume for noruma: JSONL files by default, SQLite or
//! PostgreSQL behind the `sqlite` / `postgres` features.

pub mod jsonl;
#[cfg(any(feature = "sqlite", feature = "postgres"))]
mod sql;
pub mod transcript;

pub use jsonl::JsonlStore;
pub use transcript::{
    LoadError, Record, Resumed, SessionInfo, SharedError, Store, TYPE_BOUNDARY, TYPE_FORK,
    TYPE_MESSAGE, TYPE_MODEL, TYPE_TTSR_INJECTION, Writer, injected_ttsr_rules, last_uuid,
    messages, new_agent_id, new_session_id, new_store, session_id_from, with_session_id,
};
