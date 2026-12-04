//! Session transcript storage, writer and resume for noruma: JSONL files by default, SQLite or
//! PostgreSQL behind the `sqlite` / `postgres` features.

pub mod error;
pub mod jsonl;
#[cfg(any(feature = "sqlite", feature = "postgres"))]
mod sql;
pub mod transcript;

pub use error::{Result, TranscriptError};
pub use jsonl::JsonlStore;
pub use transcript::{
    Record, RecordKind, Resumed, SessionInfo, Store, Writer, generate_agent_id,
    generate_session_id, injected_ttsr_rules, last_uuid, messages,
};
