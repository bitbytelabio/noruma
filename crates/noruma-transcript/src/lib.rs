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
    CheckpointRecord, FileSnapshotEntry, Record, RecordKind, Resumed, RewindMode, RewindRecord,
    SessionInfo, Store, Writer, generate_agent_id, generate_session_id, injected_ttsr_rules,
    last_uuid, messages, reconstruct_checkpoints,
};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
