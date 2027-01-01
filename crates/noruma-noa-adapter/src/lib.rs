//! Adapter wiring the NOA context-compression engine into noruma sessions.

pub mod compactor;
pub mod error;
pub mod guards;
pub mod identity;
pub mod project;
pub mod session;
pub mod storage;
#[cfg(test)]
mod tests;

pub use compactor::{Compactor, compress_tool, enable, enable_with_session, estimate_messages};
pub use error::{NoaAdapterError, Result};
pub use guards::{DeadRangeTracker, parse_overflow_window};
pub use identity::{
    ClusterCounter, append_ref_tag, derive_message_id, message_ref, ref_tag, strip_ref_tag,
};
pub use project::{Origin, ReassembleOptions, Sidecar, project, reassemble};
pub use session::{NowFn, OnWarn, Options, Session, materialize, rebuild_from_history};
pub use storage::{
    FileArchiver, InheritOptions, ReuseArchiver, StateStore, derive_child_state, inherit_state,
    new_file_archiver, new_reuse_archiver, subagent_archive_root,
};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
