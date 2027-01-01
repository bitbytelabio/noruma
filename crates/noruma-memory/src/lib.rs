//! Persistent long-term memory abstractions, file-backed store, secret redaction, and tools.

pub mod backend;
pub mod error;
pub mod learned;
pub mod memory;
pub mod redact;
pub mod relevant;
pub mod tools;

pub use backend::{
    LearnedLessonOutcome, LearnedLessonRequest, LocalBackend, LocalBackendOptions, MemoryBackend,
    MemoryScope,
};
pub use error::{MemoryError, Result};
pub use learned::{
    LEARNED_FILE, LearnedEntry, MAX_LEARNED_CONTENT_CHARS, MAX_LEARNED_CONTEXT_CHARS,
    MAX_LEARNED_ENTRIES, SaveLearnedResult,
};
pub use memory::{INDEX_FILE, Memory, MemoryKind, Store};
pub use redact::{escape_memories_tag, redact_memory_secrets};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
