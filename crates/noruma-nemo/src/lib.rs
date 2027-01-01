//! `noruma-nemo`: dual SQLite/PostgreSQL hybrid & 5-voice Polyphonic long-term memory engine
//! for `noruma` (ported from `oh-my-pi`'s `mnemopi` architecture).

pub mod backend;
pub mod beam;
pub mod config;
pub mod consolidate;
pub mod embeddings;
pub mod error;
pub mod extraction;
pub mod graph;
pub mod lexical;
pub mod nemo;
pub mod polyphonic;
pub mod recall;
pub mod scoping;
pub mod shmr;
pub mod store;
#[cfg(test)]
pub(crate) mod test_support;
pub mod tools;
pub mod types;

pub use backend::{NemoBackend, NemoSessionState};
pub use beam::BeamMemory;
pub use config::{
    DEFAULT_BANK, DEFAULT_CONTENT_PREVIEW_CHARS, DEFAULT_EN_EMBEDDING_MODEL,
    DEFAULT_MULTILINGUAL_EMBEDDING_MODEL, DEFAULT_POSTGRES_SCHEMA, DatabaseConfig, DbBackend,
    EmbeddingVariant, LlmMode, NemoConfig, RecallRelevanceMode, ResolvedDatabase, Scoping,
    WeightsConfig, default_sqlite_path, redact_dsn, validate_pg_schema,
};
#[cfg(feature = "local-embeddings")]
pub use embeddings::FastembedEmbedder;
pub use embeddings::{
    EmbedInputKind, Embedder, HashedBowEmbedder, HttpEmbedder, cosine_similarity,
    default_embedder_from_config, embed_query_cached,
};
pub use error::{NemoError, Result};
pub use extraction::{LlmCallback, LlmClient, extract_heuristic, extract_structured};
pub use lexical::CompiledLexicalQuery;
pub use nemo::Nemo;
pub use scoping::{ScopedBanks, derive_project_bank};
pub use store::NemoStore;
pub use tools::{
    memory_edit_tool, nemo_tools, read_memory_tool, recall_tool, reflect_tool, retain_tool,
};
pub use types::{
    AnnotationRow, BankSnapshot, BankStats, ConsolidatedFactRow, DiagnoseCheck, DiagnoseReport,
    EditOp, EditRequest, EditResult, EditStatus, EmbeddingRow, EpisodicMemoryRow, ExtractedBundle,
    FactRow, GistRow, GraphEdgeRow, InstructionRow, KgRow, MemoryDocument, PreferenceRow,
    RecallHit, RecallOptions, RememberOptions, ScratchpadEntry, SleepReport, StoreKind,
    TimelineRow, TripleRow, Veracity, WorkingMemoryRow,
};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
