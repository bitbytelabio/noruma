//! Conversation compaction and summarization for noruma.

pub mod compaction;
pub mod error;
pub mod summarizer;

pub use compaction::{
    Compactor, Config, DEFAULT_CONTEXT_WINDOW, DEFAULT_KEEP_RECENT, DEFAULT_MAX_OUTPUT_TOKENS,
    History, PreCompactionContextFn, Summarizer, estimate_tokens, is_overflow, summarizer,
};
pub use error::{CompactionError, Result};
pub use summarizer::provider_summarizer;
