//! Conversation compaction and summarization for noruma.

pub mod compaction;
pub mod error;
pub mod summarizer;
mod window;

pub use compaction::{
    Compactor, Config, DEFAULT_CONTEXT_WINDOW, DEFAULT_KEEP_RECENT, DEFAULT_MAX_OUTPUT_TOKENS,
    HandoffWriter, History, Method, PreCompactionContextFn, Summarizer, estimate_tokens,
    handoff_writer, is_overflow, is_summary, summarizer,
};
pub use error::{CompactionError, Result};
pub use summarizer::provider_summarizer;

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
