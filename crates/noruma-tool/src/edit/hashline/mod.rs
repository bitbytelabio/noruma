//! Hashline: line-anchored `[PATH#TAG]` patches (port of omp `@oh-my-pi/hashline` v18.0.5).

pub mod apply;
pub mod block;
pub mod clipboard;
pub mod diff_preview;
pub mod format;
pub mod fs;
pub mod input;
pub mod messages;
pub mod mismatch;
pub mod normalize;
pub mod parser;
pub mod patcher;
pub mod prefixes;
pub mod recovery;
pub mod snapshots;
pub mod stream;
pub mod syntax;
pub mod tokenizer;
pub mod tool;
pub mod types;

pub use tool::hashline_edit_tool;
pub use types::HashlineError;

#[cfg(test)]
mod tests;
