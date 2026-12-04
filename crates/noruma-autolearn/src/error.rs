//! Typed error hierarchy for `noruma-autolearn` powered by `thiserror`.

use std::error::Error as StdError;
use std::path::PathBuf;

/// Convenient result alias using [`AutoLearnError`].
pub type Result<T, E = AutoLearnError> = std::result::Result<T, E>;

/// Errors produced by `noruma-autolearn` capture runs, managed-skills persistence, and skill
/// refresh callbacks.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AutoLearnError {
    /// Agent-loop execution failure during a detached capture turn.
    #[error("autolearn capture failed: {0}")]
    Harness(#[from] noruma_harness::HarnessError),

    /// Upstream LLM provider error.
    #[error(transparent)]
    Llm(#[from] noruma_llm::LlmError),

    /// Long-term memory backend error.
    #[error(transparent)]
    Memory(#[from] noruma_memory::MemoryError),

    /// Skill discovery, parsing, or registry error.
    #[error(transparent)]
    Skill(#[from] noruma_skill::SkillError),

    /// Tool execution or input decoding error.
    #[error(transparent)]
    Tool(#[from] noruma_tool::ToolError),

    /// Filesystem I/O failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// Filesystem I/O failure attributed to an operation and path.
    #[error("{op} {path}: {source}")]
    PathIo {
        op: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Atomic rename failure between temporary and destination files.
    #[error("rename {from} -> {to}: {source}")]
    RenameIo {
        from: PathBuf,
        to: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Skill name did not match `^[a-z0-9][a-z0-9-]{0,63}$`.
    #[error("Invalid skill name {0:?}: must match ^[a-z0-9][a-z0-9-]{{0,63}}$ (kebab-case).")]
    InvalidSkillName(String),

    /// Managed skill description was empty after redaction and sanitization.
    #[error("Managed skill \"{name}\" needs a non-empty description.")]
    EmptyDescription { name: String },

    /// Managed skill body was empty after redaction and trimming.
    #[error("Managed skill \"{name}\" needs a non-empty body.")]
    EmptyBody { name: String },

    /// Rendered managed skill exceeded the maximum byte limit.
    #[error("Managed skill is {bytes} bytes; the limit is {limit}.")]
    SkillTooLarge { bytes: usize, limit: usize },

    /// Managed skills store root path was empty.
    #[error("managed skills root path is empty")]
    EmptyRoot,

    /// Managed skills root or skill path was not a directory.
    #[error("{label} {path} is not a directory")]
    NotADirectory { label: &'static str, path: PathBuf },

    /// Refused filesystem operation because a path component was a symbolic link.
    #[error("refusing to {action} symlink {label} at {path}")]
    Symlink {
        action: &'static str,
        label: &'static str,
        path: PathBuf,
    },

    /// Refused update because target `SKILL.md` was not a regular file.
    #[error("refusing to update non-regular managed skill at {path}")]
    NotRegularFile { path: PathBuf },

    /// Refused update because target `SKILL.md` had multiple hard links (`nlink > 1`).
    #[error("refusing to update multiply hard-linked managed skill at {path} (nlink={nlink})")]
    HardLinked { path: PathBuf, nlink: u64 },

    /// Attempted to create a managed skill that already exists.
    #[error("Managed skill \"{name}\" already exists; use action \"update\" instead.")]
    SkillAlreadyExists { name: String },

    /// Attempted to update or delete a managed skill that does not exist.
    #[error(
        "Managed skill \"{name}\" does not exist{suffix}",
        suffix = if *suggest_create { "; use action \"create\" instead." } else { "." }
    )]
    SkillNotFound { name: String, suggest_create: bool },

    /// Generic autolearn error message.
    #[error("{0}")]
    Message(String),

    /// Error returned by an external host callback (e.g. `RefreshSkillsFn` or custom executor).
    #[error(transparent)]
    External(#[from] Box<dyn StdError + Send + Sync + 'static>),
}

impl AutoLearnError {
    /// Builds an [`AutoLearnError::PathIo`] error.
    #[must_use]
    pub fn path_io(op: &'static str, path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::PathIo {
            op,
            path: path.into(),
            source,
        }
    }

    /// Builds a generic [`AutoLearnError::Message`].
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }

    /// Wraps an external error from a host callback.
    #[must_use]
    pub fn external<E: StdError + Send + Sync + 'static>(err: E) -> Self {
        Self::External(Box::new(err))
    }

    /// Returns `true` when this error originated from context cancellation.
    #[must_use]
    pub fn is_canceled(&self) -> bool {
        match self {
            Self::Harness(e) => e.is_canceled(),
            Self::Llm(e) => e.is_canceled(),
            Self::Tool(e) => e.is_canceled(),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use noruma_harness::HarnessError;
    use noruma_llm::{CtxError, LlmError};

    use super::*;

    #[test]
    fn error_display_and_cancellation() {
        assert_eq!(
            AutoLearnError::SkillNotFound {
                name: "x".into(),
                suggest_create: true,
            }
            .to_string(),
            "Managed skill \"x\" does not exist; use action \"create\" instead."
        );
        assert_eq!(
            AutoLearnError::SkillNotFound {
                name: "x".into(),
                suggest_create: false,
            }
            .to_string(),
            "Managed skill \"x\" does not exist."
        );

        let canceled = AutoLearnError::Harness(HarnessError::Ctx(CtxError::Canceled));
        assert!(canceled.is_canceled());
        let llm_canceled = AutoLearnError::Llm(LlmError::Ctx(CtxError::Canceled));
        assert!(llm_canceled.is_canceled());
        assert!(!AutoLearnError::message("other").is_canceled());
    }
}
