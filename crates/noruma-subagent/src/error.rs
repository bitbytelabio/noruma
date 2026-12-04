//! Typed error hierarchy for `noruma-subagent` powered by `thiserror`.

use std::error::Error as StdError;
use std::path::PathBuf;

use crate::registry::AgentStatus;

/// Convenient result alias using [`SubagentError`].
pub type Result<T, E = SubagentError> = std::result::Result<T, E>;

/// Errors produced by `noruma-subagent` definition parsing, registry, isolation, and factories.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SubagentError {
    /// Agent definition name failed format validation (`[a-z0-9][a-z0-9_-]*`).
    #[error("agent name {0:?} must match [a-z0-9][a-z0-9_-]*")]
    InvalidAgentName(String),

    /// Agent definition name is reserved (`main` or `all`).
    #[error("agent name {0:?} is reserved")]
    ReservedAgentName(String),

    /// Agent definition has an empty description.
    #[error("agent {0:?} has no description")]
    MissingDescription(String),

    /// Agent frontmatter failed to parse as YAML.
    #[error("invalid frontmatter: {0}")]
    InvalidFrontmatter(#[from] serde_norway::Error),

    /// Agent frontmatter `output` field was not a JSON Schema object.
    #[error("output must be a JSON Schema object")]
    InvalidOutputSchema,

    /// Unknown permission mode string.
    #[error(transparent)]
    InvalidPermissionMode(#[from] noruma_permission::ParsePermissionModeError),

    /// Error while parsing an agent definition file, attributed to its source path.
    #[error("{path}: {source}")]
    DefinitionFile {
        path: PathBuf,
        #[source]
        source: Box<SubagentError>,
    },

    /// Requested agent id does not exist in the registry.
    #[error("unknown agent {id:?}; known: {known}")]
    UnknownAgent { id: String, known: String },

    /// Requested agent is not in a resumable state.
    #[error("agent {id:?} is {status} and cannot be resumed")]
    AgentNotResumable { id: String, status: AgentStatus },

    /// Subagent runtime / tree has already been dropped.
    #[error("the subagent runtime is closed")]
    RuntimeClosed,

    /// Worktree isolation requested outside a git repository.
    #[error("isolated: {path} is not inside a git repository")]
    NotAGitRepo { path: PathBuf },

    /// Failed to spawn or communicate with `git` during worktree isolation.
    #[error("git {args}: {source}")]
    GitIo {
        args: String,
        #[source]
        source: std::io::Error,
    },

    /// `git` exited with a non-zero status during worktree isolation.
    #[error("git {args} failed: {stderr}")]
    GitCommand { args: String, stderr: String },

    /// Filesystem I/O failure attributed to an operation and path.
    #[error("{op} {path}: {source}")]
    PathIo {
        op: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// I/O error.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// Upstream tool or background task manager error.
    #[error(transparent)]
    Tool(#[from] noruma_tool::ToolError),

    /// Upstream harness error.
    #[error(transparent)]
    Harness(#[from] noruma_harness::HarnessError),

    /// Upstream LLM provider error.
    #[error(transparent)]
    Llm(#[from] noruma_llm::LlmError),

    /// Execution context cancellation or deadline exceeded.
    #[error(transparent)]
    Ctx(#[from] noruma_llm::CtxError),

    /// Generic subagent error message.
    #[error("{0}")]
    Message(String),

    /// Error returned by an external host [`crate::ChildFactory`] implementation.
    #[error(transparent)]
    External(#[from] Box<dyn StdError + Send + Sync + 'static>),
}

impl SubagentError {
    /// Builds a [`SubagentError::PathIo`] error.
    #[must_use]
    pub fn path_io(op: &'static str, path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::PathIo {
            op,
            path: path.into(),
            source,
        }
    }

    /// Builds a generic [`SubagentError::Message`].
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }

    /// Wraps an external error from a host [`crate::ChildFactory`] implementation.
    #[must_use]
    pub fn external<E: StdError + Send + Sync + 'static>(err: E) -> Self {
        Self::External(Box::new(err))
    }

    /// Returns `true` when this error represents context cancellation.
    #[must_use]
    pub fn is_canceled(&self) -> bool {
        match self {
            Self::Ctx(noruma_llm::CtxError::Canceled) => true,
            Self::Llm(e) => e.is_canceled(),
            Self::Tool(e) => e.is_canceled(),
            Self::Harness(e) => e.is_canceled(),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;

    #[test]
    fn formats_variants_and_detects_cancellation() {
        let def_err = SubagentError::DefinitionFile {
            path: PathBuf::from("/agents/scout.md"),
            source: Box::new(SubagentError::MissingDescription("scout".into())),
        };
        assert_eq!(
            def_err.to_string(),
            "/agents/scout.md: agent \"scout\" has no description"
        );
        assert!(!def_err.is_canceled());

        let unknown = SubagentError::UnknownAgent {
            id: "ghost".into(),
            known: "(none)".into(),
        };
        assert_eq!(
            unknown.to_string(),
            "unknown agent \"ghost\"; known: (none)"
        );

        let not_resumable = SubagentError::AgentNotResumable {
            id: "w".into(),
            status: AgentStatus::Failed,
        };
        assert_eq!(
            not_resumable.to_string(),
            "agent \"w\" is failed and cannot be resumed"
        );

        let path_err = SubagentError::path_io(
            "copy",
            "/tmp/a",
            io::Error::new(io::ErrorKind::NotFound, "missing"),
        );
        assert!(path_err.to_string().starts_with("copy /tmp/a: "));

        let ext = SubagentError::external(io::Error::other("host"));
        assert_eq!(ext.to_string(), "host");

        assert!(SubagentError::Ctx(noruma_llm::CtxError::Canceled).is_canceled());
        assert!(!SubagentError::Ctx(noruma_llm::CtxError::DeadlineExceeded).is_canceled());
        assert!(
            SubagentError::Tool(noruma_tool::ToolError::Ctx(noruma_llm::CtxError::Canceled))
                .is_canceled()
        );
    }
}
