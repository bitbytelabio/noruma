//! Error types for `noruma-hook`.

/// Errors produced when configuring or compiling lifecycle hooks.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HookError {
    /// A shell command hook was configured with an empty command string.
    #[error("hook: command must not be empty")]
    EmptyCommand,

    /// Invalid regex supplied as a hook matcher.
    #[error("hook: invalid matcher regex: {0}")]
    InvalidMatcher(#[from] regex::Error),
}

/// Crate-wide `Result` alias defaulting to [`HookError`].
pub type Result<T, E = HookError> = std::result::Result<T, E>;
