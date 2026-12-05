//! Typed error hierarchy for `noruma-auth` powered by `thiserror`.

use noruma_llm::LlmError;

use crate::oauth::LoginMode;
use crate::store::AuthProvider;

/// Convenient result alias using [`AuthError`].
pub type Result<T, E = AuthError> = std::result::Result<T, E>;

/// Errors produced by `noruma-auth` credential storage, configuration, OAuth, and pool operations.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AuthError {
    /// SQLx query or connection failure.
    #[error("{0}")]
    Sqlx(#[from] sqlx::Error),

    /// HTTP transport failure.
    #[error("{0}")]
    Http(#[from] reqwest::Error),

    /// JSON serialization or deserialization failure.
    #[error("{0}")]
    Json(#[from] serde_json::Error),

    /// Invalid URL syntax.
    #[error("invalid url: {0}")]
    Url(#[from] url::ParseError),

    /// Filesystem or network I/O failure.
    #[error("{0}")]
    Io(#[from] std::io::Error),

    /// Underlying `noruma-llm` provider error.
    #[error(transparent)]
    Llm(#[from] LlmError),

    /// Unknown provider name (expected `"anthropic"` or `"openai-codex"`).
    #[error("unknown provider {0:?} (expected \"anthropic\" or \"openai-codex\")")]
    UnknownProvider(String),

    /// Unsupported OAuth login mode for the selected provider.
    #[error("{mode} login is not supported for {provider}")]
    UnsupportedLoginMode {
        provider: AuthProvider,
        mode: LoginMode,
    },

    /// Referenced credential does not exist (or was removed concurrently).
    #[error("credential not found: {0}")]
    CredentialNotFound(String),

    /// OAuth login, callback, or token refresh failure.
    #[error("{0}")]
    OAuth(String),

    /// A device login the user has not approved yet; finishing it again may succeed.
    #[error("login not completed yet: approve the code in the browser, then finish again")]
    LoginPending,

    /// Invalid database or pool configuration.
    #[error("{0}")]
    InvalidConfig(String),

    /// Database backend operation error with context.
    #[error("{0}")]
    Database(String),

    /// Generic error message.
    #[error("{0}")]
    Message(String),
}

impl AuthError {
    /// Builds an [`AuthError::OAuth`] error.
    #[must_use]
    pub fn oauth(msg: impl Into<String>) -> Self {
        Self::OAuth(msg.into())
    }

    /// Builds an [`AuthError::InvalidConfig`] error.
    #[must_use]
    pub fn invalid_config(msg: impl Into<String>) -> Self {
        Self::InvalidConfig(msg.into())
    }

    /// Builds an [`AuthError::Database`] error.
    #[must_use]
    pub fn database(msg: impl Into<String>) -> Self {
        Self::Database(msg.into())
    }

    /// Builds an [`AuthError::CredentialNotFound`] error.
    #[must_use]
    pub fn credential_not_found(msg: impl Into<String>) -> Self {
        Self::CredentialNotFound(msg.into())
    }

    /// Builds a generic [`AuthError::Message`] error.
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }
}
