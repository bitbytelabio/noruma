//! OAuth login and refresh flows for Anthropic (Claude Code Max) and OpenAI Codex.

pub mod anthropic;
pub mod callback;
pub mod codex;
pub mod pkce;

use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::store::AuthProvider;

/// How long a started login stays finishable.
pub const LOGIN_TTL: Duration = Duration::from_mins(10);

/// Login mode for interactive OAuth flows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LoginMode {
    Browser,
    Device,
}

/// What the user needs to complete a started login: open `url` (and, for a device login, enter
/// `user_code` there), then finish it with [`crate::Pool::login_finish`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoginChallenge {
    /// Handle passed back to [`crate::Pool::login_finish`].
    pub id: String,
    pub provider: AuthProvider,
    pub mode: LoginMode,
    /// Authorize URL (browser) or verification page (device).
    pub url: String,
    /// Code to enter on the verification page (device logins only).
    pub user_code: Option<String>,
    /// Unix milliseconds after which the login can no longer be finished.
    pub expires_at_ms: i64,
}

/// Server-side half of a started login: the secrets needed to finish it. Never shown to the user.
#[derive(Clone)]
pub struct PendingLogin {
    pub(crate) provider: AuthProvider,
    pub(crate) mode: LoginMode,
    /// PKCE verifier (browser logins).
    pub(crate) verifier: String,
    /// OAuth `state` the callback must echo (browser logins).
    pub(crate) state: String,
    pub(crate) redirect_uri: String,
    /// Device-flow handle and user code (device logins).
    pub(crate) device_auth_id: Option<String>,
    pub(crate) user_code: Option<String>,
    /// Seconds between device-flow polls, as the server asked.
    pub(crate) poll_interval_secs: u64,
    pub(crate) expires_at_ms: i64,
}

impl PendingLogin {
    /// Provider this login signs in to.
    #[must_use]
    pub fn provider(&self) -> AuthProvider {
        self.provider
    }

    /// Mode of this login.
    #[must_use]
    pub fn mode(&self) -> LoginMode {
        self.mode
    }

    /// Unix milliseconds after which the login can no longer be finished.
    #[must_use]
    pub fn expires_at_ms(&self) -> i64 {
        self.expires_at_ms
    }
}

impl fmt::Debug for PendingLogin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The verifier, state and device handle are secrets.
        f.debug_struct("PendingLogin")
            .field("provider", &self.provider)
            .field("mode", &self.mode)
            .field("redirect_uri", &self.redirect_uri)
            .field("expires_at_ms", &self.expires_at_ms)
            .finish_non_exhaustive()
    }
}

/// Unix milliseconds [`LOGIN_TTL`] from now.
pub(crate) fn login_expiry_ms() -> i64 {
    crate::store::now_ms().saturating_add(i64::try_from(LOGIN_TTL.as_millis()).unwrap_or(i64::MAX))
}

impl LoginMode {
    /// Canonical lowercase login mode name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Browser => "browser",
            Self::Device => "device",
        }
    }
}

impl fmt::Display for LoginMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
