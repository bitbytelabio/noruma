//! OAuth login and refresh flows for Anthropic (Claude Code Max) and OpenAI Codex.

pub mod anthropic;
pub mod callback;
pub mod codex;
pub mod pkce;

use std::fmt;

/// Login mode for interactive OAuth flows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoginMode {
    Browser,
    Device,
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
