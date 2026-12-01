//! OAuth login and refresh flows for Anthropic (Claude Code Max) and OpenAI Codex.

pub mod anthropic;
pub mod callback;
pub mod codex;
pub mod pkce;

/// Login mode for interactive OAuth flows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoginMode {
    Browser,
    Device,
}
