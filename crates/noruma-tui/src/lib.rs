//! Terminal UI for noruma agent sessions.
//!
//! [`TuiRunner`] drives one [`noruma_agentcore::Session`] in a full-screen ratatui app: the
//! Agent tab streams the transcript, a composer sends prompts (or steering messages while a turn
//! runs), and modals answer the session's permission and `AskUserQuestion` callbacks through a
//! [`Bridge`]. Hosts add tabs with [`TuiTabPlugin`]; the agent status is reported to terminal
//! multiplexers as OSC 7501 (see [`encode_status`]).
//!
//! Plugins build their widgets with the re-exported [`ratatui`], [`crossterm`] and
//! [`ratatui_textarea`] so the versions match the runner's.

pub use {crossterm, ratatui, ratatui_textarea};

mod app;
mod bridge;
mod driver;
mod layout;
mod osc;
mod plugin;
mod render;
mod runner;
mod theme;
mod transcript;

pub use bridge::Bridge;
pub use osc::{BlockKind, MuxStatus, encode_status};
pub use plugin::{PluginAction, PluginCtx, PluginEvent, PluginSender, TuiTabPlugin};
pub use runner::{TuiError, TuiRunner};
