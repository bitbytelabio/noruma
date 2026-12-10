//! In-process bridge to [kage](https://github.com/bitbytelabio/kage): runs the recording proxy
//! and its attack engines inside noruma and exposes them to the agent as deferred tools.
//!
//! Every connection a tool opens goes through the [`Guard`]: the target must resolve only to
//! public addresses (or to networks in [`ScopePolicy::allow_private_cidrs`]) and the
//! connection uses exactly the vetted addresses. Tool output is capped at 4 KiB and names
//! objects with `kage://` URIs ([`KageUri`]) that `kage_inspect` reads back in slices.

mod error;
mod guard;
mod runtime;
mod tools;
#[cfg(feature = "tui")]
pub mod tui;
mod uri;

pub use error::{KageError, Result};
pub use guard::{GateMode, Guard, ScopePolicy};
pub use runtime::{AlertSink, KageConfig, KageHandle, KageRuntime, OastConfig};
pub use uri::KageUri;

/// Names of the tools [`tools`] returns.
pub const TOOL_NAMES: [&str; 7] = [
    "kage_query",
    "kage_inspect",
    "kage_repeater",
    "kage_hook_reload",
    "kage_intruder_run",
    "kage_oast_poll",
    "kage_api_recover",
];

/// The kage tools bound to `handle`.
///
/// Register them as deferred tools, and frame their output as untrusted: it carries data from
/// the targets.
///
/// ```ignore
/// opts.extra_tools.extend(noruma_kage::tools(&handle));
/// opts.deferred_tools.extend(noruma_kage::TOOL_NAMES.map(String::from));
/// opts.untrusted_output_boundary = true;
/// ```
#[must_use]
pub fn tools(handle: &KageHandle) -> Vec<noruma_tool::tool::Tool> {
    tools::all(handle)
}
