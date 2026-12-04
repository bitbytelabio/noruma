//! Debug Adapter Protocol client and the Debug tool for noruma.

pub mod adapters;
pub mod client;
pub mod error;
pub mod framing;
pub mod ida;
pub mod session;
pub mod symbols;
pub mod tool;

pub use adapters::AdapterSpec;
pub use error::{DapError, Result};
pub use session::{DebugManager, DebugOptions};
pub use tool::debug_tool;
