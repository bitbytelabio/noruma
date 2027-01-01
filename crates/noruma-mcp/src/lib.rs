//! Model Context Protocol (MCP 2.0 / `2026-07-28`) stdio, stateless Streamable HTTP, and
//! in-process client for noruma, with dual-stack automatic fallback to legacy MCP 1.x servers.

mod base64;
mod cache;
pub mod error;
pub mod guard;
pub mod http;
pub mod mcp;
mod process;
pub mod protocol;
pub mod stdio;
mod transport;

pub use error::{McpError, Result};
pub use guard::{BlockedDial, DialGuard};
pub use http::HttpConfig;
pub use mcp::{
    Client, ClientConfig, ClientSource, InProcessServer, InProcessTool, InProcessToolSpec,
    InputHandler, Subscription,
};
pub use protocol::RpcError;
pub use stdio::StdioConfig;

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
