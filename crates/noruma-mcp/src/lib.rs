//! Model Context Protocol (MCP 2.0 / `2026-07-28`) stdio, stateless Streamable HTTP, and
//! in-process client for noruma, with dual-stack automatic fallback to legacy MCP 1.x servers.

mod cache;
pub mod http;
pub mod mcp;
mod process;
pub mod protocol;
pub mod stdio;
mod transport;
