# noruma-mcp

Model Context Protocol (**MCP 2.0 / `2026-07-28`**) stdio, stateless Streamable HTTP, and in-process tool client for `noruma`, with dual-stack automatic fallback to legacy MCP 1.x servers.

## Features

- **Stateless MCP 2.0 (`2026-07-28`) Core**: per-request `_meta` envelopes (`io.modelcontextprotocol/protocolVersion`, `clientInfo`, `clientCapabilities`), `server/discover`, protocol error codes (`-32020`, `-32021`, `-32022`), and `ttlMs`/`cacheScope` response caching with notification-driven invalidation.
- **Dual-Stack Compatibility**: probes `server/discover` with `2026-07-28` first and automatically falls back to legacy `initialize` + `notifications/initialized` (and `Mcp-Session-Id` on HTTP) when connecting to MCP 1.x servers.
- **Transports**:
  - `stdio`: newline-delimited JSON-RPC subprocess transport with non-blocking close, progress forwarding, subscriptions, and `notifications/cancelled`.
  - `http`: stateless Streamable HTTP (`POST` JSON + SSE) with strict mirroring headers (`MCP-Protocol-Version`, `Mcp-Method`, `Mcp-Name`, `Mcp-Param-*` from `x-mcp-header`) and static/dynamic auth headers.
- **Primitives & Extensions**:
  - Paginated & cached `tools/list`, `resources/list`, `resources/templates/list`, `resources/read`, `prompts/list`, `prompts/get`, `completion/complete`.
  - Rich `ContentBlock` conversion (`text`, `image`, `audio`, `resource_link`, `resource`) and `structuredContent`.
  - Fail-closed `ToolAnnotations` by default (`ClientConfig::trust_annotations = false`).
  - Multi Round-Trip Requests (MRTR / SEP-2322) with host `InputHandler` for form and URL elicitation.
  - Background tasks extension (`io.modelcontextprotocol/tasks`: `tasks/get`, `tasks/update`, `tasks/cancel`).
  - Unified notification streams (`subscriptions/listen`).

## Main Types

- `error::{McpError, Result}`
- `mcp::{Client, ClientConfig, InputHandler, Subscription, InProcessTool, in_process_server, InProcessToolSpec, InProcessServer, tool_name}`
- `stdio::{StdioConfig, connect_stdio, connect_stdio_with}`
- `http::{HttpConfig, HeaderProvider, connect_http}`
- `protocol::{PROTOCOL_VERSION_2_0, ProtocolMode, NegotiatedProtocol, DiscoverResult, ToolDef, CallToolResult, ...}`

## Usage

### Stdio client

```rust,no_run
use noruma_llm::context::Ctx;
use noruma_mcp::{Client, Result, StdioConfig};

# async fn example() -> Result<()> {
let client = Client::connect_stdio(
    &Ctx::background(),
    StdioConfig::new("my-server", "my-mcp-server"),
)
.await?;
let tools = client.tools(&Ctx::background()).await?;
client.close()?;
# Ok(())
# }
```

### Stateless Streamable HTTP client

```rust,no_run
use noruma_llm::context::Ctx;
use noruma_mcp::{Client, HttpConfig, Result};

# async fn example() -> Result<()> {
let client = Client::connect_http(
    &Ctx::background(),
    HttpConfig::new("remote", "https://mcp.example.com/mcp"),
)
.await?;
let tools = client.tools(&Ctx::background()).await?;
client.close()?;
# Ok(())
# }
```
