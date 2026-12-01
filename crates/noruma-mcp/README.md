# noruma-mcp

Model Context Protocol (MCP) stdio JSON-RPC client and in-process tool servers exposing tools as `mcp__<server>__<tool>`.

## Main Types

- `mcp::{Client, InProcessServer, ToolDef, tools}`
- `stdio::{StdioClient, StdioConfig}`

## Usage

```rust
use noruma_mcp::stdio::{StdioClient, StdioConfig};

let cfg = StdioConfig {
    command: "my-mcp-server".into(),
    ..Default::default()
};
let _client = StdioClient::start(cfg);
```
