# noruma-hook

Lifecycle hook registry and callback runner for `PreToolUse`, `PostToolUse`, `Stop`, `SessionStart`, and `UserPromptSubmit`.

## Main Types

- `Registry`, `Event`, `EventType`, `HookResult`, `Func`, `func`

## Usage

```rust
use noruma_hook::{EventType, HookResult, Registry, func};

let mut hooks = Registry::new();
hooks.on(EventType::PRE_TOOL_USE, func(|_ctx, _ev| async { HookResult::default() }));
```

`mcp_session_meta(server, agent)` links an MCP server's trace to the noruma transcript by setting `_meta.<agent>_session_path` on its tool calls. For ida-mcp, launch `ida-mcp stdio --agent=noruma` and register:

```rust
hooks.on(PRE_TOOL_USE, mcp_session_meta("ida", "noruma"));
```
