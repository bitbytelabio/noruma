# noruma-hook

Lifecycle hook registry and callback runner for `PreToolUse`, `PostToolUse`, `Stop`, `SessionStart`, and `UserPromptSubmit`.

## Main Types

- `Registry`, `Event`, `HookEventKind`, `HookResult`, `HookDecision`, `Func`, `func`

## Usage

```rust,no_run
use noruma_hook::{HookEventKind, HookResult, Registry, func, mcp_session_meta};

let mut hooks = Registry::new();
hooks.on(
    HookEventKind::PreToolUse,
    func(|_ctx, _ev| Box::pin(async { HookResult::default() })),
);
hooks.on(HookEventKind::PreToolUse, mcp_session_meta("ida", "noruma"));
```

`mcp_session_meta(server, agent)` links an MCP server's trace to the noruma transcript by setting `_meta.<agent>_session_path` on its tool calls. For ida-mcp, launch `ida-mcp stdio --agent=noruma` before registering it.
