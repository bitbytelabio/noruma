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
