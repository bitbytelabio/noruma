# noruma-permission

Fail-closed four-stage permission evaluation pipeline gating tool execution.

## Main Types

- `Decision`, `Behavior`, `PermissionMode`, `Context`, `Request`, `ParsedRule`, `CanUseTool`
- `evaluate` — resolves deny rules, permission mode, allow rules, and interactive approval callback

## Usage

```rust,no_run
use noruma_permission::{Context, PermissionMode, Request, evaluate};

let req = Request {
    tool_name: "Read".into(),
    is_read_only: true,
    ctx: Context {
        mode: PermissionMode::Default,
        allowed: vec!["Read".into()],
        ..Context::default()
    },
    ..Request::default()
};
let decision = evaluate(&req);
let _ = decision;
```
