# noruma-permission

Fail-closed four-stage permission evaluation pipeline gating tool execution.

## Main Types

- `Decision`, `Mode`, `Request`, `Rule`, `Config`, `CanUseTool`
- `evaluate` — resolves deny rules, permission mode, allow rules, and interactive approval callback

## Usage

```rust
use noruma_permission::{Config, Request, evaluate, mode};
use noruma_llm::Ctx;

let cfg = Config {
    mode: mode::DEFAULT.into(),
    allowed_tools: vec!["Read".into()],
    ..Default::default()
};
let decision = evaluate(&Ctx::background(), &cfg, Request::new("Read", "{}")).await;
```
