# noruma-harness

Core streaming agent loop coordinating model turns, parallel read-only and serial mutating tool execution, permission enforcement, hooks, compaction, and cancellation.

## Main Types

- `query::query`, `QueryInput`, `QueryDeps`, `Settlement`, `StopOutcome`
- `Event`, `Terminal`, `Compactor`, `HookRunner`, `Recorder`, `SubagentStarter`

`HookRunner::stop_after_tools` (default `false`) ends the loop cleanly after tool results are recorded, for terminal structured-output tools such as `final_output`.

## Usage

```rust
use noruma_harness::{QueryDeps, QueryInput, query::query};
use noruma_llm::Ctx;

let input = QueryInput {
    system: vec!["Be concise.".into()],
    ..Default::default()
};
let _events = query(&Ctx::background(), input, QueryDeps::default());
```
