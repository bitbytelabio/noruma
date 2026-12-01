# noruma-noa

Model-driven context-compression engine (NOA): reference assignment, boundary resolution, output pruning, archive rendering, nudging, and compression pipelines.

## Main Types

- `Config`, `CompressionState`, `CoreMessage`, `Tier`, `PipelineContext`
- `process_turn`, `apply_compression`, `decide_nudge`, `truncate_large_tool_outputs`, `compress_tool_schema`

## Usage

```rust
use noruma_noa::{create_initial_state, default_config};

let cfg = default_config();
let _state = create_initial_state(&cfg);
```
