# noruma-noa-adapter

Adapter wiring `noruma-noa` into `noruma-agentcore` sessions as a `Compactor` with persistent state and file/reuse archival.

## Main Types

- `Compactor`, `Session`, `Options`, `enable`, `enable_with_session`, `new_compress_tool`
- `FileArchiver`, `ReuseArchiver`, `StateStore`, `project`, `reassemble`

## Usage

```rust
use noruma_agentcore::Options as AgentOptions;
use noruma_noa_adapter::{Options as NoaOptions, enable};

let mut agent_opts = AgentOptions::default();
let _session = enable(&mut agent_opts, NoaOptions::default());
```
