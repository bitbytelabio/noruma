# noruma-noa-adapter

Adapter wiring `noruma-noa` into `noruma-agentcore` sessions as a `Compactor` with persistent state and file/reuse archival.

## Main Types

- `Compactor`, `Session`, `Options`, `enable`, `enable_with_session`, `compress_tool`
- `FileArchiver`, `ReuseArchiver`, `StateStore`, `project`, `reassemble`

## Usage

```rust,no_run
use noruma_agentcore::Options as AgentOptions;
use noruma_noa_adapter::{Options as NoaOptions, enable_with_session};

# fn demo() -> noruma_noa_adapter::Result<()> {
let mut agent_opts = AgentOptions::default();
let _session = enable_with_session(&mut agent_opts, NoaOptions::default())?;
# Ok(()) }
```
