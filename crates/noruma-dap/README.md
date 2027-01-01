# noruma-dap

Debug Adapter Protocol client and `Debug` tool for `noruma`. Use it when an agent needs to launch or attach a debugger, set breakpoints, step, inspect frames/variables/memory, or coordinate debugging with exported IDA symbols.

## Main Types

- `DebugManager` — owns the active debug session, loaded IDA symbol maps, and lifecycle shutdown
- `DebugOptions` — adapter overrides, optional `launcher` command prefix, and `ignore_config_files`
- `AdapterSpec` — adapter definition matching the `dap.json` schema
- `debug_tool` — builds the `Debug` tool (also available via `DebugManager::tool`)
- `DapError`, `Result` — error and result types

## Usage

```rust,no_run
use noruma_dap::{DebugManager, DebugOptions};

let manager = DebugManager::new(DebugOptions::default(), ".");
let _tool = manager.tool();
```

## Limits and Rules

- One debug session is active per `DebugManager` at a time.
- Built-in adapters: `gdb` (`-i dap`), `lldb-dap`, `debugpy` (`python3 -m debugpy.adapter`), `dlv` (`dap`), and `rdbg`.
- Adapter merge order (later wins per field): built-ins, `$NORUMA_HOME/dap.json`, `<working_dir>/.noruma/dap.json`, `<working_dir>/.dap.json`, `<working_dir>/dap.json`, then `DebugOptions::adapters`. Setting `ignore_config_files = true` skips all four files.
- `lldb-dap` defaults to `stopOnEntry: true` on attach because omitting it causes `lldb-dap` to resume on `configurationDone`.
- Out of 31 `Debug` actions, 12 read-only actions (`output`, `threads`, `stack_trace`, `scopes`, `variables`, `disassemble`, `read_memory`, `loaded_sources`, `modules`, `sessions`, `load_symbols`, `rebase`) auto-allow; mutating actions ask for approval, and `launch`/`attach` include the resolved adapter command in the prompt.
- Action wait `timeout` is clamped to `5..=300` seconds (default `30`).
- `ida_setup` writes `$NORUMA_HOME/dap/export_symbols.py`; after loading a `noruma-symbols/1` JSON map with `load_symbols`, address parameters accept `ida:<name>[+off]` and `ida:<module>!<name>`.
