# noruma-tool

Fail-closed tool contract, schema validator, registry, and built-in coding-agent toolset (`Read`, `Write`, `Edit`, `MultiEdit`, `LS`, `Glob`, `Grep`, `Bash`, `WebFetch`, `WebSearch`, `TodoWrite`, `AskUserQuestion`, background tasks, and deferred tool discovery).

## Main Types

- `tool::{Tool, CoreTool, ToolSpec, build}`, `registry::Registry`
- `files`, `bash`, `search`, `webfetch`, `websearch`, `todo`, `ask`, `task`, `deferred`

## Usage

```rust
use noruma_tool::{files::default_tools, registry::Registry};

let mut registry = Registry::new();
for tool in default_tools() {
    registry.register(tool);
}
```
