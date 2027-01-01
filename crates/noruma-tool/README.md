# noruma-tool

Fail-closed tool contract (`CoreTool`), JSON Schema validator, ordered `Registry`, and built-in coding-agent tools.

## Features

All features are enabled by default:

- `doc-readers`: PDF, DOCX, zip/tar archive, and SQLite support in `Read`.
- `eval-js`: embedded JavaScript/TypeScript kernel (QuickJS + `oxc` type stripping) in `Eval`.
- `eval-rhai`: embedded Rhai kernel in `Eval`.

Python in `Eval` is always compiled.

## Re-exports

At the crate root: `CoreTool`, `Tool`, `ToolContext`, `ToolResult`, `ToolError`, `BadPatternError`, `Result`, `LinuxBackend`, `NetworkPolicy`, `SandboxConfig`, `SandboxFallback`, `SandboxMode`.

## Public modules

**Contracts and infrastructure**

- `tool`: `CoreTool`, `Tool`, `Brief`, `Spec`, `ToolContext`, `ToolResult`, `ProgressInfo`, `EmitFn`, `DispatchFn`, `build`, `run_fn`, `text`, `error_result`, `always`, `constant`, `allow_read_only`, `progress`
- `registry`: `Registry`, `default_tools`, `default_tools_with`
- `schema`: JSON Schema subset validator and input correction
- `input`: JSON decoding helpers for tool inputs
- `error`: `ToolError`, `BadPatternError`, `Result`
- `helpers`: output capping (`DEFAULT_MAX_OUTPUT` = 30,000 bytes, spilling to `output_dir`) and path resolution
- `sys`, `process`, `pty`, `vt10x`, `http`, `html`: OS/PATH abstraction, subprocess and process-group management, Unix PTY spawning, VT10x terminal emulator, HTTP transport, HTML5 parser
- `sandbox`: OS-level sandboxing for shell subprocesses (Seatbelt on macOS, backends on Linux)
- `script`: `ScriptTools`, `ScriptScope`, `ScriptCall`, `Address`, `Example`, limits (`MAX_PARALLEL`, `MAX_CALLS`, `MAX_DEPTH`, `MAX_ANSWER`), and shell CLI/link handling
- `deferred`: `SearchExtraTools` and `ExecuteExtraTool` with `UnlockSet` and `ToolList`

**Built-in tools**

- `files`: `Read`, `Write`
- `edit`: `Edit`, `MultiEdit`, `apply_patch` (per-model variant selection and syntax auto-repair)
- `search`: `Glob`, `Grep`
- `ast`: `AstGrep`, `AstEdit`
- `find`: `Find` (lexical pre-rank + judge model semantic search)
- `bash`: `Bash` (safety floor, foreground/background execution, supervised tool commands on Linux)
- `eval`: `Eval` (`EvalOptions`, `EvalLanguage`, `EvalHandle`, `eval_tool`, `eval_tool_with_handle`)
- `sleep`: `sleep`
- `webfetch`: `WebFetch`
- `websearch`: `web_search`
- `todo`: `TodoWrite` and `TodoStore`
- `ask`: `AskUserQuestion`
- `task` / `task_tools`: background task `Manager` and `Monitor`, `TaskList`, `TaskOutput`, `TaskStop`, `Wait`
- `shell_session` / `shell_tools`: interactive PTY `shell_open`, `shell_send`, `shell_read`, `shell_close`, `shell_list`

## Usage

```rust
use noruma_tool::eval::{EvalOptions, eval_tool};
use noruma_tool::registry::{Registry, default_tools};

let registry = Registry::new(default_tools());
registry.add(eval_tool(EvalOptions::default()));
let schemas = registry.schemas();
```
