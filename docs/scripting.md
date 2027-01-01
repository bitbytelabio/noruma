# Scripts and tools

Scripts running inside `Eval` and (on Linux) `Bash` can call the agent's other tools directly. Every nested call runs through the same lookup, validation, permission, and hook pipeline as a model call.

## 1. Eval

`Eval` keeps one persistent kernel per language and passes nested calls over the host's `ToolContext::dispatch`. `eval_tool_with_handle` returns an `EvalHandle` whose `shutdown()` stops the Python process group and embedded engines.

### Kernels and Cargo features

| Kernel | `language` value (aliases) | Cargo feature (`noruma-tool`) | Runtime |
|---|---|---|---|
| Python | `python` (`py`) | always on | Subprocess (`driver.py`); resolves `EvalOptions::python`, `$VIRTUAL_ENV`, `$CONDA_PREFIX`, `.venv`, `venv`, or a managed venv built by `uv` (or `python3 -I -m venv` when `system_packages` is `true`) |
| JavaScript / TypeScript | `js` (`javascript`, `ts`, `typescript`) | `eval-js` (default on) | Embedded QuickJS via `rquickjs`, types stripped by `oxc`; no npm or `node:` modules |
| Rhai | `rhai` | `eval-rhai` (default on) | Embedded `rhai::Engine` |

The `Eval` tool description and `language` JSON Schema `enum` list only the languages enabled in the current build (`eval/mod.rs:description`).

### `EvalOptions`

All fields of `noruma_tool::eval::EvalOptions` and their `Default` values:

| Field | Default | Meaning |
|---|---|---|
| `python: String` | `""` | Explicit Python interpreter path; empty runs the lookup above |
| `venv_dir: PathBuf` | `PathBuf::new()` | Managed venv path; empty uses `<cache_dir>/noruma/eval/venv` |
| `packages: Vec<String>` | `vec![]` | Packages installed into the managed venv (rebuilt when the `.noruma-eval` marker changes) |
| `system_packages: bool` | `false` | Build the managed venv from `python3` on `PATH` and add a `shared.pth` so its packages remain importable |
| `default_timeout: Duration` | `30s` | Per-call timeout when `timeout` is omitted or `<= 0` |
| `default_language: EvalLanguage` | `EvalLanguage::Python` | Language used when `language` is omitted (`EvalOptions::js_default()` sets `EvalLanguage::Js`) |
| `js_memory_limit: usize` | `512 << 20` (512 MiB) | QuickJS heap cap; `0` means unlimited |
| `launcher: Vec<String>` | `vec![]` | Command prefix (`launcher[0] launcher[1..] <program>`) for Python, `uv`, and subprocesses started by JS/Rhai (also routes JS/Rhai `readFile`/`writeFile` through `sh` and disables JS `%load`) |

### Calling tools from code

Every tool is exposed via `tool.<Name>(...)` or `tool("<Name>", ...)`. A tool call returns the full answer as text.

| Task | Python | JavaScript / TypeScript | Rhai |
|---|---|---|---|
| Single call | `await tool.Read(file_path="a.rs")` (or `tool.Read({"file_path": "a.rs"})`) | `await tool.Read({ file_path: "a.rs" })` | `tool.Read(#{ file_path: "a.rs" })` |
| JSON answer | `await tool.json("traffic_get", id=7)` | `await tool.json("traffic_get", { id: 7 })` | `tool.json("traffic_get", #{ id: 7 })` |
| Many calls at once | `await tool.all([["Read", {"file_path": "a.rs"}], ["Read", {"file_path": "b.rs"}]])` | `await tool.all([["Read", { file_path: "a.rs" }], ["Read", { file_path: "b.rs" }]])` | `tool.all([["Read", #{ file_path: "a.rs" }], ["Read", #{ file_path: "b.rs" }]])` |

`tool.json` parses the tool's text response as JSON (`json.loads`, `JSON.parse`, or `serde_json::from_str`). `tool.all` starts all listed calls before waiting for results (`asyncio.gather`, `Promise.all`, or sending all requests before calling `blocking_recv`).

The last expression statement of a cell is its returned value, formatted after `→ `. In Python and JS, if that last expression is a tool call without `await` (a coroutine or a promise), it is awaited before returning. A Python `Task` or `Future` is shown as it is.

### Errors

Failed tool calls fail as follows:

- Python: raises `ToolError(Exception)` with the tool's error text.
- JS/TS: rejects with `ToolError extends Error` (`err.name === "ToolError"`).
- Rhai: returns an error string prefixed with `"ToolError: "`, catchable with `try { ... } catch (e) { ... }`.

Inside any `Eval` cell, calling `Eval` (directly or through `ExecuteExtraTool`) is refused so the cell cannot deadlock waiting on its own kernel.

### Persistence and helpers

- Python keeps module globals `g` (variables, imports, functions, classes) across cells; supports `%pip install <pkgs>`, `!cmd` lines, and `display_image(bytes | base64 | matplotlib_fig, media_type="image/png")`.
- JS/TS rewrites top-level `const`/`let`/`var`/`function`/`class`/`import` onto `globalThis` so bindings persist and can be redeclared; supports `!cmd` lines, `%load <path>` (up to `MAX_LOAD_DEPTH` = 8, off when `launcher` is set), `sh(cmd)`, `readFile`/`writeFile`, `sleep`/`setTimeout`/`clearTimeout`, and `displayImage(bytes | base64, mime="image/png")`. Local relative/absolute ESM imports work when `launcher` is empty; `%pip`, `%bun`, and `%environment` are rejected.
- Rhai keeps `Scope` variables and compiled `fn` definitions across cells; supports `print`, `debug`, `sh(cmd)`, `read_file`, and `write_file`. No image helper exists.
- Passing `reset: true` kills and restarts only the selected language's kernel, dropping its state.

### Timeouts and output limits

- `timeout` is in integer seconds; values above `MAX_TIMEOUT` (600 s) clamp to 600 s.
- While nested tool calls are in flight, the cell timeout clock stands still (`eval/cell.rs:run_cell`), bounded by `MAX_TIMEOUT` (600 s) from the start of the cell.
- On timeout or cancellation, pending tool calls are canceled and answered with `INTERRUPTED` (`"eval cell was interrupted"`). The engine gets `INTERRUPT_GRACE` (2 s; JS waits `SETTLE` = 1 s before abandoning its thread) to interrupt and keep state; if unresponsive, it is killed and restarted on the next call.
- `REPLY_LIMIT` (60 s) bounds how long an engine may take to read a reply from the host.
- Each of `stdout`, `stderr`, `value`, and `error` (and each stream of JS/Rhai `sh()`) is capped at `MAX_CELL_TEXT` (8 MiB, counted in characters in Python `driver.py` and bytes in `eval/engine.rs`). Progress streams roughly every `PROGRESS_EVERY` (200 ms), sending the last `PROGRESS_TAIL` (2,000) characters.
- `MAX_STDERR_BYTES` (64 KiB) caps captured raw subprocess stderr in Python. `MAX_LINE` (64 MiB) caps one NDJSON protocol line from Python (`eval/python_port.rs`).
- Images emitted by a cell are capped at `MAX_CELL_IMAGES` (20 per cell; Python raises `ValueError`, JS logs to stderr and drops extras). Images returned by nested tool calls attach to the `Eval` result up to `MAX_ANSWER` (32 MiB) total per cell; excess images are dropped with a note.

## 2. Bash on Linux

When `ScriptTools::launcher` is `Some(...)` on Linux, `Bash` runs each command under `noruma_toolcmd::supervise`. The supervisor puts symlinks for callable tools and `tool` (and `cat` when address schemes exist) in a private directory prepended to `PATH`, and adds the directory to `PYTHONPATH`.

### Invoking tools as commands

- Each callable tool (except `SearchExtraTools` and `ExecuteExtraTool`, which are replaced by direct names) gets a command symlink, plus a dashed alias if its name contains `_`.
- Names already used by shell builtins or common programs (`TAKEN` in `script/mod.rs`), `tool`, `cat`, or any executable already on `PATH` are not shadowed. Call them with `tool <name> ...`.
- `tool`, `tool --help`, and `tool --list` list all callable tools with their first sentence.
- Argument parsing (`script/cli.rs`) follows the tool's JSON Schema:
  - Flags: `--name value` or `--name=value`; dashes match underscores case-insensitively.
  - Booleans: `--flag`, `--flag true|false`, or `--no-flag`.
  - Lists: repeat `--name value` or pass a JSON array `["a","b"]`.
  - Required top-level string, integer, number, or enum parameters may be passed positionally. A bare `{...}` object sets base fields.
  - `-j JSON`, `-j @file`, or `-j -` (stdin) loads a base JSON object; explicit flags override it. The client reads `@file` or `-` only when `-j` is an option (not the value of a preceding flag); the host confirms ambiguous cases with `Body::Read`.
  - `--` ends option parsing.
  - `<tool> --help` (or `-h`) prints usage and flags; `<tool> --help <word>` filters the help and `<details>` block to lines matching `<word>`.
- File tools (`Read`, `Write`, `Edit`, `MultiEdit`, `LS`, `Glob`, `Grep`, `Find`, `AstGrep`, `AstEdit`) resolve relative `file_path`, `path`, and `paths` against the script's `cwd`.
- Images returned by a tool are saved as `<tool>-<n>.<ext>` in `cwd` (falling back to the temp dir). If no text preceded the image, the path is written to stdout; otherwise it goes to stderr.
- Tool commands share the `Bash` clock (`timeout_ms`, default 120,000 ms, max 600,000 ms), which pauses while tool calls run, bounded by `MAX_RUN` (600 s, or `timeout` if larger).

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Tool succeeded |
| `1` | Tool returned an error, or the host call ended / link was lost (`FAILED`) |
| `2` | Bad flags, unknown tool, invalid JSON, missing file for `-j @file`, non-UTF-8 argument, or input over `MAX_INPUT` (`USAGE`) |
| `141` | Output pipe closed before the answer finished (`BROKEN_PIPE`); cancels the call on the host |
| `125` | Supervisor lost the host before starting the command (`NOT_STARTED`); command never runs |

### Addresses with `cat`

When address schemes are available, `cat` wraps the system `cat`:

- Built-in schemes (added when their backing tool is registered and not overridden):
  - `proc://<id>` calls `TaskOutput` with `task_id` and `max_bytes: MAX_ANSWER` (bare digits get prefix `task_`, so `cat proc://3` sends `task_3`).
  - `skill://<name>` calls `Skill` with `skill`.
- Plain file paths and arguments after `--` go to the first other `cat` on `PATH` (or `/bin/cat`). Options such as `-n` are rejected with exit code `2` when combined with an address; pipe instead (`cat proc://3 | cat -n`).

### Python module `import tool`

The supervisor writes `tool.py` into `$NORUMA_TOOLS` (prepended to `PYTHONPATH`). It requires Python 3.8+, uses only the standard library, and connects directly to `$NORUMA_TOOLS/sock` with no subprocess per call. Calls are synchronous (no `await`).

```python
import tool

out = tool.Grep(pattern="TODO", path="src")   # keyword or dict args; returns str
data = tool.json("traffic_get", {"id": 7})    # parses stdout JSON
many = tool.all([["Read", {"file_path": "a.rs"}], ["Read", {"file_path": "b.rs"}]])
```

- `tool(name, args=None, /, **kw)` and `tool.<name>(args=None, /, **kw)` return the tool's output string; `tool.all` runs up to 16 calls concurrently, preserves input order, and raises on the first failure.
- Failures raise `tool.ToolError` with stderr text. After the command ends, calls raise `ToolError("tool: the call that started this command has ended; tools answer only while it runs")`.
- Input limit is `MAX_INPUT` (16 MiB). Images returned without preceding text produce their saved path as a line in the return value; images returned with text are saved to `<tool>-<n>.<ext>` and their path is written to `sys.stderr`.

## 3. Setting it up

The host binary can serve both as client and supervisor. Call `ScriptTools::install()` early in `main` (first call wins via `OnceLock`). Per-run overrides go in `noruma_harness::query::QueryInput::script_tools`.

```rust,no_run
fn main() {
    let mut args = std::env::args_os();
    let program = args.next().unwrap_or_default();
    // Started by the name of a tool, inside a command.
    if noruma::toolcmd::is_client(&program) {
        std::process::exit(noruma::toolcmd::run_client(&program, args.collect()).into());
    }
    let args: Vec<_> = args.collect();
    #[cfg(target_os = "linux")]
    if args.first().is_some_and(|arg| arg == "--supervise") {
        let command = std::process::Command::new(&args[1]);
        let hello = std::env::var_os(noruma::toolcmd::ENV_LINK).unwrap_or_default();
        let status = noruma::toolcmd::supervise(command, args[2..].to_vec(), &hello);
        std::process::exit(status.into());
    }
    let this = std::env::current_exe().expect("the path of this program");
    noruma::tool::script::ScriptTools {
        launcher: Some(vec![this.to_string_lossy().into_owned(), "--supervise".into()]),
        ..Default::default()
    }
    .install();
    // … run sessions
}
```

If `launcher` is `Some(vec![])`, the `bash` found on `PATH` must supervise itself when `NORUMA_TOOL_LINK` (`noruma_toolcmd::ENV_LINK`) is set. `launcher: None` disables `Bash` tool commands while leaving `Eval` calls enabled.

### `ScriptTools` fields

- `direct_only: Vec<String>`: extra tools scripts cannot call. Built-in `DIRECT_ONLY` always blocks `AskUserQuestion`, `EnterPlanMode`, and `ExitPlanMode`.
- `addresses: Vec<Address>`: extra `cat <scheme>://…` mappings (`scheme` without `://`, `tool`, `param`, `number_prefix`, extra `input` map). Custom entries replace built-ins with the same scheme.
- `examples: Vec<Example>`: `{ tool, line }` entries appended to the `Bash` description when `tool` is registered, replacing the default `Grep` and `Read` examples.

## 4. Limits and permissions

### Limits

| Constant | Value | Where defined | What it limits |
|---|---|---|---|
| `MAX_PARALLEL` | `32` | `noruma_tool::script` | Concurrent running tool calls per script (excess calls wait on a semaphore) |
| `MAX_CALLS` | `1_000` | `noruma_tool::script` | Total tool calls made by a script and its nested scripts (`harness/tools.rs`) |
| `MAX_DEPTH` | `3` | `noruma_tool::script` | Nesting depth of `Bash`/`Eval` calls inside scripts |
| `MAX_ANSWER` | `32 MiB` | `noruma_tool::script` | Largest single answer returned to a script (text + image base64); also caps nested images attached to one `Eval` result |
| `MAX_WAITING` | `64 MiB` | `noruma_tool::script` (private) | Bytes of large answers (`> WINDOW`) handed to the scripts of a run at a time; finished answers that do not fit wait in memory for their turn |
| `MAX_RUN` | `600 s` | `noruma_tool::script` | Wall-clock cap for a supervised `Bash` command, including paused tool-call time |
| `MAX_INPUT` | `16 MiB` | `noruma_toolcmd` | Input bytes of one command call (arguments, `@file`, stdin) |
| `MAX_PENDING_INPUT` | `64 MiB` | `noruma_toolcmd` | Total input bytes held by unfinished calls of one command |
| `WINDOW` | `1 MiB` | `noruma_toolcmd` | Per-call answer bytes in flight before the client sends `Body::Ack` |
| `MAX_CHUNK` | `64 KiB` | `noruma_toolcmd` | Size of the parts that inputs and answers are sent in; a receiver accepts up to `MAX_PAYLOAD` |
| `MAX_PAYLOAD` | `4 MiB` | `noruma_toolcmd` (private) | Largest payload accepted for any frame on the wire |
| `MAX_CLIENTS` | `128` | `noruma_toolcmd` (private) | Connected Unix socket clients served at once per supervisor |
| `MAX_QUEUED` | `1 MiB` | `noruma_toolcmd` (private) | Outgoing bytes buffered toward the host before the supervisor stops reading clients |

### Permissions, hooks, and events

- Every script call goes through `noruma-harness/src/tools.rs:run_checked`: `fit_call`, settlement/`direct_only`/`MAX_DEPTH`/no-nested-`Eval` checks, `permission::evaluate` (including `can_use_tool`), `hooks.pre_tool_use`, re-validation and deny-rule checks if rewritten, execution, and `hooks.post_tool_use_context`.
- Hooks receive `noruma::tool::script::ScriptCall { parent, chain }` via `ctx.extension::<ScriptCall>()`, where `parent` is the enclosing `tool_use_id` and `chain` lists enclosing script tool names outermost first.
- Calls to deferred tools are wrapped into `ExecuteExtraTool { tool_name, params }` automatically when `ExecuteExtraTool` is registered.
- Scripts receive the full answer up to `MAX_ANSWER` with no spill file, truncation, or untrusted-output boundary wrapper. Hooks and `Event::ScriptToolResult` receive the shortened version the model would see.
- Concurrent calls from one script skip the outer harness concurrency semaphore and serialize non-concurrency-safe calls among themselves.
- Each call emits `Event::ScriptToolUse { parent, call }` (with id `<parent>.<seq>`) and `Event::ScriptToolResult { parent, result }`. Calls refused after hitting `MAX_CALLS` are not emitted.
- A command's right to call ends when the `Bash` call returns, times out, or moves to the background: the host cancels running calls and sends `Body::End`, and later calls fail with exit code `1`. If the host drops the link without `Body::End` (abort or crash), the supervisor kills the command and every descendant process (`SIGSTOP`, then `SIGKILL`).
