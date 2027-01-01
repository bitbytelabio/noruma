# noruma-toolcmd

Linux-only bridge that exposes a noruma agent's tools as shell commands inside `Bash`. It provides three parts:

- `supervise`: the first process of a supervised command. It creates a mode-`0700` temp directory (`noruma-tools-<nonce>`), binds a Unix socket (`sock`), installs command symlinks in `bin/` (`tool`, callable tool names not already on `PATH`, and `cat` when address schemes exist), writes `tool.py`, and relays framed messages between clients and the host over stdin and stderr.
- `is_client` / `run_client`: the symlink target invoked by tool names inside the command. It sends arguments to `$NORUMA_TOOLS/sock` and writes stdout, stderr, saved image paths, and exit status.
- Wire protocol and flow control: `Frame`, `Body`, `Decoder`, `Request`, `Start`, `InputBudget`, `InputShare`, `WINDOW`, `MAX_INPUT`, `MAX_PENDING_INPUT`, and `refill`. Header decoding (`src/wire.rs`) and credit/budget accounting (`src/flow.rs`) are proved with Verus.

The supervised command itself sees `/dev/null` on stdin and has its stderr redirected to stdout.

## How a call travels

```mermaid
sequenceDiagram
    participant C as Client symlink (or tool.py)
    participant S as Supervisor (noruma_toolcmd::supervise)
    participant H as Host (noruma-tool script::link)

    S->>H: "\0NT2" + ENV_LINK nonce (stderr)
    H->>S: Start { commands, schemes } (stdin)
    C->>S: Input chunks + Run (Unix socket)
    S->>H: Input chunks + Run (call id)
    H->>S: Out / Err / Image+Save chunks (WINDOW = 1 MiB)
    S->>C: Out / Err / Image+Save chunks
    C->>S: Ack(bytes)
    S->>H: Ack(bytes)
    H->>S: Exit(status) (or Read(arg_idx))
    S->>C: Exit(status) (or Read(arg_idx))
```

## Who may call

- **Greeting nonce**: the supervisor sends `MAGIC` (`\0NT2`) followed by the per-command `NORUMA_TOOL_LINK` (`ENV_LINK`) value before the host accepts frames.
- **Client check**: `is_client` returns `true` only when `NORUMA_TOOLS` (`ENV_DIR`) points to a `noruma-tools-*` directory and `<dir>/bin/<argv[0]>` is a symlink to the current executable.
- **Peer lineage**: on every socket `accept`, the supervisor reads `SO_PEERCRED` (and `SO_PEERPIDFD` on Linux 6.5+ to prevent PID reuse), checks the peer is alive, and walks parent PIDs via `/proc/<pid>/stat` looking for the supervisor's own PID. Even a same-UID process holding a copy of the environment is rejected with `"this tool belongs to another call of the shell"`.

There is no bearer token in the environment or process list.

## When the host goes away

- **Clean close (`Body::End`)**: when the `Bash` call ends, times out, or moves to the background, the host sends `Body::End(reason)`. Running and later calls receive that message on stderr with exit code `1`; the command itself continues without tools.
- **Broken link / EOF / protocol error**: when the host aborts the command or dies without sending `Body::End`, the supervisor stops accepting calls and runs `kill_all` (`SIGSTOP` on the command, then `SIGKILL` to every non-zombie descendant found via `/proc`). Because the supervisor calls `PR_SET_CHILD_SUBREAPER`, this includes processes detached with `setsid`.
- **Host gone before start**: if the host closes stdin before sending `Body::Start`, the supervisor removes its temp directory and exits with `125` (`NOT_STARTED`) without spawning the command.

## Platform support

`supervise` is compiled only under `#[cfg(target_os = "linux")]`. It relies on Linux `PR_SET_CHILD_SUBREAPER`, `SO_PEERPIDFD`, and `/proc/<pid>/stat` and `/proc/<pid>/environ`. `is_client`, `run_client`, and the wire/flow types compile on Unix platforms.

See [docs/scripting.md](../../docs/scripting.md) for host setup, CLI syntax, Python usage, and limits.
