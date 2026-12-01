# fujin-agent-core-noaadapter

Rust port of Norma v0.4.13 `noaadapter/` (module `noaadapter` of `fujin-agent-core`, ADR-012):
the noa compression engine (`fujin-agent-core-noa`) wired into Norma. It projects
`llm::Message` histories into noa's flat representation and back, persists state and archives,
and exposes the Compress tool and the harness compactor.

## API

`src/port.rs` re-exports the library, one module per group of Go files:

| Module | Go files | Main items |
| --- | --- | --- |
| `compactor` | `noa.go`, `compactor.go`, `tool_compress.go` | `enable`, `enable_with_session`, `Compactor` (harness `Compactor` + `ContextView`), `new_compress_tool`, `estimate_messages` |
| `session` | `session.go`, `materialize.go` | `Options`, `Session` (`view`, `state`, `config`, `archive_root`), `ErrNoArchiveDir`, `materialize`, `rebuild_from_history` |
| `project` | `project.go` | `project`, `reassemble`, `Sidecar`, `ReassembleOptions` |
| `identity` | `identity.go`, `tags.go` | `derive_message_id`, `ClusterCounter`, `strip_ref_tag`, `message_ref`, `ref_tag`, `append_ref_tag` |
| `guards` | `budget.go`, `deadrange.go`, `overflow.go` | `DeadRangeTracker`, `parse_overflow_window` (trimming and the overflow valve are crate-private, as in Go) |
| `storage` | `archive.go`, `state_store.go`, `inherit.go` | `new_file_archiver`, `new_reuse_archiver` (noa `Archiver`s), `StateStore`, `inherit_state`, `derive_child_state`, `subagent_archive_root` |

- `enable(&mut agentcore::Options, Options)` attaches all three pieces or none: the compactor
  (wins over the built-in compaction), the Compress tool (`opts.tools.get_or_insert_with(Vec::new)
  .push(..)`: a nil `Tools` ends up holding only Compress, as Go's `append`), and the resident
  prompt, with `dynamic_boundary` covering it. `enable_with_session` returns the session the
  wiring owns: Go recovers it by asserting `opts.Compactor.(*Compactor)` (whose failure branch is
  unreachable right after `Enable`); the port keeps the `Arc` it just built, so the harness
  `Compactor` trait needs no downcast and was not changed.
- Message texts are Go strings held as bytes, as in the llm crate's `ContentBlock::text` and the
  noa crate's `CoreMessage::text`: `project` copies block bytes (binary tool output included)
  into cores, `reassemble` writes them back unchanged, and `derive_message_id`,
  `strip_ref_tag` and `append_ref_tag` take or return `&[u8]` / `Vec<u8>`. Sizes, ids, the
  70% copy trim (`[]rune` ends: U+FFFD), archives and the tool_use rewrite check see Go's bytes.
- `Session` is `Send + Sync` (one mutex, as Go's); `view` never writes `msgs` back, and freezes
  ref-tag token counts into the session state while tagging (Go writes through
  `ReassembleOptions.State`).
- `StateStore::load` returns `Err` with Go's error text; Go also hands back a fresh initial state
  then, which is `create_initial_state(session_id, archive_root)`. `inherit_state` returns
  `None` for Go's `ok == false` (whose state is likewise the initial one).
- File system calls give Go's error texts (`*fs.PathError`, `os.Rename`'s EEXIST for a directory
  target, `os.CreateTemp` names `.noa-<n>.tmp` / `.noa-state-<n>.tmp`), through
  `fujin-agent-core-tool`'s `gofs` plus a private `remove`/`rename`/`create_temp` in `storage`
  (gocompat gap: no Go `os` module).
- `fmt.Sscanf("%d")` of the state file's tier keys is ported (`storage::sscan_d`): leading
  spaces, a sign, decimal digits that fit an int64, trailing text ignored.

## Recording

- Shim: `.ref/shims/noaadapter/noaadapter/shim.go` (module `fujin.local/shims/noaadapter`,
  Norma from the shim's file `goproxy`, built by `mkproxy.py`). Three value-typed exports, one
  per subsystem: `NoaadapterText(op, input)` (identity, tags, `Project`/`Reassemble`, the
  overflow window, a scripted dead-range tracker, child state), `NoaadapterStore(script)` (state
  stores, file and reuse archivers, inheritance, file changes) and `NoaadapterSession(script)`
  (sessions through `Enable`/`EnableWithSession` over an `agentcore.Options`, `View`, `State`,
  the Compress tool through `CoreTool.Call`, the harness `Compactor` (`Pre`, `View`,
  `IsOverflow`, `Reactive`), `Materialize`, `RebuildFromHistory`, and every store op).
  `port::shim` ports it.
- Scripts run in `/tmp/fnoa/<fnv64a of the script>` (`$TMP`; `$TMP/001`.. are created as
  `t.TempDir()` would) and paths outside it are refused (`shim: path outside the case folder`).
  The clock is scripted (`Now`, default 2026-01-01T00:00:00Z). Outputs mask the folder and
  `CreateTemp`'s random names; a view comes back as its length, the sha256 prefix of one digest
  line per message (role, sha256 prefix of its masked Go JSON, a 40-rune text preview) and the
  last three lines; projected core texts over 200 bytes as length and sha256 prefix; files as path, mode, size and sha256
  prefix. Decoded states get the maps Norma always creates (the noa crate keeps no nil maps).
  Inputs are compressed: `⟦n|unit⟧` in the raw JSON text stands for `unit` repeated n times and
  is expanded before decoding (at most 16 MiB), which keeps the long simulated sessions small.
- Inputs: `inputs.jsonl` (690 requests) = every request Norma's own 142 noaadapter tests make
  (`capture/run.sh`: a scratch copy of the package whose functions log their outermost calls;
  each test's session, store and file operations become one script, histories as the change
  from the previous one; 310 requests) plus `gen_inputs.py` (enable variants and failures,
  configuration warnings, every malformed Compress shape, dead ranges, pressure runs at three
  windows, provider tokens, overflow texts and reactive recovery, inheritance chains, corrupt and
  unreadable state files, unwritable archives, renames onto directories, boundaries, thinking
  and redacted thinking, Gemini thought signatures), their invalid UTF-8 variants
  (`bytes_inputs.py`: up to 4 requests per export and op, tool results, user texts, cores,
  archive contents and helper strings holding lone bytes, a cut rune or 700 bytes 0xFF; plus
  the review's probes: ids of `\xff`, `\xfe` and U+FFFD, tags after invalid bytes, a 400-byte
  binary tool result), runs of 8+ repeated units squeezed into `⟦n|unit⟧`. Block texts, core
  texts, `Text`/`S`/`Body` and `Content`/`Data` may be `hex:<hex>` (raw bytes; the shim's
  `goStr`); `strip`/`appendTag` results and short projected core texts that are invalid UTF-8
  come back as `hex:<hex>`.
- Toolchain: recorded with `GOTOOLCHAIN=go1.26.11` and `TZ=UTC`; `diff` and `gate` run with
  `GOTOOLCHAIN=local`. Sandbox: `--sandbox` (files only under `/tmp/fnoa`).

- Fuzz (`rust-anything fuzz --time 330 --seed 71 --sandbox --keep=all` on a scratch copy, 11
  rounds, 9,423 fresh cases, Go side on 1.27): 98 mismatches, all go1.27's `encoding/json`
  type-error field paths in corrupt state files (`stateFile.blocks.0.tier` where go1.26.11
  writes `blockJSON.blocks.tier`). Every fresh case, re-recorded with go1.26.11, matches the
  port (10,731/10,731 with the generated ones). An earlier run on the same library (seed 41, 10
  rounds, 8,703 fresh cases) found the same noise only (10,011/10,011 after re-recording).

```sh
cd .ref/shims/noaadapter && capture/run.sh captured.jsonl && uv run gen_inputs.py <crate>/inputs.jsonl
TZ=UTC LANG=C.UTF-8 GOTOOLCHAIN=go1.26.11 GOFLAGS=-mod=mod GOPROXY=off rust-anything record . --inputs inputs.jsonl --sandbox
TZ=UTC GOTOOLCHAIN=local rust-anything diff .
TZ=UTC GOTOOLCHAIN=local rust-anything gate .
```

## Not covered by the recorded cases

| API | Tested instead (`src/port/tests.rs`) |
| --- | --- |
| Concurrent `View` and Compress, saves, archive writes (`TestSessionConcurrentViewAndCompress`, `TestConcurrentViewAndCompressAreSafe`, `TestStateStoreConcurrentSaves`, `TestArchiverConcurrentWrites`) | `concurrent_*` |
| The provider anchor set directly (`TestFloorStale…`, `TestProviderTokens…`) | `provider_anchor_raises_the_count_unless_stale` |
| The failure ladder's private count (`TestParseFailuresReachTheFailureLadder`) | `failed_attempts_climb_the_ladder` |
| `Options.Now` nil (the system clock) | `default_clock_stamps_blocks_with_now` |
| `isRealUserTurn`, `lastAssistantCalledCompress` | `real_user_turns_and_compress_calls` |
| `EnableWithSession` sharing one session, a failed `Enable` leaving options untouched | `enable_wires_one_session_and_fails_cleanly` |
| `boundToolCopies` with a custom size function, the overflow floor | unit tests in `guards.rs` |
| Invalid UTF-8 through `project`/`reassemble` as API values: request estimate, ids, archive bytes, a tool_use input with a raw byte keeping its thought signature | `binary_tool_output_keeps_its_bytes_through_reassemble`, `invalid_bytes_derive_distinct_ids`, `archive_keeps_raw_bytes`, `tool_use_with_invalid_bytes_keeps_input_and_signature` |
| `os.CreateTemp` giving up after 10,000 name collisions (`file already exists`, Go's `ErrExist`) | none: unreachable without controlling the random names |

## Approximations

- Thinking and redacted-thinking text is a Rust `String` in the llm crate
  (`ContentBlock::thinking`/`data`): a core whose reasoning text the caller made invalid UTF-8
  is written back decoded (U+FFFD per invalid byte) where Go keeps the bytes. Norma never
  rewrites reasoning cores (provider thinking is decoded JSON, valid UTF-8), so `Reassemble` only
  reaches it with hand-made cores; no case uses one.
- A `CompressionState` with nil maps (Go's zero value) is the noa crate's empty maps: Go skips
  freezing ref-tag tokens into a nil snapshot and writes `null` for nil ref maps in the state
  file; Norma itself never builds such a state.

## Gate

`TZ=UTC GOTOOLCHAIN=local rust-anything gate .`: behavior 1993/1993, and every check passes
except:

- `size` (ADR-027: shim-bridged, judged against the original's LOC): gate counts 3,155 Rust
  lines against the shim's 781 Go code lines. The port covers Norma `noaadapter/` (1,304 Go code
  lines, non-test, without blank and comment lines; 2,007 lines in all) and the shim (781):
  2,085 Go code lines, 1.51x. By part: library 1,710 (`compactor`, `guards`, `identity`,
  `project`, `session`, `storage`, their unit tests and private `os` helpers included: 1.31x
  Norma's 1,304), shim mirror `port::shim` 1,101 (1.41x the shim's 781), `tests.rs` 312.
- `literals` (ADR-027: the literals are Norma's, gate compares against the shim only): the
  expected Compress shape (`tool_compress.go:112`), the ref tag `<noa-ref id=%q tokens=%q`
  (`tags.go:88`), `install archive` / `install state` (`archive.go:57`,
  `state_store.go:177`) and `subagents` (`inherit.go:40`).
- `runtime` (ADR-029): the path dependency `fujin-agent-core-tool` starts programs
  (`../tool/src/port/goexec.rs:9`, `:75`; see `../tool/README.md`, "Programs started"). This
  crate starts none (`spawns` passes) and reaches none: it uses `tool::Build` and `gofs` only.

## Functions

- `NoaadapterText` (`noaadapter/shim.go:193`)
- `NoaadapterStore` (`noaadapter/shim.go:802`)
- `NoaadapterSession` (`noaadapter/shim.go:806`)
