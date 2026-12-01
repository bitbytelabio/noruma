# fujin-agent-core-noa

Rust port of Norma v0.4.13 `noa/` (module `noa` of `fujin-agent-core`, ADR-012): the
model-driven context-compression engine. A pure core: no I/O, no clock, no model calls. The
model writes the summaries (as Compress tool arguments); noa decides when and what to compress,
applies a call, tracks the state and projects each turn's view.

## API

`src/port.rs` re-exports the library, one module per group of Go files:

| Module | Go files | Main items |
| --- | --- | --- |
| `types` | `types.go`, `const.go`, `config.go`, `nudge_types.go`, `pipeline.go` | `CoreMessage`, `CompressionBlock`, `CompressionState`, `Config`, `default_config`, `validate_config`, `PipelineNode`, `run_pipeline` |
| `tokenize` | `tokenize.go` | `default_count_tokens`, `estimate_tokens_fast`, `count_message_tokens` |
| `refs` | `refs.go`, `state.go`, `protected.go` | `assign_refs`, `index_to_ref`, `ref_to_index`, `parse_block_id`, `clone_state`, `is_message_protected`, `match_tool_pattern` |
| `boundaries` | `boundaries.go`, `tier.go`, `toolpairs.go`, `turnintegrity.go` | `resolve_boundaries`, `decide_tier`, `apply_pair_boundary_adjustments`, `compute_turn_groups`, `withdraw_split_turns` |
| `compress` | `compress.go`, `archive.go`, `rebuild.go` | `Archiver` (trait), `apply_compression`, `render_archive`, `rebuild_state_from_log` |
| `parse` | `parseinput.go` | `parse_compress_args` |
| `prune` | `prune.go`, `sync.go`, `hideconsumed.go`, `truncate.go` | `render_summary_message`, `truncate_large_tool_outputs` |
| `pipeline` | `processturn.go`, `RunPruneOnly` | `process_turn`, `projected_token_count`, `run_prune_only` |
| `recommend` | `recommend.go` | `compute_protected_refs`, `build_recommendation`, `merge_ranges_to_threshold` |
| `nudge` | `nudge.go`, `nudgetext.go` | `decide_nudge`, `render_nudge_text`, `format_ranges`, `nudge_growth_floor` |
| `panel` | `panel.go` | `format_panel`, `panel_block_count`, `format_tokens` |
| `prompts` | `prompts_rules.go`, `prompts_system.go`, `schema.go` | `build_system_prompt`, `compress_tool_schema`, the rule texts |

Go `int` is `i64` (wrapping where inputs can overflow it); Go slices that may be nil are
`Option<Vec<_>>` and Go's nil/empty rules are kept (`append(nil, …)`, `make`, pass-through), so
a `CompressionState` serialized with serde (Go field names) encodes like Go's `json.Marshal`.
`CoreMessage::text` is a Go string held as bytes (`Vec<u8>`, the llm crate's `ContentBlock::text`
convention, `fujin_gocompat::json::go_string`): binary tool output keeps its bytes through
token counts (one rune per invalid byte), truncation (`[]rune` ends: U+FFFD), archives and the
Compress-call rewrite; only the JSON encoder writes `\ufffd` per invalid byte, as Go's does.
`TokenCountFn` takes those bytes (`Fn(&[u8]) -> i64`), as do `default_count_tokens`,
`estimate_tokens_fast` and `panel_block_count`.
`TokenCountFn` and `Config::is_tool_protected` are `Arc` closures; the `Archiver` is
`Arc<dyn Archiver + Send + Sync>`. The prompt texts were copied from Norma by a Go program that
prints each constant; the recorded `rules`, `systemPrompt` and `render` cases compare them byte
for byte.

## Recording

- Shim: `.ref/shims/noa/noa/shim.go` (module `fujin.local/shims/noa`, Norma from the shim's
  file `goproxy`, built by `mkproxy.py`). Seven value-typed exports, one per subsystem
  (`NoaText`, `NoaParse`, `NoaConfig`, `NoaState`, `NoaView`, `NoaCompress`, `NoaNudge`), each
  taking an op name and a JSON request, so a difference points at its area. Scripted inputs:
  token counters by name (`""`, `default`, `fast`, `bytes`), `IsToolProtected` and the
  `AssignRefs` predicates as name/id lists, an in-memory `Archiver` (paths like Norma's tests'
  `memArchiver`, a write failure for a chosen block, failing removes) whose calls are returned.
  `port::shim` ports it.
- Inputs: `inputs.jsonl` (1,754 requests) = `go run ./gen` (30 simulated sessions driven
  through the real noa: each turn's projection, the model's Compress call in every shape models
  produce (string content, fences, trailing commas, cut-off tails, prose prefixes, overlapping
  and unknown ranges, summaries out of bounds), the compression with archive failures, its panel,
  the call and result appended to the history, tier 2/3 consolidations, a rebuild from the log;
  under 7 configurations and 4 counters) plus edge cases of the string helpers, and the requests
  Norma's own 233 tests and 5 fuzz seed corpora make (`capture/run.sh`: a scratch copy of the
  package whose exported functions log their outermost calls; calls with custom counters or
  archivers are left out), plus invalid UTF-8 variants of up to 6 of those requests per
  export and op (`bytes_inputs.py`: tool results, user texts and Compress calls holding lone
  bytes, a cut rune or 700 bytes 0xFF), merged by `build_inputs.py`. Message texts and the
  `count`/`panelBlockCount`/`NoaParse` strings may be `hex:<hex>` (raw bytes; the shim's
  `goStr`); returned message texts that are invalid UTF-8 come back as `hex:<hex>` (`outCores`).
- Map order (ADR-024): `ParseCompressArgs` collects `Diagnostics.Keys` from a map (sorted by the
  shim and the port); `sortedByRef` orders a block's ids from a map, so ids of equal rank (no
  ref, or `BLOCKED`) come out in random order in Go: the shim puts them in id order for the
  blocks a call created, as the port does.
- Toolchain: recorded with `GOTOOLCHAIN=go1.26.11`; `diff` and `gate` run with
  `GOTOOLCHAIN=local`. Sandbox: `--sandbox` (no I/O at all).

```sh
cd .ref/shims/noa && uv run bytes_inputs.py bytes.jsonl && uv run build_inputs.py <crate>/inputs.jsonl
GOTOOLCHAIN=go1.26.11 GOFLAGS=-mod=mod GOPROXY=off rust-anything record . --inputs inputs.jsonl --sandbox
GOTOOLCHAIN=local rust-anything diff .
GOTOOLCHAIN=local rust-anything gate .
```

## Not covered by the recorded cases

| API | Tested instead |
| --- | --- |
| A host counter closure (`TokenCountFn`) | `tests/noa.rs` `injected_counter_is_used` |
| A host `IsToolProtected` closure | `tests/noa.rs` `host_predicate_protects_tools` |
| Host `PipelineNode`s through `run_pipeline` | `tests/noa.rs` `pipeline_runs_enabled_nodes_in_order` |

Norma v0.4.13's own `TestAdaptiveGrowthTracksTheWindow` and
`TestSuppressionReleaseFitsInsideTheWindow` (`pacing_test.go`) fail against its defaults
(`GrowthFloor == GrowthCap`); they assert a tuning goal, not behavior, and are not ported.

## Gate

`GOTOOLCHAIN=local rust-anything gate .`: behavior 4599/4599, and every check passes except:

- `size` (ADR-027: shim-bridged, judged against the original's LOC): gate counts 5,054 Rust code
  lines against the shim's 453 Go code lines. The port covers Norma `noa/` (4,010 Go code lines,
  non-test, without blank and comment lines, prompt texts included; 5,392 lines in all) and the
  shim (453): 4,463 Go code lines, 1.13x. By part: library 4,357 (1.09x Norma's 4,010), shim
  mirror `port::shim` 697 (1.54x the shim's 453).

## Functions

- `NoaText` (`noa/shim.go:127`)
- `NoaParse` (`noa/shim.go:178`)
- `NoaConfig` (`noa/shim.go:196`)
- `NoaState` (`noa/shim.go:241`)
- `NoaView` (`noa/shim.go:290`)
- `NoaCompress` (`noa/shim.go:354`)
- `NoaNudge` (`noa/shim.go:427`)
