# Development

Toolchain is pinned in `rust-toolchain.toml`: Rust `1.100.0` (edition 2024) with `rustfmt` and `clippy`.

## Commands

```sh
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
scripts/verus.sh
```

## CI

`.github/workflows/ci.yml` runs on pushes to `main` and pull requests (changes to `docs/banner` alone start no run), plus manual `workflow_dispatch`. It has four jobs:

- `check` (`lint, docs, features`, `ubuntu-latest`): runs `cargo fmt --all --check`, `python3 scripts/publish-crates.py --check-versions`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo doc --workspace --no-deps --locked` with `RUSTDOCFLAGS=-D warnings`, and standalone feature checks (`cargo check -p noruma --no-default-features --locked`, each of `eval-js`, `eval-rhai`, `auth-sqlite`, `auth-postgres`, `transcript-sqlite`, `transcript-postgres` alone with `--no-default-features`, and `cargo check -p noruma-shardx --features control --locked`), and, except on pull requests, `cargo publish --workspace --dry-run --locked`.
- `proofs` (`proofs`, `ubuntu-latest`): runs `scripts/verus.sh`.
- `test` (`test (linux, postgres)`, `ubuntu-latest`): starts a `postgres:17` service, installs `uv` for the tests of the Python kernel, runs `cargo test --workspace --locked --no-fail-fast` with `NORUMA_TEST_PG_DSN`, `NORUMA_REQUIRE_OS_SANDBOX=1`, and `NORUMA_REQUIRE_LANDLOCK=1` (without `bubblewrap`, so the sandbox runs on Landlock alone), then installs `bubblewrap`, relaxes `kernel.apparmor_restrict_unprivileged_userns`, and runs `cargo test -p noruma-tool --test sandbox --locked -- --nocapture` with `NORUMA_REQUIRE_BWRAP=1`.
- `test-macos` (`test (macos)`, `macos-latest`): runs only when `github.event_name != 'pull_request'` (runners are scarce). Runs `cargo test --workspace --locked --no-fail-fast` with `NORUMA_REQUIRE_OS_SANDBOX=1`.

The Rust examples in the READMEs (except the one of `noruma-shardx`, which comes from its upstream), `docs/usage.md` and `docs/scripting.md` are doctests, so an example that no longer compiles fails the test run.

## Proofs

`scripts/verus.sh` downloads the pinned [Verus](https://github.com/verus-lang/verus) release (`0.2026.12.20.7c69201`) and toolchain `1.100.1` into `${XDG_CACHE_HOME:-$HOME/.cache}/verus/<version>` on first run. Supported hosts: `Linux-x86_64`, `Linux-aarch64`, and `Darwin-arm64`.

Run every verified crate or just one:

```sh
scripts/verus.sh
scripts/verus.sh -p noruma-permission
```

The script verifies every crate passed with `-p` has `[package.metadata.verus] verify = true` in its `Cargo.toml` (without it Verus skips the crate and succeeds). It executes `cargo verus focus --locked "$@" -- --no-cheating`, which rejects `assume`, `admit`, `external_body`, and `assume_specification`.

What is proved where:

- `crates/noruma-permission/src/gate.rs` — order in which permission evaluation weighs rules, mode, and verdicts.
- `crates/noruma-permission/src/dial.rs` — which IP addresses a guarded client may connect to (blocks cloud metadata, link-local, unspecified, and multicast; loopback only when allowed).
- `crates/noruma-compaction/src/window.rs` — compaction token thresholds and MicroCompact batch/keep invariants (`MAX_SUMMARY_RESERVATION = 20_000`, `MICRO_KEEP_MIN = 2`, `MICRO_BATCH = 8`).
- `crates/noruma-toolcmd/src/wire.rs` — 9-byte frame header decoding and payload boundary checks (`MAX_PAYLOAD = 4_194_304`).
- `crates/noruma-toolcmd/src/flow.rs` — flow-control window refill and input caps (`WINDOW = 1_048_576`, `MAX_INPUT = 16_777_216`, `MAX_PENDING_INPUT = 67_108_864`).
- `crates/noruma-noa/src/ref_index.rs` — message ref parsing (`1..=99_999`).
- `crates/noruma-noa/src/cjk.rs` — which bytes of a text begin a CJK character, for the token estimate.

Write a Verus proof instead of relying only on unit tests when logic is pure (separable from I/O, parsing, and callbacks) and a single missed case over a large input space causes silent corruption or a policy bypass: arithmetic bounds, framing lengths, flow-control accounting, or decision ordering. Keep unit tests for I/O, parsing glue, and integration behavior.

## Benchmarks

Run a crate's Criterion benchmarks with:

```sh
cargo bench -p <crate>
cargo bench -p <crate> --bench <target>
```

Bench targets under `crates/*/benches`:

| Crate | Target |
|---|---|
| `noruma-llm` | `llm_hotpaths` |
| `noruma-nemo` | `nemo_hotpaths` |
| `noruma-noa` | `noa_hotpaths` |
| `noruma-noa-adapter` | `view_hotpaths` |
| `noruma-tool` | `eval_hotpaths` |
| `noruma-ttsr` | `ttsr_hotpaths` |

## PostgreSQL

PostgreSQL integration tests self-skip unless `NORUMA_TEST_PG_DSN` is set. Run all PostgreSQL suites (`noruma-transcript --test backends`, `noruma-auth --test postgres`, and `noruma-nemo --test nemo postgres_end_to_end_when_dsn_configured`) against an ephemeral Docker `postgres:17` container:

```sh
./scripts/test-postgres.sh
# or via mise:
mise run test-postgres
# or pass custom cargo test arguments:
./scripts/test-postgres.sh -p noruma-transcript --test backends -- --nocapture
```

Or run manually against `docker-compose.test.yml` (binds `127.0.0.1:55432` by default, data on `tmpfs`):

```sh
docker compose -f docker-compose.test.yml up -d --wait
NORUMA_TEST_PG_DSN='postgres://postgres:postgres@127.0.0.1:55432/noruma?sslmode=disable' \
  cargo test -p noruma-transcript --test backends -- --nocapture
docker compose -f docker-compose.test.yml down -v
```

## macOS

- The OS sandbox uses Apple Seatbelt (`/usr/bin/sandbox-exec`) instead of Landlock or `bubblewrap`. Seatbelt cannot nest inside an outer sandbox; sandbox integration tests probe availability first unless `NORUMA_REQUIRE_OS_SANDBOX=1` is set.
- SBPL profiles expand paths alongside their canonicalized forms to handle symlinks such as `/tmp` -> `/private/tmp`.
- `scripts/verus.sh` has a pinned Verus binary for `Darwin-arm64` only (not Intel macOS).
- CI skips `test-macos` on pull requests because macOS runners are scarce.
