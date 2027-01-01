# Development

Toolchain is pinned in `rust-toolchain.toml`; the MSRV is Rust 1.100 (edition 2024).

```sh
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
scripts/verus.sh
```

`scripts/verus.sh` checks the [Verus](https://github.com/verus-lang/verus) proofs in `verus! { … }` blocks: the permission gate and dial guard of `noruma-permission`, the thresholds of `noruma-compaction`, the frames and flow control of `noruma-toolcmd`, and the message refs of `noruma-noa`.

PostgreSQL integration tests self-skip unless `NORUMA_TEST_PG_DSN` is set. To run all PostgreSQL suites (`noruma-transcript`, `noruma-auth`, `noruma-nemo`) against an ephemeral Docker Postgres 17 container:

```sh
./scripts/test-postgres.sh
# or via mise:
mise run test-postgres
# or pass custom cargo test arguments:
./scripts/test-postgres.sh -p noruma-transcript --test backends -- --nocapture
```

Or run manually against an existing container (`docker-compose.test.yml` exposes `127.0.0.1:55432` by default):

```sh
docker compose -f docker-compose.test.yml up -d --wait
NORUMA_TEST_PG_DSN='postgres://postgres:postgres@127.0.0.1:55432/noruma?sslmode=disable' \
  cargo test -p noruma-transcript --test backends -- --nocapture
docker compose -f docker-compose.test.yml down -v
```
