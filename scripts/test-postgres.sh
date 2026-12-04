#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_FILE="${ROOT_DIR}/docker-compose.test.yml"
PROJECT="noruma-pg-test-$$"

if ! command -v docker >/dev/null 2>&1; then
  echo "error: docker is required to run PostgreSQL integration tests" >&2
  exit 1
fi

cleanup() {
  docker compose -p "$PROJECT" -f "$COMPOSE_FILE" down -v --remove-orphans >/dev/null 2>&1 || true
}
trap cleanup EXIT

NORUMA_TEST_PG_PORT="${NORUMA_TEST_PG_PORT:-0}" \
  docker compose -p "$PROJECT" -f "$COMPOSE_FILE" up -d --wait

ADDR="$(docker compose -p "$PROJECT" -f "$COMPOSE_FILE" port postgres 5432 | head -n1)"
PORT="${ADDR##*:}"
if [[ -z "$PORT" ]]; then
  echo "error: could not determine mapped PostgreSQL port" >&2
  exit 1
fi

export NORUMA_TEST_PG_DSN="postgres://postgres:postgres@127.0.0.1:${PORT}/noruma?sslmode=disable"
echo "Running PostgreSQL integration tests against 127.0.0.1:${PORT}/noruma"

cd "$ROOT_DIR"
if [[ $# -gt 0 ]]; then
  cargo test "$@"
else
  cargo test -p noruma-transcript --test backends -- --nocapture
  cargo test -p noruma-auth --test postgres -- --nocapture
  cargo test -p noruma-nemo --test nemo postgres_end_to_end_when_dsn_configured -- --nocapture
fi
