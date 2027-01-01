# The auth gateway

`noruma-auth-gateway` pools multiple Claude Code Max (`anthropic`) and ChatGPT Plus/Pro (`openai-codex`) OAuth accounts behind one local HTTP server with a ranking by what each account has left, sticky sessions, and a switch to another account on 429, 401 and 403.

## 1. Log in accounts

```sh
# Claude Code Max (browser PKCE + paste code)
cargo run -p noruma-auth-gateway -- login anthropic

# OpenAI Codex (browser callback on localhost:1455, or headless --device)
cargo run -p noruma-auth-gateway -- login openai-codex
cargo run -p noruma-auth-gateway -- login openai-codex --device

# Or import existing unencrypted credentials from an omp SQLite database
cargo run -p noruma-auth-gateway -- import-omp
```

## 2. Inspect quota & health

```sh
cargo run -p noruma-auth-gateway -- accounts
cargo run -p noruma-auth-gateway -- usage
cargo run -p noruma-auth-gateway -- check --strict
```

## 3. Start the gateway

```sh
cargo run -p noruma-auth-gateway -- serve --bind 127.0.0.1:4000
```

Print (or regenerate) the bearer token stored in `$NORUMA_HOME/auth-gateway.token` (mode `0600`):

```sh
noruma-auth-gateway token
noruma-auth-gateway token --regenerate
```

## 4. Point clients at the gateway

**Claude Code** (gateway accepts both `Authorization: Bearer` and `x-api-key`):

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 \
ANTHROPIC_API_KEY=$(noruma-auth-gateway token) \
claude
```

**Codex / OpenAI SDKs** (`/v1/responses` and `/v1/chat/completions`):

```sh
OPENAI_BASE_URL=http://127.0.0.1:4000/v1 \
OPENAI_API_KEY=$(noruma-auth-gateway token) \
codex
```

## Scoped `clients.json`

Pass `--clients /path/to/clients.json` to `serve` (reloaded every 10 s; parse errors fail closed by refusing all client tokens). Generate digests with `noruma-auth-gateway clients hash <token>`:

```json
{
  "ci-runner": {
    "tokenSha256": "<64-hex-sha256-of-client-token>",
    "models": ["anthropic/claude-sonnet-4-6", "openai-codex/*"],
    "accounts": {
      "anthropic": ["email:you@example.com|org:<org-id>"],
      "openai-codex": ["email:you@example.com|org:<account-id>"]
    }
  }
}
```

- Any unknown field rejects the whole file.
- `accounts` doubles as a provider allowlist; every provider referenced in `models` must be listed in `accounts` when `accounts` is set.
- Scoped client tokens receive `403` on gateway-wide `/v1/usage` and `/v1/credentials/check`.

## Plan-gating limitation

Per-model subscription plan gating (e.g. restricting specific Codex models to Plus vs. Pro tiers before dispatch) is inactive because `noruma` does not ship a dynamic model plan-tier catalog. Quota-aware ranking, credit-overage handling, Spark/Chat scope isolation, and reactive 403 `model-policy:<model>` rotation remain active.

## Environment Variables

- `NORUMA_HOME` — state directory holding `auth.db` (when using SQLite), `auth-gateway.token`, `install-id`, and optional `gateway.toml` (defaults to `~/.noruma`).
- `NORUMA_DB_BACKEND` — database backend override (`sqlite` or `postgres`; defaults to `sqlite`).
- `NORUMA_DB_URL` (or `NORUMA_PG_DSN`) — database connection URL or libpq DSN (`postgres://...`, `sqlite:...`).
- `NORUMA_DB_PATH` / `NORUMA_DB_SCHEMA` / `NORUMA_DB_MAX_CONNECTIONS` — SQLite path, PostgreSQL schema (default `public`), and pool size overrides.
- `NORUMA_PG_HOST`, `NORUMA_PG_PORT`, `NORUMA_PG_USER`, `NORUMA_PG_PASSWORD`, `NORUMA_PG_DBNAME`, `NORUMA_PG_SSLMODE` — Sato-compatible PostgreSQL component overrides.
- `NORUMA_CLAUDE_CODE_VERSION` — overrides the Claude Code CLI version sent in Anthropic OAuth billing headers and `User-Agent` (default `2.1.321`; automatically adopts newer server-required versions on `claude_code_version_too_old`).

### Database Backend Settings (`$NORUMA_HOME/gateway.toml`)

Precedence: CLI flags (`--db-backend`, `--db-url`, `--db-path`, `--db-schema`) > environment variables > `$NORUMA_HOME/gateway.toml` > default SQLite (`$NORUMA_HOME/auth.db`).

```toml
[database]
backend = "postgres" # or "sqlite" (default)
url = "postgres://postgres:sato@127.0.0.1:5432/sato?sslmode=disable"
schema = "noruma_auth" # optional, default "public"
max_connections = 16
```
