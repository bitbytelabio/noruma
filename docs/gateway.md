# The auth gateway

`noruma-auth-gateway` pools Claude Code Max (`anthropic`) and ChatGPT Plus/Pro (`openai-codex`) OAuth accounts behind one local HTTP server. It ranks accounts by remaining quota, pins sticky sessions, and rotates on 429, 401, and 403 responses. It serves `/healthz`, `/v1/models`, `/v1/usage`, `/v1/credentials/check`, `/v1/messages`, `/v1/responses`, and `/v1/chat/completions`.

## 1. Accounts

Log accounts into the pool before starting the server:

```sh
# Claude Code Max (browser PKCE + paste code)
cargo run -p noruma-auth-gateway -- login anthropic

# OpenAI Codex (browser callback on localhost:1455, or headless --device)
cargo run -p noruma-auth-gateway -- login openai-codex
cargo run -p noruma-auth-gateway -- login openai-codex --device

# Import existing credentials from an omp SQLite database
# (defaults to ~/.omp/agent/agent.db or ~/.omp/agent/models.db; override with --db <PATH>)
cargo run -p noruma-auth-gateway -- import-omp
```

Inspect or remove stored accounts:

```sh
cargo run -p noruma-auth-gateway -- accounts             # --provider, --json
cargo run -p noruma-auth-gateway -- usage                # --provider, --json, --refresh
cargo run -p noruma-auth-gateway -- check --strict       # --json; sends a 16-token ping per credential
cargo run -p noruma-auth-gateway -- logout anthropic <target>
```

`usage` honors a 5-minute (±25% jitter) cache unless `--refresh` is passed. `logout` accepts an identity key (for example `email:you@example.com|org:<id>`), an email, or a numeric row id. `--device` is supported for `openai-codex` only.

## 2. Start

```sh
cargo run -p noruma-auth-gateway -- serve --bind 127.0.0.1:4000
```

Flags for `serve`:

- `--bind <ADDR:PORT>` — listen address (default `127.0.0.1:4000`).
- `--no-auth` — disable bearer authentication (cannot be combined with `--clients`).
- `--clients <PATH>` — path to a scoped `clients.json` file (reloaded every 10 s).
- `--trust-proxy-headers` — trust `X-Forwarded-For` / `X-Real-IP` headers for peer logging.

Print or replace the unscoped bearer token stored in `$NORUMA_HOME/auth-gateway.token` (mode `0600`), or inspect gateway state:

```sh
noruma-auth-gateway token                # --json
noruma-auth-gateway token --regenerate   # atomic replacement
noruma-auth-gateway status               # --json
```

## 3. Clients

The gateway accepts the bearer token in either `Authorization: Bearer <token>` or `x-api-key`.

Claude Code:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 \
ANTHROPIC_API_KEY=$(noruma-auth-gateway token) \
claude
```

Codex / OpenAI SDKs (`/v1/responses` and `/v1/chat/completions`):

```sh
OPENAI_BASE_URL=http://127.0.0.1:4000/v1 \
OPENAI_API_KEY=$(noruma-auth-gateway token) \
codex
```

## 4. Scoped clients

Pass `--clients /path/to/clients.json` to `serve` to issue tokens limited to specific models and accounts. Generate the lowercase 64-hex SHA-256 digest with `noruma-auth-gateway clients hash <token>`:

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

Rules:

- The file is re-read every 10 s whenever its text changes. Parse or validation errors fail closed by clearing the table and refusing all client tokens until the file is fixed.
- Any unknown field rejects the whole file.
- `tokenSha256` values must be unique and must not match the unscoped gateway token.
- `accounts` also acts as a provider allowlist. When `accounts` is set, every provider named in `models` must appear in `accounts`.
- Scoped client tokens receive `403` on `/v1/usage` and `/v1/credentials/check`.

## 5. Environment

- `NORUMA_HOME` — state directory for `auth.db` (SQLite default), `auth-gateway.token`, `install-id`, and optional `gateway.toml` (default `~/.noruma`).
- `NORUMA_DB_BACKEND` — database backend override (`sqlite` or `postgres`; also accepts `sqlite3`, `postgresql`, `pg`).
- `NORUMA_DB_URL` (or `NORUMA_PG_DSN`) — connection URL or libpq DSN (`postgres://...`, `postgresql://...`, `sqlite:...`). Generic `DATABASE_URL` is ignored.
- `NORUMA_DB_PATH` — SQLite database path (relative paths resolve against `$NORUMA_HOME`).
- `NORUMA_DB_SCHEMA` — PostgreSQL schema name (default `public`).
- `NORUMA_DB_MAX_CONNECTIONS` — pool size override (must be `>= 1`; defaults: `5` for SQLite, `16` for PostgreSQL).
- `NORUMA_DB_ACQUIRE_TIMEOUT_SECS` — pool acquire timeout in seconds (must be `>= 1`; default `10`).
- `NORUMA_PG_HOST`, `NORUMA_PG_PORT`, `NORUMA_PG_USER`, `NORUMA_PG_PASSWORD`, `NORUMA_PG_DBNAME`, `NORUMA_PG_SSLMODE` — PostgreSQL component overrides (used when `url` is unset; `NORUMA_PG_PASSWORD` is not trimmed).
- `NORUMA_CLAUDE_CODE_VERSION` — overrides the Claude Code CLI version sent in Anthropic OAuth billing headers and `User-Agent` (default `2.1.326`; when unset, adopts newer required versions on `claude_code_version_too_old`).

## 6. Database

Global CLI flags work before or after any subcommand: `--db-backend`, `--db-url`, `--db-path`, `--db-schema`.

Precedence for `[database]`: CLI flags > environment variables > `$NORUMA_HOME/gateway.toml` > default SQLite (`$NORUMA_HOME/auth.db`).

Example `$NORUMA_HOME/gateway.toml`:

```toml
extended_context = true # default; set false to advertise standard windows on /v1/models

[database]
backend = "postgres" # or "sqlite" (default)
url = "postgres://postgres:sato@127.0.0.1:5432/sato?sslmode=disable"
schema = "noruma_auth" # optional, default "public"
max_connections = 16
acquire_timeout_secs = 10
auto_migrate = true

[models]
# Optional, per provider: the models to list instead of the bundled and discovered ones.
# Other models still work; to restrict a client, use `models` in clients.json.
anthropic = ["claude-sonnet-4-6"]
"openai-codex" = ["gpt-6-luna"]
```

A missing `gateway.toml` falls back to defaults. An unreadable or malformed `gateway.toml` fails with an error instead of falling back.

Defaults: SQLite `max_connections = 5`, PostgreSQL `max_connections = 16`, `acquire_timeout_secs = 10`, PostgreSQL `schema = "public"`, `auto_migrate = true`, `extended_context = true`.

## 7. Known limits

- Per-model subscription plan gating (for example restricting Codex models to Plus vs. Pro tiers before dispatch) is inactive (`PLAN_GATE_ACTIVE = false` in `noruma-auth`) because there is no dynamic model plan-tier catalog. Quota ranking, credit-overage handling, Spark/Chat scope isolation, and reactive 403 `model-policy:<model>` rotation remain active.
- Request bodies are capped at 64 MiB with a 60 s read timeout (`413` on size/read failure, `408` on timeout).
- `--no-auth` and `--clients` cannot be used together.
- Scoped client tokens cannot read `/v1/usage` or `/v1/credentials/check` (`403`).
