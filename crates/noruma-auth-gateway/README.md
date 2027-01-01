# noruma-auth-gateway

Standalone multi-account OAuth HTTP gateway and CLI translating Anthropic Messages (`/v1/messages`), OpenAI Responses (`/v1/responses`), and OpenAI Chat Completions (`/v1/chat/completions`) onto `noruma-auth` and `noruma-llm`.

## Main Types

- `GatewayState`, `build_router` — axum router with CORS, bearer/`x-api-key` auth, `/healthz`, `/v1/models`, `/v1/usage`, `/v1/credentials/check`
- `ClientTable`, `ClientScope`, `parse_clients_json` — hot-reloading scoped `clients.json`
- `GatewayConfig` — `$NORUMA_HOME/gateway.toml` loader for `[database]` (`sqlite` / `postgres`) and `[models]`
- `ModelCatalog`, `ModelEntry`, `ModelListRow` — bundled chat catalog (from `noruma_auth::models::BUNDLED_MODELS`) with `$NORUMA_HOME/gateway.toml` overrides
- `codec::{anthropic, responses, chat}` — streaming and non-streaming wire codecs

## Usage

```sh
noruma-auth-gateway login anthropic
noruma-auth-gateway login openai-codex --device
noruma-auth-gateway usage
noruma-auth-gateway serve --bind 127.0.0.1:4000
```
