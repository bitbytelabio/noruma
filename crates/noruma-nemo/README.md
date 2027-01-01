# noruma-nemo

Dual SQLite/PostgreSQL hybrid and 5-voice polyphonic long-term memory engine for `noruma`. Use it when an agent needs persistent, scoped, searchable memory across sessions with SQL storage, optional dense embeddings, graph linking, and consolidation instead of plain Markdown files in `noruma-memory`.

## Main Types

- `Nemo`, `BeamMemory` — high-level facade and underlying memory engine
- `NemoConfig`, `DatabaseConfig`, `DbBackend`, `Scoping`, `WeightsConfig` — storage, scoping, embedding, LLM, and ranking settings
- `NemoStore` — SQLx storage abstraction (`sqlite` FTS5/WAL and `postgres` schema-isolated `TSVECTOR`/`GIN`)
- `NemoSessionState`, `NemoBackend` — `noruma_memory::MemoryBackend` integration with first-turn `<memories>` auto-recall and throttled auto-retain
- `RememberOptions`, `RecallOptions`, `RecallHit`, `EditRequest`, `EditResult` — write, search, and edit payloads
- `Embedder`, `HttpEmbedder`, `HashedBowEmbedder`, `FastembedEmbedder` (`local-embeddings` feature) — pluggable embedding providers
- `nemo_tools` — builds `recall`, `retain`, `reflect`, `memory_edit`, and `read_memory` tools

## Usage

```rust,no_run
use noruma_llm::Ctx;
use noruma_nemo::{Nemo, NemoConfig, RecallOptions, RememberOptions};

# async fn demo() -> noruma_nemo::Result<()> {
let nemo = Nemo::open(NemoConfig::default()).await?;
let ctx = Ctx::background();
nemo.remember(&ctx, "CI pins Rust 1.100.", RememberOptions::default())
    .await?;
let hits = nemo
    .recall(&ctx, "Rust version", RecallOptions::default())
    .await?;
let _ = hits;
# Ok(()) }
```

## Limits and Rules

- Cargo features: `sqlite` and `postgres` are enabled by default; at least one must be enabled or the crate fails to compile. `local-embeddings` enables optional local ONNX `fastembed`.
- Database defaults: SQLite at `$NORUMA_HOME/nemo/nemo.db` (`max_connections = 5`), PostgreSQL schema `public` (`max_connections = 16`), acquire timeout `10` s, `auto_migrate = true`.
- Environment variables prefer `NEMO_*` (`NEMO_DB_BACKEND`, `NEMO_DB_URL`, `NEMO_DB_PATH`, `NEMO_DB_SCHEMA`, `NEMO_EMBEDDING_MODEL`, `NEMO_POLYPHONIC_RECALL`, `NEMO_ENHANCED_RECALL`, `NEMO_PROACTIVE_LINKING`, `NEMO_*_WEIGHT`) and fall back to `MNEMOPI_*` when unset (for keys that have a fallback) while `read_env` is `true`.
- Default scoping is `Scoping::PerProject` with base bank `"default"`. `auto_retain` defaults to `true` every `4` user turns and buffers up to `64` messages between writes.
- Default `content_preview_chars` is `500` (`0` disables clipping); `injection_token_limit` is `5_000`; `recall_limit` is `8`; `working_memory_ttl_hours` is `24`.
- Default local embedding model constants: `BAAI/bge-base-en-v1.5` (`en`) and `intfloat/multilingual-e5-large` (`multilingual`).
