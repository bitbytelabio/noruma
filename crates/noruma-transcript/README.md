# noruma-transcript

Append-only transcript store and writer (JSONL, SQLite, PostgreSQL) enabling conversation persistence and session resume.

## Main Types

- `Store`, `Writer`, `Record`, `RecordKind`, `Resumed`, `SessionInfo`, `TranscriptError`
- `generate_session_id`, `generate_agent_id`, `messages`, `last_uuid`, `injected_ttsr_rules`

## Usage

```rust
use noruma_transcript::{Store, generate_session_id};

let store = Store::open("/tmp/noruma-transcripts");
let sid = generate_session_id();
let _writer = store.new_writer(&sid, "");
```
