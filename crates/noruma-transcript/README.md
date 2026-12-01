# noruma-transcript

Append-only JSONL transcript store and writer enabling conversation persistence and session resume.

## Main Types

- `Store`, `Writer`, `Record`, `LoadError`
- `new_store`, `new_session_id`, `messages`, `last_uuid`, `TYPE_MESSAGE`, `TYPE_BOUNDARY`

## Usage

```rust
use noruma_transcript::{new_session_id, new_store};

let store = new_store("/tmp/noruma-transcripts");
let sid = new_session_id();
let _writer = store.open(&sid)?;
```
