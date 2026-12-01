# noruma-compaction

Automatic context-window management with micro-compact, circuit breaking, reactive prompt-too-long recovery, and non-destructive `compact_boundary` summaries.

## Main Types

- `Compactor`, `Config`, `Summarizer`
- `summarizer::provider_summarizer`

## Usage

```rust
use noruma_compaction::{Compactor, Config};

let compactor = Compactor::new(Config {
    context_window: 200_000,
    ..Default::default()
}, None);
```
