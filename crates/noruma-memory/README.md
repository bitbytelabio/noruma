# noruma-memory

File-backed persistent long-term memory using Markdown files with YAML frontmatter, a `MEMORY.md` index, and relevance selection.

## Main Types

- `Store`, `Memory`
- `tools::{recall_tool, record_tool, tools}`, `Store::relevant`

## Usage

```rust,no_run
use std::sync::Arc;
use noruma_memory::{Store, tools::tools};

let store = Arc::new(Store::new("/tmp/noruma-memory"));
let _mem_tools = tools(&store);
```
