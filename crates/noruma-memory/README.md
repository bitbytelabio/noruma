# noruma-memory

File-backed persistent long-term memory using Markdown files with YAML frontmatter, a `MEMORY.md` index, and relevance selection.

## Main Types

- `Store`, `Memory`
- `tools::{recall_tool, record_tool, tools}`, `relevant`

## Usage

```rust
use noruma_memory::{Store, tools::tools};

let store = Store::new("/tmp/noruma-memory");
let _mem_tools = tools(&store);
```
