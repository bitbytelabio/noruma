# noruma-agentcore

High-level agent session SDK aggregating `noruma-llm`, tools, permissions, hooks, compaction, plan mode, memory, skills, and transcripts behind one stateful `Session`.

## Main Types

- `Session`, `Options`, `PromptStream`, `run`
- `PlanOptions`, `MemoryOptions`, `BuiltinCompactor`, `TranscriptRecorder`

## Usage

```rust
use noruma_agentcore::{Options, Session};
use noruma_llm::{Config, Ctx, FORMAT_ANTHROPIC, new_provider};

let provider = new_provider(Config {
    format: FORMAT_ANTHROPIC.into(),
    model: "claude-sonnet-4-6".into(),
    ..Default::default()
})?;
let mut session = Session::new(Options {
    provider: Some(provider),
    system_prompt: vec!["You are a helpful assistant.".into()],
    ..Default::default()
});
let _stream = session.prompt(&Ctx::background(), "Inspect the repository.").await;
```
