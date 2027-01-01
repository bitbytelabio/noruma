# noruma-agentcore

High-level agent session SDK aggregating `noruma-llm`, tools, permissions, hooks, compaction, plan mode, memory, skills, and transcripts behind one stateful `Session`.

## Main Types

- `Session`, `Options`, `PromptStream`, `run`
- `PlanOptions`, `MemoryOptions`, `BuiltinCompactor`, `TranscriptRecorder`

## Usage

```rust,no_run
use noruma_agentcore::{Options, Session};
use noruma_llm::{Ctx, ProviderConfig, ProviderFormat};

# async fn demo() -> noruma_llm::Result<()> {
let provider = ProviderConfig {
    format: ProviderFormat::Anthropic,
    model: "claude-sonnet-4-6".into(),
    ..Default::default()
}
.build()?;
let mut session = Session::new(Options {
    provider: Some(provider),
    system_prompt: vec!["You are a helpful assistant.".into()],
    ..Default::default()
});
let _stream = session.prompt(&Ctx::background(), "Inspect the repository.").await;
# Ok(()) }
```
