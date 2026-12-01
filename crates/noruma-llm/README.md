# noruma-llm

Vendor-neutral LLM message model, streaming event vocabulary, execution context, and provider adapters.

## Main Types

- `CompletionRequest`, `Message`, `ContentBlock`, `ToolSchema`, `ToolChoice`, `StreamEvent`, `Usage`, `Accumulator`
- `Provider`, `Config`, `Completion`, `new_provider` (`FORMAT_ANTHROPIC`, `FORMAT_OPENAI`, `FORMAT_OPENAI_RESPONSES`, `FORMAT_OPENAI_CODEX`)
- `CredentialResolver`, `KeyAttempt`, `ResolvedKey`, `Ctx`, `Error`, `HttpStatusError`

## Usage

```rust
use noruma_llm::{CompletionRequest, Config, Ctx, FORMAT_ANTHROPIC, new_provider, types::user_text};

let provider = new_provider(Config {
    format: FORMAT_ANTHROPIC.into(),
    model: "claude-sonnet-4-6".into(),
    api_key: std::env::var("ANTHROPIC_API_KEY")?,
    ..Default::default()
})?;
let comp = provider.complete(&Ctx::background(), CompletionRequest {
    messages: vec![user_text("Hello")],
    ..Default::default()
}).await?;
```
