# noruma-llm

Vendor-neutral LLM message model, streaming event vocabulary, execution context, and provider adapters.

## Main Types

- `CompletionRequest`, `Message`, `ContentBlock`, `ToolSchema`, `ToolChoice`, `StreamEvent`, `Usage`, `Accumulator`
- `Provider`, `ProviderConfig`, `Completion`, `ProviderFormat` (`Anthropic`, `OpenAi`, `OpenAiResponses`, `OpenAiCodex`, `Gemini`)
- `CredentialResolver`, `KeyAttempt`, `ResolvedKey`, `Ctx`, `LlmError`, `HttpStatusError`

## Usage

```rust,no_run
use noruma_llm::{CompletionRequest, Ctx, Message, ProviderConfig, ProviderFormat};

# async fn demo() -> noruma_llm::Result<()> {
let provider = ProviderConfig {
    format: ProviderFormat::Anthropic,
    model: "claude-sonnet-4-6".into(),
    api_key: std::env::var("ANTHROPIC_API_KEY").ok(),
    ..Default::default()
}
.build()?;
let comp = provider
    .complete(
        &Ctx::background(),
        CompletionRequest {
            messages: vec![Message::user_text("Hello")],
            ..Default::default()
        },
    )
    .await?;
let _ = comp;
# Ok(()) }
```
