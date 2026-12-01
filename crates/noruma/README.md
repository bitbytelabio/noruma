# noruma

Façade crate re-exporting the entire `noruma` Agent Harness SDK under ergonomic module names.

## Main Modules

- `noruma::agentcore` — stateful `Session` and one-shot `run`
- `noruma::llm` — vendor-neutral message model and Anthropic / OpenAI / Codex providers
- `noruma::tool`, `noruma::permission`, `noruma::harness` — tools, 4-stage permission pipeline, streaming query loop
- `noruma::compaction`, `noruma::hook`, `noruma::mcp`, `noruma::plan`, `noruma::memory`, `noruma::skill`, `noruma::transcript`, `noruma::noa`
- Feature-gated (enabled by default): `noruma::auth` (`feature = "auth"`), `noruma::noa_adapter` (`feature = "noa-adapter"`)

## Usage

```rust
use noruma::{agentcore, llm};

let provider = llm::new_provider(llm::Config {
    format: llm::FORMAT_ANTHROPIC.into(),
    model: "claude-sonnet-4-6".into(),
    ..Default::default()
})?;
let mut session = agentcore::Session::new(agentcore::Options {
    provider: Some(provider),
    system_prompt: vec!["You are a helpful coding agent.".into()],
    ..Default::default()
});
```
