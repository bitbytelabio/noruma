# noruma

Façade crate re-exporting the entire `noruma` Agent Harness SDK under ergonomic module names.

## Main Modules

- `noruma::agentcore` — stateful `Session` and one-shot `run`
- `noruma::llm` — vendor-neutral message model and Anthropic / OpenAI / Codex providers
- `noruma::tool`, `noruma::permission`, `noruma::harness` — tools, 4-stage permission pipeline, streaming query loop
- `noruma::autolearn`, `noruma::compaction`, `noruma::hook`, `noruma::mcp`, `noruma::plan`, `noruma::memory`, `noruma::skill`, `noruma::subagent`, `noruma::syntax`, `noruma::toolcmd`, `noruma::transcript`, `noruma::ttsr`, `noruma::noa`
- Feature-gated (enabled by default): `noruma::auth` (`auth` / `auth-sqlite` / `auth-postgres`), `noruma::browser` (`browser`), `noruma::dap` (`dap`), `noruma::nemo` (`nemo` / `nemo-sqlite` / `nemo-postgres`), `noruma::noa_adapter` (`noa-adapter`)

## Usage

```rust,no_run
use noruma::{agentcore, llm};

# fn demo() -> llm::Result<()> {
let provider = llm::ProviderConfig {
    format: llm::ProviderFormat::Anthropic,
    model: "claude-sonnet-4-6".into(),
    ..Default::default()
}
.build()?;
let mut session = agentcore::Session::new(agentcore::Options {
    provider: Some(provider),
    system_prompt: vec!["You are a helpful coding agent.".into()],
    ..Default::default()
});
# let _ = &mut session;
# Ok(()) }
```
