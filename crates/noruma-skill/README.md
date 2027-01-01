# noruma-skill

Discovery, YAML frontmatter parsing, and registry for reusable `SKILL.md` instruction packages injected on demand via the `Skill` tool.

## Main Types

- `Skill`, `Registry`, `OnInvoke`
- `load_dir`, `parse`

## Usage

```rust,no_run
use std::path::Path;
use noruma_skill::load_dir;

# fn demo() -> noruma_skill::Result<()> {
let _reg = load_dir(Path::new("./skills"))?;
# Ok(()) }
```

Use `Registry::new` and `Registry::add` when registering parsed `Skill` values manually.
