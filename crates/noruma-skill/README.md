# noruma-skill

Discovery, YAML frontmatter parsing, and registry for reusable `SKILL.md` instruction packages injected on demand via the `Skill` tool.

## Main Types

- `Skill`, `Registry`, `OnInvoke`
- `load_dir`, `parse`

## Usage

```rust
use noruma_skill::{Registry, load_dir};

let mut reg = Registry::new();
for skill in load_dir("./skills")? {
    reg.register(skill);
}
```
