# noruma-syntax

Tree-sitter structure probes and ast-grep pattern search/rewrite helpers for coding tools. Use it when you need language detection, syntax validity checks, enclosing block lookup, or AST-based find-and-replace.

## Main Types and Functions

- `Lang`, `SupportLang` — ast-grep built-in languages (`Lang::Builtin`) plus `Lang::Rhai`
- `NodeSpan` — 1-indexed inclusive `start_line`, `end_line`, and syntax `kind`
- `SyntaxError` — `InvalidPattern` and `InvalidUtf8`
- `lang_for_path`, `lang_by_name`, `language_name` — language lookup by extension or name/alias
- `parse_tree`, `parses_cleanly`, `parses_cleanly_lang` — parsing and error-free checks
- `node_chain_at`, `enclosing_block_boundaries`, `block_at` — line-oriented AST probes
- `search::{AstMatch, Rewrite, find_all, rewrite}` — structural pattern search and rewrite

## Usage

```rust,no_run
use std::path::Path;
use noruma_syntax::{lang_for_path, parses_cleanly, search};

# fn demo() -> Result<(), noruma_syntax::SyntaxError> {
let path = Path::new("app.ts");
let src = "console.log(a);\nconsole.log(b + 1);\n";
assert_eq!(parses_cleanly(path, src), Some(true));

let lang = lang_for_path(path).expect("supported extension");
let (out, count) = search::rewrite(
    lang,
    src,
    &[search::Rewrite {
        pattern: "console.log($A)".into(),
        template: "logger.info($A)".into(),
    }],
)?;
assert_eq!(count, 2);
let _ = out;
# Ok(()) }
```

## Limits and Rules

- All line numbers and `AstMatch` columns are 1-indexed; line spans are inclusive.
- Supported languages are `ast_grep_language::SupportLang` plus `.rhai` (`Lang::Rhai`). Because Rhai identifiers cannot contain `$`, meta-variables are rewritten to `µ` during pattern preprocessing.
- `node_chain_at` and `enclosing_block_boundaries` include comments; `block_at` skips comments.
- Probe functions return `None` for unknown file extensions. `node_chain_at` and `block_at` also return `None` on blank or out-of-range lines; `enclosing_block_boundaries` returns `None` if the tree contains any syntax error, and `block_at` returns `None` if the selected subtree contains an error.
- `search::find_all` leaves `AstMatch::path` empty for the caller to fill in.
