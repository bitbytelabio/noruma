//! Tree-sitter-based JS/TS cell preprocessor and AST rewriter for persistent `Eval` JS workers.
//!
//! Rewrites top-level bindings (`const`/`let`/`var`/`function`/`class`/`import`) onto `globalThis`
//! so declarations survive across cells and can be redeclared without `SyntaxError`, rewrites
//! static `import` statements to `await __noruma_import__(...)`, and returns the final expression
//! statement's value from an async IIFE.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use noruma_syntax::tree_sitter::Node;
use noruma_syntax::{Lang, SupportLang, parse_tree};
use regex::Regex;

/// Package installation environment target for JS/TS eval.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JsEnvMode {
    /// Isolated per-project cache directory under `<cache_dir>/noruma/eval-js/environments/<hash>`.
    #[default]
    Managed,
    /// Project working directory (`package.json` / `node_modules`).
    Project,
}

/// Output of magic preprocessing on one JS/TS cell.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JsPreprocessed {
    /// Remaining JS/TS code after extracting magics and rewriting `!shell` lines.
    pub code: String,
    /// Packages requested via `%bun add ...`.
    pub packages: Vec<String>,
    /// Optional environment mode switch via `%environment managed|project`.
    pub environment: Option<JsEnvMode>,
    /// Optional local script path loaded via `%load <path>`.
    pub loaded_file: Option<PathBuf>,
}

static STANDALONE_MAGIC: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^%(load|pip|bun|environment)(?:[ \t]+([\s\S]*))?$").expect("fixed regex")
});
static BUN_ADD_LINE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*%bun\s+add\s+(.+)$").expect("fixed regex"));
static PIP_LINE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*%pip\b").expect("fixed regex"));
static SHELL_LINE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\s*)!([^=].*)$").expect("fixed regex"));

/// Parses shell-style whitespace-delimited arguments with single/double quote support.
fn split_shell_words(input: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            if c == '\\' && q == '"' {
                if let Some(next) = chars.next() {
                    cur.push(next);
                } else {
                    return Err("unterminated escape in quoted argument".to_owned());
                }
            } else if c == q {
                quote = None;
            } else {
                cur.push(c);
            }
            continue;
        }
        match c {
            '\'' | '"' => {
                quote = Some(c);
                in_token = true;
            }
            '\\' => {
                in_token = true;
                if let Some(next) = chars.next() {
                    cur.push(next);
                } else {
                    return Err("trailing backslash in argument".to_owned());
                }
            }
            c if c.is_whitespace() => {
                if in_token {
                    out.push(std::mem::take(&mut cur));
                    in_token = false;
                }
            }
            _ => {
                in_token = true;
                cur.push(c);
            }
        }
    }
    if quote.is_some() {
        return Err("unterminated quote in magic command".to_owned());
    }
    if in_token {
        out.push(cur);
    }
    Ok(out)
}

/// Lexical state tracked across physical lines so magics inside strings/templates/comments are
/// never misinterpreted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum LexState {
    #[default]
    Normal,
    BlockComment,
    Template,
}

fn advance_lex_state(line: &str, mut state: LexState) -> LexState {
    let b = line.as_bytes();
    let mut i = 0;
    let mut quote: Option<u8> = None;
    while i < b.len() {
        match state {
            LexState::BlockComment => {
                if i + 1 < b.len() && b[i] == b'*' && b[i + 1] == b'/' {
                    state = LexState::Normal;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            LexState::Template => {
                if b[i] == b'\\' {
                    i += 2;
                } else if b[i] == b'`' {
                    state = LexState::Normal;
                    i += 1;
                } else {
                    i += 1;
                }
            }
            LexState::Normal => {
                if let Some(q) = quote {
                    if b[i] == b'\\' {
                        i += 2;
                    } else if b[i] == q {
                        quote = None;
                        i += 1;
                    } else {
                        i += 1;
                    }
                    continue;
                }
                if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
                    break;
                }
                if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
                    state = LexState::BlockComment;
                    i += 2;
                    continue;
                }
                match b[i] {
                    q @ (b'\'' | b'"') => {
                        quote = Some(q);
                        i += 1;
                    }
                    b'`' => {
                        state = LexState::Template;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
        }
    }
    state
}

fn is_remote_url(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    if lower.starts_with("file://") {
        return false;
    }
    if let Some((scheme, _)) = lower.split_once("://") {
        !scheme.is_empty()
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'.' | b'-'))
    } else {
        false
    }
}

/// Extracts JS/TS magics (`%bun add`, `%environment`, `%load`, `!shell`) while preserving code
/// inside strings, template literals, and comments.
pub fn preprocess_js(code: &str, cwd: &Path) -> Result<JsPreprocessed, String> {
    let trimmed = code.trim();
    if let Some(caps) = STANDALONE_MAGIC.captures(trimmed) {
        let cmd = &caps[1];
        let rest = caps.get(2).map_or("", |m| m.as_str());
        if rest.contains(['\n', '\r']) && matches!(cmd, "load" | "environment") {
            return Err(
                "Use %load and %environment as standalone cells; run subsequent code in another eval call."
                    .to_owned(),
            );
        }
        match cmd {
            "pip" => {
                return Err("Use %bun add for JavaScript dependencies.".to_owned());
            }
            "environment" => {
                let words = split_shell_words(rest)?;
                if words.len() != 1 {
                    return Err(
                        "Usage: %environment managed|project. Project selection permits project dependency changes."
                            .to_owned(),
                    );
                }
                let mode = match words[0].as_str() {
                    "managed" => JsEnvMode::Managed,
                    "project" => JsEnvMode::Project,
                    _ => {
                        return Err(
                            "Usage: %environment managed|project. Project selection permits project dependency changes."
                                .to_owned(),
                        );
                    }
                };
                return Ok(JsPreprocessed {
                    environment: Some(mode),
                    ..Default::default()
                });
            }
            "load" => {
                let words = split_shell_words(rest)?;
                if words.len() != 1 || words[0].is_empty() {
                    return Err(
                        "Usage: %load <script path>. Quote paths containing spaces.".to_owned()
                    );
                }
                let raw_target = &words[0];
                if is_remote_url(raw_target) {
                    return Err(
                        "Eval scripts must be local. Download and inspect remote scripts before executing them."
                            .to_owned(),
                    );
                }
                let stripped = raw_target.strip_prefix("file://").unwrap_or(raw_target);
                let path = {
                    let p = Path::new(stripped);
                    if p.is_absolute() {
                        p.to_path_buf()
                    } else {
                        cwd.join(p)
                    }
                };
                let loaded = std::fs::read_to_string(&path)
                    .map_err(|e| format!("Cannot load eval script {raw_target}: {e}"))?;
                let mut sub = preprocess_js(&loaded, path.parent().unwrap_or(cwd))?;
                sub.loaded_file = Some(path);
                return Ok(sub);
            }
            "bun" if !rest.contains(['\n', '\r']) => {
                let words = split_shell_words(rest)?;
                if words.first().map(String::as_str) != Some("add") || words.len() < 2 {
                    return Err(
                        "Usage: %bun add <package requirements...>. Quote requirements containing spaces."
                            .to_owned(),
                    );
                }
                return Ok(JsPreprocessed {
                    packages: words[1..].to_vec(),
                    ..Default::default()
                });
            }
            _ => {}
        }
    }

    let mut packages = Vec::new();
    let mut out_lines = Vec::new();
    let mut state = LexState::Normal;
    for line in code.split('\n') {
        if state != LexState::Normal {
            state = advance_lex_state(line, state);
            out_lines.push(line.to_owned());
            continue;
        }
        if PIP_LINE.is_match(line) {
            return Err("Use %bun add for JavaScript dependencies.".to_owned());
        }
        if let Some(caps) = BUN_ADD_LINE.captures(line) {
            let words = split_shell_words(caps[1].trim())?;
            if words.is_empty() {
                return Err(
                    "Usage: %bun add <package requirements...>. Quote requirements containing spaces."
                        .to_owned(),
                );
            }
            packages.extend(words);
            continue;
        }
        if let Some(caps) = SHELL_LINE.captures(line) {
            let cmd = serde_json::to_string(&caps[2]).unwrap_or_default();
            out_lines.push(format!("{}await __noruma_sh({cmd});", &caps[1]));
            continue;
        }
        state = advance_lex_state(line, state);
        out_lines.push(line.to_owned());
    }
    Ok(JsPreprocessed {
        code: out_lines.join("\n"),
        packages,
        environment: None,
        loaded_file: None,
    })
}

// ---------------------------------------------------------------- tree-sitter AST cell rewriter

fn text_of<'a>(src: &'a str, node: Node<'_>) -> &'a str {
    &src[node.byte_range()]
}

/// Collects every bound variable name inside a JS/TS binding pattern (`identifier`,
/// `object_pattern`, `array_pattern`, `rest_pattern`, `assignment_pattern`, `pair_pattern`,
/// `shorthand_property_identifier_pattern`).
fn collect_pattern_idents(src: &str, node: Node<'_>, out: &mut Vec<String>) {
    match node.kind() {
        "identifier" | "shorthand_property_identifier_pattern" => {
            let name = text_of(src, node).trim();
            if !name.is_empty() && !out.iter().any(|existing| existing == name) {
                out.push(name.to_owned());
            }
        }
        "pair_pattern" => {
            if let Some(val) = node.child_by_field_name("value") {
                collect_pattern_idents(src, val, out);
            }
        }
        "assignment_pattern" => {
            if let Some(left) = node.child_by_field_name("left") {
                collect_pattern_idents(src, left, out);
            }
        }
        "rest_pattern" | "object_pattern" | "array_pattern" => {
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                collect_pattern_idents(src, child, out);
            }
        }
        _ => {}
    }
}

fn rewrite_var_or_lexical(src: &str, decl: Node<'_>) -> String {
    let mut out = String::new();
    let mut cursor = decl.walk();
    for child in decl.named_children(&mut cursor) {
        if child.kind() != "variable_declarator" {
            continue;
        }
        let Some(name_node) = child.child_by_field_name("name") else {
            continue;
        };
        let value_node = child.child_by_field_name("value");
        if name_node.kind() == "identifier" {
            let ident = text_of(src, name_node).trim();
            match value_node {
                Some(val) => {
                    let _ = writeln!(out, "globalThis.{ident} = ({});", text_of(src, val));
                }
                None => {
                    let _ = writeln!(
                        out,
                        "if (!({:?} in globalThis)) globalThis.{ident} = undefined;",
                        ident
                    );
                }
            }
        } else {
            let mut idents = Vec::new();
            collect_pattern_idents(src, name_node, &mut idents);
            let pattern_src = text_of(src, name_node);
            if let Some(val) = value_node {
                let _ = write!(out, "{{ let {pattern_src} = ({}); ", text_of(src, val));
                for id in &idents {
                    let _ = write!(out, "globalThis.{id} = {id}; ");
                }
                out.push_str("}\n");
            } else {
                for id in &idents {
                    let _ = writeln!(
                        out,
                        "if (!({:?} in globalThis)) globalThis.{id} = undefined;",
                        id
                    );
                }
            }
        }
    }
    if out.is_empty() {
        text_of(src, decl).to_owned()
    } else {
        out
    }
}

fn rewrite_import(src: &str, stmt: Node<'_>) -> String {
    // Skip TypeScript `import type ...` (erased by transpiler).
    let raw = text_of(src, stmt);
    if raw.trim_start().starts_with("import type ") || raw.trim_start().starts_with("import type{")
    {
        return raw.to_owned();
    }
    let Some(source_node) = stmt.child_by_field_name("source") else {
        return raw.to_owned();
    };
    let spec = text_of(src, source_node);

    let mut default_ident: Option<String> = None;
    let mut namespace_ident: Option<String> = None;
    let mut named_bindings: Vec<(String, String)> = Vec::new();

    let mut cursor = stmt.walk();
    for child in stmt.named_children(&mut cursor) {
        if child.kind() == "import_clause" {
            let mut c2 = child.walk();
            for clause_child in child.named_children(&mut c2) {
                match clause_child.kind() {
                    "identifier" => {
                        default_ident = Some(text_of(src, clause_child).trim().to_owned());
                    }
                    "namespace_import" => {
                        let mut c3 = clause_child.walk();
                        for ns_child in clause_child.named_children(&mut c3) {
                            if ns_child.kind() == "identifier" {
                                namespace_ident = Some(text_of(src, ns_child).trim().to_owned());
                            }
                        }
                    }
                    "named_imports" => {
                        let mut c3 = clause_child.walk();
                        for spec_node in clause_child.named_children(&mut c3) {
                            if spec_node.kind() != "import_specifier" {
                                continue;
                            }
                            let spec_raw = text_of(src, spec_node).trim();
                            if spec_raw.starts_with("type ") {
                                continue;
                            }
                            let orig = spec_node
                                .child_by_field_name("name")
                                .map(|n| text_of(src, n).trim().to_owned());
                            let alias = spec_node
                                .child_by_field_name("alias")
                                .map(|n| text_of(src, n).trim().to_owned());
                            if let Some(orig) = orig {
                                let local = alias.unwrap_or_else(|| orig.clone());
                                named_bindings.push((orig, local));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if default_ident.is_none() && namespace_ident.is_none() && named_bindings.is_empty() {
        return format!("await __noruma_import__({spec});\n");
    }

    let mut out = format!("{{ const __noruma_m = await __noruma_import__({spec}); ");
    if let Some(def) = default_ident {
        let _ = write!(
            out,
            "globalThis.{def} = (__noruma_m && typeof __noruma_m === 'object' && 'default' in __noruma_m) ? __noruma_m.default : __noruma_m; "
        );
    }
    if let Some(ns) = namespace_ident {
        let _ = write!(out, "globalThis.{ns} = __noruma_m; ");
    }
    for (orig, local) in named_bindings {
        let key = serde_json::to_string(&orig).unwrap_or_else(|_| format!("{orig:?}"));
        let _ = write!(out, "globalThis.{local} = __noruma_m[{key}]; ");
    }
    out.push_str("}\n");
    out
}

fn rewrite_declaration(src: &str, node: Node<'_>) -> String {
    match node.kind() {
        "lexical_declaration" | "variable_declaration" => rewrite_var_or_lexical(src, node),
        "function_declaration" | "generator_function_declaration" | "class_declaration" => {
            if let Some(name) = node.child_by_field_name("name") {
                let ident = text_of(src, name).trim();
                format!("globalThis.{ident} = ({});\n", text_of(src, node))
            } else {
                format!("{}\n", text_of(src, node))
            }
        }
        "import_statement" => rewrite_import(src, node),
        "export_statement" => {
            if let Some(inner) = node.child_by_field_name("declaration") {
                rewrite_declaration(src, inner)
            } else {
                format!("{}\n", text_of(src, node))
            }
        }
        _ => format!("{}\n", text_of(src, node)),
    }
}

/// Rewrites a JS/TS cell into an async IIFE that persists top-level bindings on `globalThis`,
/// rewrites static imports, and returns the final expression statement's value.
#[must_use]
pub fn rewrite_js_cell(code: &str, typescript: bool) -> String {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return "(async () => {})()".to_owned();
    }
    let lang = if typescript {
        Lang::Builtin(SupportLang::TypeScript)
    } else {
        Lang::Builtin(SupportLang::JavaScript)
    };
    let Some(tree) = parse_tree(lang, code) else {
        return format!("(async () => {{\n{code}\n}})()");
    };
    let root = tree.root_node();
    if root.has_error() {
        // Leave user syntax errors untouched so Bun/Node prints the authentic error.
        return format!("(async () => {{\n{code}\n}})()");
    }

    let mut stmts: Vec<Node<'_>> = Vec::new();
    let mut cursor = root.walk();
    for child in root.named_children(&mut cursor) {
        if !matches!(
            child.kind(),
            "comment" | "empty_statement" | "hash_bang_line"
        ) {
            stmts.push(child);
        }
    }
    if stmts.is_empty() {
        return "(async () => {})()".to_owned();
    }

    let mut body = String::with_capacity(code.len() + 64);
    let last_idx = stmts.len() - 1;
    for (idx, stmt) in stmts.into_iter().enumerate() {
        if idx == last_idx && stmt.kind() == "expression_statement" {
            // Strip any trailing semicolon from the expression statement before `return (...)`.
            let expr_src = text_of(src_str(code), stmt).trim();
            let expr_src = expr_src.strip_suffix(';').unwrap_or(expr_src).trim();
            if !expr_src.is_empty() {
                let _ = writeln!(body, "return (\n{expr_src}\n);");
            }
        } else {
            body.push_str(&rewrite_declaration(code, stmt));
        }
    }
    format!("(async () => {{\n{body}}})()")
}

#[inline]
const fn src_str(s: &str) -> &str {
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_handles_magics_and_ignores_strings() {
        let wd = Path::new("/tmp");
        let p = preprocess_js("%bun add zod \"pkg with space\"", wd).unwrap();
        assert_eq!(p.packages, vec!["zod", "pkg with space"]);
        assert!(p.code.is_empty());

        let p = preprocess_js("%environment project", wd).unwrap();
        assert_eq!(p.environment, Some(JsEnvMode::Project));

        assert!(
            preprocess_js("%pip install requests", wd)
                .unwrap_err()
                .contains("%bun add")
        );
        assert!(
            preprocess_js("%load https://evil.example/a.js", wd)
                .unwrap_err()
                .contains("must be local")
        );

        let src = "const t = `\n!not_shell\n%bun add nope\n`;\n!echo hi\n";
        let p = preprocess_js(src, wd).unwrap();
        assert!(p.packages.is_empty());
        assert!(p.code.contains("!not_shell"));
        assert!(p.code.contains("await __noruma_sh(\"echo hi\");"));
    }

    #[test]
    fn rewrite_persists_bindings_imports_and_returns_tail_expr() {
        let code = r#"
import path, { join as pathJoin } from "node:path";
import * as fs from "node:fs";
const x: number = 41;
const { a, b: renamed = 2 } = { a: 10, b: 20 };
async function inc(n: number): Promise<number> { return n + 1; }
class Box { value = 1; }
await inc(x) + a + renamed
"#;
        let out = rewrite_js_cell(code, true);
        assert!(
            out.contains("await __noruma_import__(\"node:path\")"),
            "{out}"
        );
        assert!(out.contains("globalThis.path ="), "{out}");
        assert!(
            out.contains("globalThis.pathJoin = __noruma_m[\"join\"]"),
            "{out}"
        );
        assert!(out.contains("globalThis.fs = __noruma_m"), "{out}");
        assert!(out.contains("globalThis.x = (41);"), "{out}");
        assert!(out.contains("globalThis.a = a;"), "{out}");
        assert!(out.contains("globalThis.renamed = renamed;"), "{out}");
        assert!(
            out.contains("globalThis.inc = (async function inc"),
            "{out}"
        );
        assert!(out.contains("globalThis.Box = (class Box"), "{out}");
        assert!(
            out.contains("return (\nawait inc(x) + a + renamed\n);"),
            "{out}"
        );
    }

    #[test]
    fn rewrite_preserves_syntax_error_for_runtime() {
        let broken = "const x = ;";
        let out = rewrite_js_cell(broken, true);
        assert!(out.contains(broken));
    }
}
