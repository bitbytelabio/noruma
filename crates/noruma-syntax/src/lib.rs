//! Tree-sitter structure probes and ast-grep search/rewrite for noruma's
//! coding tools. Line numbers are 1-indexed and inclusive throughout.

use std::path::Path;

use ast_grep_core::Language as _;
use ast_grep_core::tree_sitter::LanguageExt as _;
pub use ast_grep_language::SupportLang;
pub use lang::Lang;
pub use tree_sitter;
use tree_sitter::{Node, Parser, Tree};

pub mod lang;
mod rhai;
pub mod search;

/// Errors returned by structural search and rewrite operations.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SyntaxError {
    /// Failed to compile an ast-grep pattern for the target language.
    #[error("invalid pattern {pattern:?}: {message}")]
    InvalidPattern { pattern: String, message: String },
    /// Structural rewrite produced invalid UTF-8 bytes.
    #[error("rewrite produced invalid UTF-8: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),
}

/// Language inferred from a path's extension.
#[must_use]
pub fn lang_for_path(path: &Path) -> Option<Lang> {
    Lang::from_path(path)
}

/// Language by name or alias (`rust`, `rs`, `ts`, `py`...), case-insensitive.
#[must_use]
pub fn lang_by_name(name: &str) -> Option<Lang> {
    name.parse().ok()
}

/// Lowercase language name for prompts (e.g. `rust`), when the path maps to one.
#[must_use]
pub fn language_name(path: &Path) -> Option<String> {
    lang_for_path(path).map(|l| l.to_string())
}

/// A named syntax node's line span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeSpan {
    pub start_line: usize,
    pub end_line: usize,
    pub kind: String,
}

/// Parses `text` with the tree-sitter grammar for `lang`.
#[must_use]
pub fn parse_tree(lang: Lang, text: &str) -> Option<Tree> {
    parse(lang, text)
}

pub(crate) fn parse(lang: Lang, text: &str) -> Option<Tree> {
    let mut parser = Parser::new();
    parser.set_language(&lang.get_ts_language()).ok()?;
    parser.parse(text, None)
}

fn parse_path(path: &Path, text: &str) -> Option<Tree> {
    parse(lang_for_path(path)?, text)
}

fn start_line(n: &Node) -> usize {
    n.start_position().row + 1
}

/// Last content line: a node ending at column 0 of a later row ends on the row before.
fn end_line(n: &Node) -> usize {
    let (s, e) = (n.start_position(), n.end_position());
    if e.column == 0 && e.row > s.row {
        e.row
    } else {
        e.row + 1
    }
}

/// Named node that is not an ERROR/MISSING recovery node; comments included.
fn is_syntax_node(n: &Node) -> bool {
    n.is_named() && !n.is_error() && !n.is_missing()
}

fn counts(n: &Node) -> bool {
    is_syntax_node(n) && !n.kind().contains("comment")
}

fn span(n: &Node) -> NodeSpan {
    NodeSpan {
        start_line: start_line(n),
        end_line: end_line(n),
        kind: n.kind().to_owned(),
    }
}

/// Pre-order walk over every node below (and excluding) `root`.
fn for_each_descendant<'t>(root: Node<'t>, mut f: impl FnMut(Node<'t>)) {
    let mut cursor = root.walk();
    if !cursor.goto_first_child() {
        return;
    }
    loop {
        f(cursor.node());
        if cursor.goto_first_child() {
            continue;
        }
        loop {
            if cursor.goto_next_sibling() {
                break;
            }
            if !cursor.goto_parent() || cursor.node() == root {
                return;
            }
        }
    }
}

/// Whether `text` parses cleanly in `lang` without syntax error nodes.
#[must_use]
pub fn parses_cleanly_lang(lang: Lang, text: &str) -> bool {
    parse(lang, text).is_some_and(|t| !t.root_node().has_error())
}

/// `None` when the language is unknown; otherwise whether the text parses without errors.
#[must_use]
pub fn parses_cleanly(path: &Path, text: &str) -> Option<bool> {
    let lang = lang_for_path(path)?;
    Some(parses_cleanly_lang(lang, text))
}

fn line_text(text: &str, line: usize) -> Option<&str> {
    if line == 0 {
        return None;
    }
    text.split('\n').nth(line - 1)
}

/// Named-node chain containing `line`, innermost-first, root excluded: single-line
/// nodes beginning on the line come first, then every enclosing construct.
/// `None` when the language is unknown, the line is out of range or blank, or the
/// source fails to parse entirely.
#[must_use]
pub fn node_chain_at(path: &Path, text: &str, line: usize) -> Option<Vec<NodeSpan>> {
    if line_text(text, line)?.trim().is_empty() {
        return None;
    }
    let tree = parse_path(path, text)?;
    let root = tree.root_node();
    if root.kind() == "ERROR" {
        return None;
    }
    let mut single = Vec::new();
    let mut enclosing = Vec::new();
    for_each_descendant(root, |n| {
        if !is_syntax_node(&n) {
            return;
        }
        let (s, e) = (start_line(&n), end_line(&n));
        if s == line && e == line {
            single.push(n);
        } else if s <= line && e >= line {
            enclosing.push(n);
        }
    });
    // Pre-order lists outer nodes first; innermost-first means reverse.
    let mut out: Vec<NodeSpan> = single.iter().rev().map(span).collect();
    out.extend(enclosing.iter().rev().map(span));
    Some(out)
}

/// Lines outside the window (union of `ranges`) that close or open a multi-line
/// named node crossing it. `None` when the language is unknown or the source has
/// a syntax error. Sorted and unique.
#[must_use]
pub fn enclosing_block_boundaries(
    path: &Path,
    text: &str,
    ranges: &[(usize, usize)],
) -> Option<Vec<usize>> {
    let tree = parse_path(path, text)?;
    let root = tree.root_node();
    if root.has_error() {
        return None;
    }
    let inside = |l: usize| ranges.iter().any(|&(a, b)| a <= l && l <= b);
    let mut out = Vec::new();
    for_each_descendant(root, |n| {
        if !is_syntax_node(&n) {
            return;
        }
        let (s, e) = (start_line(&n), end_line(&n));
        if s == e {
            return;
        }
        match (inside(s), inside(e)) {
            (true, false) => out.push(e),
            (false, true) => out.push(s),
            _ => {}
        }
    });
    out.sort_unstable();
    out.dedup();
    Some(out)
}

/// The outermost named, non-root node beginning on `line`. `None` when the
/// language is unknown, the line is out of range or blank, no node begins there,
/// or the resolved subtree contains a syntax error.
#[must_use]
pub fn block_at(path: &Path, text: &str, line: usize) -> Option<NodeSpan> {
    if line_text(text, line)?.trim().is_empty() {
        return None;
    }
    let tree = parse_path(path, text)?;
    let mut best: Option<Node> = None;
    for_each_descendant(tree.root_node(), |n| {
        if !counts(&n) || start_line(&n) != line {
            return;
        }
        let wider = best.is_none_or(|b| {
            let (bl, nl) = (b.end_byte() - b.start_byte(), n.end_byte() - n.start_byte());
            nl > bl
        });
        if wider {
            best = Some(n);
        }
    });
    let b = best?;
    if b.has_error() {
        return None;
    }
    Some(span(&b))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> &Path {
        Path::new(s)
    }

    #[test]
    fn block_at_python_def() {
        let src = "def greet(name):\n    msg = 'hi'\n    return msg\n\nx = 1\n";
        let b = block_at(p("a.py"), src, 1).unwrap();
        assert_eq!((b.start_line, b.end_line), (1, 3));
    }

    #[test]
    fn block_at_decorated_python() {
        let src = "@cache\ndef f():\n    return 1\n";
        let b = block_at(p("a.py"), src, 1).unwrap();
        assert_eq!((b.start_line, b.end_line), (1, 3));
        assert_eq!(b.kind, "decorated_definition");
        let b = block_at(p("a.py"), src, 2).unwrap();
        assert_eq!((b.start_line, b.end_line), (2, 3));
        assert_eq!(b.kind, "function_definition");
    }

    #[test]
    fn parses_cleanly_cases() {
        assert_eq!(parses_cleanly(p("a.rs"), "fn x( {"), Some(false));
        assert_eq!(parses_cleanly(p("a.rs"), "fn x() {}\n"), Some(true));
        assert_eq!(parses_cleanly(p("a.unknownext"), "whatever"), None);
    }

    #[test]
    fn boundaries_for_opener_only() {
        let src = "fn main() {\n    let x = 1;\n    println!(\"{x}\");\n}\n";
        let b = enclosing_block_boundaries(p("a.rs"), src, &[(1, 1)]).unwrap();
        assert_eq!(b, vec![4]);
    }

    #[test]
    fn node_chain_orders_single_line_first() {
        let src = "#[derive(Debug)]\nstruct A {\n    x: u8,\n}\n";
        let chain = node_chain_at(p("a.rs"), src, 1).unwrap();
        assert!(
            chain.iter().all(|n| n.start_line == 1 && n.end_line == 1),
            "line 1 only has single-line nodes: {chain:?}"
        );
        assert!(
            chain.iter().any(|n| n.kind == "attribute_item"),
            "{chain:?}"
        );
        assert!(node_chain_at(p("a.rs"), "fn a() {}\n\n", 2).is_none());
        let inner = node_chain_at(p("a.rs"), src, 3).unwrap();
        assert!(
            inner
                .iter()
                .any(|n| n.kind == "struct_item" && n.end_line == 4)
        );
    }

    #[test]
    fn comments_count_for_chains_and_boundaries_but_not_blocks() {
        let src = "class C {\n\t/**\n\t * Old summary.\n\t */\n\tmethod() {}\n}";
        let chain = node_chain_at(p("a.ts"), src, 3).expect("valid TypeScript, non-blank line");
        assert_eq!(
            chain
                .first()
                .map(|n| (n.start_line, n.end_line, n.kind.as_str())),
            Some((2, 4, "comment")),
            "the doc comment is the innermost node on its body line: {chain:?}"
        );
        assert_eq!(
            enclosing_block_boundaries(p("a.ts"), src, &[(3, 4)]).expect("valid TypeScript"),
            vec![2],
            "the comment opener sits outside a window showing its closer"
        );
        assert_eq!(block_at(p("a.ts"), src, 2), None);
    }

    #[test]
    fn lang_lookup() {
        assert_eq!(lang_by_name("Rust"), Some(Lang::Builtin(SupportLang::Rust)));
        assert_eq!(
            lang_by_name("ts"),
            Some(Lang::Builtin(SupportLang::TypeScript))
        );
        assert_eq!(lang_by_name("RHAI"), Some(Lang::Rhai));
        assert_eq!(lang_for_path(p("a.rhai")), Some(Lang::Rhai));
        assert_eq!(language_name(p("a.rhai")).as_deref(), Some("rhai"));
        assert_eq!(parses_cleanly(p("a.rhai"), "let x = 1;\n"), Some(true));
        assert_eq!(parses_cleanly(p("a.rhai"), "let = ;\n"), Some(false));
        assert_eq!(language_name(p("x.py")).as_deref(), Some("python"));
    }
}
