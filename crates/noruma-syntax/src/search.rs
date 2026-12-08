//! ast-grep structural search and rewrite over one source text.

use std::path::PathBuf;

use ast_grep_core::Pattern;
use ast_grep_core::tree_sitter::LanguageExt as _;

use crate::{Lang, SyntaxError};

/// One pattern match. `path` is empty here; callers fill it in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AstMatch {
    pub path: PathBuf,
    pub start_line: usize,
    /// 1-indexed character column.
    pub start_col: usize,
    pub end_line: usize,
    pub end_col: usize,
    pub text: String,
}

fn compile(lang: Lang, pattern: &str) -> Result<Pattern, SyntaxError> {
    Pattern::try_new(pattern, lang).map_err(|e| SyntaxError::InvalidPattern {
        pattern: pattern.to_owned(),
        message: e.to_string(),
    })
}

/// Every match of `pattern` in `src`, in document order.
pub fn find_all(lang: Lang, src: &str, pattern: &str) -> Result<Vec<AstMatch>, SyntaxError> {
    let pat = compile(lang, pattern)?;
    let root = lang.ast_grep(src);
    Ok(root
        .root()
        .find_all(&pat)
        .map(|m| {
            let n = m.get_node();
            let (s, e) = (n.start_pos(), n.end_pos());
            AstMatch {
                path: PathBuf::new(),
                start_line: s.line() + 1,
                start_col: s.column(n) + 1,
                end_line: e.line() + 1,
                end_col: e.column(n) + 1,
                text: n.text().into_owned(),
            }
        })
        .collect())
}

/// A structural rewrite: matches of `pattern` become `template` (meta-variables carried over).
#[derive(Clone, Debug)]
pub struct Rewrite {
    pub pattern: String,
    pub template: String,
}

/// Applies `ops` in order; returns the new text and the replacement count.
pub fn rewrite(
    lang: SupportLang,
    src: &str,
    ops: &[Rewrite],
) -> Result<(String, usize), SyntaxError> {
    let mut text = src.to_owned();
    let mut total = 0;
    for op in ops {
        let pat = compile(lang, &op.pattern)?;
        let root = lang.ast_grep(&text);
        let mut edits = root.root().replace_all(&pat, op.template.as_str());
        if edits.is_empty() {
            continue;
        }
        total += edits.len();
        edits.sort_by_key(|e| std::cmp::Reverse(e.position));
        let mut bytes = text.into_bytes();
        for e in edits {
            bytes.splice(e.position..e.position + e.deleted_length, e.inserted_text);
        }
        text = String::from_utf8(bytes)?;
    }
    Ok((text, total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SupportLang;

    #[test]
    fn rewrite_console_log() {
        let src = "console.log(a);\nfoo();\nconsole.log(b + 1);\n";
        let (out, n) = rewrite(
            SupportLang::TypeScript.into(),
            src,
            &[Rewrite {
                pattern: "console.log($A)".into(),
                template: "logger.info($A)".into(),
            }],
        )
        .expect("valid pattern");
        assert_eq!(n, 2);
        assert_eq!(out, "logger.info(a);\nfoo();\nlogger.info(b + 1);\n");
    }

    #[test]
    fn find_all_positions() {
        let src = "fn a() {}\nfn b(x: u8) {}\n";
        let m = find_all(SupportLang::Rust.into(), src, "fn $N($$$A) {}").expect("valid pattern");
        assert_eq!(m.len(), 2);
        assert_eq!((m[1].start_line, m[1].start_col), (2, 1));
        assert_eq!(m[1].text, "fn b(x: u8) {}");
    }

    #[test]
    fn rhai_find_let() {
        let src = "fn foo(x) { let y = x + 1; y }\n";
        // The grammar keeps `;` outside `variable_declaration`.
        let m = find_all(Lang::Rhai, src, "let $A = $B").expect("valid pattern");
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].text, "let y = x + 1");
    }

    #[test]
    fn rhai_rewrite_call() {
        let (out, n) = rewrite(
            Lang::Rhai,
            "print(1);\nprint(\"a\");\n",
            &[Rewrite {
                pattern: "print($A)".into(),
                template: "debug($A)".into(),
            }],
        )
        .expect("valid pattern");
        assert_eq!(n, 2);
        assert_eq!(out, "debug(1);\ndebug(\"a\");\n");
    }
}
