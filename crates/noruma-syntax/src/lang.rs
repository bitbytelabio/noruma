//! Languages for structural search: ast-grep's built-ins plus extra grammars.

use std::borrow::Cow;
use std::fmt;
use std::num::NonZero;
use std::path::Path;

use ast_grep_core::matcher::{Pattern, PatternBuilder, PatternError};
use ast_grep_core::tree_sitter::{LanguageExt, StrDoc, TSLanguage, TSRange};
use ast_grep_core::{Language, Node};
use ast_grep_language::SupportLang;

/// A language noruma can parse: an ast-grep built-in or an extra grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lang {
    Builtin(SupportLang),
    Rhai,
}

impl From<SupportLang> for Lang {
    fn from(l: SupportLang) -> Self {
        Self::Builtin(l)
    }
}

/// Rhai identifiers cannot contain `$`; `µ` stands in for it inside patterns.
const RHAI_EXPANDO: char = 'µ';

/// Copy of ast-grep-language's `common::pre_process_pattern` (`pub(super)` upstream):
/// `$` before `A..=Z`/`_`, and `$$$`, become `expando`.
fn pre_process_pattern(expando: char, query: &str) -> Cow<'_, str> {
    let mut ret = Vec::with_capacity(query.len());
    let mut dollar_count = 0;
    for c in query.chars() {
        if c == '$' {
            dollar_count += 1;
            continue;
        }
        let need_replace = matches!(c, 'A'..='Z' | '_') // $A or $$A or $$$A
            || dollar_count == 3; // anonymous multiple
        let sigil = if need_replace { expando } else { '$' };
        ret.extend(std::iter::repeat_n(sigil, dollar_count));
        dollar_count = 0;
        ret.push(c);
    }
    // trailing anonymous multiple
    let sigil = if dollar_count == 3 { expando } else { '$' };
    ret.extend(std::iter::repeat_n(sigil, dollar_count));
    Cow::Owned(ret.into_iter().collect())
}

impl Language for Lang {
    fn pre_process_pattern<'q>(&self, query: &'q str) -> Cow<'q, str> {
        match self {
            Self::Builtin(l) => l.pre_process_pattern(query),
            Self::Rhai => pre_process_pattern(RHAI_EXPANDO, query),
        }
    }

    fn meta_var_char(&self) -> char {
        match self {
            Self::Builtin(l) => l.meta_var_char(),
            Self::Rhai => '$',
        }
    }

    fn expando_char(&self) -> char {
        match self {
            Self::Builtin(l) => l.expando_char(),
            Self::Rhai => RHAI_EXPANDO,
        }
    }

    fn from_path<P: AsRef<Path>>(path: P) -> Option<Self> {
        let path = path.as_ref();
        if path.extension().is_some_and(|e| e == "rhai") {
            return Some(Self::Rhai);
        }
        SupportLang::from_path(path).map(Self::Builtin)
    }

    fn kind_to_id(&self, kind: &str) -> u16 {
        self.get_ts_language().id_for_node_kind(kind, true)
    }

    fn field_to_id(&self, field: &str) -> Option<u16> {
        self.get_ts_language()
            .field_id_for_name(field)
            .map(NonZero::get)
    }

    fn build_pattern(&self, builder: &PatternBuilder) -> Result<Pattern, PatternError> {
        builder.build(|src| StrDoc::try_new(src, *self))
    }
}

impl LanguageExt for Lang {
    fn get_ts_language(&self) -> TSLanguage {
        match self {
            Self::Builtin(l) => l.get_ts_language(),
            Self::Rhai => tree_sitter_rhai::LANGUAGE.into(),
        }
    }

    fn injectable_languages(&self) -> Option<&'static [&'static str]> {
        match self {
            Self::Builtin(l) => l.injectable_languages(),
            Self::Rhai => None,
        }
    }

    fn extract_injections<L: LanguageExt>(
        &self,
        root: Node<StrDoc<L>>,
    ) -> Vec<(String, Vec<TSRange>)> {
        match self {
            Self::Builtin(l) => l.extract_injections(root),
            Self::Rhai => Vec::new(),
        }
    }
}

impl std::str::FromStr for Lang {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, ()> {
        let s = s.trim();
        if s.eq_ignore_ascii_case("rhai") {
            return Ok(Self::Rhai);
        }
        s.parse::<SupportLang>().map(Self::Builtin).map_err(|_| ())
    }
}

impl fmt::Display for Lang {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Builtin(l) => f.write_str(&l.to_string().to_ascii_lowercase()),
            Self::Rhai => f.write_str("rhai"),
        }
    }
}
