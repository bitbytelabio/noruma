//! Vendored `NotAShelf/tree-sitter-rhai` grammar (MIT, ABI 15).

use tree_sitter_language::LanguageFn;

#[expect(
    unsafe_code,
    reason = "FFI entry point exported by the vendored tree-sitter-rhai C grammar"
)]
unsafe extern "C" {
    fn tree_sitter_rhai() -> *const ();
}

#[expect(
    unsafe_code,
    reason = "tree_sitter_rhai returns a valid static TSLanguage pointer for ABI 15"
)]
// SAFETY: `tree_sitter_rhai` is compiled from `grammars/rhai/` by `build.rs` and
// returns a valid `'static` TSLanguage pointer compatible with tree-sitter-language.
pub(crate) const LANGUAGE: LanguageFn = unsafe { LanguageFn::from_raw(tree_sitter_rhai) };
