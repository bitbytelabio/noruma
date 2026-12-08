//! TypeScript type stripping for the embedded JS kernel (oxc).

use std::path::Path;

use oxc_allocator::Allocator;
use oxc_codegen::Codegen;
use oxc_parser::Parser;
use oxc_semantic::SemanticBuilder;
use oxc_span::SourceType;
use oxc_transformer::{TransformOptions, Transformer, TypeScriptOptions};

/// Strips TypeScript syntax from one cell, returning plain JavaScript. Any parse or transform
/// diagnostic returns `code` unchanged so QuickJS reports the authentic error.
pub(crate) fn strip_types(code: &str) -> String {
    let alloc = Allocator::default();
    let parsed = Parser::new(&alloc, code, SourceType::ts().with_module(true)).parse();
    if !parsed.diagnostics.is_empty() {
        return code.to_owned();
    }
    let mut program = parsed.program;
    let scoping = SemanticBuilder::new()
        .build(&program)
        .semantic
        .into_scoping();
    let options = TransformOptions {
        // An import used only by a later cell must survive.
        typescript: TypeScriptOptions {
            only_remove_type_imports: true,
            ..TypeScriptOptions::default()
        },
        ..TransformOptions::default()
    };
    let ret = Transformer::new(&alloc, Path::new("cell.ts"), &options)
        .build_with_scoping(scoping, &mut program);
    if !ret.diagnostics.is_empty() {
        return code.to_owned();
    }
    Codegen::new().build(&program).code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_annotations_keeps_value_imports_and_await() {
        let out = strip_types(
            "import { a } from './m.js';\nconst add = (p: number, q: number): number => p + q;\nawait add(1, 2)",
        );
        assert!(out.contains("import { a } from"), "{out}");
        assert!(!out.contains(": number"), "{out}");
        assert!(out.contains("await add(1, 2)"), "{out}");
        assert_eq!(strip_types("const x = ;"), "const x = ;");
    }
}
