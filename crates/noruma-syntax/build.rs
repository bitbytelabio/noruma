fn main() {
    let dir = std::path::Path::new("grammars/rhai");
    let parser = dir.join("parser.c");
    let scanner = dir.join("scanner.c");

    cc::Build::new()
        .include(dir)
        .file(&parser)
        .file(&scanner)
        .warnings(false)
        .compile("tree-sitter-rhai");

    println!("cargo:rerun-if-changed={}", parser.display());
    println!("cargo:rerun-if-changed={}", scanner.display());
}
