//! Path-list behavior of Grep, Glob, Read, Write, AstGrep, and AstEdit, ported from omp v18.0.5
//! `test/tools/grep-path-lists.test.ts`, `ast-grep.test.ts`, and `ast-edit.test.ts`.
//! Assertions are adapted to noruma's output formats (flat relative paths instead of omp's
//! `# dir/ ## file#TAG` tree, no `details` object). omp's "search" tool is Grep, its "find"
//! tool is Glob.

use std::sync::Arc;

use serde_json::json;

use crate::edit::settings::{EditMode, EditSettings};
use crate::edit::test_support::{TestDir, call};
use crate::edit::write::snap_key;
use crate::edit::{EditEnv, hashline};
use crate::tool::Tool;
use crate::{ast, files, search};

fn replace_env() -> Arc<EditEnv> {
    EditEnv::new(
        EditSettings {
            mode: EditMode::Replace,
            model_variants: Default::default(),
            ..EditSettings::default()
        },
        None,
    )
}

/// omp `createSearchFixture`.
fn fixture() -> TestDir {
    let d = TestDir::new("search-path-lists");
    for t in ["apps", "packages", "phases", "other"] {
        d.write(&format!("{t}/grep.txt"), format!("shared-needle {t}\n"));
        d.write(
            &format!("{t}/ast.ts"),
            format!("const providerOptions = {{}};\nlegacyWrap({t}Value, {t}Arg);\n"),
        );
    }
    d.write("folder with spaces/note.txt", "space-needle\n");
    d
}

fn grep() -> Tool {
    search::grep_tool(&replace_env())
}

async fn lines(tool: &Tool, d: &TestDir, input: serde_json::Value) -> Vec<String> {
    let out = call(tool, d, input).await;
    assert!(!out.is_error, "{}", out.flatten());
    out.flatten().lines().map(str::to_owned).collect()
}

#[tokio::test]
async fn grep_accepts_a_semicolon_delimited_path_list() {
    let d = fixture();
    let got = lines(
        &grep(),
        &d,
        json!({"pattern":"shared-needle","path":"apps/; packages/; phases/"}),
    )
    .await;
    assert_eq!(
        got,
        ["apps/grep.txt", "packages/grep.txt", "phases/grep.txt"]
    );
}

#[tokio::test]
async fn grep_accepts_json_array_string_paths() {
    let d = fixture();
    let path = serde_json::to_string(&["apps/", "packages/", "phases/"]).expect("json");
    let got = lines(&grep(), &d, json!({"pattern":"shared-needle","path":path})).await;
    assert_eq!(
        got,
        ["apps/grep.txt", "packages/grep.txt", "phases/grep.txt"]
    );
}

#[tokio::test]
async fn grep_expands_delimited_path_entries() {
    let d = fixture();
    for entry in [
        "apps/grep.txt, packages/grep.txt",
        "apps/grep.txt;packages/grep.txt",
        "apps/grep.txt packages/grep.txt",
    ] {
        let got = lines(&grep(), &d, json!({"pattern":"shared-needle","path":entry})).await;
        assert_eq!(got, ["apps/grep.txt", "packages/grep.txt"], "{entry}");
    }
}

#[tokio::test]
async fn grep_keeps_surviving_entries_when_peers_are_missing() {
    let d = fixture();
    let got = lines(
        &grep(),
        &d,
        json!({"pattern":"shared-needle","path":"missing.txt, packages/grep.txt"}),
    )
    .await;
    assert_eq!(
        got,
        ["packages/grep.txt", "Skipped missing paths: missing.txt"]
    );
}

#[tokio::test]
async fn grep_records_hashline_snapshots_for_matched_files() {
    let d = fixture();
    let env = EditEnv::new(EditSettings::default(), None);
    let out = call(
        &search::grep_tool(&env),
        &d,
        json!({"pattern":"shared-needle","path":"apps/","output_mode":"content"}),
    )
    .await
    .flatten();
    let header = out.lines().next().expect("header");
    let tag = header
        .strip_prefix("[apps/grep.txt#")
        .and_then(|r| r.strip_suffix(']'))
        .unwrap_or_else(|| panic!("hashline header: {out}"));
    let snap = env
        .snapshots
        .by_hash(&snap_key(&d.path("apps/grep.txt")), tag)
        .expect("snapshot recorded under the shown tag");
    assert_eq!(snap.text, "shared-needle apps\n");
    assert_eq!(tag, hashline::format::compute_file_hash(&snap.text));
}

#[tokio::test]
async fn grep_keeps_a_single_path_that_contains_spaces() {
    let d = fixture();
    let got = lines(
        &grep(),
        &d,
        json!({"pattern":"space-needle","path":"folder with spaces/"}),
    )
    .await;
    assert_eq!(got, ["folder with spaces/note.txt"]);
}

#[tokio::test]
async fn grep_resolves_bracketed_literal_paths() {
    let d = TestDir::new("search-bracket");
    d.write("apps/[id]/page.tsx", "bracket-needle\n");
    for path in ["apps/[id]/page.tsx", "apps/[id]"] {
        let out = call(
            &grep(),
            &d,
            json!({"pattern":"bracket-needle","path":path,"output_mode":"content"}),
        )
        .await;
        assert!(
            out.flatten().contains("bracket-needle"),
            "{path}: {}",
            out.flatten()
        );
    }
}

#[tokio::test]
async fn grep_accepts_quoted_directory_paths() {
    let d = fixture();
    let got = lines(
        &grep(),
        &d,
        json!({"pattern":"shared-needle","path":"\"packages/\""}),
    )
    .await;
    assert_eq!(got, ["packages/grep.txt"]);
}

#[tokio::test]
async fn grep_formats_absolute_in_cwd_paths_relative_to_cwd() {
    let d = fixture();
    let abs = d.path("apps").to_string_lossy().into_owned();
    let out = call(
        &grep(),
        &d,
        json!({"pattern":"shared-needle","path":abs,"output_mode":"content"}),
    )
    .await
    .flatten();
    assert_eq!(out, "apps/grep.txt:1:shared-needle apps\n");
    assert!(!out.contains(&d.root.to_string_lossy().into_owned()));
}

#[tokio::test]
async fn grep_accepts_a_bare_semicolon_delimited_directory_list() {
    let d = fixture();
    let got = lines(
        &grep(),
        &d,
        json!({"pattern":"shared-needle","path":"apps; packages; phases"}),
    )
    .await;
    assert_eq!(
        got,
        ["apps/grep.txt", "packages/grep.txt", "phases/grep.txt"]
    );
}

#[tokio::test]
async fn grep_keeps_explicit_files_exact() {
    let d = TestDir::new("search-exact");
    d.write("alpha.txt", "exact-needle alpha\n");
    d.write("beta.txt", "exact-needle beta\n");
    d.write("nested/alpha.txt", "exact-needle nested alpha\n");
    d.write("nested/beta.txt", "exact-needle nested beta\n");
    let out = call(
        &grep(),
        &d,
        json!({"pattern":"exact-needle","path":"alpha.txt; beta.txt","output_mode":"content"}),
    )
    .await
    .flatten();
    assert_eq!(
        out,
        "alpha.txt:1:exact-needle alpha\nbeta.txt:1:exact-needle beta\n"
    );
}

#[tokio::test]
async fn grep_marks_match_and_context_gutters() {
    let d = TestDir::new("search-gutters");
    d.write("context.txt", "#if FLAG\nneedle\n#endif\n");
    let out = call(
        &grep(),
        &d,
        json!({"pattern":"needle","path":"context.txt","output_mode":"content","-C":1}),
    )
    .await
    .flatten();
    assert_eq!(
        out,
        "context.txt-1-#if FLAG\ncontext.txt:2:needle\ncontext.txt-3-#endif\n"
    );
}

#[tokio::test]
async fn write_reports_absolute_in_cwd_targets_relative_to_cwd() {
    let d = TestDir::new("write-abs");
    let target = d.path("written.txt");
    let out = call(
        &files::write_tool(&replace_env()),
        &d,
        json!({"file_path": target.to_string_lossy(), "content":"written\n"}),
    )
    .await
    .flatten();
    assert_eq!(out, "Created written.txt (8 bytes)");
    assert_eq!(d.read("written.txt"), "written\n");
}

#[tokio::test]
async fn read_expands_comma_delimited_paths() {
    let d = fixture();
    let out = call(
        &files::read_tool(&replace_env()),
        &d,
        json!({"file_path":"apps/grep.txt, packages/grep.txt"}),
    )
    .await
    .flatten();
    assert!(
        out.starts_with("Note: interpreted as 2 paths: apps/grep.txt, packages/grep.txt"),
        "{out}"
    );
    assert!(
        out.contains("shared-needle apps") && out.contains("shared-needle packages"),
        "{out}"
    );
}

#[tokio::test]
async fn read_treats_semicolon_lists_as_explicit_scope() {
    let d = fixture();
    d.write("decoy/apps/grep.txt; packages/grep.txt", "fuzzy-decoy\n");
    let out = call(
        &files::read_tool(&replace_env()),
        &d,
        json!({"file_path":"apps/grep.txt; packages/grep.txt"}),
    )
    .await
    .flatten();
    assert!(
        out.contains("Note: interpreted as 2 paths: apps/grep.txt, packages/grep.txt"),
        "{out}"
    );
    assert!(out.contains("shared-needle apps") && out.contains("shared-needle packages"));
    assert!(!out.contains("fuzzy-decoy"));
}

#[tokio::test]
async fn read_keeps_readable_paths_when_peers_are_missing() {
    let d = fixture();
    let out = call(
        &files::read_tool(&replace_env()),
        &d,
        json!({"file_path":"missing.txt, packages/grep.txt"}),
    )
    .await;
    assert!(!out.is_error);
    let text = out.flatten();
    assert!(
        text.contains("Note: interpreted as 2 paths: missing.txt, packages/grep.txt"),
        "{text}"
    );
    assert!(text.contains("shared-needle packages"));
    assert!(
        text.contains("[Could not read missing.txt: Path 'missing.txt' not found]"),
        "{text}"
    );
}

#[tokio::test]
async fn glob_accepts_a_semicolon_delimited_path_list() {
    let d = fixture();
    let mut got = lines(
        &search::glob_tool(),
        &d,
        json!({"pattern":"*","path":"apps/; packages/; phases/"}),
    )
    .await;
    got.sort();
    assert_eq!(
        got,
        [
            "apps/ast.ts",
            "apps/grep.txt",
            "packages/ast.ts",
            "packages/grep.txt",
            "phases/ast.ts",
            "phases/grep.txt"
        ]
    );
}

#[tokio::test]
async fn glob_keeps_surviving_entries_and_paths_with_spaces() {
    let d = fixture();
    let got = lines(
        &search::glob_tool(),
        &d,
        json!({"pattern":"grep.txt","path":"missing.txt, packages/grep.txt"}),
    )
    .await;
    assert_eq!(
        got,
        ["packages/grep.txt", "Skipped missing paths: missing.txt"]
    );
    let got = lines(
        &search::glob_tool(),
        &d,
        json!({"pattern":"*","path":"folder with spaces/"}),
    )
    .await;
    assert_eq!(got, ["folder with spaces/note.txt"]);
    let mut got = lines(
        &search::glob_tool(),
        &d,
        json!({"pattern":"*","path":"\"packages/\""}),
    )
    .await;
    got.sort();
    assert_eq!(got, ["packages/ast.ts", "packages/grep.txt"]);
}

#[tokio::test]
async fn glob_keeps_paths_outside_cwd_absolute() {
    let d = fixture();
    let outside = TestDir::new("find-outside");
    outside.write("outside.txt", "x\n");
    let got = lines(
        &search::glob_tool(),
        &d,
        json!({"pattern":"*","path": outside.root.to_string_lossy()}),
    )
    .await;
    assert_eq!(
        got,
        [outside.path("outside.txt").to_string_lossy().into_owned()]
    );
}

fn ast_grep_files(out: &str) -> Vec<&str> {
    out.lines()
        .filter_map(|l| l.split_once(':').map(|(f, _)| f))
        .filter(|f| f.ends_with(".ts"))
        .collect()
}

#[tokio::test]
async fn ast_grep_accepts_quoted_globs_and_delimited_lists() {
    let d = fixture();
    let tool = ast::ast_grep_tool();
    let out = call(
        &tool,
        &d,
        json!({"pat":"providerOptions","path":"\"packages/**/*.ts\""}),
    )
    .await
    .flatten();
    assert_eq!(ast_grep_files(&out), ["packages/ast.ts"], "{out}");
    let out = call(
        &tool,
        &d,
        json!({"pat":"providerOptions","path":"apps/**/*.ts; packages/**/*.ts; phases/**/*.ts"}),
    )
    .await
    .flatten();
    assert_eq!(
        ast_grep_files(&out),
        ["apps/ast.ts", "packages/ast.ts", "phases/ast.ts"],
        "{out}"
    );
    for entry in [
        "apps/**/*.ts, packages/**/*.ts",
        "apps/**/*.ts;packages/**/*.ts",
        "apps/**/*.ts packages/**/*.ts",
    ] {
        let out = call(&tool, &d, json!({"pat":"providerOptions","path":entry}))
            .await
            .flatten();
        assert_eq!(
            ast_grep_files(&out),
            ["apps/ast.ts", "packages/ast.ts"],
            "{entry}: {out}"
        );
    }
}

#[tokio::test]
async fn ast_edit_applies_across_an_explicit_path_array() {
    let d = fixture();
    let out = call(
        &ast::ast_edit_tool(&replace_env()),
        &d,
        json!({
            "ops":[{"pat":"legacyWrap($A, $B)","out":"modernWrap($A, $B)"}],
            "paths":["apps/**/*.ts","packages/**/*.ts","phases/**/*.ts"]
        }),
    )
    .await
    .flatten();
    assert!(out.ends_with("3 replacement(s) in 3 file(s)"), "{out}");
    for t in ["apps", "packages", "phases"] {
        assert!(
            d.read(&format!("{t}/ast.ts"))
                .contains(&format!("modernWrap({t}Value, {t}Arg)"))
        );
    }
    assert!(
        d.read("other/ast.ts")
            .contains("legacyWrap(otherValue, otherArg)")
    );
}

// From `ast-grep.test.ts` / `ast-edit.test.ts`.

#[tokio::test]
async fn ast_grep_reports_parse_errors_for_the_searched_file() {
    let d = TestDir::new("ast-grep-parse");
    d.write("broken.ts", "export function broken( { return 1; }");
    let out = call(
        &ast::ast_grep_tool(),
        &d,
        json!({"pat":"someUnlikelyCall($A)","path":"broken.ts"}),
    )
    .await
    .flatten();
    assert!(out.contains("No matches found"), "{out}");
    assert!(
        out.contains("Parse issues mean the query may be mis-scoped"),
        "{out}"
    );
    assert!(out.contains("broken.ts: parse error (syntax tree contains error nodes)"));
    assert!(!out.contains("someUnlikelyCall($A):"));
    assert_eq!(
        out.matches("parse error (syntax tree contains error nodes)")
            .count(),
        1
    );
}

#[tokio::test]
async fn ast_grep_caps_parse_errors_and_reports_the_total() {
    let d = TestDir::new("ast-grep-parse-cap");
    for i in 0..21 {
        d.write(
            &format!("broken-{i}.ts"),
            "export function broken( { return 1; }",
        );
    }
    let out = call(
        &ast::ast_grep_tool(),
        &d,
        json!({"pat":"someUnlikelyCall($A)"}),
    )
    .await
    .flatten();
    assert!(out.contains("Parse issues (20 / 21):"), "{out}");
    assert_eq!(out.lines().filter(|l| l.starts_with("- ")).count(), 20);
}

#[tokio::test]
async fn ast_tools_combine_base_path_and_glob() {
    let d = TestDir::new("ast-glob");
    d.write(
        "packages/pkg-123/src/root.ts",
        "const providerOptions = {};\nlegacyWrap(rootValue, rootArg)\n",
    );
    d.write(
        "packages/pkg-123/src/nested/child.ts",
        "const providerOptions = { nested: true };\nlegacyWrap(childValue, childArg)\n",
    );
    d.write(
        "packages/pkg-123/src/ignore.js",
        "const providerOptions = {};\nlegacyWrap(ignoreValue, ignoreArg)\n",
    );
    d.write(
        "outside.ts",
        "const providerOptions = {};\nlegacyWrap(outsideValue, outsideArg)\n",
    );
    let pattern = format!("{}/pkg-*/src/**/*.ts", d.path("packages").to_string_lossy());
    let out = call(
        &ast::ast_grep_tool(),
        &d,
        json!({"pat":"providerOptions","path":pattern}),
    )
    .await
    .flatten();
    assert_eq!(
        ast_grep_files(&out),
        [
            "packages/pkg-123/src/nested/child.ts",
            "packages/pkg-123/src/root.ts"
        ],
        "{out}"
    );
    let out = call(
        &ast::ast_edit_tool(&replace_env()),
        &d,
        json!({"ops":[{"pat":"legacyWrap($A, $B)","out":"modernWrap($A, $B)"}],"paths":[pattern]}),
    )
    .await
    .flatten();
    assert!(out.ends_with("2 replacement(s) in 2 file(s)"), "{out}");
    assert!(
        d.read("packages/pkg-123/src/root.ts")
            .contains("modernWrap(rootValue, rootArg)")
    );
    assert!(
        d.read("packages/pkg-123/src/nested/child.ts")
            .contains("modernWrap(childValue, childArg)")
    );
    assert!(
        d.read("packages/pkg-123/src/ignore.js")
            .contains("legacyWrap(ignoreValue, ignoreArg)")
    );
    assert!(
        d.read("outside.ts")
            .contains("legacyWrap(outsideValue, outsideArg)")
    );
}

#[tokio::test]
async fn ast_grep_skip_spans_globally_ordered_targets() {
    let d = TestDir::new("ast-grep-multi-skip");
    let body = ["const sharedSymbol = 1;"; 8].join("\n");
    d.write("a/a.ts", &body);
    d.write("z/z.ts", &body);
    let out = call(
        &ast::ast_grep_tool(),
        &d,
        json!({"pat":"sharedSymbol","path":"a;z","skip":8}),
    )
    .await
    .flatten();
    assert!(out.contains("z/z.ts") && !out.contains("a/a.ts"), "{out}");
    assert!(out.contains("16 matches in 2 files"), "{out}");
}

// Review regressions.

#[tokio::test]
async fn glob_filters_explicitly_named_files() {
    let d = fixture();
    let out = call(
        &search::glob_tool(),
        &d,
        json!({"pattern":"*.rs","path":"apps/grep.txt"}),
    )
    .await
    .flatten();
    assert_eq!(out, "No files found");
}

#[tokio::test]
async fn grep_records_no_seen_lines_when_output_is_cut() {
    let d = TestDir::new("grep-cut");
    let body: String = (0..200)
        .map(|i| format!("needle line {i} {}\n", "x".repeat(80)))
        .collect();
    d.write("big.txt", &body);
    let env = EditEnv::new(EditSettings::default(), None);
    let tool = search::grep_tool(&env);
    let tc = crate::tool::ToolContext {
        max_output_chars: Some(2000),
        ..d.tc()
    };
    let raw = serde_json::value::RawValue::from_string(
        json!({"pattern":"needle","output_mode":"content"}).to_string(),
    )
    .expect("json");
    let out = tool
        .call(&noruma_llm::context::Ctx::background(), &raw, Some(&tc))
        .await
        .expect("grep");
    assert!(out.flatten().len() < body.len(), "output was cut");
    assert!(env.snapshots.head(&snap_key(&d.path("big.txt"))).is_none());
}

#[tokio::test]
async fn reading_an_empty_file_gives_a_hashline_tag() {
    let d = TestDir::new("read-empty");
    d.write("e.txt", "");
    let out = call(
        &files::read_tool(&replace_env()),
        &d,
        json!({"file_path":"e.txt"}),
    )
    .await;
    assert_eq!(out.flatten(), "(file is empty)");
    let env = EditEnv::new(EditSettings::default(), None);
    let out = call(&files::read_tool(&env), &d, json!({"file_path":"e.txt"})).await;
    let tag = hashline::format::compute_file_hash("");
    assert_eq!(out.flatten(), format!("[e.txt#{tag}]\n(file is empty)"));
}

#[tokio::test]
async fn rejected_hashline_patch_leaves_snapshots_untouched() {
    let d = TestDir::new("hashline-noop");
    d.write("a.txt", "one\ntwo\n");
    let env = EditEnv::new(EditSettings::default(), None);
    let read = call(&files::read_tool(&env), &d, json!({"file_path":"a.txt"}))
        .await
        .flatten();
    let header = read.lines().next().expect("header").to_owned();
    let key = snap_key(&d.path("a.txt"));
    let before = env.snapshots.head(&key).expect("recorded by Read");
    let edit = &crate::edit::tools::edit_tools(&env)[0];
    let out = call(
        edit,
        &d,
        json!({"input": format!("{header}\nPUT 1.=1:\n+one")}),
    )
    .await;
    assert!(out.is_error, "{}", out.flatten());
    assert_eq!(env.snapshots.head(&key), Some(before));
    assert_eq!(d.read("a.txt"), "one\ntwo\n");
}
