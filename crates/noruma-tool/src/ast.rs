//! AstGrep (structural search) and AstEdit (structural rewrite) tools over ast-grep patterns.

use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use noruma_llm::context::Ctx;
use noruma_syntax::search::{Rewrite, find_all, rewrite};
use noruma_syntax::{Lang, lang_by_name, lang_for_path};
use serde::Deserialize;
use serde_json::value::RawValue;
use tokio::task;

use crate::edit::EditEnv;
use crate::edit::autorepair;
use crate::edit::normalize::Decoded;
use crate::edit::write::{PlannedWrite, commit, display_path};
use crate::error::{Result, ToolError};
use crate::helpers::capture;
use crate::input::decode;
use crate::schema::{Value, any_strings, map, prop, s};
use crate::tool::{
    Spec, Tool, ToolContext, ToolResult, allow_read_only, always, build, error_result, run_fn, text,
};
use crate::walk::{WalkOpts, parse_path_entries, parse_paths, walk_files};

const PAGE: usize = 50;
/// Parse issues listed before the rest are summarized (omp `PARSE_ERRORS_LIMIT`).
const PARSE_ERRORS_LIMIT: usize = 20;

/// `Parse issues:` (or `Parse issues (shown / total):`) followed by `- issue` lines.
fn format_parse_issues(issues: &[String]) -> String {
    if issues.is_empty() {
        return String::new();
    }
    let shown = &issues[..issues.len().min(PARSE_ERRORS_LIMIT)];
    let header = if issues.len() > shown.len() {
        format!("Parse issues ({} / {}):", shown.len(), issues.len())
    } else {
        "Parse issues:".to_owned()
    };
    let mut out = header;
    for i in shown {
        let _ = write!(out, "\n- {i}");
    }
    out
}
const MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Structural code search with ast-grep patterns.
#[must_use]
pub fn ast_grep_tool() -> Tool {
    build(Spec {
        name: "AstGrep".into(),
        description: "Structural code search with ast-grep patterns: matches syntax trees, not text. `$NAME` matches one node, `$$$ARGS` any number. Use Grep for plain text.".into(),
        prompt: "Language is inferred from each file's extension unless `lang` is set; files in unknown languages are skipped. Results are paged 50 at a time; pass `skip` for more.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("pat", prop("string", "ast-grep pattern, e.g. `fn $NAME($$$ARGS)`")),
                    (
                        "path",
                        prop("string", "`;`-separated files, directories, or globs (default working directory); `!glob` excludes."),
                    ),
                    ("lang", prop("string", "Language override, e.g. rust, typescript, python, rhai.")),
                    ("skip", prop("integer", "Matches to skip (paging).")),
                ])),
            ),
            ("required", any_strings(&["pat"])),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(|ctx, input, tc| {
            Box::pin(async move {
                let args: GrepIn = decode(input)?;
                let (ctx, tc) = (ctx.clone(), tc.cloned());
                // Parsing a tree of big files takes minutes; it must not hold a worker thread.
                match task::spawn_blocking(move || run_ast_grep(&ctx, &args, tc.as_ref())).await {
                    Ok(res) => res,
                    Err(e) => match e.try_into_panic() {
                        Ok(panic) => std::panic::resume_unwind(panic),
                        Err(e) => Err(ToolError::message(e.to_string())),
                    },
                }
            })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct GrepIn {
    pat: String,
    path: String,
    lang: String,
    skip: i64,
}

fn lang_override(name: &str) -> std::result::Result<Option<Lang>, ToolResult> {
    if name.trim().is_empty() {
        return Ok(None);
    }
    lang_by_name(name)
        .map(Some)
        .ok_or_else(|| error_result(format!("Error: unknown language {name:?}")))
}

fn read_source(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() > MAX_FILE_BYTES {
        return None;
    }
    let data = std::fs::read(path).ok()?;
    if super::files::is_binary(&data) {
        return None;
    }
    String::from_utf8(data).ok()
}

fn run_ast_grep(ctx: &Ctx, r#in: &GrepIn, tc: Option<&ToolContext>) -> Result<ToolResult> {
    if r#in.pat.trim().is_empty() {
        return Ok(error_result("Error: pat is required"));
    }
    let forced = match lang_override(&r#in.lang) {
        Ok(l) => l,
        Err(e) => return Ok(e),
    };
    let spec = parse_paths(tc, &r#in.path);
    let files = match walk_files(tc, &spec, WalkOpts::default(), &[]) {
        Ok(f) => f,
        Err(e) => return Ok(error_result(format!("Error: {e}"))),
    };
    let mut hits = Vec::new();
    let mut file_count = 0;
    // A pattern may not parse in every language present; report it only if nothing matched.
    let mut pattern_error = None;
    let mut parse_issues: Vec<String> = Vec::new();
    for f in files {
        if let Some(e) = ctx.err() {
            return Err(e.into());
        }
        let Some(lang) = forced.or_else(|| lang_for_path(&f.path)) else {
            continue;
        };
        let Some(src) = read_source(&f.path) else {
            continue;
        };
        if !noruma_syntax::parses_cleanly_lang(lang, &src) {
            parse_issues.push(format!(
                "{}: parse error (syntax tree contains error nodes)",
                display_path(tc, &f.path)
            ));
        }
        let found = match find_all(lang, &src, &r#in.pat) {
            Ok(m) => m,
            Err(e) => {
                pattern_error.get_or_insert(e);
                continue;
            }
        };
        if !found.is_empty() {
            file_count += 1;
        }
        let rel = display_path(tc, &f.path);
        hits.extend(found.into_iter().map(|m| (rel.clone(), m)));
    }
    let issues = format_parse_issues(&parse_issues);
    if hits.is_empty() {
        if let Some(e) = pattern_error {
            return Ok(error_result(format!("Error: {e}")));
        }
        let mut msg = if issues.is_empty() {
            "No matches found".to_owned()
        } else {
            format!(
                "No matches found. Parse issues mean the query may be mis-scoped; narrow `path` before concluding absence.\n{issues}"
            )
        };
        if let Some(note) = spec.missing_note() {
            msg.push('\n');
            msg.push_str(&note);
        }
        return Ok(text(msg));
    }
    hits.sort_by(|(a, x), (b, y)| {
        a.cmp(b)
            .then(x.start_line.cmp(&y.start_line))
            .then(x.start_col.cmp(&y.start_col))
    });
    let total = hits.len();
    let skip = usize::try_from(r#in.skip.max(0)).unwrap_or(0);
    let mut out = String::new();
    for (rel, m) in hits.iter().skip(skip).take(PAGE) {
        let first = m.text.lines().next().unwrap_or_default();
        let cut = crate::helpers::char_safe_len(first, 200);
        let _ = writeln!(
            out,
            "{rel}:{}:{}: {}",
            m.start_line,
            m.start_col,
            &first[..cut]
        );
    }
    let _ = write!(out, "{total} matches in {file_count} files");
    if !issues.is_empty() {
        out.push('\n');
        out.push_str(&issues);
    }
    if let Some(note) = spec.missing_note() {
        out.push('\n');
        out.push_str(&note);
    }
    if skip + PAGE < total {
        let _ = write!(out, " (use skip={} for more)", skip + PAGE);
    }
    Ok(text(capture(tc, &out)))
}

/// Structural rewrite across files with ast-grep patterns.
#[must_use]
pub fn ast_edit_tool(env: &Arc<EditEnv>) -> Tool {
    let env = Arc::clone(env);
    build(Spec {
        name: "AstEdit".into(),
        description: "Structural rewrite with ast-grep: every match of `pat` becomes `out`, with meta-variables ($NAME, $$$ARGS) carried over. All files are written atomically.".into(),
        prompt: "ops apply in order to each file. paths are files, directories, or globs; languages are inferred from extensions.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "ops",
                        Value::Object(map([
                            ("type", s("array")),
                            ("description", s("Rewrites to apply in order.")),
                            ("minItems", Value::from(1)),
                            (
                                "items",
                                Value::Object(map([
                                    ("type", s("object")),
                                    (
                                        "properties",
                                        Value::Object(map([
                                            ("pat", prop("string", "ast-grep pattern to match.")),
                                            ("out", prop("string", "Replacement template.")),
                                        ])),
                                    ),
                                    ("required", any_strings(&["pat", "out"])),
                                ])),
                            ),
                        ])),
                    ),
                    (
                        "paths",
                        Value::Object(map([
                            ("type", s("array")),
                            ("description", s("Files, directories, or globs to rewrite.")),
                            ("minItems", Value::from(1)),
                            ("items", Value::Object(map([("type", s("string"))]))),
                        ])),
                    ),
                ])),
            ),
            ("required", any_strings(&["ops", "paths"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(move |ctx, input, tc| {
            let env = Arc::clone(&env);
            Box::pin(async move { run_ast_edit(&env, ctx, input, tc).await })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct EditIn {
    ops: Vec<OpIn>,
    paths: Vec<String>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct OpIn {
    pat: String,
    out: String,
}

async fn run_ast_edit(
    env: &EditEnv,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    let r#in: EditIn = decode(input)?;
    if r#in.ops.is_empty() || r#in.paths.is_empty() {
        return Ok(error_result("Error: ops and paths are required"));
    }
    let ops: Vec<Rewrite> = r#in
        .ops
        .into_iter()
        .map(|o| Rewrite {
            pattern: o.pat,
            template: o.out,
        })
        .collect();
    let spec = parse_path_entries(tc, &r#in.paths);
    let files = match walk_files(tc, &spec, WalkOpts::default(), &[]) {
        Ok(f) => f,
        Err(e) => return Ok(error_result(format!("Error: {e}"))),
    };
    let mut writes = Vec::new();
    let mut lines = Vec::new();
    let mut total = 0;
    let mut pattern_error = None;
    for f in files {
        // Nothing is written before every file is rewritten.
        if let Some(e) = ctx.err() {
            return Err(e.into());
        }
        task::yield_now().await;
        let Some(lang) = lang_for_path(&f.path) else {
            continue;
        };
        let Some(raw) = read_source(&f.path) else {
            continue;
        };
        let d = Decoded::new(&raw);
        let (after, n) = match rewrite(lang, &d.text, &ops) {
            Ok(r) => r,
            Err(e) => {
                pattern_error.get_or_insert(e);
                continue;
            }
        };
        if n == 0 || after == d.text {
            continue;
        }
        total += n;
        lines.push(format!("{}: {n} replacement(s)", display_path(tc, &f.path)));
        writes.push(PlannedWrite {
            bom: d.bom,
            eol: d.eol,
            ..PlannedWrite::new(f.path, Some(d.text), Some(after))
        });
    }
    if total == 0 {
        return Ok(error_result(match pattern_error {
            Some(e) => format!("AstEdit: {e}"),
            None => "AstEdit: no matches for any pattern".to_owned(),
        }));
    }
    let written = match commit(env, writes) {
        Ok(w) => w,
        Err(e) => return Ok(error_result(format!("AstEdit: {e}"))),
    };
    let notes = autorepair::check(env, ctx, tc, &written).await;
    let mut out = lines.join("\n");
    let _ = write!(out, "\n{total} replacement(s) in {} file(s)", written.len());
    for n in notes {
        out.push('\n');
        out.push_str(&n);
    }
    Ok(text(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::settings::EditSettings;
    use crate::edit::test_support::{TestDir, call};

    #[tokio::test]
    async fn grep_and_edit_typescript() {
        let d = TestDir::new("ast");
        d.write("src/a.ts", "console.log(a);\nfoo();\nconsole.log(b + 1);\n");
        d.write("src/b.md", "console.log(x)\n");
        let grep = ast_grep_tool();
        let out = call(&grep, &d, serde_json::json!({"pat":"console.log($A)"})).await;
        assert_eq!(
            out.flatten(),
            "src/a.ts:1:1: console.log(a)\nsrc/a.ts:3:1: console.log(b + 1)\n2 matches in 1 files"
        );
        let env = EditEnv::new(EditSettings::default(), None);
        let edit = ast_edit_tool(&env);
        let out = call(
            &edit,
            &d,
            serde_json::json!({"ops":[{"pat":"console.log($A)","out":"logger.info($A)"}],"paths":["src"]}),
        )
        .await;
        assert_eq!(
            out.flatten(),
            "src/a.ts: 2 replacement(s)\n2 replacement(s) in 1 file(s)"
        );
        assert_eq!(
            d.read("src/a.ts"),
            "logger.info(a);\nfoo();\nlogger.info(b + 1);\n"
        );
        let out = call(
            &edit,
            &d,
            serde_json::json!({"ops":[{"pat":"console.log($A)","out":"x"}],"paths":["src/a.ts"]}),
        )
        .await;
        assert!(out.is_error);
        assert_eq!(out.flatten(), "AstEdit: no matches for any pattern");
    }

    #[tokio::test]
    async fn search_leaves_the_worker_free_and_stops_when_canceled() {
        let d = TestDir::new("ast-cancel");
        d.write("a.ts", "foo(1);\n");
        let tc = d.tc();
        let input = RawValue::from_string(r#"{"pat":"foo($A)"}"#.to_owned()).expect("JSON");
        let grep = ast_grep_tool();
        let ctx = Ctx::background();
        let mut call = grep.call(&ctx, &input, Some(&tc));
        assert!(
            futures::poll!(&mut call).is_pending(),
            "the search ran on the async worker"
        );
        assert!(call.await.expect("a result").flatten().contains("foo(1)"));

        let (ctx, cancel) = Ctx::background().with_cancel();
        cancel.cancel();
        let err = grep.call(&ctx, &input, Some(&tc)).await;
        assert!(err.expect_err("canceled").is_canceled());

        let edit = ast_edit_tool(&EditEnv::new(EditSettings::default(), None));
        let input = RawValue::from_string(
            r#"{"ops":[{"pat":"foo($A)","out":"bar($A)"}],"paths":["a.ts"]}"#.to_owned(),
        )
        .expect("JSON");
        let res = edit.call(&ctx, &input, Some(&tc)).await;
        assert!(res.expect_err("canceled").is_canceled());
        assert_eq!(d.read("a.ts"), "foo(1);\n");
    }

    #[tokio::test]
    async fn grep_infers_rhai() {
        let d = TestDir::new("ast-rhai");
        d.write("s.rhai", "let y = x + 1;\n");
        let grep = ast_grep_tool();
        let out = call(&grep, &d, serde_json::json!({"pat":"let $A = $B"})).await;
        assert_eq!(
            out.flatten(),
            "s.rhai:1:1: let y = x + 1\n1 matches in 1 files"
        );
    }
}
