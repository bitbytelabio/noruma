//! `old_string` → `new_string` replacement engine with a whitespace-tolerant fallback, and the
//! Edit / MultiEdit tool bodies built on it.

use std::path::Path;

use noruma_llm::context::Ctx;
use serde::Deserialize;
use serde_json::value::RawValue;

use super::autorepair;
use super::env::EditEnv;
use super::fuzzy::{Level, find_line_windows};
use super::normalize::{Decoded, to_lf};
use super::settings::EditSettings;
use super::write::{PlannedWrite, commit, read_for_edit};
use crate::error::Result;
use crate::helpers::resolve_path;
use crate::input::decode;
use crate::sys;
use crate::tool::{ToolContext, ToolResult};

/// A successful replacement.
#[derive(Clone, Debug, PartialEq)]
pub struct Replaced {
    pub text: String,
    pub count: usize,
    /// Set when the match needed a looser comparison than exact.
    pub level: Option<Level>,
}

/// Why a replacement failed.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ReplaceError {
    /// No match; `closest` is a numbered excerpt of the most similar region, when one exists.
    #[error("old_string not found{}", self.closest_suffix())]
    NotFound { closest: Option<String> },
    /// Several exact matches without `replace_all`.
    #[error("old_string is not unique ({0} matches); add context or set replace_all")]
    NotUnique(usize),
    /// Several whitespace-normalized matches without `replace_all`.
    #[error(
        "old_string matches {0} places after whitespace normalization; add context or set replace_all"
    )]
    FuzzyAmbiguous(usize),
}

impl ReplaceError {
    fn closest_suffix(&self) -> String {
        match self {
            ReplaceError::NotFound { closest: Some(c) } => format!("\n{c}"),
            _ => String::new(),
        }
    }
}

/// Splits text into lines, dropping one trailing empty piece left by a final newline.
fn body_lines(s: &str) -> Vec<&str> {
    let mut v: Vec<&str> = s.split('\n').collect();
    if v.len() > 1 && v.last() == Some(&"") {
        v.pop();
    }
    v
}

fn leading_ws(s: &str) -> &str {
    &s[..s.len() - s.trim_start().len()]
}

fn indent_style(lines: &[&str]) -> (Option<char>, bool) {
    let mut kind: Option<char> = None;
    for &line in lines {
        if line.trim().is_empty() {
            continue;
        }
        for c in leading_ws(line).chars() {
            if c != ' ' && c != '\t' {
                continue;
            }
            match kind {
                None => kind = Some(c),
                Some(k) if k != c => return (None, true),
                Some(_) => {}
            }
        }
    }
    (kind, false)
}

/// Adjusts `new_lines` by the uniform leading-whitespace delta between `needle` and `actual`
/// (mirroring omp's `computeUniformIndentDelta` + `applyIndentDelta`). Non-uniform deltas,
/// mixed tabs/spaces, or indentation-only rewrites leave `new_lines` untouched.
fn reindent(needle: &[&str], actual: &[&str], new_lines: &[&str]) -> Vec<String> {
    let unchanged = || new_lines.iter().copied().map(str::to_owned).collect();
    if needle == actual {
        return unchanged();
    }
    let indent_only = needle.len() == new_lines.len()
        && needle
            .iter()
            .zip(new_lines)
            .all(|(o, n)| o.trim() == n.trim());
    if indent_only {
        return unchanged();
    }
    let (old_char, old_mixed) = indent_style(needle);
    let (act_char, act_mixed) = indent_style(actual);
    let (new_char, new_mixed) = indent_style(new_lines);
    if old_mixed || act_mixed || new_mixed {
        return unchanged();
    }
    if old_char.is_some() && act_char.is_some() && old_char != act_char {
        return unchanged();
    }
    if new_char.is_some() && act_char.is_some() && new_char != act_char {
        return unchanged();
    }
    let mut delta: Option<isize> = None;
    for (o, a) in needle.iter().zip(actual) {
        if o.trim().is_empty() || a.trim().is_empty() {
            continue;
        }
        let d = leading_ws(a).chars().count() as isize - leading_ws(o).chars().count() as isize;
        match delta {
            None => delta = Some(d),
            Some(prev) if prev != d => return unchanged(),
            Some(_) => {}
        }
    }
    let Some(delta) = delta.filter(|&d| d != 0) else {
        return unchanged();
    };
    let indent_char = act_char.or(old_char).unwrap_or(' ');
    new_lines
        .iter()
        .map(|&l| {
            if l.trim().is_empty() {
                return l.to_owned();
            }
            if delta > 0 {
                let prefix: String = std::iter::repeat_n(indent_char, delta as usize).collect();
                format!("{prefix}{l}")
            } else {
                let remove = (-delta as usize).min(leading_ws(l).chars().count());
                let byte_off = l.char_indices().nth(remove).map_or(l.len(), |(idx, _)| idx);
                l[byte_off..].to_owned()
            }
        })
        .collect()
}

/// Replaces `old` with `new` in LF `content`. Exact matching comes first; with
/// `settings.fuzzy_match`, a miss falls back to line windows compared ever more loosely.
pub fn replace_text(
    content: &str,
    old: &str,
    new: &str,
    replace_all: bool,
    settings: &EditSettings,
) -> std::result::Result<Replaced, ReplaceError> {
    let old = to_lf(old);
    let new = to_lf(new);
    let count = content.matches(old.as_ref()).count();
    if count > 1 && !replace_all {
        return Err(ReplaceError::NotUnique(count));
    }
    if count > 0 {
        let text = if replace_all {
            content.replace(old.as_ref(), &new)
        } else {
            content.replacen(old.as_ref(), &new, 1)
        };
        return Ok(Replaced {
            text,
            count,
            level: None,
        });
    }
    let trailing_nl = content.ends_with('\n');
    let hay = body_lines(content);
    let needle = body_lines(&old);
    let found = find_line_windows(&hay, &needle, 0, settings.fuzzy_match, settings.threshold());
    let (level, windows) = match found {
        Ok(hit) if settings.fuzzy_match => hit,
        Ok(_) => return Err(ReplaceError::NotFound { closest: None }),
        Err(miss) => {
            let closest = miss.best_start.filter(|_| miss.best_ratio > 0.0).map(|s| {
                let end = (s + needle.len()).min(hay.len());
                let lines: String = (s..end)
                    .map(|i| format!("{:>6}\t{}\n", i + 1, hay[i]))
                    .collect();
                format!(
                    "Closest region (lines {}-{end}, similarity {:.2}):\n{}",
                    s + 1,
                    miss.best_ratio,
                    lines.trim_end_matches('\n')
                )
            });
            return Err(ReplaceError::NotFound { closest });
        }
    };
    // Overlapping windows can't all be replaced; keep the first of each overlap.
    let mut picked: Vec<usize> = Vec::new();
    for w in windows {
        if picked.last().is_none_or(|&p| w >= p + needle.len()) {
            picked.push(w);
        }
    }
    if picked.len() > 1 && !replace_all {
        return Err(ReplaceError::FuzzyAmbiguous(picked.len()));
    }
    let new_lines = body_lines(&new);
    let new_lines: Vec<&str> = if new.is_empty() {
        Vec::new()
    } else {
        new_lines
    };
    let mut out: Vec<String> = hay.iter().copied().map(str::to_owned).collect();
    for &s in picked.iter().rev() {
        let repl = reindent(&needle, &hay[s..s + needle.len()], &new_lines);
        out.splice(s..s + needle.len(), repl);
    }
    let mut joined = out.join("\n");
    if trailing_nl && !joined.is_empty() {
        joined.push('\n');
    }
    Ok(Replaced {
        text: joined,
        count: picked.len(),
        level: Some(level),
    })
}

fn summary(path: &str, count: usize, level: Option<Level>) -> String {
    match level.and_then(Level::label) {
        Some(l) => format!("Edited {path} ({count} replacement(s); fuzzy match: {l})"),
        None => format!("Edited {path} ({count} replacement(s))"),
    }
}

enum Loaded {
    Missing,
    File(Decoded),
}

fn load(path: &Path, shown: &str) -> std::result::Result<Loaded, ToolResult> {
    match read_for_edit(path) {
        Ok(raw) => Ok(Loaded::File(Decoded::new(&String::from_utf8_lossy(&raw)))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Loaded::Missing),
        Err(e) => Err(ToolResult::error(format!(
            "Error reading {shown}: {}",
            sys::path_error("read", path, &e)
        ))),
    }
}

fn planned(path: &Path, file: &Decoded, after: String) -> PlannedWrite {
    PlannedWrite {
        bom: file.bom,
        eol: file.eol,
        ..PlannedWrite::new(path.to_path_buf(), Some(file.text.clone()), Some(after))
    }
}

async fn finish(
    env: &EditEnv,
    ctx: &Ctx,
    tc: Option<&ToolContext>,
    shown: &str,
    w: PlannedWrite,
    msg: String,
) -> ToolResult {
    let written = match commit(env, vec![w]) {
        Ok(w) => w,
        Err(e) => return ToolResult::error(format!("Error writing {shown}: {e}")),
    };
    let notes = autorepair::check(env, ctx, tc, &written).await;
    let mut out = msg;
    for n in notes {
        out.push('\n');
        out.push_str(&n);
    }
    ToolResult::text(out)
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct EditIn {
    file_path: String,
    old_string: String,
    new_string: String,
    replace_all: bool,
}

/// Runs the replace-mode Edit tool.
pub async fn run_edit(
    env: &EditEnv,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    let r#in: EditIn = decode(input)?;
    if r#in.old_string == r#in.new_string {
        return Ok(ToolResult::error(
            "Error: old_string and new_string are identical",
        ));
    }
    let path = resolve_path(tc, &r#in.file_path);
    let shown = r#in.file_path.as_str();
    let file = match load(&path, shown) {
        Ok(f) => f,
        Err(e) => return Ok(e),
    };
    if r#in.old_string.is_empty() {
        let (w, verb) = match file {
            Loaded::Missing => (
                PlannedWrite::new(path, None, Some(to_lf(&r#in.new_string).into_owned())),
                "Created",
            ),
            Loaded::File(f) if f.text.is_empty() => (
                planned(&path, &f, to_lf(&r#in.new_string).into_owned()),
                "Edited",
            ),
            Loaded::File(_) => {
                return Ok(ToolResult::error(format!(
                    "Error: old_string is empty but {shown} already has content"
                )));
            }
        };
        let msg = format!("{verb} {shown}");
        return Ok(finish(env, ctx, tc, shown, w, msg).await);
    }
    let Loaded::File(file) = file else {
        return Ok(ToolResult::error(format!(
            "Error reading {shown}: {}",
            sys::path_error_text("read", &path, "no such file or directory")
        )));
    };
    match replace_text(
        &file.text,
        &r#in.old_string,
        &r#in.new_string,
        r#in.replace_all,
        env.settings(),
    ) {
        Ok(r) => {
            let msg = summary(shown, r.count, r.level);
            Ok(finish(env, ctx, tc, shown, planned(&path, &file, r.text), msg).await)
        }
        Err(e) => Ok(ToolResult::error(match &e {
            ReplaceError::NotFound { .. } => {
                format!(
                    "Error: old_string not found in {shown}{}",
                    e.closest_suffix()
                )
            }
            ReplaceError::NotUnique(n) => format!(
                "Error: old_string is not unique in {shown} ({n} matches); add context or set replace_all"
            ),
            ReplaceError::FuzzyAmbiguous(n) => format!(
                "Error: old_string matches {n} places in {shown} after whitespace normalization; add context or set replace_all"
            ),
        })),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct MultiEditIn {
    file_path: String,
    edits: Vec<OneEdit>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct OneEdit {
    old_string: String,
    new_string: String,
    replace_all: bool,
}

/// Runs the MultiEdit tool: every edit applies in memory, then one write.
pub async fn run_multi_edit(
    env: &EditEnv,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    let r#in: MultiEditIn = decode(input)?;
    if r#in.edits.is_empty() {
        return Ok(ToolResult::error("Error: no edits provided"));
    }
    let path = resolve_path(tc, &r#in.file_path);
    let shown = r#in.file_path.as_str();
    let file = match load(&path, shown) {
        Ok(Loaded::File(f)) => f,
        Ok(Loaded::Missing) => {
            return Ok(ToolResult::error(format!(
                "Error reading {shown}: {}",
                sys::path_error_text("read", &path, "no such file or directory")
            )));
        }
        Err(e) => return Ok(e),
    };
    let mut content = file.text.clone();
    let mut total = 0;
    for (i, e) in r#in.edits.iter().enumerate() {
        let n = i + 1;
        if e.old_string.is_empty() {
            return Ok(ToolResult::error(format!(
                "Error in edit {n}: old_string must not be empty"
            )));
        }
        if e.old_string == e.new_string {
            return Ok(ToolResult::error(format!(
                "Error in edit {n}: old_string and new_string are identical"
            )));
        }
        match replace_text(
            &content,
            &e.old_string,
            &e.new_string,
            e.replace_all,
            env.settings(),
        ) {
            Ok(r) => {
                content = r.text;
                total += r.count;
            }
            Err(err) => {
                return Ok(ToolResult::error(format!("Error in edit {n}: {err}")));
            }
        }
    }
    let msg = format!(
        "Applied {} edits to {shown} ({total} replacement(s))",
        r#in.edits.len()
    );
    Ok(finish(env, ctx, tc, shown, planned(&path, &file, content), msg).await)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::settings::EditSettings;
    use crate::edit::test_support::{TestDir, call};

    fn settings() -> EditSettings {
        EditSettings::default()
    }

    #[test]
    fn exact_and_uniqueness() {
        let s = settings();
        let r = replace_text("a b a", "b", "c", false, &s).expect("unique");
        assert_eq!((r.text.as_str(), r.count, r.level), ("a c a", 1, None));
        assert_eq!(
            replace_text("a b a", "a", "z", false, &s),
            Err(ReplaceError::NotUnique(2))
        );
        let r = replace_text("a b a", "a", "z", true, &s).expect("all");
        assert_eq!((r.text.as_str(), r.count), ("z b z", 2));
    }

    #[test]
    fn fuzzy_whitespace_and_typography() {
        let s = settings();
        let file = "fn f() {\n    let s = \u{201C}hi\u{201D};\u{00A0}\n}\n";
        let r = replace_text(file, "let s = \"hi\";", "let s = \"bye\";", false, &s)
            .expect("normalized match");
        assert_eq!(r.text, "fn f() {\n    let s = \"bye\";\n}\n");
        assert_eq!(r.level, Some(Level::Normalized));
    }

    #[test]
    fn fuzzy_reindents_new_text() {
        let s = settings();
        let file = "class A:\n        def f(self):\n            return 1\n";
        let r = replace_text(
            file,
            "    def f(self):\n        return 1",
            "    def f(self):\n        return 2",
            false,
            &s,
        )
        .expect("trim match");
        assert_eq!(
            r.text,
            "class A:\n        def f(self):\n            return 2\n"
        );
    }

    #[test]
    fn fuzzy_ambiguous_window() {
        let s = settings();
        let file = "  x = 1\ny\n    x = 1\n";
        assert_eq!(
            replace_text(file, "x = 1", "x = 2", false, &s),
            Err(ReplaceError::NotUnique(2)),
            "exact substring matches are counted first"
        );
        assert_eq!(
            replace_text(file, " x = 1 ", "x = 2", false, &s),
            Err(ReplaceError::FuzzyAmbiguous(2))
        );
    }

    #[tokio::test]
    async fn edit_tool_preserves_crlf_and_reports_fuzzy() {
        let d = TestDir::new("replace-crlf");
        d.write("a.txt", "one\r\n  two  \r\nthree\r\n");
        let env = EditEnv::new(settings(), None);
        let tools = crate::edit::tools::replace_tools(&env);
        let out = call(
            &tools[0],
            &d,
            serde_json::json!({"file_path":"a.txt","old_string":"two\nthree","new_string":"2\n3"}),
        )
        .await;
        assert!(!out.is_error, "{}", out.flatten());
        assert_eq!(
            out.flatten(),
            "Edited a.txt (1 replacement(s); fuzzy match: trim)"
        );
        // Non-uniform indent delta across lines (`  two  ` vs `three`) preserves new_string's
        // indentation rather than blindly indenting `three`.
        assert_eq!(d.read("a.txt"), "one\r\n2\r\n3\r\n");
        let out = call(
            &tools[0],
            &d,
            serde_json::json!({"file_path":"a.txt","old_string":"nothing like it","new_string":"x"}),
        )
        .await;
        assert!(out.is_error);
        assert!(
            out.flatten()
                .starts_with("Error: old_string not found in a.txt")
        );
    }

    #[tokio::test]
    async fn edit_tool_create_and_identical() {
        let d = TestDir::new("replace-create");
        let env = EditEnv::new(settings(), None);
        let tools = crate::edit::tools::replace_tools(&env);
        let out = call(
            &tools[0],
            &d,
            serde_json::json!({"file_path":"n/new.txt","old_string":"","new_string":"hi\n"}),
        )
        .await;
        assert_eq!(out.flatten(), "Created n/new.txt");
        assert_eq!(d.read("n/new.txt"), "hi\n");
        let out = call(
            &tools[0],
            &d,
            serde_json::json!({"file_path":"n/new.txt","old_string":"","new_string":"x"}),
        )
        .await;
        assert_eq!(
            out.flatten(),
            "Error: old_string is empty but n/new.txt already has content"
        );
        let out = call(
            &tools[0],
            &d,
            serde_json::json!({"file_path":"n/new.txt","old_string":"a","new_string":"a"}),
        )
        .await;
        assert_eq!(
            out.flatten(),
            "Error: old_string and new_string are identical"
        );
    }

    #[tokio::test]
    async fn multi_edit_is_atomic() {
        let d = TestDir::new("replace-multi");
        d.write("m.txt", "alpha\nbeta\n");
        let env = EditEnv::new(settings(), None);
        let tools = crate::edit::tools::replace_tools(&env);
        let out = call(
            &tools[1],
            &d,
            serde_json::json!({"file_path":"m.txt","edits":[
                {"old_string":"alpha","new_string":"ALPHA"},
                {"old_string":"gamma","new_string":"x"}
            ]}),
        )
        .await;
        assert!(out.is_error);
        assert!(
            out.flatten()
                .starts_with("Error in edit 2: old_string not found")
        );
        assert_eq!(d.read("m.txt"), "alpha\nbeta\n");
        let out = call(
            &tools[1],
            &d,
            serde_json::json!({"file_path":"m.txt","edits":[
                {"old_string":"alpha","new_string":"ALPHA"},
                {"old_string":"ALPHA\nbeta","new_string":"done"}
            ]}),
        )
        .await;
        assert_eq!(out.flatten(), "Applied 2 edits to m.txt (2 replacement(s))");
        assert_eq!(d.read("m.txt"), "done\n");
    }

    async fn edit(d: &TestDir, path: &str, old: &str, new: &str) -> ToolResult {
        let env = EditEnv::new(settings(), None);
        call(
            &crate::edit::tools::replace_tools(&env)[0],
            d,
            serde_json::json!({"file_path":path,"old_string":old,"new_string":new}),
        )
        .await
    }

    /// A raw HTTP request: CRLF headers, LF body, a lone CR as payload.
    #[tokio::test]
    async fn untouched_lines_keep_their_line_endings() {
        let d = TestDir::new("replace-mixed-eol");
        d.write(
            "req.txt",
            "POST / HTTP/1.1\r\nHost: a\r\n\r\nx=1\ny=2\rz=3\n",
        );
        let out = edit(&d, "req.txt", "Host: a", "Host: b\nX: 1").await;
        assert!(!out.is_error, "{}", out.flatten());
        assert_eq!(
            d.read("req.txt"),
            "POST / HTTP/1.1\r\nHost: b\r\nX: 1\r\n\r\nx=1\ny=2\rz=3\n"
        );
    }

    #[tokio::test]
    async fn bytes_that_are_not_utf8_survive_an_edit() {
        let d = TestDir::new("replace-latin1");
        d.write("a.c", b"// caf\xe9\nint x = 1;\n\xff\xfe tail");
        let out = edit(&d, "a.c", "int x = 1;", "int x = 2;").await;
        assert!(!out.is_error, "{}", out.flatten());
        assert_eq!(
            std::fs::read(d.path("a.c")).unwrap(),
            b"// caf\xe9\nint x = 2;\n\xff\xfe tail"
        );
        let out = edit(&d, "a.c", "// caf", "// the caf").await;
        assert!(
            out.is_error && out.flatten().contains("not valid UTF-8"),
            "{}",
            out.flatten()
        );
        assert_eq!(
            std::fs::read(d.path("a.c")).unwrap(),
            b"// caf\xe9\nint x = 2;\n\xff\xfe tail"
        );
    }

    /// Two agents editing one file: an edit that reports success is in the file.
    #[test]
    fn concurrent_edits_do_not_undo_each_other() {
        let d = std::sync::Arc::new(TestDir::new("replace-race"));
        let filler = "filler line\n".repeat(20_000);
        let slots: String = (0..8).map(|i| format!("slot{i}=0\n")).collect();
        d.write("shared.txt", format!("{slots}{filler}"));
        let workers: Vec<_> = (0..8)
            .map(|w| {
                let d = std::sync::Arc::clone(&d);
                std::thread::spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .build()
                        .unwrap();
                    let mut at = 0;
                    for _ in 0..10 {
                        let (old, new) =
                            (format!("slot{w}={at}\n"), format!("slot{w}={}\n", at + 1));
                        let out = rt.block_on(edit(&d, "shared.txt", &old, &new));
                        if out.is_error {
                            assert!(out.flatten().contains("changed while"), "{}", out.flatten());
                        } else {
                            at += 1;
                        }
                    }
                    at
                })
            })
            .collect();
        let done: Vec<i32> = workers.into_iter().map(|w| w.join().unwrap()).collect();
        let text = d.read("shared.txt");
        for (w, at) in done.iter().enumerate() {
            assert!(
                text.contains(&format!("slot{w}={at}\n")),
                "worker {w} lost an edit"
            );
        }
    }

    /// An `old_string` that is not in a large file fails in reasonable time.
    #[test]
    fn a_miss_in_a_large_file_is_quick() {
        let hay: String = (0..20_000)
            .map(|i| {
                format!("    let value_{i} = compute_something({i}, \"argument number {i}\");\n")
            })
            .collect();
        let old: String = (0..40)
            .map(|i| {
                format!("    let other_{i} = compute_nothing({i}, \"argument number {i}\");\n")
            })
            .collect();
        let start = std::time::Instant::now();
        assert!(replace_text(&hay, &old, "x", false, &settings()).is_err());
        let took = start.elapsed();
        assert!(took.as_secs() < 5, "{took:?}");
    }

    /// Opening a FIFO waits for a writer; that must not hold up every other edit.
    #[test]
    fn editing_what_is_not_a_file_fails_at_once() {
        let d = std::sync::Arc::new(TestDir::new("replace-fifo"));
        assert!(
            std::process::Command::new("mkfifo")
                .arg(d.path("pipe"))
                .status()
                .unwrap()
                .success()
        );
        let (tx, rx) = std::sync::mpsc::channel();
        let dir = std::sync::Arc::clone(&d);
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            let _ = tx.send(rt.block_on(edit(&dir, "pipe", "a", "b")).flatten());
        });
        let out = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("answers");
        assert!(out.contains("not a regular file"), "{out}");
    }
}
