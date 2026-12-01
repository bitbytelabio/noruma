//! Glob and Grep tools (ripgrep backend with pure-Rust fallback).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

use noruma_llm::context::Error;
use regex::Regex;
use serde::Deserialize;
use serde_json::value::RawValue;

use super::helpers::{capture, resolve_path};
use super::input::decode;
use super::ripgrep::{RipgrepReq, ripgrep_path_with, run_with_ripgrep};
use super::schema::{Value, any_strings, map, prop, s};
use super::sys::{self, OsSys, Sys, Walk};
use super::tool::{
    Spec, Tool, ToolContext, ToolResult, allow_read_only, always, build, errorf, run_fn, text,
};

fn skip_dir(name: &str) -> bool {
    matches!(name, ".git" | "node_modules" | "vendor")
}

/// Finds files matching a glob pattern, sorted newest first.
pub fn new_glob() -> Tool {
    build(Spec {
        name: "Glob".into(),
        description: "Finds files whose path matches a glob pattern (supports ** for any depth, e.g. \"**/*.go\"). Returns paths sorted by modification time, newest first.".into(),
        prompt: "Use this instead of `find`. The pattern matches paths relative to the search directory.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("pattern", prop("string", "Glob pattern, e.g. src/**/*.go")),
                    ("path", prop("string", "Directory to search (default working dir).")),
                ])),
            ),
            ("required", any_strings(&["pattern"])),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(|_, input, tc| Box::pin(async move { run_glob(input, tc) })),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct GlobIn {
    pattern: String,
    path: String,
}

fn root_of(tc: Option<&ToolContext>, path: &str) -> PathBuf {
    let mut root = if !path.is_empty() {
        resolve_path(tc, path)
    } else if let Some(tc) = tc
        && !tc.working_dir.is_empty()
    {
        PathBuf::from(&tc.working_dir)
    } else {
        PathBuf::from(".")
    };
    if root.as_os_str().is_empty() {
        root = PathBuf::from(".");
    }
    root
}

fn run_glob(input: &RawValue, tc: Option<&ToolContext>) -> Result<ToolResult, Error> {
    let r#in: GlobIn = decode(input)?;
    let root = root_of(tc, &r#in.path);
    let mut matches: Vec<(PathBuf, i64)> = Vec::new();
    sys::walk_dir(&root, &mut |p, d, err| {
        let (Some(d), None) = (d, err) else {
            return Walk::Continue;
        };
        if d.is_dir {
            return if skip_dir(&d.name) {
                Walk::SkipDir
            } else {
                Walk::Continue
            };
        }
        let rel = sys::rel(&root, p).unwrap_or_else(|_| p.to_path_buf());
        let rel_str = rel.to_string_lossy();
        if match_glob(&r#in.pattern, &rel_str) {
            let m = d.info().map_or(0, |i| i.mod_time_unix_nano());
            matches.push((p.to_path_buf(), m));
        }
        Walk::Continue
    });
    matches.sort_by_key(|a| std::cmp::Reverse(a.1));
    if matches.is_empty() {
        return Ok(text("No files found"));
    }
    let mut b = String::new();
    for (p, _) in &matches {
        b.push_str(&p.to_string_lossy());
        b.push('\n');
    }
    Ok(text(capture(tc, &b)))
}

pub(crate) fn match_glob(pattern: &str, path: &str) -> bool {
    if !pattern.contains('/') {
        let base = Path::new(path)
            .file_name()
            .map(|n| n.to_string_lossy())
            .unwrap_or_default();
        if sys::match_pattern(pattern, &base).unwrap_or(false) {
            return true;
        }
    }
    let pat: Vec<&str> = pattern.split('/').collect();
    let name: Vec<&str> = path.split('/').collect();
    glob_segments(&pat, &name)
}

fn glob_segments(pat: &[&str], name: &[&str]) -> bool {
    let Some((first, rest)) = pat.split_first() else {
        return name.is_empty();
    };
    if *first == "**" {
        return (0..=name.len()).any(|i| glob_segments(rest, &name[i..]));
    }
    let Some((n0, nrest)) = name.split_first() else {
        return false;
    };
    if !sys::match_pattern(first, n0).unwrap_or(false) {
        return false;
    }
    glob_segments(rest, nrest)
}

const GREP_DESCRIPTION: &str = "A powerful search tool built on ripgrep\n\nUsage:\n- ALWAYS use Grep for search tasks. NEVER invoke `grep` or `rg` as a Bash command. The Grep tool has been optimized for correct permissions and access.\n- Supports full regex syntax (e.g., \"log.*Error\", \"function\\s+\\w+\")\n- Filter files with glob parameter (e.g., \"*.js\", \"**/*.tsx\") or type parameter (e.g., \"js\", \"py\", \"rust\")\n- Output modes: \"content\" shows matching lines, \"files_with_matches\" shows only file paths (default), \"count\" shows match counts\n- Use Agent tool for open-ended searches requiring multiple rounds\n- Pattern syntax: Uses ripgrep (not grep) - literal braces need escaping (use `interface\\{\\}` to find `interface{}` in Go code)\n- Prefer `head_limit` to avoid large result sets.\n- Multiline matching: By default patterns match within single lines only. For cross-line patterns like `struct \\{[\\s\\S]*?field`, use `multiline: true`\n- Prefer Grep over terminal rg/grep for codebase search unless you specifically need shell features.";

/// Regex content search via ripgrep with pure-Rust fallback.
pub fn new_grep() -> Tool {
    new_grep_with(Arc::new(OsSys))
}

/// [`new_grep`] reading ripgrep switches and `PATH` from `sys`.
pub fn new_grep_with(sys: Arc<dyn Sys>) -> Tool {
    let int = |d: &str| prop("integer", d);
    let boolean = |d: &str| prop("boolean", d);
    build(Spec {
        name: "Grep".into(),
        description: GREP_DESCRIPTION.into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "pattern",
                        prop("string", "Regular expression to search for."),
                    ),
                    (
                        "path",
                        prop(
                            "string",
                            "File or directory to search. Defaults to the working directory.",
                        ),
                    ),
                    (
                        "glob",
                        prop(
                            "string",
                            "Only search files matching this glob, e.g. *.go or *.{ts,tsx}",
                        ),
                    ),
                    (
                        "type",
                        prop(
                            "string",
                            "Only search a file type, e.g. go, py, js, ts, rust, java. Unknown types are treated as an extension (type:foo → *.foo).",
                        ),
                    ),
                    (
                        "output_mode",
                        prop("string", "files_with_matches (default) | content | count"),
                    ),
                    ("-i", boolean("Case-insensitive.")),
                    (
                        "-n",
                        boolean("Show line numbers (content mode). Default true."),
                    ),
                    (
                        "-A",
                        int("Lines of context to show after each match (content mode)."),
                    ),
                    (
                        "-B",
                        int("Lines of context to show before each match (content mode)."),
                    ),
                    (
                        "-C",
                        int("Lines of context before and after each match (content mode)."),
                    ),
                    (
                        "multiline",
                        boolean(
                            "Multiline mode: . matches newlines and patterns may span lines. Default false.",
                        ),
                    ),
                    (
                        "head_limit",
                        int(
                            "Limit output to the first N results (lines/files/counts). Default 250; pass 0 for unlimited.",
                        ),
                    ),
                    (
                        "offset",
                        int(
                            "Skip the first N results before applying head_limit (paging). Default 0.",
                        ),
                    ),
                ])),
            ),
            ("required", any_strings(&["pattern"])),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(move |_, input, tc| {
            let sys = Arc::clone(&sys);
            Box::pin(async move { run_grep(sys.as_ref(), input, tc) })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct GrepIn {
    pattern: String,
    path: String,
    glob: String,
    r#type: String,
    output_mode: String,
    #[serde(rename = "-i")]
    ignore_case: bool,
    #[serde(rename = "-n")]
    line_nums: Option<bool>,
    #[serde(rename = "-A")]
    after: i64,
    #[serde(rename = "-B")]
    before: i64,
    #[serde(rename = "-C")]
    context: i64,
    multiline: bool,
    head_limit: Option<i64>,
    offset: i64,
}

fn run_grep(
    sys: &dyn Sys,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult, Error> {
    let r#in: GrepIn = decode(input)?;
    let (mut before, mut after) = (r#in.before, r#in.after);
    if r#in.context > 0 {
        (before, after) = (r#in.context, r#in.context);
    }
    let mut flags = String::new();
    if r#in.ignore_case {
        flags.push('i');
    }
    if r#in.multiline {
        flags.push('s');
    }
    let pat = if flags.is_empty() {
        r#in.pattern.clone()
    } else {
        format!("(?{flags}){}", r#in.pattern)
    };
    let re = match Regex::new(&pat) {
        Ok(re) => re,
        Err(e) => return Ok(errorf(format!("Error: invalid regex: {e}"))),
    };
    let root = root_of(tc, &r#in.path);
    let mode = if r#in.output_mode.is_empty() {
        "files_with_matches".to_owned()
    } else {
        r#in.output_mode.clone()
    };
    let show_lines = r#in.line_nums.unwrap_or(true);

    if let Some(rg) = ripgrep_path_with(sys) {
        let req = RipgrepReq {
            pattern: &r#in.pattern,
            glob: &r#in.glob,
            typ: &r#in.r#type,
            mode: &mode,
            ignore_case: r#in.ignore_case,
            multiline: r#in.multiline,
            show_lines,
            before,
            after,
            root: &root,
            head_limit: r#in.head_limit,
            offset: r#in.offset,
        };
        if let Some(res) = run_with_ripgrep(sys, &rg, &req, tc) {
            return Ok(res);
        }
    }

    let type_globs = rg_type_globs(&r#in.r#type);
    let mut results: Vec<GrepHit> = Vec::new();
    let mut scan = |p: &Path, base: &Path| {
        if let Some(fh) = scan_file(
            p,
            base,
            &re,
            &mode,
            show_lines,
            r#in.multiline,
            before,
            after,
        ) {
            results.push(fh);
        }
    };
    let info = match sys::stat(&root) {
        Ok(i) => i,
        Err(e) => {
            return Ok(errorf(format!(
                "Error: {}",
                sys::path_error("stat", &root, &e)
            )));
        }
    };
    if info.is_dir {
        sys::walk_dir(&root, &mut |p, d, err| {
            let (Some(d), None) = (d, err) else {
                return Walk::Continue;
            };
            if d.is_dir {
                return if skip_dir(&d.name) {
                    Walk::SkipDir
                } else {
                    Walk::Continue
                };
            }
            if !r#in.glob.is_empty() && !sys::match_pattern(&r#in.glob, &d.name).unwrap_or(false) {
                return Walk::Continue;
            }
            if !type_globs.is_empty() && !match_any_glob(&type_globs, &d.name) {
                return Walk::Continue;
            }
            scan(p, &root);
            Walk::Continue
        });
    } else {
        let parent = root
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        scan(&root, parent);
    }
    if results.is_empty() {
        return Ok(text("No matches found"));
    }
    results.sort_by(|a, b| a.path.cmp(&b.path));

    let mut lines: Vec<String> = Vec::new();
    match mode.as_str() {
        "content" => {
            for r in results {
                lines.extend(r.lines);
            }
        }
        "count" => {
            for r in results {
                lines.push(format!("{}: {}", r.path, r.count));
            }
        }
        _ => {
            for r in results {
                lines.push(r.path);
            }
        }
    }
    let head_limit = r#in.head_limit.unwrap_or(250);
    Ok(text(capture(tc, &page(&lines, head_limit, r#in.offset))))
}

pub(crate) fn page(lines: &[String], head_limit: i64, offset: i64) -> String {
    let (kept, more) = apply_head_offset(lines, head_limit, offset);
    let mut out = kept.join("\n");
    if !kept.is_empty() {
        out.push('\n');
    }
    if more > 0 {
        let next = offset.saturating_add(i64::try_from(kept.len()).unwrap_or(i64::MAX));
        out.push_str(&format!(
            "... [{more} more result(s) — page with offset={next}, or head_limit=0 for all] ...\n"
        ));
    }
    out
}

pub(crate) static RG_FILE_TYPES: LazyLock<HashMap<&'static str, &'static [&'static str]>> =
    LazyLock::new(|| {
        HashMap::from([
            ("go", &["*.go"][..]),
            ("py", &["*.py", "*.pyi"][..]),
            ("python", &["*.py", "*.pyi"][..]),
            ("js", &["*.js", "*.jsx", "*.mjs", "*.cjs", "*.vue"][..]),
            ("ts", &["*.ts", "*.tsx", "*.mts", "*.cts"][..]),
            ("rust", &["*.rs"][..]),
            ("java", &["*.java"][..]),
            ("kotlin", &["*.kt", "*.kts"][..]),
            ("c", &["*.c", "*.h"][..]),
            (
                "cpp",
                &["*.cpp", "*.cc", "*.cxx", "*.hpp", "*.hh", "*.hxx", "*.h"][..],
            ),
            ("cs", &["*.cs"][..]),
            ("rb", &["*.rb"][..]),
            ("ruby", &["*.rb"][..]),
            ("php", &["*.php"][..]),
            ("swift", &["*.swift"][..]),
            ("sh", &["*.sh", "*.bash", "*.zsh"][..]),
            ("html", &["*.html", "*.htm"][..]),
            ("css", &["*.css", "*.scss", "*.sass", "*.less"][..]),
            ("json", &["*.json"][..]),
            ("yaml", &["*.yaml", "*.yml"][..]),
            ("toml", &["*.toml"][..]),
            ("xml", &["*.xml"][..]),
            ("md", &["*.md", "*.markdown"][..]),
            ("markdown", &["*.md", "*.markdown"][..]),
            ("sql", &["*.sql"][..]),
            ("proto", &["*.proto"][..]),
        ])
    });

fn rg_type_globs(t: &str) -> Vec<String> {
    if t.is_empty() {
        return Vec::new();
    }
    if let Some(g) = RG_FILE_TYPES.get(t.to_lowercase().as_str()) {
        return g.iter().map(|g| (*g).to_owned()).collect();
    }
    vec![format!("*.{t}")]
}

fn match_any_glob(globs: &[String], name: &str) -> bool {
    globs
        .iter()
        .any(|g| sys::match_pattern(g, name).unwrap_or(false))
}

fn apply_head_offset(lines: &[String], limit: i64, offset: i64) -> (&[String], i64) {
    let mut lines = lines;
    if offset > 0 {
        let off = usize::try_from(offset).unwrap_or(usize::MAX);
        if off >= lines.len() {
            return (&[], 0);
        }
        lines = &lines[off..];
    }
    let n = i64::try_from(lines.len()).unwrap_or(i64::MAX);
    if limit > 0 && n > limit {
        let l = usize::try_from(limit).unwrap_or(lines.len());
        return (&lines[..l], n - limit);
    }
    (lines, 0)
}

struct GrepHit {
    path: String,
    lines: Vec<String>,
    count: usize,
}

#[expect(clippy::too_many_arguments, reason = "file scan options")]
fn scan_file(
    path: &Path,
    base: &Path,
    re: &Regex,
    mode: &str,
    show_lines: bool,
    multiline: bool,
    before: i64,
    after: i64,
) -> Option<GrepHit> {
    let data = sys::read_file(path).ok()?;
    if super::files::is_binary(&data) {
        return None;
    }
    let content = String::from_utf8_lossy(&data);
    let rel = sys::rel(base, path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned();
    let mut lines: Vec<&str> = content.split('\n').collect();
    if lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }

    let mut matches: Vec<usize> = Vec::new();
    if multiline {
        let mut line_start = Vec::with_capacity(lines.len());
        let mut off = 0;
        for ln in &lines {
            line_start.push(off);
            off += ln.len() + 1;
        }
        let mut hit = vec![false; lines.len()];
        for m in re.find_iter(&content) {
            let (s, e) = (m.start(), m.end());
            for (i, ln) in lines.iter().enumerate() {
                let (ls, le) = (line_start[i], line_start[i] + ln.len());
                if s <= le && e > ls {
                    hit[i] = true;
                }
            }
        }
        matches.extend(hit.iter().enumerate().filter(|(_, h)| **h).map(|(i, _)| i));
    } else {
        matches.extend(
            lines
                .iter()
                .enumerate()
                .filter(|(_, ln)| re.is_match(ln))
                .map(|(i, _)| i),
        );
    }
    if matches.is_empty() {
        return None;
    }
    let mut res = GrepHit {
        path: rel.clone(),
        lines: Vec::new(),
        count: matches.len(),
    };
    if mode != "content" {
        return Some(res);
    }

    let is_match: BTreeSet<usize> = matches.iter().copied().collect();
    let n = i64::try_from(lines.len()).unwrap_or(i64::MAX);
    let mut order: BTreeSet<i64> = BTreeSet::new();
    for &m in &matches {
        let m = i64::try_from(m).unwrap_or(i64::MAX);
        let lo = m.saturating_sub(before).max(0);
        let hi = m.saturating_add(after).min(n - 1);
        for j in lo..=hi {
            order.insert(j);
        }
    }

    let has_context = before > 0 || after > 0;
    let mut prev: i64 = -2;
    for j in order {
        if has_context && prev >= 0 && j != prev + 1 {
            res.lines.push("--".to_owned());
        }
        let ju = usize::try_from(j).unwrap_or(0);
        let sep = if is_match.contains(&ju) { ":" } else { "-" };
        let mut l = format!("{rel}{sep}");
        if show_lines {
            l.push_str(&format!("{}{sep}", j + 1));
        }
        l.push_str(lines[ju]);
        res.lines.push(l);
        prev = j;
    }
    Some(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_matching() {
        assert!(match_glob("*.go", "a/b/c.go"));
        assert!(match_glob("**/*.go", "c.go"));
        assert!(match_glob("src/**/*.go", "src/a/b/c.go"));
        assert!(!match_glob("src/*.go", "src/a/c.go"));
        assert!(match_glob("**", "a/b"));
    }

    #[test]
    fn head_offset_paging() {
        let lines: Vec<String> = ["a", "b", "c", "d", "e"]
            .iter()
            .map(|s| (*s).into())
            .collect();
        assert_eq!(
            page(&lines, 2, 0),
            "a\nb\n... [3 more result(s) — page with offset=2, or head_limit=0 for all] ...\n"
        );
        assert_eq!(page(&lines, 2, 9), "");
        assert_eq!(page(&lines, 0, 3), "d\ne\n");
    }
}
