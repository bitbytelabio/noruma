//! Glob and Grep tools on an in-process ripgrep engine (`ignore` walker, `grep-searcher`).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Arc, LazyLock};

use grep_searcher::{
    BinaryDetection, Searcher, SearcherBuilder, Sink, SinkContext, SinkMatch, sinks,
};
use noruma_llm::context::Ctx;
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::edit::EditEnv;
use crate::edit::hashline::format::{compute_file_hash, format_hashline_header};
use crate::edit::normalize::Decoded;
use crate::edit::write::{display_path, snap_key};
use crate::error::Result;
use crate::helpers::{capture, incomplete_suffix, utf8_cont_len};
use crate::input::decode;
use crate::schema::{Value, any_strings, map, prop, s};
use crate::tool::{
    Spec, Tool, ToolContext, ToolResult, allow_read_only, always, build, error_result, run_fn, text,
};
use crate::walk::{WalkOpts, glob_set, parse_paths, walk_files_until};

const DEFAULT_GLOB_LIMIT: usize = 1000;
/// Text of matching lines one Grep collects before it stops.
const MAX_GREP_TEXT: usize = 32 << 20;
/// Bytes kept of one line, around its match: a bundle on a single line would use up
/// [`MAX_GREP_TEXT`].
const MAX_LINE_TEXT: usize = 16 << 10;

fn walk_props() -> [(&'static str, Value); 2] {
    [
        (
            "gitignore",
            prop(
                "boolean",
                "Respect .gitignore/.ignore and git excludes (default true).",
            ),
        ),
        (
            "hidden",
            prop("boolean", "Include dotfiles (default true)."),
        ),
    ]
}

/// Finds files matching glob patterns, sorted newest first.
#[must_use]
pub fn glob_tool() -> Tool {
    let mut props = map([
        (
            "pattern",
            prop(
                "string",
                "`;`-separated globs, e.g. src/**/*.go;**/*.rs; a `!glob` entry excludes.",
            ),
        ),
        (
            "path",
            prop(
                "string",
                "`;`-separated directories to search (default working dir).",
            ),
        ),
        (
            "limit",
            prop("integer", "Max paths to return (default 1000)."),
        ),
    ]);
    props.extend(walk_props().map(|(k, v)| (k.to_owned(), v)));
    build(Spec {
        name: "Glob".into(),
        description: "Finds files whose path matches a glob pattern (supports ** for any depth, e.g. \"**/*.go\"). Returns paths sorted by modification time, newest first.".into(),
        prompt: "Use this instead of `find`. Patterns match paths relative to the search directory; a pattern without `/` matches file names at any depth. .gitignore'd files are skipped unless gitignore is false.".into(),
        schema: Some(map([
            ("type", s("object")),
            ("properties", Value::Object(props)),
            ("required", any_strings(&["pattern"])),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(|ctx, input, tc| Box::pin(async move { run_glob(ctx, input, tc) })),
        raw_input: false,
    })
}

#[derive(Deserialize)]
#[serde(default)]
struct GlobIn {
    pattern: String,
    path: String,
    gitignore: bool,
    hidden: bool,
    limit: i64,
}

impl Default for GlobIn {
    fn default() -> Self {
        GlobIn {
            pattern: String::new(),
            path: String::new(),
            gitignore: true,
            hidden: true,
            limit: 0,
        }
    }
}

fn run_glob(ctx: &Ctx, input: &RawValue, tc: Option<&ToolContext>) -> Result<ToolResult> {
    let r#in: GlobIn = decode(input)?;
    let mut includes = Vec::new();
    let mut spec = parse_paths(tc, &r#in.path);
    for p in r#in
        .pattern
        .split(';')
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        match p.strip_prefix('!') {
            Some(ex) => spec.excludes.push(ex.trim().to_owned()),
            None => includes.push(p.to_owned()),
        }
    }
    if includes.is_empty() {
        return Ok(error_result(
            "Error: pattern needs at least one include glob",
        ));
    }
    let set = match glob_set(&includes, false) {
        Ok(Some(set)) => set,
        Ok(None) => {
            return Ok(error_result(
                "Error: pattern needs at least one include glob",
            ));
        }
        Err(e) => return Ok(error_result(format!("Error: {e}"))),
    };
    let opts = WalkOpts {
        gitignore: r#in.gitignore,
        hidden: r#in.hidden,
        filter_named_files: true,
    };
    let stop = || ctx.err().is_some();
    let files = match walk_files_until(tc, &spec, opts, std::slice::from_ref(&set), &stop) {
        Ok(f) => f,
        Err(e) => return Ok(error_result(format!("Error: {e}"))),
    };
    if let Some(e) = ctx.err() {
        return Ok(error_result(format!("Error: {e}")));
    }
    let mut matches: Vec<(std::path::PathBuf, std::time::SystemTime)> = files
        .into_iter()
        .map(|f| {
            let m = std::fs::metadata(&f.path)
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            (f.path, m)
        })
        .collect();
    if matches.is_empty() {
        return Ok(text("No files found"));
    }
    matches.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let limit = usize::try_from(r#in.limit)
        .ok()
        .filter(|&l| l > 0)
        .unwrap_or(DEFAULT_GLOB_LIMIT);
    let mut b = String::new();
    for (p, _) in matches.iter().take(limit) {
        b.push_str(&display_path(tc, p));
        b.push('\n');
    }
    if matches.len() > limit {
        let _ = writeln!(b, "… {} more (raise limit)", matches.len() - limit);
    }
    if let Some(note) = spec.missing_note() {
        b.push_str(&note);
        b.push('\n');
    }
    Ok(text(capture(tc, &b)))
}

const GREP_DESCRIPTION: &str = "A powerful search tool built on ripgrep's engine (in-process)\n\nUsage:\n- ALWAYS use Grep for search tasks. NEVER invoke `grep` or `rg` as a Bash command. The Grep tool has been optimized for correct permissions and access.\n- Supports full regex syntax (e.g., \"log.*Error\", \"function\\s+\\w+\")\n- Filter files with glob parameter (e.g., \"*.js\", \"**/*.tsx\") or type parameter (e.g., \"js\", \"py\", \"rust\")\n- Output modes: \"content\" shows matching lines, \"files_with_matches\" shows only file paths (default), \"count\" shows match counts\n- Use Agent tool for open-ended searches requiring multiple rounds\n- Pattern syntax: Rust regex (ripgrep syntax), falling back to PCRE2 for lookaround/backreferences - literal braces need escaping (use `interface\\{\\}` to find `interface{}` in Go code)\n- Prefer `head_limit` to avoid large result sets.\n- Multiline matching: By default patterns match within single lines only. For cross-line patterns like `struct \\{[\\s\\S]*?field`, use `multiline: true`\n- Prefer Grep over terminal rg/grep for codebase search unless you specifically need shell features.";

/// Regex content search over the working tree, in-process.
#[must_use]
pub fn grep_tool(env: &Arc<EditEnv>) -> Tool {
    let env = Arc::clone(env);
    let int = |d: &str| prop("integer", d);
    let boolean = |d: &str| prop("boolean", d);
    let mut props = map([
        (
            "pattern",
            prop("string", "Regular expression to search for."),
        ),
        (
            "path",
            prop(
                "string",
                "`;`-separated files or directories to search (default working directory); a `!glob` entry excludes.",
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
            int("Skip the first N results before applying head_limit (paging). Default 0."),
        ),
    ]);
    props.extend(walk_props().map(|(k, v)| (k.to_owned(), v)));
    build(Spec {
        name: "Grep".into(),
        description: GREP_DESCRIPTION.into(),
        prompt: String::new(),
        schema: Some(map([
            ("type", s("object")),
            ("properties", Value::Object(props)),
            ("required", any_strings(&["pattern"])),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(move |ctx, input, tc| {
            let env = Arc::clone(&env);
            Box::pin(async move { run_grep(&env, ctx, input, tc) })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize)]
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
    gitignore: bool,
    hidden: bool,
}

impl Default for GrepIn {
    fn default() -> Self {
        GrepIn {
            pattern: String::new(),
            path: String::new(),
            glob: String::new(),
            r#type: String::new(),
            output_mode: String::new(),
            ignore_case: false,
            line_nums: None,
            after: 0,
            before: 0,
            context: 0,
            multiline: false,
            head_limit: None,
            offset: 0,
            gitignore: true,
            hidden: true,
        }
    }
}

/// Rust regex first; PCRE2 when the pattern needs lookaround or backreferences.
enum AnyMatcher {
    Rust(grep_regex::RegexMatcher),
    Pcre(grep_pcre2::RegexMatcher),
}

fn build_matcher(
    pattern: &str,
    ignore_case: bool,
    multiline: bool,
) -> std::result::Result<AnyMatcher, String> {
    let mut b = grep_regex::RegexMatcherBuilder::new();
    b.case_insensitive(ignore_case);
    if multiline {
        b.multi_line(true).dot_matches_new_line(true);
    } else {
        b.line_terminator(Some(b'\n'));
    }
    let rust_err = match b.build(pattern) {
        Ok(m) => return Ok(AnyMatcher::Rust(m)),
        Err(e) => e.to_string(),
    };
    let mut p = grep_pcre2::RegexMatcherBuilder::new();
    p.caseless(ignore_case)
        .utf(true)
        .multi_line(multiline)
        .dotall(multiline);
    p.build(pattern).map(AnyMatcher::Pcre).map_err(|_| rust_err)
}

struct HitLine {
    is_match: bool,
    text: String,
    /// Longer than [`MAX_LINE_TEXT`]: `text` is a part of the line.
    cut: bool,
}

/// Matched and context lines of one file, keyed by 1-based line number.
#[derive(Default)]
struct FileHits {
    lines: BTreeMap<u64, HitLine>,
    count: usize,
}

struct Collect<'a> {
    hits: &'a mut FileHits,
    /// Bytes of line text that may still be kept; `None` only counts.
    room: Option<&'a mut usize>,
    /// Whether a part of a line matches.
    matches: &'a dyn Fn(&[u8]) -> bool,
}

impl Collect<'_> {
    /// Takes `line` out of the room left; false once there is none.
    fn fits(&mut self, line: &str) -> bool {
        match &mut self.room {
            Some(room) => {
                let fits = line.len() < **room;
                **room = room.saturating_sub(line.len() + 1);
                fits
            }
            None => true,
        }
    }
}

/// The line `b`, or the part of a long one that holds its first match, by `matches`.
fn hit_line(b: &[u8], is_match: bool, matches: &dyn Fn(&[u8]) -> bool) -> HitLine {
    let b = b.strip_suffix(b"\n").unwrap_or(b);
    let b = b.strip_suffix(b"\r").unwrap_or(b);
    if b.len() <= MAX_LINE_TEXT {
        return HitLine {
            is_match,
            text: String::from_utf8_lossy(b).into_owned(),
            cut: false,
        };
    }
    let part_at = |start: usize| {
        let part = &b[start..b.len().min(start + MAX_LINE_TEXT)];
        let part = &part[utf8_cont_len(part)..];
        &part[..part.len() - incomplete_suffix(part)]
    };
    // Parts overlap by half, so the text before the match is shown with it.
    let start = (0..b.len())
        .step_by(MAX_LINE_TEXT / 2)
        .take_while(|_| is_match)
        .find(|&start| matches(part_at(start)))
        .unwrap_or(0);
    let part = part_at(start);
    HitLine {
        is_match,
        text: format!(
            "{}{}{} [{} of {} bytes of this line cut]",
            if start > 0 { "…" } else { "" },
            String::from_utf8_lossy(part),
            if start + MAX_LINE_TEXT < b.len() {
                "…"
            } else {
                ""
            },
            b.len() - part.len(),
            b.len()
        ),
        cut: true,
    }
}

impl Sink for Collect<'_> {
    type Error = std::io::Error;

    fn matched(
        &mut self,
        _: &Searcher,
        mat: &SinkMatch<'_>,
    ) -> std::result::Result<bool, Self::Error> {
        let first = mat.line_number().unwrap_or(0);
        for (i, l) in mat.lines().enumerate() {
            self.hits.count += 1;
            if self.room.is_some() {
                let line = hit_line(l, true, self.matches);
                if !self.fits(&line.text) {
                    return Ok(false);
                }
                self.hits.lines.insert(first + i as u64, line);
            }
        }
        Ok(true)
    }

    fn context(
        &mut self,
        _: &Searcher,
        ctx: &SinkContext<'_>,
    ) -> std::result::Result<bool, Self::Error> {
        if let Some(n) = ctx.line_number() {
            let line = hit_line(ctx.bytes(), false, self.matches);
            if !self.fits(&line.text) {
                return Ok(false);
            }
            self.hits.lines.entry(n).or_insert(line);
        }
        Ok(true)
    }
}

/// The hits of one file and, when the regex engine gave up on it, why.
fn search_file(
    m: &AnyMatcher,
    searcher: &mut Searcher,
    path: &Path,
    room: Option<&mut usize>,
) -> (FileHits, Option<String>) {
    let mut hits = FileHits::default();
    let matches = |part: &[u8]| {
        let mut found = false;
        let sink = sinks::Bytes(|_, _| {
            found = true;
            Ok(false)
        });
        let mut searcher = Searcher::new();
        let searched = match m {
            AnyMatcher::Rust(m) => searcher.search_slice(m, part, sink),
            AnyMatcher::Pcre(m) => searcher.search_slice(m, part, sink),
        };
        searched.is_ok() && found
    };
    let sink = Collect {
        hits: &mut hits,
        room,
        matches: &matches,
    };
    let res = match m {
        AnyMatcher::Rust(m) => searcher.search_path(m, path, sink),
        AnyMatcher::Pcre(m) => searcher.search_path(m, path, sink),
    };
    // Unreadable files are skipped, as ripgrep does; an error without an OS code comes from the
    // matcher (PCRE2's backtracking limit).
    let gave_up = res
        .err()
        .filter(|e| e.raw_os_error().is_none() && matches!(m, AnyMatcher::Pcre(_)))
        .map(|e| e.to_string());
    (hits, gave_up)
}

fn run_grep(
    env: &EditEnv,
    ctx: &Ctx,
    input: &RawValue,
    tc: Option<&ToolContext>,
) -> Result<ToolResult> {
    let r#in: GrepIn = decode(input)?;
    let (mut before, mut after) = (r#in.before, r#in.after);
    if r#in.context > 0 {
        (before, after) = (r#in.context, r#in.context);
    }
    let (before, after) = (
        usize::try_from(before.max(0)).unwrap_or(0),
        usize::try_from(after.max(0)).unwrap_or(0),
    );
    let matcher = match build_matcher(&r#in.pattern, r#in.ignore_case, r#in.multiline) {
        Ok(m) => m,
        Err(e) => return Ok(error_result(format!("Error: invalid regex: {e}"))),
    };
    let mode = if r#in.output_mode.is_empty() {
        "files_with_matches"
    } else {
        r#in.output_mode.as_str()
    };
    let content = mode == "content";
    let show_lines = r#in.line_nums.unwrap_or(true);
    let spec = parse_paths(tc, &r#in.path);
    let mut filters = Vec::new();
    for globs in [
        if r#in.glob.is_empty() {
            Vec::new()
        } else {
            vec![r#in.glob.clone()]
        },
        rg_type_globs(&r#in.r#type),
    ] {
        match glob_set(&globs, false) {
            Ok(Some(set)) => filters.push(set),
            Ok(None) => {}
            Err(e) => return Ok(error_result(format!("Error: {e}"))),
        }
    }
    let opts = WalkOpts {
        gitignore: r#in.gitignore,
        hidden: r#in.hidden,
        filter_named_files: false,
    };
    let stop = || ctx.err().is_some();
    let files = match walk_files_until(tc, &spec, opts, &filters, &stop) {
        Ok(f) => f,
        Err(e) => return Ok(error_result(format!("Error: {e}"))),
    };
    if let Some(e) = ctx.err() {
        return Ok(error_result(format!("Error: {e}")));
    }
    let mut searcher = SearcherBuilder::new()
        .line_number(true)
        .multi_line(r#in.multiline)
        .binary_detection(BinaryDetection::quit(b'\x00'))
        .before_context(if content { before } else { 0 })
        .after_context(if content { after } else { 0 })
        .build();
    let mut results: Vec<(String, std::path::PathBuf, FileHits)> = Vec::new();
    let mut notes: Vec<String> = spec.missing_note().into_iter().collect();
    let mut room = MAX_GREP_TEXT;
    let (mut gave_up, mut first) = (0, None);
    for f in files {
        if let Some(e) = ctx.err() {
            return Ok(error_result(format!("Error: {e}")));
        }
        let (hits, err) = search_file(
            &matcher,
            &mut searcher,
            &f.path,
            content.then_some(&mut room),
        );
        let rel = display_path(tc, &f.path);
        if let Some(e) = err {
            gave_up += 1;
            first.get_or_insert_with(|| format!("{rel}: {e}"));
        }
        if hits.count > 0 {
            results.push((rel, f.path, hits));
        }
        if room == 0 {
            notes.push(format!(
                "Stopped after {} MB of matching lines; later files were not searched. Narrow the pattern or the path.",
                MAX_GREP_TEXT >> 20
            ));
            break;
        }
    }
    if let Some(first) = first {
        notes.push(format!(
            "Not searched to the end: {gave_up} file(s), the pattern backtracks too much ({first}). Simplify it."
        ));
    }
    if results.is_empty() {
        notes.insert(0, "No matches found".to_owned());
        return Ok(text(notes.join("\n")));
    }
    results.sort_by(|a, b| a.0.cmp(&b.0));
    let has_context = before > 0 || after > 0;
    let hashline = content && env.hashline();
    // Output rows; hashline rows remember (file index, line) for seen-line provenance.
    let mut rows: Vec<(String, Option<(usize, u64)>)> = Vec::new();
    let mut texts: Vec<Option<String>> = Vec::new();
    for (fi, (rel, path, hits)) in results.iter().enumerate() {
        match mode {
            "content" if hashline => {
                let lf = std::fs::read(path)
                    .map(|d| Decoded::new(&String::from_utf8_lossy(&d)).text)
                    .unwrap_or_default();
                rows.push((format_hashline_header(rel, &compute_file_hash(&lf)), None));
                texts.push(Some(lf));
                let mut prev = None;
                for (&n, line) in &hits.lines {
                    if prev.is_some_and(|p| n != p + 1) {
                        rows.push(("--".into(), None));
                    }
                    // A line shown in part was not seen.
                    let seen = (!line.cut).then_some((fi, n));
                    rows.push((format!("{n}:{}", line.text), seen));
                    prev = Some(n);
                }
            }
            "content" => {
                let mut prev = None;
                for (&n, hit) in &hits.lines {
                    if has_context && prev.is_some_and(|p| n != p + 1) {
                        rows.push(("--".into(), None));
                    }
                    let sep = if hit.is_match { ":" } else { "-" };
                    let line = &hit.text;
                    let row = if show_lines {
                        format!("{rel}{sep}{n}{sep}{line}")
                    } else {
                        format!("{rel}{sep}{line}")
                    };
                    rows.push((row, None));
                    prev = Some(n);
                }
            }
            "count" => rows.push((format!("{rel}: {}", hits.count), None)),
            _ => rows.push((rel.clone(), None)),
        }
    }
    let head_limit = r#in.head_limit.unwrap_or(250);
    let lines: Vec<String> = rows.iter().map(|(r, _)| r.clone()).collect();
    let mut out = page(&lines, head_limit, r#in.offset);
    for note in &notes {
        out.push_str(note);
        out.push('\n');
    }
    let captured = capture(tc, &out);
    // Output cut or spilled by the size cap was not shown: record seen lines only when whole.
    if hashline && captured == out {
        let (kept, _) = apply_head_offset(&rows, head_limit, r#in.offset);
        let mut seen: HashMap<usize, Vec<usize>> = HashMap::new();
        for (fi, n) in kept.iter().filter_map(|(_, at)| *at) {
            seen.entry(fi)
                .or_default()
                .push(usize::try_from(n).unwrap_or(0));
        }
        for (fi, lines_seen) in seen {
            if let Some(lf) = &texts[fi] {
                let key = snap_key(&results[fi].1);
                env.snapshots
                    .record(&key, lf, Some(&mut lines_seen.into_iter()));
            }
        }
    }
    Ok(text(captured))
}

pub(crate) fn page(lines: &[String], head_limit: i64, offset: i64) -> String {
    let (kept, more) = apply_head_offset(lines, head_limit, offset);
    let mut out = kept.join("\n");
    if !kept.is_empty() {
        out.push('\n');
    }
    if more > 0 {
        let next = offset.saturating_add(i64::try_from(kept.len()).unwrap_or(i64::MAX));
        let _ = writeln!(
            out,
            "... [{more} more result(s) — page with offset={next}, or head_limit=0 for all] ..."
        );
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

fn apply_head_offset<T>(lines: &[T], limit: i64, offset: i64) -> (&[T], i64) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::settings::{EditMode, EditSettings};
    use crate::edit::test_support::{TestDir, call};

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

    fn tree() -> TestDir {
        let d = TestDir::new("search");
        d.write("src/a.rs", "fn foo() {}\nlet foobar = 1;\nfoo();\n");
        d.write("src/gen/b.rs", "foobar\n");
        d.write("src/c.txt", "foo\n");
        d.write("skip.rs", "foobar\n");
        d.write(".gitignore", "skip.rs\n");
        d
    }

    #[tokio::test]
    async fn glob_excludes_and_gitignore() {
        let d = tree();
        let g = glob_tool();
        let out = call(&g, &d, serde_json::json!({"pattern":"**/*.rs;!**/gen/**"})).await;
        let body = out.flatten();
        assert!(body.contains("src/a.rs"), "{body}");
        assert!(
            !body.contains("gen/b.rs") && !body.contains("skip.rs"),
            "{body}"
        );
        let out = call(
            &g,
            &d,
            serde_json::json!({"pattern":"*.rs","gitignore":false}),
        )
        .await;
        assert!(out.flatten().contains("skip.rs"));
        let out = call(&g, &d, serde_json::json!({"pattern":"*.rs","limit":1})).await;
        assert!(
            out.flatten().ends_with("… 1 more (raise limit)\n"),
            "{}",
            out.flatten()
        );
    }

    #[tokio::test]
    async fn grep_modes_pcre_and_excludes() {
        let d = tree();
        let g = grep_tool(&replace_env());
        let out = call(
            &g,
            &d,
            serde_json::json!({"pattern":"foo(?=bar)","output_mode":"content"}),
        )
        .await;
        assert_eq!(
            out.flatten(),
            "src/a.rs:2:let foobar = 1;\nsrc/gen/b.rs:1:foobar\n"
        );
        let out = call(
            &g,
            &d,
            serde_json::json!({"pattern":"foo","path":"src;!src/gen","output_mode":"count"}),
        )
        .await;
        assert_eq!(out.flatten(), "src/a.rs: 3\nsrc/c.txt: 1\n");
        let out = call(&g, &d, serde_json::json!({"pattern":"foo","type":"rust"})).await;
        assert_eq!(out.flatten(), "src/a.rs\nsrc/gen/b.rs\n");
        let out = call(
            &g,
            &d,
            serde_json::json!({"pattern":"^foo\\(\\)","output_mode":"content","-B":1}),
        )
        .await;
        assert_eq!(
            out.flatten(),
            "src/a.rs-2-let foobar = 1;\nsrc/a.rs:3:foo();\n"
        );
        let out = call(&g, &d, serde_json::json!({"pattern":"(unclosed"})).await;
        assert!(out.is_error && out.flatten().starts_with("Error: invalid regex:"));
        let out = call(&g, &d, serde_json::json!({"pattern":"zzz"})).await;
        assert_eq!(out.flatten(), "No matches found");
    }

    #[tokio::test]
    async fn grep_hashline_groups_and_records() {
        let d = tree();
        let env = EditEnv::new(EditSettings::default(), None);
        let g = grep_tool(&env);
        let out = call(
            &g,
            &d,
            serde_json::json!({"pattern":"^foo","output_mode":"content","path":"src/a.rs"}),
        )
        .await;
        let text = "fn foo() {}\nlet foobar = 1;\nfoo();\n";
        let tag = compute_file_hash(text);
        assert_eq!(out.flatten(), format!("[src/a.rs#{tag}]\n3:foo();\n"));
        let snap = env
            .snapshots
            .head(&snap_key(&d.path("src/a.rs")))
            .expect("recorded");
        assert_eq!(snap.seen_lines, Some([3].into()));
    }

    /// A pattern that exceeds the regex engine's match limit is an error, not "no matches".
    #[tokio::test]
    async fn grep_reports_a_pattern_that_gives_up() {
        let d = TestDir::new("grep-limit");
        d.write("a.txt", format!("{}!\n", "a".repeat(40)));
        d.write("b.txt", "plain aa\n");
        let g = grep_tool(&replace_env());
        let out = call(
            &g,
            &d,
            serde_json::json!({"pattern":"(a+)+(?=\\1b)$","output_mode":"content"}),
        )
        .await;
        let body = out.flatten();
        assert!(body.contains("a.txt") && body.contains("limit"), "{body}");
    }

    #[tokio::test]
    async fn grep_bounds_the_text_it_collects() {
        let d = TestDir::new("grep-text");
        d.write("a.log", format!("{}\n", "x".repeat(99)).repeat(400_000));
        d.write("b.log", "xb\n");
        let g = grep_tool(&replace_env());
        let out = call(
            &g,
            &d,
            serde_json::json!({"pattern":"x","output_mode":"content","head_limit":2}),
        )
        .await
        .flatten();
        assert!(out.starts_with("a.log:1:xxx"), "{}", &out[..200]);
        assert!(
            out.contains("Stopped after 32 MB of matching lines"),
            "{out}"
        );
        let out = call(
            &g,
            &d,
            serde_json::json!({"pattern":"x","output_mode":"count"}),
        )
        .await;
        assert_eq!(out.flatten(), "a.log: 400000\nb.log: 1\n");
    }

    #[tokio::test]
    async fn long_lines_do_not_use_up_the_text_limit() {
        let d = TestDir::new("grep-minified");
        let blob = "é".repeat(2 << 20);
        let line = format!("{blob}needle{blob}\n");
        for i in 0..=MAX_GREP_TEXT / line.len() {
            d.write(&format!("a{i}.js"), &line);
        }
        d.write("z.rs", "needle here\n");
        for env in [replace_env(), EditEnv::new(EditSettings::default(), None)] {
            let out = call(
                &grep_tool(&env),
                &d,
                serde_json::json!({"pattern":"needle","output_mode":"content"}),
            )
            .await
            .flatten();
            assert!(out.contains("needle here"), "the last file was missed");
            assert!(!out.contains("Stopped after"), "stopped early");
            assert!(!out.contains('\u{fffd}'), "a character was cut");
        }
        let one = call(
            &grep_tool(&replace_env()),
            &d,
            serde_json::json!({"pattern":"needle","output_mode":"content","path":"a0.js"}),
        )
        .await
        .flatten();
        assert!(one.contains("éneedleé"), "the match itself is shown");
        assert!(
            one.contains("bytes of this line cut"),
            "the cut is reported"
        );
        assert!(one.len() < 2 * MAX_LINE_TEXT, "{} bytes", one.len());
    }

    #[tokio::test]
    async fn grep_takes_any_context_size() {
        let d = tree();
        let g = grep_tool(&replace_env());
        for n in [i64::MAX, i64::MIN, 1 << 40] {
            let out = call(
                &g,
                &d,
                serde_json::json!({"pattern":"foobar","path":"src/a.rs","output_mode":"content","-C":n,"-A":n,"-B":n,"offset":n,"head_limit":n}),
            )
            .await;
            assert!(!out.is_error, "{}", out.flatten());
        }
    }

    /// The walk of a large tree ends when the run is stopped.
    #[tokio::test]
    async fn a_cancelled_search_stops() {
        let d = tree();
        let (ctx, cancel) = Ctx::background().with_cancel();
        cancel.cancel();
        let raw = RawValue::from_string(serde_json::json!({"pattern":"foo"}).to_string()).unwrap();
        for tool in [glob_tool(), grep_tool(&replace_env())] {
            let out = tool.call(&ctx, &raw, Some(&d.tc())).await.unwrap();
            assert_eq!(out.flatten(), "Error: context canceled", "{}", tool.name());
        }
    }
}
