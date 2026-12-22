//! File walking shared by Glob, Grep, AstGrep, AstEdit, and Find: path lists (`;`, `,`, or
//! whitespace delimited, JSON arrays, quoted), `base/glob` targets, `!glob` excludes, and
//! .gitignore/hidden-file handling via the `ignore` crate. Path-list rules follow omp v18.0.5
//! `tools/path-utils.ts`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use globset::{Glob, GlobBuilder, GlobSet, GlobSetBuilder};
use ignore::gitignore::{Gitignore, GitignoreBuilder};
use ignore::{Match, WalkBuilder};

use crate::error::{Result, ToolError};
use crate::helpers::resolve_path;
use crate::sandbox::FileAccess;
use crate::sys;
use crate::tool::ToolContext;

/// Default search root: the working directory, else `.`.
pub(crate) fn default_root(tc: Option<&ToolContext>) -> PathBuf {
    tc.and_then(|t| t.working_dir.as_deref())
        .filter(|d| !d.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

pub(crate) fn has_glob_chars(s: &str) -> bool {
    s.contains(['*', '?', '[', '{'])
}

/// Trims and strips one pair of outer double quotes.
pub(crate) fn normalize_path_like_input(input: &str) -> &str {
    let t = input.trim();
    t.strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(t)
}

/// A path argument that may be a JSON-encoded string array (`'["a.ts","b.ts"]'`).
pub(crate) fn to_path_list(input: &str) -> Vec<String> {
    let t = input.trim();
    if t.starts_with('[')
        && t.ends_with(']')
        && let Ok(list) = serde_json::from_str::<Vec<String>>(t)
    {
        return list;
    }
    vec![input.to_owned()]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitMode {
    Comma,
    Semicolon,
    Whitespace,
    Mixed,
}

fn is_separator(c: char, mode: SplitMode) -> bool {
    match mode {
        SplitMode::Comma => c == ',',
        SplitMode::Semicolon => c == ';',
        SplitMode::Whitespace => c.is_whitespace(),
        SplitMode::Mixed => c == ',' || c == ';' || c.is_whitespace(),
    }
}

/// Splits on `mode` separators outside `{…}` brace groups, honoring `\` escapes.
fn split_top_level(entry: &str, mode: SplitMode) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0;
    let mut chars = entry.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '\\' => {
                chars.next();
            }
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ if depth == 0 && is_separator(c, mode) => {
                parts.push(&entry[start..i]);
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(&entry[start..]);
    parts
}

fn has_top_level_delimiter(entry: &str) -> bool {
    split_top_level(entry, SplitMode::Mixed).len() > 1
}

/// The literal base directory of a search path: everything before the first glob segment.
pub(crate) fn search_base(path: &str) -> &str {
    let mut end = 0;
    for seg in path.split('/') {
        if has_glob_chars(seg) {
            return if end == 0 {
                "."
            } else if end == 1 {
                "/"
            } else {
                &path[..end - 1]
            };
        }
        end += seg.len() + 1;
    }
    path
}

fn part_resolves(tc: Option<&ToolContext>, files: &FileAccess, part: &str) -> bool {
    files.exists(&resolve_path(tc, search_base(part)))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Requirement {
    All,
    Some,
    None,
}

fn try_split(
    tc: Option<&ToolContext>,
    files: &FileAccess,
    entry: &str,
    mode: SplitMode,
    req: Requirement,
) -> Option<Vec<String>> {
    let raw = split_top_level(entry, mode);
    if raw.len() < 2 {
        return None;
    }
    let parts: Vec<String> = raw
        .iter()
        .map(|p| normalize_path_like_input(p))
        .filter(|p| !p.is_empty())
        .map(str::to_owned)
        .collect();
    if parts.is_empty() || (parts.len() < 2 && raw.len() == parts.len()) {
        return None;
    }
    let ok = match req {
        Requirement::None => true,
        Requirement::Some => parts.iter().any(|p| part_resolves(tc, files, p)),
        Requirement::All => parts.iter().all(|p| part_resolves(tc, files, p)),
    };
    ok.then_some(parts)
}

/// Splits one entry whose targets were flattened into one string. Existing paths stay intact,
/// so real names containing spaces, commas, or semicolons win over delimiter recovery.
/// Semicolons always split, commas when some part exists, whitespace only when all parts do.
pub(crate) fn split_delimited_path_entry(
    tc: Option<&ToolContext>,
    entry: &str,
) -> Option<Vec<String>> {
    let e = normalize_path_like_input(entry);
    let check_e = e
        .strip_prefix('!')
        .map(normalize_path_like_input)
        .unwrap_or(e);
    if !has_top_level_delimiter(e) {
        return None;
    }
    let files = &FileAccess::of(tc);
    if files.exists(&resolve_path(tc, check_e)) {
        return None;
    }
    if !has_glob_chars(check_e) && part_resolves(tc, files, check_e) {
        return None;
    }
    try_split(tc, files, e, SplitMode::Semicolon, Requirement::None)
        .or_else(|| try_split(tc, files, e, SplitMode::Comma, Requirement::Some))
        .or_else(|| try_split(tc, files, e, SplitMode::Whitespace, Requirement::All))
        .or_else(|| try_split(tc, files, e, SplitMode::Mixed, Requirement::All))
}

/// Expands delimited entries in place, keeping unsplit entries.
pub(crate) fn expand_delimited_path_entries(
    tc: Option<&ToolContext>,
    entries: &[String],
) -> Vec<String> {
    let mut out = Vec::new();
    for entry in entries {
        match split_delimited_path_entry(tc, entry) {
            Some(parts) => out.extend(parts),
            None => out.push(normalize_path_like_input(entry).to_owned()),
        }
    }
    out.retain(|e| !e.is_empty());
    out
}

/// One walk root, optionally filtered by a glob relative to it.
#[derive(Clone, Debug)]
pub(crate) struct Target {
    pub root: PathBuf,
    pub glob: Option<String>,
}

/// A parsed path list.
#[derive(Debug, Default)]
pub(crate) struct PathSpec {
    pub targets: Vec<Target>,
    /// Globs that exclude files and directories (relative to the root or working directory).
    pub excludes: Vec<String>,
    /// Entries naming nothing on disk that the session may see.
    pub missing: Vec<String>,
}

impl PathSpec {
    /// A spec walking exactly `root`.
    pub(crate) fn root(root: PathBuf) -> PathSpec {
        PathSpec {
            targets: vec![Target { root, glob: None }],
            ..PathSpec::default()
        }
    }

    /// The "Skipped missing paths" note when some entries named nothing.
    pub(crate) fn missing_note(&self) -> Option<String> {
        (!self.missing.is_empty())
            .then(|| format!("Skipped missing paths: {}", self.missing.join(", ")))
    }
}

/// Parses a path argument: JSON arrays and delimited lists expand, `!glob` entries exclude,
/// `base/glob` entries walk `base` filtered by `glob` (a literal path containing glob
/// characters wins when it exists), other entries are files or directories. No targets means
/// the working directory.
pub(crate) fn parse_paths(tc: Option<&ToolContext>, spec: &str) -> PathSpec {
    if spec.trim().is_empty() {
        return PathSpec::root(default_root(tc));
    }
    let entries = expand_delimited_path_entries(tc, &to_path_list(spec));
    parse_path_entries(tc, &entries)
}

/// Parses an already-separated list of path entries (preserving literal semicolons/commas in
/// each entry when it resolves on disk).
pub(crate) fn parse_path_entries(tc: Option<&ToolContext>, raw_entries: &[String]) -> PathSpec {
    let mut out = PathSpec::default();
    let files = FileAccess::of(tc);
    let entries = expand_delimited_path_entries(tc, raw_entries);
    for entry in entries {
        if let Some(ex) = entry.strip_prefix('!') {
            out.excludes.push(ex.trim().to_owned());
            continue;
        }
        let literal = resolve_path(tc, &entry);
        let exists = files.exists(&literal);
        if exists || !has_glob_chars(&entry) {
            if exists {
                out.targets.push(Target {
                    root: literal,
                    glob: None,
                });
            } else {
                out.missing.push(entry);
            }
            continue;
        }
        let base = search_base(&entry);
        let glob = if base == "." && !entry.starts_with("./") {
            entry.clone()
        } else {
            entry[base.len()..].trim_start_matches('/').to_owned()
        };
        let root = resolve_path(tc, base);
        if files.exists(&root) {
            out.targets.push(Target {
                root,
                glob: Some(glob),
            });
        } else {
            out.missing.push(entry);
        }
    }
    if out.targets.is_empty() && out.missing.is_empty() {
        out.targets.push(Target {
            root: default_root(tc),
            glob: None,
        });
    }
    out
}

fn compile(pattern: &str) -> Result<Glob> {
    GlobBuilder::new(pattern)
        .literal_separator(true)
        .build()
        .map_err(|e| ToolError::InvalidInput(format!("invalid glob {pattern:?}: {e}")))
}

/// Glob set with omp/rg semantics: a pattern without `/` matches the basename at any depth;
/// a directory exclude also excludes everything below it.
pub(crate) fn glob_set(patterns: &[String], dir_suffix: bool) -> Result<Option<GlobSet>> {
    if patterns.is_empty() {
        return Ok(None);
    }
    let mut b = GlobSetBuilder::new();
    for p in patterns {
        let p = p.trim_start_matches("./");
        let base = if p.contains('/') {
            p.to_owned()
        } else {
            format!("**/{p}")
        };
        b.add(compile(&base)?);
        if dir_suffix && !base.ends_with("/**") {
            b.add(compile(&format!("{base}/**"))?);
        }
    }
    b.build()
        .map(Some)
        .map_err(|e| ToolError::InvalidInput(e.to_string()))
}

/// Walk options.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WalkOpts {
    /// Respect .gitignore, .ignore, and git excludes.
    pub gitignore: bool,
    /// Include dotfiles.
    pub hidden: bool,
    /// Apply the include/exclude globs to explicitly named files too (Glob); ripgrep-style
    /// search reads a named file regardless of filters (Grep, AstGrep).
    pub filter_named_files: bool,
}

impl Default for WalkOpts {
    fn default() -> Self {
        WalkOpts {
            gitignore: true,
            hidden: true,
            filter_named_files: false,
        }
    }
}

/// A walked file and its path relative to its target root.
#[derive(Clone, Debug)]
pub(crate) struct Found {
    pub path: PathBuf,
    pub rel: String,
}

fn rel_of(root: &Path, p: &Path) -> String {
    p.strip_prefix(root)
        .ok()
        .filter(|r| !r.as_os_str().is_empty())
        .unwrap_or(p)
        .to_string_lossy()
        .into_owned()
}

/// The ignore files of one directory.
struct IgnoreFiles {
    /// `.ignore`, `.gitignore`, `.git/info/exclude`, the stronger one first.
    rules: [Gitignore; 3],
    is_repository: bool,
}

/// The ignore rules a session with a view goes by. The `ignore` crate would open the files in the
/// host process and follow links, and what is missing from a listing would tell the lines of a
/// hidden file. Here a file counts only when the session sees it, and a link is none. The owner's
/// global excludes are not read.
struct SeenIgnores {
    access: FileAccess,
    known: Mutex<HashMap<PathBuf, Arc<IgnoreFiles>>>,
}

impl SeenIgnores {
    fn of(&self, dir: &Path) -> Arc<IgnoreFiles> {
        let mut known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(files) = known.get(dir) {
            return Arc::clone(files);
        }
        let rules = [".ignore", ".gitignore", ".git/info/exclude"].map(|name| {
            let Some(text) = self.access.read_unlinked(&dir.join(name)) else {
                return Gitignore::empty();
            };
            let mut rules = GitignoreBuilder::new(dir);
            for line in text.lines() {
                // A line git would not understand is no rule.
                let _ = rules.add_line(None, line);
            }
            rules.build().unwrap_or_else(|_| Gitignore::empty())
        });
        let files = Arc::new(IgnoreFiles {
            rules,
            is_repository: self.access.symlink_metadata(&dir.join(".git")).is_ok(),
        });
        known.insert(dir.to_path_buf(), Arc::clone(&files));
        files
    }

    /// Whether the entry at a real path is ignored. The nearest file with a rule for it decides,
    /// `.ignore` before `.gitignore` before the excludes; git's own files end at the repository.
    fn skips(&self, path: &Path, is_dir: bool) -> bool {
        let mut decided: [Option<bool>; 3] = [None; 3];
        let mut left_repository = false;
        for dir in path.ancestors().skip(1) {
            let files = self.of(dir);
            for (i, rules) in files.rules.iter().enumerate() {
                if decided[i].is_some() || (i > 0 && left_repository) {
                    continue;
                }
                decided[i] = match rules.matched(path, is_dir) {
                    Match::None => None,
                    Match::Ignore(_) => Some(true),
                    Match::Whitelist(_) => Some(false),
                };
            }
            left_repository |= files.is_repository;
        }
        decided.into_iter().flatten().next().unwrap_or(false)
    }
}

/// Every file under `spec`'s targets that passes their globs, the excludes, and every
/// `extra_includes` set, in walk order (sorted by name). Duplicate files are listed once. What the
/// session's sandbox hides is neither listed nor entered.
pub(crate) fn walk_files(
    tc: Option<&ToolContext>,
    spec: &PathSpec,
    opts: WalkOpts,
    extra_includes: &[GlobSet],
) -> Result<Vec<Found>> {
    if spec.targets.is_empty() {
        return Err(ToolError::Message(format!(
            "no such file or directory: {}",
            spec.missing.join(", ")
        )));
    }
    let excludes = glob_set(&spec.excludes, true)?;
    let wd = default_root(tc);
    let access = FileAccess::of(tc);
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for target in &spec.targets {
        let root = &target.root;
        // Symlinks are not followed below the root, so its real path leads to every entry's.
        let real_root = access
            .check_dir(root)
            .map_err(|e| ToolError::Message(sys::path_error("open", root, &e)))?;
        if access.is_file(root) {
            let name = root
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let rel = rel_of(&wd, root);
            let filtered_out = opts.filter_named_files
                && (!extra_includes
                    .iter()
                    .all(|inc| inc.is_match(&name) || inc.is_match(&rel))
                    || excludes
                        .as_ref()
                        .is_some_and(|ex| ex.is_match(&name) || ex.is_match(&rel)));
            if !filtered_out && seen.insert(root.clone()) {
                out.push(Found {
                    path: root.clone(),
                    rel,
                });
            }
            continue;
        }
        let include = match &target.glob {
            Some(g) => glob_set(std::slice::from_ref(g), false)?,
            None => None,
        };
        let gitignore = opts.gitignore;
        let seen_ignores = (gitignore && access.view().is_some()).then(|| SeenIgnores {
            access: access.clone(),
            known: Mutex::default(),
        });
        let by_crate = gitignore && seen_ignores.is_none();
        let ex = excludes.clone();
        let (r, wd2) = (root.clone(), wd.clone());
        let view = access
            .view()
            .filter(|v| !v.uniform_below(&real_root))
            .cloned();
        let walker = WalkBuilder::new(root)
            .git_ignore(by_crate)
            .git_exclude(by_crate)
            .git_global(by_crate)
            .ignore(by_crate)
            .parents(by_crate)
            .require_git(false)
            .hidden(!opts.hidden)
            .sort_by_file_name(std::cmp::Ord::cmp)
            .filter_entry(move |e| {
                let name = e.file_name();
                if name == ".git" {
                    return false;
                }
                let is_dir = e.file_type().is_some_and(|t| t.is_dir());
                if e.depth() > 0 && (view.is_some() || seen_ignores.is_some()) {
                    let real = real_root.join(rel_of(&r, e.path()));
                    if view.as_ref().is_some_and(|v| !v.shows(&real))
                        || seen_ignores
                            .as_ref()
                            .is_some_and(|s| s.skips(&real, is_dir))
                    {
                        return false;
                    }
                }
                if gitignore && is_dir && (name == "node_modules" || name == "vendor") {
                    return false;
                }
                match &ex {
                    Some(set) if e.depth() > 0 => {
                        !set.is_match(rel_of(&r, e.path())) && !set.is_match(rel_of(&wd2, e.path()))
                    }
                    _ => true,
                }
            })
            .build();
        for entry in walker.flatten() {
            if !entry.file_type().is_some_and(|t| t.is_file()) {
                continue;
            }
            let rel = rel_of(root, entry.path());
            if include.as_ref().is_some_and(|inc| !inc.is_match(&rel)) {
                continue;
            }
            if !extra_includes.iter().all(|inc| inc.is_match(&rel)) {
                continue;
            }
            let path = entry.into_path();
            if seen.insert(path.clone()) {
                out.push(Found { path, rel });
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::test_support::TestDir;

    #[test]
    fn spec_and_walk() {
        let d = TestDir::new("walk");
        d.write("src/a.rs", "");
        d.write("src/gen/b.rs", "");
        d.write("src/c.txt", "");
        d.write(".hidden/d.rs", "");
        d.write("ignored.rs", "");
        d.write(".gitignore", "ignored.rs\n");
        let tc = d.tc();
        let spec = parse_paths(Some(&tc), "src;!gen");
        assert_eq!(spec.targets.len(), 1);
        let only_rs = glob_set(&["*.rs".into()], false)
            .expect("glob")
            .expect("set");
        let names = |spec: &PathSpec, o: WalkOpts| -> Vec<String> {
            walk_files(Some(&tc), spec, o, std::slice::from_ref(&only_rs))
                .expect("walk")
                .into_iter()
                .map(|f| f.rel)
                .collect()
        };
        assert_eq!(names(&spec, WalkOpts::default()), ["a.rs"]);
        let all = parse_paths(Some(&tc), "");
        assert_eq!(
            names(&all, WalkOpts::default()),
            [".hidden/d.rs", "src/a.rs", "src/gen/b.rs"]
        );
        let no_ignore = WalkOpts {
            gitignore: false,
            ..WalkOpts::default()
        };
        assert!(names(&all, no_ignore).contains(&"ignored.rs".into()));
        let no_hidden = WalkOpts {
            hidden: false,
            ..WalkOpts::default()
        };
        assert!(!names(&all, no_hidden).contains(&".hidden/d.rs".into()));
        let globbed = parse_paths(Some(&tc), "src/**/*.rs");
        assert_eq!(globbed.targets[0].glob.as_deref(), Some("**/*.rs"));
        assert_eq!(names(&globbed, WalkOpts::default()), ["a.rs", "gen/b.rs"]);
    }

    // Ported from omp v18.0.5 `test/tools/glob-validate-paths.test.ts` ("delimited path expansion").
    fn delimited_fixture() -> TestDir {
        let d = TestDir::new("delimited-paths");
        d.write("apps/a.txt", "apps\n");
        d.write("packages/b.txt", "packages\n");
        std::fs::create_dir_all(d.path("src")).expect("src");
        d.write("folder with spaces/file.txt", "spaces\n");
        d
    }

    fn split(d: &TestDir, entry: &str) -> Option<Vec<String>> {
        split_delimited_path_entry(Some(&d.tc()), entry)
    }

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn splits_comma_semicolon_and_space_lists_when_parts_resolve() {
        let d = delimited_fixture();
        let want = Some(strings(&["apps/a.txt", "packages/b.txt"]));
        assert_eq!(split(&d, "apps/a.txt, packages/b.txt"), want);
        assert_eq!(split(&d, "apps/a.txt;packages/b.txt"), want);
        assert_eq!(split(&d, "apps/a.txt packages/b.txt"), want);
    }

    #[test]
    fn keeps_an_existing_path_with_spaces_intact() {
        let d = delimited_fixture();
        assert_eq!(split(&d, "folder with spaces/file.txt"), None);
        assert_eq!(
            expand_delimited_path_entries(Some(&d.tc()), &["folder with spaces/file.txt".into()]),
            ["folder with spaces/file.txt"]
        );
    }

    #[test]
    fn does_not_split_commas_inside_brace_globs() {
        let d = delimited_fixture();
        assert_eq!(split(&d, "src/{a,b}.txt"), None);
        assert_eq!(
            split(&d, "src/{a,b}.txt, packages/b.txt"),
            Some(strings(&["src/{a,b}.txt", "packages/b.txt"]))
        );
    }

    #[test]
    fn does_not_split_backslash_escaped_delimiters() {
        let d = delimited_fixture();
        assert_eq!(split(&d, "apps/a.txt\\,packages/b.txt"), None);
        assert_eq!(split(&d, "apps/a.txt\\;packages/b.txt"), None);
        assert_eq!(
            split(&d, "folder\\ with\\ spaces/file.txt packages/b.txt"),
            None
        );
    }

    #[test]
    fn strong_delimiters_split_leniently_whitespace_conservatively() {
        let d = delimited_fixture();
        let want = Some(strings(&["missing.txt", "packages/b.txt"]));
        assert_eq!(split(&d, "missing.txt, packages/b.txt"), want);
        assert_eq!(split(&d, "missing.txt;packages/b.txt"), want);
        assert_eq!(split(&d, "missing.txt packages/b.txt"), None);
    }

    #[test]
    fn cleans_trailing_strong_delimiters_and_keeps_glob_entries() {
        let d = delimited_fixture();
        let tc = d.tc();
        assert_eq!(
            expand_delimited_path_entries(Some(&tc), &["apps/a.txt,".into()]),
            ["apps/a.txt"]
        );
        assert_eq!(
            expand_delimited_path_entries(Some(&tc), &["apps/**/*.txt, packages/**/*.txt".into()]),
            ["apps/**/*.txt", "packages/**/*.txt"]
        );
    }

    #[test]
    fn splits_a_semicolon_list_longer_than_name_max() {
        let d = delimited_fixture();
        let names: Vec<String> = (0..20)
            .map(|i| format!("enametoolong-probe-{i:02}.txt"))
            .collect();
        for n in &names {
            d.write(n, "needle\n");
        }
        let joined = names.join("; ");
        assert!(joined.len() > 255);
        assert_eq!(split(&d, &joined), Some(names.clone()));
        assert_eq!(
            expand_delimited_path_entries(Some(&d.tc()), &[joined]),
            names
        );
    }

    #[test]
    fn json_arrays_quotes_and_bracket_literals() {
        let d = delimited_fixture();
        d.write("apps/[id]/page.tsx", "x\n");
        let tc = d.tc();
        let spec = parse_paths(Some(&tc), r#"["apps/", "packages/"]"#);
        assert_eq!(spec.targets.len(), 2);
        let spec = parse_paths(Some(&tc), "\"packages/\"");
        assert_eq!(spec.targets[0].root, d.path("packages/"));
        let spec = parse_paths(Some(&tc), "apps/[id]/page.tsx");
        assert_eq!(
            (spec.targets[0].glob.as_deref(), spec.missing.len()),
            (None, 0)
        );
        let spec = parse_paths(Some(&tc), "missing.txt, packages/b.txt");
        assert_eq!(spec.missing, ["missing.txt"]);
        assert_eq!(
            spec.missing_note().as_deref(),
            Some("Skipped missing paths: missing.txt")
        );
        assert_eq!(search_base("/*.rs"), "/");
        assert_eq!(search_base("src/*.rs"), "src");
        assert_eq!(search_base("*.rs"), ".");

        // Path-scoped include globs match explicit named files when filter_named_files=true.
        let inc = glob_set(&["packages/*.txt".into()], false)
            .expect("glob")
            .expect("set");
        let single = parse_paths(Some(&tc), "packages/b.txt");
        let found = walk_files(
            Some(&tc),
            &single,
            WalkOpts {
                filter_named_files: true,
                ..WalkOpts::default()
            },
            std::slice::from_ref(&inc),
        )
        .expect("walk");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].rel, "packages/b.txt");
    }
}
