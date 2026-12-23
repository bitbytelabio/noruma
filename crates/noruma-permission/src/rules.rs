//! Permission rule parsing and input-aware pattern matching.
//!
//! Supported rule forms:
//! - `*` — matches any tool regardless of arguments.
//! - `Tool` or `mcp__server__*` — glob match on tool name, regardless of arguments.
//! - `Tool(pattern)` — glob match on tool name **and** input-aware match of `pattern` against
//!   the tool's target (shell command, normalized file path(s), URL/domain, action, or raw JSON).
//!
//! Malformed rules (e.g. `Bash(unclosed`, `Bash()`, `(Bash)`) never match (fail-closed).
//!
//! Where an argument can be read in more than one way, a deny rule matches if any reading does and
//! an allow rule only if every reading does.

use std::path::{Component, Path, PathBuf};

use serde_json::Value;
use serde_json::value::RawValue;

use crate::shell_input::ShellInput;
use crate::shell_words;
use crate::web;

/// A parsed permission rule from `allowed` or `disallowed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedRule<'a> {
    /// Tool-name pattern (exact name or wildcard glob such as `mcp__ida__*` or `*`).
    pub tool_pattern: &'a str,
    /// Optional argument constraint extracted from `Tool(pattern)`.
    pub arg_pattern: Option<&'a str>,
}

impl<'a> ParsedRule<'a> {
    /// Parses a rule string. Returns `None` for empty or malformed rules (fail-closed).
    #[must_use]
    pub fn parse(raw: &'a str) -> Option<Self> {
        let s = raw.trim();
        if s.is_empty() {
            return None;
        }
        match s.find('(') {
            None => {
                if s.contains(')') {
                    return None;
                }
                Some(Self {
                    tool_pattern: s,
                    arg_pattern: None,
                })
            }
            Some(0) => None,
            Some(open) => {
                if !s.ends_with(')') {
                    return None;
                }
                let tool = s[..open].trim();
                let arg = s[open + 1..s.len() - 1].trim();
                if tool.is_empty() || arg.is_empty() || tool.contains(')') {
                    return None;
                }
                Some(Self {
                    tool_pattern: tool,
                    arg_pattern: Some(arg),
                })
            }
        }
    }

    /// Returns `true` when `tool_pattern` matches `tool_name` or optional `alias`.
    #[must_use]
    pub fn matches_tool(&self, tool_name: &str, alias: Option<&str>) -> bool {
        glob_match(self.tool_pattern, tool_name)
            || alias.is_some_and(|a| glob_match(self.tool_pattern, a))
    }
}

/// Evaluates whether any rule in `rules` denies this tool call.
///
/// - Any unparameterized rule matching `tool_name` (or `alias`) denies immediately.
/// - For shell tools, parameterized rules check the full command and every command it runs:
///   split segments, subcommands inside `$(...)` / backticks, and what wrappers such as `sudo`,
///   `xargs` or `bash -c` run, whatever the quoting.
/// - For multi-file tools (`apply_patch`, hashline `Edit`, multi-path `Glob`/`Grep`/`Ast*`),
///   any single denied target denies the whole call; if parameterized deny rules apply to a
///   patch and no paths can be extracted, fails closed (denies). A directory is the target it
///   is named as: a rule for files below it does not match.
/// - Paths match by their name and by the file a symlink leads to.
#[must_use]
pub fn matches_any_deny(
    rules: &[String],
    tool_name: &str,
    alias: Option<&str>,
    input: Option<&RawValue>,
    working_dir: &str,
) -> bool {
    let mut param_patterns: Vec<&str> = Vec::new();
    for raw in rules {
        let Some(rule) = ParsedRule::parse(raw) else {
            continue;
        };
        if !rule.matches_tool(tool_name, alias) {
            continue;
        }
        match rule.arg_pattern {
            None | Some("*") => return true,
            Some(p) => param_patterns.push(p),
        }
    }
    if param_patterns.is_empty() {
        return false;
    }
    let any_pattern = |hit: &dyn Fn(&str) -> bool| param_patterns.iter().any(|p| hit(p));

    match classify_tool(tool_name) {
        ToolKind::ShellCommand => extract_string_field(input, &["command"])
            .is_some_and(|cmd| shell_denied(&cmd, &param_patterns)),
        ToolKind::ShellSend => shell_send_input(input)
            .is_some_and(|sent| shell_denied(&sent.to_typed_text(), &param_patterns)),
        ToolKind::ReadPath => {
            extract_string_field(input, &["file_path", "path"]).is_some_and(|raw| {
                split_path_list(&raw)
                    .iter()
                    .flat_map(|p| read_targets(p, working_dir))
                    .any(|p| any_pattern(&|pat| path_denied(pat, &p, working_dir)))
            })
        }
        ToolKind::SinglePath => extract_string_field(input, &["file_path", "path"])
            .is_some_and(|p| any_pattern(&|pat| path_denied(pat, &p, working_dir))),
        ToolKind::Edit => {
            let paths = edit_paths(tool_name, input);
            // Fail closed when a deny rule targets file paths on a patch whose headers cannot be
            // extracted (e.g. malformed or obfuscated patch text).
            paths.is_empty()
                || paths
                    .iter()
                    .any(|p| any_pattern(&|pat| path_denied(pat, p, working_dir)))
        }
        ToolKind::PathList => extract_path_list(input, working_dir)
            .iter()
            .flat_map(|t| split_path_list(t))
            .filter(|t| !t.starts_with('!'))
            .any(|t| any_pattern(&|pat| path_denied(pat, &t, working_dir))),
        ToolKind::WebFetch => extract_string_field(input, &["url"])
            .is_some_and(|url| any_pattern(&|pat| web::denies(pat, &url))),
        ToolKind::Action => extract_string_field(input, &["action"])
            .is_some_and(|action| any_pattern(&|pat| glob_match(pat, &action))),
        ToolKind::RawJson => {
            let Some(raw) = input.map(RawValue::get) else {
                return false;
            };
            // The same input without spaces, and with `\u0072m` written as `rm`.
            let plain = serde_json::from_str::<Value>(raw).map(|v| v.to_string());
            any_pattern(&|pat| {
                glob_match(pat, raw) || plain.as_ref().is_ok_and(|p| glob_match(pat, p))
            })
        }
    }
}

/// Evaluates whether `rules` allow this tool call.
///
/// - Any unparameterized rule matching `tool_name` (or `alias`) allows immediately.
/// - `Tool(*)` matches any invocation of `Tool` (even with empty/complex arguments).
/// - For shell tools with narrow patterns, unquoted shell metacharacters (`$(`, backticks,
///   redirections, background `&`, subshells) are rejected (fail-closed), and **every**
///   top-level command segment must match at least one allow rule.
/// - For multi-file tools, at least one target path must be extracted and **every** path must
///   match at least one allow rule.
/// - A path must match by its name and, when it leads through a symlink, by the real file.
/// - A URL two parsers may read differently is never allowed by a pattern that names a URL.
#[must_use]
pub fn matches_any_allow(
    rules: &[String],
    tool_name: &str,
    alias: Option<&str>,
    input: Option<&RawValue>,
    working_dir: &str,
) -> bool {
    let mut param_patterns: Vec<&str> = Vec::new();
    for raw in rules {
        let Some(rule) = ParsedRule::parse(raw) else {
            continue;
        };
        if !rule.matches_tool(tool_name, alias) {
            continue;
        }
        match rule.arg_pattern {
            None | Some("*") => return true,
            Some(p) => param_patterns.push(p),
        }
    }
    if param_patterns.is_empty() {
        return false;
    }
    let any_pattern = |hit: &dyn Fn(&str) -> bool| param_patterns.iter().any(|p| hit(p));
    let all_paths = |paths: &[String], covers: &dyn Fn(&str, &str) -> bool| {
        !paths.is_empty() && paths.iter().all(|p| any_pattern(&|pat| covers(pat, p)))
    };

    match classify_tool(tool_name) {
        ToolKind::ShellCommand => extract_string_field(input, &["command"])
            .is_some_and(|cmd| shell_allowed(&cmd, &param_patterns)),
        ToolKind::ShellSend => shell_send_input(input).is_some_and(|sent| {
            types_plain_text(&sent) && shell_allowed(&sent.to_typed_text(), &param_patterns)
        }),
        ToolKind::ReadPath => {
            extract_string_field(input, &["file_path", "path"]).is_some_and(|raw| {
                all_paths(&read_paths(&raw, working_dir), &|pat, p| {
                    path_allowed(pat, p, working_dir)
                })
            })
        }
        ToolKind::SinglePath => extract_string_field(input, &["file_path", "path"])
            .is_some_and(|p| any_pattern(&|pat| path_allowed(pat, &p, working_dir))),
        ToolKind::Edit => all_paths(&edit_paths(tool_name, input), &|pat, p| {
            path_allowed(pat, p, working_dir)
        }),
        ToolKind::PathList => {
            let targets: Vec<String> = extract_path_list(input, working_dir)
                .iter()
                .flat_map(|t| path_list_readings(t, working_dir))
                .filter(|t| !t.starts_with('!'))
                .collect();
            all_paths(&targets, &|pat, t| target_allowed(pat, t, working_dir))
        }
        ToolKind::WebFetch => extract_string_field(input, &["url"])
            .is_some_and(|url| any_pattern(&|pat| web::allows(pat, &url))),
        ToolKind::Action => extract_string_field(input, &["action"])
            .is_some_and(|action| any_pattern(&|pat| glob_match(pat, &action))),
        ToolKind::RawJson => {
            let Some(raw) = input.map(RawValue::get) else {
                return false;
            };
            any_pattern(&|pat| {
                glob_match(pat, raw) && !(pat.contains("://") && has_ambiguous_url(raw, pat))
            })
        }
    }
}

/// Whether the WebFetch rules that let a request to `first` pass cover a redirect to `next`, too:
/// no deny rule may match it, and when an allow rule covers `first`, one must cover `next`.
#[must_use]
pub fn covers_redirect(allowed: &[String], disallowed: &[String], first: &str, next: &str) -> bool {
    let input = |url: &str| {
        serde_json::value::to_raw_value(&serde_json::json!({ "url": url }))
            .expect("a string map serializes")
    };
    let (first, next) = (input(first), input(next));
    let allows = |url: &RawValue| matches_any_allow(allowed, "WebFetch", None, Some(url), "");
    !matches_any_deny(disallowed, "WebFetch", None, Some(&next), "")
        && (!allows(&first) || allows(&next))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolKind {
    ShellCommand,
    ShellSend,
    ReadPath,
    SinglePath,
    Edit,
    PathList,
    WebFetch,
    Action,
    RawJson,
}

fn classify_tool(tool_name: &str) -> ToolKind {
    match tool_name {
        "Bash" | "shell_open" | "Monitor" => ToolKind::ShellCommand,
        "shell_send" => ToolKind::ShellSend,
        "Read" => ToolKind::ReadPath,
        "Write" | "MultiEdit" | "NotebookEdit" => ToolKind::SinglePath,
        "Edit" | "apply_patch" => ToolKind::Edit,
        "Glob" | "Grep" | "AstGrep" | "AstEdit" | "Find" => ToolKind::PathList,
        "WebFetch" => ToolKind::WebFetch,
        "Debug" | "Browser" => ToolKind::Action,
        _ => ToolKind::RawJson,
    }
}

fn parse_input_obj(input: Option<&RawValue>) -> Option<serde_json::Map<String, Value>> {
    let raw = input?.get();
    match serde_json::from_str::<Value>(raw).ok()? {
        Value::Object(m) => Some(m),
        _ => None,
    }
}

fn extract_string_field(input: Option<&RawValue>, keys: &[&str]) -> Option<String> {
    let obj = parse_input_obj(input)?;
    for key in keys {
        if let Some(s) = obj.get(*key).and_then(Value::as_str)
            && !s.trim().is_empty()
        {
            return Some(s.to_owned());
        }
    }
    None
}

fn shell_send_input(input: Option<&RawValue>) -> Option<ShellInput> {
    serde_json::from_str(input?.get()).ok()
}

/// Whether `sent` is text and Enter alone: other keys and control bytes recall, complete or edit
/// a line, so [`ShellInput::to_typed_text`] may not be all that runs.
fn types_plain_text(sent: &ShellInput) -> bool {
    let plain = |bytes: &[u8]| {
        bytes
            .iter()
            .all(|b| !b.is_ascii_control() || matches!(b, b'\r' | b'\n'))
    };
    let unpasted = ShellInput {
        paste: String::new(),
        ..sent.clone()
    };
    plain(sent.paste.as_bytes()) && unpasted.to_bytes().is_ok_and(|b| plain(&b))
}

fn shell_denied(cmd: &str, patterns: &[&str]) -> bool {
    let hit = |line: &str| patterns.iter().any(|p| match_command_pattern(p, line));
    let parsed = parse_shell_command(cmd);
    hit(cmd)
        || parsed.too_deep
        || parsed
            .segments
            .iter()
            .chain(&parsed.subcommands)
            .any(|s| hit(s) || shell_words::any_run(s, &hit))
}

fn shell_allowed(cmd: &str, patterns: &[&str]) -> bool {
    let parsed = parse_shell_command(cmd);
    !parsed.has_unsafe
        && !parsed.segments.is_empty()
        && parsed.segments.iter().all(|seg| {
            patterns.iter().any(|p| {
                match_command_pattern(p, seg)
                    && !(p.contains("://") && web::has_ambiguous_url(seg, p))
            })
        })
}

/// Whether a string anywhere in the JSON text `raw` holds an ambiguous URL.
fn has_ambiguous_url(raw: &str, pattern: &str) -> bool {
    fn walk(v: &Value, pattern: &str) -> bool {
        match v {
            Value::String(s) => web::has_ambiguous_url(s, pattern),
            Value::Array(items) => items.iter().any(|v| walk(v, pattern)),
            Value::Object(m) => m.values().any(|v| walk(v, pattern)),
            _ => false,
        }
    }
    serde_json::from_str(raw).is_ok_and(|v| walk(&v, pattern))
}

/// `path`, or the entries of `paths`, each possibly a list itself; the working directory when
/// neither names a target.
fn extract_path_list(input: Option<&RawValue>, working_dir: &str) -> Vec<String> {
    let obj = parse_input_obj(input).unwrap_or_default();
    let mut targets: Vec<String> = Vec::new();
    for key in ["path", "file_path", "paths"] {
        match obj.get(key) {
            Some(Value::String(s)) => targets.push(s.clone()),
            Some(Value::Array(items)) => {
                targets.extend(items.iter().filter_map(Value::as_str).map(str::to_owned));
            }
            _ => {}
        }
    }
    let named = targets
        .iter()
        .flat_map(|t| split_path_list(t))
        .any(|t| !t.starts_with('!'));
    if !named && !working_dir.is_empty() {
        targets.push(working_dir.to_owned());
    }
    targets.retain(|t| !t.trim().is_empty());
    targets
}

/// Every path a tool may read from `raw`: the whole, and the items of a JSON array or of a list
/// separated by `;`, `,` or spaces (tools split it when the whole names no file).
fn split_path_list(raw: &str) -> Vec<String> {
    let unquote = |s: &str| {
        let s = s.trim();
        s.strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(s)
            .to_owned()
    };
    let whole = raw.trim();
    if whole.starts_with('[')
        && let Ok(items) = serde_json::from_str::<Vec<String>>(whole)
    {
        return items.iter().flat_map(|i| split_path_list(i)).collect();
    }
    let mut out = vec![unquote(whole)];
    let mut depth = 0usize;
    let parts = whole.split(|c: char| {
        match c {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        depth == 0 && (matches!(c, ';' | ',') || c.is_whitespace())
    });
    out.extend(parts.map(unquote));
    // `;` always separates, and its items may hold spaces.
    out.extend(whole.split(';').map(unquote));
    out.retain(|p| !p.is_empty());
    out.dedup();
    out
}

/// [`split_path_list`] for allow rules: a path that exists as a whole is no list.
fn path_list_readings(raw: &str, working_dir: &str) -> Vec<String> {
    let mut readings = split_path_list(raw);
    if readings.len() > 1 {
        if resolve_path(&readings[0], working_dir).exists() {
            readings.truncate(1);
        } else if raw.contains(';') {
            // The whole is never one path.
            readings.remove(0);
        }
    }
    readings
}

/// The paths Read opens for `raw`, without line selectors. It takes `raw` for a list only when `;`
/// separates it, some part between commas exists or every part between spaces does; otherwise a
/// comma in the selector or a space in a name separates nothing.
fn read_paths(raw: &str, working_dir: &str) -> Vec<String> {
    let exists = |part: &str| {
        let part = part.trim().trim_matches('"');
        !part.is_empty() && resolve_path(&search_root(part).0, working_dir).exists()
    };
    let is_list = raw.trim_start().starts_with('[')
        || raw.contains(';')
        || (raw.contains(',') && raw.split(',').any(exists))
        || raw.split_whitespace().all(exists);
    if !is_list {
        return vec![strip_read_selector(raw).to_owned()];
    }
    path_list_readings(raw, working_dir)
        .iter()
        .map(|p| strip_read_selector(p).to_owned())
        .collect()
}

/// What Read opens for `raw`: the path without its line selector, and the archive or database
/// file of `archive.zip/member` and `db.sqlite:table`.
fn read_targets(raw: &str, working_dir: &str) -> Vec<String> {
    let mut out = vec![raw.to_owned(), strip_read_selector(raw).to_owned()];
    if let Some((db, _)) = out[1].rsplit_once(':') {
        out.push(db.to_owned());
    }
    let mut container = resolve_path(&out[1], working_dir);
    while container.pop() {
        if container.is_file() {
            out.push(container.to_string_lossy().into_owned());
        }
    }
    out
}

/// Files an `Edit` or `apply_patch` call touches: the `file_path` of replace mode and the headers
/// of a patch in `input`, whichever fields the call carries.
fn edit_paths(tool_name: &str, input: Option<&RawValue>) -> Vec<String> {
    let mut out = Vec::new();
    if tool_name == "Edit" {
        out.extend(extract_string_field(input, &["file_path", "path"]));
    }
    if let Some(patch) = extract_string_field(input, &["input"]) {
        out.extend(if tool_name == "apply_patch" {
            extract_apply_patch_paths(&patch)
        } else {
            extract_hashline_paths(&patch)
        });
    }
    out
}

fn extract_apply_patch_paths(patch: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in patch.lines() {
        let trimmed = line.trim();
        for prefix in [
            "*** Add File:",
            "*** Update File:",
            "*** Delete File:",
            "*** Move to:",
        ] {
            if let Some(rest) = trimmed.strip_prefix(prefix) {
                let p = rest.trim();
                if !p.is_empty() {
                    out.push(p.to_owned());
                }
            }
        }
    }
    out
}

fn extract_hashline_paths(patch: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in patch.lines() {
        let line = line.trim();
        let named = if let Some(inner) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            strip_hash_tag(inner)
        } else if let Some(dest) = line
            .strip_prefix("MV")
            .filter(|d| d.starts_with([' ', '\t', '"', '\'']))
        {
            dest
        } else {
            continue;
        };
        for reading in [named, strip_patch_noise(named)] {
            let path = unquote_path(reading);
            if !path.is_empty() && out.last().is_none_or(|last| last != path) {
                out.push(path.to_owned());
            }
        }
    }
    out
}

fn unquote_path(raw: &str) -> &str {
    let raw = raw.trim();
    ['"', '\'']
        .iter()
        .find_map(|q| raw.strip_prefix(*q)?.strip_suffix(*q))
        .unwrap_or(raw)
        .trim()
}

/// Removes the `#TAG` of a hashline header.
fn strip_hash_tag(header: &str) -> &str {
    match header.rsplit_once('#') {
        Some((path, tag))
            if tag.trim().len() == 4 && tag.trim().bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            path
        }
        _ => header,
    }
}

/// Removes the `*** Update File:` wording the Edit tool ignores in front of a path.
fn strip_patch_noise(path: &str) -> &str {
    let path = unquote_path(path);
    let bare = path.trim_start_matches(['*', ' ']);
    match bare.split_once(':') {
        Some((words, rest))
            if ["update", "add", "delete", "move"]
                .iter()
                .any(|w| words.trim().to_ascii_lowercase().starts_with(w)) =>
        {
            rest.trim_start_matches(['*', ' '])
        }
        _ => bare,
    }
}

// ---------------------------------------------------------------- Shell command parsing

/// Substitutions inside substitutions followed; a command nested deeper is not analyzed.
const MAX_SHELL_NESTING: usize = 32;

pub(crate) struct ParsedShell {
    pub(crate) segments: Vec<String>,
    pub(crate) subcommands: Vec<String>,
    has_unsafe: bool,
    /// Nested beyond [`MAX_SHELL_NESTING`]: `subcommands` is incomplete.
    pub(crate) too_deep: bool,
}

pub(crate) fn parse_shell_command(cmd: &str) -> ParsedShell {
    parse_nested_shell(cmd, 0)
}

fn parse_nested_shell(cmd: &str, depth: usize) -> ParsedShell {
    let bytes = cmd.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut seg_start = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut segments = Vec::new();
    let mut subcommands = Vec::new();
    let mut has_unsafe = false;
    let mut too_deep = false;
    let mut nested = |inner: &str| {
        let inner = inner.trim();
        if inner.is_empty() {
            return;
        }
        subcommands.push(inner.to_owned());
        if depth >= MAX_SHELL_NESTING {
            too_deep = true;
            return;
        }
        let parsed = parse_nested_shell(inner, depth + 1);
        too_deep |= parsed.too_deep;
        subcommands.extend(parsed.segments.into_iter().filter(|s| s != inner));
        subcommands.extend(parsed.subcommands);
    };

    let push_seg = |start: usize, end: usize, out: &mut Vec<String>| {
        let s = cmd[start..end].trim();
        if !s.is_empty() {
            out.push(s.to_owned());
        }
    };

    while i < len {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if b == b'\\' {
            i = (i + 2).min(len);
            continue;
        }
        if in_double {
            if b == b'"' {
                in_double = false;
                i += 1;
                continue;
            }
            if b == b'`' {
                has_unsafe = true;
                if let Some((inner, next_i)) = extract_backtick(cmd, i) {
                    nested(&inner);
                    i = next_i;
                    continue;
                }
            } else if b == b'$' && i + 1 < len && bytes[i + 1] == b'(' {
                has_unsafe = true;
                if let Some((inner, next_i)) = extract_dollar_paren(cmd, i) {
                    nested(&inner);
                    i = next_i;
                    continue;
                }
            }
            i += 1;
            continue;
        }

        // Unquoted context
        match b {
            b'\'' => {
                in_single = true;
                i += 1;
            }
            b'"' => {
                in_double = true;
                i += 1;
            }
            // In `$'…'` a backslash escapes the quote.
            b'$' if bytes.get(i + 1) == Some(&b'\'') => match skip_ansi_c_string(bytes, i + 2) {
                Some(next_i) => i = next_i,
                None => {
                    has_unsafe = true;
                    i = len;
                }
            },
            // A comment ends with its line; quotes in it mean nothing.
            b'#' if i == seg_start || bytes[i - 1].is_ascii_whitespace() => {
                i = next_newline(bytes, i);
            }
            b'`' => {
                has_unsafe = true;
                if let Some((inner, next_i)) = extract_backtick(cmd, i) {
                    nested(&inner);
                    i = next_i;
                } else {
                    i += 1;
                }
            }
            b'$' if i + 1 < len && bytes[i + 1] == b'(' => {
                has_unsafe = true;
                if let Some((inner, next_i)) = extract_dollar_paren(cmd, i) {
                    nested(&inner);
                    i = next_i;
                } else {
                    i += 2;
                }
            }
            b'<' | b'>' => {
                has_unsafe = true;
                if i + 1 < len && bytes[i + 1] == b'(' {
                    if let Some((inner, next_i)) = extract_paren_group(cmd, i + 1) {
                        nested(&inner);
                        i = next_i;
                    } else {
                        i += 2;
                    }
                } else {
                    i += 1;
                }
            }
            b'(' | b')' => {
                has_unsafe = true;
                push_seg(seg_start, i, &mut segments);
                i += 1;
                seg_start = i;
            }
            b'{' if cmd[seg_start..i].trim().is_empty() => {
                has_unsafe = true;
                i += 1;
            }
            b';' | b'\n' => {
                push_seg(seg_start, i, &mut segments);
                i += 1;
                seg_start = i;
            }
            b'&' => {
                if i + 1 < len && bytes[i + 1] == b'&' {
                    push_seg(seg_start, i, &mut segments);
                    i += 2;
                    seg_start = i;
                } else {
                    // Single `&` backgrounds the preceding command and starts another.
                    has_unsafe = true;
                    push_seg(seg_start, i, &mut segments);
                    i += 1;
                    seg_start = i;
                }
            }
            b'|' => {
                push_seg(seg_start, i, &mut segments);
                if i + 1 < len && bytes[i + 1] == b'|' {
                    i += 2;
                } else {
                    i += 1;
                }
                seg_start = i;
            }
            _ => {
                i += 1;
            }
        }
    }
    if in_single || in_double {
        // Unterminated quotes are unsafe to auto-allow.
        has_unsafe = true;
    }
    push_seg(seg_start, len, &mut segments);

    ParsedShell {
        segments,
        subcommands,
        has_unsafe,
        too_deep,
    }
}

/// Index after the closing quote of a `$'…'` string whose text starts at `i`.
fn skip_ansi_c_string(bytes: &[u8], mut i: usize) -> Option<usize> {
    loop {
        match bytes.get(i)? {
            b'\'' => return Some(i + 1),
            b'\\' => i += 2,
            _ => i += 1,
        }
    }
}

/// Index of the next newline at or after `i`, or the end.
fn next_newline(bytes: &[u8], i: usize) -> usize {
    bytes[i..]
        .iter()
        .position(|&b| b == b'\n')
        .map_or(bytes.len(), |n| i + n)
}

fn extract_backtick(s: &str, start: usize) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    let mut i = start + 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i = (i + 2).min(bytes.len());
            continue;
        }
        if bytes[i] == b'`' {
            return Some((s[start + 1..i].to_owned(), i + 1));
        }
        i += 1;
    }
    None
}

fn extract_dollar_paren(s: &str, start: usize) -> Option<(String, usize)> {
    extract_paren_group(s, start + 1)
}

fn extract_paren_group(s: &str, open_idx: usize) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    if bytes.get(open_idx) != Some(&b'(') {
        return None;
    }
    let mut depth = 1usize;
    let mut i = open_idx + 1;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if b == b'\\' {
            i = (i + 2).min(bytes.len());
            continue;
        }
        if in_double {
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' => in_single = true,
            b'"' => in_double = true,
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((s[open_idx + 1..i].to_owned(), i + 1));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn match_command_pattern(pattern: &str, command: &str) -> bool {
    let pat = pattern.trim();
    let cmd = command.trim();
    if pat.is_empty() || cmd.is_empty() {
        return false;
    }
    if pat == "*" {
        return true;
    }
    // Claude Code legacy prefix form: `git:*` matches `git` and `git <args>` (not `gitk`).
    if let Some(prefix) = pat.strip_suffix(":*") {
        if prefix.is_empty() {
            return true;
        }
        return cmd == prefix
            || cmd
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.starts_with(char::is_whitespace));
    }
    glob_match(pat, cmd)
}

// ---------------------------------------------------------------- Path normalization & matching

/// Strips Read line/raw selectors (`:1-50`, `:5-9,20-30`, `:raw`, `:raw:1-10`, `:1-10:raw`).
fn strip_read_selector(raw: &str) -> &str {
    let mut cur = raw.trim();
    for _ in 0..2 {
        let Some((head, tail)) = cur.rsplit_once(':') else {
            break;
        };
        if head.is_empty() {
            break;
        }
        if tail.eq_ignore_ascii_case("raw") || is_line_range_list(tail) {
            cur = head;
        } else {
            break;
        }
    }
    cur
}

fn is_line_range_list(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    s.split(',').all(is_line_range_chunk)
}

fn is_line_range_chunk(chunk: &str) -> bool {
    if chunk.is_empty() {
        return false;
    }
    if let Some(tail) = chunk.strip_prefix('-') {
        return !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit());
    }
    let s = chunk
        .strip_prefix('L')
        .or_else(|| chunk.strip_prefix('l'))
        .unwrap_or(chunk);
    let digits_end = s
        .bytes()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(s.len());
    if digits_end == 0 {
        return false;
    }
    let rest = &s[digits_end..];
    if rest.is_empty() {
        return true;
    }
    let rhs = if let Some(r) = rest.strip_prefix("..") {
        r
    } else if let Some(r) = rest.strip_prefix('-').or_else(|| rest.strip_prefix('+')) {
        r
    } else {
        return false;
    };
    if rhs.is_empty() {
        return !rest.starts_with('+');
    }
    let rhs = rhs
        .strip_prefix('L')
        .or_else(|| rhs.strip_prefix('l'))
        .unwrap_or(rhs);
    !rhs.is_empty() && rhs.bytes().all(|b| b.is_ascii_digit())
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !out.is_absolute() {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

fn resolve_path(raw: &str, working_dir: &str) -> PathBuf {
    let expanded = expand_tilde(raw.trim());
    let p = Path::new(&expanded);
    if p.is_absolute() || working_dir.is_empty() {
        normalize_lexical(p)
    } else {
        normalize_lexical(&Path::new(working_dir).join(p))
    }
}

fn expand_tilde(s: &str) -> String {
    if let Some(rest) = s.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return format!("{}/{rest}", home.trim_end_matches('/'));
    }
    s.to_owned()
}

/// `path` with the symlinks of its existing part resolved.
fn real_path(path: &Path) -> PathBuf {
    let mut existing = path;
    loop {
        if let Ok(real) = existing.canonicalize() {
            return match path.strip_prefix(existing) {
                Ok(rest) if !rest.as_os_str().is_empty() => real.join(rest),
                _ => real,
            };
        }
        match existing.parent() {
            Some(parent) => existing = parent,
            None => return path.to_path_buf(),
        }
    }
}

/// The files a tool may open for `raw`, seen through symlinks; `..` after a symlink leads to
/// another place for the system than by name.
fn real_readings(raw: &str, working_dir: &str) -> Vec<PathBuf> {
    let named = resolve_path(raw, working_dir);
    if !named.is_absolute() {
        return Vec::new();
    }
    let written = Path::new(working_dir).join(expand_tilde(raw.trim()));
    vec![real_path(&named), real_path(&written)]
}

/// `pattern` with the symlinks of its fixed leading directories resolved.
fn real_pattern(pattern: &str, working_dir: &str) -> String {
    let pattern = absolute_pattern(pattern, working_dir);
    let fixed = pattern
        .split('/')
        .take_while(|seg| !seg.contains(['*', '?']))
        .map(|seg| seg.len() + 1)
        .sum::<usize>()
        .min(pattern.len());
    let (dir, rest) = pattern.split_at(fixed);
    if !dir.starts_with('/') {
        return pattern;
    }
    let real = real_path(Path::new(dir));
    format!("{}/{rest}", real.to_string_lossy().trim_end_matches('/'))
}

/// `pattern` as allow rules compare it with real files. A symlink inside the working directory may
/// come from the project itself, so only the directories leading there, or named by a pattern for
/// another place, are resolved.
fn real_allow_pattern(pattern: &str, working_dir: &str) -> String {
    let named = absolute_pattern(pattern, working_dir);
    let project = normalize_lexical(Path::new(working_dir));
    let inside = project
        .is_absolute()
        .then(|| Path::new(&named).strip_prefix(&project).ok());
    if let Some(Some(rest)) = inside {
        return real_path(&project)
            .join(rest)
            .to_string_lossy()
            .into_owned();
    }
    match named.rsplit_once('/') {
        Some((dir, file)) if !dir.is_empty() => format!(
            "{}/{file}",
            real_pattern(dir, working_dir).trim_end_matches('/')
        ),
        _ => named,
    }
}

/// `pattern` anchored at the working directory.
fn absolute_pattern(pattern: &str, working_dir: &str) -> String {
    resolve_path(pattern, working_dir)
        .to_string_lossy()
        .into_owned()
}

fn path_denied(pattern: &str, raw_path: &str, working_dir: &str) -> bool {
    if match_path_pattern(pattern, raw_path, working_dir) {
        return true;
    }
    let readings = real_readings(raw_path, working_dir);
    let patterns = [
        absolute_pattern(pattern, working_dir),
        real_pattern(pattern, working_dir),
    ];
    readings.iter().any(|real| {
        let real = real.to_string_lossy();
        patterns.iter().any(|p| path_glob_match(p, &real))
    })
}

fn path_allowed(pattern: &str, raw_path: &str, working_dir: &str) -> bool {
    if !match_path_pattern(pattern, raw_path, working_dir) {
        return false;
    }
    if matches!(pattern.trim(), "*" | "**") {
        return true;
    }
    let real_rule = real_allow_pattern(pattern, working_dir);
    real_readings(raw_path, working_dir)
        .iter()
        .all(|real| path_glob_match(&real_rule, &real.to_string_lossy()))
}

fn path_segments(path: &str) -> Vec<&str> {
    path.split('/').filter(|s| !s.is_empty()).collect()
}

/// The directory a search target starts from, and whether a glob follows it.
fn search_root(target: &str) -> (String, bool) {
    let mut fixed = target
        .split('/')
        .take_while(|seg| !seg.contains(['*', '?', '[', '{']))
        .collect::<Vec<_>>()
        .join("/");
    let is_glob = target.contains(['*', '?', '[', '{']);
    if is_glob && fixed.is_empty() {
        fixed.push(if target.starts_with('/') { '/' } else { '.' });
    }
    (fixed, is_glob)
}

/// Whether everything below the directory or glob `target` matches `pattern`.
fn target_allowed(pattern: &str, target: &str, working_dir: &str) -> bool {
    let (root, is_glob) = search_root(target);
    let named = resolve_path(target, working_dir);
    // An existing path is no glob, whatever its name holds.
    if !named.is_dir() && (!is_glob || named.exists()) {
        return path_allowed(pattern, target, working_dir);
    }
    pattern.trim() == target
        || matches!(pattern.trim(), "*" | "**")
        || (pattern.trim().ends_with("/**") && path_allowed(pattern, &root, working_dir))
        || (is_glob && glob_allowed(pattern, target, &root, working_dir))
}

/// Whether every file the glob `target` below `root` can name matches `pattern`, by name and
/// through symlinks.
fn glob_allowed(pattern: &str, target: &str, root: &str, working_dir: &str) -> bool {
    let globs: Vec<&str> = target
        .split('/')
        .skip_while(|seg| !seg.contains(['*', '?', '[', '{']))
        .collect();
    // A group with a `/` in it was split and stands for several segments.
    let is_split = |seg: &&str| {
        [('{', '}'), ('[', ']')]
            .iter()
            .any(|&(open, close)| seg.matches(open).count() != seg.matches(close).count())
    };
    if globs.iter().any(is_split) {
        return false;
    }
    let covered = |pattern: &str, dir: &Path| {
        let dir = dir.to_string_lossy();
        let mut names = path_segments(&dir);
        // Search tools match a glob without `/` at any depth.
        if globs.len() == 1 {
            names.push("**");
        }
        names.extend(&globs);
        covers_glob(&path_segments(pattern), &names)
    };
    covered(
        &absolute_pattern(pattern, working_dir),
        &resolve_path(root, working_dir),
    ) && real_readings(root, working_dir)
        .iter()
        .all(|dir| covered(&real_allow_pattern(pattern, working_dir), dir))
}

/// Whether the path glob `pattern` matches every path the path glob `target` matches; false when
/// that is not plain to see.
fn covers_glob(pattern: &[&str], target: &[&str]) -> bool {
    // covers[t]: the rest of `pattern` from the current segment on covers target[t..].
    let mut covers = vec![false; target.len() + 1];
    covers[target.len()] = true;
    for p in pattern.iter().rev() {
        let mut next = vec![false; target.len() + 1];
        next[target.len()] = *p == "**" && covers[target.len()];
        for (t, name) in target.iter().enumerate().rev() {
            next[t] = if *p == "**" {
                covers[t] || next[t + 1]
            } else {
                covers[t + 1] && *name != "**" && covers_segment(p, name)
            };
        }
        covers = next;
    }
    covers[0]
}

/// [`covers_glob`] for one segment: what a wildcard, class or group of `target` stands for only a
/// `*` of `pattern` is sure to match.
fn covers_segment(pattern: &str, target: &str) -> bool {
    let mut open = 0usize;
    let mut chars: Vec<Option<char>> = Vec::with_capacity(target.len());
    for c in target.chars() {
        match c {
            '\\' => return false,
            '[' | '{' => open += 1,
            _ => {}
        }
        chars.push((open == 0 && !matches!(c, '*' | '?')).then_some(c));
        if matches!(c, ']' | '}') {
            open = open.saturating_sub(1);
        }
    }
    let pattern: Vec<char> = pattern.chars().collect();
    let (mut p, mut t, mut star) = (0, 0, None);
    while t < chars.len() {
        match pattern.get(p) {
            Some('*') => {
                star = Some((p, t));
                p += 1;
            }
            Some(&c) if chars[t].is_some_and(|name| c == '?' || c == name) => {
                p += 1;
                t += 1;
            }
            _ => {
                let Some((star_p, star_t)) = star else {
                    return false;
                };
                star = Some((star_p, star_t + 1));
                p = star_p + 1;
                t = star_t + 1;
            }
        }
    }
    pattern[p..].iter().all(|&c| c == '*')
}

fn match_path_pattern(pattern: &str, raw_path: &str, working_dir: &str) -> bool {
    let pat_raw = pattern.trim();
    if pat_raw.is_empty() || raw_path.trim().is_empty() {
        return false;
    }
    if pat_raw == "*" || pat_raw == "**" {
        return true;
    }
    let resolved = resolve_path(raw_path, working_dir);
    let resolved_str = resolved.to_string_lossy();
    let wd_norm = (!working_dir.is_empty()).then(|| normalize_lexical(Path::new(working_dir)));
    let rel_str = wd_norm
        .as_deref()
        .and_then(|wd| resolved.strip_prefix(wd).ok())
        .map(|p| p.to_string_lossy().into_owned());

    let pat_expanded = expand_tilde(pat_raw);
    let pat_is_abs = Path::new(&pat_expanded).is_absolute();

    if pat_is_abs {
        let pat_norm = normalize_lexical(Path::new(&pat_expanded));
        return path_glob_match(&pat_norm.to_string_lossy(), &resolved_str);
    }

    // Relative pattern: match against the path relative to `working_dir` (when inside `working_dir`),
    // or against `working_dir/pattern` vs the resolved absolute path.
    let pat_clean = pat_expanded.strip_prefix("./").unwrap_or(&pat_expanded);
    if let Some(rel) = &rel_str
        && path_glob_match(pat_clean, rel)
    {
        return true;
    }
    if let Some(wd) = &wd_norm {
        let anchored = normalize_lexical(&wd.join(pat_clean));
        if path_glob_match(&anchored.to_string_lossy(), &resolved_str) {
            return true;
        }
    } else if path_glob_match(pat_clean, &resolved_str) {
        return true;
    }
    false
}

/// Path-aware glob: `*` matches any chars except `/`; `**` matches across `/` (including zero segments).
fn path_glob_match(pattern: &str, text: &str) -> bool {
    let pat_segs = path_segments(pattern);
    let txt_segs = path_segments(text);
    // Preserve leading slash mismatch when one is absolute and the other is relative.
    if pattern.starts_with('/') != text.starts_with('/') {
        return false;
    }
    seg_glob_match(&pat_segs, &txt_segs)
}

fn seg_glob_match(pat: &[&str], txt: &[&str]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;
    while ti < txt.len() {
        if pi < pat.len() && pat[pi] == "**" {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if pi < pat.len() && glob_match_single_segment(pat[pi], txt[ti]) {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star_pi {
            star_ti += 1;
            ti = star_ti;
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == "**" {
        pi += 1;
    }
    pi == pat.len()
}

fn glob_match_single_segment(pattern: &str, text: &str) -> bool {
    glob_match(pattern, text)
}

// ---------------------------------------------------------------- General glob (`*` and `?`)

/// Matches `text` against a glob supporting `*` (0+ chars) and `?` (1 char).
#[must_use]
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < txt.len() {
        if pi < pat.len() && (pat[pi] == '?' || pat[pi] == txt[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            star_ti += 1;
            ti = star_ti;
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == '*' {
        pi += 1;
    }
    pi == pat.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(json: &str) -> Box<RawValue> {
        RawValue::from_string(json.to_owned()).expect("valid test json")
    }

    fn rules(rs: &[&str]) -> Vec<String> {
        rs.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parse_rule_rejects_malformed() {
        assert_eq!(
            ParsedRule::parse(" Bash "),
            Some(ParsedRule {
                tool_pattern: "Bash",
                arg_pattern: None
            })
        );
        assert_eq!(
            ParsedRule::parse("Bash(git:*)"),
            Some(ParsedRule {
                tool_pattern: "Bash",
                arg_pattern: Some("git:*")
            })
        );
        assert_eq!(
            ParsedRule::parse("mcp__ida__*"),
            Some(ParsedRule {
                tool_pattern: "mcp__ida__*",
                arg_pattern: None
            })
        );
        assert_eq!(ParsedRule::parse(""), None);
        assert_eq!(ParsedRule::parse("(Bash)"), None);
        assert_eq!(ParsedRule::parse("Bash(x"), None);
        assert_eq!(ParsedRule::parse("Bash()"), None);
        assert_eq!(ParsedRule::parse("Bash)"), None);
    }

    #[test]
    fn bash_allow_blocks_injection_and_compound_bypass() {
        let allow = rules(&["Bash(git *)"]);
        let ok = raw(r#"{"command":"git status"}"#);
        let rm = raw(r#"{"command":"rm -rf /tmp/x"}"#);
        let chained = raw(r#"{"command":"git status && rm -rf /tmp/x"}"#);
        let semi = raw(r#"{"command":"git status; whoami"}"#);
        let subst = raw(r#"{"command":"git log $(cat /etc/passwd)"}"#);
        let dq_subst = raw(r#"{"command":"git commit -m \"$(rm -rf /tmp/x)\""}"#);
        let redir = raw(r#"{"command":"git status > /tmp/pwn"}"#);
        let bg = raw(r#"{"command":"git status & rm -rf /tmp/x"}"#);

        assert!(matches_any_allow(&allow, "Bash", None, Some(&ok), "/repo"));
        assert!(!matches_any_allow(&allow, "Bash", None, Some(&rm), "/repo"));
        assert!(!matches_any_allow(
            &allow,
            "Bash",
            None,
            Some(&chained),
            "/repo"
        ));
        assert!(!matches_any_allow(
            &allow,
            "Bash",
            None,
            Some(&semi),
            "/repo"
        ));
        assert!(!matches_any_allow(
            &allow,
            "Bash",
            None,
            Some(&subst),
            "/repo"
        ));
        assert!(!matches_any_allow(
            &allow,
            "Bash",
            None,
            Some(&dq_subst),
            "/repo"
        ));
        assert!(!matches_any_allow(
            &allow,
            "Bash",
            None,
            Some(&redir),
            "/repo"
        ));
        assert!(!matches_any_allow(&allow, "Bash", None, Some(&bg), "/repo"));
        assert!(!matches_any_allow(&allow, "Bash", None, None, "/repo"));

        // Union across allow rules permits safe pipeline when every segment matches.
        let pipe_allow = rules(&["Bash(git *)", "Bash(head *)"]);
        let pipe = raw(r#"{"command":"git log | head -n 5"}"#);
        assert!(matches_any_allow(
            &pipe_allow,
            "Bash",
            None,
            Some(&pipe),
            "/repo"
        ));
    }

    #[test]
    fn bash_legacy_colon_prefix_respects_word_boundary() {
        let allow = rules(&["Bash(git:*)"]);
        assert!(matches_any_allow(
            &allow,
            "Bash",
            None,
            Some(&raw(r#"{"command":"git"}"#)),
            "/repo"
        ));
        assert!(matches_any_allow(
            &allow,
            "Bash",
            None,
            Some(&raw(r#"{"command":"git status"}"#)),
            "/repo"
        ));
        assert!(!matches_any_allow(
            &allow,
            "Bash",
            None,
            Some(&raw(r#"{"command":"gitk"}"#)),
            "/repo"
        ));
    }

    #[test]
    fn bash_deny_catches_chained_env_and_subshell() {
        let deny = rules(&["Bash(rm *)"]);
        for cmd in [
            "rm -rf /tmp/x",
            "echo hi && rm -rf /tmp/x",
            "echo $(rm -rf /tmp/x)",
            "echo \"`rm -rf /tmp/x`\"",
            "FOO=1 rm -rf /tmp/x",
        ] {
            let input = raw(&serde_json::json!({"command": cmd}).to_string());
            assert!(
                matches_any_deny(&deny, "Bash", None, Some(&input), "/repo"),
                "expected deny for {cmd:?}"
            );
        }
        let safe = raw(r#"{"command":"echo 'rm -rf /tmp/x'"}"#);
        assert!(!matches_any_deny(&deny, "Bash", None, Some(&safe), "/repo"));
    }

    #[test]
    fn read_strips_selectors_and_blocks_traversal() {
        let deny = rules(&["Read(/etc/**)"]);
        let sel = raw(r#"{"file_path":"/etc/passwd:1-10"}"#);
        let sel_raw = raw(r#"{"file_path":"/etc/passwd:raw:1-10"}"#);
        let trav = raw(r#"{"file_path":"./safe/../../etc/passwd"}"#);
        let ok = raw(r#"{"file_path":"src/main.rs:1-20"}"#);

        assert!(matches_any_deny(&deny, "Read", None, Some(&sel), "/repo"));
        assert!(matches_any_deny(
            &deny,
            "Read",
            None,
            Some(&sel_raw),
            "/repo"
        ));
        assert!(matches_any_deny(&deny, "Read", None, Some(&trav), "/repo"));
        assert!(!matches_any_deny(&deny, "Read", None, Some(&ok), "/repo"));
    }

    #[test]
    fn patch_tools_check_all_targets_and_edit_alias() {
        let deny = rules(&["Edit(.env*)"]);
        let patch = raw(
            r#"{"input":"*** Begin Patch\n*** Update File: src/a.rs\n-x\n+y\n*** Update File: .env.local\n-a\n+b\n*** End Patch"}"#,
        );
        assert!(matches_any_deny(
            &deny,
            "apply_patch",
            Some("Edit"),
            Some(&patch),
            "/repo"
        ));

        let hl_move = raw(r#"{"input":"[src/a.rs#1234]\nMV .env\n"}"#);
        assert!(matches_any_deny(
            &deny,
            "Edit",
            None,
            Some(&hl_move),
            "/repo"
        ));

        let allow = rules(&["Edit(src/**)"]);
        let ok_patch =
            raw(r#"{"input":"*** Begin Patch\n*** Update File: src/a.rs\n-x\n+y\n*** End Patch"}"#);
        assert!(matches_any_allow(
            &allow,
            "apply_patch",
            Some("Edit"),
            Some(&ok_patch),
            "/repo"
        ));
        assert!(!matches_any_allow(
            &allow,
            "apply_patch",
            Some("Edit"),
            Some(&patch),
            "/repo"
        ));
    }

    fn denied(rule: &str, tool: &str, input: &Value, wd: &str) -> bool {
        matches_any_deny(
            &rules(&[rule]),
            tool,
            None,
            Some(&raw(&input.to_string())),
            wd,
        )
    }

    fn allowed(rule: &str, tool: &str, input: &Value, wd: &str) -> bool {
        matches_any_allow(
            &rules(&[rule]),
            tool,
            None,
            Some(&raw(&input.to_string())),
            wd,
        )
    }

    #[test]
    fn bash_deny_holds_for_every_spelling() {
        for cmd in [
            "/bin/rm -rf x",
            "\\rm -rf x",
            "r''m -rf x",
            "rm\t-rf x",
            "$'\\x72m' -rf x",
            "{rm,-rf,x}",
            "rm${IFS}-rf x",
            "sudo -u root rm -rf x",
            "env -i A=1 /bin/rm x",
            "timeout -s KILL 5 rm x",
            "ls | xargs -n1 rm -f",
            "find . -name a -exec rm {} \\;",
            "bash -c 'rm -rf x'",
            "sudo sh -ec \"ls; rm x\"",
            "eval 'rm x'",
            "if true; then rm x; fi",
            "for i in 1; do rm $i; done",
            "f() { rm x; }; f",
            "sudo env A=1 nice -n 5 rm x",
            "chroot /mnt rm x",
            "watch 'rm x'",
            ">/dev/null rm x",
            "! rm x",
            "(cd /; rm x)",
            "echo it # don't\nrm x",
            "echo $'\\''; rm x #'",
        ] {
            let input = serde_json::json!({ "command": cmd });
            assert!(denied("Bash(rm *)", "Bash", &input, "/repo"), "{cmd}");
        }
        for cmd in [
            "echo rm x",
            "git commit -m 'rm x'",
            "ls # rm x",
            "grep -r 'rm ' .",
            "find . -name rm",
            "bash rm.sh",
            "sudo echo rm x",
            "bash -c 'echo hi' rm x",
            "xargs grep rm x",
        ] {
            let input = serde_json::json!({ "command": cmd });
            assert!(!denied("Bash(rm *)", "Bash", &input, "/repo"), "{cmd}");
        }
    }

    #[test]
    fn deeply_nested_substitutions_are_denied_not_overflowed() {
        let n = 50_000;
        let cmd = format!("{}rm x{}", "echo $(".repeat(n), ")".repeat(n));
        let input = serde_json::json!({ "command": cmd });
        assert!(denied("Bash(rm *)", "Bash", &input, "/repo"));
        assert!(!allowed("Bash(echo *)", "Bash", &input, "/repo"));
    }

    #[test]
    fn bash_allow_is_not_fooled_by_quotes() {
        for cmd in [
            "git log $'\\''; rm -rf x #'",
            "git status # it's fine\nrm -rf x #'",
        ] {
            let input = serde_json::json!({ "command": cmd });
            assert!(!allowed("Bash(git *)", "Bash", &input, "/repo"), "{cmd}");
        }
        let input = serde_json::json!({ "command": "git log --grep $'it\\'s' # it's\ngit status" });
        assert!(allowed("Bash(git *)", "Bash", &input, "/repo"));
        let rule = "Bash(curl https://good.com*)";
        let get = |url: &str| serde_json::json!({ "command": format!("curl {url}") });
        assert!(allowed(rule, "Bash", &get("https://good.com/x"), "/repo"));
        assert!(!allowed(
            rule,
            "Bash",
            &get("https://good.com@evil.com/"),
            "/repo"
        ));
    }

    #[test]
    fn shell_send_is_judged_by_all_it_types() {
        for input in [
            serde_json::json!({"hex": ["72", "6d", "20", "78", "0d"]}),
            serde_json::json!({"text": "r", "paste": "m x"}),
            serde_json::json!({"text": "r", "hex": ["0x6d"], "paste": " -rf x"}),
        ] {
            assert!(
                denied("shell_send(rm *)", "shell_send", &input, "/repo"),
                "{input}"
            );
        }
        for (input, want) in [
            (
                serde_json::json!({"text": "git status", "submit": true}),
                true,
            ),
            (
                serde_json::json!({"text": "git status", "keys": ["enter"]}),
                true,
            ),
            (
                serde_json::json!({"text": "git status", "paste": "\nrm x\n"}),
                false,
            ),
            (
                serde_json::json!({"text": "git status", "hex": ["0a", "69", "64"]}),
                false,
            ),
            // Runs whatever the history holds.
            (
                serde_json::json!({"text": "git status\n", "keys": ["up", "enter"]}),
                false,
            ),
        ] {
            assert_eq!(
                allowed("shell_send(git *)", "shell_send", &input, "/repo"),
                want,
                "{input}"
            );
        }
    }

    #[test]
    fn edit_rules_see_every_target() {
        let env = "Edit(.env*)";
        for input in [
            serde_json::json!({"input": "[.env#1234]\nREM\n", "file_path": "src/ok.rs"}),
            serde_json::json!({"input": "[src/a.rs#1234]\nPUT 1\n+x\n[Update File: .env#1234]\nREM\n"}),
            serde_json::json!({"input": "[src/a.rs#1234]\n  MV\t'.env'\n"}),
        ] {
            assert!(denied(env, "Edit", &input, "/repo"), "{input}");
            assert!(!allowed("Edit(src/**)", "Edit", &input, "/repo"), "{input}");
        }
        let routes = serde_json::json!({"input": "[app/[id]/page.tsx#1234]\nREM\n"});
        assert!(denied("Edit(app/**)", "Edit", &routes, "/repo"));
        assert!(allowed("Edit(app/**)", "Edit", &routes, "/repo"));
        assert!(!denied(
            "Edit",
            "Write",
            &serde_json::json!({"file_path": ".env"}),
            "/repo"
        ));
    }

    #[test]
    fn path_lists_are_read_like_the_tools_read_them() {
        for path in [
            "src;/etc/passwd",
            "src, /etc",
            "src /etc/passwd",
            "[\"src\",\"/etc\"]",
            "\"/etc\"",
        ] {
            let grep = serde_json::json!({"pattern": "x", "path": path});
            assert!(denied("Grep(/etc/**)", "Grep", &grep, "/repo"), "{path}");
        }
        let read = serde_json::json!({"file_path": "a.rs, /etc/passwd:1-5"});
        assert!(denied("Read(/etc/**)", "Read", &read, "/repo"));
        let table = serde_json::json!({"file_path": "/data/app.db:users"});
        assert!(denied("Read(/data/app.db)", "Read", &table, "/repo"));
        let rewrite = serde_json::json!({"ops": [], "paths": ["src/a.rs", ".env.js"]});
        let alias = matches_any_deny(
            &rules(&["Edit(.env*)"]),
            "AstEdit",
            Some("Edit"),
            Some(&raw(&rewrite.to_string())),
            "/repo",
        );
        assert!(alias, "AstEdit names its targets in `paths`");
        assert!(!allowed("AstEdit(src/**)", "AstEdit", &rewrite, "/repo"));
        let rewrite = serde_json::json!({"ops": [], "paths": ["src/a.rs", "src/b/*.ts"]});
        assert!(allowed("AstEdit(src/**)", "AstEdit", &rewrite, "/repo"));
        assert!(!allowed("AstEdit(src/*)", "AstEdit", &rewrite, "/repo"));
    }

    #[test]
    fn json_rules_see_through_escapes() {
        let input = raw(r#"{"q":"\u0072m x"}"#);
        assert!(matches_any_deny(
            &rules(&["mcp__sh__run(*rm x*)"]),
            "mcp__sh__run",
            None,
            Some(&input),
            "/repo"
        ));
    }

    #[test]
    fn redirects_stay_within_the_rules() {
        let allow = rules(&["WebFetch(domain:*.good.com)"]);
        let deny = rules(&["WebFetch(domain:evil.com)"]);
        let (first, none) = ("https://a.good.com/", Vec::new());
        assert!(covers_redirect(&allow, &deny, first, "https://b.good.com/"));
        assert!(!covers_redirect(&allow, &deny, first, "https://other.com/"));
        assert!(!covers_redirect(&none, &deny, first, "https://EVIL.com./"));
        assert!(covers_redirect(&none, &deny, first, "https://other.com/"));
    }

    #[test]
    fn harmless_calls_stay_allowed() {
        let base = std::env::temp_dir().join(format!("noruma-perm-ok-{}", std::process::id()));
        std::fs::create_dir_all(base.join("src/my dir")).expect("temp dir");
        for f in ["src/a.rs", "src/b.rs", "src/my dir/a.rs", "secret"] {
            std::fs::write(base.join(f), "x").expect("temp file");
        }
        let wd = base.to_string_lossy().into_owned();
        for (path, want) in [
            ("src/a.rs:5-9,20-30", true),
            ("src/my dir/a.rs:1-50", true),
            ("src/a.rs:5-9,src/b.rs:1-2", true),
            ("src/a.rs, src/b.rs:1-2,4-5", false),
            ("src/a.rs, secret:1-5", false),
            ("src/a.rs;secret:1-5", false),
            ("src/a.rs secret", false),
            ("src/a.rs /etc/passwd", false),
        ] {
            let read = serde_json::json!({ "file_path": path });
            assert_eq!(allowed("Read(src/**)", "Read", &read, &wd), want, "{path}");
        }
        for (rule, path, want) in [
            ("src/**/*.rs", "src/foo/*.rs", true),
            ("src/**/*.rs", "src/**/*.rs", true),
            ("src/**/*.rs", "src/{a,b}/x*.rs", true),
            ("src/**", "src/*/b?.ts", true),
            ("src/**/*.rs", "src/foo/*", false),
            ("src/**/*.rs", "src/foo/{a.rs,b.env}", false),
            ("src/**/*.rs", "src/foo/{a,b/c}.rs", false),
            // Without a slash the tool searches at any depth.
            ("src/*/*.rs", "src/foo/*.rs", false),
            ("src/*/*.rs", "src/**/*.rs", false),
            ("src/?.rs", "src/*.rs", false),
            ("src/**/*.rs", "*.rs", false),
            ("src/**/*.rs", "src/../lib/*.rs", false),
        ] {
            let glob = serde_json::json!({"pattern": "*", "path": path});
            let rule = format!("Glob({rule})");
            assert_eq!(allowed(&rule, "Glob", &glob, &wd), want, "{rule} {path}");
        }
        std::fs::remove_dir_all(&base).expect("clean up");

        let clone = "Bash(git clone ssh://git@host.test/*)";
        for (url, want) in [
            ("ssh://git@host.test/a.git", true),
            ("ssh://git@host.test/a@v1", true),
            ("ssh://git@host.test\\@evil.com/a", false),
            ("ssh://git@host.test/a ssh://root@evil.com/", false),
        ] {
            let input = serde_json::json!({ "command": format!("git clone {url}") });
            assert_eq!(allowed(clone, "Bash", &input, "/repo"), want, "{url}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_and_directories_do_not_lead_around_a_rule() {
        use std::os::unix::fs::symlink;

        let base = std::env::temp_dir().join(format!("noruma-perm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let wd = base.join("repo");
        std::fs::create_dir_all(wd.join("src")).expect("temp dir");
        std::fs::create_dir_all(base.join("secret/sub")).expect("temp dir");
        std::fs::write(base.join("secret/key"), "k").expect("temp file");
        symlink(base.join("secret"), wd.join("src/link")).expect("symlink");
        symlink(&wd, base.join("alias")).expect("symlink");
        let at = |p: &str| base.join(p).to_string_lossy().into_owned();
        let wd = wd.to_string_lossy().into_owned();
        let file = |p: &str| serde_json::json!({ "file_path": p });

        let secret = format!("Read({}/**)", at("secret"));
        assert!(denied(&secret, "Read", &file("src/link/key"), &wd));
        let up = at("repo/src/link/sub/../key");
        assert!(denied(&secret, "Read", &file(&up), &wd));
        assert!(!denied(&secret, "Read", &file("src/a.rs"), &wd));

        assert!(allowed(
            "Write(src/**)",
            "Write",
            &file("src/new/a.rs"),
            &wd
        ));
        assert!(!allowed(
            "Write(src/**)",
            "Write",
            &file("src/link/new"),
            &wd
        ));
        // The working directory itself may be reached through a symlink.
        assert!(allowed(
            "Write(src/**)",
            "Write",
            &file("src/a.rs"),
            &at("alias")
        ));

        std::fs::remove_dir_all(&base).expect("clean up");
    }

    #[test]
    fn webfetch_domain_and_url_patterns() {
        let allow = rules(&["WebFetch(domain:*.target.local)"]);
        assert!(matches_any_allow(
            &allow,
            "WebFetch",
            None,
            Some(&raw(r#"{"url":"https://api.target.local:8443/v1"}"#)),
            "/repo"
        ));
        assert!(!matches_any_allow(
            &allow,
            "WebFetch",
            None,
            Some(&raw(r#"{"url":"https://evil.com/target.local"}"#)),
            "/repo"
        ));
    }

    #[test]
    fn mcp_wildcard_tool_names() {
        let allow = rules(&["mcp__ida__*"]);
        assert!(matches_any_allow(
            &allow,
            "mcp__ida__execute_python",
            None,
            Some(&raw(r#"{"code":"1+1"}"#)),
            "/repo"
        ));
        assert!(!matches_any_allow(
            &allow,
            "mcp__other__run",
            None,
            Some(&raw(r#"{}"#)),
            "/repo"
        ));
    }

    #[test]
    fn browser_action_rules() {
        let allow = rules(&["Browser(navigate)", "Browser(click)", "Browser(cookies)"]);
        assert!(matches_any_allow(
            &allow,
            "Browser",
            None,
            Some(&raw(r#"{"action":"navigate","url":"https://example.com"}"#)),
            "/repo"
        ));
        assert!(matches_any_allow(
            &allow,
            "Browser",
            None,
            Some(&raw(r#"{"action":"cookies","op":"get"}"#)),
            "/repo"
        ));
        assert!(!matches_any_allow(
            &allow,
            "Browser",
            None,
            Some(&raw(r#"{"action":"evaluate","expression":"1+1"}"#)),
            "/repo"
        ));

        let wildcard = rules(&["Browser(*)"]);
        assert!(matches_any_allow(
            &wildcard,
            "Browser",
            None,
            Some(&raw(r#"{"action":"cdp","method":"Page.reload"}"#)),
            "/repo"
        ));
    }
}
