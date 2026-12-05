//! Permission rule parsing and input-aware pattern matching.
//!
//! Supported rule forms:
//! - `*` — matches any tool regardless of arguments.
//! - `Tool` or `mcp__server__*` — glob match on tool name, regardless of arguments.
//! - `Tool(pattern)` — glob match on tool name **and** input-aware match of `pattern` against
//!   the tool's target (shell command, normalized file path(s), URL/domain, action, or raw JSON).
//!
//! Malformed rules (e.g. `Bash(unclosed`, `Bash()`, `(Bash)`) never match (fail-closed).

use std::path::{Component, Path, PathBuf};

use serde_json::Value;
use serde_json::value::RawValue;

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
/// - For shell tools, parameterized rules check the full command, every top-level split segment,
///   subcommands inside `$(...)` / backticks, and env-prefix-stripped segments.
/// - For multi-file tools (`apply_patch`, hashline `Edit`, multi-path `Glob`/`Grep`/`Ast*`),
///   any single denied target denies the whole call; if parameterized deny rules apply and no
///   paths can be extracted, fails closed (denies).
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

    match classify_tool(tool_name, input) {
        ToolKind::ShellCommand => {
            let Some(cmd) = extract_string_field(input, &["command"]) else {
                return false;
            };
            let parsed = parse_shell_command(&cmd);
            param_patterns.iter().any(|pat| {
                match_command_pattern(pat, &cmd)
                    || parsed
                        .segments
                        .iter()
                        .any(|seg| match_command_segment_deny(pat, seg))
                    || parsed
                        .subcommands
                        .iter()
                        .any(|sub| match_command_segment_deny(pat, sub))
            })
        }
        ToolKind::ShellSend => {
            let targets = extract_shell_send_targets(input);
            targets.iter().any(|t| {
                let parsed = parse_shell_command(t);
                param_patterns.iter().any(|pat| {
                    match_command_pattern(pat, t)
                        || parsed
                            .segments
                            .iter()
                            .any(|seg| match_command_segment_deny(pat, seg))
                        || parsed
                            .subcommands
                            .iter()
                            .any(|sub| match_command_segment_deny(pat, sub))
                })
            })
        }
        ToolKind::ReadPath => {
            let Some(raw_path) = extract_string_field(input, &["file_path", "path"]) else {
                return false;
            };
            let path = strip_read_selector(&raw_path);
            param_patterns
                .iter()
                .any(|pat| match_path_pattern(pat, path, working_dir))
        }
        ToolKind::SinglePath => {
            let Some(path) = extract_string_field(input, &["file_path", "path"]) else {
                return false;
            };
            param_patterns
                .iter()
                .any(|pat| match_path_pattern(pat, &path, working_dir))
        }
        ToolKind::MultiPathPatch => {
            let paths = extract_patch_paths(tool_name, input);
            // Fail closed when a deny rule targets file paths on a patch whose headers cannot be
            // extracted (e.g. malformed or obfuscated patch text).
            if paths.is_empty() {
                return true;
            }
            paths.iter().any(|p| {
                param_patterns
                    .iter()
                    .any(|pat| match_path_pattern(pat, p, working_dir))
            })
        }
        ToolKind::DelimitedPaths => {
            let paths = extract_delimited_paths(input, working_dir);
            if paths.is_empty() {
                return false;
            }
            paths.iter().any(|p| {
                param_patterns
                    .iter()
                    .any(|pat| match_path_pattern(pat, p, working_dir))
            })
        }
        ToolKind::WebFetch => {
            let Some(url) = extract_string_field(input, &["url"]) else {
                return false;
            };
            param_patterns
                .iter()
                .any(|pat| match_url_pattern(pat, &url))
        }
        ToolKind::Action => {
            let Some(action) = extract_string_field(input, &["action"]) else {
                return false;
            };
            param_patterns.iter().any(|pat| glob_match(pat, &action))
        }
        ToolKind::RawJson => {
            let Some(raw) = input.map(RawValue::get) else {
                return false;
            };
            param_patterns.iter().any(|pat| glob_match(pat, raw))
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

    match classify_tool(tool_name, input) {
        ToolKind::ShellCommand => {
            let Some(cmd) = extract_string_field(input, &["command"]) else {
                return false;
            };
            let parsed = parse_shell_command(&cmd);
            if parsed.has_unsafe || parsed.segments.is_empty() {
                return false;
            }
            parsed.segments.iter().all(|seg| {
                param_patterns
                    .iter()
                    .any(|pat| match_command_pattern(pat, seg))
            })
        }
        ToolKind::ShellSend => {
            let targets = extract_shell_send_targets(input);
            if targets.is_empty() {
                return false;
            }
            targets.iter().all(|t| {
                let parsed = parse_shell_command(t);
                !parsed.has_unsafe
                    && !parsed.segments.is_empty()
                    && parsed.segments.iter().all(|seg| {
                        param_patterns
                            .iter()
                            .any(|pat| match_command_pattern(pat, seg))
                    })
            })
        }
        ToolKind::ReadPath => {
            let Some(raw_path) = extract_string_field(input, &["file_path", "path"]) else {
                return false;
            };
            let path = strip_read_selector(&raw_path);
            param_patterns
                .iter()
                .any(|pat| match_path_pattern(pat, path, working_dir))
        }
        ToolKind::SinglePath => {
            let Some(path) = extract_string_field(input, &["file_path", "path"]) else {
                return false;
            };
            param_patterns
                .iter()
                .any(|pat| match_path_pattern(pat, &path, working_dir))
        }
        ToolKind::MultiPathPatch => {
            let paths = extract_patch_paths(tool_name, input);
            if paths.is_empty() {
                return false;
            }
            paths.iter().all(|p| {
                param_patterns
                    .iter()
                    .any(|pat| match_path_pattern(pat, p, working_dir))
            })
        }
        ToolKind::DelimitedPaths => {
            let paths = extract_delimited_paths(input, working_dir);
            if paths.is_empty() {
                return false;
            }
            paths.iter().all(|p| {
                param_patterns
                    .iter()
                    .any(|pat| match_path_pattern(pat, p, working_dir))
            })
        }
        ToolKind::WebFetch => {
            let Some(url) = extract_string_field(input, &["url"]) else {
                return false;
            };
            param_patterns
                .iter()
                .any(|pat| match_url_pattern(pat, &url))
        }
        ToolKind::Action => {
            let Some(action) = extract_string_field(input, &["action"]) else {
                return false;
            };
            param_patterns.iter().any(|pat| glob_match(pat, &action))
        }
        ToolKind::RawJson => {
            let Some(raw) = input.map(RawValue::get) else {
                return false;
            };
            param_patterns.iter().any(|pat| glob_match(pat, raw))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolKind {
    ShellCommand,
    ShellSend,
    ReadPath,
    SinglePath,
    MultiPathPatch,
    DelimitedPaths,
    WebFetch,
    Action,
    RawJson,
}

fn classify_tool(tool_name: &str, input: Option<&RawValue>) -> ToolKind {
    match tool_name {
        "Bash" | "shell_open" | "Monitor" => ToolKind::ShellCommand,
        "shell_send" => ToolKind::ShellSend,
        "Read" => ToolKind::ReadPath,
        "Write" | "MultiEdit" | "NotebookEdit" => ToolKind::SinglePath,
        "apply_patch" => ToolKind::MultiPathPatch,
        "Edit" => {
            // Hashline Edit takes `{ "input": "[PATH#TAG]..." }`, whereas Replace Edit takes
            // `{ "file_path": "..." }`.
            if has_string_field(input, "input") && !has_string_field(input, "file_path") {
                ToolKind::MultiPathPatch
            } else {
                ToolKind::SinglePath
            }
        }
        "Glob" | "Grep" | "AstGrep" | "AstEdit" | "Find" => ToolKind::DelimitedPaths,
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

fn has_string_field(input: Option<&RawValue>, key: &str) -> bool {
    parse_input_obj(input)
        .and_then(|m| m.get(key).and_then(Value::as_str).map(|_| ()))
        .is_some()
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

fn extract_shell_send_targets(input: Option<&RawValue>) -> Vec<String> {
    let Some(obj) = parse_input_obj(input) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for key in ["text", "paste"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str)
            && !s.trim().is_empty()
        {
            out.push(s.to_owned());
        }
    }
    out
}

fn extract_delimited_paths(input: Option<&RawValue>, working_dir: &str) -> Vec<String> {
    let Some(obj) = parse_input_obj(input) else {
        return Vec::new();
    };
    let raw = obj
        .get("path")
        .or_else(|| obj.get("file_path"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if raw.is_empty() {
        return if working_dir.is_empty() {
            Vec::new()
        } else {
            vec![working_dir.to_owned()]
        };
    }
    raw.split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('!'))
        .map(str::to_owned)
        .collect()
}

fn extract_patch_paths(tool_name: &str, input: Option<&RawValue>) -> Vec<String> {
    let Some(patch) = extract_string_field(input, &["input"]) else {
        return Vec::new();
    };
    if tool_name == "apply_patch" {
        extract_apply_patch_paths(&patch)
    } else {
        extract_hashline_paths(&patch)
    }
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
        let trimmed = line.trim_end();
        if let Some(p) = parse_hashline_header(trimmed) {
            out.push(p);
        } else if let Some(rest) = trimmed.strip_prefix("MV ") {
            let dest = rest.trim().trim_matches('"').trim_matches('\'').trim();
            if !dest.is_empty() {
                out.push(dest.to_owned());
            }
        }
    }
    out
}

fn parse_hashline_header(line: &str) -> Option<String> {
    let inner = line.strip_prefix('[')?.strip_suffix(']')?;
    if inner.is_empty() || inner.contains(']') {
        return None;
    }
    let raw = if let Some(idx) = inner.rfind('#') {
        let tag = inner[idx + 1..].trim();
        if tag.len() == 4 && tag.bytes().all(|b| b.is_ascii_hexdigit()) {
            inner[..idx].trim()
        } else {
            inner.trim()
        }
    } else {
        inner.trim()
    };
    let unquoted = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        .unwrap_or(raw)
        .trim();
    (!unquoted.is_empty()).then(|| unquoted.to_owned())
}

// ---------------------------------------------------------------- Shell command parsing

struct ParsedShell {
    segments: Vec<String>,
    subcommands: Vec<String>,
    has_unsafe: bool,
}

fn parse_shell_command(cmd: &str) -> ParsedShell {
    let bytes = cmd.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut seg_start = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut segments = Vec::new();
    let mut subcommands = Vec::new();
    let mut has_unsafe = false;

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
                    collect_nested_subcommands(&inner, &mut subcommands);
                    i = next_i;
                    continue;
                }
            } else if b == b'$' && i + 1 < len && bytes[i + 1] == b'(' {
                has_unsafe = true;
                if let Some((inner, next_i)) = extract_dollar_paren(cmd, i) {
                    collect_nested_subcommands(&inner, &mut subcommands);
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
            b'`' => {
                has_unsafe = true;
                if let Some((inner, next_i)) = extract_backtick(cmd, i) {
                    collect_nested_subcommands(&inner, &mut subcommands);
                    i = next_i;
                } else {
                    i += 1;
                }
            }
            b'$' if i + 1 < len && bytes[i + 1] == b'(' => {
                has_unsafe = true;
                if let Some((inner, next_i)) = extract_dollar_paren(cmd, i) {
                    collect_nested_subcommands(&inner, &mut subcommands);
                    i = next_i;
                } else {
                    i += 2;
                }
            }
            b'<' | b'>' => {
                has_unsafe = true;
                if i + 1 < len && bytes[i + 1] == b'(' {
                    if let Some((inner, next_i)) = extract_paren_group(cmd, i + 1) {
                        collect_nested_subcommands(&inner, &mut subcommands);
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
                i += 1;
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
    }
}

fn collect_nested_subcommands(inner: &str, out: &mut Vec<String>) {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return;
    }
    out.push(trimmed.to_owned());
    let nested = parse_shell_command(trimmed);
    for seg in nested.segments {
        if seg != trimmed {
            out.push(seg);
        }
    }
    out.extend(nested.subcommands);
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

fn match_command_segment_deny(pattern: &str, seg: &str) -> bool {
    let trimmed = seg.trim();
    if match_command_pattern(pattern, trimmed) {
        return true;
    }
    // For deny rules, also strip leading `VAR=value ` assignments (e.g. `FOO=1 rm -rf x`)
    // and subshell delimiters like `(rm -rf x)` so deny rules cannot be bypassed trivially.
    let stripped_wrappers = trimmed.trim_start_matches(['(', '{']).trim();
    if stripped_wrappers != trimmed && match_command_pattern(pattern, stripped_wrappers) {
        return true;
    }
    if let Some(after_env) = strip_leading_env_assignments(stripped_wrappers)
        && match_command_pattern(pattern, after_env)
    {
        return true;
    }
    false
}

fn strip_leading_env_assignments(mut s: &str) -> Option<&str> {
    let mut stripped = false;
    loop {
        s = s.trim_start();
        let tok_end = s.find(char::is_whitespace)?;
        let tok = &s[..tok_end];
        let Some((name, _)) = tok.split_once('=') else {
            break;
        };
        if !is_valid_env_name(name) {
            break;
        }
        stripped = true;
        s = &s[tok_end..];
    }
    let rest = s.trim_start();
    (stripped && !rest.is_empty()).then_some(rest)
}

fn is_valid_env_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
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
    let pat_segs: Vec<&str> = pattern.split('/').filter(|s| !s.is_empty()).collect();
    let txt_segs: Vec<&str> = text.split('/').filter(|s| !s.is_empty()).collect();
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

// ---------------------------------------------------------------- URL / domain matching

fn match_url_pattern(pattern: &str, url: &str) -> bool {
    let pat = pattern.trim();
    let u = url.trim();
    if pat.is_empty() || u.is_empty() {
        return false;
    }
    if let Some(domain_pat) = pat
        .strip_prefix("domain:")
        .or_else(|| pat.strip_prefix("DOMAIN:"))
    {
        let domain_pat = domain_pat.trim().to_ascii_lowercase();
        let Some(host) = extract_url_host(u) else {
            return false;
        };
        if domain_pat.is_empty() {
            return false;
        }
        return glob_match(&domain_pat, &host);
    }
    glob_match(pat, u)
}

fn extract_url_host(url: &str) -> Option<String> {
    let after_scheme = url.split_once("://").map_or(url, |(_, rest)| rest);
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .trim();
    if authority.is_empty() {
        return None;
    }
    // Strip optional `user:pass@`.
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split_once(']')?.0
    } else {
        host_port.split_once(':').map_or(host_port, |(h, _)| h)
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    (!host.is_empty()).then_some(host)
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
