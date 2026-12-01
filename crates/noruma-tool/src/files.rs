//! File tools: Read, Write, Edit, MultiEdit, and LS.

use std::path::PathBuf;

use noruma_llm::context::Error;
use serde::Deserialize;
use serde_json::value::RawValue;

use super::helpers::{capture, char_safe_len, max_out, resolve_path, slen};
use super::input::decode;
use super::schema::{Value, any_strings, map, prop, s};
use super::sys;
use super::tool::{
    Spec, Tool, ToolContext, ToolResult, allow_read_only, always, build, errorf, run_fn, text,
};

const MAX_LINE_LEN: usize = 2000;
const READ_OUTPUT_BONUS: i64 = 1000;

/// Reads a file with `cat -n` style line numbers and optional offset/limit.
pub fn new_read() -> Tool {
    build(Spec {
        name: "Read".into(),
        description: "Reads a file from the local filesystem and returns its contents with line numbers. Use offset/limit for large files. Always read a file before editing it.".into(),
        prompt: "file_path may be absolute or relative to the working directory. Output lines are prefixed with their 1-based line number.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("file_path", prop("string", "Path to the file to read.")),
                    ("offset", prop("integer", "1-based line to start from.")),
                    ("limit", prop("integer", "Max lines to read (default 2000).")),
                ])),
            ),
            ("required", any_strings(&["file_path"])),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(|_, input, tc| Box::pin(async move { run_read(input, tc) })),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ReadIn {
    file_path: String,
    offset: i64,
    limit: i64,
}

fn run_read(input: &RawValue, tc: Option<&ToolContext>) -> Result<ToolResult, Error> {
    let r#in: ReadIn = decode(input)?;
    let path = resolve_path(tc, &r#in.file_path);
    let info = match sys::stat(&path) {
        Ok(i) => i,
        Err(e) => {
            return Ok(errorf(format!(
                "Error reading {}: {}",
                r#in.file_path,
                sys::path_error("stat", &path, &e)
            )));
        }
    };
    if info.is_dir {
        return Ok(errorf(format!(
            "Error: {} is a directory, not a file. Use LS or Glob to list its contents.",
            r#in.file_path
        )));
    }
    let data = match sys::read_file(&path) {
        Ok(d) => d,
        Err(e) => {
            return Ok(errorf(format!(
                "Error reading {}: {}",
                r#in.file_path,
                sys::path_error("read", &path, &e)
            )));
        }
    };
    if is_binary(&data) {
        return Ok(text(format!(
            "[binary file {} not shown — {} bytes]",
            r#in.file_path,
            data.len()
        )));
    }
    let content = String::from_utf8_lossy(&data);
    let lines: Vec<&str> = content.split('\n').collect();
    let n = i64::try_from(lines.len()).unwrap_or(i64::MAX);
    let mut start: i64 = 0;
    if r#in.offset > 0 {
        start = r#in.offset - 1;
    }
    if start > n {
        start = n;
    }
    let limit = if r#in.limit <= 0 { 2000 } else { r#in.limit };
    let end = start.saturating_add(limit).min(n);
    let mut b = String::new();
    let (from, to) = (
        usize::try_from(start).unwrap_or(0),
        usize::try_from(end).unwrap_or(0),
    );
    for (i, line) in lines.iter().enumerate().take(to).skip(from) {
        b.push_str(&format!("{:6}\t", i + 1));
        if line.len() > MAX_LINE_LEN {
            let cut = char_safe_len(line, MAX_LINE_LEN as i64);
            b.push_str(&line[..cut]);
            b.push_str("… [line truncated]");
        } else {
            b.push_str(line);
        }
        b.push('\n');
    }
    if b.is_empty() {
        if data.is_empty() {
            return Ok(text("(file is empty)"));
        }
        return Ok(text("(no lines in the requested range)"));
    }
    Ok(text(read_capture(tc, &b, start)))
}

fn read_capture(tc: Option<&ToolContext>, s: &str, start: i64) -> String {
    let max = max_out(tc).saturating_add(READ_OUTPUT_BONUS);
    if slen(s) <= max {
        return s.to_owned();
    }
    let (head, head_lines) = head_within_budget(s, max);
    let next_offset = start.saturating_add(head_lines).saturating_add(1);
    format!(
        "{head}\n... [Read truncated to fit the output limit. Continue reading the file with Read offset={next_offset} (and an optional limit), or narrow with Grep/`sed -n`.] ..."
    )
}

fn head_within_budget(s: &str, max: i64) -> (&str, i64) {
    let count =
        |b: &str| i64::try_from(b.bytes().filter(|&c| c == b'\n').count()).unwrap_or(i64::MAX);
    if slen(s) <= max {
        return (s, count(s));
    }
    let m = char_safe_len(s, max);
    match s[..m].rfind('\n') {
        None => (&s[..m], 0),
        Some(cut) => {
            let head = &s[..=cut];
            (head, count(head))
        }
    }
}

/// Returns true if a NUL byte appears in the first 8000 bytes.
pub(crate) fn is_binary(data: &[u8]) -> bool {
    data.iter().take(8000).any(|&b| b == 0)
}

/// Creates or overwrites a file.
pub fn new_write() -> Tool {
    build(Spec {
        name: "Write".into(),
        description: "Writes a file to the local filesystem, creating parent directories and overwriting any existing file. Prefer Edit for modifying existing files.".into(),
        prompt: "Provide the complete file contents — Write replaces the whole file.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("file_path", prop("string", "Path of the file to write.")),
                    ("content", prop("string", "Full contents to write.")),
                ])),
            ),
            ("required", any_strings(&["file_path", "content"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(|_, input, tc| Box::pin(async move { run_write(input, tc) })),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct WriteIn {
    file_path: String,
    content: String,
}

fn run_write(input: &RawValue, tc: Option<&ToolContext>) -> Result<ToolResult, Error> {
    let r#in: WriteIn = decode(input)?;
    let path = resolve_path(tc, &r#in.file_path);
    let mut existed = false;
    if let Ok(info) = sys::stat(&path) {
        if info.is_dir {
            return Ok(errorf(format!(
                "Error: {} is an existing directory, not a file.",
                r#in.file_path
            )));
        }
        existed = true;
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(e) = sys::mkdir_all(parent, 0o755)
    {
        return Ok(errorf(format!(
            "Error creating directory: {}",
            sys::path_error("mkdir", parent, &e)
        )));
    }
    if let Err(e) = sys::write_file(&path, r#in.content.as_bytes(), 0o644) {
        return Ok(errorf(format!(
            "Error writing {}: {}",
            r#in.file_path,
            sys::path_error("write", &path, &e)
        )));
    }
    let verb = if existed { "Overwrote" } else { "Created" };
    Ok(text(format!(
        "{verb} {} ({} bytes)",
        r#in.file_path,
        r#in.content.len()
    )))
}

/// Exact string replacement with a uniqueness check.
pub fn new_edit() -> Tool {
    build(Spec {
        name: "Edit".into(),
        description: "Performs an exact string replacement in a file. old_string must match exactly once unless replace_all is set. Read the file first so old_string matches precisely.".into(),
        prompt: "old_string must match the file exactly (whitespace included) and be unique unless replace_all is true. new_string must differ from old_string.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("file_path", prop("string", "Path of the file to edit.")),
                    ("old_string", prop("string", "Exact text to replace.")),
                    ("new_string", prop("string", "Replacement text.")),
                    ("replace_all", prop("boolean", "Replace all occurrences.")),
                ])),
            ),
            ("required", any_strings(&["file_path", "old_string", "new_string"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(|_, input, tc| Box::pin(async move { run_edit(input, tc) })),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct EditIn {
    file_path: String,
    old_string: String,
    new_string: String,
    replace_all: bool,
}

fn run_edit(input: &RawValue, tc: Option<&ToolContext>) -> Result<ToolResult, Error> {
    let r#in: EditIn = decode(input)?;
    if r#in.old_string == r#in.new_string {
        return Ok(errorf("Error: old_string and new_string are identical"));
    }
    let path = resolve_path(tc, &r#in.file_path);
    let raw = match sys::read_file(&path) {
        Ok(d) => d,
        Err(e) => {
            return Ok(errorf(format!(
                "Error reading {}: {}",
                r#in.file_path,
                sys::path_error("read", &path, &e)
            )));
        }
    };
    let content = String::from_utf8_lossy(&raw);
    let count = content.matches(&r#in.old_string).count();
    if count == 0 {
        return Ok(errorf(format!(
            "Error: old_string not found in {}",
            r#in.file_path
        )));
    }
    if count > 1 && !r#in.replace_all {
        return Ok(errorf(format!(
            "Error: old_string is not unique in {} ({count} matches); add context or set replace_all",
            r#in.file_path
        )));
    }
    let updated = if r#in.replace_all {
        content.replace(&r#in.old_string, &r#in.new_string)
    } else {
        content.replacen(&r#in.old_string, &r#in.new_string, 1)
    };
    if let Err(e) = sys::write_file(&path, updated.as_bytes(), 0o644) {
        return Ok(errorf(format!(
            "Error writing {}: {}",
            r#in.file_path,
            sys::path_error("write", &path, &e)
        )));
    }
    Ok(text(format!(
        "Edited {} ({count} replacement(s))",
        r#in.file_path
    )))
}

/// Applies several exact replacements to one file atomically.
pub fn new_multi_edit() -> Tool {
    build(Spec {
        name: "MultiEdit".into(),
        description: "Applies several exact string replacements to a single file in one atomic operation. Edits are applied in order; if any old_string fails to match (or isn't unique without replace_all), the whole operation aborts and the file is left unchanged.".into(),
        prompt: "Use this instead of multiple Edit calls on the same file. Each edit's old_string must match the file as modified by the preceding edits. Read the file first.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    ("file_path", prop("string", "Path of the file to edit.")),
                    (
                        "edits",
                        Value::Object(map([
                            ("type", s("array")),
                            ("description", s("Edits to apply in order.")),
                            (
                                "items",
                                Value::Object(map([
                                    ("type", s("object")),
                                    (
                                        "properties",
                                        Value::Object(map([
                                            ("old_string", prop("string", "Exact text to replace.")),
                                            ("new_string", prop("string", "Replacement text.")),
                                            ("replace_all", prop("boolean", "Replace all occurrences.")),
                                        ])),
                                    ),
                                    ("required", any_strings(&["old_string", "new_string"])),
                                ])),
                            ),
                        ])),
                    ),
                ])),
            ),
            ("required", any_strings(&["file_path", "edits"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: None,
        run: run_fn(|_, input, tc| Box::pin(async move { run_multi_edit(input, tc) })),
        raw_input: false,
    })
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

fn run_multi_edit(input: &RawValue, tc: Option<&ToolContext>) -> Result<ToolResult, Error> {
    let r#in: MultiEditIn = decode(input)?;
    if r#in.edits.is_empty() {
        return Ok(errorf("Error: no edits provided"));
    }
    let path = resolve_path(tc, &r#in.file_path);
    let raw = match sys::read_file(&path) {
        Ok(d) => d,
        Err(e) => {
            return Ok(errorf(format!(
                "Error reading {}: {}",
                r#in.file_path,
                sys::path_error("read", &path, &e)
            )));
        }
    };
    let mut content = String::from_utf8_lossy(&raw).into_owned();
    let mut total: usize = 0;
    for (i, e) in r#in.edits.iter().enumerate() {
        let n = i + 1;
        if e.old_string == e.new_string {
            return Ok(errorf(format!(
                "Error in edit {n}: old_string and new_string are identical"
            )));
        }
        let count = content.matches(&e.old_string).count();
        if count == 0 {
            return Ok(errorf(format!("Error in edit {n}: old_string not found")));
        }
        if count > 1 && !e.replace_all {
            return Ok(errorf(format!(
                "Error in edit {n}: old_string is not unique ({count} matches); add context or set replace_all"
            )));
        }
        content = if e.replace_all {
            content.replace(&e.old_string, &e.new_string)
        } else {
            content.replacen(&e.old_string, &e.new_string, 1)
        };
        total += count;
    }
    if let Err(e) = sys::write_file(&path, content.as_bytes(), 0o644) {
        return Ok(errorf(format!(
            "Error writing {}: {}",
            r#in.file_path,
            sys::path_error("write", &path, &e)
        )));
    }
    Ok(text(format!(
        "Applied {} edits to {} ({total} replacement(s))",
        r#in.edits.len(),
        r#in.file_path
    )))
}

/// Lists a directory (non-recursive), directories first.
pub fn new_ls() -> Tool {
    build(Spec {
        name: "LS".into(),
        description: "Lists the files and subdirectories of a directory (non-recursive). Use Glob to match by pattern across depth, or Grep to search contents.".into(),
        prompt: "path may be absolute or relative to the working directory; defaults to the working directory.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([(
                    "path",
                    prop("string", "Directory to list (default working directory)."),
                )])),
            ),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(|_, input, tc| Box::pin(async move { run_ls(input, tc) })),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct PathIn {
    path: String,
}

fn run_ls(input: &RawValue, tc: Option<&ToolContext>) -> Result<ToolResult, Error> {
    let r#in: PathIn = decode(input)?;
    let mut dir = if !r#in.path.is_empty() {
        resolve_path(tc, &r#in.path)
    } else if let Some(ctx) = tc
        && !ctx.working_dir.is_empty()
    {
        PathBuf::from(&ctx.working_dir)
    } else {
        PathBuf::from(".")
    };
    if dir.as_os_str().is_empty() {
        dir = PathBuf::from(".");
    }
    let (mut entries, err) = sys::read_dir(&dir);
    if let Some(e) = err {
        return Ok(errorf(format!(
            "Error listing {}: {}",
            r#in.path,
            sys::path_error("open", &dir, &e)
        )));
    }
    if entries.is_empty() {
        return Ok(text("(empty directory)"));
    }
    entries.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.cmp(&b.name)));
    let mut b = String::new();
    for e in &entries {
        b.push_str(&e.name);
        if e.is_dir {
            b.push_str("/\n");
            continue;
        }
        let size = e.info().map_or(0, |i| i.size);
        b.push_str(&format!("\t{size} bytes\n"));
    }
    Ok(text(capture(tc, &b)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_and_budget() {
        assert!(is_binary(&[0, 1, 2]));
        assert!(!is_binary(&[1; 9000]));
        let (h, n) = head_within_budget("aa\nbb\ncc", 5);
        assert_eq!((h, n), ("aa\n", 1));
        let (h, n) = head_within_budget("aaaaaa", 3);
        assert_eq!((h, n), ("aaa", 0));
    }
}
