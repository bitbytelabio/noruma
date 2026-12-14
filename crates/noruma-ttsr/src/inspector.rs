//! Tool-argument projection for TTSR matching: extracts candidate file paths, per-file edit
//! digests (added/replacement code only), and reconstructed source strings from both finalized
//! and partial streaming JSON payloads.

use std::sync::LazyLock;

use noruma_tool::edit::apply_patch;
use regex::Regex;
use serde_json::Value;

/// Isolated file-scoped digest extracted from a tool call (so `tool:edit(*.rs)` never triggers
/// on a sibling `.md` edit inside a multi-file call).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FileDigest {
    pub path: String,
    pub digest: String,
}

/// Extracted matching metadata for one tool call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolInspection {
    /// Candidate file paths referenced by this tool call.
    pub paths: Vec<String>,
    /// Per-file isolated digests (preferred over `combined_digest` when non-empty).
    pub entries: Vec<FileDigest>,
    /// Combined reconstructed source/command digest when per-file entries do not apply.
    pub combined_digest: Option<String>,
}

/// Inspects a finalized JSON tool argument payload.
pub fn inspect_tool_final(tool_name: &str, raw_json: &str) -> ToolInspection {
    let Ok(val) = serde_json::from_str::<Value>(raw_json) else {
        return inspect_tool_partial(tool_name, raw_json);
    };
    let Some(obj) = val.as_object() else {
        return ToolInspection::default();
    };

    let lower = tool_name.to_ascii_lowercase();
    match lower.as_str() {
        "write" => {
            let path = first_string(obj, &["file_path", "path"]);
            let content = first_string(obj, &["content"]).unwrap_or_default();
            if let Some(p) = path {
                ToolInspection {
                    paths: vec![p.clone()],
                    entries: vec![FileDigest {
                        path: p,
                        digest: content,
                    }],
                    combined_digest: None,
                }
            } else {
                ToolInspection {
                    paths: Vec::new(),
                    entries: Vec::new(),
                    combined_digest: (!content.is_empty()).then_some(content),
                }
            }
        }
        "apply_patch" => first_string(obj, &["input"])
            .and_then(|p| project_apply_patch(&p))
            .unwrap_or_default(),
        "edit" if obj.get("input").is_some_and(Value::is_string) => first_string(obj, &["input"])
            .and_then(|p| project_hashline(&p))
            .unwrap_or_default(),
        "edit" => {
            let path = first_string(obj, &["file_path", "path"]);
            // Only inspect `new_string` / `newText` (or `edits[].new_string`) so removing an
            // anti-pattern in `old_string` does not false-trigger.
            let digest = first_string(obj, &["new_string", "newText"]).unwrap_or_default();
            if digest.is_empty()
                && let Some(edits) = obj.get("edits").and_then(Value::as_array)
            {
                return inspect_edits_array(path.as_deref(), edits);
            }
            if let Some(p) = path {
                ToolInspection {
                    paths: vec![p.clone()],
                    entries: vec![FileDigest { path: p, digest }],
                    combined_digest: None,
                }
            } else {
                ToolInspection {
                    paths: Vec::new(),
                    entries: Vec::new(),
                    combined_digest: (!digest.is_empty()).then_some(digest),
                }
            }
        }
        "multiedit" | "multi_edit" => {
            let top_path = first_string(obj, &["file_path", "path"]);
            if let Some(edits) = obj.get("edits").and_then(Value::as_array) {
                inspect_edits_array(top_path.as_deref(), edits)
            } else {
                ToolInspection {
                    paths: top_path.into_iter().collect(),
                    entries: Vec::new(),
                    combined_digest: None,
                }
            }
        }
        "astedit" => {
            let paths = extract_generic_paths(obj);
            let outs: Vec<String> = obj
                .get("ops")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|op| op.as_object().and_then(|m| first_string(m, &["out"])))
                .filter(|s| !s.is_empty())
                .collect();
            let digest = outs.join("\n");
            if !paths.is_empty() {
                let entries = paths
                    .iter()
                    .map(|p| FileDigest {
                        path: p.clone(),
                        digest: digest.clone(),
                    })
                    .collect();
                ToolInspection {
                    paths,
                    entries,
                    combined_digest: None,
                }
            } else {
                ToolInspection {
                    paths: Vec::new(),
                    entries: Vec::new(),
                    combined_digest: (!digest.is_empty()).then_some(digest),
                }
            }
        }
        "bash" => {
            let cmd = first_string(obj, &["command"]);
            let mut out = ToolInspection {
                paths: extract_generic_paths(obj),
                entries: Vec::new(),
                combined_digest: None,
            };
            if let Some(patch) = cmd.as_deref().and_then(bash_patch)
                && let Some(proj) = project_apply_patch(&patch)
            {
                out.paths.extend(proj.paths);
                out.entries = proj.entries;
            }
            out.combined_digest = cmd;
            out
        }
        _ => ToolInspection {
            paths: extract_generic_paths(obj),
            entries: Vec::new(),
            combined_digest: None,
        },
    }
}

/// Inspects a partial streaming JSON buffer (tolerant of truncated strings/objects) so
/// `tool:edit(*.rs)` and `tool:write(*.ts)` can intercept mid-token before tool execution.
pub fn inspect_tool_partial(tool_name: &str, partial_json: &str) -> ToolInspection {
    let lower = tool_name.to_ascii_lowercase();
    let path = extract_partial_json_string(partial_json, "file_path")
        .or_else(|| extract_partial_json_string(partial_json, "path"));

    match lower.as_str() {
        "apply_patch" => extract_partial_json_string(partial_json, "input")
            .and_then(|p| project_apply_patch(&p))
            .unwrap_or_default(),
        "edit" if path.is_none() && partial_json.contains("\"input\"") => {
            extract_partial_json_string(partial_json, "input")
                .and_then(|p| project_hashline(&p))
                .unwrap_or_default()
        }
        "write" => {
            let content = extract_partial_json_string(partial_json, "content");
            match (path, content) {
                (Some(p), Some(c)) => ToolInspection {
                    paths: vec![p.clone()],
                    entries: vec![FileDigest { path: p, digest: c }],
                    combined_digest: None,
                },
                (Some(p), None) => ToolInspection {
                    paths: vec![p],
                    entries: Vec::new(),
                    combined_digest: Some(String::new()),
                },
                (None, Some(c)) => ToolInspection {
                    paths: Vec::new(),
                    entries: Vec::new(),
                    combined_digest: Some(c),
                },
                (None, None) => ToolInspection {
                    paths: Vec::new(),
                    entries: Vec::new(),
                    combined_digest: Some(String::new()),
                },
            }
        }
        "edit" => {
            let new_str = extract_partial_json_string(partial_json, "new_string")
                .or_else(|| extract_partial_json_string(partial_json, "newText"));
            match (path, new_str) {
                (Some(p), Some(c)) => ToolInspection {
                    paths: vec![p.clone()],
                    entries: vec![FileDigest { path: p, digest: c }],
                    combined_digest: None,
                },
                (Some(p), None) => ToolInspection {
                    paths: vec![p],
                    entries: Vec::new(),
                    combined_digest: Some(String::new()),
                },
                (None, Some(c)) => ToolInspection {
                    paths: Vec::new(),
                    entries: Vec::new(),
                    combined_digest: Some(c),
                },
                (None, None) => ToolInspection {
                    paths: Vec::new(),
                    entries: Vec::new(),
                    combined_digest: Some(String::new()),
                },
            }
        }
        "multiedit" | "multi_edit" => {
            let pieces = extract_all_partial_json_strings(partial_json, "new_string");
            let joined = pieces.join("\n");
            match (path, !joined.is_empty()) {
                (Some(p), true) => ToolInspection {
                    paths: vec![p.clone()],
                    entries: vec![FileDigest {
                        path: p,
                        digest: joined,
                    }],
                    combined_digest: None,
                },
                (Some(p), false) => ToolInspection {
                    paths: vec![p],
                    entries: Vec::new(),
                    combined_digest: Some(String::new()),
                },
                (None, true) => ToolInspection {
                    paths: Vec::new(),
                    entries: Vec::new(),
                    combined_digest: Some(joined),
                },
                (None, false) => ToolInspection {
                    paths: Vec::new(),
                    entries: Vec::new(),
                    combined_digest: Some(String::new()),
                },
            }
        }
        "astedit" => {
            let paths = extract_partial_json_string_array(partial_json, "paths");
            let outs = extract_all_partial_json_strings(partial_json, "out");
            let digest = outs.join("\n");
            if !paths.is_empty() && !digest.is_empty() {
                let entries = paths
                    .iter()
                    .map(|p| FileDigest {
                        path: p.clone(),
                        digest: digest.clone(),
                    })
                    .collect();
                ToolInspection {
                    paths,
                    entries,
                    combined_digest: None,
                }
            } else if !paths.is_empty() {
                ToolInspection {
                    paths,
                    entries: Vec::new(),
                    combined_digest: Some(String::new()),
                }
            } else {
                ToolInspection {
                    paths: Vec::new(),
                    entries: Vec::new(),
                    combined_digest: Some(digest),
                }
            }
        }
        "bash" => {
            let cmd = extract_partial_json_string(partial_json, "command");
            let mut out = ToolInspection {
                paths: path.into_iter().collect(),
                entries: Vec::new(),
                combined_digest: None,
            };
            if let Some(patch) = cmd.as_deref().and_then(bash_patch)
                && let Some(proj) = project_apply_patch(&patch)
            {
                out.paths.extend(proj.paths);
                out.entries = proj.entries;
            }
            out.combined_digest = cmd;
            out
        }
        _ => ToolInspection {
            paths: path.into_iter().collect(),
            entries: Vec::new(),
            combined_digest: None,
        },
    }
}

/// The patch text of a shell `apply_patch` invocation.
fn bash_patch(cmd: &str) -> Option<String> {
    if !apply_patch::is_bash_apply_patch(cmd) {
        return None;
    }
    apply_patch::extract_from_bash(cmd)
}

/// Collects per-file digests from added lines, in first-seen path order.
#[derive(Default)]
struct DigestBuilder {
    paths: Vec<String>,
    entries: Vec<FileDigest>,
}

impl DigestBuilder {
    fn path(&mut self, p: &str) -> usize {
        let p = p.trim();
        if !self.paths.iter().any(|x| x == p) {
            self.paths.push(p.to_owned());
        }
        match self.entries.iter().position(|e| e.path == p) {
            Some(i) => i,
            None => {
                self.entries.push(FileDigest {
                    path: p.to_owned(),
                    digest: String::new(),
                });
                self.entries.len() - 1
            }
        }
    }

    fn add(&mut self, at: usize, line: &str) {
        let d = &mut self.entries[at].digest;
        if !d.is_empty() {
            d.push('\n');
        }
        d.push_str(line);
    }

    fn finish(self) -> Option<ToolInspection> {
        (!self.paths.is_empty()).then_some(ToolInspection {
            paths: self.paths,
            entries: self.entries,
            combined_digest: None,
        })
    }
}

/// Added lines per file of a Codex `*** Begin Patch` envelope; a move attributes the rest of
/// the update to its destination.
fn project_apply_patch(patch: &str) -> Option<ToolInspection> {
    let mut b = DigestBuilder::default();
    let mut cur = None;
    for line in patch.lines() {
        if let Some(p) = line
            .strip_prefix("*** Add File: ")
            .or_else(|| line.strip_prefix("*** Update File: "))
            .or_else(|| line.strip_prefix("*** Move to: "))
        {
            cur = Some(b.path(p));
        } else if let Some(p) = line.strip_prefix("*** Delete File: ") {
            b.path(p);
            cur = None;
        } else if line.starts_with("*** ") {
            continue;
        } else if let (Some(at), Some(added)) = (cur, line.strip_prefix('+')) {
            b.add(at, added);
        }
    }
    b.finish()
}

static HASHLINE_HEADER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\[(.+?)(?:#([0-9a-fA-F]{4}))?\]$").expect("fixed pattern compiles")
});

fn parse_hashline_header(line: &str) -> Option<String> {
    let trimmed = line.trim_end();
    let c = HASHLINE_HEADER.captures(trimmed)?;
    let raw = c[1].trim();
    if raw.is_empty() || raw.contains(']') {
        return None;
    }
    let unquoted = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        .unwrap_or(raw)
        .trim();
    (!unquoted.is_empty()).then(|| unquoted.to_owned())
}

/// `+` body rows per `[PATH#TAG]` (or tagless `[PATH]`) section of a hashline patch; `MV`
/// destinations inherit and receive subsequent edits.
fn project_hashline(patch: &str) -> Option<ToolInspection> {
    let mut b = DigestBuilder::default();
    let mut cur = None;
    for line in patch.lines() {
        if let Some(path) = parse_hashline_header(line) {
            cur = Some(b.path(&path));
        } else if let (Some(src), Some(dest)) = (cur, line.strip_prefix("MV ")) {
            let dest = dest.trim().trim_matches('"').trim_matches('\'').trim();
            if !dest.is_empty() {
                let existing = b.entries[src].digest.clone();
                let dst = b.path(dest);
                if !existing.is_empty() {
                    b.add(dst, &existing);
                }
                cur = Some(dst);
            }
        } else if let (Some(at), Some(added)) = (cur, line.strip_prefix('+')) {
            b.add(at, added);
        }
    }
    b.finish()
}

fn inspect_edits_array(top_path: Option<&str>, edits: &[Value]) -> ToolInspection {
    let mut order: Vec<String> = Vec::new();
    let mut grouped: std::collections::HashMap<String, Vec<String>> =
        std::collections::HashMap::new();
    let mut pathless: Vec<String> = Vec::new();

    for item in edits {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let piece = first_string(obj, &["new_string", "newText", "content"]).unwrap_or_default();
        let entry_path =
            first_string(obj, &["file_path", "path"]).or_else(|| top_path.map(str::to_owned));
        if let Some(p) = entry_path {
            if !grouped.contains_key(&p) {
                order.push(p.clone());
            }
            grouped.entry(p).or_default().push(piece);
        } else if !piece.is_empty() {
            pathless.push(piece);
        }
    }

    let mut entries = Vec::with_capacity(order.len());
    for p in &order {
        let joined = grouped
            .remove(p)
            .unwrap_or_default()
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        entries.push(FileDigest {
            path: p.clone(),
            digest: joined,
        });
    }
    let combined_digest = if entries.is_empty() && !pathless.is_empty() {
        Some(pathless.join("\n"))
    } else {
        None
    };
    ToolInspection {
        paths: order,
        entries,
        combined_digest,
    }
}

fn first_string(obj: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|k| obj.get(*k).and_then(Value::as_str))
        .map(str::to_owned)
}

fn extract_generic_paths(obj: &serde_json::Map<String, Value>) -> Vec<String> {
    let mut out = Vec::new();
    for k in ["file_path", "path"] {
        if let Some(s) = obj.get(k).and_then(Value::as_str)
            && !s.is_empty()
            && !out.iter().any(|x| x == s)
        {
            out.push(s.to_owned());
        }
    }
    if let Some(arr) = obj.get("paths").and_then(Value::as_array) {
        for item in arr {
            if let Some(s) = item.as_str()
                && !s.is_empty()
                && !out.iter().any(|x| x == s)
            {
                out.push(s.to_owned());
            }
        }
    }
    out
}

/// Extracts the first decoded JSON string value for `key` from a possibly incomplete JSON buffer.
pub(crate) fn extract_partial_json_string(raw: &str, key: &str) -> Option<String> {
    extract_all_partial_json_strings(raw, key)
        .into_iter()
        .next()
}

/// Extracts all decoded JSON string values for `key` from a possibly incomplete JSON buffer.
fn extract_all_partial_json_strings(raw: &str, key: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        // Scan to the next JSON string token.
        if bytes[i] != b'"' {
            i += 1;
            continue;
        }
        let (tok, next_i, closed) = decode_json_string(raw, i);
        i = next_i;
        if !closed {
            break;
        }
        // Check if this string is followed by `:` (making it an object key).
        let mut j = i;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if j >= bytes.len() || bytes[j] != b':' {
            continue;
        }
        j += 1;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if tok == key && j < bytes.len() && bytes[j] == b'"' {
            let (val, val_next, _) = decode_json_string(raw, j);
            out.push(val);
            i = val_next;
        }
    }
    out
}

/// Extracts decoded string elements from a JSON string array under `key` in a partial buffer.
fn extract_partial_json_string_array(raw: &str, key: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] != b'"' {
            i += 1;
            continue;
        }
        let (tok, next_i, closed) = decode_json_string(raw, i);
        i = next_i;
        if !closed {
            break;
        }
        let mut j = i;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if j >= bytes.len() || bytes[j] != b':' {
            continue;
        }
        j += 1;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if tok == key && j < bytes.len() && bytes[j] == b'[' {
            j += 1;
            while j < bytes.len() {
                while j < bytes.len() && (bytes[j].is_ascii_whitespace() || bytes[j] == b',') {
                    j += 1;
                }
                if j >= bytes.len() || bytes[j] == b']' {
                    break;
                }
                if bytes[j] != b'"' {
                    break;
                }
                let (val, val_next, elem_closed) = decode_json_string(raw, j);
                j = val_next;
                if elem_closed && !val.is_empty() && !out.iter().any(|x| x == &val) {
                    out.push(val);
                }
                if !elem_closed {
                    break;
                }
            }
            i = j;
        }
    }
    out
}

fn read_hex_unit(chars: &mut impl Iterator<Item = (usize, char)>) -> Option<u32> {
    let mut n = 0;
    for _ in 0..4 {
        n = n * 16 + chars.next()?.1.to_digit(16)?;
    }
    Some(n)
}
fn decode_json_string(raw: &str, start_quote: usize) -> (String, usize, bool) {
    let mut out = String::new();
    let mut chars = raw[start_quote + 1..].char_indices().peekable();
    while let Some((rel, ch)) = chars.next() {
        match ch {
            '"' => return (out, start_quote + 1 + rel + 1, true),
            '\\' => match chars.next() {
                Some((_, '"')) => out.push('"'),
                Some((_, '\\')) => out.push('\\'),
                Some((_, '/')) => out.push('/'),
                Some((_, 'b')) => out.push('\u{0008}'),
                Some((_, 'f')) => out.push('\u{000C}'),
                Some((_, 'n')) => out.push('\n'),
                Some((_, 'r')) => out.push('\r'),
                Some((_, 't')) => out.push('\t'),
                Some((_, 'u')) => {
                    let Some(high) = read_hex_unit(&mut chars) else {
                        break;
                    };
                    let code = if (0xd800..=0xdbff).contains(&high) {
                        if chars.next().map(|p| p.1) != Some('\\')
                            || chars.next().map(|p| p.1) != Some('u')
                        {
                            break;
                        }
                        let Some(low) = read_hex_unit(&mut chars) else {
                            break;
                        };
                        if !(0xdc00..=0xdfff).contains(&low) {
                            break;
                        }
                        0x10000 + ((high - 0xd800) << 10) + low - 0xdc00
                    } else {
                        high
                    };
                    let Some(c) = char::from_u32(code) else {
                        break;
                    };
                    out.push(c);
                }
                Some((_, other)) => out.push(other),
                None => return (out, raw.len(), false),
            },
            c => out.push(c),
        }
    }
    (out, raw.len(), false)
}

#[cfg(test)]
mod tests {

    #[test]
    fn partial_surrogates() {
        let s = r#"{"file_path":"a.txt","content":"A\uD834\uDD1EB"}"#;
        let split = s.find(r"\uDD1E").unwrap();
        assert_eq!(
            inspect_tool_partial("Write", &s[..split]).entries[0].digest,
            "A"
        );
        assert_eq!(inspect_tool_partial("Write", s).entries[0].digest, "A𝄞B");
    }

    use super::*;

    #[test]
    fn apply_patch_projects_added_lines() {
        let patch = "*** Begin Patch\n*** Update File: src/a.rs\n@@ fn a()\n-let x = s;\n+let x = Box::leak(s);\n*** End Patch";
        let json = serde_json::json!({ "input": patch }).to_string();
        let res = inspect_tool_final("apply_patch", &json);
        assert_eq!(res.paths, ["src/a.rs"]);
        assert_eq!(res.entries[0].path, "src/a.rs");
        assert!(res.entries[0].digest.contains("Box::leak"));
        assert!(!res.entries[0].digest.contains("let x = s;"));
        let partial = &json[..json.len() - 20];
        let res = inspect_tool_partial("apply_patch", partial);
        assert!(res.entries[0].digest.contains("Box::leak"));
        let cmd = format!("apply_patch <<'EOF'\n{patch}\nEOF");
        let res = inspect_tool_final("Bash", &serde_json::json!({ "command": cmd }).to_string());
        assert_eq!(res.entries[0].path, "src/a.rs");
        assert!(
            res.combined_digest
                .is_some_and(|c| c.starts_with("apply_patch"))
        );
    }

    #[test]
    fn hashline_projects_body_rows() {
        let json =
            serde_json::json!({ "input": "[src/a.rs#1A2B]\nPUT 1.=1:\n+Box::leak(s)" }).to_string();
        let res = inspect_tool_final("Edit", &json);
        assert_eq!(res.paths, ["src/a.rs"]);
        assert_eq!(res.entries[0].digest, "Box::leak(s)");
        let res = inspect_tool_partial("Edit", &json[..json.len() - 2]);
        assert_eq!(res.entries[0].path, "src/a.rs");

        // Lowercase tags, quoted paths, tagless creation headers, and MV destinations.
        let json2 = serde_json::json!({
            "input": "[\"src/a b.rs\"#1a2b]\n+let x = 1;\nMV src/moved.rs\n[src/new.rs]\n+Box::leak(s)"
        })
        .to_string();
        let res2 = inspect_tool_final("Edit", &json2);
        assert_eq!(res2.paths, ["src/a b.rs", "src/moved.rs", "src/new.rs"]);
        assert!(res2.entries[1].digest.contains("let x = 1;"));
        assert!(res2.entries[2].digest.contains("Box::leak(s)"));
    }

    #[test]
    fn astedit_inspects_out_not_pat() {
        let json = serde_json::json!({
            "ops": [{"pat": "Box::leak($X)", "out": "Arc::from($X)"}],
            "paths": ["src/a.rs"]
        })
        .to_string();
        let res = inspect_tool_final("AstEdit", &json);
        assert_eq!(res.paths, ["src/a.rs"]);
        assert_eq!(res.entries[0].digest, "Arc::from($X)");
        assert!(!res.entries[0].digest.contains("Box::leak"));
    }

    #[test]
    fn edit_ignores_old_string_and_inspects_new_string() {
        let json = r#"{"file_path":"src/lib.rs","old_string":"Box::leak(s)","new_string":"Arc::<str>::from(s)"}"#;
        let res = inspect_tool_final("Edit", json);
        assert_eq!(res.paths, vec!["src/lib.rs"]);
        assert_eq!(res.entries.len(), 1);
        assert_eq!(res.entries[0].digest, "Arc::<str>::from(s)");
    }

    #[test]
    fn multiedit_isolates_multiple_files() {
        let json = r#"{"edits":[{"file_path":"docs/notes.md","new_string":"as any example"},{"file_path":"src/app.ts","new_string":"const x: unknown = y;"}]}"#;
        let res = inspect_tool_final("MultiEdit", json);
        assert_eq!(res.paths, vec!["docs/notes.md", "src/app.ts"]);
        assert_eq!(res.entries[0].path, "docs/notes.md");
        assert!(res.entries[0].digest.contains("as any"));
        assert_eq!(res.entries[1].path, "src/app.ts");
        assert!(!res.entries[1].digest.contains("as any"));
    }

    #[test]
    fn partial_streaming_extracts_path_and_unescaped_new_string() {
        let partial = r#"{"file_path":"src/main.rs","old_string":"old","new_string":"let x = Box::leak(\n  \"hi\""#;
        let res = inspect_tool_partial("Edit", partial);
        assert_eq!(res.paths, vec!["src/main.rs"]);
        assert_eq!(res.entries.len(), 1);
        assert_eq!(res.entries[0].digest, "let x = Box::leak(\n  \"hi\"");
    }

    #[test]
    fn partial_edit_skips_old_string_before_new_string_arrives() {
        let partial = r#"{"file_path":"src/main.rs","old_string":"Box::leak(s)"#;
        let res = inspect_tool_partial("Edit", partial);
        assert_eq!(res.paths, vec!["src/main.rs"]);
        assert!(res.entries.is_empty());
        assert_eq!(res.combined_digest.as_deref(), Some(""));
    }
}
