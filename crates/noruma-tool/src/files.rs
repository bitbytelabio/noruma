//! File tools: Read and Write.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

use base64::Engine as _;
use noruma_llm::types::ContentBlock;
use regex::Regex;
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::docs;
use crate::edit::EditEnv;
use crate::edit::hashline::format::{
    compute_file_hash, format_hashline_header, split_addressable_file_lines,
};
use crate::edit::normalize::Decoded;
use crate::edit::write::{PlannedWrite, display_path, file_mode, record_snapshot, snap_key};
use crate::error::Result;
use crate::helpers::{capture, char_safe_len, max_out, resolve_path};
use crate::input::decode;
use crate::sandbox::{FileAccess, PathAccess};
use crate::schema::{Value, any_strings, map, prop, s};
use crate::sys;
use crate::tool::{
    Spec, Tool, ToolContext, ToolResult, allow_read_only, always, build, error_result, run_fn, text,
};
use crate::walk::split_delimited_path_entry;

const MAX_LINE_LEN: usize = 2000;
const READ_OUTPUT_BONUS: usize = 1000;

/// Reads files (with line selectors), directories, images, PDF/DOCX text, archives, and SQLite.
#[must_use]
pub fn read_tool(env: &Arc<EditEnv>) -> Tool {
    let env = Arc::clone(env);
    build(Spec {
        name: "Read".into(),
        description: "Reads a file from the local filesystem and returns its contents with line numbers. Also lists directories, shows images, extracts PDF/DOCX text, lists and reads zip/tar archive members (archive.zip/member/path), and inspects SQLite databases (db.sqlite:table). Use offset/limit or a line selector for large files. Always read a file before editing it.".into(),
        prompt: "file_path may be absolute or relative to the working directory. Output lines are prefixed with their 1-based line number.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([
                    (
                        "file_path",
                        prop(
                            "string",
                            "Path to the file to read; may end with a selector :N, :N-M, :N+K, :N-, :-K, comma lists (:5-9,20-30), or :raw",
                        ),
                    ),
                    ("offset", prop("integer", "1-based line to start from.")),
                    ("limit", prop("integer", "Max lines to read (default 2000).")),
                ])),
            ),
            ("required", any_strings(&["file_path"])),
        ])),
        read_only: always(),
        concurrent: always(),
        permissions: allow_read_only(),
        run: run_fn(move |_, input, tc| {
            let env = Arc::clone(&env);
            Box::pin(async move { run_read(&env, input, tc).await })
        }),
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

const DEFAULT_LIMIT: i64 = 2000;
const MAX_DIR_ENTRIES: usize = 1000;
const MAX_IMAGE_BYTES: usize = 5 * 1024 * 1024;

// Selector grammar (omp v18.0.5 `tools/path-utils.ts`): `N` and `N-` read from N onward,
// `N-M` and `N..M` are inclusive, `N+K` reads K lines; chunks join with `,`; `raw` combines
// with a range as `raw:N-M` or `N-M:raw`.
const RANGE_CHUNK: &str = r"L?\d+(?:(?:[-+]|\.\.)L?\d+|-|\.\.)?";

static RANGE_LIST: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!("(?i)^{RANGE_CHUNK}(?:,{RANGE_CHUNK})*$")).expect("fixed pattern compiles")
});
static TAIL_SPEC: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^-(\d+)$").expect("fixed pattern compiles"));
static RANGE_PIECE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^L?(\d+)(?:(\.\.|[-+])(?:L?(\d+))?)?$").expect("fixed pattern compiles")
});

/// A 1-based inclusive line range; `None` end reads to EOF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LineRange {
    start: usize,
    end: Option<usize>,
}

/// Which lines to show and how.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct View {
    ranges: Vec<LineRange>,
    /// Last `k` lines (`:-K` selector).
    tail: Option<usize>,
    raw: bool,
}

fn parse_range_chunk(chunk: &str, multi: bool) -> std::result::Result<Option<LineRange>, String> {
    let Some(c) = RANGE_PIECE.captures(chunk) else {
        return Ok(None);
    };
    let start: usize = c[1]
        .parse()
        .map_err(|_| format!("Invalid line number {}", &c[1]))?;
    if start < 1 {
        return Err("Line selector 0 is invalid; lines are 1-indexed. Use :1.".into());
    }
    let rhs: Option<usize> = match c.get(3) {
        Some(m) => Some(
            m.as_str()
                .parse()
                .map_err(|_| format!("Invalid line number {}", m.as_str()))?,
        ),
        None => None,
    };
    let end =
        match c.get(2).map(|m| m.as_str()) {
            None => multi.then_some(start),
            Some("+") => match rhs {
                Some(k) if k >= 1 => Some(start.checked_add(k - 1).ok_or_else(|| {
                    format!("Invalid range {start}+{k}: line number out of range.")
                })?),
                _ => {
                    return Err(format!(
                        "Invalid range {start}+{}: count must be >= 1.",
                        rhs.unwrap_or(0)
                    ));
                }
            },
            Some(_) => match rhs {
                Some(e) if e < start => {
                    return Err(format!("Invalid range {start}-{e}: end must be >= start."));
                }
                e => e,
            },
        };
    Ok(Some(LineRange { start, end }))
}

/// Sorted ranges with overlapping and adjacent ones merged; an open-ended range absorbs the rest.
fn parse_line_ranges(sel: &str) -> std::result::Result<Option<Vec<LineRange>>, String> {
    let chunks: Vec<&str> = sel.split(',').collect();
    let multi = chunks.len() > 1;
    let mut parsed = Vec::new();
    for chunk in chunks {
        match parse_range_chunk(chunk, multi)? {
            Some(r) => parsed.push(r),
            None => return Ok(None),
        }
    }
    parsed.sort_by_key(|r| r.start);
    let mut merged: Vec<LineRange> = Vec::new();
    for cur in parsed {
        match merged.last_mut() {
            Some(last) => {
                let Some(last_end) = last.end else { continue };
                if cur.start <= last_end.saturating_add(1) {
                    if cur.end.is_none_or(|e| e > last_end) {
                        last.end = cur.end;
                    }
                } else {
                    merged.push(cur);
                }
            }
            None => merged.push(cur),
        }
    }
    Ok(Some(merged))
}

fn parse_tail(sel: &str) -> std::result::Result<Option<usize>, String> {
    let Some(c) = TAIL_SPEC.captures(sel) else {
        return Ok(None);
    };
    let k: usize = c[1]
        .parse()
        .map_err(|_| format!("Invalid tail count {}", &c[1]))?;
    if k < 1 {
        return Err("Invalid tail selector -0: count must be >= 1.".into());
    }
    Ok(Some(k))
}

fn is_raw(s: &str) -> bool {
    s.eq_ignore_ascii_case("raw")
}

/// Splits a trailing selector (`:N-M`, `:-K`, `:raw`, `:raw:N-M`, `:N-M:raw`) off `path`.
fn split_selector(path: &str) -> std::result::Result<Option<(&str, View)>, String> {
    let Some(colon) = path.rfind(':').filter(|&c| c > 0) else {
        return Ok(None);
    };
    let candidate = &path[colon + 1..];
    let is_range = |s: &str| RANGE_LIST.is_match(s) || TAIL_SPEC.is_match(s);
    if !is_range(candidate) && !is_raw(candidate) {
        return Ok(None);
    }
    let mut base = &path[..colon];
    let mut raw = is_raw(candidate);
    let mut range = (!raw).then_some(candidate);
    if let Some(inner) = base.rfind(':').filter(|&c| c > 0) {
        let inner_sel = &base[inner + 1..];
        if (is_raw(inner_sel) && !raw) || (is_range(inner_sel) && raw) {
            if is_raw(inner_sel) {
                raw = true;
            } else {
                range = Some(inner_sel);
            }
            base = &base[..inner];
        }
    }
    let (ranges, tail) = match range {
        Some(r) => {
            if let Some(k) = parse_tail(r)? {
                (Vec::new(), Some(k))
            } else {
                (parse_line_ranges(r)?.unwrap_or_default(), None)
            }
        }
        None => (Vec::new(), None),
    };
    Ok(Some((base, View { ranges, tail, raw })))
}

/// What the path names after selector and container resolution.
enum Target {
    Path(PathBuf),
    /// A member of a zip/tar archive, or a table of a SQLite database.
    Inside(PathBuf, String),
}

/// Longest existing-file prefix of `p` with the rest as a member, split on `/` or a final `:`.
fn split_container(access: &FileAccess, p: &Path) -> Option<(PathBuf, String)> {
    let s = p.to_string_lossy();
    if let Some((db, table)) = s.rsplit_once(':')
        && !table.is_empty()
        && !table.contains('/')
        && access.is_file(Path::new(db))
    {
        return Some((PathBuf::from(db), table.to_owned()));
    }
    let mut prefix = p.to_path_buf();
    while prefix.pop() {
        if prefix.as_os_str().is_empty() {
            break;
        }
        if access.is_file(&prefix) {
            let rest = p.strip_prefix(&prefix).ok()?.to_string_lossy().into_owned();
            return Some((prefix, rest));
        }
        if access.is_dir(&prefix) {
            break;
        }
    }
    None
}

fn resolve_target(
    access: &FileAccess,
    tc: Option<&ToolContext>,
    file_path: &str,
) -> std::result::Result<(Target, View), String> {
    let literal = resolve_path(tc, file_path);
    if access.exists(&literal) {
        return Ok((Target::Path(literal), View::default()));
    }
    if let Some((prefix, view)) = split_selector(file_path)? {
        let p = resolve_path(tc, prefix);
        if access.exists(&p) {
            return Ok((Target::Path(p), view));
        }
        if let Some((c, m)) = split_container(access, &p) {
            return Ok((Target::Inside(c, m), view));
        }
    }
    Ok(match split_container(access, &literal) {
        Some((c, m)) => (Target::Inside(c, m), View::default()),
        None => (Target::Path(literal), View::default()),
    })
}

fn human_size(n: u64) -> String {
    const UNITS: [&str; 4] = ["KB", "MB", "GB", "TB"];
    if n < 1024 {
        return format!("{n} B");
    }
    let mut v = n as f64 / 1024.0;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    format!("{v:.1} {}", UNITS[u])
}

fn list_dir(
    access: &FileAccess,
    tc: Option<&ToolContext>,
    shown: &str,
    dir: &Path,
    window: Option<(usize, Option<usize>)>,
    tail: Option<usize>,
) -> ToolResult {
    let mut entries = match access.read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            return error_result(format!(
                "Error listing {shown}: {}",
                sys::path_error("open", dir, &e)
            ));
        }
    };
    entries.retain(|e| e.name != ".git");
    if entries.is_empty() {
        return text("(empty directory)");
    }
    entries.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.cmp(&b.name)));
    let mut rows: Vec<String> = Vec::with_capacity(entries.len().min(MAX_DIR_ENTRIES) + 1);
    for e in entries.iter().take(MAX_DIR_ENTRIES) {
        if e.is_dir {
            rows.push(format!("{}/", e.name));
        } else {
            let size = e.info().map_or(0, |i| i.size);
            rows.push(format!("{}  {}", e.name, human_size(size)));
        }
    }
    if entries.len() > MAX_DIR_ENTRIES {
        rows.push(format!("… {} more", entries.len() - MAX_DIR_ENTRIES));
    }
    let total = rows.len();
    let window = tail.map(|k| (total.saturating_sub(k), Some(k))).or(window);
    let Some((start, limit)) = window else {
        return text(capture(tc, &(rows.join("\n") + "\n")));
    };
    if start >= total {
        return text(format!(
            "Line {} is beyond end of listing ({total} lines total). Use :1 to read from the start, or :{total} to read the last line.",
            start + 1
        ));
    }
    let end = limit.map_or(total, |l| start.saturating_add(l).min(total));
    let mut out = rows[start..end].join("\n");
    if end < total {
        let _ = write!(
            out,
            "\n\n[{} more lines in listing. Use :{} to continue]",
            total - end,
            end + 1
        );
    }
    text(capture(tc, &out))
}

fn image_mime(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(b"\x89PNG") {
        Some("image/png")
    } else if data.starts_with(b"\xFF\xD8\xFF") {
        Some("image/jpeg")
    } else if data.starts_with(b"GIF8") {
        Some("image/gif")
    } else if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn be16(d: &[u8], i: usize) -> Option<u32> {
    Some(u32::from(u16::from_be_bytes([*d.get(i)?, *d.get(i + 1)?])))
}

/// Pixel size from the header, when cheap to find.
fn image_dims(data: &[u8]) -> Option<(u32, u32)> {
    if data.starts_with(b"\x89PNG") && data.len() >= 24 {
        let w = u32::from_be_bytes(data[16..20].try_into().ok()?);
        let h = u32::from_be_bytes(data[20..24].try_into().ok()?);
        return Some((w, h));
    }
    if data.starts_with(b"GIF8") && data.len() >= 10 {
        let w = u32::from(u16::from_le_bytes([data[6], data[7]]));
        let h = u32::from(u16::from_le_bytes([data[8], data[9]]));
        return Some((w, h));
    }
    if data.starts_with(b"\xFF\xD8") {
        let mut i = 2;
        while i + 9 < data.len() {
            if data[i] != 0xFF {
                return None;
            }
            let marker = data[i + 1];
            let len = usize::try_from(be16(data, i + 2)?).ok()?;
            if matches!(marker, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF) {
                return Some((be16(data, i + 7)?, be16(data, i + 5)?));
            }
            i += 2 + len;
        }
    }
    None
}

fn image_result(shown: &str, data: &[u8], mime: &str) -> ToolResult {
    if data.len() > MAX_IMAGE_BYTES {
        return error_result(format!(
            "image too large ({}); resize it first",
            human_size(data.len() as u64)
        ));
    }
    let dims = image_dims(data)
        .map(|(w, h)| format!(" {w}x{h}"))
        .unwrap_or_default();
    ToolResult {
        content: vec![
            ContentBlock::text(format!(
                "[image {shown}{dims}, {}]",
                human_size(data.len() as u64)
            )),
            ContentBlock::image(serde_json::json!({
                "type": "base64",
                "media_type": mime,
                "data": base64::engine::general_purpose::STANDARD.encode(data),
            })),
        ],
        ..ToolResult::default()
    }
}

/// Where text came from: a real file gets hashline tags, extracted text does not.
struct TextSource<'a> {
    snap_path: Option<&'a Path>,
}

/// Leading and trailing context lines around a numbered range read (omp `read-format.ts`).
const RANGE_LEADING_CONTEXT_LINES: usize = 1;
const RANGE_TRAILING_CONTEXT_LINES: usize = 3;

/// The requested ranges: the selector's, else one built from `offset`/`limit`.
fn requested_ranges(view: &View, r#in: &ReadIn, total_lines: usize) -> Vec<LineRange> {
    if let Some(k) = view.tail {
        let start = total_lines
            .saturating_sub(k)
            .saturating_add(1)
            .min(total_lines.max(1));
        return vec![LineRange {
            start,
            end: Some(total_lines),
        }];
    }
    if !view.ranges.is_empty() {
        return view.ranges.clone();
    }
    let start = usize::try_from(r#in.offset.max(1)).unwrap_or(1);
    let end = (r#in.limit > 0)
        .then(|| start.saturating_add(usize::try_from(r#in.limit).unwrap_or(0).saturating_sub(1)));
    vec![LineRange { start, end }]
}

fn render_text(
    env: &EditEnv,
    tc: Option<&ToolContext>,
    src: &TextSource<'_>,
    content: &str,
    view: &View,
    r#in: &ReadIn,
) -> ToolResult {
    let lf = Decoded::new(content).text;
    let lines = split_addressable_file_lines(&lf);
    let n = if lf.is_empty() { 0 } else { lines.len() };
    if n == 0 {
        let hashline = env.hashline() && !view.raw;
        if let (true, Some(p)) = (hashline, src.snap_path) {
            let tag = env
                .snapshots
                .record(&snap_key(p), &lf, Some(&mut std::iter::once(1)));
            return text(format!(
                "{}\n(file is empty)",
                format_hashline_header(&display_path(tc, p), &tag)
            ));
        }
        return text("(file is empty)");
    }
    let ranges = requested_ranges(view, r#in, n);
    let default_limit = usize::try_from(DEFAULT_LIMIT).unwrap_or(2000);
    let mut picked: Vec<usize> = Vec::new();
    let mut notices = Vec::new();
    let mut footer = None;
    for (ri, r) in ranges.iter().enumerate() {
        if r.start > n {
            if ranges.len() == 1 {
                let hint = if n == 0 {
                    "The file is empty.".to_owned()
                } else {
                    format!("Use :1 to read from the start, or :{n} to read the last line.")
                };
                return text(format!(
                    "Line {} is beyond end of file ({n} lines total). {hint}",
                    r.start
                ));
            }
            let label = r
                .end
                .map_or(format!("{}-", r.start), |e| format!("{}-{e}", r.start));
            notices.push(format!(
                "[Range {label} is beyond end of file ({n} lines total); skipped]"
            ));
            continue;
        }
        // Raw reads never pad: without line numbers padding is indistinguishable from content.
        let lead = if view.raw || view.tail.is_some() || r.start <= 1 {
            0
        } else {
            RANGE_LEADING_CONTEXT_LINES
        };
        let first = r.start - 1 - lead;
        let last = match r.end {
            Some(e) if view.raw || view.tail.is_some() => e.min(n),
            Some(e) => e.saturating_add(RANGE_TRAILING_CONTEXT_LINES).min(n),
            None => (r.start - 1).saturating_add(default_limit).min(n),
        };
        if ri == ranges.len() - 1 && last < n && !view.raw {
            footer = Some(format!(
                "[{} more lines in file. Use :{} to continue]",
                n - last,
                last + 1
            ));
        }
        for i in first..last {
            if picked.last().is_none_or(|&p| i > p) {
                picked.push(i);
            }
        }
    }
    let hashline = env.hashline() && !view.raw && src.snap_path.is_some();
    let record_seen = env.hashline() && src.snap_path.is_some();
    let mut b = String::new();
    // Per shown line: its 1-based number. Even column-truncated or `:raw` lines count as seen
    // once shown (matching omp `file-snapshot-store.ts`), while lines dropped by the 30 KB
    // output budget remain unseen.
    let mut seen: Vec<usize> = Vec::with_capacity(picked.len());
    for &i in &picked {
        let line = lines[i];
        let truncated = line.len() > MAX_LINE_LEN;
        let body = if truncated {
            let cut = char_safe_len(line, MAX_LINE_LEN);
            format!("{}… [line truncated]", &line[..cut])
        } else {
            line.to_owned()
        };
        if view.raw {
            b.push_str(&body);
        } else if hashline {
            let _ = write!(b, "{}:{body}", i + 1);
        } else {
            let _ = write!(b, "{:6}\t{body}", i + 1);
        }
        if record_seen {
            seen.push(i + 1);
        }
        b.push('\n');
    }
    let start = picked.first().copied().unwrap_or(0);
    let mut body = read_capture(tc, &b, start);
    let truncation_marker = "\n... [Read truncated";
    let was_truncated = body.contains(truncation_marker) || body.starts_with("... [Read truncated");
    let captured = !was_truncated;
    if captured && let Some(f) = footer {
        let _ = writeln!(body, "\n{f}");
    }
    for notice in notices {
        body.push_str(&notice);
        body.push('\n');
    }
    if let (true, Some(p)) = (record_seen, src.snap_path) {
        // Lines cut by the output budget were not shown. Only complete lines before the
        // truncation notice count as seen (a mid-line cut yields 0 seen lines for that line).
        let kept = if captured {
            seen.len()
        } else if let Some((head, _)) = body.split_once(truncation_marker) {
            if head.is_empty() {
                0
            } else {
                // `read_capture` cuts at a line boundary unless line 0 alone exceeded the budget.
                let prefix_lines = head.split('\n').count();
                if prefix_lines == 1 && b.split('\n').next().is_some_and(|l| l.len() > head.len()) {
                    0
                } else {
                    prefix_lines
                }
            }
        } else {
            0
        };
        let mut lines_seen = seen.into_iter().take(kept);
        let tag = env
            .snapshots
            .record(&snap_key(p), &lf, Some(&mut lines_seen));
        if hashline {
            return text(format!(
                "{}\n{body}",
                format_hashline_header(&display_path(tc, p), &tag)
            ));
        }
    }
    text(body)
}

async fn render_bytes(
    env: &EditEnv,
    tc: Option<&ToolContext>,
    shown: &str,
    snap_path: Option<&Path>,
    data: Vec<u8>,
    view: &View,
    r#in: &ReadIn,
) -> ToolResult {
    if let Some(mime) = image_mime(&data) {
        return image_result(shown, &data, mime);
    }
    if data.starts_with(b"%PDF-") {
        return match docs::pdf_text(data).await {
            Ok(t) => render_text(env, tc, &TextSource { snap_path: None }, &t, view, r#in),
            Err(e) => error_result(e.to_string()),
        };
    }
    let kind = snap_path
        .and_then(|p| docs::container_kind(p, &data))
        .or_else(|| docs::container_kind(Path::new(shown), &data));
    if kind == Some(docs::Container::Zip)
        && let Some(docx) = docs::docx_text(&data)
    {
        return match docx {
            Ok(t) => render_text(env, tc, &TextSource { snap_path: None }, &t, view, r#in),
            Err(e) => error_result(format!("Error reading {shown}: {e}")),
        };
    }
    if let Some(k) = kind.filter(|k| *k != docs::Container::Sqlite) {
        return match docs::list(k, &data) {
            Ok(l) => text(capture(tc, &l)),
            Err(e) => error_result(format!("Error reading {shown}: {e}")),
        };
    }
    if is_binary(&data) {
        return text(format!(
            "[binary file {shown} not shown — {} bytes]",
            data.len()
        ));
    }
    let content = String::from_utf8_lossy(&data);
    render_text(env, tc, &TextSource { snap_path }, &content, view, r#in)
}

async fn run_read(env: &EditEnv, input: &RawValue, tc: Option<&ToolContext>) -> Result<ToolResult> {
    let r#in: ReadIn = decode(input)?;
    if !FileAccess::of(tc).exists(&resolve_path(tc, &r#in.file_path))
        && let Some(parts) = split_delimited_path_entry(tc, &r#in.file_path)
    {
        return Ok(read_many(env, tc, &r#in, &parts).await);
    }
    Ok(read_one(env, tc, &r#in).await)
}

/// Reads each of several paths flattened into one argument, noting the interpretation.
async fn read_many(
    env: &EditEnv,
    tc: Option<&ToolContext>,
    r#in: &ReadIn,
    parts: &[String],
) -> ToolResult {
    let mut out = ToolResult::default();
    out.content.push(ContentBlock::text(format!(
        "Note: interpreted as {} paths: {}",
        parts.len(),
        parts.join(", ")
    )));
    let mut any_ok = false;
    for p in parts {
        let one = ReadIn {
            file_path: p.clone(),
            offset: r#in.offset,
            limit: r#in.limit,
        };
        let res = read_one(env, tc, &one).await;
        if res.is_error {
            let missing = !FileAccess::of(tc).exists(&resolve_path(tc, p))
                && split_selector(p).ok().flatten().is_none();
            let why = if missing {
                format!("Path '{p}' not found")
            } else {
                res.flatten()
            };
            out.content
                .push(ContentBlock::text(format!("[Could not read {p}: {why}]")));
        } else {
            any_ok = true;
            out.content.extend(res.content);
        }
    }
    out.is_error = !any_ok;
    out
}

async fn read_one(env: &EditEnv, tc: Option<&ToolContext>, r#in: &ReadIn) -> ToolResult {
    let shown = r#in.file_path.as_str();
    let access = &FileAccess::of(tc);
    let (target, view) = match resolve_target(access, tc, shown) {
        Ok(t) => t,
        Err(e) => return error_result(format!("Error: {e}")),
    };
    let path = match target {
        Target::Path(p) => p,
        Target::Inside(container, member) => {
            let head = match access
                .open(&container)
                .and_then(|f| docs::head_bytes(f, 512))
            {
                Ok(h) => h,
                Err(e) => {
                    return error_result(format!(
                        "Error reading {shown}: {}",
                        sys::path_error("read", &container, &e)
                    ));
                }
            };
            return match docs::container_kind(&container, &head) {
                Some(docs::Container::Sqlite) => {
                    let (sql_offset, sql_limit) = if let Some(r) = view.ranges.first() {
                        let off = i64::try_from(r.start.saturating_sub(1)).unwrap_or(i64::MAX);
                        let lim = r
                            .end
                            .map(|e| {
                                i64::try_from(e.saturating_sub(r.start).saturating_add(1))
                                    .unwrap_or(100)
                            })
                            .unwrap_or(if r#in.limit <= 0 { 100 } else { r#in.limit });
                        (off, lim)
                    } else {
                        let off = if r#in.offset > 0 { r#in.offset - 1 } else { 0 };
                        let lim = if r#in.limit <= 0 { 100 } else { r#in.limit };
                        (off, lim)
                    };
                    match access.check(&container, PathAccess::Read) {
                        Ok(db) => {
                            match docs::sqlite_rows(&db, &member, sql_offset, sql_limit).await {
                                Ok(t) => text(capture(tc, &t)),
                                Err(e) => error_result(format!("Error reading {shown}: {e}")),
                            }
                        }
                        Err(e) => error_result(format!("Error reading {shown}: {e}")),
                    }
                }
                Some(kind) => match access
                    .read(&container)
                    .map_err(|e| {
                        crate::error::ToolError::Document(sys::path_error("read", &container, &e))
                    })
                    .and_then(|data| docs::member(kind, &data, &member))
                {
                    Ok(bytes) => render_bytes(env, tc, shown, None, bytes, &view, r#in).await,
                    Err(e) => error_result(format!("Error reading {shown}: {e}")),
                },
                None => error_result(format!(
                    "Error reading {shown}: {}",
                    sys::path_error_text(
                        "stat",
                        &resolve_path(tc, shown),
                        "no such file or directory"
                    )
                )),
            };
        }
    };
    let info = match access.stat(&path) {
        Ok(i) => i,
        Err(e) => {
            return error_result(format!(
                "Error reading {shown}: {}",
                sys::path_error("stat", &path, &e)
            ));
        }
    };
    if info.is_dir {
        let window = view
            .ranges
            .first()
            .map(|r| {
                (
                    r.start - 1,
                    r.end.map(|e| e.saturating_sub(r.start).saturating_add(1)),
                )
            })
            .or_else(|| {
                (r#in.offset > 0 || r#in.limit > 0).then(|| {
                    (
                        usize::try_from(r#in.offset.max(1) - 1).unwrap_or(0),
                        usize::try_from(r#in.limit).ok().filter(|&l| l > 0),
                    )
                })
            });
        return list_dir(access, tc, shown, &path, window, view.tail);
    }
    if let Ok(head) = access.open(&path).and_then(|f| docs::head_bytes(f, 16)) {
        if head.starts_with(b"SQLite format 3\0")
            && let Ok(db) = access.check(&path, PathAccess::Read)
        {
            return match docs::sqlite_tables(&db).await {
                Ok(t) => text(capture(tc, &t)),
                Err(e) => error_result(format!("Error reading {shown}: {e}")),
            };
        }
        if image_mime(&head).is_some()
            && usize::try_from(info.size).is_ok_and(|sz| sz > MAX_IMAGE_BYTES)
        {
            return error_result(format!(
                "image too large ({}); resize it first",
                human_size(info.size)
            ));
        }
    }
    let data = match access.read(&path) {
        Ok(d) => d,
        Err(e) => {
            return error_result(format!(
                "Error reading {shown}: {}",
                sys::path_error("read", &path, &e)
            ));
        }
    };
    render_bytes(env, tc, shown, Some(&path), data, &view, r#in).await
}

fn read_capture(tc: Option<&ToolContext>, s: &str, start: usize) -> String {
    let max = max_out(tc).saturating_add(READ_OUTPUT_BONUS);
    if s.len() <= max {
        return s.to_owned();
    }
    let (head, head_lines) = head_within_budget(s, max);
    let next_offset = start.saturating_add(head_lines).saturating_add(1);
    format!(
        "{head}\n... [Read truncated to fit the output limit. Continue reading the file with Read offset={next_offset} (and an optional limit), or narrow with Grep/`sed -n`.] ..."
    )
}

fn head_within_budget(s: &str, max: usize) -> (&str, usize) {
    let count = |b: &str| b.bytes().filter(|&c| c == b'\n').count();
    if s.len() <= max {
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

/// Creates or overwrites a file. In hashline mode the result carries the new `[path#TAG]`.
#[must_use]
pub fn write_tool(env: &Arc<EditEnv>) -> Tool {
    let env = Arc::clone(env);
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
        run: run_fn(move |_, input, tc| {
            let env = Arc::clone(&env);
            Box::pin(async move { run_write(&env, input, tc) })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct WriteIn {
    file_path: String,
    content: String,
}

fn run_write(env: &EditEnv, input: &RawValue, tc: Option<&ToolContext>) -> Result<ToolResult> {
    let r#in: WriteIn = decode(input)?;
    let path = resolve_path(tc, &r#in.file_path);
    let access = FileAccess::of(tc);
    if let Err(e) = access.check(&path, PathAccess::Write) {
        return Ok(error_result(format!(
            "Error writing {}: {}",
            r#in.file_path,
            sys::path_error("open", &path, &e)
        )));
    }
    let mut existed = false;
    if let Ok(info) = access.stat(&path) {
        if info.is_dir {
            return Ok(error_result(format!(
                "Error: {} is an existing directory, not a file.",
                r#in.file_path
            )));
        }
        existed = true;
    }
    let pre_write = env
        .has_pre_write()
        .then(|| match access.symlink_metadata(&path) {
            Ok(meta) => (access.read(&path).ok(), file_mode(&meta)),
            Err(_) => (None, None),
        });
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(e) = access.mkdir_all(parent)
    {
        return Ok(error_result(format!(
            "Error creating directory: {}",
            sys::path_error("mkdir", parent, &e)
        )));
    }
    if let Err(e) = access.write(&path, r#in.content.as_bytes()) {
        return Ok(error_result(format!(
            "Error writing {}: {}",
            r#in.file_path,
            sys::path_error("write", &path, &e)
        )));
    }
    if let Some((orig, mode)) = pre_write {
        env.notify_pre_write(&sys::clean(&path), orig.as_deref(), mode);
    }
    let verb = if existed { "Overwrote" } else { "Created" };
    let mut out = format!(
        "{verb} {} ({} bytes)",
        display_path(tc, &path),
        r#in.content.len()
    );
    let lf = Decoded::new(&r#in.content).text;
    record_snapshot(
        env,
        &PlannedWrite::new(path.clone(), None, Some(lf.clone())),
    );
    if env.hashline() {
        let tag = compute_file_hash(&lf);
        out.push('\n');
        out.push_str(&format_hashline_header(&display_path(tc, &path), &tag));
    }
    Ok(text(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::edit::settings::{EditMode, EditSettings};
    use crate::edit::test_support::{TestDir, call};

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

    #[test]
    fn selector_parsing() {
        let r = |start, end| LineRange { start, end };
        let (p, v) = split_selector("a.rs:12-,2-3,7-7,9+2,L4..5:raw")
            .expect("valid")
            .expect("selector");
        assert_eq!(p, "a.rs");
        assert!(v.raw);
        assert_eq!(
            v.ranges,
            [r(2, Some(5)), r(7, Some(7)), r(9, Some(10)), r(12, None)]
        );
        let (p, v) = split_selector("a.rs:raw:31-31")
            .expect("valid")
            .expect("selector");
        assert_eq!(
            (p, v.raw, v.ranges.as_slice()),
            ("a.rs", true, &[r(31, Some(31))][..])
        );
        let (_, v) = split_selector("a.rs:30").expect("valid").expect("selector");
        assert_eq!(v.ranges, [r(30, None)], "bare N reads from N onward");
        assert_eq!(split_selector("db.sqlite:users"), Ok(None));
        assert_eq!(split_selector("plain.rs"), Ok(None));
        assert_eq!(
            split_selector("a.rs:0"),
            Err("Line selector 0 is invalid; lines are 1-indexed. Use :1.".into())
        );
        assert_eq!(
            split_selector("a.rs:5-3"),
            Err("Invalid range 5-3: end must be >= start.".into())
        );
        assert_eq!(
            split_selector("a.rs:5+0"),
            Err("Invalid range 5+0: count must be >= 1.".into())
        );
        let (_, v) = split_selector("a.rs:2,5")
            .expect("valid")
            .expect("selector");
        assert_eq!(
            v.ranges,
            [r(2, Some(2)), r(5, Some(5))],
            "comma-separated bare numbers are single lines"
        );
        let (p, v) = split_selector("a.rs:-5:raw")
            .expect("valid")
            .expect("selector");
        assert_eq!((p, v.raw, v.tail), ("a.rs", true, Some(5)));
        assert!(split_selector("a.rs:1-99999999999999999999999999").is_err());
        assert!(split_selector("a.rs:-0").is_err());
    }

    #[tokio::test]
    async fn read_selector_and_hashline() {
        let d = TestDir::new("read-sel");
        d.write("f.txt", "one\ntwo\nthree\nfour\nfive\nsix\nseven\neight\n");
        let read = read_tool(&replace_env());
        let out = call(&read, &d, serde_json::json!({"file_path":"f.txt:3-3"})).await;
        assert_eq!(
            out.flatten(),
            "     2\ttwo\n     3\tthree\n     4\tfour\n     5\tfive\n     6\tsix\n\n[2 more lines in file. Use :7 to continue]\n"
        );
        let out = call(&read, &d, serde_json::json!({"file_path":"f.txt:raw:8"})).await;
        assert_eq!(out.flatten(), "eight\n");
        let out = call(&read, &d, serde_json::json!({"file_path":"f.txt:99"})).await;
        assert_eq!(
            out.flatten(),
            "Line 99 is beyond end of file (8 lines total). Use :1 to read from the start, or :8 to read the last line."
        );
        let env = EditEnv::new(EditSettings::default(), None);
        let out = call(
            &read_tool(&env),
            &d,
            serde_json::json!({"file_path":"f.txt:raw:2-3"}),
        )
        .await;
        assert_eq!(
            out.flatten(),
            "two\nthree\n",
            "raw reads carry no hashline header"
        );
        let out = call(
            &read_tool(&env),
            &d,
            serde_json::json!({"file_path":"f.txt:7-"}),
        )
        .await;
        let tag = compute_file_hash("one\ntwo\nthree\nfour\nfive\nsix\nseven\neight\n");
        assert_eq!(
            out.flatten(),
            format!("[f.txt#{tag}]\n6:six\n7:seven\n8:eight\n")
        );
        let snap = env
            .snapshots
            .head(&snap_key(&d.path("f.txt")))
            .expect("recorded");
        // Raw read (:raw:2-3) and hashline read (:7-) both merge into seen_lines.
        assert_eq!(snap.seen_lines, Some([2, 3, 6, 7, 8].into()));
    }

    // Ported from omp v18.0.5 `test/tools/read-raw-range.test.ts`.
    #[tokio::test]
    async fn raw_range_exactness() {
        let d = TestDir::new("read-raw-range");
        let lines: Vec<String> = (1..=60).map(|i| format!("L{i:02}")).collect();
        d.write("data.txt", lines.join("\n"));
        let read = read_tool(&replace_env());
        let get = |sel: &'static str| {
            let read = &read;
            let d = &d;
            async move {
                call(
                    read,
                    d,
                    serde_json::json!({ "file_path": format!("data.txt:{sel}") }),
                )
                .await
                .flatten()
            }
        };
        assert_eq!(get("raw:31-31").await.trim_end(), "L31");
        assert_eq!(get("raw:1-2").await.trim_end(), "L01\nL02");
        assert!(get("raw:31-").await.trim_end().ends_with("L60"));
        let numbered = get("31-31").await;
        for want in ["L30", "L31", "L32"] {
            assert!(
                numbered.contains(want),
                "numbered range keeps context padding: {numbered}"
            );
        }
    }

    // Ported from omp v18.0.5 `test/tools/read-directory-range.test.ts`.
    #[tokio::test]
    async fn directory_listing_honors_selectors() {
        let d = TestDir::new("read-dir-range");
        for i in 1..=60 {
            d.write(&format!("file-{i:03}.txt"), "");
        }
        let read = read_tool(&replace_env());
        let out = call(&read, &d, serde_json::json!({"file_path":"."}))
            .await
            .flatten();
        assert!(out.contains("file-001.txt") && out.contains("file-060.txt"));
        let out = call(&read, &d, serde_json::json!({"file_path":".:30-40"}))
            .await
            .flatten();
        let rows = out.lines().filter(|l| l.contains("file-")).count();
        assert!(rows <= 11, "{out}");
        assert!(out.contains("more lines in listing"), "{out}");
        assert!(out.contains("Use :41 to continue"), "{out}");
        let out = call(&read, &d, serde_json::json!({"file_path":".:30"}))
            .await
            .flatten();
        assert!(out.lines().filter(|l| l.contains("file-")).count() > 10);
        assert!(!out.contains("Use :"), "{out}");
        let out = call(&read, &d, serde_json::json!({"file_path":".:9999"}))
            .await
            .flatten();
        assert!(out.contains("Line 9999 is beyond end of listing"), "{out}");
        assert!(out.contains("lines total"), "{out}");
    }

    #[tokio::test]
    async fn read_directory_and_image() {
        let d = TestDir::new("read-dir");
        d.write("sub/x.txt", "x");
        d.write("b.txt", "hello");
        let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        png.extend_from_slice(&[0, 0, 0, 3, 0, 0, 0, 2]);
        png.extend_from_slice(&[0; 8]);
        d.write("p.png", &png);
        let env = replace_env();
        let out = call(&read_tool(&env), &d, serde_json::json!({"file_path":"."})).await;
        assert_eq!(
            out.flatten(),
            format!("sub/\nb.txt  5 B\np.png  {} B\n", png.len())
        );
        let out = call(
            &read_tool(&env),
            &d,
            serde_json::json!({"file_path":"p.png"}),
        )
        .await;
        assert_eq!(out.content.len(), 2);
        assert_eq!(
            out.content[0].as_text(),
            Some(format!("[image p.png 3x2, {} B]", png.len()).as_str())
        );
        assert!(matches!(out.content[1], ContentBlock::Image { .. }));
    }

    #[cfg(feature = "doc-readers")]
    #[tokio::test]
    async fn read_zip_and_sqlite() {
        use std::io::Write as _;
        let d = TestDir::new("read-docs");
        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut z = zip::ZipWriter::new(&mut buf);
            z.start_file("dir/m.txt", zip::write::SimpleFileOptions::default())
                .expect("zip entry");
            z.write_all(b"alpha\nbeta\n").expect("zip write");
            z.finish().expect("zip finish");
        }
        d.write("a.zip", buf.into_inner());
        let env = replace_env();
        let out = call(
            &read_tool(&env),
            &d,
            serde_json::json!({"file_path":"a.zip"}),
        )
        .await;
        assert_eq!(out.flatten(), "11\tdir/m.txt\n");
        let out = call(
            &read_tool(&env),
            &d,
            serde_json::json!({"file_path":"a.zip/dir/m.txt:raw:2"}),
        )
        .await;
        assert_eq!(out.flatten(), "beta\n");

        let db = d.path("t.db");
        {
            use sqlx::Connection as _;
            let opts = sqlx::sqlite::SqliteConnectOptions::new()
                .filename(&db)
                .create_if_missing(true);
            let mut c = sqlx::SqliteConnection::connect_with(&opts)
                .await
                .expect("open db");
            sqlx::query("CREATE TABLE users (id INTEGER, name TEXT)")
                .execute(&mut c)
                .await
                .expect("create");
            sqlx::query("INSERT INTO users VALUES (1, 'ann'), (2, NULL)")
                .execute(&mut c)
                .await
                .expect("insert");
            c.close().await.expect("close");
        }
        let out = call(
            &read_tool(&env),
            &d,
            serde_json::json!({"file_path":"t.db"}),
        )
        .await;
        assert_eq!(
            out.flatten(),
            "table users (2 rows)\n  CREATE TABLE users (id INTEGER, name TEXT)\n"
        );
        let out = call(
            &read_tool(&env),
            &d,
            serde_json::json!({"file_path":"t.db:users"}),
        )
        .await;
        assert_eq!(out.flatten(), "id\tname\n1\tann\n2\tNULL\n");
        let out = call(
            &read_tool(&env),
            &d,
            serde_json::json!({"file_path":"t.db:users","offset":2,"limit":1}),
        )
        .await;
        assert_eq!(out.flatten(), "id\tname\n2\tNULL\n");
        let out = call(
            &read_tool(&env),
            &d,
            serde_json::json!({"file_path":"t.db:users:2-2"}),
        )
        .await;
        assert_eq!(out.flatten(), "id\tname\n2\tNULL\n");
        d.write("tail.txt", "a\nb\nc\nd\ne\n");
        let out = call(
            &read_tool(&env),
            &d,
            serde_json::json!({"file_path":"tail.txt:raw:-2"}),
        )
        .await;
        assert_eq!(out.flatten(), "d\ne\n");
    }

    #[tokio::test]
    async fn write_reports_hashline_tag() {
        let d = TestDir::new("write-tag");
        let env = EditEnv::new(EditSettings::default(), None);
        let out = call(
            &write_tool(&env),
            &d,
            serde_json::json!({"file_path":"n.txt","content":"a\nb\n"}),
        )
        .await;
        let tag = compute_file_hash("a\nb\n");
        assert_eq!(
            out.flatten(),
            format!("Created n.txt (4 bytes)\n[n.txt#{tag}]")
        );
        let snap = env
            .snapshots
            .head(&snap_key(&d.path("n.txt")))
            .expect("recorded");
        // Includes addressable trailing sentinel line 3 (from trailing '\n').
        assert_eq!(snap.seen_lines, Some([1, 2, 3].into()));
    }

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
