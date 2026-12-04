//! Top-level patch splitting: an authored hashline input becomes [`PatchSection`]s, each
//! rooted at a `[PATH#TAG]` header, with lazily parsed edits (port of omp hashline
//! `input.ts`). Purely lexical: path existence is the patcher's job.

use std::collections::{BTreeSet, HashMap};
use std::path::{Component, Path, PathBuf};
use std::sync::{LazyLock, OnceLock};

use regex::Regex;

use super::apply::{ApplyEditsOptions, apply_edits};
use super::block::{OnUnresolved, ResolveBlockEditsOptions, resolve_block_edits};
use super::clipboard::{OnEmptyPaste, has_clipboard_edit};
use super::format::{HL_FILE_HASH_EXAMPLES, HL_FILE_HASH_SEP, HL_FILE_PREFIX, HL_FILE_SUFFIX};
use super::messages::{CLIPBOARD_INTERLEAVED_SECTIONS, json_string};
use super::parser::{ParseOutput, parse_patch, parse_patch_streaming};
use super::tokenizer::{TokenKind, Tokenizer};
use super::types::{
    ApplyResult, BlockResolver, Clipboard, Edit, FileOp, HashlineError, HlResult, PasteTarget,
    SplitOptions,
};

/// Pure classification: one shared tokenizer is safe.
static TOKENIZER: LazyLock<Tokenizer> = LazyLock::new(Tokenizer::new);

/// apply_patch keyword noise models prepend to paths (`Update File:`, `***`, …).
static APPLY_PATCH_PATH_NOISE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^\*{0,3}\s*(?:(?:update|add|delete|move)[^A-Za-z0-9]*(?:file|to)?[^A-Za-z0-9]*:)?\s*\*{0,3}\s*",
    )
    .expect("fixed pattern compiles")
});
static TRAILING_TAG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"#([0-9A-Fa-f]{4})\s*$").expect("fixed pattern compiles"));
static UNIFIED_HUNK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^@@\s+[-+]?[0-9]+,[0-9]+\s+[-+]?[0-9]+,[0-9]+\s+@@")
        .expect("fixed pattern compiles")
});

fn unquote_hashline_path(path: &str) -> &str {
    let b = path.as_bytes();
    if b.len() >= 2 && (b[0] == b'"' || b[0] == b'\'') && b[0] == b[b.len() - 1] {
        return &path[1..path.len() - 1];
    }
    path
}

fn strip_apply_patch_path_noise(path: &str) -> String {
    APPLY_PATCH_PATH_NOISE_RE.replace(path, "").into_owned()
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RawSection {
    path: String,
    file_hash: Option<String>,
    diff: String,
    /// Same-path sections were merged across another file's section.
    interleaved: bool,
}

/// Best-effort recovery for bracketed headers the strict tokenizer rejects.
fn try_parse_recovery_header(line: &str, cwd: Option<&str>) -> Option<RawSection> {
    let inner = line
        .strip_prefix(HL_FILE_PREFIX)?
        .strip_suffix(HL_FILE_SUFFIX)?;
    let body = strip_apply_patch_path_noise(inner.trim());
    if body.is_empty() {
        return None;
    }
    let (path_text, file_hash) = match TRAILING_TAG_RE.captures(&body) {
        Some(c) => {
            let start = c.get(0).map_or(body.len(), |m| m.start());
            (body[..start].to_owned(), Some(c[1].to_ascii_uppercase()))
        }
        None => (body.trim_end().to_owned(), None),
    };
    // `#` is the path/tag separator: anything left in the path means a malformed tag.
    if path_text.contains('#') {
        return None;
    }
    let path = normalize_hashline_path(&path_text, cwd);
    if path.is_empty() {
        return None;
    }
    Some(RawSection {
        path,
        file_hash,
        diff: String::new(),
        interleaved: false,
    })
}

/// Lexical `path.resolve`: absolute, with `.` and `..` folded.
fn lexical_resolve(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    let base = if p.is_absolute() {
        PathBuf::new()
    } else {
        std::env::current_dir().unwrap_or_default()
    };
    for c in base.components().chain(p.components()) {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

/// Strips quotes and apply_patch noise; an absolute path under `cwd` becomes cwd-relative.
pub fn normalize_hashline_path(raw: &str, cwd: Option<&str>) -> String {
    let unquoted = strip_apply_patch_path_noise(unquote_hashline_path(raw.trim()));
    let Some(cwd) = cwd.filter(|c| !c.is_empty()) else {
        return unquoted;
    };
    if !Path::new(&unquoted).is_absolute() {
        return unquoted;
    }
    let base = lexical_resolve(Path::new(cwd));
    let target = lexical_resolve(Path::new(&unquoted));
    match target.strip_prefix(&base) {
        Ok(rel) => {
            let parts: Vec<String> = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect();
            if parts.is_empty() {
                ".".to_owned()
            } else {
                parts.join("/")
            }
        }
        Err(_) => unquoted,
    }
}

/// Parses a `[PATH]` / `[PATH#TAG]` header; `None` for lines not starting with `[`. A
/// bracketed line failing the strict shape (and recovery) is rejected outright.
fn parse_hashline_header_line(line: &str, cwd: Option<&str>) -> HlResult<Option<RawSection>> {
    let trimmed = line.trim_end();
    if !trimmed.starts_with(HL_FILE_PREFIX) {
        return Ok(None);
    }
    let TokenKind::Header { path, file_hash } = TOKENIZER.tokenize(trimmed, 0).kind else {
        if let Some(recovered) = try_parse_recovery_header(trimmed, cwd) {
            return Ok(Some(recovered));
        }
        return Err(HashlineError::msg(format!(
            "Input header must be {HL_FILE_PREFIX}PATH{HL_FILE_SUFFIX} or {HL_FILE_PREFIX}PATH{HL_FILE_HASH_SEP}TAG{HL_FILE_SUFFIX} with a 4-hex content-hash tag; got {}.",
            json_string(trimmed)
        )));
    };
    let parsed = normalize_hashline_path(&path, cwd);
    if parsed.is_empty() {
        return Err(HashlineError::msg(format!(
            "Input header \"{HL_FILE_PREFIX}{HL_FILE_SUFFIX}\" is empty; provide a file path."
        )));
    }
    Ok(Some(RawSection {
        path: parsed,
        file_hash,
        diff: String::new(),
        interleaved: false,
    }))
}

fn strip_leading_blank_lines(input: &str) -> String {
    let stripped = input.strip_prefix('\u{FEFF}').unwrap_or(input);
    let lines: Vec<&str> = stripped.split('\n').collect();
    let skip = lines
        .iter()
        .take_while(|l| {
            let head = l.strip_suffix('\r').unwrap_or(l);
            head.trim().is_empty() || TOKENIZER.tokenize(head, 0).kind == TokenKind::EnvelopeBegin
        })
        .count();
    lines[skip..].join("\n")
}

fn split_crlf(input: &str) -> impl Iterator<Item = &str> {
    input.split('\n').map(|l| l.strip_suffix('\r').unwrap_or(l))
}

/// True when the input has at least one line the tokenizer recognizes as a hashline op.
pub fn contains_recognizable_hashline_operations(input: &str) -> bool {
    split_crlf(input).any(|l| TOKENIZER.is_op(l))
}

fn normalize_fallback_input(input: &str, options: &SplitOptions) -> HlResult<String> {
    let stripped = input.strip_prefix('\u{FEFF}').unwrap_or(input);
    for line in split_crlf(stripped) {
        if parse_hashline_header_line(line, options.cwd.as_deref())?.is_some() {
            return Ok(input.to_owned());
        }
    }
    let Some(path) = options.path.as_deref().filter(|p| !p.is_empty()) else {
        return Ok(input.to_owned());
    };
    if !contains_recognizable_hashline_operations(input) {
        return Ok(input.to_owned());
    }
    let fallback = normalize_hashline_path(path, options.cwd.as_deref());
    if fallback.is_empty() {
        return Ok(input.to_owned());
    }
    Ok(format!(
        "{HL_FILE_PREFIX}{fallback}{HL_FILE_SUFFIX}\n{input}"
    ))
}

fn split_raw_sections(input: &str, options: &SplitOptions) -> HlResult<Vec<RawSection>> {
    let stripped = strip_leading_blank_lines(&normalize_fallback_input(input, options)?);
    let cwd = options.cwd.as_deref();
    let lines: Vec<&str> = split_crlf(&stripped).collect();
    let first_line = lines.first().copied().unwrap_or("");
    if parse_hashline_header_line(first_line, cwd)?.is_none() {
        if UNIFIED_HUNK_RE.is_match(first_line.trim_end()) {
            return Err(HashlineError::msg(format!(
                "unified-diff hunk header (`@@ -N,M +N,M @@`) is not valid in hashline. File sections start with `{HL_FILE_PREFIX}path{HL_FILE_HASH_SEP}HASH{HL_FILE_SUFFIX}`; use `replace`, `delete`, or `insert` ops."
            )));
        }
        let preview: String = first_line.chars().take(120).collect();
        return Err(HashlineError::msg(format!(
            "input must begin with \"{HL_FILE_PREFIX}PATH{HL_FILE_HASH_SEP}HASH{HL_FILE_SUFFIX}\" on the first non-blank line for anchored edits; got: {}. Example: \"{HL_FILE_PREFIX}src/foo.ts{HL_FILE_HASH_SEP}{}{HL_FILE_SUFFIX}\" then edit ops.",
            json_string(&preview),
            HL_FILE_HASH_EXAMPLES[0]
        )));
    }

    let mut sections = Vec::new();
    let mut current: Option<RawSection> = None;
    let mut current_lines: Vec<&str> = Vec::new();
    let flush = |current: Option<&RawSection>, lines: &mut Vec<&str>, out: &mut Vec<RawSection>| {
        if let Some(c) = current
            && lines.iter().any(|l| !l.trim().is_empty())
        {
            out.push(RawSection {
                diff: lines.join("\n"),
                ..c.clone()
            });
        }
        lines.clear();
    };
    for line in lines {
        match TOKENIZER.tokenize(line, 0).kind {
            TokenKind::EnvelopeEnd | TokenKind::Abort => break,
            TokenKind::EnvelopeBegin => continue,
            _ => {}
        }
        // Every bracket-prefixed line goes through the strict header parser so malformed
        // headers raise the focused diagnostic instead of being treated as payload.
        if line.trim_end().starts_with(HL_FILE_PREFIX)
            && let Some(header) = parse_hashline_header_line(line, cwd)?
        {
            flush(current.as_ref(), &mut current_lines, &mut sections);
            current = Some(header);
            continue;
        }
        current_lines.push(line);
    }
    flush(current.as_ref(), &mut current_lines, &mut sections);
    Ok(sections)
}

/// One section of a parsed [`Patch`]: a target file plus its lazily parsed edits.
#[derive(Debug)]
pub struct PatchSection {
    pub path: String,
    pub file_hash: Option<String>,
    pub diff: String,
    interleaved_merge: bool,
    parsed: OnceLock<HlResult<ParseOutput>>,
}

impl Clone for PatchSection {
    fn clone(&self) -> Self {
        let parsed = OnceLock::new();
        if let Some(p) = self.parsed.get() {
            let _ = parsed.set(p.clone());
        }
        PatchSection {
            path: self.path.clone(),
            file_hash: self.file_hash.clone(),
            diff: self.diff.clone(),
            interleaved_merge: self.interleaved_merge,
            parsed,
        }
    }
}

impl PatchSection {
    fn from_raw(raw: RawSection) -> PatchSection {
        PatchSection {
            path: raw.path,
            file_hash: raw.file_hash,
            diff: raw.diff,
            interleaved_merge: raw.interleaved,
            parsed: OnceLock::new(),
        }
    }

    /// A section for `path` with an optional tag and a diff body.
    pub fn new(
        path: impl Into<String>,
        file_hash: Option<String>,
        diff: impl Into<String>,
    ) -> Self {
        PatchSection::from_raw(RawSection {
            path: path.into(),
            file_hash,
            diff: diff.into(),
            interleaved: false,
        })
    }

    /// Parses (once) this section's body; the `MV` destination is normalized.
    pub fn parse(&self) -> HlResult<ParseOutput> {
        let parsed = self
            .parsed
            .get_or_init(|| parse_patch(&self.diff))
            .clone()?;
        // Same-path sections merge into their first occurrence; across another file's
        // section that reorders the register sequence, so clipboard ops cannot apply.
        if self.interleaved_merge && has_clipboard_edit(&parsed.edits) {
            return Err(HashlineError::msg(CLIPBOARD_INTERLEAVED_SECTIONS));
        }
        let file_op = parsed.file_op.map(|op| match op {
            FileOp::Move { dest } => FileOp::Move {
                dest: normalize_hashline_path(&dest, None),
            },
            FileOp::Rem => FileOp::Rem,
        });
        Ok(ParseOutput { file_op, ..parsed })
    }

    pub fn edits(&self) -> HlResult<Vec<Edit>> {
        Ok(self.parse()?.edits)
    }

    pub fn file_op(&self) -> HlResult<Option<FileOp>> {
        Ok(self.parse()?.file_op)
    }

    pub fn warnings(&self) -> HlResult<Vec<String>> {
        Ok(self.parse()?.warnings)
    }

    /// True when at least one edit anchors to concrete file content (head/tail inserts do
    /// not, so they apply to files that do not exist yet).
    pub fn has_anchor_scoped_edit(&self) -> HlResult<bool> {
        Ok(has_anchor_scoped_edit(&self.edits()?))
    }

    /// Anchor lines touched by this section, ascending and unique.
    pub fn collect_anchor_lines(&self) -> HlResult<Vec<usize>> {
        Ok(collect_anchor_lines(&self.edits()?))
    }

    /// Applies this section's edits to `text`; no I/O, no tag validation. An unresolvable
    /// block edit rejects.
    pub fn apply_to(
        &self,
        text: &str,
        block_resolver: Option<&BlockResolver>,
        clipboard: Option<&mut Clipboard>,
    ) -> HlResult<ApplyResult> {
        let parsed = self.parse()?;
        self.apply_parsed(text, parsed, block_resolver, clipboard, false)
    }

    /// Streaming-tolerant [`PatchSection::apply_to`]: an in-flight op, an unresolvable block,
    /// or a paste from an empty register is dropped instead of rejected.
    pub fn apply_partial_to(
        &self,
        text: &str,
        block_resolver: Option<&BlockResolver>,
        clipboard: Option<&mut Clipboard>,
    ) -> HlResult<ApplyResult> {
        let parsed = parse_patch_streaming(&self.diff)?;
        self.apply_parsed(text, parsed, block_resolver, clipboard, true)
    }

    fn apply_parsed(
        &self,
        text: &str,
        parsed: ParseOutput,
        block_resolver: Option<&BlockResolver>,
        clipboard: Option<&mut Clipboard>,
        lenient: bool,
    ) -> HlResult<ApplyResult> {
        let mut resolve_warnings = Vec::new();
        let resolved = resolve_block_edits(
            &parsed.edits,
            text,
            &self.path,
            block_resolver,
            ResolveBlockEditsOptions {
                on_unresolved: if lenient {
                    OnUnresolved::Drop
                } else {
                    OnUnresolved::Throw
                },
                resolutions: None,
                warnings: Some(&mut resolve_warnings),
            },
        )?;
        let mut private = Clipboard::default();
        let result = apply_edits(
            text,
            &resolved,
            ApplyEditsOptions {
                clipboard: Some(clipboard.unwrap_or(&mut private)),
                on_empty_paste: if lenient {
                    OnEmptyPaste::Drop
                } else {
                    OnEmptyPaste::Throw
                },
                path: Some(&self.path),
            },
        )?;
        let mut warnings = parsed.warnings;
        warnings.extend(resolve_warnings);
        warnings.extend(result.warnings);
        Ok(ApplyResult {
            text: result.text,
            first_changed_line: result.first_changed_line,
            warnings,
            block_resolutions: Vec::new(),
        })
    }

    /// This section rebound to `path`, keeping the tag, body, and cached parse.
    pub fn with_path(&self, path: &str) -> PatchSection {
        PatchSection {
            path: path.to_owned(),
            ..self.clone()
        }
    }
}

/// True when at least one edit anchors to concrete file content.
pub(crate) fn has_anchor_scoped_edit(edits: &[Edit]) -> bool {
    edits.iter().any(|e| match e {
        Edit::Delete(_) | Edit::Block(_) | Edit::Cut(_) => true,
        Edit::Paste(p) => match p.at {
            PasteTarget::Span(_) => true,
            PasteTarget::Gap(c) => c.anchor().is_some(),
        },
        Edit::Insert(i) => i.cursor.anchor().is_some(),
    })
}

fn collect_anchor_lines(edits: &[Edit]) -> Vec<usize> {
    let mut lines = BTreeSet::new();
    for e in edits {
        match e {
            Edit::Delete(d) => {
                lines.insert(d.anchor.line);
            }
            Edit::Block(b) => {
                lines.insert(b.anchor.line);
            }
            Edit::Cut(c) => lines.extend(c.range.start.line..=c.range.end.line),
            Edit::Paste(p) => match p.at {
                PasteTarget::Span(r) => lines.extend(r.start.line..=r.end.line),
                PasteTarget::Gap(c) => lines.extend(c.anchor().map(|a| a.line)),
            },
            Edit::Insert(i) => lines.extend(i.cursor.anchor().map(|a| a.line)),
        }
    }
    lines.into_iter().collect()
}

/// A parsed hashline patch: zero or more [`PatchSection`]s. Pure data.
#[derive(Clone, Debug)]
pub struct Patch {
    pub sections: Vec<PatchSection>,
}

impl Patch {
    /// Parses `input`. Same-path sections merge into one (anchors authored against one
    /// snapshot must apply as one batch); path order follows first occurrence.
    pub fn parse(input: &str, options: &SplitOptions) -> HlResult<Patch> {
        let raw = merge_same_path_sections(split_raw_sections(input, options)?)?;
        Ok(Patch {
            sections: raw.into_iter().map(PatchSection::from_raw).collect(),
        })
    }

    /// Parses `input` and returns only the first section.
    pub fn parse_single(input: &str, options: &SplitOptions) -> HlResult<PatchSection> {
        Patch::parse(input, options)?
            .sections
            .into_iter()
            .next()
            .ok_or_else(|| HashlineError::msg("Patch input did not produce any sections."))
    }
}

fn merge_same_path_sections(sections: Vec<RawSection>) -> HlResult<Vec<RawSection>> {
    let mut order: Vec<RawSection> = Vec::new();
    let mut by_path: HashMap<String, usize> = HashMap::new();
    let mut diffs: Vec<Vec<String>> = Vec::new();
    let mut previous_path: Option<String> = None;
    for section in sections {
        if let Some(&i) = by_path.get(&section.path) {
            let existing = &mut order[i];
            if let (Some(a), Some(b)) = (&existing.file_hash, &section.file_hash)
                && a != b
            {
                return Err(HashlineError::msg(format!(
                    "Conflicting hashline snapshot tags for {}: #{a} and #{b}. Re-read the file and retry with one current header.",
                    section.path
                )));
            }
            if existing.file_hash.is_none() {
                existing.file_hash = section.file_hash.clone();
            }
            if previous_path.as_deref() != Some(section.path.as_str()) {
                existing.interleaved = true;
            }
            diffs[i].push(section.diff);
            previous_path = Some(section.path);
            continue;
        }
        by_path.insert(section.path.clone(), order.len());
        previous_path = Some(section.path.clone());
        diffs.push(vec![section.diff.clone()]);
        order.push(section);
    }
    Ok(order
        .into_iter()
        .zip(diffs)
        .map(|(s, d)| RawSection {
            diff: d.join("\n"),
            ..s
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_and_merges_sections() {
        let p = Patch::parse(
            "*** Begin Patch\n[a.rs#1A2B]\nPUT 1.=1:\n+x\n[b.rs#3C4D]\nCUT 2.=2\n[a.rs]\nPUT >$:\n+y\n*** End Patch",
            &SplitOptions::default(),
        )
        .expect("parses");
        assert_eq!(p.sections.len(), 2);
        assert_eq!(p.sections[0].path, "a.rs");
        assert_eq!(p.sections[0].diff, "PUT 1.=1:\n+x\nPUT >$:\n+y");
        assert_eq!(p.sections[0].file_hash.as_deref(), Some("1A2B"));
    }

    #[test]
    fn recovers_apply_patch_noise_and_relativizes() {
        let p = Patch::parse(
            "[*** Update File: /w/src/a.rs#1a2b]\nCUT 1.=1",
            &SplitOptions {
                cwd: Some("/w".into()),
                path: None,
            },
        )
        .expect("parses");
        assert_eq!(p.sections[0].path, "src/a.rs");
        assert_eq!(p.sections[0].file_hash.as_deref(), Some("1A2B"));
    }

    #[test]
    fn rejects_missing_header() {
        let err = Patch::parse("PUT 1.=1:\n+x", &SplitOptions::default()).expect_err("no header");
        assert!(
            err.to_string()
                .starts_with("input must begin with \"[PATH#HASH]\"")
        );
    }
}
