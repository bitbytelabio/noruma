//! Pure-Rust glob matching (`*`, `?`, `[...]`, `**`, `{a,b}`), path normalization,
//! and conservative glob-shorthand detection for TTSR `condition` tokens.

use std::borrow::Cow;
use std::path::Path;

const MAX_BRACE_EXPANSIONS: usize = 64;

/// Normalizes path separators to `/` (borrowing when already normalized).
fn normalize_path_cow(path: &str) -> Cow<'_, str> {
    let trimmed = path.trim();
    if !trimmed.contains('\\') && !trimmed.starts_with("./") && !trimmed.contains("//") {
        return Cow::Borrowed(trimmed);
    }
    Cow::Owned(normalize_path(trimmed))
}

/// Normalizes path separators to `/`, trims leading `./` segments, and collapses duplicate `/`.
pub fn normalize_path(path: &str) -> String {
    let mut s = path.trim().replace('\\', "/");
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut prev_slash = false;
    for ch in s.chars() {
        if ch == '/' {
            if !prev_slash {
                out.push('/');
            }
            prev_slash = true;
        } else {
            prev_slash = false;
            out.push(ch);
        }
    }
    out
}

/// Splits `s` on commas outside `(...)`, `{...}`, and `[...]`, trimming each item and skipping
/// empty items.
pub fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut paren: usize = 0;
    let mut brace: usize = 0;
    let mut bracket: usize = 0;
    let mut in_quote: Option<char> = None;

    for (i, ch) in s.char_indices() {
        if let Some(q) = in_quote {
            if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_quote = Some(ch),
            '(' => paren += 1,
            ')' => paren = paren.saturating_sub(1),
            '{' => brace += 1,
            '}' => brace = brace.saturating_sub(1),
            '[' => bracket += 1,
            ']' => bracket = bracket.saturating_sub(1),
            ',' if paren == 0 && brace == 0 && bracket == 0 => {
                let piece = s[start..i].trim();
                if !piece.is_empty() {
                    out.push(piece.to_owned());
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail.to_owned());
    }
    out
}

/// Normalizes whitespace around commas inside `{a, b}` brace groups (used by `agents` globs).
pub fn normalize_brace_whitespace(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len());
    let mut depth: usize = 0;
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        match ch {
            '{' => {
                depth += 1;
                out.push('{');
                i += 1;
                while i < chars.len() && chars[i].is_whitespace() {
                    i += 1;
                }
            }
            '}' => {
                while out.ends_with(char::is_whitespace) && depth > 0 {
                    out.pop();
                }
                depth = depth.saturating_sub(1);
                out.push('}');
                i += 1;
            }
            ',' if depth > 0 => {
                while out.ends_with(char::is_whitespace) {
                    out.pop();
                }
                out.push(',');
                i += 1;
                while i < chars.len() && chars[i].is_whitespace() {
                    i += 1;
                }
            }
            _ => {
                out.push(ch);
                i += 1;
            }
        }
    }
    out
}

/// Expands `{a,b}` brace groups (bounded to `MAX_BRACE_EXPANSIONS` results).
pub fn expand_braces(pattern: &str) -> Vec<String> {
    let mut queue = vec![pattern.to_owned()];
    let mut expanded = Vec::new();
    while let Some(cur) = queue.pop() {
        if let Some((open, close, alts)) = find_first_brace_group(&cur) {
            let prefix = &cur[..open];
            let suffix = &cur[close + 1..];
            for alt in alts {
                if expanded.len() + queue.len() >= MAX_BRACE_EXPANSIONS {
                    break;
                }
                queue.push(format!("{prefix}{alt}{suffix}"));
            }
        } else {
            expanded.push(cur);
            if expanded.len() >= MAX_BRACE_EXPANSIONS {
                break;
            }
        }
    }
    if expanded.is_empty() {
        expanded.push(pattern.to_owned());
    }
    expanded
}

fn find_first_brace_group(s: &str) -> Option<(usize, usize, Vec<&str>)> {
    let mut depth = 0usize;
    let mut open = None;
    let mut parts = Vec::new();
    let mut part_start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '{' => {
                if depth == 0 {
                    open = Some(i);
                    part_start = i + 1;
                    parts.clear();
                }
                depth += 1;
            }
            ',' if depth == 1 => {
                parts.push(&s[part_start..i]);
                part_start = i + 1;
            }
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0
                    && let Some(o) = open
                {
                    parts.push(&s[part_start..i]);
                    if parts.len() >= 2 {
                        return Some((o, i, parts));
                    }
                    open = None;
                }
            }
            _ => {}
        }
    }
    None
}

/// Matches `path` against a file glob `pattern` (normalized path or basename; handles absolute
/// candidate paths matched against relative project globs such as `src/**/*.rs`).
pub fn match_file_glob(pattern: &str, path: &str) -> bool {
    let norm_path = normalize_path(path);
    if norm_path.is_empty() {
        return false;
    }
    let basename = Path::new(&norm_path)
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_default();
    let norm_pat = normalize_path(&normalize_brace_whitespace(pattern));
    if norm_pat.is_empty() {
        return false;
    }

    for pat in expand_braces(&norm_pat) {
        if !pat.contains('/') && match_segment(&pat, &basename) {
            return true;
        }
        if match_path_segments(&pat, &norm_path) {
            return true;
        }
        // Relative project glob (e.g. `src/**/*.ts`) against absolute tool path (`/repo/src/a.ts`).
        if norm_path.starts_with('/') && !pat.starts_with('/') && !pat.starts_with("**/") {
            let rooted = format!("**/{pat}");
            if match_path_segments(&rooted, norm_path.trim_start_matches('/')) {
                return true;
            }
        }
    }
    false
}

/// Case-insensitive glob match for agent names (`main`, `sub`, `foreman-*`, `{scout, reviewer}`).
pub fn match_agent_glob(pattern: &str, agent_name: &str) -> bool {
    let pat_norm = normalize_brace_whitespace(pattern.trim()).to_lowercase();
    let name_norm = agent_name.trim().to_lowercase();
    if pat_norm.is_empty() || name_norm.is_empty() {
        return false;
    }
    expand_braces(&pat_norm)
        .iter()
        .any(|p| match_segment(p, &name_norm))
}

/// Conservative check for whether a `condition` token is a file-glob shorthand (e.g., `*.ts`,
/// `**/*.rs`, `src/**/*.tsx`, `*.{ts,tsx}`) rather than a regular expression.
pub fn looks_like_file_glob(token: &str) -> bool {
    let s = token.trim();
    if s.is_empty() || s.chars().any(char::is_whitespace) {
        return false;
    }
    // Reject obvious regex syntax.
    if s.contains('\\')
        || s.contains('(')
        || s.contains(')')
        || s.contains('|')
        || s.contains('^')
        || s.contains('$')
        || s.contains('+')
        || s.contains(".*")
        || s.contains(".+")
    {
        return false;
    }
    if s.starts_with("**/") || s.starts_with("*.") {
        return true;
    }
    if s.contains('/') && (s.contains('*') || s.contains('?') || s.contains('[')) {
        return true;
    }
    // Plain wildcard with an extension or brace list, e.g. `Cargo.*`, `*_test.go`, `*.{ts,tsx}`.
    s.contains('*') && (s.contains('.') || s.contains('{'))
}

fn match_path_segments(pattern: &str, path: &str) -> bool {
    let pat: Vec<&str> = pattern.split('/').collect();
    let segs: Vec<&str> = path.split('/').collect();
    // DP table: dp[pi][si] = whether pat[pi..] matches segs[si..].
    let (pn, sn) = (pat.len(), segs.len());
    let mut next = vec![false; sn + 1];
    next[sn] = true;
    for pi in (0..pn).rev() {
        let mut cur = vec![false; sn + 1];
        if pat[pi] == "**" {
            // `**` matches 0 segments (next[si]) or 1+ segments (cur[si + 1]).
            cur[sn] = next[sn];
            for si in (0..sn).rev() {
                cur[si] = next[si] || cur[si + 1];
            }
        } else {
            for si in (0..sn).rev() {
                if next[si + 1] && match_segment(pat[pi], segs[si]) {
                    cur[si] = true;
                }
            }
        }
        next = cur;
    }
    next[0]
}

#[derive(Clone, Debug)]
enum Tok {
    Star,
    Any,
    Lit(char),
    Class {
        neg: bool,
        ranges: Vec<(char, char)>,
    },
}

fn tokenize_segment(pat: &str) -> Vec<Tok> {
    let chars: Vec<char> = pat.chars().collect();
    let mut out = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '*' => {
                if !matches!(out.last(), Some(Tok::Star)) {
                    out.push(Tok::Star);
                }
                i += 1;
            }
            '?' => {
                out.push(Tok::Any);
                i += 1;
            }
            '[' => {
                let start = i;
                i += 1;
                let mut neg = false;
                if i < chars.len() && matches!(chars[i], '!' | '^') {
                    neg = true;
                    i += 1;
                }
                let mut ranges = Vec::new();
                let mut closed = false;
                while i < chars.len() {
                    if chars[i] == ']' && !ranges.is_empty() {
                        closed = true;
                        i += 1;
                        break;
                    }
                    let lo = chars[i];
                    if i + 2 < chars.len() && chars[i + 1] == '-' && chars[i + 2] != ']' {
                        let hi = chars[i + 2];
                        ranges.push((lo.min(hi), lo.max(hi)));
                        i += 3;
                    } else {
                        ranges.push((lo, lo));
                        i += 1;
                    }
                }
                if closed {
                    out.push(Tok::Class { neg, ranges });
                } else {
                    out.push(Tok::Lit('['));
                    i = start + 1;
                }
            }
            c => {
                out.push(Tok::Lit(c));
                i += 1;
            }
        }
    }
    out
}

fn tok_matches(tok: &Tok, ch: char) -> bool {
    match tok {
        Tok::Any => true,
        Tok::Lit(c) => *c == ch,
        Tok::Class { neg, ranges } => {
            let hit = ranges.iter().any(|&(lo, hi)| ch >= lo && ch <= hi);
            if *neg { !hit } else { hit }
        }
        Tok::Star => false,
    }
}

#[derive(Clone, Debug)]
struct CompiledPattern {
    segments: Vec<Option<Vec<Tok>>>,
    basename_only: bool,
    rooted_or_globstar: bool,
}

/// Precompiled file glob avoiding repeated brace expansion and tokenization on hot paths.
#[derive(Clone, Debug)]
pub struct CompiledGlob {
    patterns: Vec<CompiledPattern>,
}

impl CompiledGlob {
    /// Compiles a file glob pattern once for repeated matching.
    #[must_use]
    pub fn compile(pattern: &str) -> Self {
        let norm_pat = normalize_path(&normalize_brace_whitespace(pattern));
        if norm_pat.is_empty() {
            return Self {
                patterns: Vec::new(),
            };
        }
        let patterns = expand_braces(&norm_pat)
            .into_iter()
            .map(|pat| {
                let basename_only = !pat.contains('/');
                let rooted_or_globstar = pat.starts_with('/') || pat.starts_with("**/");
                let segments = pat
                    .split('/')
                    .map(|seg| (seg != "**").then(|| tokenize_segment(seg)))
                    .collect();
                CompiledPattern {
                    segments,
                    basename_only,
                    rooted_or_globstar,
                }
            })
            .collect();
        Self { patterns }
    }

    /// Returns `true` if `path` matches this compiled glob.
    #[must_use]
    pub fn is_match(&self, path: &str) -> bool {
        if self.patterns.is_empty() {
            return false;
        }
        let norm_path = normalize_path_cow(path);
        if norm_path.is_empty() {
            return false;
        }
        let basename = Path::new(norm_path.as_ref())
            .file_name()
            .map(|n| n.to_string_lossy())
            .unwrap_or_default();
        let segs: Vec<&str> = norm_path.split('/').collect();
        let trimmed_segs = norm_path
            .strip_prefix('/')
            .map(|s| s.trim_start_matches('/').split('/').collect::<Vec<_>>());

        for pat in &self.patterns {
            if pat.basename_only
                && let Some(Some(toks)) = pat.segments.first()
                && match_segment_toks(toks, &basename)
            {
                return true;
            }
            if match_compiled_segments(&pat.segments, &segs) {
                return true;
            }
            if !pat.rooted_or_globstar
                && let Some(t_segs) = &trimmed_segs
                && match_compiled_segments_with_leading_globstar(&pat.segments, t_segs)
            {
                return true;
            }
        }
        false
    }
}

fn match_compiled_segments(pat: &[Option<Vec<Tok>>], segs: &[&str]) -> bool {
    let (pn, sn) = (pat.len(), segs.len());
    let mut next = vec![false; sn + 1];
    next[sn] = true;
    for pi in (0..pn).rev() {
        let mut cur = vec![false; sn + 1];
        match &pat[pi] {
            None => {
                cur[sn] = next[sn];
                for si in (0..sn).rev() {
                    cur[si] = next[si] || cur[si + 1];
                }
            }
            Some(toks) => {
                for si in (0..sn).rev() {
                    if next[si + 1] && match_segment_toks(toks, segs[si]) {
                        cur[si] = true;
                    }
                }
            }
        }
        next = cur;
    }
    next[0]
}

fn match_compiled_segments_with_leading_globstar(pat: &[Option<Vec<Tok>>], segs: &[&str]) -> bool {
    let sn = segs.len();
    let mut next = vec![false; sn + 1];
    next[sn] = true;
    for pi in (0..pat.len()).rev() {
        let mut cur = vec![false; sn + 1];
        match &pat[pi] {
            None => {
                cur[sn] = next[sn];
                for si in (0..sn).rev() {
                    cur[si] = next[si] || cur[si + 1];
                }
            }
            Some(toks) => {
                for si in (0..sn).rev() {
                    if next[si + 1] && match_segment_toks(toks, segs[si]) {
                        cur[si] = true;
                    }
                }
            }
        }
        next = cur;
    }
    // Leading `**` matches 0..=sn prefix segments.
    next.into_iter().any(|b| b)
}

fn match_segment_toks(toks: &[Tok], text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let (mut ti, mut ci) = (0usize, 0usize);
    let mut star_ti: Option<usize> = None;
    let mut star_ci: usize = 0;

    while ci < chars.len() {
        if ti < toks.len() && matches!(toks[ti], Tok::Star) {
            star_ti = Some(ti);
            ti += 1;
            star_ci = ci;
        } else if ti < toks.len() && tok_matches(&toks[ti], chars[ci]) {
            ti += 1;
            ci += 1;
        } else if let Some(st) = star_ti {
            star_ci += 1;
            ci = star_ci;
            ti = st + 1;
        } else {
            return false;
        }
    }
    while ti < toks.len() && matches!(toks[ti], Tok::Star) {
        ti += 1;
    }
    ti == toks.len()
}

fn match_segment(pat: &str, text: &str) -> bool {
    let toks = tokenize_segment(pat);
    match_segment_toks(&toks, text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_glob_matching_and_braces() {
        assert!(match_file_glob("*.ts", "src/retry.ts"));
        assert!(!match_file_glob("*.ts", "src/retry.rs"));
        assert!(match_file_glob("src/**/*.rs", "src/a/b/lib.rs"));
        assert!(match_file_glob("src/**/*.rs", "src/lib.rs"));
        assert!(match_file_glob("src/**/*.rs", "/repo/work/src/a/lib.rs"));
        assert!(!match_file_glob("src/**/*.rs", "/repo/work/tests/lib.rs"));
        assert!(match_file_glob("*.{ts, tsx}", "web/App.tsx"));
        assert!(match_file_glob("src/[a-c]?.rs", "src/b1.rs"));
        assert!(!match_file_glob("src/[!a-c]?.rs", "src/b1.rs"));
    }

    #[test]
    fn agent_glob_matching() {
        assert!(match_agent_glob("foreman-*", "Foreman-Alpha"));
        assert!(match_agent_glob("{scout, reviewer}", "reviewer"));
        assert!(!match_agent_glob("{scout, reviewer}", "main"));
    }

    #[test]
    fn glob_shorthand_detection_distinguishes_regex() {
        assert!(looks_like_file_glob("*.ts"));
        assert!(looks_like_file_glob("**/*.rs"));
        assert!(looks_like_file_glob("src/**/*.tsx"));
        assert!(looks_like_file_glob("*.{ts,tsx}"));
        assert!(!looks_like_file_glob(r"\bas\s+any\b"));
        assert!(!looks_like_file_glob("foo.*bar"));
        assert!(!looks_like_file_glob("Box::leak|transmute"));
        assert!(!looks_like_file_glob("^unsafe\\b"));
    }

    #[test]
    fn split_commas_preserves_groups() {
        assert_eq!(
            split_top_level_commas("tool:edit(*.{ts,tsx}), text, thinking"),
            vec!["tool:edit(*.{ts,tsx})", "text", "thinking"]
        );
    }
}
