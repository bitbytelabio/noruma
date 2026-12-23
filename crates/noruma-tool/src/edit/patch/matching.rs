//! Port of the fuzzy matching in omp `edit/modes/replace.ts`: character-level `findMatch`,
//! line-sequence `seekSequence`, `findClosestSequenceMatch`, and `findContextLine`.

use std::cell::OnceCell;
use std::fmt;

use crate::edit::fuzzy::Budget;

use super::normalize::{
    count_leading_whitespace, normalize_for_fuzzy, normalize_unicode, trim, trim_end, trim_start,
    truncate_line, utf16_len,
};

/// Default similarity threshold for fuzzy matching.
pub const DEFAULT_FUZZY_THRESHOLD: f64 = 0.95;
/// Threshold for sequence-based fuzzy matching.
const SEQUENCE_FUZZY_THRESHOLD: f64 = 0.92;
/// Fallback threshold for line-based matching.
const FALLBACK_THRESHOLD: f64 = 0.8;
/// Threshold for context line matching.
const CONTEXT_FUZZY_THRESHOLD: f64 = 0.8;
/// Minimum length for partial/substring matching.
const PARTIAL_MATCH_MIN_LENGTH: usize = 6;
/// Minimum ratio of pattern to line length for substring match.
const PARTIAL_MATCH_MIN_RATIO: f64 = 0.3;
/// Context lines to show before/after an ambiguous match preview.
const OCCURRENCE_PREVIEW_CONTEXT: usize = 5;
/// Maximum line length for ambiguous match previews.
const OCCURRENCE_PREVIEW_MAX_LEN: usize = 80;
/// Maximum number of match indices or previews to retain for diagnostics.
pub(crate) const MAX_RECORDED_MATCHES: usize = 5;
/// Minimum confidence for a dominant fuzzy match to be auto-selected.
const DOMINANT_FUZZY_MIN_CONFIDENCE: f64 = 0.97;
/// Minimum score gap between the best and second-best fuzzy matches.
const DOMINANT_FUZZY_DELTA: f64 = 0.08;
/// Threshold of the character-level fallback inside [`seek_sequence`].
const CHARACTER_MATCH_THRESHOLD: f64 = 0.92;

/// A character-level match; `start_index` is a byte offset into the searched content.
#[derive(Clone, Debug, PartialEq)]
pub struct FuzzyMatch {
    pub actual_text: String,
    pub start_index: usize,
    /// 1-based line of `start_index`.
    pub start_line: usize,
    pub confidence: f64,
}

/// Result of [`find_match`]: a unique match, or why there is none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MatchOutcome {
    pub found: Option<FuzzyMatch>,
    pub closest: Option<FuzzyMatch>,
    /// Exact occurrences when more than one exists.
    pub occurrences: Option<usize>,
    pub occurrence_lines: Option<Vec<usize>>,
    pub occurrence_previews: Option<Vec<String>>,
    /// Windows at or above the fuzzy threshold.
    pub fuzzy_matches: Option<usize>,
    pub dominant_fuzzy: bool,
}

/// How [`seek_sequence`] matched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceMatchStrategy {
    Exact,
    TrimTrailing,
    Trim,
    CommentPrefix,
    Unicode,
    Prefix,
    Substring,
    Fuzzy,
    FuzzyDominant,
    Character,
}

impl SequenceMatchStrategy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::TrimTrailing => "trim-trailing",
            Self::Trim => "trim",
            Self::CommentPrefix => "comment-prefix",
            Self::Unicode => "unicode",
            Self::Prefix => "prefix",
            Self::Substring => "substring",
            Self::Fuzzy => "fuzzy",
            Self::FuzzyDominant => "fuzzy-dominant",
            Self::Character => "character",
        }
    }
}

impl fmt::Display for SequenceMatchStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How [`find_context_line`] matched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextMatchStrategy {
    Exact,
    Trim,
    Unicode,
    Prefix,
    Substring,
    Fuzzy,
}

impl ContextMatchStrategy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Trim => "trim",
            Self::Unicode => "unicode",
            Self::Prefix => "prefix",
            Self::Substring => "substring",
            Self::Fuzzy => "fuzzy",
        }
    }
}

impl fmt::Display for ContextMatchStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A line-index search result. `match_count > 1` marks an ambiguous match whose first
/// `MAX_RECORDED_MATCHES` (5) positions are in `match_indices`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SearchResult<S> {
    pub index: Option<usize>,
    pub confidence: f64,
    pub match_count: Option<usize>,
    pub match_indices: Option<Vec<usize>>,
    pub strategy: Option<S>,
}

/// Result of [`seek_sequence`].
pub type SequenceSearchResult = SearchResult<SequenceMatchStrategy>;
/// Result of [`find_context_line`].
pub type ContextLineResult = SearchResult<ContextMatchStrategy>;

impl<S> SearchResult<S> {
    pub(crate) fn miss(confidence: f64) -> Self {
        SearchResult {
            index: None,
            confidence,
            match_count: None,
            match_indices: None,
            strategy: None,
        }
    }

    pub(crate) fn at(index: usize, confidence: f64) -> Self {
        SearchResult {
            index: Some(index),
            ..Self::miss(confidence)
        }
    }

    /// Whether more than one position matched.
    pub fn is_ambiguous(&self) -> bool {
        self.match_count.is_some_and(|c| c > 1)
    }
}

struct IndexedMatches {
    first_match: Option<usize>,
    match_count: usize,
    match_indices: Vec<usize>,
}

fn collect_indexed_matches(
    range: impl Iterator<Item = usize>,
    mut predicate: impl FnMut(usize) -> bool,
) -> IndexedMatches {
    let mut matches = IndexedMatches {
        first_match: None,
        match_count: 0,
        match_indices: Vec::new(),
    };
    for index in range {
        if !predicate(index) {
            continue;
        }
        matches.first_match.get_or_insert(index);
        matches.match_count += 1;
        if matches.match_indices.len() < MAX_RECORDED_MATCHES {
            matches.match_indices.push(index);
        }
    }
    matches
}

fn to_single_match_result<S>(
    matches: &IndexedMatches,
    confidence: f64,
    strategy: S,
) -> Option<SearchResult<S>> {
    let index = matches.first_match?;
    Some(SearchResult {
        strategy: Some(strategy),
        ..SearchResult::at(index, confidence)
    })
}

fn to_ambiguous_match_result<S>(
    matches: IndexedMatches,
    confidence: f64,
    strategy: S,
) -> Option<SearchResult<S>> {
    let index = matches.first_match?;
    Some(SearchResult {
        index: Some(index),
        confidence,
        match_count: Some(matches.match_count),
        match_indices: Some(matches.match_indices),
        strategy: Some(strategy),
    })
}

/// `  {n} | {line}` rows for `lines[center-context ..= center+context]`.
pub(crate) fn format_preview_window(
    lines: &[impl AsRef<str>],
    center: usize,
    context: usize,
    max_len: usize,
) -> String {
    let start = center.saturating_sub(context);
    let end = lines.len().min(center + context + 1);
    lines
        .get(start..end)
        .unwrap_or_default()
        .iter()
        .enumerate()
        .map(|(i, line)| {
            format!(
                "  {} | {}",
                start + i + 1,
                truncate_line(line.as_ref(), max_len)
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn line_number_at(content: &str, byte_index: usize) -> usize {
    content[..byte_index].matches('\n').count() + 1
}

fn find_exact_match_outcome(content: &str, target: &str) -> Option<MatchOutcome> {
    let mut first_index = None;
    let mut occurrences = 0;
    let mut recorded = Vec::new();
    let mut search_start = 0;
    while search_start + target.len() <= content.len() {
        let Some(found) = content[search_start..].find(target) else {
            break;
        };
        let index = search_start + found;
        first_index.get_or_insert(index);
        occurrences += 1;
        if recorded.len() < MAX_RECORDED_MATCHES {
            recorded.push(index);
        }
        search_start = index + target.len();
    }
    let first_index = first_index?;
    if occurrences > 1 {
        let content_lines: Vec<&str> = content.split('\n').collect();
        let mut occurrence_lines = Vec::new();
        let mut occurrence_previews = Vec::new();
        for index in recorded {
            let line_number = line_number_at(content, index);
            occurrence_lines.push(line_number);
            occurrence_previews.push(format_preview_window(
                &content_lines,
                line_number - 1,
                OCCURRENCE_PREVIEW_CONTEXT,
                OCCURRENCE_PREVIEW_MAX_LEN,
            ));
        }
        return Some(MatchOutcome {
            occurrences: Some(occurrences),
            occurrence_lines: Some(occurrence_lines),
            occurrence_previews: Some(occurrence_previews),
            ..MatchOutcome::default()
        });
    }
    Some(MatchOutcome {
        found: Some(FuzzyMatch {
            actual_text: target.to_owned(),
            start_index: first_index,
            start_line: line_number_at(content, first_index),
            confidence: 1.0,
        }),
        ..MatchOutcome::default()
    })
}

fn levenshtein<T: PartialEq + Copy>(a: &[T], b: &[T]) -> usize {
    let shared = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let (a, b) = (&a[shared..], &b[shared..]);
    let suffix = a
        .iter()
        .rev()
        .zip(b.iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let (a, b) = (&a[..a.len() - suffix], &b[..b.len() - suffix]);
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    // Keep the DP row on the shorter string.
    let (a, b) = if b.len() > a.len() { (b, a) } else { (a, b) };
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (line, &a_code) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = line + 1;
        for column in 1..=b.len() {
            let above = row[column];
            row[column] = if a_code == b[column - 1] {
                diagonal
            } else {
                (above + 1).min(row[column - 1] + 1).min(diagonal + 1)
            };
            diagonal = above;
        }
    }
    row[b.len()]
}

/// Levenshtein distance between two strings, in UTF-16 code units like the TS original.
pub fn levenshtein_distance(a: &str, b: &str) -> usize {
    if a == b {
        return 0;
    }
    if a.is_ascii() && b.is_ascii() {
        return levenshtein(a.as_bytes(), b.as_bytes());
    }
    let a: Vec<u16> = a.encode_utf16().collect();
    let b: Vec<u16> = b.encode_utf16().collect();
    levenshtein(&a, &b)
}

/// Similarity score between two strings (0 to 1).
pub fn similarity(a: &str, b: &str) -> f64 {
    let max_len = utf16_len(a).max(utf16_len(b));
    if max_len == 0 {
        return 1.0;
    }
    1.0 - levenshtein_distance(a, b) as f64 / max_len as f64
}

fn compute_relative_indent_depths(lines: &[&str]) -> Vec<usize> {
    let indents: Vec<usize> = lines.iter().map(|l| count_leading_whitespace(l)).collect();
    let non_empty: Vec<usize> = lines
        .iter()
        .zip(&indents)
        .filter(|(l, _)| !trim(l).is_empty())
        .map(|(_, &i)| i)
        .collect();
    let min_indent = non_empty.iter().copied().min().unwrap_or(0);
    let indent_unit = non_empty
        .iter()
        .map(|i| i - min_indent)
        .filter(|&s| s > 0)
        .min()
        .unwrap_or(1);
    lines
        .iter()
        .zip(&indents)
        .map(|(line, &indent)| {
            if trim(line).is_empty() || indent_unit == 0 {
                return 0;
            }
            // Math.round on a non-negative ratio: round half up.
            (2 * (indent - min_indent) + indent_unit) / (2 * indent_unit)
        })
        .collect()
}

fn normalize_lines(lines: &[&str], include_depth: bool) -> Vec<String> {
    let depths = include_depth.then(|| compute_relative_indent_depths(lines));
    lines
        .iter()
        .enumerate()
        .map(|(i, line)| {
            let prefix = match &depths {
                Some(d) => format!("{}|", d[i]),
                None => "|".to_owned(),
            };
            let trimmed = trim(line);
            if trimmed.is_empty() {
                prefix
            } else {
                prefix + normalize_for_fuzzy(trimmed).as_str()
            }
        })
        .collect()
}

fn compute_line_offsets(lines: &[&str]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(lines.len());
    let mut offset = 0;
    for line in lines {
        offsets.push(offset);
        offset += line.len() + 1;
    }
    offsets
}

struct BestFuzzyMatch {
    best: Option<FuzzyMatch>,
    above_threshold_count: usize,
    second_best_score: f64,
}

fn find_best_fuzzy_match_core(
    content_lines: &[&str],
    target_lines: &[&str],
    offsets: &[usize],
    threshold: f64,
    include_depth: bool,
) -> BestFuzzyMatch {
    let target_normalized = normalize_lines(target_lines, include_depth);
    let mut best: Option<FuzzyMatch> = None;
    let mut best_score = -1.0;
    let mut second_best_score = -1.0;
    let mut above_threshold_count = 0;
    let budget = Budget::start();
    for start in 0..=content_lines.len() - target_lines.len() {
        if budget.is_spent() {
            return BestFuzzyMatch {
                best: best.map(|b| FuzzyMatch {
                    confidence: b.confidence.min(threshold - f64::EPSILON),
                    ..b
                }),
                above_threshold_count: 0,
                second_best_score,
            };
        }
        let window = &content_lines[start..start + target_lines.len()];
        let window_normalized = normalize_lines(window, include_depth);
        // A window below this is neither the best one nor close enough to it to matter.
        let floor = f64::min(best_score, threshold - DOMINANT_FUZZY_DELTA);
        let score = fuzzy_score_at(&window_normalized, &target_normalized, 0, floor);
        if score >= threshold {
            above_threshold_count += 1;
        }
        if score > best_score {
            second_best_score = best_score;
            best_score = score;
            best = Some(FuzzyMatch {
                actual_text: window.join("\n"),
                start_index: offsets[start],
                start_line: start + 1,
                confidence: score,
            });
        } else if score > second_best_score {
            second_best_score = score;
        }
    }
    BestFuzzyMatch {
        best,
        above_threshold_count,
        second_best_score,
    }
}

fn find_best_fuzzy_match(content: &str, target: &str, threshold: f64) -> BestFuzzyMatch {
    let content_lines: Vec<&str> = content.split('\n').collect();
    let target_lines: Vec<&str> = target.split('\n').collect();
    if target.is_empty() || target_lines.len() > content_lines.len() {
        return BestFuzzyMatch {
            best: None,
            above_threshold_count: 0,
            second_best_score: 0.0,
        };
    }
    let offsets = compute_line_offsets(&content_lines);
    let mut result =
        find_best_fuzzy_match_core(&content_lines, &target_lines, &offsets, threshold, true);
    // Retry without indent depth if match is close but below threshold.
    if let Some(best) = &result.best
        && best.confidence < threshold
        && best.confidence >= FALLBACK_THRESHOLD
    {
        let no_depth =
            find_best_fuzzy_match_core(&content_lines, &target_lines, &offsets, threshold, false);
        if no_depth
            .best
            .as_ref()
            .is_some_and(|b| b.confidence > best.confidence)
        {
            result = no_depth;
        }
    }
    result
}

/// Find a match for `target` within `content`: exact first, then a line-window fuzzy match.
pub fn find_match(content: &str, target: &str, allow_fuzzy: bool, threshold: f64) -> MatchOutcome {
    if target.is_empty() {
        return MatchOutcome::default();
    }
    if let Some(exact) = find_exact_match_outcome(content, target) {
        return exact;
    }
    let BestFuzzyMatch {
        best,
        above_threshold_count,
        second_best_score,
    } = find_best_fuzzy_match(content, target, threshold);
    let Some(best) = best else {
        return MatchOutcome::default();
    };
    if allow_fuzzy && best.confidence >= threshold {
        if above_threshold_count == 1 {
            return MatchOutcome {
                found: Some(best.clone()),
                closest: Some(best),
                ..MatchOutcome::default()
            };
        }
        if above_threshold_count > 1
            && best.confidence >= DOMINANT_FUZZY_MIN_CONFIDENCE
            && best.confidence - second_best_score >= DOMINANT_FUZZY_DELTA
        {
            return MatchOutcome {
                found: Some(best.clone()),
                closest: Some(best),
                fuzzy_matches: Some(above_threshold_count),
                dominant_fuzzy: true,
                ..MatchOutcome::default()
            };
        }
    }
    MatchOutcome {
        closest: Some(best),
        fuzzy_matches: Some(above_threshold_count),
        ..MatchOutcome::default()
    }
}

fn matches_at<L: AsRef<str>, P: AsRef<str>>(
    lines: &[L],
    pattern: &[P],
    i: usize,
    compare: impl Fn(&str, &str) -> bool,
) -> bool {
    pattern
        .iter()
        .enumerate()
        .all(|(j, p)| compare(lines[i + j].as_ref(), p.as_ref()))
}

/// Average similarity of pre-normalized `pattern_norm` at `lines_norm[i..]`. Bails out early
/// with the partial average (always ≤ the true score) once `min_score` is unreachable.
fn fuzzy_score_at(lines_norm: &[String], pattern_norm: &[String], i: usize, min_score: f64) -> f64 {
    let count = pattern_norm.len() as f64;
    let mut total = 0.0;
    for (j, pat_norm) in pattern_norm.iter().enumerate() {
        let line_norm = &lines_norm[i + j];
        if line_norm == pat_norm {
            total += 1.0;
            continue;
        }
        let remaining = (pattern_norm.len() - j - 1) as f64;
        let (la, lb) = (utf16_len(line_norm), utf16_len(pat_norm));
        let max_len = la.max(lb) as f64;
        // similarity ≤ 1 − |lenA−lenB|/maxLen: test the bound before the DP.
        let upper_bound = 1.0 - la.abs_diff(lb) as f64 / max_len;
        if (total + upper_bound + remaining) / count < min_score {
            return total / count;
        }
        if upper_bound > 0.0 {
            total += similarity(line_norm, pat_norm);
        }
        if (total + remaining) / count < min_score {
            return total / count;
        }
    }
    total / count
}

fn norm_starts_with(line_norm: &str, pattern_norm: &str) -> bool {
    if pattern_norm.is_empty() {
        return line_norm.is_empty();
    }
    line_norm.starts_with(pattern_norm)
}

fn norm_includes(line_norm: &str, pattern_norm: &str) -> bool {
    if pattern_norm.is_empty() {
        return line_norm.is_empty();
    }
    let pattern_len = utf16_len(pattern_norm);
    if pattern_len < PARTIAL_MATCH_MIN_LENGTH || !line_norm.contains(pattern_norm) {
        return false;
    }
    pattern_len as f64 / utf16_len(line_norm).max(1) as f64 >= PARTIAL_MATCH_MIN_RATIO
}

fn strip_comment_prefix(line: &str) -> &str {
    let t = trim_start(line);
    let rest = ["/*", "*/", "//", "*", "#", ";"]
        .iter()
        .find_map(|p| t.strip_prefix(p))
        .or_else(|| t.strip_prefix("/ ").map(|_| &t[1..]))
        .unwrap_or(t);
    trim_start(rest)
}

type LinePredicate = fn(&str, &str) -> bool;

const EXACT_PASSES: [(LinePredicate, f64, SequenceMatchStrategy); 5] = [
    (|a, b| a == b, 1.0, SequenceMatchStrategy::Exact),
    (
        |a, b| trim_end(a) == trim_end(b),
        0.99,
        SequenceMatchStrategy::TrimTrailing,
    ),
    (|a, b| trim(a) == trim(b), 0.98, SequenceMatchStrategy::Trim),
    (
        |a, b| strip_comment_prefix(a) == strip_comment_prefix(b),
        0.975,
        SequenceMatchStrategy::CommentPrefix,
    ),
    (
        |a, b| normalize_unicode(a) == normalize_unicode(b),
        0.97,
        SequenceMatchStrategy::Unicode,
    ),
];

const PARTIAL_PASSES: [(LinePredicate, f64, SequenceMatchStrategy); 2] = [
    (norm_starts_with, 0.965, SequenceMatchStrategy::Prefix),
    (norm_includes, 0.94, SequenceMatchStrategy::Substring),
];

/// Find `pattern` within `lines` with decreasing strictness: exact, trailing whitespace
/// ignored, trimmed, comment prefix stripped, Unicode punctuation normalized, then (with
/// `allow_fuzzy`) prefix, substring, fuzzy similarity, and a character-level fallback.
/// With `eof`, matching at the end of the file is preferred.
pub fn seek_sequence<L: AsRef<str>, P: AsRef<str>>(
    lines: &[L],
    pattern: &[P],
    start: usize,
    eof: bool,
    allow_fuzzy: bool,
) -> SequenceSearchResult {
    if pattern.is_empty() {
        return SearchResult {
            strategy: Some(SequenceMatchStrategy::Exact),
            ..SearchResult::at(start, 1.0)
        };
    }
    if pattern.len() > lines.len() {
        return SearchResult::miss(0.0);
    }
    let max_start = lines.len() - pattern.len();
    let search_start = if eof { max_start } else { start };

    // Fuzzy and partial passes compare normalized forms; normalize once per call.
    let lines_norm: OnceCell<Vec<String>> = OnceCell::new();
    let pattern_norm: OnceCell<Vec<String>> = OnceCell::new();
    let get_lines_norm = || {
        lines_norm.get_or_init(|| {
            lines
                .iter()
                .map(|l| normalize_for_fuzzy(l.as_ref()))
                .collect()
        })
    };
    let get_pattern_norm = || {
        pattern_norm.get_or_init(|| {
            pattern
                .iter()
                .map(|l| normalize_for_fuzzy(l.as_ref()))
                .collect()
        })
    };

    let run_exact_passes = |from: usize, to: usize| -> Option<SequenceSearchResult> {
        for (compare, confidence, strategy) in EXACT_PASSES {
            let matches =
                collect_indexed_matches(from..=to, |i| matches_at(lines, pattern, i, compare));
            if let Some(result) = to_single_match_result(&matches, confidence, strategy) {
                return Some(result);
            }
        }
        if !allow_fuzzy {
            return None;
        }
        let (lines_norm, pattern_norm) = (get_lines_norm(), get_pattern_norm());
        for (compare, confidence, strategy) in PARTIAL_PASSES {
            let matches = collect_indexed_matches(from..=to, |i| {
                matches_at(lines_norm, pattern_norm, i, compare)
            });
            if let Some(result) = to_ambiguous_match_result(matches, confidence, strategy) {
                return Some(result);
            }
        }
        None
    };

    if let Some(result) = run_exact_passes(search_start, max_start) {
        return result;
    }
    if eof
        && search_start > start
        && let Some(result) = run_exact_passes(start, max_start)
    {
        return result;
    }
    if !allow_fuzzy {
        return SearchResult::miss(0.0);
    }

    // Fuzzy pass: best window above the threshold.
    let mut best_score = 0.0;
    let mut second_best_score = 0.0;
    let mut best_index: Option<usize> = None;
    let mut fuzzy_matches = IndexedMatches {
        first_match: None,
        match_count: 0,
        match_indices: Vec::new(),
    };
    let (lines_norm, pattern_norm) = (get_lines_norm(), get_pattern_norm());
    let budget = Budget::start();
    // Positions scoring below this can neither become a fuzzy match nor affect the
    // dominant-fuzzy gap test.
    let fuzzy_bail = SEQUENCE_FUZZY_THRESHOLD - DOMINANT_FUZZY_DELTA;
    let mut score_fuzzy_range = |range: std::ops::RangeInclusive<usize>| {
        for i in range {
            if budget.is_spent() {
                return;
            }
            let score = fuzzy_score_at(lines_norm, pattern_norm, i, fuzzy_bail);
            if score >= SEQUENCE_FUZZY_THRESHOLD {
                fuzzy_matches.first_match.get_or_insert(i);
                fuzzy_matches.match_count += 1;
                if fuzzy_matches.match_indices.len() < MAX_RECORDED_MATCHES {
                    fuzzy_matches.match_indices.push(i);
                }
            }
            if score > best_score {
                second_best_score = best_score;
                best_score = score;
                best_index = Some(i);
            } else if score > second_best_score {
                second_best_score = score;
            }
        }
    };
    score_fuzzy_range(search_start..=max_start);
    if eof && search_start > start {
        score_fuzzy_range(start..=search_start - 1);
    }

    if let Some(index) = best_index
        && best_score >= SEQUENCE_FUZZY_THRESHOLD
        && !budget.is_spent()
    {
        let dominant = fuzzy_matches.match_count > 1
            && best_score >= DOMINANT_FUZZY_MIN_CONFIDENCE
            && best_score - second_best_score >= DOMINANT_FUZZY_DELTA;
        return SearchResult {
            index: Some(index),
            confidence: best_score,
            match_count: Some(if dominant {
                1
            } else {
                fuzzy_matches.match_count
            }),
            match_indices: Some(fuzzy_matches.match_indices),
            strategy: Some(if dominant {
                SequenceMatchStrategy::FuzzyDominant
            } else {
                SequenceMatchStrategy::Fuzzy
            }),
        };
    }

    // Character-based fallback via find_match.
    let pattern_text = join_lines(pattern);
    let content_text = join_lines(lines.get(start..).unwrap_or_default());
    let outcome = find_match(
        &content_text,
        &pattern_text,
        true,
        CHARACTER_MATCH_THRESHOLD,
    );
    if let Some(found) = &outcome.found {
        let line_index = start + content_text[..found.start_index].matches('\n').count();
        return SearchResult {
            index: Some(line_index),
            confidence: found.confidence,
            match_count: Some(outcome.occurrences.or(outcome.fuzzy_matches).unwrap_or(1)),
            match_indices: None,
            strategy: Some(SequenceMatchStrategy::Character),
        };
    }
    SearchResult {
        match_count: outcome.occurrences.or(outcome.fuzzy_matches),
        ..SearchResult::miss(best_score)
    }
}

fn join_lines(lines: &[impl AsRef<str>]) -> String {
    let mut out = String::new();
    for (i, l) in lines.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(l.as_ref());
    }
    out
}

/// Best fuzzy position of `pattern` in `lines`, regardless of threshold (for error hints).
pub fn find_closest_sequence_match<L: AsRef<str>, P: AsRef<str>>(
    lines: &[L],
    pattern: &[P],
    start: usize,
    eof: bool,
) -> SequenceSearchResult {
    if pattern.is_empty() {
        return SearchResult {
            strategy: Some(SequenceMatchStrategy::Exact),
            ..SearchResult::at(start, 1.0)
        };
    }
    if pattern.len() > lines.len() {
        return SearchResult {
            strategy: Some(SequenceMatchStrategy::Fuzzy),
            ..SearchResult::miss(0.0)
        };
    }
    let max_start = lines.len() - pattern.len();
    let search_start = if eof { max_start } else { start };
    let lines_norm: Vec<String> = lines
        .iter()
        .map(|l| normalize_for_fuzzy(l.as_ref()))
        .collect();
    let pattern_norm: Vec<String> = pattern
        .iter()
        .map(|l| normalize_for_fuzzy(l.as_ref()))
        .collect();
    let mut best_index = None;
    let mut best_score = 0.0;
    let budget = Budget::start();
    // The running best is an exact bail threshold: a bailed position scores strictly below it.
    let mut scan = |range: std::ops::Range<usize>| {
        for i in range {
            if budget.is_spent() {
                return;
            }
            let score = fuzzy_score_at(&lines_norm, &pattern_norm, i, best_score);
            if score > best_score {
                best_score = score;
                best_index = Some(i);
            }
        }
    };
    scan(search_start..max_start + 1);
    if eof && search_start > start {
        scan(start..search_start);
    }
    SearchResult {
        index: best_index,
        strategy: Some(SequenceMatchStrategy::Fuzzy),
        ..SearchResult::miss(best_score)
    }
}

/// Find a context line from `start_from` with progressive strategies: exact, trimmed,
/// Unicode-normalized, then (with `allow_fuzzy`) prefix, substring, fuzzy, and a retry
/// without `()` for function-call style anchors.
pub fn find_context_line<L: AsRef<str>>(
    lines: &[L],
    context: &str,
    start_from: usize,
    allow_fuzzy: bool,
) -> ContextLineResult {
    find_context_line_inner(lines, context, start_from, allow_fuzzy, false)
}

fn find_context_line_inner<L: AsRef<str>>(
    lines: &[L],
    context: &str,
    start_from: usize,
    allow_fuzzy: bool,
    skip_function_fallback: bool,
) -> ContextLineResult {
    let trimmed_context = trim(context);
    let range = || start_from..lines.len();
    let line = |i: usize| lines[i].as_ref();

    let exact = collect_indexed_matches(range(), |i| line(i) == context);
    if let Some(r) = to_ambiguous_match_result(exact, 1.0, ContextMatchStrategy::Exact) {
        return r;
    }
    let trimmed = collect_indexed_matches(range(), |i| trim(line(i)) == trimmed_context);
    if let Some(r) = to_ambiguous_match_result(trimmed, 0.99, ContextMatchStrategy::Trim) {
        return r;
    }
    let normalized_context = normalize_unicode(context);
    let unicode = collect_indexed_matches(range(), |i| {
        normalize_unicode(line(i)) == normalized_context
    });
    if let Some(r) = to_ambiguous_match_result(unicode, 0.98, ContextMatchStrategy::Unicode) {
        return r;
    }
    if !allow_fuzzy {
        return SearchResult::miss(0.0);
    }

    let context_norm = normalize_for_fuzzy(context);
    if !context_norm.is_empty() {
        let prefix = collect_indexed_matches(range(), |i| {
            normalize_for_fuzzy(line(i)).starts_with(&context_norm)
        });
        if let Some(r) = to_ambiguous_match_result(prefix, 0.96, ContextMatchStrategy::Prefix) {
            return r;
        }
    }

    // Substring: a unique hit is accepted regardless of ratio; several are filtered by ratio.
    let context_len = utf16_len(&context_norm);
    if context_len >= PARTIAL_MATCH_MIN_LENGTH {
        let all: Vec<(usize, f64)> = range()
            .filter_map(|i| {
                let line_norm = normalize_for_fuzzy(line(i));
                line_norm
                    .contains(&context_norm)
                    .then(|| (i, context_len as f64 / utf16_len(&line_norm).max(1) as f64))
            })
            .collect();
        let match_indices: Vec<usize> = all.iter().take(5).map(|&(i, _)| i).collect();
        let substring = |index: usize, count: usize, indices: Vec<usize>| SearchResult {
            index: Some(index),
            confidence: 0.94,
            match_count: Some(count),
            match_indices: Some(indices),
            strategy: Some(ContextMatchStrategy::Substring),
        };
        if all.len() == 1 {
            return substring(all[0].0, 1, match_indices);
        }
        let passing: Vec<usize> = all
            .iter()
            .filter(|&&(_, ratio)| ratio >= PARTIAL_MATCH_MIN_RATIO)
            .map(|&(i, _)| i)
            .collect();
        if let Some(&first) = passing.first() {
            return substring(first, passing.len(), match_indices);
        }
        if all.len() > 1 {
            return substring(all[0].0, all.len(), match_indices);
        }
    }

    // Fuzzy similarity.
    let mut best_index = None;
    let mut best_score = 0.0;
    let mut fuzzy = IndexedMatches {
        first_match: None,
        match_count: 0,
        match_indices: Vec::new(),
    };
    for i in range() {
        let score = similarity(&normalize_for_fuzzy(line(i)), &context_norm);
        if score >= CONTEXT_FUZZY_THRESHOLD {
            fuzzy.first_match.get_or_insert(i);
            fuzzy.match_count += 1;
            if fuzzy.match_indices.len() < MAX_RECORDED_MATCHES {
                fuzzy.match_indices.push(i);
            }
        }
        if score > best_score {
            best_score = score;
            best_index = Some(i);
        }
    }
    if let Some(index) = best_index
        && best_score >= CONTEXT_FUZZY_THRESHOLD
    {
        return SearchResult {
            index: Some(index),
            confidence: best_score,
            match_count: Some(fuzzy.match_count),
            match_indices: Some(fuzzy.match_indices),
            strategy: Some(ContextMatchStrategy::Fuzzy),
        };
    }

    if !skip_function_fallback && let Some(stem) = trimmed_context.strip_suffix("()") {
        let with_paren = format!("{stem}(");
        let paren = find_context_line_inner(lines, &with_paren, start_from, allow_fuzzy, true);
        if paren.index.is_some() || paren.match_count.unwrap_or(0) > 0 {
            return paren;
        }
        return find_context_line_inner(lines, stem, start_from, allow_fuzzy, true);
    }
    SearchResult::miss(best_score)
}
