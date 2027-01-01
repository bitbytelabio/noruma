//! Line-window matching with a tolerance ladder, shared by replace and apply_patch.

use std::time::{Duration, Instant};

use similar::{Algorithm, DiffOp, TextDiff};

use super::normalize::fuzzy_norm;

// Exercise expiry on the same large inputs without waiting seconds for each fallback pass.
const PASS_BUDGET: Duration = if cfg!(test) {
    Duration::from_millis(100)
} else {
    Duration::from_secs(2)
};

/// Time one similarity pass over a file may take. A file of tens of thousands of lines has as many
/// windows to compare; unless all of them were, no match is known to be the only one, so a pass
/// that ran out of time accepts none.
pub(crate) struct Budget(Instant);

impl Budget {
    pub(crate) fn start() -> Budget {
        Budget(Instant::now() + PASS_BUDGET)
    }

    pub(crate) fn is_spent(&self) -> bool {
        Instant::now() > self.0
    }
}

/// How loosely a window had to be compared to match.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Level {
    Exact,
    TrimEnd,
    Trim,
    Normalized,
    Similar(f64),
}

impl Level {
    /// Short label for result messages; `None` for exact.
    pub fn label(self) -> Option<String> {
        match self {
            Level::Exact => None,
            Level::TrimEnd => Some("trim-end".into()),
            Level::Trim => Some("trim".into()),
            Level::Normalized => Some("normalized".into()),
            Level::Similar(r) => Some(format!("similarity {r:.2}")),
        }
    }
}

/// Closest window when nothing matched, for error messages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Miss {
    pub best_ratio: f64,
    pub best_start: Option<usize>,
}

fn windows_where(
    hay: &[&str],
    needle: &[&str],
    start: usize,
    eq: impl Fn(&str, &str) -> bool,
) -> Vec<usize> {
    let k = needle.len();
    if k == 0 || hay.len() < k {
        return Vec::new();
    }
    (start..=hay.len() - k)
        .filter(|&i| hay[i..i + k].iter().zip(needle).all(|(h, n)| eq(h, n)))
        .collect()
}

/// Character similarity of two texts in `[0, 1]`.
pub fn similarity(a: &str, b: &str) -> f64 {
    f64::from(
        TextDiff::configure()
            .algorithm(Algorithm::Myers)
            .diff_chars(a, b)
            .ratio(),
    )
}

/// Window starts (at or after `start`) where `needle` matches `hay` line by line, at the
/// strictest level that matches anywhere. With `fuzzy`, a last-resort similarity pass accepts
/// the single best window at or above `threshold` when no other comes within 0.001 of it.
pub fn find_line_windows(
    hay: &[&str],
    needle: &[&str],
    start: usize,
    fuzzy: bool,
    threshold: f64,
) -> Result<(Level, Vec<usize>), Miss> {
    type LineEq = fn(&str, &str) -> bool;
    let ladder: [(Level, LineEq); 4] = [
        (Level::Exact, |h, n| h == n),
        (Level::TrimEnd, |h, n| h.trim_end() == n.trim_end()),
        (Level::Trim, |h, n| h.trim() == n.trim()),
        (Level::Normalized, |h, n| fuzzy_norm(h) == fuzzy_norm(n)),
    ];
    for (level, eq) in ladder {
        let w = windows_where(hay, needle, start, eq);
        if !w.is_empty() {
            return Ok((level, w));
        }
    }
    let k = needle.len();
    let mut miss = Miss {
        best_ratio: 0.0,
        best_start: None,
    };
    if k == 0 || hay.len() < k || start > hay.len() - k {
        return Err(miss);
    }
    let target = needle.join("\n");
    let mut second = 0.0_f64;
    let budget = Budget::start();
    for i in start..=hay.len() - k {
        if budget.is_spent() {
            return Err(miss);
        }
        let window = hay[i..i + k].join("\n");
        // Ratio can't exceed 2·min/(a+b). Only prune windows that can neither improve `second`
        // nor challenge the dominance gap against `miss.best_ratio`.
        let (a, b) = (window.chars().count(), target.chars().count());
        let bound = if a + b == 0 {
            1.0
        } else {
            2.0 * a.min(b) as f64 / (a + b) as f64
        };
        let min_relevant = if miss.best_ratio >= threshold {
            second.max(miss.best_ratio - 0.08)
        } else {
            second.max(miss.best_ratio)
        };
        if bound < min_relevant {
            continue;
        }
        let r = similarity(&window, &target);
        if r > miss.best_ratio {
            second = miss.best_ratio;
            miss = Miss {
                best_ratio: r,
                best_start: Some(i),
            };
        } else if r > second {
            second = r;
        }
    }
    let dominant = if second >= threshold {
        miss.best_ratio >= 0.97 && miss.best_ratio - second >= 0.08
    } else {
        miss.best_ratio - second > 0.001
    };
    match miss.best_start {
        Some(i) if fuzzy && miss.best_ratio >= threshold && dominant => {
            Ok((Level::Similar(miss.best_ratio), vec![i]))
        }
        _ => Err(miss),
    }
}

/// A run of equal, added, or removed lines in a line diff (`count` lines).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineRun {
    pub count: usize,
    pub added: bool,
    pub removed: bool,
}

/// Myers line diff of `a` and `b` (split on `\n`) as runs; a replacement is a removed run
/// followed by an added run.
pub fn diff_line_runs(a: &str, b: &str) -> Vec<LineRun> {
    let al: Vec<&str> = a.split('\n').collect();
    let bl: Vec<&str> = b.split('\n').collect();
    diff_slices_runs(&al, &bl)
}

/// [`diff_line_runs`] over pre-split lines.
pub fn diff_slices_runs(a: &[&str], b: &[&str]) -> Vec<LineRun> {
    let diff = TextDiff::configure()
        .algorithm(Algorithm::Myers)
        .diff_slices(a, b);
    let mut runs = Vec::new();
    let mut push = |count: usize, added: bool, removed: bool| {
        if count > 0 {
            runs.push(LineRun {
                count,
                added,
                removed,
            });
        }
    };
    for op in diff.ops() {
        match *op {
            DiffOp::Equal { len, .. } => push(len, false, false),
            DiffOp::Delete { old_len, .. } => push(old_len, false, true),
            DiffOp::Insert { new_len, .. } => push(new_len, true, false),
            DiffOp::Replace {
                old_len, new_len, ..
            } => {
                push(old_len, false, true);
                push(new_len, true, false);
            }
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladder_prefers_strictest() {
        let hay = ["fn a() {", "    x();  ", "}", "  x();"];
        let (lvl, w) = find_line_windows(&hay, &["x();"], 0, false, 0.95).expect("trim match");
        assert_eq!((lvl, w), (Level::Trim, vec![1, 3]));
        let (lvl, w) = find_line_windows(&hay, &["    x();"], 0, false, 0.95).expect("trim-end");
        assert_eq!((lvl, w), (Level::TrimEnd, vec![1]));
        let (lvl, w) = find_line_windows(&hay, &["x();"], 2, false, 0.95).expect("from cursor");
        assert_eq!((lvl, w), (Level::Trim, vec![3]));
    }

    #[test]
    fn similarity_needs_unique_best() {
        let hay = ["let total = price * qty;", "other"];
        let r = find_line_windows(&hay, &["let total = price * qtty;"], 0, true, 0.9);
        assert!(
            matches!(r, Ok((Level::Similar(_), ref w)) if w == &[0]),
            "{r:?}"
        );
        let miss = find_line_windows(&hay, &["zzz"], 0, true, 0.9).expect_err("no match");
        assert!(miss.best_ratio < 0.9);
        assert!(find_line_windows(&hay, &["let total = price * qtty;"], 0, false, 0.9).is_err());
    }

    #[test]
    fn line_runs() {
        let runs = diff_line_runs("a\nb\nc", "a\nx\nc\nd");
        assert_eq!(
            runs,
            [
                LineRun {
                    count: 1,
                    added: false,
                    removed: false
                },
                LineRun {
                    count: 1,
                    added: false,
                    removed: true
                },
                LineRun {
                    count: 1,
                    added: true,
                    removed: false
                },
                LineRun {
                    count: 1,
                    added: false,
                    removed: false
                },
                LineRun {
                    count: 1,
                    added: true,
                    removed: false
                },
            ]
        );
    }
}
