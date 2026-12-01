//! Output bounding (with file spilling to `output_dir`), path resolution, and UTF-8 char-boundary
//! truncation helpers.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::sys::{self, OsSys, Sys};
use super::tool::ToolContext;

/// Default maximum tool output size in bytes.
pub const DEFAULT_MAX_OUTPUT: i64 = 30000;

/// Slack for spill/truncation notices in [`capture_once`].
pub const CAPTURE_NOTICE_SLACK: i64 = 4096;

static SPILL_SEQ: AtomicI64 = AtomicI64::new(0);

pub(crate) fn max_out(tc: Option<&ToolContext>) -> i64 {
    match tc {
        Some(tc) if tc.max_output_chars > 0 => tc.max_output_chars,
        _ => DEFAULT_MAX_OUTPUT,
    }
}

/// Output cap in effect for `tc`.
pub fn max_output(tc: Option<&ToolContext>) -> i64 {
    max_out(tc)
}

pub(crate) fn slen(s: &str) -> i64 {
    i64::try_from(s.len()).unwrap_or(i64::MAX)
}

/// Bounds `s` to `max_out(tc)`; spills to `tc.output_dir` when set, else truncates head+tail.
pub fn capture(tc: Option<&ToolContext>, s: &str) -> String {
    capture_with(&OsSys, tc, s)
}

/// [`capture`] with working directory from `sys`.
pub fn capture_with(sys: &dyn Sys, tc: Option<&ToolContext>, s: &str) -> String {
    let max = max_out(tc);
    if slen(s) <= max {
        return s.to_owned();
    }
    if let Some(tc) = tc
        && !tc.output_dir.is_empty()
        && let Ok(path) = spill_output(sys, Path::new(&tc.output_dir), s)
    {
        let lines = s.bytes().filter(|&b| b == b'\n').count() + 1;
        let head = cut_head(s, max);
        return format!(
            "{head}\n\n... <persisted-output>[Output too large: full {} bytes / {lines} lines.Full output saved to  {} </persisted-output>",
            s.len(),
            path.display()
        );
    }
    truncate(s, max)
}

fn already_captured(s: &str) -> bool {
    s.contains("<persisted-output>") || s.contains("characters truncated]")
}

/// Idempotent [`capture`]: leaves already-captured output unchanged if within slack.
pub fn capture_once(tc: Option<&ToolContext>, s: &str) -> String {
    capture_once_with(&OsSys, tc, s)
}

/// [`capture_once`] with working directory from `sys`.
pub fn capture_once_with(sys: &dyn Sys, tc: Option<&ToolContext>, s: &str) -> String {
    if already_captured(s) && slen(s) <= max_out(tc).saturating_add(CAPTURE_NOTICE_SLACK) {
        return s.to_owned();
    }
    capture_with(sys, tc, s)
}

fn spill_output(sys: &dyn Sys, dir: &Path, s: &str) -> Result<PathBuf, std::io::Error> {
    let abs = sys::abs(sys, dir)?;
    sys::mkdir_all(&abs, 0o700)?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let seq = SPILL_SEQ.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
    let name = format!("output-{now}-{seq}.txt");
    let path = sys::join(&[&abs, Path::new(&name)]);
    sys::write_file(&path, s.as_bytes(), 0o600)?;
    Ok(path)
}

/// Joins a relative path to `tc.working_dir`.
pub(crate) fn resolve_path(tc: Option<&ToolContext>, p: &str) -> PathBuf {
    let path = Path::new(p);
    match tc {
        Some(tc) if !path.is_absolute() && !tc.working_dir.is_empty() => {
            sys::join(&[Path::new(&tc.working_dir), path])
        }
        _ => path.to_path_buf(),
    }
}

/// Cuts `s` to `max` bytes, keeping char-boundary head and tail around a notice.
pub(crate) fn truncate(s: &str, max: i64) -> String {
    if max <= 0 || slen(s) <= max {
        return s.to_owned();
    }
    let half = max / 2;
    let head = cut_head(s, half);
    let tail = cut_tail(s, half);
    format!(
        "{head}\n\n... [{} characters truncated] ...\n\n{tail}",
        slen(s) - max
    )
}

/// Largest byte length `<= max` ending on a UTF-8 char boundary.
pub(crate) fn char_safe_len(s: &str, max: i64) -> usize {
    if max <= 0 {
        return 0;
    }
    if slen(s) <= max {
        return s.len();
    }
    let mut m = usize::try_from(max).unwrap_or(s.len());
    while m > 0 && !s.is_char_boundary(m) {
        m -= 1;
    }
    m
}

pub(crate) fn cut_head(s: &str, max: i64) -> &str {
    &s[..char_safe_len(s, max)]
}

pub(crate) fn cut_tail(s: &str, max: i64) -> &str {
    if max <= 0 {
        return "";
    }
    if slen(s) <= max {
        return s;
    }
    let mut start = s.len() - usize::try_from(max).unwrap_or(s.len());
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_safe_helpers() {
        let s = "a日b";
        for (max, want) in [
            (0, ""),
            (1, "a"),
            (2, "a"),
            (3, "a"),
            (4, "a日"),
            (5, "a日b"),
            (9, "a日b"),
        ] {
            assert_eq!(&s[..char_safe_len(s, max)], want, "max {max}");
        }
    }

    #[test]
    fn truncate_keeps_char_boundaries() {
        let long = "测".repeat(400);
        let tc = ToolContext {
            max_output_chars: 101,
            ..ToolContext::default()
        };
        let out = capture(Some(&tc), &(long + "尾部"));
        assert!(
            out.starts_with('测') && out.ends_with("尾部") && out.contains("characters truncated]")
        );
    }

    #[test]
    fn capture_once_is_idempotent() {
        let tc = ToolContext {
            max_output_chars: 100,
            ..ToolContext::default()
        };
        let first = capture_once(Some(&tc), &"y".repeat(5000));
        assert_eq!(capture_once(Some(&tc), &first), first);
        let spoof = format!("<persisted-output>{}", "x".repeat(100 * 1024));
        assert!(slen(&capture_once(Some(&tc), &spoof)) <= 100 + CAPTURE_NOTICE_SLACK);
    }
}
