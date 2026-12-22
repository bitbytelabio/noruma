//! Output bounding (with file spilling to `output_dir`), path resolution, and UTF-8 char-boundary
//! truncation helpers.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::sandbox::FileAccess;
use crate::sys::{self, OsSys, Sys};
use crate::tool::ToolContext;

/// Default maximum tool output size in bytes.
pub const DEFAULT_MAX_OUTPUT: usize = 30_000;

/// Bytes of a spilled output kept inline before the notice.
const SPILL_INLINE_HEAD: usize = 4_000;
/// Bytes of a spilled output kept inline after the notice.
const SPILL_INLINE_TAIL: usize = 1_500;

/// Slack for spill/truncation notices in [`capture_once`].
pub const CAPTURE_NOTICE_SLACK: usize = 4_096;

static SPILL_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn max_out(tc: Option<&ToolContext>) -> usize {
    tc.and_then(|t| t.max_output_chars)
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_OUTPUT)
}

/// Output cap in effect for `tc`.
#[must_use]
pub fn max_output(tc: Option<&ToolContext>) -> usize {
    max_out(tc)
}

/// Bounds `s` to `max_out(tc)`; spills to `tc.output_dir` when set, else truncates head+tail.
#[must_use]
pub fn capture(tc: Option<&ToolContext>, s: &str) -> String {
    capture_with(&OsSys, tc, s)
}

/// [`capture`] with working directory from `sys`.
#[must_use]
pub fn capture_with(sys: &dyn Sys, tc: Option<&ToolContext>, s: &str) -> String {
    let max = max_out(tc);
    if s.len() <= max {
        return s.to_owned();
    }
    if let Some(dir) = tc
        .and_then(|t| t.output_dir.as_deref())
        .filter(|d| !d.as_os_str().is_empty())
        && let Ok(path) = spill_output(sys, tc, dir, s)
    {
        let lines = s.bytes().filter(|&b| b == b'\n').count() + 1;
        // The whole output is on disk: keep only enough inline to decide what to read from
        // it. A full `max` head stayed in every later request of the session.
        let head = cut_head(s, max.min(SPILL_INLINE_HEAD));
        let tail = cut_tail(s, (max / 4).min(SPILL_INLINE_TAIL));
        return format!(
            "{head}\n\n... <persisted-output>[Output too large: full {} bytes / {lines} lines; head and tail shown. Full output saved to  {} </persisted-output>\n\n{tail}",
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
#[must_use]
pub fn capture_once(tc: Option<&ToolContext>, s: &str) -> String {
    capture_once_with(&OsSys, tc, s)
}

/// [`capture_once`] with working directory from `sys`.
#[must_use]
pub fn capture_once_with(sys: &dyn Sys, tc: Option<&ToolContext>, s: &str) -> String {
    if already_captured(s) && s.len() <= max_out(tc).saturating_add(CAPTURE_NOTICE_SLACK) {
        return s.to_owned();
    }
    capture_with(sys, tc, s)
}

/// Saves what a tool said as `dir/name` (mode 600) and returns the path. A command of the session
/// can prepare a `dir` it writes to: links it can have put there are not followed, and a name that
/// is taken is refused.
///
/// # Errors
/// Those, and when `dir` or the file cannot be created.
pub fn save_output(
    tc: Option<&ToolContext>,
    dir: &Path,
    name: &str,
    data: &[u8],
) -> std::io::Result<PathBuf> {
    FileAccess::of(tc).save_new(dir, name, data)
}

fn spill_output(
    sys: &dyn Sys,
    tc: Option<&ToolContext>,
    dir: &Path,
    s: &str,
) -> std::io::Result<PathBuf> {
    let dir = sys::abs(sys, dir)?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let name = format!("output-{now}-{seq}.txt");
    save_output(tc, &dir, &name, s.as_bytes())
}

/// Joins a relative path to `tc.working_dir`.
pub(crate) fn resolve_path(tc: Option<&ToolContext>, p: &str) -> PathBuf {
    let path = Path::new(p);
    match tc
        .and_then(|t| t.working_dir.as_deref())
        .filter(|d| !d.as_os_str().is_empty())
    {
        Some(dir) if !path.is_absolute() => sys::join(&[dir, path]),
        _ => path.to_path_buf(),
    }
}

/// Cuts `s` to `max` bytes, keeping char-boundary head and tail around a notice.
pub(crate) fn truncate(s: &str, max: usize) -> String {
    if max == 0 || s.len() <= max {
        return s.to_owned();
    }
    let half = max / 2;
    let head = cut_head(s, half);
    let tail = cut_tail(s, half);
    format!(
        "{head}\n\n... [{} characters truncated] ...\n\n{tail}",
        s.len() - max
    )
}

/// Largest byte length `<= max` ending on a UTF-8 char boundary.
pub(crate) fn char_safe_len(s: &str, max: usize) -> usize {
    if max == 0 {
        return 0;
    }
    if s.len() <= max {
        return s.len();
    }
    s.floor_char_boundary(max)
}

pub(crate) fn cut_head(s: &str, max: usize) -> &str {
    &s[..char_safe_len(s, max)]
}

pub(crate) fn cut_tail(s: &str, max: usize) -> &str {
    if max == 0 {
        return "";
    }
    if s.len() <= max {
        return s;
    }
    let start = s.ceil_char_boundary(s.len() - max);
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
            max_output_chars: Some(101),
            ..ToolContext::default()
        };
        let out = capture(Some(&tc), &(long + "尾部"));
        assert!(
            out.starts_with('测') && out.ends_with("尾部") && out.contains("characters truncated]")
        );
    }

    #[test]
    fn spilled_output_keeps_a_short_head_and_tail_inline() {
        let dir = std::env::temp_dir().join(format!("noruma-spill-{}", std::process::id()));
        let tc = ToolContext {
            max_output_chars: Some(12_000),
            output_dir: Some(dir.clone()),
            ..ToolContext::default()
        };
        let big = format!("HEAD{}TAIL", "m".repeat(100_000));
        let out = capture(Some(&tc), &big);
        assert!(
            out.starts_with("HEAD") && out.ends_with("TAIL"),
            "head and tail stay inline"
        );
        assert!(
            out.len() <= SPILL_INLINE_HEAD + SPILL_INLINE_TAIL + CAPTURE_NOTICE_SLACK,
            "inline part is bounded, got {}",
            out.len()
        );
        assert_eq!(
            capture_once(Some(&tc), &out),
            out,
            "a spilled result is not re-captured"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn capture_once_is_idempotent() {
        let tc = ToolContext {
            max_output_chars: Some(100),
            ..ToolContext::default()
        };
        let first = capture_once(Some(&tc), &"y".repeat(5000));
        assert_eq!(capture_once(Some(&tc), &first), first);
        let spoof = format!("<persisted-output>{}", "x".repeat(100 * 1024));
        assert!(capture_once(Some(&tc), &spoof).len() <= 100 + CAPTURE_NOTICE_SLACK);
    }
}
