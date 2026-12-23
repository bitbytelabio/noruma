//! Output bounding (with file spilling to `output_dir`), path resolution, and UTF-8 char-boundary
//! truncation helpers.

use std::fs::File;
use std::io::{self, Read as _, Seek as _, SeekFrom, Write as _};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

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
        && let Ok(path) = spill_output(sys, dir, s)
    {
        let lines = s.bytes().filter(|&b| b == b'\n').count() + 1;
        let (head, tail) = spill_inline(max);
        return spill_notice(cut_head(s, head), cut_tail(s, tail), s.len(), lines, &path);
    }
    truncate(s, max)
}

/// Bytes of head and tail kept inline of an output saved to disk: only enough to decide what to
/// read from it. A full `max` head stayed in every later request of the session.
fn spill_inline(max: usize) -> (usize, usize) {
    (max.min(SPILL_INLINE_HEAD), (max / 4).min(SPILL_INLINE_TAIL))
}

fn spill_notice(head: &str, tail: &str, bytes: usize, lines: usize, path: &Path) -> String {
    let breaks = |s: &str| s.bytes().filter(|&b| b == b'\n').count();
    let (from, to) = (breaks(head) + 1, lines.saturating_sub(breaks(tail)));
    let rest = if from < to {
        format!("Not shown here: its lines {from}-{to}, Read it with offset={from}")
    } else {
        format!("Not shown here: the middle of its line {from}, cut it out with Grep or Bash")
    };
    format!(
        "{head}\n\n... <persisted-output>[Output too large: {bytes} bytes / {lines} lines received; head and tail shown. All that was received is saved to  {} . {rest}]</persisted-output>\n\n{tail}",
        path.display()
    )
}

/// [`capture`] for an output that is in the file `path`: the inline part is cut from the ends of
/// the file, the whole of it is copied to `tc.output_dir`.
pub(crate) fn capture_file(
    sys: &dyn Sys,
    tc: Option<&ToolContext>,
    path: &Path,
) -> io::Result<String> {
    let max = max_out(tc);
    let mut f = File::open(path)?;
    let size = usize::try_from(f.metadata()?.len()).unwrap_or(usize::MAX);
    if size <= max {
        let mut b = Vec::with_capacity(size);
        f.take(max as u64).read_to_end(&mut b)?;
        return Ok(capture_with(sys, tc, &String::from_utf8_lossy(&b)));
    }
    let dir = tc
        .and_then(|t| t.output_dir.as_deref())
        .filter(|d| !d.as_os_str().is_empty());
    let saved = dir.and_then(|d| spill_file(sys, d, &mut f, size).ok());
    let (head, tail) = if saved.is_some() {
        spill_inline(max)
    } else {
        (max / 2, max / 2)
    };
    let mut part = |at: usize, len: usize| -> io::Result<Vec<u8>> {
        f.seek(SeekFrom::Start(at as u64))?;
        let mut b = Vec::with_capacity(len);
        (&f).take(len as u64).read_to_end(&mut b)?;
        Ok(b)
    };
    let (head, tail) = (part(0, head)?, part(size - tail, tail)?);
    let head = String::from_utf8_lossy(&head[..head.len() - incomplete_suffix(&head)]);
    let tail = String::from_utf8_lossy(&tail[utf8_cont_len(&tail)..]);
    Ok(match saved {
        Some((path, lines)) => spill_notice(&head, &tail, size, lines, &path),
        None => truncated_notice(&head, &tail, size - max),
    })
}

/// Copies the first `size` bytes of `from` to a new file in `dir`; returns its path and the
/// number of lines.
fn spill_file(
    sys: &dyn Sys,
    dir: &Path,
    from: &mut File,
    size: usize,
) -> io::Result<(PathBuf, usize)> {
    let path = spill_path(sys, dir)?;
    let mut to = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)?;
    let mut buf = vec![0u8; 64 * 1024];
    let (mut left, mut lines) = (size, 1);
    let copied = loop {
        if left == 0 {
            break Ok(());
        }
        let want = left.min(buf.len());
        match from.read(&mut buf[..want]) {
            Ok(0) => break Ok(()),
            Ok(n) => {
                lines += buf[..n].iter().filter(|&&b| b == b'\n').count();
                left -= n;
                if let Err(e) = to.write_all(&buf[..n]) {
                    break Err(e);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => break Err(e),
        }
    };
    if let Err(e) = copied {
        sys::remove(&path);
        return Err(e);
    }
    Ok((path, lines))
}

/// Number of UTF-8 continuation bytes `b` starts with: the rest of a character cut before it.
pub(crate) fn utf8_cont_len(b: &[u8]) -> usize {
    b.iter()
        .take(3)
        .take_while(|&&c| (c & 0b1100_0000) == 0b1000_0000)
        .count()
}

/// Length of the unfinished character `b` ends with, 0 when it ends on a boundary (or in bytes
/// that are not UTF-8 anyway).
pub(crate) fn incomplete_suffix(b: &[u8]) -> usize {
    for (i, &c) in b.iter().rev().take(3).enumerate() {
        let len = match c {
            0x80..=0xBF => continue,
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => 1,
        };
        return if len > i + 1 { i + 1 } else { 0 };
    }
    0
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

fn spill_output(sys: &dyn Sys, dir: &Path, s: &str) -> io::Result<PathBuf> {
    let path = spill_path(sys, dir)?;
    sys::write_file(&path, s.as_bytes(), 0o600)?;
    Ok(path)
}

/// The path of a new spill file in `dir`, which is created if missing.
fn spill_path(sys: &dyn Sys, dir: &Path) -> io::Result<PathBuf> {
    let abs = sys::abs(sys, dir)?;
    sys::mkdir_all(&abs, 0o700)?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let name = format!("output-{now}-{seq}.txt");
    Ok(sys::join(&[&abs, Path::new(&name)]))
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
    truncated_notice(cut_head(s, half), cut_tail(s, half), s.len() - max)
}

fn truncated_notice(head: &str, tail: &str, cut: usize) -> String {
    format!("{head}\n\n... [{cut} characters truncated] ...\n\n{tail}")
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

    /// A program may drop output itself, which nobody here sees.
    #[test]
    fn spill_notice_claims_only_what_was_received() {
        let notice = spill_notice("a", "b", 9, 2, Path::new("/x"));
        assert!(!notice.to_lowercase().contains("full"), "{notice}");
        assert!(notice.contains("9 bytes / 2 lines received"), "{notice}");
    }

    /// The model read the saved file from its start, or not at all: it could not tell which part
    /// it had not seen.
    #[test]
    fn spill_notice_says_where_the_missing_part_is() {
        let dir = std::env::temp_dir().join(format!("noruma-spill-rest-{}", std::process::id()));
        let tc = ToolContext {
            max_output_chars: Some(12_000),
            output_dir: Some(dir.clone()),
            ..ToolContext::default()
        };
        let rows: Vec<String> = (1..=2_000).map(|i| format!("row {i}")).collect();
        let out = capture(Some(&tc), &rows.join("\n"));
        let (head, rest) = out.split_once("\n\n... <persisted-output>").unwrap();
        let (notice, tail) = rest.split_once("</persisted-output>\n\n").unwrap();
        let range = notice.split_once("its lines ").unwrap().1;
        let (range, hint) = range.split_once(", ").unwrap();
        let (from, to) = range.split_once('-').unwrap();
        assert_eq!(hint, format!("Read it with offset={from}]"));
        let (from, to): (usize, usize) = (from.parse().unwrap(), to.parse().unwrap());
        assert!(head.starts_with(&rows[..from - 1].join("\n")), "{from}");
        assert!(tail.ends_with(&rows[to..].join("\n")), "{to}");
        assert!(!head.contains(&rows[from]) && !tail.contains(&rows[to - 2]));

        let out = capture(Some(&tc), &"x".repeat(20_000));
        assert!(out.contains("the middle of its line 1,"), "{out}");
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
