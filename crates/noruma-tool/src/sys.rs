//! Process environment abstraction ([`Sys`]), filesystem helpers, path normalization, glob
//! matching, and executable PATH lookup.

use std::fs;
use std::io::{self, Write as _};
use std::os::unix::fs::{
    DirBuilderExt as _, MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _,
};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Process state read by tools: environment variables and working directory.
pub trait Sys: Send + Sync {
    /// Reads an environment variable.
    fn getenv(&self, key: &str) -> Option<String>;
    /// Current working directory.
    fn getwd(&self) -> io::Result<PathBuf>;
    /// Full process environment as `(key, value)` pairs.
    fn environ(&self) -> Vec<(String, String)>;
}

/// Real OS process implementation of [`Sys`].
#[derive(Clone, Copy, Debug, Default)]
pub struct OsSys;

impl Sys for OsSys {
    fn getenv(&self, key: &str) -> Option<String> {
        std::env::var(key).ok()
    }

    fn getwd(&self) -> io::Result<PathBuf> {
        if let Some(pwd) = self.getenv("PWD") {
            let pwd_path = PathBuf::from(&pwd);
            if pwd_path.is_absolute()
                && let (Ok(d), Ok(p)) = (fs::metadata("."), fs::metadata(&pwd_path))
                && p.dev() == d.dev()
                && p.ino() == d.ino()
            {
                return Ok(pwd_path);
            }
        }
        std::env::current_dir()
    }

    fn environ(&self) -> Vec<(String, String)> {
        std::env::vars().collect()
    }
}

/// Formats a filesystem error with its operation and path.
pub fn path_error(op: &str, path: &Path, e: &io::Error) -> String {
    format!("{op} {}: {e}", path.display())
}

/// Formats a filesystem error with a fixed message.
pub fn path_error_text(op: &str, path: &Path, text: &str) -> String {
    format!("{op} {}: {text}", path.display())
}

/// Metadata summary returned by [`stat`] / [`lstat`].
#[derive(Clone, Debug)]
pub struct FileInfo {
    pub is_dir: bool,
    pub is_symlink: bool,
    pub size: i64,
    pub mod_time: SystemTime,
}

impl FileInfo {
    fn of(m: &fs::Metadata) -> FileInfo {
        FileInfo {
            is_dir: m.is_dir(),
            is_symlink: m.file_type().is_symlink(),
            size: i64::try_from(m.len()).unwrap_or(i64::MAX),
            mod_time: m.modified().unwrap_or(SystemTime::UNIX_EPOCH),
        }
    }

    /// Modification time in Unix nanoseconds.
    pub fn mod_time_unix_nano(&self) -> i64 {
        match self.mod_time.duration_since(SystemTime::UNIX_EPOCH) {
            Ok(d) => i64::try_from(d.as_nanos()).unwrap_or(i64::MAX),
            Err(e) => i64::try_from(e.duration().as_nanos()).map_or(i64::MIN, |n| -n),
        }
    }
}

/// Follows symlinks (`stat`).
pub fn stat(path: &Path) -> io::Result<FileInfo> {
    fs::metadata(path).map(|m| FileInfo::of(&m))
}

/// Does not follow symlinks (`lstat`).
pub fn lstat(path: &Path) -> io::Result<FileInfo> {
    fs::symlink_metadata(path).map(|m| FileInfo::of(&m))
}

/// Reads a file completely into bytes.
pub fn read_file(path: &Path) -> io::Result<Vec<u8>> {
    fs::read(path)
}

/// Writes `data` to `path` with unix mode `perm`.
pub fn write_file(path: &Path, data: &[u8], perm: u32) -> io::Result<()> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(perm)
        .open(path)?;
    f.write_all(data)
}

/// Creates a single directory with mode `perm`.
pub fn mkdir(path: &Path, perm: u32) -> io::Result<()> {
    fs::DirBuilder::new().mode(perm).create(path)
}

/// Creates `path` and all missing ancestors with mode `perm`.
pub fn mkdir_all(path: &Path, perm: u32) -> io::Result<()> {
    if let Ok(m) = fs::metadata(path) {
        if m.is_dir() {
            return Ok(());
        }
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "not a directory",
        ));
    }
    fs::DirBuilder::new()
        .recursive(true)
        .mode(perm)
        .create(path)
}

/// Removes a file or empty directory, ignoring errors.
pub fn remove(path: &Path) {
    if fs::remove_file(path).is_err() {
        let _ = fs::remove_dir(path);
    }
}

/// Removes a file or directory tree, ignoring errors.
pub fn remove_all(path: &Path) {
    match fs::symlink_metadata(path) {
        Ok(m) if m.is_dir() => {
            let _ = fs::remove_dir_all(path);
        }
        Ok(_) => {
            let _ = fs::remove_file(path);
        }
        Err(_) => {}
    }
}

/// Sets unix permissions on `path`.
pub fn chmod(path: &Path, perm: u32) -> io::Result<()> {
    fs::set_permissions(path, fs::Permissions::from_mode(perm))
}

/// Directory entry returned by [`read_dir`].
#[derive(Clone, Debug)]
pub struct DirEntry {
    pub name: String,
    pub is_dir: bool,
    pub is_symlink: bool,
    dir: PathBuf,
}

impl DirEntry {
    /// `lstat` on this entry.
    pub fn info(&self) -> io::Result<FileInfo> {
        lstat(&self.dir.join(&self.name))
    }

    fn of_root(path: &Path, info: &FileInfo) -> DirEntry {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string_lossy().into_owned());
        let dir = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        DirEntry {
            name,
            is_dir: info.is_dir,
            is_symlink: info.is_symlink,
            dir,
        }
    }
}

/// Reads and sorts directory entries by name.
pub fn read_dir(path: &Path) -> (Vec<DirEntry>, Option<io::Error>) {
    let rd = match fs::read_dir(path) {
        Ok(rd) => rd,
        Err(e) => return (Vec::new(), Some(e)),
    };
    let mut out = Vec::new();
    let mut err = None;
    for ent in rd {
        match ent {
            Ok(ent) => {
                let ft = ent.file_type();
                let (is_dir, is_symlink) = match ft {
                    Ok(ft) => (ft.is_dir(), ft.is_symlink()),
                    Err(_) => (false, false),
                };
                out.push(DirEntry {
                    name: ent.file_name().to_string_lossy().into_owned(),
                    is_dir,
                    is_symlink,
                    dir: path.to_path_buf(),
                });
            }
            Err(e) => {
                err = Some(e);
                break;
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    (out, err)
}

/// Control flow returned by [`walk_dir`] callbacks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Walk {
    Continue,
    SkipDir,
}

/// Callback type for [`walk_dir`].
pub type WalkFn<'f> = dyn FnMut(&Path, Option<&DirEntry>, Option<&io::Error>) -> Walk + 'f;

/// Recursively walks `root` in sorted entry order.
pub fn walk_dir(root: &Path, f: &mut WalkFn<'_>) {
    match lstat(root) {
        Err(e) => {
            f(root, None, Some(&e));
        }
        Ok(info) => {
            let d = DirEntry::of_root(root, &info);
            walk(root, &d, f);
        }
    }
}

fn walk(path: &Path, d: &DirEntry, f: &mut WalkFn<'_>) -> Walk {
    let r = f(path, Some(d), None);
    if r != Walk::Continue || !d.is_dir {
        return if r == Walk::SkipDir && d.is_dir {
            Walk::Continue
        } else {
            r
        };
    }
    let (dirs, err) = read_dir(path);
    if let Some(e) = err {
        let r = f(path, Some(d), Some(&e));
        if r != Walk::Continue {
            return if r == Walk::SkipDir && d.is_dir {
                Walk::Continue
            } else {
                r
            };
        }
    }
    for d1 in &dirs {
        let path1 = join(&[path, Path::new(&d1.name)]);
        if walk(&path1, d1, f) == Walk::SkipDir {
            break;
        }
    }
    Walk::Continue
}

/// Lexical path cleaning (collapsing `.`, `..`, and redundant slashes).
pub fn clean(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    let p = raw.as_bytes();
    if p.is_empty() {
        return PathBuf::from(".");
    }
    let n = p.len();
    let rooted = p[0] == b'/';
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let mut w = 0;
    let append = |out: &mut Vec<u8>, w: &mut usize, c: u8| {
        if *w < out.len() {
            out[*w] = c;
        } else {
            out.push(c);
        }
        *w += 1;
    };
    let (mut r, mut dotdot) = (0, 0);
    if rooted {
        append(&mut out, &mut w, b'/');
        (r, dotdot) = (1, 1);
    }
    while r < n {
        if p[r] == b'/' || (p[r] == b'.' && (r + 1 == n || p[r + 1] == b'/')) {
            r += 1;
        } else if p[r] == b'.' && p[r + 1] == b'.' && (r + 2 == n || p[r + 2] == b'/') {
            r += 2;
            if w > dotdot {
                w -= 1;
                while w > dotdot && out[w] != b'/' {
                    w -= 1;
                }
            } else if !rooted {
                if w > 0 {
                    append(&mut out, &mut w, b'/');
                }
                append(&mut out, &mut w, b'.');
                append(&mut out, &mut w, b'.');
                dotdot = w;
            }
        } else {
            if (rooted && w != 1) || (!rooted && w != 0) {
                append(&mut out, &mut w, b'/');
            }
            while r < n && p[r] != b'/' {
                append(&mut out, &mut w, p[r]);
                r += 1;
            }
        }
    }
    if w == 0 {
        append(&mut out, &mut w, b'.');
    }
    out.truncate(w);
    PathBuf::from(String::from_utf8_lossy(&out).into_owned())
}

/// Joins non-empty path segments and cleans the result.
pub fn join(elems: &[&Path]) -> PathBuf {
    let mut parts = Vec::new();
    for e in elems {
        let s = e.to_string_lossy();
        if !s.is_empty() {
            parts.push(s.into_owned());
        }
    }
    if parts.is_empty() {
        return PathBuf::new();
    }
    clean(Path::new(&parts.join("/")))
}

/// Resolves `path` to an absolute cleaned path using `sys.getwd()`.
pub fn abs(sys: &dyn Sys, path: &Path) -> io::Result<PathBuf> {
    if path.is_absolute() {
        return Ok(clean(path));
    }
    let wd = sys.getwd()?;
    Ok(join(&[&wd, path]))
}

/// Computes a relative path from `basepath` to `targpath`.
pub fn rel(basepath: &Path, targpath: &Path) -> Result<PathBuf, String> {
    let base_c = clean(basepath).to_string_lossy().into_owned();
    let targ = clean(targpath).to_string_lossy().into_owned();
    if targ == base_c {
        return Ok(PathBuf::from("."));
    }
    let base_s = if base_c == "." { "" } else { base_c.as_str() };
    let fail = || {
        format!(
            "Rel: can't make {} relative to {}",
            targpath.display(),
            basepath.display()
        )
    };
    if base_s.starts_with('/') != targ.starts_with('/') {
        return Err(fail());
    }
    let (b, t) = (base_s.as_bytes(), targ.as_bytes());
    let (bl, tl) = (b.len(), t.len());
    let (mut b0, mut bi, mut t0, mut ti) = (0, 0, 0, 0);
    loop {
        while bi < bl && b[bi] != b'/' {
            bi += 1;
        }
        while ti < tl && t[ti] != b'/' {
            ti += 1;
        }
        if t[t0..ti] != b[b0..bi] {
            break;
        }
        if bi < bl {
            bi += 1;
        }
        if ti < tl {
            ti += 1;
        }
        b0 = bi;
        t0 = ti;
    }
    if &b[b0..bi] == b".." {
        return Err(fail());
    }
    if b0 != bl {
        let seps = b[b0..].iter().filter(|&&c| c == b'/').count();
        let mut out = String::from("..");
        for _ in 0..seps {
            out.push_str("/..");
        }
        if t0 != tl {
            out.push('/');
            out.push_str(&targ[t0..]);
        }
        return Ok(PathBuf::from(out));
    }
    Ok(PathBuf::from(&targ[t0..]))
}

/// Error string for invalid glob patterns.
pub const ERR_BAD_PATTERN: &str = "syntax error in pattern";

/// Matches `name` against a shell glob pattern (`*`, `?`, `[...]`).
pub fn match_pattern(pattern: &str, name: &str) -> Result<bool, &'static str> {
    let mut pattern = pattern;
    let mut name = name;
    'pattern: while !pattern.is_empty() {
        let (star, chunk, rest) = scan_chunk(pattern);
        pattern = rest;
        if star && chunk.is_empty() {
            return Ok(!name.contains('/'));
        }
        let (t, ok, err) = match_chunk(chunk, name);
        if ok && (t.is_empty() || !pattern.is_empty()) {
            name = t;
            continue;
        }
        if let Some(e) = err {
            return Err(e);
        }
        if star {
            for (i, ch) in name.char_indices() {
                if ch == '/' {
                    break;
                }
                let next = i + ch.len_utf8();
                let (t, ok, err) = match_chunk(chunk, &name[next..]);
                if ok {
                    if pattern.is_empty() && !t.is_empty() {
                        continue;
                    }
                    name = t;
                    continue 'pattern;
                }
                if let Some(e) = err {
                    return Err(e);
                }
            }
        }
        while !pattern.is_empty() {
            let (_, chunk, rest) = scan_chunk(pattern);
            pattern = rest;
            let (_, _, err) = match_chunk(chunk, "");
            if let Some(e) = err {
                return Err(e);
            }
        }
        return Ok(false);
    }
    Ok(name.is_empty())
}

fn scan_chunk(mut pattern: &str) -> (bool, &str, &str) {
    let mut star = false;
    while let Some(rest) = pattern.strip_prefix('*') {
        pattern = rest;
        star = true;
    }
    let bytes = pattern.as_bytes();
    let mut inrange = false;
    let mut i = 0;
    'scan: while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                if i + 1 < bytes.len() {
                    i += 1;
                }
            }
            b'[' => inrange = true,
            b']' => inrange = false,
            b'*' if !inrange => break 'scan,
            _ => {}
        }
        i += 1;
    }
    (star, &pattern[..i], &pattern[i..])
}

fn match_chunk<'s>(mut chunk: &str, mut s: &'s str) -> (&'s str, bool, Option<&'static str>) {
    let mut failed = false;
    while !chunk.is_empty() {
        if !failed && s.is_empty() {
            failed = true;
        }
        if let Some(rest) = chunk.strip_prefix('[') {
            let mut r = '\0';
            if !failed {
                let ch = s.chars().next().unwrap_or('\0');
                r = ch;
                s = &s[ch.len_utf8()..];
            }
            chunk = rest;
            let negated = if let Some(rest2) = chunk.strip_prefix('^') {
                chunk = rest2;
                true
            } else {
                false
            };
            let mut matched = false;
            let mut nrange = 0;
            loop {
                if let Some(rest2) = chunk.strip_prefix(']')
                    && nrange > 0
                {
                    chunk = rest2;
                    break;
                }
                let (lo, rest2) = match get_esc(chunk) {
                    Ok(v) => v,
                    Err(e) => return ("", false, Some(e)),
                };
                chunk = rest2;
                let mut hi = lo;
                if let Some(after_dash) = chunk.strip_prefix('-') {
                    match get_esc(after_dash) {
                        Ok((h, rest3)) => {
                            hi = h;
                            chunk = rest3;
                        }
                        Err(e) => return ("", false, Some(e)),
                    }
                }
                if lo <= r && r <= hi {
                    matched = true;
                }
                nrange += 1;
            }
            if matched == negated {
                failed = true;
            }
        } else if let Some(rest) = chunk.strip_prefix('?') {
            if !failed {
                let ch = s.chars().next().unwrap_or('\0');
                if ch == '/' {
                    failed = true;
                }
                s = &s[ch.len_utf8()..];
            }
            chunk = rest;
        } else if let Some(rest) = chunk.strip_prefix('\\') {
            if rest.is_empty() {
                return ("", false, Some(ERR_BAD_PATTERN));
            }
            let c = rest.chars().next().unwrap_or('\0');
            chunk = &rest[c.len_utf8()..];
            if !failed {
                let sc = s.chars().next().unwrap_or('\0');
                if c != sc {
                    failed = true;
                }
                s = &s[sc.len_utf8()..];
            }
        } else {
            let c = chunk.chars().next().unwrap_or('\0');
            chunk = &chunk[c.len_utf8()..];
            if !failed {
                let sc = s.chars().next().unwrap_or('\0');
                if c != sc {
                    failed = true;
                }
                s = &s[sc.len_utf8()..];
            }
        }
    }
    if failed {
        return ("", false, None);
    }
    (s, true, None)
}

fn get_esc(mut chunk: &str) -> Result<(char, &str), &'static str> {
    if chunk.is_empty() || chunk.starts_with('-') || chunk.starts_with(']') {
        return Err(ERR_BAD_PATTERN);
    }
    if let Some(rest) = chunk.strip_prefix('\\') {
        if rest.is_empty() {
            return Err(ERR_BAD_PATTERN);
        }
        chunk = rest;
    }
    let r = chunk.chars().next().ok_or(ERR_BAD_PATTERN)?;
    let rest = &chunk[r.len_utf8()..];
    if rest.is_empty() {
        return Err(ERR_BAD_PATTERN);
    }
    Ok((r, rest))
}

/// Resolves an executable in `$PATH` via `sys`.
pub fn look_path(sys: &dyn Sys, file: &str) -> Result<PathBuf, String> {
    let not_found = |e: &str| format!("exec: {file:?}: {e}");
    if file.contains('/') {
        let p = PathBuf::from(file);
        return match find_executable(&p) {
            Ok(()) => Ok(p),
            Err(e) => Err(not_found(&e)),
        };
    }
    let path = sys.getenv("PATH").unwrap_or_default();
    if !path.is_empty() {
        for dir in path.split(':') {
            let d = if dir.is_empty() { "." } else { dir };
            let p = join(&[Path::new(d), Path::new(file)]);
            if find_executable(&p).is_ok() {
                if !p.is_absolute() {
                    return Err(not_found(
                        "cannot run executable found relative to current directory",
                    ));
                }
                return Ok(p);
            }
        }
    }
    Err(not_found("executable file not found in $PATH"))
}

fn find_executable(file: &Path) -> Result<(), String> {
    use rustix::fs::{Access, AtFlags, CWD, accessat};
    let m = fs::metadata(file).map_err(|e| e.to_string())?;
    if m.is_dir() {
        return Err("is a directory".to_owned());
    }
    match accessat(CWD, file, Access::EXEC_OK, AtFlags::EACCESS) {
        Ok(()) => Ok(()),
        Err(e) if e != rustix::io::Errno::NOSYS && e != rustix::io::Errno::PERM => {
            Err(io::Error::from(e).to_string())
        }
        Err(_) if m.permissions().mode() & 0o111 != 0 => Ok(()),
        Err(_) => Err("permission denied".to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_patterns() {
        let cases: &[(&str, &str, Result<bool, &str>)] = &[
            ("abc", "abc", Ok(true)),
            ("*", "abc", Ok(true)),
            ("*c", "abc", Ok(true)),
            ("a*", "ab/c", Ok(false)),
            ("a*/b", "abc/b", Ok(true)),
            ("a*/b", "a/c/b", Ok(false)),
            ("ab[b-d]", "abc", Ok(true)),
            ("ab[^b-d]", "abc", Ok(false)),
            ("a\\*b", "a*b", Ok(true)),
            ("a?b", "a☺b", Ok(true)),
            ("[a-ζ]*", "α", Ok(true)),
            ("[]a]", "]", Err(ERR_BAD_PATTERN)),
            ("\\", "a", Err(ERR_BAD_PATTERN)),
            ("[", "a", Err(ERR_BAD_PATTERN)),
        ];
        for (p, s, want) in cases {
            assert_eq!(match_pattern(p, s), *want, "match({p:?}, {s:?})");
        }
    }

    #[test]
    fn rel_and_join() {
        assert_eq!(
            rel(Path::new("/a/b"), Path::new("/a/b/c")).as_deref(),
            Ok(Path::new("c"))
        );
        assert_eq!(
            rel(Path::new("/a/b"), Path::new("/a/x")).as_deref(),
            Ok(Path::new("../x"))
        );
        assert!(rel(Path::new("a"), Path::new("/a")).is_err());
        assert_eq!(
            join(&[Path::new("a"), Path::new(""), Path::new("../b")]),
            PathBuf::from("b")
        );
    }
}
