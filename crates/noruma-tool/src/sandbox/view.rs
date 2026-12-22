//! The view of the file system a sandboxed session has: which paths are hidden, readable, or
//! writable. One [`PathView`] drives the OS backends and the file tools that run in the host
//! process, so a file hidden from `Bash` is hidden from `Read`, `Grep` or an edit tool too.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io;
use std::path::{Component, Path, PathBuf};

use rustix::fs::{CWD, Mode, OFlags};
use serde::{Deserialize, Serialize};

use super::{SandboxConfig, SandboxMode, expand_tilde_path, temp_dir};
use crate::sys::{self, FileInfo, Sys};
use crate::tool::ToolContext;

/// Symlinks followed in one path before it counts as a loop (the kernel's own limit).
const MAX_LINKS: usize = 40;

/// What a session may do with a path. Ordered: `Hidden < Read < Write`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PathAccess {
    /// Neither the content nor the existence is visible.
    Hidden,
    /// Readable and listable.
    Read,
    /// Readable and writable.
    Write,
}

/// Access to `path` and everything below it, unless a rule for a deeper path says otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PathRule {
    /// Absolute path, or one starting with `~/`. It need not exist yet.
    pub path: PathBuf,
    pub access: PathAccess,
}

impl PathRule {
    /// Hides `path`.
    #[must_use]
    pub fn hidden(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            access: PathAccess::Hidden,
        }
    }

    /// Shows `path` for reading only.
    #[must_use]
    pub fn read(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            access: PathAccess::Read,
        }
    }

    /// Shows `path` for reading and writing.
    #[must_use]
    pub fn write(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            access: PathAccess::Write,
        }
    }
}

/// A [`SandboxConfig`] resolved against the disk: every rule on its real path.
///
/// The deepest rule at or above a path decides; what no rule covers is readable. The session's
/// working directory, `writable_paths` and temp directories are writable unless they lie in a
/// hidden place: only [`SandboxConfig::path_rules`] show something below a hidden path.
#[derive(Clone, Debug)]
pub struct PathView {
    /// Real paths, parents before children.
    rules: Vec<(PathBuf, PathAccess)>,
    cwd: PathBuf,
}

impl PathView {
    /// Resolves `cfg` for a session working in `working_dir` (default: the process's directory).
    ///
    /// # Errors
    /// When a rule's path cannot be resolved: a view that cannot be known hides nothing reliably,
    /// so the caller must refuse to go on.
    pub(crate) fn new(
        sys: &dyn Sys,
        cfg: &SandboxConfig,
        working_dir: Option<&Path>,
    ) -> io::Result<Self> {
        let cwd = match working_dir.filter(|d| !d.as_os_str().is_empty()) {
            Some(d) => sys::abs(sys, d)?,
            None => sys.getwd()?,
        };
        let real = |p: &Path| -> io::Result<PathBuf> {
            real_path(&expand_tilde_path(sys, p), &cwd, |_| true)
        };
        let mut rules: Vec<(PathBuf, PathAccess)> = Vec::new();
        for p in &cfg.deny_read_paths {
            rules.push((real(p)?, PathAccess::Hidden));
        }
        for r in &cfg.path_rules {
            let access = match r.access {
                PathAccess::Write if cfg.mode == SandboxMode::ReadOnly => PathAccess::Read,
                a => a,
            };
            rules.push((real(&r.path)?, access));
        }
        let mut writable = vec![PathBuf::from("/tmp"), temp_dir(sys)];
        if cfg.mode == SandboxMode::WorkspaceWrite {
            writable.push(cwd.clone());
            writable.extend(cfg.writable_paths.iter().cloned());
        }
        // The strictest of several rules for one path comes first and is the one kept.
        let tidy = |rules: &mut Vec<(PathBuf, PathAccess)>| {
            rules.sort_by(|a, b| {
                let depth = |r: &(PathBuf, PathAccess)| r.0.components().count();
                depth(a).cmp(&depth(b)).then_with(|| a.cmp(b))
            });
            rules.dedup_by(|later, kept| later.0 == kept.0);
        };
        tidy(&mut rules);
        let explicit = Self {
            rules,
            cwd: cwd.clone(),
        };
        let mut rules = explicit.rules.clone();
        for p in writable {
            let p = real(&p)?;
            if explicit.access(&p) != PathAccess::Hidden
                && !explicit.rules.iter().any(|(at, _)| *at == p)
            {
                rules.push((p, PathAccess::Write));
            }
        }
        tidy(&mut rules);
        Ok(Self { rules, cwd })
    }

    /// The rules in force, parents before children.
    #[must_use]
    pub fn rules(&self) -> &[(PathBuf, PathAccess)] {
        &self.rules
    }

    /// Access to a real path (one [`PathView::resolve`] returned).
    #[must_use]
    pub fn access(&self, real: &Path) -> PathAccess {
        self.rules
            .iter()
            .rev()
            .find(|(at, _)| real.starts_with(at))
            .map_or(PathAccess::Read, |(_, access)| *access)
    }

    /// The path whose rule decides about a real path.
    pub(crate) fn rule_of(&self, real: &Path) -> Option<&Path> {
        let mut rules = self.rules.iter().rev();
        let rule = rules.find(|(at, _)| real.starts_with(at));
        rule.map(|(at, _)| at.as_path())
    }

    /// The real path behind `path`: `.` and `..` gone, every symlink followed, relative to the
    /// session's working directory. Parts that do not exist stay as they are; nothing below a
    /// hidden path is looked at.
    ///
    /// # Errors
    /// On a loop of symlinks, on `..` after a missing directory, or when a part cannot be examined.
    pub fn resolve(&self, path: &Path) -> io::Result<PathBuf> {
        real_path(path, &self.cwd, |at| self.access(at) != PathAccess::Hidden)
    }

    /// The real path behind `path` when the session has at least `want` on it.
    ///
    /// # Errors
    /// `PermissionDenied` without the access, whether or not the path exists.
    pub fn check(&self, path: &Path, want: PathAccess) -> io::Result<PathBuf> {
        let real = self.resolve(path)?;
        self.allow(&real, want)?;
        Ok(real)
    }

    /// Opens a file for reading when the session may read it. A symlink put in its way after the
    /// check is not followed, and a named pipe or a device is refused instead of waited for, so a
    /// tool of the host can use this on paths an agent names.
    ///
    /// # Errors
    /// Those of [`PathView::check`] and of opening the file.
    pub fn open(&self, path: &Path) -> io::Result<File> {
        open_real(
            &self.check(path, PathAccess::Read)?,
            OFlags::RDONLY,
            Mode::empty(),
        )
    }

    /// The real path of a directory the host chose. Links on the way are the host's, unless they lie
    /// where the session writes.
    fn host_dir(&self, dir: &Path) -> io::Result<PathBuf> {
        let mut real = PathBuf::new();
        for part in sys::clean(&self.cwd.join(dir)).components() {
            let next = real.join(part);
            let linked = fs::symlink_metadata(&next).is_ok_and(|m| m.is_symlink());
            if linked && self.access(&real) == PathAccess::Write {
                return Err(denied("a link of the session's own"));
            }
            real = if linked {
                fs::canonicalize(&next)?
            } else {
                next
            };
        }
        Ok(real)
    }

    fn allow(&self, real: &Path, want: PathAccess) -> io::Result<()> {
        let have = self.access(real);
        // `/proc` is the shell's own in the sandbox; here it would show this process, its
        // environment included.
        if have == PathAccess::Hidden || real.starts_with("/proc") {
            return Err(denied("not visible in this session's sandbox"));
        }
        if have < want {
            return Err(denied("read-only in this session's sandbox"));
        }
        Ok(())
    }

    /// Whether a real directory may be listed: it is visible, or something below it is, in which
    /// case only the way there shows ([`PathView::shows`]).
    fn lists(&self, real: &Path) -> bool {
        self.shows(real) && !real.starts_with("/proc")
    }

    /// Whether the name of a real path may appear in a listing.
    pub(crate) fn shows(&self, real: &Path) -> bool {
        self.access(real) != PathAccess::Hidden
            || self
                .rules
                .iter()
                .any(|(at, access)| *access != PathAccess::Hidden && at.starts_with(real))
    }

    /// Writable directories around a rule's path that have no rule of their own, nearest first.
    /// Whoever renames one takes the path out of its rule, so a sandbox holds them in place.
    pub(crate) fn around<'a>(&'a self, path: &'a Path) -> impl Iterator<Item = &'a Path> {
        path.ancestors().skip(1).filter(|up| {
            self.access(up) == PathAccess::Write && !self.rules.iter().any(|(at, _)| at == up)
        })
    }

    /// Whether everything below a real path has the access of the path itself.
    pub(crate) fn uniform_below(&self, real: &Path) -> bool {
        !self
            .rules
            .iter()
            .any(|(at, _)| at != real && at.starts_with(real))
    }
}

fn denied(why: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, why)
}

/// `path` with every symlink followed, whether or not its last parts exist. `peek` tells whether
/// a path may be examined; one that may not counts as a plain name.
fn real_path(path: &Path, cwd: &Path, peek: impl Fn(&Path) -> bool) -> io::Result<PathBuf> {
    fn queue(todo: &mut VecDeque<OsString>, path: &Path) {
        for c in path.components().rev() {
            match c {
                Component::Normal(n) => todo.push_front(n.to_owned()),
                Component::ParentDir => todo.push_front("..".into()),
                Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
            }
        }
    }
    let mut todo = VecDeque::new();
    queue(&mut todo, path);
    if !path.is_absolute() {
        queue(&mut todo, cwd);
    }
    let mut out = PathBuf::from("/");
    let (mut links, mut missing) = (0, false);
    while let Some(name) = todo.pop_front() {
        if name == ".." {
            if missing {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "`..` after a directory that does not exist",
                ));
            }
            out.pop();
            continue;
        }
        out.push(&name);
        if missing || !peek(&out) {
            continue;
        }
        match fs::symlink_metadata(&out) {
            Ok(m) if m.is_symlink() => {
                links += 1;
                if links > MAX_LINKS {
                    return Err(io::Error::other("too many levels of symbolic links"));
                }
                let target = fs::read_link(&out)?;
                out.pop();
                if target.is_absolute() {
                    out = PathBuf::from("/");
                }
                queue(&mut todo, &target);
            }
            Ok(_) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) =>
            {
                missing = true;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

/// Mode of a file an edit tool creates.
const SHARED: Mode = Mode::RUSR
    .union(Mode::WUSR)
    .union(Mode::RGRP)
    .union(Mode::ROTH);
/// Mode of a file the host keeps for itself.
const OWN: Mode = Mode::RUSR.union(Mode::WUSR);

/// Opens the plain file at a real path; `mode` is that of a file it creates. A symlink anywhere in
/// the path is refused: one put there after the check would lead out of the view.
fn open_real(real: &Path, flags: OFlags, mode: Mode) -> io::Result<File> {
    // Without `NONBLOCK` a named pipe holds the caller until somebody opens its other end.
    let flags = flags | OFlags::CLOEXEC | OFlags::NONBLOCK;
    #[cfg(target_os = "linux")]
    let fd = rustix::fs::openat2(
        CWD,
        real,
        flags,
        mode,
        rustix::fs::ResolveFlags::NO_SYMLINKS,
    )?;
    #[cfg(not(target_os = "linux"))]
    let fd = {
        // `O_NOFOLLOW_ANY` of macOS; `O_NOFOLLOW` covers the last part elsewhere.
        const NOFOLLOW_ANY: u32 = if cfg!(target_os = "macos") {
            0x2000_0000
        } else {
            0
        };
        let flags = flags | OFlags::NOFOLLOW | OFlags::from_bits_retain(NOFOLLOW_ANY);
        rustix::fs::openat(CWD, real, flags, mode)?
    };
    let file = File::from(fd);
    let kind = file.metadata()?.file_type();
    if kind.is_dir() {
        return Err(io::ErrorKind::IsADirectory.into());
    }
    if !kind.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "not a plain file",
        ));
    }
    Ok(file)
}

/// The file access of one tool call: plain without a sandbox, held to the session's
/// [`PathView`] with one, refused altogether when the view cannot be resolved.
#[derive(Clone, Debug, Default)]
pub(crate) enum FileAccess {
    #[default]
    Plain,
    View(PathView),
    Broken(String),
}

impl FileAccess {
    pub(crate) fn of(tc: Option<&ToolContext>) -> Self {
        let Some((tc, cfg)) = tc.and_then(|tc| Some((tc, tc.sandbox.as_ref()?))) else {
            return Self::Plain;
        };
        if !cfg.is_enabled() {
            return Self::Plain;
        }
        match PathView::new(&sys::OsSys, cfg, tc.working_dir.as_deref()) {
            Ok(view) => Self::View(view),
            Err(e) => Self::Broken(format!("the sandbox's view cannot be resolved: {e}")),
        }
    }

    pub(crate) const fn view(&self) -> Option<&PathView> {
        match self {
            Self::View(v) => Some(v),
            Self::Plain | Self::Broken(_) => None,
        }
    }

    /// The path to use for `path`: itself without a view, else the real one behind it.
    pub(crate) fn check(&self, path: &Path, want: PathAccess) -> io::Result<PathBuf> {
        match self {
            Self::Plain => Ok(path.to_path_buf()),
            Self::View(v) => v.check(path, want),
            Self::Broken(why) => Err(io::Error::new(io::ErrorKind::PermissionDenied, why.clone())),
        }
    }

    /// `path` as an entry of its directory: symlinks above it are followed, itself is not.
    /// Removing or replacing an entry acts on this path.
    fn check_entry(&self, path: &Path, want: PathAccess) -> io::Result<PathBuf> {
        let (Some(dir), Some(name)) = (path.parent(), path.file_name()) else {
            return self.check(path, want);
        };
        let dir = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        match self {
            Self::View(v) => {
                let entry = v.resolve(dir)?.join(name);
                v.allow(&entry, want)?;
                Ok(entry)
            }
            Self::Plain | Self::Broken(_) => self.check(path, want),
        }
    }

    /// The directory to list for `path`; its entries still have to pass [`PathView::shows`].
    pub(crate) fn check_dir(&self, path: &Path) -> io::Result<PathBuf> {
        if let Self::View(v) = self {
            let real = v.resolve(path)?;
            if v.lists(&real) {
                return Ok(real);
            }
        }
        self.check(path, PathAccess::Read)
    }

    /// Follows symlinks; an invisible path does not exist.
    pub(crate) fn stat(&self, path: &Path) -> io::Result<FileInfo> {
        let info = sys::stat(&self.check_dir(path)?)?;
        if !info.is_dir {
            self.check(path, PathAccess::Read)?;
        }
        Ok(info)
    }

    pub(crate) fn exists(&self, path: &Path) -> bool {
        self.stat(path).is_ok()
    }

    pub(crate) fn is_file(&self, path: &Path) -> bool {
        self.stat(path).is_ok_and(|i| !i.is_dir) && path.is_file()
    }

    pub(crate) fn is_dir(&self, path: &Path) -> bool {
        self.stat(path).is_ok_and(|i| i.is_dir)
    }

    /// Metadata of the entry itself, symlink or not.
    pub(crate) fn symlink_metadata(&self, path: &Path) -> io::Result<fs::Metadata> {
        fs::symlink_metadata(self.check_entry(path, PathAccess::Read)?)
    }

    pub(crate) fn read_dir(&self, path: &Path) -> io::Result<Vec<sys::DirEntry>> {
        let real = self.check_dir(path)?;
        let mut entries = sys::read_dir(&real)?;
        if let Some(v) = self.view() {
            entries.retain(|e| v.shows(&real.join(&e.name)));
        }
        Ok(entries)
    }

    pub(crate) fn open(&self, path: &Path) -> io::Result<File> {
        match self {
            Self::View(v) => v.open(path),
            Self::Plain | Self::Broken(_) => File::open(self.check(path, PathAccess::Read)?),
        }
    }

    pub(crate) fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        let mut file = self.open(path)?;
        let size = file.metadata().map_or(0, |m| m.len());
        let mut out = Vec::with_capacity(usize::try_from(size).unwrap_or(0));
        io::Read::read_to_end(&mut file, &mut out)?;
        Ok(out)
    }

    /// Creates (mode 644) or truncates `path`.
    pub(crate) fn write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        let real = self.check(path, PathAccess::Write)?;
        match self {
            Self::View(_) => {
                let flags = OFlags::WRONLY | OFlags::CREATE | OFlags::TRUNC;
                io::Write::write_all(&mut open_real(&real, flags, SHARED)?, data)
            }
            _ => sys::write_file(&real, data, 0o644),
        }
    }

    /// Saves a file of the host's own (mode 600) as `dir/name`, creating `dir`, and returns its
    /// path. The host chose `dir`, so the session's rules do not apply to it, but the session may
    /// be able to write there: a link it can have made is refused, and so is a name that is taken.
    pub(crate) fn save_new(&self, dir: &Path, name: &str, data: &[u8]) -> io::Result<PathBuf> {
        if Path::new(name).file_name() != Some(name.as_ref()) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a name"));
        }
        let dir = match self {
            Self::Plain => {
                sys::mkdir_all(dir, 0o700)?;
                fs::canonicalize(dir)?
            }
            Self::View(view) => {
                let dir = view.host_dir(dir)?;
                sys::mkdir_all(&dir, 0o700)?;
                dir
            }
            Self::Broken(why) => return Err(io::Error::other(why.clone())),
        };
        let path = dir.join(name);
        let flags = OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL;
        io::Write::write_all(&mut open_real(&path, flags, OWN)?, data)?;
        Ok(path)
    }

    /// The text of a plain file the session sees under this very name: a link is none.
    pub(crate) fn read_unlinked(&self, path: &Path) -> Option<String> {
        if !self.symlink_metadata(path).ok()?.is_file() {
            return None;
        }
        let text = self.read(path).ok()?;
        Some(String::from_utf8_lossy(&text).into_owned())
    }

    pub(crate) fn create_dir(&self, path: &Path) -> io::Result<()> {
        fs::create_dir(self.check(path, PathAccess::Write)?)
    }

    pub(crate) fn mkdir_all(&self, path: &Path) -> io::Result<()> {
        if self.is_dir(path) {
            return Ok(());
        }
        sys::mkdir_all(&self.check(path, PathAccess::Write)?, 0o755)
    }

    pub(crate) fn remove_file(&self, path: &Path) -> io::Result<()> {
        fs::remove_file(self.check_entry(path, PathAccess::Write)?)
    }

    pub(crate) fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        fs::rename(
            self.check_entry(from, PathAccess::Write)?,
            self.check_entry(to, PathAccess::Write)?,
        )
    }

    pub(crate) fn remove_dir(&self, path: &Path) -> io::Result<()> {
        fs::remove_dir(self.check_entry(path, PathAccess::Write)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::test_support::TestDir;
    use crate::sys::OsSys;

    fn view(d: &TestDir, cfg: &SandboxConfig) -> PathView {
        PathView::new(&OsSys, cfg, Some(&d.path("work"))).expect("view")
    }

    /// `data` hidden, `data/lab` shown, `data/lab/out` writable, `data/lab/secret` hidden again.
    fn cfg(d: &TestDir) -> SandboxConfig {
        SandboxConfig {
            deny_read_paths: vec![d.path("data")],
            path_rules: vec![
                PathRule::write(d.path("data/lab/out")),
                PathRule::hidden(d.path("data/lab/secret")),
                PathRule::read(d.path("data/lab")),
                PathRule::read(d.path("work/fixed")),
            ],
            ..SandboxConfig::workspace_write()
        }
    }

    fn tree() -> TestDir {
        let d = TestDir::new("view");
        for f in [
            "data/exam.txt",
            "data/lab/a.txt",
            "data/lab/out/b.txt",
            "data/lab/secret/c.txt",
            "work/fixed/d.txt",
            "outside.txt",
        ] {
            d.write(f, "x");
        }
        d
    }

    #[test]
    fn the_deepest_rule_decides() {
        let d = tree();
        let v = view(&d, &cfg(&d));
        // The fixture may itself live under a writable temp directory.
        let around = v.access(&v.resolve(&d.path("outside.txt")).expect("resolve"));
        for (path, want) in [
            ("data", PathAccess::Hidden),
            ("data/exam.txt", PathAccess::Hidden),
            ("data/made-later/x", PathAccess::Hidden),
            ("data/lab/a.txt", PathAccess::Read),
            ("data/lab/out/new/b.txt", PathAccess::Write),
            ("data/lab/secret/c.txt", PathAccess::Hidden),
            ("work/new.txt", PathAccess::Write),
            ("work/fixed/d.txt", PathAccess::Read),
            ("outside.txt", around),
        ] {
            let real = v.resolve(&d.path(path)).expect("resolve");
            assert_eq!(v.access(&real), want, "{path}");
        }
        assert!(v.shows(&v.resolve(&d.path("data")).expect("resolve")));
        assert!(!v.shows(&v.resolve(&d.path("data/exam.txt")).expect("resolve")));
    }

    #[test]
    fn a_writable_root_in_a_hidden_place_stays_hidden_without_a_rule() {
        let d = tree();
        let mut c = SandboxConfig {
            deny_read_paths: vec![d.path("work")],
            writable_paths: vec![d.path("work/fixed")],
            ..SandboxConfig::workspace_write()
        };
        assert!(
            view(&d, &c)
                .check(Path::new("fixed/d.txt"), PathAccess::Read)
                .is_err()
        );
        c.path_rules = vec![PathRule::write(d.path("work"))];
        let v = view(&d, &c);
        assert!(
            v.check(Path::new("fixed/d.txt"), PathAccess::Read).is_err(),
            "of two rules for one path the strict one counts"
        );
    }

    #[test]
    fn read_only_mode_turns_write_rules_into_read() {
        let d = tree();
        let v = view(
            &d,
            &SandboxConfig {
                path_rules: vec![PathRule::write(d.path("data/lab/out"))],
                ..SandboxConfig::read_only()
            },
        );
        let b = d.path("data/lab/out/b.txt");
        assert!(v.check(&b, PathAccess::Read).is_ok());
        assert!(v.check(&b, PathAccess::Write).is_err());
    }

    #[test]
    fn links_are_followed_to_the_end_even_when_dangling() {
        use std::os::unix::fs::symlink;
        let d = tree();
        let v = view(&d, &cfg(&d));
        symlink(d.path("data"), d.path("work/abs")).expect("link");
        symlink("../data/new.txt", d.path("work/dangling")).expect("link");
        symlink("loop", d.path("work/loop")).expect("link");
        for path in [
            "abs/exam.txt",
            "dangling",
            "../data/exam.txt",
            "abs/lab/secret/c.txt",
        ] {
            for want in [PathAccess::Read, PathAccess::Write] {
                let e = v.check(Path::new(path), want).expect_err(path);
                assert_eq!(e.kind(), io::ErrorKind::PermissionDenied, "{path}");
            }
        }
        assert!(
            v.check(Path::new("abs/lab/a.txt"), PathAccess::Read)
                .is_ok()
        );
        assert!(v.check(Path::new("loop"), PathAccess::Read).is_err());
        assert!(
            v.check(Path::new("gone/../../data/exam.txt"), PathAccess::Read)
                .is_err()
        );
        let missing = v.check(&d.path("data/no-such"), PathAccess::Read);
        let there = v.check(&d.path("data/exam.txt"), PathAccess::Read);
        assert_eq!(
            missing.expect_err("hidden").to_string(),
            there.expect_err("hidden").to_string(),
            "the refusal does not tell whether the file exists"
        );
    }

    #[test]
    fn a_link_put_in_place_after_the_check_is_not_followed() {
        use std::os::unix::fs::symlink;
        let d = tree();
        d.write("work/dir/exam.txt", "mine");
        let v = view(&d, &cfg(&d));
        let real = v
            .check(Path::new("dir/exam.txt"), PathAccess::Read)
            .expect("visible");
        fs::rename(d.path("work/dir"), d.path("work/old")).expect("rename");
        symlink(d.path("data"), d.path("work/dir")).expect("link");
        assert!(open_real(&real, OFlags::RDONLY, Mode::empty()).is_err());
        assert!(
            fs::read(&real).is_ok(),
            "a plain open would have followed it"
        );
    }

    #[test]
    fn this_process_is_not_visible_through_proc() {
        let d = tree();
        let v = view(&d, &SandboxConfig::workspace_write());
        for p in ["/proc/self/environ", "/proc/self/cwd/../../x"] {
            let r = v.check(Path::new(p), PathAccess::Read);
            assert!(r.is_err() || !r.expect("ok").starts_with("/proc"), "{p}");
        }
        assert!(
            v.check(Path::new("/proc/self/environ"), PathAccess::Read)
                .is_err()
        );
    }
}
