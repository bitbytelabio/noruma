//! Multi-source rule discovery with OMP-compatible provider precedence and pre-dedup
//! `enabled: false` filtering.

use std::fs;
use std::path::{Path, PathBuf};

use rustc_hash::FxHashSet;

use crate::error::{Result, TtsrError};
use crate::parse::parse_detailed;
use crate::rule::{Rule, RuleProviderKind, SourceMeta};

/// Toggles which rule discovery providers are scanned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscoverySources {
    pub native: bool,
    pub omp: bool,
    pub agents: bool,
    pub cursor: bool,
    pub windsurf: bool,
    pub cline: bool,
    pub github: bool,
}

impl Default for DiscoverySources {
    fn default() -> DiscoverySources {
        DiscoverySources::all()
    }
}

impl DiscoverySources {
    /// Enables every supported rule provider (`.noruma`, `.omp`, `.agent(s)`, `.cursor`,
    /// `.windsurf`, `.clinerules`, `.github/instructions`).
    pub const fn all() -> DiscoverySources {
        DiscoverySources {
            native: true,
            omp: true,
            agents: true,
            cursor: true,
            windsurf: true,
            cline: true,
            github: true,
        }
    }

    /// Scans only `.noruma` and `.omp` rule locations.
    pub const fn native_only() -> DiscoverySources {
        DiscoverySources {
            native: true,
            omp: true,
            agents: false,
            cursor: false,
            windsurf: false,
            cline: false,
            github: false,
        }
    }
}

/// Configuration for [`discover`].
#[derive(Clone, Debug, Default)]
pub struct DiscoveryOptions {
    /// Project working directory (falls back to current directory if empty).
    pub cwd: PathBuf,
    /// User-level `noruma` home directory (defaults to `noruma_llm::noruma_home()`).
    pub user_dir: Option<PathBuf>,
    /// Optional explicit `$HOME` override (defaults to `dirs::home_dir()`; useful for hermetic tests).
    pub home_dir: Option<PathBuf>,
    /// Enabled discovery providers (defaults to all).
    pub sources: DiscoverySources,
    /// Additional rule directories scanned at native precedence.
    pub extra_dirs: Vec<PathBuf>,
}

/// Result of multi-source rule discovery.
#[derive(Clone, Debug, Default)]
pub struct DiscoveryResult {
    pub rules: Vec<Rule>,
    pub warnings: Vec<String>,
}

/// Loads all `*.md` and `*.mdc` rules directly from `dir` (sorted by filename).
///
/// Unlike [`discover`], explicit directory loading preserves rules with `enabled: false` so callers
/// can inspect them directly.
pub fn load_dir(dir: &Path) -> Result<Vec<Rule>> {
    let entries = sorted_entries(dir).map_err(|source| TtsrError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    let mut out = Vec::new();
    for (name, is_dir, path) in entries {
        if is_dir || !is_rule_ext(&name, &["md", "mdc"]) {
            continue;
        }
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        let stem = strip_rule_ext(&name);
        let parsed = parse_detailed(
            &text,
            stem,
            path.clone(),
            SourceMeta {
                provider: RuleProviderKind::Native,
                scope: "explicit".into(),
                path,
            },
        );
        out.push(parsed.rule);
    }
    Ok(out)
}

/// Discovers rules across all enabled providers in strict precedence order:
/// `native` (.noruma / .omp) > `agents` > `cursor` > `windsurf` > `cline` > `github`.
///
/// Files with `enabled: false` are excluded **before** name-based deduplication so a disabled
/// project rule never shadows a lower-priority enabled rule.
pub fn discover(opts: &DiscoveryOptions) -> DiscoveryResult {
    let cwd = if opts.cwd.as_os_str().is_empty() {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    } else {
        opts.cwd.clone()
    };
    let repo_root = find_repo_root(&cwd);
    let home = opts.home_dir.clone().or_else(dirs::home_dir);
    let user_dir = opts
        .user_dir
        .clone()
        .or_else(|| Some(noruma_llm::noruma_home()));

    let mut acc = Accumulator::default();

    // 1. Native (100): project rules -> extra dirs -> user rules -> user sticky -> project sticky.
    if opts.sources.native {
        acc.scan_dir(
            &cwd.join(".noruma").join("rules"),
            &["md", "mdc"],
            RuleProviderKind::Native,
            "project",
            false,
        );
    }
    if opts.sources.omp {
        acc.scan_dir(
            &cwd.join(".omp").join("rules"),
            &["md", "mdc"],
            RuleProviderKind::Native,
            "project",
            false,
        );
    }
    for dir in &opts.extra_dirs {
        acc.scan_dir(
            dir,
            &["md", "mdc"],
            RuleProviderKind::Native,
            "explicit",
            false,
        );
    }
    if opts.sources.native
        && let Some(ud) = &user_dir
    {
        acc.scan_dir(
            &ud.join("rules"),
            &["md", "mdc"],
            RuleProviderKind::Native,
            "user",
            false,
        );
    }
    if opts.sources.omp
        && let Some(h) = &home
    {
        acc.scan_dir(
            &h.join(".omp").join("agent").join("rules"),
            &["md", "mdc"],
            RuleProviderKind::Native,
            "user",
            false,
        );
    }
    // User sticky RULES.md (shadowed if a regular rule named `RULES` already registered).
    if opts.sources.native
        && let Some(ud) = &user_dir
    {
        acc.scan_sticky(&ud.join("RULES.md"), "RULES", "user");
    }
    if opts.sources.omp
        && let Some(h) = &home
    {
        acc.scan_sticky(
            &h.join(".omp").join("agent").join("RULES.md"),
            "RULES",
            "user",
        );
    }
    // Project sticky nearest `.noruma/RULES.md` or `.omp/RULES.md` walking up to repo root.
    if opts.sources.native || opts.sources.omp {
        for ancestor in ancestors_up_to(&cwd, &repo_root) {
            if opts.sources.native {
                let p = ancestor.join(".noruma").join("RULES.md");
                if p.is_file() {
                    acc.scan_sticky(&p, "RULES@project", "project");
                    break;
                }
            }
            if opts.sources.omp {
                let p = ancestor.join(".omp").join("RULES.md");
                if p.is_file() {
                    acc.scan_sticky(&p, "RULES@project", "project");
                    break;
                }
            }
        }
    }

    // 2. Agents (70): ancestor `.agent/rules` & `.agents/rules` + user `~/.agent(s)/rules`.
    if opts.sources.agents {
        for ancestor in ancestors_up_to(&cwd, &repo_root) {
            acc.scan_dir(
                &ancestor.join(".agent").join("rules"),
                &["md", "mdc"],
                RuleProviderKind::Agents,
                "project",
                false,
            );
            acc.scan_dir(
                &ancestor.join(".agents").join("rules"),
                &["md", "mdc"],
                RuleProviderKind::Agents,
                "project",
                false,
            );
        }
        if let Some(h) = &home {
            acc.scan_dir(
                &h.join(".agent").join("rules"),
                &["md", "mdc"],
                RuleProviderKind::Agents,
                "user",
                false,
            );
            acc.scan_dir(
                &h.join(".agents").join("rules"),
                &["md", "mdc"],
                RuleProviderKind::Agents,
                "user",
                false,
            );
        }
    }

    // 3. Cursor (51): `<cwd>/.cursor/rules` and `~/.cursor/rules` (strict alwaysApply === true).
    if opts.sources.cursor {
        acc.scan_dir(
            &cwd.join(".cursor").join("rules"),
            &["mdc", "md"],
            RuleProviderKind::Cursor,
            "project",
            true,
        );
        if let Some(h) = &home {
            acc.scan_dir(
                &h.join(".cursor").join("rules"),
                &["mdc", "md"],
                RuleProviderKind::Cursor,
                "user",
                true,
            );
        }
    }

    // 4. Windsurf (50): `<cwd>/.windsurf/rules/*.md` and `~/.codeium/windsurf/memories/global_rules.md`.
    if opts.sources.windsurf {
        acc.scan_dir(
            &cwd.join(".windsurf").join("rules"),
            &["md"],
            RuleProviderKind::Windsurf,
            "project",
            false,
        );
        if let Some(h) = &home {
            let p = h
                .join(".codeium")
                .join("windsurf")
                .join("memories")
                .join("global_rules.md");
            if p.is_file() {
                acc.scan_file(
                    &p,
                    "global_rules",
                    RuleProviderKind::Windsurf,
                    "user",
                    false,
                );
            }
        }
    }

    // 5. Cline (40): nearest `.clinerules` walking up to repo root (directory or single file).
    if opts.sources.cline {
        for ancestor in ancestors_up_to(&cwd, &repo_root) {
            let p = ancestor.join(".clinerules");
            if p.is_dir() {
                acc.scan_dir(&p, &["md"], RuleProviderKind::Cline, "project", false);
                break;
            } else if p.is_file() {
                acc.scan_file(&p, "clinerules", RuleProviderKind::Cline, "project", false);
                break;
            }
        }
    }

    // 6. GitHub Copilot instructions (30): recursive `*.instructions.md`.
    if opts.sources.github {
        acc.scan_github_dir(&cwd.join(".github").join("instructions"), "project");
        if opts.home_dir.is_none()
            && let Ok(extra) = std::env::var("COPILOT_CUSTOM_INSTRUCTIONS_DIRS")
        {
            for dir in std::env::split_paths(&extra) {
                if !dir.as_os_str().is_empty() {
                    acc.scan_github_dir(&dir, "user");
                }
            }
        }
    }

    DiscoveryResult {
        rules: acc.rules,
        warnings: acc.warnings,
    }
}

#[derive(Default)]
struct Accumulator {
    seen: FxHashSet<String>,
    rules: Vec<Rule>,
    warnings: Vec<String>,
}

impl Accumulator {
    fn push(&mut self, rule: Rule) {
        if rule.enabled == Some(false) {
            return;
        }
        if rule.name.is_empty() || !self.seen.insert(rule.name.clone()) {
            return;
        }
        self.rules.push(rule);
    }

    fn scan_dir(
        &mut self,
        dir: &Path,
        exts: &[&str],
        provider: RuleProviderKind,
        scope: &str,
        strict_always_apply: bool,
    ) {
        let Ok(entries) = sorted_entries(dir) else {
            return;
        };
        for (name, is_dir, path) in entries {
            if is_dir || !is_rule_ext(&name, exts) {
                continue;
            }
            let stem = strip_rule_ext(&name);
            self.scan_file(&path, stem, provider, scope, strict_always_apply);
        }
    }

    fn scan_file(
        &mut self,
        path: &Path,
        fallback_name: &str,
        provider: RuleProviderKind,
        scope: &str,
        strict_always_apply: bool,
    ) {
        let Ok(text) = fs::read_to_string(path) else {
            return;
        };
        let mut parsed = parse_detailed(
            &text,
            fallback_name,
            path.to_path_buf(),
            SourceMeta {
                provider,
                scope: scope.to_owned(),
                path: path.to_path_buf(),
            },
        );
        if let Some(w) = parsed.warning {
            self.warnings.push(w);
        }
        if strict_always_apply {
            parsed.rule.always_apply = Some(parsed.rule.always_apply == Some(true));
        }
        self.push(parsed.rule);
    }

    fn scan_sticky(&mut self, path: &Path, fixed_name: &str, scope: &str) {
        if !path.is_file() {
            return;
        }
        let Ok(text) = fs::read_to_string(path) else {
            return;
        };
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut parsed = parse_detailed(
            &text,
            fixed_name,
            path.to_path_buf(),
            SourceMeta {
                provider: RuleProviderKind::Native,
                scope: scope.to_owned(),
                path: path.to_path_buf(),
            },
        );
        if let Some(w) = parsed.warning {
            self.warnings.push(w);
        }
        parsed.rule.name = fixed_name.to_owned();
        parsed.rule.always_apply = Some(true);
        self.push(parsed.rule);
    }

    fn scan_github_dir(&mut self, dir: &Path, scope: &str) {
        let Ok(entries) = sorted_entries(dir) else {
            return;
        };
        for (name, is_dir, path) in entries {
            if is_dir {
                self.scan_github_dir(&path, scope);
                continue;
            }
            let Some(stem) = name.strip_suffix(".instructions.md") else {
                continue;
            };
            let Ok(text) = fs::read_to_string(&path) else {
                continue;
            };
            let mut parsed = parse_detailed(
                &text,
                stem,
                path.clone(),
                SourceMeta {
                    provider: RuleProviderKind::Github,
                    scope: scope.to_owned(),
                    path: path.clone(),
                },
            );
            if let Some(w) = parsed.warning {
                self.warnings.push(w);
            }
            match parsed.apply_to {
                Some(apply)
                    if apply
                        .iter()
                        .any(|g| matches!(g.trim(), "*" | "**" | "**/*")) =>
                {
                    parsed.rule.always_apply = Some(true);
                    parsed.rule.globs = None;
                }
                Some(apply) if !apply.is_empty() => {
                    if parsed.rule.description.is_none() {
                        parsed.rule.description =
                            Some(format!("Instructions applying to {}", apply.join(", ")));
                    }
                    parsed.rule.globs = Some(apply);
                }
                _ => {
                    self.warnings.push(format!(
                        "ttsr: GitHub instruction file {} is missing `applyTo` frontmatter",
                        path.display()
                    ));
                    if parsed.rule.description.is_none() {
                        parsed.rule.description = Some(format!("Instructions: {stem}"));
                    }
                }
            }
            self.push(parsed.rule);
        }
    }
}

fn sorted_entries(dir: &Path) -> std::io::Result<Vec<(String, bool, PathBuf)>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_dir = entry.file_type().is_ok_and(|t| t.is_dir());
        out.push((name, is_dir, path));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

fn is_rule_ext(name: &str, exts: &[&str]) -> bool {
    name.rsplit_once('.')
        .is_some_and(|(_, ext)| exts.iter().any(|e| ext.eq_ignore_ascii_case(e)))
}

fn strip_rule_ext(name: &str) -> &str {
    name.strip_suffix(".instructions.md")
        .or_else(|| name.strip_suffix(".mdc"))
        .or_else(|| name.strip_suffix(".md"))
        .unwrap_or(name)
}

fn find_repo_root(start: &Path) -> PathBuf {
    let mut cur = start;
    loop {
        if cur.join(".git").exists() {
            return cur.to_path_buf();
        }
        match cur.parent() {
            Some(p) if p != cur => cur = p,
            _ => return start.to_path_buf(),
        }
    }
}

fn ancestors_up_to(start: &Path, root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut cur = start;
    loop {
        out.push(cur.to_path_buf());
        if cur == root {
            break;
        }
        match cur.parent() {
            Some(p) if p != cur => cur = p,
            _ => break,
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("noruma-ttsr-disc-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn write(path: &Path, content: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, content).unwrap();
    }

    #[test]
    fn precedence_and_pre_dedup_enabled_false() {
        let root = temp_dir("prec");
        let repo = root.join("repo");
        let home = root.join("home");
        let user_dir = root.join("noruma-home");
        fs::create_dir_all(repo.join(".git")).unwrap();

        // Project .noruma rule has `enabled: false` — must NOT shadow .omp or .cursor rule!
        write(
            &repo.join(".noruma/rules/no-leak.md"),
            "---\nenabled: false\ncondition: 'Box::leak'\n---\nDisabled project copy.",
        );
        write(
            &repo.join(".omp/rules/no-leak.md"),
            "---\ncondition: 'Box::leak'\n---\nEnabled OMP copy.",
        );
        // Project .omp shadows .cursor on same name `style`.
        write(
            &repo.join(".omp/rules/style.md"),
            "---\nalwaysApply: true\n---\nOMP style wins.",
        );
        write(
            &repo.join(".cursor/rules/style.mdc"),
            "---\nalwaysApply: true\n---\nCursor style loses.",
        );
        // Sticky RULES.md and GitHub instructions.
        write(
            &repo.join(".noruma/RULES.md"),
            "Always follow repo constitution.",
        );
        write(
            &repo.join(".github/instructions/ts.instructions.md"),
            "---\napplyTo: '**/*.ts'\n---\nTypeScript instructions.",
        );
        write(
            &repo.join(".github/instructions/global.instructions.md"),
            "---\napplyTo: '**'\n---\nGlobal Copilot instructions.",
        );

        let res = discover(&DiscoveryOptions {
            cwd: repo.clone(),
            user_dir: Some(user_dir),
            home_dir: Some(home),
            sources: DiscoverySources::all(),
            extra_dirs: Vec::new(),
        });

        let by_name = |n: &str| res.rules.iter().find(|r| r.name == n);
        assert_eq!(
            by_name("no-leak").map(|r| r.content.as_str()),
            Some("Enabled OMP copy.")
        );
        assert_eq!(
            by_name("style").map(|r| r.content.as_str()),
            Some("OMP style wins.")
        );
        let sticky = by_name("RULES@project").expect("sticky project rule");
        assert_eq!(sticky.always_apply, Some(true));
        let gh_ts = by_name("ts").expect("github ts rule");
        assert_eq!(gh_ts.globs, Some(vec!["**/*.ts".into()]));
        assert!(gh_ts.description.is_some());
        let gh_global = by_name("global").expect("github global rule");
        assert_eq!(gh_global.always_apply, Some(true));
        assert_eq!(gh_global.globs, None);

        let _ = fs::remove_dir_all(&root);
    }
}
