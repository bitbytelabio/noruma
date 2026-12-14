//! Multi-source 3-pass skill discovery with OMP-compatible provider precedence, realpath
//! deduplication, collision namespacing, and dead-last `managed-skills` resolution.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use noruma_llm::noruma_home;

use crate::skill::{Skill, parse};

/// Origin category for a discovered or explicitly loaded skill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SkillProviderKind {
    #[default]
    Explicit,
    Native,
    Claude,
    Agents,
    Codex,
    Github,
    Custom,
    Managed,
}

impl SkillProviderKind {
    /// Short namespace prefix used when resolving cross-provider name collisions.
    #[must_use]
    pub const fn namespace(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::Native => "native",
            Self::Claude => "claude",
            Self::Agents => "agents",
            Self::Codex => "codex",
            Self::Github => "github",
            Self::Custom => "custom",
            Self::Managed => "managed",
        }
    }
}

impl fmt::Display for SkillProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.namespace())
    }
}

/// Discovery provenance attached to every [`Skill`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SkillSourceMeta {
    pub provider: SkillProviderKind,
    /// Scope label (e.g. `"project"`, `"user"`, `"custom"`, `"managed"`).
    pub scope: String,
    /// Full path to the `SKILL.md` (or `.md`) file on disk.
    pub path: PathBuf,
}

/// Toggles which non-managed skill providers are scanned in Pass 1.
///
/// Managed skills (`managed-skills`) are always discovered unconditionally in Pass 3 when
/// [`SkillDiscoveryOptions::enabled`] is `true`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkillDiscoverySources {
    pub native: bool,
    pub omp: bool,
    pub claude: bool,
    pub agents: bool,
    pub codex: bool,
    pub github: bool,
}

impl Default for SkillDiscoverySources {
    fn default() -> Self {
        Self::all()
    }
}

impl SkillDiscoverySources {
    pub const fn all() -> Self {
        Self {
            native: true,
            omp: true,
            claude: true,
            agents: true,
            codex: true,
            github: true,
        }
    }

    pub const fn native_only() -> Self {
        Self {
            native: true,
            omp: true,
            claude: false,
            agents: false,
            codex: false,
            github: false,
        }
    }
}

/// Configuration for [`discover`].
#[derive(Clone, Debug)]
pub struct SkillDiscoveryOptions {
    /// Master toggle for skill discovery (default `true`).
    pub enabled: bool,
    /// Project working directory (falls back to current directory if empty).
    pub cwd: PathBuf,
    /// User-level `noruma` home directory (defaults to [`noruma_home()`]).
    pub user_dir: Option<PathBuf>,
    /// Optional explicit `$HOME` override (defaults to `dirs::home_dir()`; useful for tests).
    pub home_dir: Option<PathBuf>,
    /// Optional explicit managed-skills directory (defaults to `<user_dir>/managed-skills`).
    pub managed_dir: Option<PathBuf>,
    /// Pass 1 provider toggles.
    pub sources: SkillDiscoverySources,
    /// Pass 2 custom skill directories (override Pass 1 default providers).
    pub custom_dirs: Vec<PathBuf>,
    /// Glob patterns (omp `skills.manualSkills`) marking matching skills manual-only
    /// ([`Skill::hide`]). Each pattern is tested against the raw frontmatter name and the final
    /// (possibly `<provider>/<name>[~N]`) name; `*` does not cross `/`, a `**` segment matches
    /// any number of segments. Only adds hiding: frontmatter-hidden skills stay hidden.
    pub manual_skills: Vec<String>,
}

impl Default for SkillDiscoveryOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            cwd: PathBuf::new(),
            user_dir: None,
            home_dir: None,
            managed_dir: None,
            sources: SkillDiscoverySources::all(),
            custom_dirs: Vec::new(),
            manual_skills: Vec::new(),
        }
    }
}

/// Default managed-skills root directory (`<noruma_home>/managed-skills`).
#[must_use]
pub fn default_managed_skills_dir(user_dir: Option<&Path>) -> PathBuf {
    user_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(noruma_home)
        .join("managed-skills")
}

/// Outcome of 3-pass skill discovery.
#[derive(Clone, Debug, Default)]
pub struct SkillDiscoveryResult {
    pub skills: Vec<Skill>,
    pub warnings: Vec<String>,
}

/// Runs the 3-pass OMP-compatible skill discovery pipeline:
/// 1. Pass 1: Capability providers (`native` > `claude` > `agents`/`codex` > `github`),
///    explicitly excluding `managed`.
/// 2. Pass 2: `custom_dirs` (`require_description = true`), overriding same-named Pass 1 skills
///    (displaced Pass 1 skills become `<provider>/<name>` unless identical).
/// 3. Pass 3: `managed-skills` (priority 5, unconditional), resolved dead-last so any authored
///    skill shadows a same-named managed skill.
#[must_use]
pub fn discover(opts: &SkillDiscoveryOptions) -> SkillDiscoveryResult {
    if !opts.enabled {
        return SkillDiscoveryResult::default();
    }

    let cwd = if opts.cwd.as_os_str().is_empty() {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    } else {
        opts.cwd.clone()
    };
    let user_dir = opts.user_dir.clone().unwrap_or_else(noruma_home);
    let home_dir = opts.home_dir.clone().or_else(dirs::home_dir);
    let managed_dir = opts
        .managed_dir
        .clone()
        .unwrap_or_else(|| user_dir.join("managed-skills"));

    let ancestors = collect_ancestors(&cwd);
    let mut warnings = Vec::new();
    let mut seen_realpaths: HashSet<PathBuf> = HashSet::new();

    // Claim custom realpaths before scanning lower-priority providers.
    let mut pass2_candidates: Vec<Skill> = Vec::new();
    for dir in &opts.custom_dirs {
        scan_dir_skills(
            dir,
            SkillProviderKind::Custom,
            "custom",
            true,
            &mut seen_realpaths,
            &mut pass2_candidates,
            &mut warnings,
        );
    }
    let mut pass1_candidates: Vec<Skill> = Vec::new();
    let provider_dirs =
        build_provider_dirs(&ancestors, &user_dir, home_dir.as_deref(), opts.sources);
    for (dir, provider, scope) in provider_dirs {
        scan_dir_skills(
            &dir,
            provider,
            scope,
            false,
            &mut seen_realpaths,
            &mut pass1_candidates,
            &mut warnings,
        );
    }

    // Pass 3: managed-skills (unconditional, dead-last precedence).
    let mut pass3_candidates: Vec<Skill> = Vec::new();
    scan_dir_skills(
        &managed_dir,
        SkillProviderKind::Managed,
        "managed",
        false,
        &mut seen_realpaths,
        &mut pass3_candidates,
        &mut warnings,
    );

    // Resolve names in precedence order: Pass 2 (custom) -> Pass 1 (providers) -> Pass 3 (managed).
    // Pass 1 keeps its internal precedence (`native` > `claude` > `agents`/`codex` > `github`),
    // while custom dirs outrank Pass 1 and managed is always dead-last.
    let mut resolved: Vec<Skill> = Vec::new();
    let mut by_name: HashMap<String, usize> = HashMap::new();

    let is_manual = |name: &str| {
        opts.manual_skills
            .iter()
            .map(String::as_str)
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .any(|p| manual_match(p, name))
    };
    let mut insert_candidate = |mut skill: Skill, is_managed: bool| {
        if skill.name.contains('/') || skill.name.contains('\\') {
            warnings.push(format!(
                "skill: rejected invalid skill name {:?} from {} (must not contain path separators)",
                skill.name,
                skill.source.path.display()
            ));
            return;
        }
        // Before the duplicate check, so an identical copy compares equal to an already
        // glob-hidden one.
        if !skill.hide && is_manual(&skill.name) {
            skill.hide = true;
        }
        if let Some(&existing_idx) = by_name.get(&skill.name) {
            if same_skill_payload(&resolved[existing_idx], &skill) {
                // Identical duplicate: drop silently.
                return;
            }
            if is_managed {
                // Managed skill is dead-last: shadowed by any authored skill.
                warnings.push(format!(
                    "skill: managed skill {:?} shadowed by {} skill at {}",
                    skill.name,
                    resolved[existing_idx].source.provider.namespace(),
                    resolved[existing_idx].source.path.display()
                ));
                return;
            }
            // Assign namespaced fallback `<provider>/<name>` (or `~2`, `~3`).
            let base = format!("{}/{}", skill.source.provider.namespace(), skill.name);
            let final_name = allocate_unique_name(&base, &by_name);
            warnings.push(format!(
                "skill: name collision for {:?}; keeping {} and registering {} as {:?}",
                skill.name,
                resolved[existing_idx].source.path.display(),
                skill.source.path.display(),
                final_name
            ));
            skill.name = final_name;
            if !skill.hide && is_manual(&skill.name) {
                skill.hide = true;
            }
        }
        let idx = resolved.len();
        by_name.insert(skill.name.clone(), idx);
        resolved.push(skill);
    };

    for s in pass2_candidates {
        insert_candidate(s, false);
    }
    for s in pass1_candidates {
        insert_candidate(s, false);
    }
    for s in pass3_candidates {
        insert_candidate(s, true);
    }

    SkillDiscoveryResult {
        skills: resolved,
        warnings,
    }
}

fn collect_ancestors(cwd: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut cur = Some(cwd);
    while let Some(p) = cur {
        out.push(p.to_path_buf());
        cur = p.parent();
    }
    out
}

fn build_provider_dirs(
    ancestors: &[PathBuf],
    user_dir: &Path,
    home_dir: Option<&Path>,
    sources: SkillDiscoverySources,
) -> Vec<(PathBuf, SkillProviderKind, &'static str)> {
    let mut dirs = Vec::new();

    // Priority 100: Native (.noruma/skills, .omp/skills, user_dir/skills, ~/.omp/agent/skills)
    if sources.native {
        for anc in ancestors {
            dirs.push((
                anc.join(".noruma").join("skills"),
                SkillProviderKind::Native,
                "project",
            ));
            if sources.omp {
                dirs.push((
                    anc.join(".omp").join("skills"),
                    SkillProviderKind::Native,
                    "project",
                ));
            }
        }
        dirs.push((user_dir.join("skills"), SkillProviderKind::Native, "user"));
        if sources.omp
            && let Some(home) = home_dir
        {
            dirs.push((
                home.join(".omp").join("agent").join("skills"),
                SkillProviderKind::Native,
                "user",
            ));
        }
    }

    // Priority 80: Claude
    if sources.claude {
        for anc in ancestors {
            dirs.push((
                anc.join(".claude").join("skills"),
                SkillProviderKind::Claude,
                "project",
            ));
        }
        if let Some(home) = home_dir {
            dirs.push((
                home.join(".claude").join("skills"),
                SkillProviderKind::Claude,
                "user",
            ));
        }
    }

    // Priority 70: Agents & Codex
    if sources.agents {
        for anc in ancestors {
            dirs.push((
                anc.join(".agents").join("skills"),
                SkillProviderKind::Agents,
                "project",
            ));
        }
        if let Some(home) = home_dir {
            dirs.push((
                home.join(".agents").join("skills"),
                SkillProviderKind::Agents,
                "user",
            ));
        }
    }
    if sources.codex {
        for anc in ancestors {
            dirs.push((
                anc.join(".codex").join("skills"),
                SkillProviderKind::Codex,
                "project",
            ));
        }
        if let Some(home) = home_dir {
            dirs.push((
                home.join(".codex").join("skills"),
                SkillProviderKind::Codex,
                "user",
            ));
        }
    }

    // Priority 30: GitHub
    if sources.github {
        for anc in ancestors {
            dirs.push((
                anc.join(".github").join("skills"),
                SkillProviderKind::Github,
                "project",
            ));
        }
    }

    dirs
}

fn scan_dir_skills(
    dir: &Path,
    provider: SkillProviderKind,
    scope: &str,
    require_description: bool,
    seen_realpaths: &mut HashSet<PathBuf>,
    out: &mut Vec<Skill>,
    warnings: &mut Vec<String>,
) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<(String, bool, PathBuf)> = Vec::new();
    for ent in rd.flatten() {
        let name = ent.file_name().to_string_lossy().into_owned();
        let path = ent.path();
        let is_dir = fs::metadata(&path).is_ok_and(|m| m.is_dir());
        entries.push((name, is_dir, path));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (entry_name, is_dir, entry_path) in entries {
        let (file_path, skill_dir) = if is_dir {
            let p = entry_path.join("SKILL.md");
            if !p.is_file() {
                continue;
            }
            (p, entry_path)
        } else if provider != SkillProviderKind::Managed && entry_name.ends_with(".md") {
            (entry_path, dir.to_path_buf())
        } else {
            continue;
        };

        let canonical = fs::canonicalize(&file_path).unwrap_or_else(|_| file_path.clone());
        if seen_realpaths.contains(&canonical) {
            continue;
        }
        let Ok(text) = fs::read_to_string(&file_path) else {
            continue;
        };
        let mut skill = parse(&text);
        if skill.name.is_empty() {
            skill.name = entry_name.trim_suffix(".md").to_owned();
        }
        if require_description && skill.description.trim().is_empty() {
            warnings.push(format!(
                "skill: skipping custom skill {:?} at {} (missing description)",
                skill.name,
                file_path.display()
            ));
            continue;
        }
        seen_realpaths.insert(canonical);
        skill.dir = skill_dir;
        skill.source = SkillSourceMeta {
            provider,
            scope: scope.to_owned(),
            path: file_path,
        };
        out.push(skill);
    }
}

fn same_skill_payload(a: &Skill, b: &Skill) -> bool {
    a.description == b.description
        && a.license == b.license
        && a.compatibility == b.compatibility
        && a.when_to_use == b.when_to_use
        && a.instructions == b.instructions
        && a.mcps == b.mcps
        && a.hide == b.hide
}

/// Matches a `manual_skills` glob against a skill name segment by segment (`/`-separated): a
/// `**` segment spans any number of segments, other segments use shell globbing, and a malformed
/// segment never matches.
fn manual_match(pattern: &str, name: &str) -> bool {
    fn segments(p: &[&str], n: &[&str]) -> bool {
        match p.split_first() {
            None => n.is_empty(),
            Some((&"**", rest)) => (0..=n.len()).any(|i| segments(rest, &n[i..])),
            Some((seg, rest)) => n.split_first().is_some_and(|(first, tail)| {
                noruma_tool::sys::match_pattern(seg, first).unwrap_or(false) && segments(rest, tail)
            }),
        }
    }
    let p: Vec<&str> = pattern.split('/').collect();
    let n: Vec<&str> = name.split('/').collect();
    segments(&p, &n)
}

fn allocate_unique_name(base: &str, existing: &HashMap<String, usize>) -> String {
    if !existing.contains_key(base) {
        return base.to_owned();
    }
    let mut n = 2usize;
    loop {
        let candidate = format!("{base}~{n}");
        if !existing.contains_key(&candidate) {
            return candidate;
        }
        n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_temp(tag: &str) -> PathBuf {
        let p =
            std::env::temp_dir().join(format!("noruma-skill-disc-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        p
    }

    fn write_skill(dir: &Path, name: &str, desc: &str, body: &str) {
        let sdir = dir.join(name);
        fs::create_dir_all(&sdir).expect("mkdir skill");
        fs::write(
            sdir.join("SKILL.md"),
            format!("---\nname: {name}\ndescription: {desc}\n---\n\n{body}\n"),
        )
        .expect("write SKILL.md");
    }

    #[test]
    fn custom_overlapping_user() {
        let root = mk_temp("overlap");
        let project = root.join("project");
        let user = root.join("user");
        write_skill(
            &project.join(".noruma/skills"),
            "deploy",
            "project",
            "project",
        );
        write_skill(&user.join("skills"), "deploy", "user", "user");
        let res = discover(&SkillDiscoveryOptions {
            enabled: true,
            cwd: project,
            user_dir: Some(user.clone()),
            home_dir: Some(root.join("home")),
            managed_dir: None,
            sources: SkillDiscoverySources::all(),
            custom_dirs: vec![user.join("skills")],
            manual_skills: vec![],
        });
        assert_eq!(res.skills.len(), 2);
        assert_eq!(res.skills[0].name, "deploy");
        assert_eq!(res.skills[0].instructions, "user");
        assert_eq!(res.skills[1].name, "native/deploy");
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn three_pass_precedence_and_managed_dead_last() {
        let root = mk_temp("3pass");
        let project = root.join("proj");
        let user_dir = root.join("noruma-home");
        let custom_dir = root.join("custom");
        let managed_dir = user_dir.join("managed-skills");

        // Native project skill "shared"
        write_skill(
            &project.join(".noruma").join("skills"),
            "shared",
            "native desc",
            "native body",
        );
        // Custom dir skill "shared" overrides Pass 1 native (native gets namespaced)
        write_skill(&custom_dir, "shared", "custom desc", "custom body");
        // Managed skill "shared" is dead-last and shadowed
        write_skill(&managed_dir, "shared", "managed desc", "managed body");
        // Managed-only skill "auto-recipe" loads unconditionally
        write_skill(
            &managed_dir,
            "auto-recipe",
            "learned workflow",
            "step 1 -> step 2",
        );

        let res = discover(&SkillDiscoveryOptions {
            enabled: true,
            cwd: project,
            user_dir: Some(user_dir),
            home_dir: Some(root.join("empty-home")),
            managed_dir: Some(managed_dir),
            sources: SkillDiscoverySources::all(),
            custom_dirs: vec![custom_dir],
            manual_skills: Vec::new(),
        });

        let by_name: HashMap<&str, &Skill> =
            res.skills.iter().map(|s| (s.name.as_str(), s)).collect();
        assert_eq!(by_name["shared"].instructions, "custom body");
        assert_eq!(by_name["shared"].source.provider, SkillProviderKind::Custom);
        assert_eq!(by_name["native/shared"].instructions, "native body");
        assert_eq!(
            by_name["auto-recipe"].source.provider,
            SkillProviderKind::Managed
        );
        assert!(res.skills.iter().all(|s| s.instructions != "managed body"));
        assert!(res.warnings.iter().any(|w| w.contains("shadowed")));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_path_separators_in_frontmatter_name() {
        let root = mk_temp("sep");
        let managed_dir = root.join("managed-skills");
        let sdir = managed_dir.join("bad");
        fs::create_dir_all(&sdir).unwrap();
        fs::write(
            sdir.join("SKILL.md"),
            "---\nname: ../escape\ndescription: bad\n---\nbody\n",
        )
        .unwrap();
        let res = discover(&SkillDiscoveryOptions {
            enabled: true,
            cwd: root.join("proj"),
            user_dir: Some(root.clone()),
            home_dir: Some(root.join("empty-home")),
            managed_dir: Some(managed_dir),
            sources: SkillDiscoverySources::native_only(),
            custom_dirs: Vec::new(),
            manual_skills: Vec::new(),
        });
        assert!(res.skills.is_empty());
        assert!(res.warnings.iter().any(|w| w.contains("path separators")));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn manual_skills_hide_by_raw_and_final_name() {
        let root = mk_temp("manual");
        let project = root.join("proj");
        let custom_dir = root.join("custom");
        let native = project.join(".noruma").join("skills");
        write_skill(&native, "pdf", "pdf tools", "native");
        write_skill(&custom_dir, "pdf", "pdf tools", "custom");
        write_skill(&native, "third-party-x", "x", "x body");
        write_skill(&native, "keep", "k", "k body");
        // Identical copy in a second provider dir must still dedup when glob-hidden.
        write_skill(&native, "dup", "d", "d body");
        write_skill(&project.join(".omp").join("skills"), "dup", "d", "d body");
        let res = discover(&SkillDiscoveryOptions {
            cwd: project,
            user_dir: Some(root.join("noruma-home")),
            home_dir: Some(root.join("empty-home")),
            managed_dir: Some(root.join("managed-skills")),
            sources: SkillDiscoverySources::native_only(),
            custom_dirs: vec![custom_dir],
            manual_skills: vec![
                "pdf".into(),
                " third-* ".into(),
                String::new(),
                "dup".into(),
            ],
            ..SkillDiscoveryOptions::default()
        });
        let hidden: HashMap<&str, bool> = res
            .skills
            .iter()
            .map(|s| (s.name.as_str(), s.hide))
            .collect();
        assert_eq!(hidden.get("pdf"), Some(&true), "{hidden:?}");
        assert_eq!(hidden.get("native/pdf"), Some(&true), "{hidden:?}");
        assert_eq!(hidden.get("third-party-x"), Some(&true), "{hidden:?}");
        assert_eq!(hidden.get("keep"), Some(&false), "{hidden:?}");
        assert_eq!(hidden.get("dup"), Some(&true), "{hidden:?}");
        assert!(!hidden.contains_key("native/dup"), "{hidden:?}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn manual_match_segments() {
        assert!(!manual_match("*", "native/pdf"));
        assert!(manual_match("**", "native/pdf"));
        assert!(manual_match("native/*", "native/pdf"));
        assert!(manual_match("**/pdf", "pdf"));
        assert!(manual_match("pdf", "pdf"));
        assert!(!manual_match("pdf", "native/pdf"));
        assert!(!manual_match("[", "pdf"));
    }
}
