//! File discovery of agent definitions (`<dir>/agents/*.md`) across noruma, omp and Claude Code
//! layouts.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use noruma_llm::noruma_home;

use super::definition::{AgentDefinition, parse_agent};

/// Which directory layouts discovery reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgentSources {
    /// `.noruma/agents` and `<noruma home>/agents`.
    pub native: bool,
    /// `.omp/agents` and `~/.omp/agent/agents`.
    pub omp: bool,
    /// `.claude/agents` and `~/.claude/agents`.
    pub claude: bool,
}

impl Default for AgentSources {
    fn default() -> Self {
        Self {
            native: true,
            omp: true,
            claude: true,
        }
    }
}

/// Where to look for agent files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AgentDiscoveryOptions {
    /// Project directory; it and every ancestor are searched, nearest first. `None` defaults to
    /// the session's working directory.
    pub cwd: Option<PathBuf>,
    /// User-level noruma home (`None` = [`noruma_home()`]).
    pub user_dir: Option<PathBuf>,
    /// Home directory for omp and Claude Code user agents (`None` = the OS home).
    pub home_dir: Option<PathBuf>,
    /// Layouts to read.
    pub sources: AgentSources,
}

/// Definitions found by [`discover_agents`], plus parse problems.
#[derive(Clone, Debug, Default)]
pub struct AgentDiscoveryResult {
    /// One definition per name, highest precedence first.
    pub agents: Vec<AgentDefinition>,
    /// Files that failed to parse.
    pub warnings: Vec<String>,
}

/// Reads agent files. Precedence, highest first: each ancestor of `cwd` (nearest first) with
/// `.noruma/agents`, `.omp/agents`, `.claude/agents`; then the noruma home's `agents`; then
/// `~/.omp/agent/agents`; then `~/.claude/agents`. The first definition of a name wins.
#[must_use]
pub fn discover_agents(opts: &AgentDiscoveryOptions) -> AgentDiscoveryResult {
    let src = opts.sources;
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut cur = opts.cwd.as_deref().filter(|p| !p.as_os_str().is_empty());
    while let Some(p) = cur {
        if src.native {
            dirs.push(p.join(".noruma").join("agents"));
        }
        if src.omp {
            dirs.push(p.join(".omp").join("agents"));
        }
        if src.claude {
            dirs.push(p.join(".claude").join("agents"));
        }
        cur = p.parent();
    }
    if src.native {
        let user = match &opts.user_dir {
            Some(d) => d.join("agents"),
            None => noruma_home().join("agents"),
        };
        dirs.push(user);
    }
    if src.omp || src.claude {
        let os_home;
        let home = match &opts.home_dir {
            Some(h) => Some(h.as_path()),
            None => {
                os_home = dirs::home_dir();
                os_home.as_deref()
            }
        };
        if let Some(home) = home {
            if src.omp {
                dirs.push(home.join(".omp").join("agent").join("agents"));
            }
            if src.claude {
                dirs.push(home.join(".claude").join("agents"));
            }
        }
    }

    let mut out = AgentDiscoveryResult::default();
    let mut seen = HashSet::new();
    for dir in dirs {
        for path in md_files(&dir) {
            let stem = path
                .file_stem()
                .map_or(Cow::Borrowed(""), std::ffi::OsStr::to_string_lossy);
            let text = match fs::read_to_string(&path) {
                Ok(t) => t,
                Err(e) => {
                    out.warnings.push(format!("{}: {e}", path.display()));
                    continue;
                }
            };
            match parse_agent(&text, &stem, &path) {
                Ok(def) => {
                    if seen.insert(def.name.clone()) {
                        out.agents.push(def);
                    }
                }
                Err(e) => out.warnings.push(e.to_string()),
            }
        }
    }
    out
}

/// `*.md` files directly in `dir`, sorted; empty when `dir` is missing.
fn md_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file() || t.is_symlink()))
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .collect();
    files.sort();
    files
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, name: &str, desc: &str) {
        fs::create_dir_all(dir).expect("mkdir");
        fs::write(
            dir.join(format!("{name}.md")),
            format!("---\ndescription: {desc}\n---\nbody"),
        )
        .expect("write");
    }

    #[test]
    fn precedence() {
        let root = std::env::temp_dir().join(format!("noruma-subagent-{}", uuid::Uuid::new_v4()));
        let child = root.join("a").join("b");
        let home = root.join("home");
        write(&child.join(".claude/agents"), "scout", "claude-near");
        write(&child.join(".noruma/agents"), "scout", "noruma-near");
        write(&root.join("a/.noruma/agents"), "scout", "noruma-far");
        write(&root.join("a/.noruma/agents"), "rev", "far-rev");
        write(&home.join(".claude/agents"), "plan", "home-claude");
        fs::write(child.join(".noruma/agents/bad.md"), "---\nname: x\n---\n").expect("write");
        let r = discover_agents(&AgentDiscoveryOptions {
            cwd: Some(child),
            user_dir: Some(home.join("noruma")),
            home_dir: Some(home),
            sources: AgentSources::default(),
        });
        let got: Vec<(&str, &str)> = r
            .agents
            .iter()
            .map(|d| (d.name.as_str(), d.description.as_str()))
            .collect();
        assert_eq!(
            got,
            [
                ("scout", "noruma-near"),
                ("rev", "far-rev"),
                ("plan", "home-claude")
            ]
        );
        assert_eq!(r.warnings.len(), 1, "bad.md has no description");
        fs::remove_dir_all(root).expect("cleanup");
    }
}
