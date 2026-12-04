//! Bank scoping (`global`, `per-project`, `per-project-tagged`) derived deterministically from
//! `cwd` (basename + stable SHA-256 hash of absolute path, independent of git root).

use std::path::Path;

use noruma_memory::MemoryScope;
use sha2::{Digest as _, Sha256};

use crate::config::{DEFAULT_BANK, Scoping};
use crate::error::{NemoError, Result};

/// Derives a deterministic project bank identifier purely from `cwd` (`<slug>-<12-hex-sha256>`),
/// matching OMP #2412 (independent of git root).
pub fn derive_project_bank(cwd: &Path) -> String {
    let abs = std::fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let abs_str = abs.to_string_lossy();
    let base = abs
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "project".to_owned());
    let slug: String = base
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let slug = slug.trim_matches('-');
    let prefix = if slug.is_empty() { "project" } else { slug };
    let hash = Sha256::digest(abs_str.as_bytes());
    let hex: String = hash.iter().take(6).map(|b| format!("{b:02x}")).collect();
    format!("{prefix}-{hex}")
}

/// Resolved bank routing for a session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopedBanks {
    pub scoping: Scoping,
    /// Shared global bank name.
    pub global_bank: String,
    /// Project-local bank name (equals `global_bank` when `scoping == Scoping::Global`).
    pub project_bank: String,
}

impl ScopedBanks {
    pub fn resolve(scoping: Scoping, base_bank: &str, cwd: Option<&Path>) -> Self {
        let global_bank = if base_bank.trim().is_empty() {
            DEFAULT_BANK.to_owned()
        } else {
            base_bank.trim().to_owned()
        };
        let project_bank = match scoping {
            Scoping::Global => global_bank.clone(),
            Scoping::PerProject | Scoping::PerProjectTagged => {
                let fallback =
                    std::env::current_dir().unwrap_or_else(|_| Path::new(".").to_path_buf());
                derive_project_bank(cwd.unwrap_or(&fallback))
            }
        };
        Self {
            scoping,
            global_bank,
            project_bank,
        }
    }

    /// Banks visible to this session for reads (`recall`, `reflect`, `memory_edit`, `memory://`).
    pub fn recall_banks(&self) -> Vec<String> {
        match self.scoping {
            Scoping::Global => vec![self.global_bank.clone()],
            Scoping::PerProject => vec![self.project_bank.clone()],
            Scoping::PerProjectTagged => {
                if self.project_bank == self.global_bank {
                    vec![self.project_bank.clone()]
                } else {
                    vec![self.project_bank.clone(), self.global_bank.clone()]
                }
            }
        }
    }

    /// Resolves the target bank for a write with optional `scope`.
    pub fn write_bank(&self, scope: MemoryScope) -> Result<String> {
        match (self.scoping, scope) {
            (Scoping::Global, _) => Ok(self.global_bank.clone()),
            (Scoping::PerProject, MemoryScope::Project) => Ok(self.project_bank.clone()),
            (Scoping::PerProject, MemoryScope::Global) => Err(NemoError::invalid_config(
                "Global memory scope is unavailable under per-project scoping; set scoping to global or per-project-tagged.",
            )),
            (Scoping::PerProjectTagged, MemoryScope::Project) => Ok(self.project_bank.clone()),
            (Scoping::PerProjectTagged, MemoryScope::Global) => Ok(self.global_bank.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_bank_and_scoping_rules() {
        let b1 = derive_project_bank(Path::new("/tmp/my_app"));
        let b2 = derive_project_bank(Path::new("/tmp/my_app"));
        let b3 = derive_project_bank(Path::new("/var/my_app"));
        assert_eq!(b1, b2);
        assert_ne!(b1, b3);
        assert!(b1.starts_with("my-app-"));

        let pp = ScopedBanks::resolve(
            Scoping::PerProject,
            "default",
            Some(Path::new("/tmp/my_app")),
        );
        assert_eq!(pp.recall_banks().len(), 1);
        assert!(pp.write_bank(MemoryScope::Global).is_err());

        let ppt = ScopedBanks::resolve(
            Scoping::PerProjectTagged,
            "shared",
            Some(Path::new("/tmp/my_app")),
        );
        assert_eq!(ppt.recall_banks().len(), 2);
        assert_eq!(ppt.write_bank(MemoryScope::Global).unwrap(), "shared");
        assert_eq!(
            ppt.write_bank(MemoryScope::Project).unwrap(),
            ppt.project_bank
        );
    }
}
