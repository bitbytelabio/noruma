//! Isolated managed-skills filesystem store (`<managed_dir>/<name>/SKILL.md`) with strict
//! containment, name validation, description sanitization, symlink/hardlink defenses, 64KB cap,
//! and per-name in-process mutation serialization.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use noruma_memory::redact_memory_secrets;
use regex::Regex;
use tokio::sync::Mutex as AsyncMutex;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Maximum allowed byte size of a generated managed `SKILL.md` file.
pub const MAX_MANAGED_SKILL_BYTES: usize = 64_000;

static SKILL_NAME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-z0-9][a-z0-9-]{0,63}$").expect("valid skill name regex"));

/// Normalizes (`trim` + ASCII lowercase) and validates a managed skill name against
/// `^[a-z0-9][a-z0-9-]{0,63}$`.
pub fn normalize_skill_name(raw: &str) -> Result<String, String> {
    let norm = raw.trim().to_ascii_lowercase();
    if !SKILL_NAME_RE.is_match(&norm) {
        return Err(format!(
            "Invalid skill name {raw:?}: must match ^[a-z0-9][a-z0-9-]{{0,63}}$ (kebab-case)."
        ));
    }
    Ok(norm)
}

/// Sanitizes a one-line managed skill description, stripping control characters, newlines, and
/// leading/trailing whitespace.
pub fn sanitize_managed_description(name: &str, raw: &str) -> Result<String, String> {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c == '\r' || c == '\n' || c == '\t' {
                ' '
            } else {
                c
            }
        })
        .filter(|c| !c.is_control())
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return Err(format!(
            "Managed skill \"{name}\" needs a non-empty description."
        ));
    }
    Ok(collapsed)
}

/// Generates safe YAML frontmatter strictly from normalized `name` and sanitized `description`.
pub fn to_skill_frontmatter(name: &str, description: &str) -> String {
    let escaped_desc = serde_json::to_string(description).unwrap_or_else(|_| "\"\"".to_owned());
    format!("---\nname: {name}\ndescription: {escaped_desc}\n---\n\n")
}

/// Renders the final managed `SKILL.md` document (redacting recognizable secrets) and enforces
/// the 64,000-byte limit.
pub fn render_managed_skill_file(
    name: &str,
    description: &str,
    body: &str,
) -> Result<String, String> {
    let redacted_desc = redact_memory_secrets(description);
    let clean_desc = sanitize_managed_description(name, &redacted_desc)?;
    let redacted_body = redact_memory_secrets(body);
    let trimmed_body = redacted_body.trim();
    if trimmed_body.is_empty() {
        return Err(format!("Managed skill \"{name}\" needs a non-empty body."));
    }
    let mut rendered = to_skill_frontmatter(name, &clean_desc);
    rendered.push_str(trimmed_body);
    rendered.push('\n');

    let bytes = rendered.len();
    if bytes > MAX_MANAGED_SKILL_BYTES {
        return Err(format!(
            "Managed skill is {bytes} bytes; the limit is {MAX_MANAGED_SKILL_BYTES}."
        ));
    }
    Ok(rendered)
}

/// Isolated filesystem store for managed skills under `root` (`<noruma_home>/managed-skills`).
#[derive(Clone, Debug)]
pub struct ManagedSkillStore {
    root: PathBuf,
    locks: Arc<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
}

impl ManagedSkillStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            locks: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn lock_for(&self, normalized_name: &str) -> Arc<AsyncMutex<()>> {
        let mut g = self.locks.lock().expect("managed skill lock table");
        Arc::clone(
            g.entry(normalized_name.to_owned())
                .or_insert_with(|| Arc::new(AsyncMutex::new(()))),
        )
    }

    fn validate_root(&self) -> Result<(), String> {
        if self.root.as_os_str().is_empty() {
            return Err("managed skills root path is empty".to_owned());
        }
        if let Ok(meta) = fs::symlink_metadata(&self.root) {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "refusing to write managed skills through symlink root {}",
                    self.root.display()
                ));
            }
            if !meta.is_dir() {
                return Err(format!(
                    "managed skills root {} is not a directory",
                    self.root.display()
                ));
            }
        }
        Ok(())
    }

    fn skill_paths(&self, normalized_name: &str) -> (PathBuf, PathBuf) {
        let dir = self.root.join(normalized_name);
        let file = dir.join("SKILL.md");
        (dir, file)
    }

    fn ensure_not_symlink(path: &Path, label: &str) -> Result<(), String> {
        if let Ok(meta) = fs::symlink_metadata(path)
            && meta.file_type().is_symlink()
        {
            return Err(format!(
                "refusing to touch symlinked {label} at {}",
                path.display()
            ));
        }
        Ok(())
    }

    /// Creates a new managed skill using exclusive open (`create_new`, equivalent to `wx`).
    pub async fn create(
        &self,
        raw_name: &str,
        description: &str,
        body: &str,
    ) -> Result<String, String> {
        let name = normalize_skill_name(raw_name)?;
        let content = render_managed_skill_file(&name, description, body)?;
        let mutex = self.lock_for(&name);
        let _guard = mutex.lock().await;

        self.validate_root()?;
        fs::create_dir_all(&self.root)
            .map_err(|e| format!("create managed-skills root {}: {e}", self.root.display()))?;
        self.validate_root()?;

        let (dir, file) = self.skill_paths(&name);
        Self::ensure_not_symlink(&dir, "managed skill directory")?;
        if dir.exists() && !dir.is_dir() {
            return Err(format!(
                "managed skill path {} is not a directory",
                dir.display()
            ));
        }
        fs::create_dir_all(&dir)
            .map_err(|e| format!("create managed skill dir {}: {e}", dir.display()))?;
        Self::ensure_not_symlink(&dir, "managed skill directory")?;
        Self::ensure_not_symlink(&file, "managed skill file")?;

        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&file)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    format!(
                        "Managed skill \"{name}\" already exists; use action \"update\" instead."
                    )
                } else {
                    format!("create {}: {e}", file.display())
                }
            })?;
        if let Err(e) = f.write_all(content.as_bytes()).and_then(|()| f.sync_all()) {
            drop(f);
            let _ = fs::remove_file(&file);
            return Err(format!("write {}: {e}", file.display()));
        }

        Ok(name)
    }

    fn verify_updatable_regular_file(file: &Path, name: &str) -> Result<(), String> {
        let meta = fs::symlink_metadata(file).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                format!("Managed skill \"{name}\" does not exist; use action \"create\" instead.")
            } else {
                format!("stat {}: {e}", file.display())
            }
        })?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "refusing to update symlinked managed skill at {}",
                file.display()
            ));
        }
        if !meta.file_type().is_file() {
            return Err(format!(
                "refusing to update non-regular managed skill at {}",
                file.display()
            ));
        }
        #[cfg(unix)]
        if meta.nlink() > 1 {
            return Err(format!(
                "refusing to update multiply hard-linked managed skill at {} (nlink={})",
                file.display(),
                meta.nlink()
            ));
        }
        Ok(())
    }

    /// Overwrites an existing managed skill atomically (temp-file + rename) after verifying it is
    /// a regular, non-symlink, single-link (`nlink <= 1`) file.
    pub async fn update(
        &self,
        raw_name: &str,
        description: &str,
        body: &str,
    ) -> Result<String, String> {
        let name = normalize_skill_name(raw_name)?;
        let content = render_managed_skill_file(&name, description, body)?;
        let mutex = self.lock_for(&name);
        let _guard = mutex.lock().await;

        self.validate_root()?;
        let (dir, file) = self.skill_paths(&name);
        Self::ensure_not_symlink(&dir, "managed skill directory")?;
        Self::verify_updatable_regular_file(&file, &name)?;

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".SKILL.md.tmp.{}.{seq}", std::process::id()));
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| format!("create temp {}: {e}", tmp.display()))?;
        if let Err(e) = f.write_all(content.as_bytes()).and_then(|()| f.sync_all()) {
            drop(f);
            let _ = fs::remove_file(&tmp);
            return Err(format!("write {}: {e}", tmp.display()));
        }
        drop(f);

        // Re-check directory and target invariants before atomic rename so a concurrent symlink
        // or hardlink swap cannot silently replace or follow an unexpected target.
        if let Err(e) = Self::ensure_not_symlink(&dir, "managed skill directory")
            .and_then(|()| Self::verify_updatable_regular_file(&file, &name))
        {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        if let Err(e) = fs::rename(&tmp, &file) {
            let _ = fs::remove_file(&tmp);
            return Err(format!(
                "rename {} -> {}: {e}",
                tmp.display(),
                file.display()
            ));
        }

        Ok(name)
    }

    /// Deletes an existing managed skill directory (`<root>/<name>`).
    pub async fn delete(&self, raw_name: &str) -> Result<String, String> {
        let name = normalize_skill_name(raw_name)?;
        let mutex = self.lock_for(&name);
        let _guard = mutex.lock().await;

        self.validate_root()?;
        let (dir, file) = self.skill_paths(&name);
        let meta = fs::symlink_metadata(&dir).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                format!("Managed skill \"{name}\" does not exist.")
            } else {
                format!("stat {}: {e}", dir.display())
            }
        })?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "refusing to delete symlinked managed skill dir {}",
                dir.display()
            ));
        }
        Self::ensure_not_symlink(&file, "managed skill file")?;

        fs::remove_dir_all(&dir).map_err(|e| format!("delete {}: {e}", dir.display()))?;
        Ok(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_temp(tag: &str) -> PathBuf {
        let p =
            std::env::temp_dir().join(format!("noruma-autolearn-ms-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        p
    }

    #[tokio::test]
    async fn create_update_delete_and_guardrails() {
        let root = mk_temp("crud");
        let store = ManagedSkillStore::new(root.join("managed-skills"));

        // Invalid names
        assert!(store.create("../escape", "d", "b").await.is_err());
        assert!(store.create("-bad", "d", "b").await.is_err());
        assert!(store.create("ok-name", "   \n\t ", "b").await.is_err());
        assert!(store.create("ok-name", "desc", "   ").await.is_err());

        // Size cap
        let huge = "x".repeat(MAX_MANAGED_SKILL_BYTES + 10);
        let err = store.create("big-one", "desc", &huge).await.unwrap_err();
        assert!(err.contains("limit is 64000"));

        // Create succeeds once, second create fails (wx)
        let n = store
            .create(
                "  Release-Flow ",
                "Cut a\nrelease\tcleanly",
                "1. Test\n2. Tag",
            )
            .await
            .expect("create");
        assert_eq!(n, "release-flow");
        assert!(store.create("release-flow", "d", "b").await.is_err());

        // Update succeeds
        store
            .update("release-flow", "Updated desc", "1. Fmt\n2. Test\n3. Tag")
            .await
            .expect("update");
        let raw = fs::read_to_string(store.root().join("release-flow").join("SKILL.md")).unwrap();
        assert!(raw.contains("name: release-flow"));
        assert!(raw.contains("Updated desc"));
        assert!(raw.contains("1. Fmt"));

        // Hardlink defense on update (Unix)
        #[cfg(unix)]
        {
            let link_path = root.join("hardlink-copy.md");
            fs::hard_link(
                store.root().join("release-flow").join("SKILL.md"),
                &link_path,
            )
            .unwrap();
            let err = store
                .update("release-flow", "d", "b")
                .await
                .expect_err("hardlinked update must fail");
            assert!(err.contains("hard-linked"));
            let _ = fs::remove_file(&link_path);
        }

        // Delete succeeds once, second delete fails
        store.delete("release-flow").await.expect("delete");
        assert!(store.delete("release-flow").await.is_err());

        // Secrets in description and body are redacted on both create and update.
        store
            .create(
                "secret-test",
                "Uses Bearer YWJjZGVmZ2hpamtsbW5vcA==",
                "Export ANTHROPIC_API_KEY=sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456",
            )
            .await
            .expect("create redacted");
        let raw = fs::read_to_string(store.root().join("secret-test").join("SKILL.md")).unwrap();
        assert!(!raw.contains("YWJjZGVmZ2hpamtsbW5vcA=="));
        assert!(!raw.contains("sk-ant-api03"));
        assert!(raw.contains("[REDACTED]"));

        let _ = fs::remove_dir_all(&root);
    }
}
