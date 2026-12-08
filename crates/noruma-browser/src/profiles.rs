//! Persistent ShardX profile management, friendly aliases, noise allowlist validation,
//! and cookie jar JSON import/export helpers.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use noruma_shardx::{GeoInfo, Profile, ProxyCheckResult, ShardX, ShardXOptions};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{BrowserError, Result};
use crate::tls::TrustedCaConfig;

/// Allowed declarative noise vector names accepted by `shardx::Profile::set_noise`.
pub const NOISE_VECTORS: [&str; 6] = [
    "canvas",
    "webgl",
    "audio",
    "client_rects",
    "sensors",
    "fonts",
];

/// Validates noise vector names so `shardx::Profile::set_noise` can never panic.
pub fn validate_noise_vectors(vectors: &[String]) -> Result<Vec<&str>> {
    let mut out = Vec::with_capacity(vectors.len());
    for raw in vectors {
        let trimmed = raw.trim();
        let Some(&canonical) = NOISE_VECTORS.iter().find(|&&v| v == trimmed) else {
            return Err(BrowserError::InvalidInput(format!(
                "unknown noise vector {raw:?}; allowed: {}",
                NOISE_VECTORS.join(", ")
            )));
        };
        if !out.contains(&canonical) {
            out.push(canonical);
        }
    }
    Ok(out)
}

/// Validates a human-friendly profile alias name.
pub fn validate_alias(alias: &str) -> Result<&str> {
    let trimmed = alias.trim();
    if trimmed.is_empty() {
        return Err(BrowserError::InvalidInput(
            "profile alias cannot be empty".into(),
        ));
    }
    if trimmed.len() > 64 {
        return Err(BrowserError::InvalidInput(
            "profile alias must be at most 64 characters".into(),
        ));
    }
    if trimmed.starts_with('.') || trimmed.contains("..") {
        return Err(BrowserError::InvalidInput(format!(
            "invalid profile alias {alias:?}"
        )));
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(BrowserError::InvalidInput(format!(
            "profile alias {alias:?} may contain only ASCII letters, digits, '-', '_', '.'"
        )));
    }
    Ok(trimmed)
}

/// Summary metadata for a saved or running browser profile.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProfileSummary {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub platform: String,
    pub mobile: bool,
    pub user_data_dir: PathBuf,
    pub running: bool,
    pub active: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proxy: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proxy_udp_ms: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quic_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub webrtc_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geo: Option<GeoInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trusted_ca: Option<TrustedCaConfig>,
}

/// Noruma-managed sidecar settings stored next to ShardX's `profile.json`
/// (`<profiles_dir>/<id>/noruma_config.json`) without polluting the fingerprint JSON.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct ProfileNorumaConfig {
    #[serde(skip_serializing_if = "TrustedCaConfig::is_empty")]
    trusted_ca: TrustedCaConfig,
}

/// Resolves the default directory for persistent noruma browser profiles.
#[must_use]
pub fn default_profiles_dir() -> PathBuf {
    if let Ok(home) = std::env::var("NORUMA_HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join("browser").join("profiles");
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".noruma")
        .join("browser")
        .join("profiles")
}

/// Manages persistent ShardX profiles and friendly aliases under `profiles_dir`.
pub struct ProfileStore {
    cache_dir: Option<PathBuf>,
    profiles_dir: PathBuf,
    sdk: Mutex<Option<Arc<ShardX>>>,
    alias_lock: Mutex<()>,
}

impl std::fmt::Debug for ProfileStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProfileStore")
            .field("cache_dir", &self.cache_dir)
            .field("profiles_dir", &self.profiles_dir)
            .finish()
    }
}

impl ProfileStore {
    /// Creates a store rooted at `profiles_dir` (or [`default_profiles_dir()`]).
    #[must_use]
    pub fn new(cache_dir: Option<PathBuf>, profiles_dir: Option<PathBuf>) -> Self {
        Self {
            cache_dir,
            profiles_dir: profiles_dir.unwrap_or_else(default_profiles_dir),
            sdk: Mutex::new(None),
            alias_lock: Mutex::new(()),
        }
    }

    /// Root directory containing saved profile folders and `aliases.json`.
    #[must_use]
    pub fn profiles_dir(&self) -> &Path {
        &self.profiles_dir
    }

    /// Returns (or lazily initializes) the underlying [`ShardX`] SDK instance.
    pub fn sdk(&self) -> Result<Arc<ShardX>> {
        let mut guard = self
            .sdk
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = guard.as_ref() {
            return Ok(Arc::clone(existing));
        }
        let sdk = ShardX::new(ShardXOptions {
            cache_dir: self.cache_dir.clone(),
            profiles_dir: Some(self.profiles_dir.clone()),
            progress: None,
        })
        .map_err(|e| BrowserError::ShardX(e.to_string()))?;
        let arc = Arc::new(sdk);
        *guard = Some(Arc::clone(&arc));
        Ok(arc)
    }

    fn aliases_path(&self) -> PathBuf {
        self.profiles_dir.join("aliases.json")
    }

    /// Loads `alias -> profile_id` map from disk.
    pub fn load_aliases(&self) -> Result<BTreeMap<String, String>> {
        let _guard = self
            .alias_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.load_aliases_unlocked()
    }

    fn load_aliases_unlocked(&self) -> Result<BTreeMap<String, String>> {
        let path = self.aliases_path();
        if !path.exists() {
            return Ok(BTreeMap::new());
        }
        let raw = fs::read_to_string(&path)?;
        if raw.trim().is_empty() {
            return Ok(BTreeMap::new());
        }
        Ok(serde_json::from_str(&raw)?)
    }

    fn save_aliases_unlocked(&self, aliases: &BTreeMap<String, String>) -> Result<()> {
        fs::create_dir_all(&self.profiles_dir)?;
        let path = self.aliases_path();
        let tmp = self
            .profiles_dir
            .join(format!(".aliases.json.tmp.{}", std::process::id()));
        let bytes = serde_json::to_vec_pretty(aliases)?;
        write_private(&tmp, &bytes)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }

    /// Assigns a friendly alias to a saved profile `id`, ensuring uniqueness.
    pub fn set_alias(&self, alias: &str, id: &str) -> Result<()> {
        let clean = validate_alias(alias)?;
        let _guard = self
            .alias_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut aliases = self.load_aliases_unlocked()?;
        if let Some(existing_id) = aliases.get(clean)
            && existing_id != id
        {
            return Err(BrowserError::InvalidInput(format!(
                "profile alias {clean:?} is already assigned to profile {existing_id}"
            )));
        }
        aliases.retain(|_, v| v != id);
        aliases.insert(clean.to_owned(), id.to_owned());
        self.save_aliases_unlocked(&aliases)
    }

    /// Removes any alias pointing to `id`.
    pub fn remove_alias_for_id(&self, id: &str) -> Result<()> {
        let _guard = self
            .alias_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut aliases = self.load_aliases_unlocked()?;
        let before = aliases.len();
        aliases.retain(|_, v| v != id);
        if aliases.len() != before {
            self.save_aliases_unlocked(&aliases)?;
        }
        Ok(())
    }

    /// Resolves either a friendly alias or a saved profile ID into `(id, Option<alias>)`.
    pub fn resolve_name_or_id(&self, name_or_id: &str) -> Result<(String, Option<String>)> {
        let key = name_or_id.trim();
        if key.is_empty() {
            return Err(BrowserError::InvalidInput(
                "profile name or id cannot be empty".into(),
            ));
        }
        let aliases = self.load_aliases()?;
        if let Some(id) = aliases.get(key) {
            return Ok((id.clone(), Some(key.to_owned())));
        }
        let alias = aliases
            .iter()
            .find_map(|(a, id)| (id == key).then(|| a.clone()));
        Ok((key.to_owned(), alias))
    }

    /// Returns the reverse alias lookup (`id -> alias`).
    pub fn reverse_aliases(&self) -> Result<BTreeMap<String, String>> {
        let aliases = self.load_aliases()?;
        Ok(aliases.into_iter().map(|(a, id)| (id, a)).collect())
    }

    /// Lists bundled ShardX fingerprint templates (optionally filtered by platform substring).
    pub async fn list_templates(&self, platform: Option<&str>) -> Result<Vec<String>> {
        let sdk = self.sdk()?;
        sdk.list_profiles(platform)
            .await
            .map_err(|e| BrowserError::ShardX(e.to_string()))
    }

    /// Probes a proxy URL via ShardX (SOCKS5 UDP RTT, GeoIP, QUIC/WebRTC recommendation).
    pub async fn check_proxy(&self, proxy_url: &str) -> Result<ProxyCheckResult> {
        let sdk = self.sdk()?;
        sdk.check_proxy(proxy_url)
            .await
            .map_err(|e| BrowserError::ShardX(e.to_string()))
    }

    /// Creates and persists a new ShardX profile on disk.
    pub async fn create_profile(
        &self,
        name: Option<&str>,
        template: Option<&str>,
        platform: Option<&str>,
        refresh_rate: Option<u32>,
        noise: Option<&[String]>,
        overrides: Option<Value>,
    ) -> Result<(Profile, Option<String>)> {
        let clean_alias = match name {
            Some(n) => Some(validate_alias(n)?.to_owned()),
            None => None,
        };
        if let Some(ref alias) = clean_alias {
            let existing = self.load_aliases()?;
            if existing.contains_key(alias) {
                return Err(BrowserError::InvalidInput(format!(
                    "profile alias {alias:?} already exists"
                )));
            }
        }
        if let Some(hz) = refresh_rate
            && !(24..=480).contains(&hz)
        {
            return Err(BrowserError::InvalidInput(format!(
                "refresh_rate must be between 24 and 480, got {hz}"
            )));
        }
        let validated_noise = match noise {
            Some(v) => Some(validate_noise_vectors(v)?),
            None => None,
        };

        let sdk = self.sdk()?;
        let picked_template = if template.is_some() {
            template.map(str::to_owned)
        } else if let Some(plat) = platform {
            let picked = sdk
                .random_profile(Some(plat))
                .await
                .map_err(|e| BrowserError::ShardX(e.to_string()))?;
            Some(picked.id)
        } else {
            None
        };

        let mut profile = sdk
            .create_profile_with(picked_template.as_deref(), refresh_rate)
            .await
            .map_err(|e| BrowserError::ShardX(e.to_string()))?;

        let saved_id = profile.id.clone();
        if let Some(ov) = overrides {
            profile = profile.with_override(ov);
            // Keep the folder identity stable even if `overrides` contained a `"name"` key.
            profile.id = saved_id;
        }
        if let Some(vecs) = validated_noise {
            profile.set_noise(&vecs);
        }
        sdk.save_profile(&profile)
            .map_err(|e| BrowserError::ShardX(e.to_string()))?;

        if let Some(ref alias) = clean_alias {
            self.set_alias(alias, &profile.id)?;
        }

        Ok((profile, clean_alias))
    }

    /// Saves a pre-constructed [`Profile`] (used by tests and custom configs) with optional alias.
    pub fn save_custom_profile(
        &self,
        profile: &Profile,
        alias: Option<&str>,
    ) -> Result<Option<String>> {
        let clean_alias = match alias {
            Some(n) => Some(validate_alias(n)?.to_owned()),
            None => None,
        };
        let sdk = self.sdk()?;
        sdk.save_profile(profile)
            .map_err(|e| BrowserError::ShardX(e.to_string()))?;
        if let Some(ref a) = clean_alias {
            self.set_alias(a, &profile.id)?;
        }
        Ok(clean_alias)
    }

    /// Opens a saved profile by alias or ID.
    pub fn open_profile(&self, name_or_id: &str) -> Result<(Profile, Option<String>)> {
        let (id, alias) = self.resolve_name_or_id(name_or_id)?;
        let sdk = self.sdk()?;
        let profile = sdk
            .open_profile(&id)
            .map_err(|_| BrowserError::ProfileNotFound(name_or_id.to_owned()))?;
        Ok((profile, alias))
    }

    /// Lists all saved profiles along with their aliases.
    pub fn list_saved(&self) -> Result<Vec<(Profile, Option<String>)>> {
        let sdk = self.sdk()?;
        let rev = self.reverse_aliases()?;
        let ids = sdk
            .list_saved_profiles()
            .map_err(|e| BrowserError::ShardX(e.to_string()))?;
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Ok(profile) = sdk.open_profile(&id) {
                let alias = rev.get(&id).cloned();
                out.push((profile, alias));
            }
        }
        Ok(out)
    }

    /// Updates declarative noise vectors, config overrides, and/or alias on a saved profile.
    pub fn update_profile(
        &self,
        name_or_id: &str,
        noise: Option<&[String]>,
        overrides: Option<Value>,
        new_name: Option<&str>,
    ) -> Result<(Profile, Option<String>)> {
        let validated_noise = match noise {
            Some(v) => Some(validate_noise_vectors(v)?),
            None => None,
        };
        let clean_new_name = match new_name {
            Some(n) => Some(validate_alias(n)?.to_owned()),
            None => None,
        };

        let (mut profile, mut alias) = self.open_profile(name_or_id)?;
        let saved_id = profile.id.clone();
        if let Some(ov) = overrides {
            profile = profile.with_override(ov);
            profile.id = saved_id;
        }
        if let Some(vecs) = validated_noise {
            profile.set_noise(&vecs);
        }
        let sdk = self.sdk()?;
        sdk.save_profile(&profile)
            .map_err(|e| BrowserError::ShardX(e.to_string()))?;
        if let Some(new_alias) = clean_new_name {
            self.set_alias(&new_alias, &profile.id)?;
            alias = Some(new_alias);
        }
        Ok((profile, alias))
    }

    /// Deletes a saved profile directory and removes its alias.
    pub fn delete_profile(&self, name_or_id: &str) -> Result<String> {
        let (id, _) = self.resolve_name_or_id(name_or_id)?;
        let sdk = self.sdk()?;
        // Verify it exists before deleting so callers get a clear error on typos.
        sdk.open_profile(&id)
            .map_err(|_| BrowserError::ProfileNotFound(name_or_id.to_owned()))?;
        sdk.delete_profile(&id)
            .map_err(|e| BrowserError::ShardX(e.to_string()))?;
        self.remove_alias_for_id(&id)?;
        Ok(id)
    }

    /// Returns the persistent Chromium `user_data_dir` path for a saved profile ID.
    #[must_use]
    pub fn profile_dir(&self, id: &str) -> PathBuf {
        self.profiles_dir.join(id)
    }

    fn noruma_config_path(&self, id: &str) -> PathBuf {
        self.profile_dir(id).join("noruma_config.json")
    }

    /// Loads per-profile [`TrustedCaConfig`] sidecar metadata (empty if unset).
    pub fn load_profile_trusted_ca(&self, id: &str) -> Result<TrustedCaConfig> {
        let path = self.noruma_config_path(id);
        if !path.exists() {
            return Ok(TrustedCaConfig::default());
        }
        let raw = read_profile_file(&path)?;
        if raw.trim().is_empty() {
            return Ok(TrustedCaConfig::default());
        }
        let cfg: ProfileNorumaConfig = serde_json::from_str(&raw)?;
        Ok(cfg.trusted_ca)
    }

    /// Saves (or clears, when empty) per-profile [`TrustedCaConfig`] sidecar metadata.
    pub fn save_profile_trusted_ca(&self, id: &str, trusted_ca: &TrustedCaConfig) -> Result<()> {
        let path = self.noruma_config_path(id);
        if trusted_ca.is_empty() {
            if path.exists() {
                fs::remove_file(&path)?;
            }
            return Ok(());
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let meta = ProfileNorumaConfig {
            trusted_ca: trusted_ca.clone(),
        };
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        write_private(&tmp, &serde_json::to_vec_pretty(&meta)?)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }
}

/// Largest profile metadata file [`read_profile_file`] reads.
const PROFILE_FILE_MAX: u64 = 8 << 20;

/// Reads a file in a profile folder, which may belong to the engine's user: a symlink, a hard
/// link, anything but a regular file, or more than 8 MiB is refused rather than followed, blocked
/// on, or read without end.
pub(crate) fn read_profile_file(path: &Path) -> std::io::Result<String> {
    use std::io::Read as _;
    let mut open = OpenOptions::new();
    open.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // The flag bits fit a C int; `custom_flags` takes one.
        #[expect(clippy::cast_possible_wrap)]
        let flags = (rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32;
        open.custom_flags(flags);
    }
    let file = open.open(path)?;
    let meta = file.metadata()?;
    #[cfg(unix)]
    let shared = {
        use std::os::unix::fs::MetadataExt as _;
        meta.nlink() > 1
    };
    #[cfg(not(unix))]
    let shared = false;
    if !meta.is_file() || shared || meta.len() > PROFILE_FILE_MAX {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{} is not a plain file of at most 8 MiB", path.display()),
        ));
    }
    let mut text = String::new();
    file.take(PROFILE_FILE_MAX + 1).read_to_string(&mut text)?;
    if text.len() as u64 > PROFILE_FILE_MAX {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{} grew past 8 MiB while read", path.display()),
        ));
    }
    Ok(text)
}

/// Removes a symlink or a hard-linked file at `path`, so the write that follows creates a file of
/// its own instead of writing through the link (the profile folder may belong to the engine's
/// user). A missing path is fine.
pub(crate) fn clear_for_write(path: &Path) -> std::io::Result<()> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    #[cfg(unix)]
    let shared = {
        use std::os::unix::fs::MetadataExt as _;
        meta.is_file() && meta.nlink() > 1
    };
    #[cfg(not(unix))]
    let shared = false;
    if meta.file_type().is_symlink() || shared {
        fs::remove_file(path)?;
    }
    Ok(())
}

/// Writes `bytes` to `path` readable by the owner only (`0600` on Unix, also when the file
/// already existed with wider permissions), after [`clear_for_write`].
fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    clear_for_write(path)?;
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
        let f = opts.mode(0o600).open(path)?;
        f.set_permissions(fs::Permissions::from_mode(0o600))?;
        (&f).write_all(bytes)
    }
    #[cfg(not(unix))]
    {
        opts.open(path)?.write_all(bytes)
    }
}

// ---------------------------------------------------------------- Cookie jar JSON helpers

/// Normalizes a cookie array or `{ "cookies": [...] }` object (EditThisCookie, Playwright, or CDP)
/// into CDP `Network.CookieParam` JSON objects accepted by `Storage.setCookies` / `Network.setCookies`.
pub fn normalize_import_cookies(value: &Value) -> Result<Vec<Value>> {
    let raw_list = match value {
        Value::Array(arr) => arr,
        Value::Object(obj) => match obj.get("cookies") {
            Some(Value::Array(arr)) => arr,
            _ => {
                return Err(BrowserError::InvalidInput(
                    "cookies payload must be a JSON array or an object with a `cookies` array"
                        .into(),
                ));
            }
        },
        _ => {
            return Err(BrowserError::InvalidInput(
                "cookies payload must be a JSON array or an object with a `cookies` array".into(),
            ));
        }
    };

    let mut out = Vec::with_capacity(raw_list.len());
    for (idx, item) in raw_list.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(BrowserError::InvalidInput(format!(
                "cookie entry [{idx}] must be a JSON object"
            )));
        };
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            return Err(BrowserError::InvalidInput(format!(
                "cookie entry [{idx}] missing string `name`"
            )));
        };
        let Some(val) = obj.get("value").and_then(Value::as_str) else {
            return Err(BrowserError::InvalidInput(format!(
                "cookie entry [{idx}] missing string `value`"
            )));
        };

        let mut c = Map::new();
        c.insert("name".into(), Value::String(name.to_owned()));
        c.insert("value".into(), Value::String(val.to_owned()));

        if let Some(url) = obj
            .get("url")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            c.insert("url".into(), Value::String(url.to_owned()));
        }
        if let Some(domain) = obj
            .get("domain")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            c.insert("domain".into(), Value::String(domain.to_owned()));
        }
        if let Some(path) = obj
            .get("path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            c.insert("path".into(), Value::String(path.to_owned()));
        }
        if let Some(secure) = obj.get("secure").and_then(Value::as_bool) {
            c.insert("secure".into(), Value::Bool(secure));
        }
        if let Some(http_only) = obj.get("httpOnly").and_then(Value::as_bool) {
            c.insert("httpOnly".into(), Value::Bool(http_only));
        }
        if let Some(raw_ss) = obj.get("sameSite").and_then(Value::as_str)
            && let Some(norm_ss) = normalize_same_site(raw_ss)
        {
            c.insert("sameSite".into(), Value::String(norm_ss.to_owned()));
        }
        let expires = obj
            .get("expires")
            .or_else(|| obj.get("expirationDate"))
            .and_then(Value::as_f64);
        if let Some(exp) = expires
            && exp > 0.0
        {
            c.insert("expires".into(), Value::from(exp));
        }
        out.push(Value::Object(c));
    }
    Ok(out)
}

fn normalize_same_site(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "strict" => Some("Strict"),
        "lax" => Some("Lax"),
        "none" | "no_restriction" => Some("None"),
        _ => None,
    }
}

/// Writes sensitive JSON (such as exported cookies) with restrictive permissions (`0600` on Unix).
pub fn write_secret_json(path: &Path, value: &Value) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let bytes = serde_json::to_vec_pretty(value)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        f.set_permissions(fs::Permissions::from_mode(0o600))?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    Ok(())
}

/// Reads and normalizes a cookie JSON file from disk.
pub fn read_cookies_file(path: &Path) -> Result<Vec<Value>> {
    let raw = fs::read_to_string(path)?;
    let parsed: Value = serde_json::from_str(&raw)?;
    normalize_import_cookies(&parsed)
}

#[cfg(all(test, unix))]
mod read_profile_file_tests {
    use std::fs;
    use std::path::Path;

    use super::{read_profile_file, write_private};

    #[test]
    fn write_private_leaves_owner_only_file() {
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
        let dir = std::env::temp_dir().join(format!("noruma-write-private-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let fresh = dir.join("aliases.json");
        write_private(&fresh, b"{}").unwrap();
        assert_eq!(fs::metadata(&fresh).unwrap().mode() & 0o777, 0o600);
        let existing = dir.join("old.json");
        fs::write(&existing, "old").unwrap();
        fs::set_permissions(&existing, fs::Permissions::from_mode(0o644)).unwrap();
        write_private(&existing, b"{}").unwrap();
        assert_eq!(fs::metadata(&existing).unwrap().mode() & 0o777, 0o600);
        assert_eq!(fs::read_to_string(&existing).unwrap(), "{}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn links_and_special_files_are_refused() {
        let dir = std::env::temp_dir().join(format!("noruma-read-profile-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let outside = dir.join("outside.json");
        fs::write(&outside, "{}").unwrap();
        let sym = dir.join("noruma_config.json");
        std::os::unix::fs::symlink(&outside, &sym).unwrap();
        assert!(read_profile_file(&sym).is_err());
        let hard = dir.join("hard.json");
        fs::hard_link(&outside, &hard).unwrap();
        assert!(read_profile_file(&hard).is_err());
        assert!(read_profile_file(Path::new("/dev/zero")).is_err());
        fs::remove_file(&hard).unwrap();
        assert_eq!(read_profile_file(&outside).unwrap(), "{}");
        let _ = fs::remove_dir_all(&dir);
    }
}
