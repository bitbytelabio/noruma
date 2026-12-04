//! Gateway bearer token persistence (`$NORUMA_HOME/auth-gateway.token`) and constant-time comparison.

use std::fs;
use std::io::Write as _;
use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};

use base64::Engine as _;
use sha2::{Digest as _, Sha256};
use subtle::ConstantTimeEq as _;

use crate::error::{GatewayError, Result};

/// Filename inside `$NORUMA_HOME` holding the unscoped gateway bearer token.
pub const TOKEN_FILE_NAME: &str = "auth-gateway.token";

/// Path to the gateway token file inside `home`.
pub fn token_path(home: &Path) -> PathBuf {
    home.join(TOKEN_FILE_NAME)
}

/// Generates 32 cryptographically random bytes encoded as unpadded base64url.
pub fn generate_token() -> Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes)?;
    Ok(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes))
}

/// Lowercase 64-character hex SHA-256 digest of `token`.
pub fn sha256_hex(token: &str) -> String {
    let digest = Sha256::digest(token.as_bytes());
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Constant-time string comparison resistant to length and byte-position timing leaks.
pub fn constant_time_eq(a: &str, b: &str) -> bool {
    let ha = Sha256::digest(a.as_bytes());
    let hb = Sha256::digest(b.as_bytes());
    let hash_eq: bool = ha.ct_eq(&hb).into();
    let raw_eq: bool = a.as_bytes().ct_eq(b.as_bytes()).into();
    hash_eq && raw_eq
}

/// Loads the existing gateway token from `home/auth-gateway.token`, or creates a new one atomically
/// using `O_EXCL` and mode `0600`. When `regenerate` is true, atomically replaces the file.
pub fn load_or_create(home: &Path, regenerate: bool) -> Result<String> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(home)
        .map_err(|e| GatewayError::io(format!("create home {}", home.display()), e))?;
    let _ = fs::set_permissions(home, fs::Permissions::from_mode(0o700));

    let path = token_path(home);
    if !regenerate && path.exists() {
        let existing = read_existing(&path)?;
        if !existing.is_empty() {
            return Ok(existing);
        }
    }

    let token = generate_token()?;
    if !regenerate {
        match write_exclusive(&path, &token) {
            Ok(()) => return Ok(token),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let existing = read_existing(&path)?;
                if !existing.is_empty() {
                    return Ok(existing);
                }
            }
            Err(e) => return Err(GatewayError::io(format!("create {}", path.display()), e)),
        }
    }

    let tmp_path = home.join(format!("{TOKEN_FILE_NAME}.{}.tmp", uuid::Uuid::new_v4()));
    write_exclusive(&tmp_path, &token)
        .map_err(|e| GatewayError::io(format!("create temp token {}", tmp_path.display()), e))?;
    if let Err(e) = fs::rename(&tmp_path, &path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(GatewayError::io(format!("replace {}", path.display()), e));
    }
    let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
    Ok(token)
}

fn read_existing(path: &Path) -> Result<String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| GatewayError::io(format!("read {}", path.display()), e))?;
    Ok(raw.trim().to_owned())
}

fn write_exclusive(path: &Path, token: &str) -> std::io::Result<()> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    f.write_all(token.as_bytes())?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_creation_is_0600_and_idempotent() {
        let dir = std::env::temp_dir().join(format!("noruma-gw-tok-{}", uuid::Uuid::new_v4()));
        let t1 = load_or_create(&dir, false).expect("create");
        assert!(t1.len() >= 43);
        let t2 = load_or_create(&dir, false).expect("reload");
        assert_eq!(t1, t2);
        let mode = fs::metadata(token_path(&dir))
            .expect("meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);

        let t3 = load_or_create(&dir, true).expect("regen");
        assert_ne!(t1, t3);
        assert!(constant_time_eq(&t3, &t3));
        assert!(!constant_time_eq(&t1, &t3));
        assert_eq!(sha256_hex("abc").len(), 64);

        let _ = fs::remove_dir_all(&dir);
    }
}
