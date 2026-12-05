//! PKCE (S256) verifier, challenge, and OAuth state generation.

use base64::Engine as _;
use sha2::{Digest as _, Sha256};

use crate::error::{AuthError, Result};

/// PKCE verifier + S256 challenge + random state token.
#[derive(Clone, Debug)]
pub struct Pkce {
    pub verifier: String,
    pub challenge: String,
    pub state: String,
}

impl Pkce {
    /// Generates 96 random bytes base64url verifier, S256 challenge, and 16-byte hex state.
    pub fn generate() -> Result<Pkce> {
        let mut verifier_bytes = [0u8; 96];
        getrandom::fill(&mut verifier_bytes)
            .map_err(|e| AuthError::oauth(format!("pkce random: {e}")))?;
        let verifier = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(verifier_bytes);

        let mut h = Sha256::new();
        h.update(verifier.as_bytes());
        let challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(h.finalize());

        Ok(Pkce {
            verifier,
            challenge,
            state: random_hex::<16>()?,
        })
    }
}

/// `N` random bytes as lowercase hex.
pub(crate) fn random_hex<const N: usize>() -> Result<String> {
    use std::fmt::Write as _;

    let mut bytes = [0u8; N];
    getrandom::fill(&mut bytes).map_err(|e| AuthError::oauth(format!("random: {e}")))?;
    let mut out = String::with_capacity(N * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_verifier_challenge_and_state() {
        let p = Pkce::generate().unwrap();
        assert_eq!(p.verifier.len(), 128);
        assert!(
            p.verifier
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        );
        let expected = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(Sha256::digest(p.verifier.as_bytes()));
        assert_eq!(p.challenge, expected);
        assert_eq!(p.state.len(), 32);
        assert!(
            p.state
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        );

        let q = Pkce::generate().unwrap();
        assert_ne!(p.verifier, q.verifier);
        assert_ne!(p.state, q.state);
    }
}
