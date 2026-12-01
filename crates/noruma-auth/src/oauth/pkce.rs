//! PKCE (S256) verifier, challenge, and OAuth state generation.

use base64::Engine as _;
use sha2::{Digest as _, Sha256};

/// PKCE verifier + S256 challenge + random state token.
#[derive(Clone, Debug)]
pub struct Pkce {
    pub verifier: String,
    pub challenge: String,
    pub state: String,
}

impl Pkce {
    /// Generates 96 random bytes base64url verifier, S256 challenge, and 16-byte hex state.
    pub fn generate() -> Result<Pkce, String> {
        let mut verifier_bytes = [0u8; 96];
        getrandom::fill(&mut verifier_bytes).map_err(|e| format!("pkce random: {e}"))?;
        let verifier = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(verifier_bytes);

        let mut h = Sha256::new();
        h.update(verifier.as_bytes());
        let challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(h.finalize());

        let mut state_bytes = [0u8; 16];
        getrandom::fill(&mut state_bytes).map_err(|e| format!("state random: {e}"))?;
        let mut state = String::with_capacity(32);
        for b in state_bytes {
            use std::fmt::Write as _;
            let _ = write!(state, "{b:02x}");
        }

        Ok(Pkce {
            verifier,
            challenge,
            state,
        })
    }
}
