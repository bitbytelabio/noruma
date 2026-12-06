//! Trusted CA & MITM proxy TLS configuration for `noruma-browser`.
//!
//! Supports PEM certificate bundles, raw DER X.509 certificates (e.g. Burp `.der`),
//! `PUBLIC KEY` SPKI PEMs, and pre-computed Chromium SPKI SHA-256 Base64 pins.
//!
//! Translates configured CAs into:
//! - Chromium `--ignore-certificate-errors-spki-list=<base64-sha256-spki,...>` (scoped to
//!   the configured CAs without modifying the host OS trust store),
//! - Optional `--ignore-certificate-errors` + CDP `Security.setIgnoreCertificateErrors`
//!   when `ignore_cert_errors` is explicitly enabled,
//! - Custom `rustls` / `reqwest` root certificates for `https://` and `wss://` remote CDP
//!   endpoints.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, RootCertStore, SignatureScheme};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use tokio_tungstenite::Connector;

use crate::error::{BrowserError, Result};

const SPKI_FLAG_PREFIX: &str = "--ignore-certificate-errors-spki-list=";
const IGNORE_CERT_FLAG: &str = "--ignore-certificate-errors";

/// Declarative trusted-CA configuration for MITM proxies (mitmproxy, Burp, Caido, Charles,
/// internal corporate CAs, etc.).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrustedCaConfig {
    /// Filesystem paths to PEM certificate bundles, `PUBLIC KEY` PEMs, or raw DER `.der`/`.crt`
    /// CA certificates. Supports leading `~/` expansion and relative paths against `working_dir`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cert_paths: Vec<PathBuf>,
    /// Inline PEM certificate or `PUBLIC KEY` strings.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cert_pems: Vec<String>,
    /// Pre-computed Base64-encoded SHA-256 SPKI pins (44-char base64, optional `sha256/` prefix).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub spki_hashes: Vec<String>,
    /// Blanket certificate-error bypass (`--ignore-certificate-errors` + CDP
    /// `Security.setIgnoreCertificateErrors`). Useful when a MITM proxy presents dynamic leaf
    /// certs without including the root CA in the TLS handshake chain.
    #[serde(skip_serializing_if = "is_false")]
    pub ignore_cert_errors: bool,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(b: &bool) -> bool {
    !*b
}

impl TrustedCaConfig {
    /// Builds a config trusting a single CA certificate file (PEM or DER).
    #[must_use]
    pub fn from_cert_file(path: impl Into<PathBuf>) -> Self {
        Self {
            cert_paths: vec![path.into()],
            ..Self::default()
        }
    }

    /// Builds a config trusting an inline PEM certificate or bundle.
    #[must_use]
    pub fn from_pem(pem: impl Into<String>) -> Self {
        Self {
            cert_pems: vec![pem.into()],
            ..Self::default()
        }
    }

    /// Builds a config from pre-computed Base64 SHA-256 SPKI hashes.
    #[must_use]
    pub fn from_spki_hashes(hashes: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            spki_hashes: hashes.into_iter().map(Into::into).collect(),
            ..Self::default()
        }
    }

    /// Returns `true` when no custom CA certificates, SPKI pins, or bypass flags are set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cert_paths.is_empty()
            && self.cert_pems.is_empty()
            && self.spki_hashes.is_empty()
            && !self.ignore_cert_errors
    }

    /// Merges `other` on top of `self`, preserving order and deduplicating entries.
    #[must_use]
    pub fn merge(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for p in &other.cert_paths {
            if !out.cert_paths.contains(p) {
                out.cert_paths.push(p.clone());
            }
        }
        for pem in &other.cert_pems {
            if !out.cert_pems.contains(pem) {
                out.cert_pems.push(pem.clone());
            }
        }
        for hash in &other.spki_hashes {
            if !out.spki_hashes.contains(hash) {
                out.spki_hashes.push(hash.clone());
            }
        }
        out.ignore_cert_errors = out.ignore_cert_errors || other.ignore_cert_errors;
        out
    }

    /// Resolves and validates all configured certificate files, inline PEMs, and SPKI pins.
    pub fn resolve(&self, working_dir: Option<&Path>) -> Result<ResolvedTrustedCa> {
        let mut resolved = ResolvedTrustedCa {
            cert_ders: Vec::new(),
            pem_blocks: Vec::new(),
            spki_hashes: Vec::new(),
            ignore_cert_errors: self.ignore_cert_errors,
        };

        for raw_path in &self.cert_paths {
            let path = expand_and_resolve_path(raw_path, working_dir);
            let bytes = fs::read(&path).map_err(|e| {
                BrowserError::InvalidInput(format!(
                    "cannot read trusted CA file {}: {e}",
                    path.display()
                ))
            })?;
            parse_cert_input(&bytes, &path.display().to_string(), &mut resolved)?;
        }

        for (idx, pem) in self.cert_pems.iter().enumerate() {
            if pem.trim().is_empty() {
                continue;
            }
            parse_cert_input(
                pem.as_bytes(),
                &format!("inline trusted_ca_pem[{idx}]"),
                &mut resolved,
            )?;
        }

        for raw_hash in &self.spki_hashes {
            let clean = validate_spki_hash(raw_hash)?;
            push_unique(&mut resolved.spki_hashes, clean);
        }

        Ok(resolved)
    }
}

/// Validated, parsed CA material ready to inject into Chromium launch args, env, and TLS clients.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResolvedTrustedCa {
    /// Parsed X.509 certificate DER payloads (suitable for `rustls` / `reqwest` root stores).
    pub cert_ders: Vec<Vec<u8>>,
    /// Normalized `-----BEGIN CERTIFICATE-----` PEM blocks.
    pub pem_blocks: Vec<String>,
    /// Canonical Base64-encoded SHA-256 SPKI hashes for Chromium `--ignore-certificate-errors-spki-list`.
    pub spki_hashes: Vec<String>,
    /// Whether blanket certificate-error bypass is enabled.
    pub ignore_cert_errors: bool,
}

/// Ensures a process-wide `rustls` crypto provider is installed (needed when both `aws-lc-rs`
/// and `ring` are present in the dependency graph and `tokio-tungstenite` builds a default TLS config).
pub(crate) fn ensure_rustls_crypto_provider() {
    if rustls::crypto::CryptoProvider::get_default().is_none() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    }
}

impl ResolvedTrustedCa {
    /// Returns `true` when there are no resolved certs, pins, or bypasses.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cert_ders.is_empty() && self.spki_hashes.is_empty() && !self.ignore_cert_errors
    }

    /// Applies `--ignore-certificate-errors-spki-list=...` and/or `--ignore-certificate-errors`
    /// onto a Chromium `extra_args` vector, cleanly merging with any existing SPKI flag.
    pub fn apply_to_launch_args(&self, extra_args: &mut Vec<String>) {
        if !self.spki_hashes.is_empty() {
            let mut merged: Vec<String> = Vec::new();
            let mut existing_idx: Option<usize> = None;
            for (idx, arg) in extra_args.iter().enumerate() {
                if let Some(rest) = arg.strip_prefix(SPKI_FLAG_PREFIX) {
                    existing_idx = Some(idx);
                    for part in rest.split(',') {
                        let trimmed = part.trim();
                        if !trimmed.is_empty() {
                            push_unique(&mut merged, trimmed.to_owned());
                        }
                    }
                }
            }
            for pin in &self.spki_hashes {
                push_unique(&mut merged, pin.clone());
            }
            let flag = format!("{SPKI_FLAG_PREFIX}{}", merged.join(","));
            if let Some(idx) = existing_idx {
                extra_args[idx] = flag;
            } else {
                extra_args.push(flag);
            }
        }
        if self.ignore_cert_errors && !extra_args.iter().any(|a| a == IGNORE_CERT_FLAG) {
            extra_args.push(IGNORE_CERT_FLAG.to_owned());
        }
    }

    /// Writes a combined PEM bundle containing all configured X.509 certificates to `path`.
    /// Returns `Ok(Some(path))` if at least one PEM certificate was written, `Ok(None)` otherwise.
    pub fn write_pem_bundle(&self, path: &Path) -> Result<Option<PathBuf>> {
        if self.pem_blocks.is_empty() {
            return Ok(None);
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut combined = String::new();
        for block in &self.pem_blocks {
            combined.push_str(block.trim());
            combined.push('\n');
        }
        crate::profiles::clear_for_write(path)?;
        fs::write(path, combined)?;
        Ok(Some(path.to_path_buf()))
    }

    /// Adds custom root certificates / insecure override to a `reqwest::ClientBuilder`.
    pub fn apply_to_reqwest(
        &self,
        mut builder: reqwest::ClientBuilder,
    ) -> Result<reqwest::ClientBuilder> {
        if self.ignore_cert_errors {
            builder = builder.danger_accept_invalid_certs(true);
        }
        for der in &self.cert_ders {
            let cert = reqwest::Certificate::from_der(der).map_err(|e| {
                BrowserError::InvalidInput(format!("invalid CA DER certificate: {e}"))
            })?;
            builder = builder.add_root_certificate(cert);
        }
        Ok(builder)
    }

    /// Builds an optional `tokio_tungstenite::Connector` for `wss://` CDP connections.
    /// Returns `Ok(None)` when default public webpki roots should be used untouched.
    pub fn tungstenite_connector(&self) -> Result<Option<Connector>> {
        if self.cert_ders.is_empty() && !self.ignore_cert_errors {
            return Ok(None);
        }
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let builder = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| BrowserError::Transport(format!("rustls config error: {e}")))?;

        let cfg = if self.ignore_cert_errors {
            builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(NoCertificateVerification))
                .with_no_client_auth()
        } else {
            let mut roots = RootCertStore::empty();
            for der in &self.cert_ders {
                roots.add(CertificateDer::from(der.clone())).map_err(|e| {
                    BrowserError::InvalidInput(format!("invalid root CA cert: {e}"))
                })?;
            }
            builder.with_root_certificates(roots).with_no_client_auth()
        };
        Ok(Some(Connector::Rustls(Arc::new(cfg))))
    }
}

/// Computes the Chromium-compatible Base64-encoded SHA-256 SPKI pin of an X.509 DER certificate.
pub fn spki_hash_from_x509_der(der: &[u8]) -> Result<String> {
    let spki = extract_spki_from_x509_der(der)?;
    Ok(spki_sha256_base64(spki))
}

/// Validates and canonicalizes a Base64-encoded SHA-256 SPKI pin (accepting an optional `sha256/` prefix).
pub fn validate_spki_hash(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let b64 = trimmed
        .strip_prefix("sha256//")
        .or_else(|| trimmed.strip_prefix("sha256/"))
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed);
    let bytes = BASE64.decode(b64).map_err(|e| {
        BrowserError::InvalidInput(format!("invalid SPKI SHA-256 base64 hash {raw:?}: {e}"))
    })?;
    if bytes.len() != 32 {
        return Err(BrowserError::InvalidInput(format!(
            "SPKI SHA-256 hash {raw:?} decoded to {} bytes, expected 32",
            bytes.len()
        )));
    }
    Ok(BASE64.encode(bytes))
}

fn spki_sha256_base64(spki_der: &[u8]) -> String {
    let digest = Sha256::digest(spki_der);
    BASE64.encode(digest)
}

fn parse_cert_input(bytes: &[u8], label: &str, out: &mut ResolvedTrustedCa) -> Result<()> {
    if let Ok(text) = std::str::from_utf8(bytes)
        && text.contains("-----BEGIN ")
    {
        let mut found = 0usize;
        let mut rest = text;
        while let Some(start_idx) = rest.find("-----BEGIN ") {
            let after_begin = &rest[start_idx + "-----BEGIN ".len()..];
            let Some(hdr_end) = after_begin.find("-----") else {
                break;
            };
            let pem_type = after_begin[..hdr_end].trim();
            let body_start = &after_begin[hdr_end + "-----".len()..];
            let end_marker = format!("-----END {pem_type}-----");
            let Some(end_idx) = body_start.find(&end_marker) else {
                return Err(BrowserError::InvalidInput(format!(
                    "{label}: unterminated PEM block {pem_type:?}"
                )));
            };
            let body = &body_start[..end_idx];
            rest = &body_start[end_idx + end_marker.len()..];

            let compact: String = body.chars().filter(|c| !c.is_whitespace()).collect();
            match pem_type {
                "CERTIFICATE" | "TRUSTED CERTIFICATE" | "X509 CERTIFICATE" => {
                    let der = BASE64.decode(&compact).map_err(|e| {
                        BrowserError::InvalidInput(format!("{label}: invalid certificate PEM: {e}"))
                    })?;
                    let pin = spki_hash_from_x509_der(&der).map_err(|e| {
                        BrowserError::InvalidInput(format!(
                            "{label}: invalid X.509 certificate: {e}"
                        ))
                    })?;
                    push_unique(&mut out.spki_hashes, pin);
                    if !out.cert_ders.contains(&der) {
                        out.pem_blocks.push(encode_pem_cert(&der));
                        out.cert_ders.push(der);
                    }
                    found += 1;
                }
                "PUBLIC KEY" => {
                    let spki_der = BASE64.decode(&compact).map_err(|e| {
                        BrowserError::InvalidInput(format!("{label}: invalid PUBLIC KEY PEM: {e}"))
                    })?;
                    let tlv = read_der_tlv(&spki_der).map_err(|e| {
                        BrowserError::InvalidInput(format!("{label}: invalid SPKI DER: {e}"))
                    })?;
                    if tlv.tag != 0x30 || !tlv.rest.is_empty() {
                        return Err(BrowserError::InvalidInput(format!(
                            "{label}: PUBLIC KEY PEM is not a valid ASN.1 SEQUENCE"
                        )));
                    }
                    push_unique(&mut out.spki_hashes, spki_sha256_base64(&spki_der));
                    found += 1;
                }
                _ => {}
            }
        }
        if found == 0 {
            return Err(BrowserError::InvalidInput(format!(
                "{label}: no CERTIFICATE or PUBLIC KEY PEM blocks found"
            )));
        }
        return Ok(());
    }

    // Raw binary DER X.509 certificate (e.g. Burp Suite `cacert.der`).
    if bytes.first() == Some(&0x30) {
        let pin = spki_hash_from_x509_der(bytes).map_err(|e| {
            BrowserError::InvalidInput(format!("{label}: invalid DER X.509 certificate: {e}"))
        })?;
        let der = bytes.to_vec();
        push_unique(&mut out.spki_hashes, pin);
        if !out.cert_ders.contains(&der) {
            out.pem_blocks.push(encode_pem_cert(&der));
            out.cert_ders.push(der);
        }
        return Ok(());
    }

    Err(BrowserError::InvalidInput(format!(
        "{label}: expected PEM certificate bundle, PUBLIC KEY PEM, or raw DER X.509 certificate"
    )))
}

fn encode_pem_cert(der: &[u8]) -> String {
    let b64 = BASE64.encode(der);
    let mut out = String::from("-----BEGIN CERTIFICATE-----\n");
    for chunk in b64.as_bytes().chunks(64) {
        if let Ok(line) = std::str::from_utf8(chunk) {
            out.push_str(line);
            out.push('\n');
        }
    }
    out.push_str("-----END CERTIFICATE-----");
    out
}

/// Extracts the exact ASN.1 DER `SubjectPublicKeyInfo` TLV slice from an RFC 5280 X.509 certificate.
fn extract_spki_from_x509_der(der: &[u8]) -> Result<&[u8]> {
    let cert = read_der_tlv(der)?;
    if cert.tag != 0x30 {
        return Err(BrowserError::InvalidInput(format!(
            "X.509 Certificate must start with SEQUENCE (0x30), got 0x{:02x}",
            cert.tag
        )));
    }
    if !cert.rest.is_empty() {
        return Err(BrowserError::InvalidInput(
            "unexpected trailing bytes after X.509 Certificate SEQUENCE".into(),
        ));
    }
    let tbs = read_der_tlv(cert.value)?;
    if tbs.tag != 0x30 {
        return Err(BrowserError::InvalidInput(format!(
            "X.509 TBSCertificate must be SEQUENCE (0x30), got 0x{:02x}",
            tbs.tag
        )));
    }

    let mut cursor = tbs.value;

    // Optional explicit [0] version tag (present in v2/v3 certs, omitted in v1 certs).
    if cursor.first() == Some(&0xA0) {
        cursor = read_der_tlv(cursor)?.rest;
    }

    // serialNumber (INTEGER = 0x02)
    let serial = read_der_tlv(cursor)?;
    if serial.tag != 0x02 {
        return Err(BrowserError::InvalidInput(format!(
            "X.509 serialNumber expected INTEGER (0x02), got 0x{:02x}",
            serial.tag
        )));
    }
    cursor = serial.rest;

    // signature (AlgorithmIdentifier SEQUENCE), issuer (Name SEQUENCE),
    // validity (Validity SEQUENCE), subject (Name SEQUENCE).
    for field in ["signature", "issuer", "validity", "subject"] {
        let elem = read_der_tlv(cursor)?;
        if elem.tag != 0x30 {
            return Err(BrowserError::InvalidInput(format!(
                "X.509 {field} expected SEQUENCE (0x30), got 0x{:02x}",
                elem.tag
            )));
        }
        cursor = elem.rest;
    }

    // subjectPublicKeyInfo (SEQUENCE = 0x30) — return complete TLV bytes (tag + length + value).
    let spki = read_der_tlv(cursor)?;
    if spki.tag != 0x30 {
        return Err(BrowserError::InvalidInput(format!(
            "X.509 subjectPublicKeyInfo expected SEQUENCE (0x30), got 0x{:02x}",
            spki.tag
        )));
    }
    Ok(spki.full)
}

struct DerTlv<'a> {
    tag: u8,
    full: &'a [u8],
    value: &'a [u8],
    rest: &'a [u8],
}

/// Reads one definite-length ASN.1 DER TLV.
fn read_der_tlv(input: &[u8]) -> Result<DerTlv<'_>> {
    if input.len() < 2 {
        return Err(BrowserError::InvalidInput(
            "truncated ASN.1 DER element".into(),
        ));
    }
    let tag = input[0];
    let len_byte = input[1];
    let (header_len, value_len) = if len_byte < 0x80 {
        (2usize, usize::from(len_byte))
    } else if len_byte == 0x80 {
        return Err(BrowserError::InvalidInput(
            "indefinite-length ASN.1 encoding is not valid DER".into(),
        ));
    } else {
        let count = usize::from(len_byte & 0x7F);
        if count > 4 || input.len() < 2 + count {
            return Err(BrowserError::InvalidInput(
                "invalid ASN.1 DER length octets".into(),
            ));
        }
        let mut len = 0usize;
        for &b in &input[2..2 + count] {
            len = (len << 8) | usize::from(b);
        }
        (2 + count, len)
    };
    let total = header_len
        .checked_add(value_len)
        .ok_or_else(|| BrowserError::InvalidInput("ASN.1 DER length overflow".into()))?;
    if input.len() < total {
        return Err(BrowserError::InvalidInput(
            "truncated ASN.1 DER element value".into(),
        ));
    }
    Ok(DerTlv {
        tag,
        full: &input[..total],
        value: &input[header_len..total],
        rest: &input[total..],
    })
}

fn expand_and_resolve_path(raw: &Path, working_dir: Option<&Path>) -> PathBuf {
    if let Some(s) = raw.to_str()
        && let Some(stripped) = s.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(stripped);
    }
    if raw.is_absolute() {
        raw.to_path_buf()
    } else if let Some(wd) = working_dir {
        wd.join(raw)
    } else {
        raw.to_path_buf()
    }
}

fn push_unique(list: &mut Vec<String>, item: String) {
    if !list.contains(&item) {
        list.push(item);
    }
}

/// Explicit danger-mode `rustls` verifier used only when `TrustedCaConfig::ignore_cert_errors` is `true`.
#[derive(Debug)]
struct NoCertificateVerification;

impl ServerCertVerifier for NoCertificateVerification {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        rustls::crypto::aws_lc_rs::default_provider()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// Serde helper allowing a tool field to accept either a single string or an array of strings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StringOrVec(pub Vec<String>);

impl<'de> Deserialize<'de> for StringOrVec {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = StringOrVec;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or array of strings")
            }

            fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StringOrVec(vec![v.to_owned()]))
            }

            fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StringOrVec(vec![v]))
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut out = Vec::new();
                while let Some(elem) = seq.next_element::<String>()? {
                    out.push(elem);
                }
                Ok(StringOrVec(out))
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}
