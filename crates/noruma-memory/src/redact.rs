//! Secret redaction helpers applied before persisting memories or learned lessons.

use std::borrow::Cow;
use std::sync::LazyLock;

use regex::Regex;

const REDACTED: &str = "[REDACTED]";
const URL_CRED_REDACTED: &str = "${1}[REDACTED]${3}";
const PREFIX_REDACTED: &str = "${1}[REDACTED]";

static PEM_BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----")
        .expect("valid PEM regex")
});

static BEARER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{16,}").expect("valid bearer regex")
});

static PROVIDER_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\b(?:sk-ant-[A-Za-z0-9_-]{16,}|sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,})\b",
    )
    .expect("valid provider key regex")
});

static URL_CRED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:)([^/\s@]+)(@)")
        .expect("valid url cred regex")
});

static ENV_SECRET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET_KEY|ACCESS_TOKEN|AUTH_TOKEN|PRIVATE_KEY|PASSWORD|PASSWD|CLIENT_SECRET)\s*[:=]\s*)(?:"[^"\n]{8,}"|'[^'\n]{8,}'|[^\s,;'"`]{8,})"#,
    )
    .expect("valid env secret regex")
});

static MEMORIES_TAG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)<(\s*/?\s*memories)").expect("valid tag regex"));

/// Escapes the tags of the `<memories>` prompt block in remembered text, so that a memory cannot
/// end the block it is shown in and speak as the prompt.
#[must_use]
pub fn escape_memories_tag(text: &str) -> Cow<'_, str> {
    MEMORIES_TAG_RE.replace_all(text, "&lt;$1")
}

/// Replaces recognizable credentials, API keys, private key blocks, and DSN passwords with
/// `[REDACTED]`.
pub fn redact_memory_secrets(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let s = PEM_BLOCK_RE.replace_all(text, REDACTED);
    let s = URL_CRED_RE.replace_all(&s, URL_CRED_REDACTED);
    let s = BEARER_RE.replace_all(&s, PREFIX_REDACTED);
    let s = PROVIDER_KEY_RE.replace_all(&s, REDACTED);
    let s = ENV_SECRET_RE.replace_all(&s, PREFIX_REDACTED);
    s.into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_common_secret_shapes() {
        let raw = concat!(
            "ANTHROPIC_API_KEY=sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456\n",
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload\n",
            "dsn=postgres://admin:supersecret@127.0.0.1:5432/db\n",
            "gh=ghp_1234567890abcdefghij1234567890\n",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n",
            "safe text remains intact"
        );
        let cleaned = redact_memory_secrets(raw);
        assert!(!cleaned.contains("sk-ant-api03"));
        assert!(!cleaned.contains("eyJhbGciOi"));
        assert!(!cleaned.contains("supersecret"));
        assert!(!cleaned.contains("ghp_1234567890"));
        assert!(!cleaned.contains("MIIEowIBAAKCAQEA"));
        assert!(cleaned.contains("postgres://admin:[REDACTED]@127.0.0.1:5432/db"));
        assert!(cleaned.contains("safe text remains intact"));

        let b64 = redact_memory_secrets("Authorization: Bearer YWJjZGVmZ2hpamtsbW5vcA== done");
        assert_eq!(b64, "Authorization: Bearer [REDACTED] done");
    }
}
