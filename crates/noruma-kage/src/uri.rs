//! `kage://` identifiers of the things tools return and accept.

use std::fmt;
use std::str::FromStr;

use crate::error::KageError;

const SCHEME: &str = "kage://";

/// A reference to a kage object, in canonical form (no query string: views and slices are tool
/// inputs).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum KageUri {
    /// `kage://flow/<id>`: a recorded exchange.
    Flow(String),
    /// `kage://ws/<flow_id>/<index>`: the stream message at 0-based arrival offset `index`.
    Ws {
        /// Exchange id of the stream.
        flow: String,
        /// 0-based offset in arrival order.
        index: u32,
    },
    /// `kage://blob/<sha256>`: a stored body, 64 lowercase hex digits.
    Blob(String),
    /// `kage://job/<n>`: an intruder run.
    Job(u64),
    /// `kage://hook/<slot>`: a tamper hook or scan rule slot.
    Hook(String),
    /// `kage://schema/<n>`: a recovered API schema artifact.
    Schema(u64),
    /// `kage://oast/<nonce>`: an out-of-band probe.
    Oast(String),
}

fn is_id(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// `[a-z][a-z0-9_]{0,31}`.
pub(crate) fn is_slot(s: &str) -> bool {
    let b = s.as_bytes();
    (1..=32).contains(&b.len())
        && b[0].is_ascii_lowercase()
        && b[1..]
            .iter()
            .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl FromStr for KageUri {
    type Err = KageError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let bad = || KageError::Uri(format!("invalid kage URI {s:?}"));
        let rest = s.strip_prefix(SCHEME).ok_or_else(bad)?;
        let (kind, arg) = rest.split_once('/').ok_or_else(bad)?;
        let num = |a: &str| {
            (!a.is_empty() && a.bytes().all(|b| b.is_ascii_digit()))
                .then(|| a.parse::<u64>().ok())
                .flatten()
        };
        let uri = match kind {
            "flow" if is_id(arg) => Self::Flow(arg.to_owned()),
            "ws" => {
                let (flow, index) = arg.split_once('/').ok_or_else(bad)?;
                let index = num(index)
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(bad)?;
                if !is_id(flow) {
                    return Err(bad());
                }
                Self::Ws {
                    flow: flow.to_owned(),
                    index,
                }
            }
            "blob" if is_sha256(arg) => Self::Blob(arg.to_owned()),
            "job" => Self::Job(num(arg).ok_or_else(bad)?),
            "hook" if is_slot(arg) => Self::Hook(arg.to_owned()),
            "schema" => Self::Schema(num(arg).ok_or_else(bad)?),
            "oast" if is_id(arg) => Self::Oast(arg.to_owned()),
            _ => return Err(bad()),
        };
        Ok(uri)
    }
}

impl fmt::Display for KageUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Flow(id) => write!(f, "{SCHEME}flow/{id}"),
            Self::Ws { flow, index } => write!(f, "{SCHEME}ws/{flow}/{index}"),
            Self::Blob(h) => write!(f, "{SCHEME}blob/{h}"),
            Self::Job(n) => write!(f, "{SCHEME}job/{n}"),
            Self::Hook(s) => write!(f, "{SCHEME}hook/{s}"),
            Self::Schema(n) => write!(f, "{SCHEME}schema/{n}"),
            Self::Oast(n) => write!(f, "{SCHEME}oast/{n}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_every_form() {
        let blob = format!("kage://blob/{}", "ab".repeat(32));
        for s in [
            "kage://flow/1733800000-17",
            "kage://ws/1733800000-17/3",
            blob.as_str(),
            "kage://job/4",
            "kage://hook/auth_fix",
            "kage://schema/12",
            "kage://oast/abc123",
        ] {
            let uri: KageUri = s.parse().unwrap();
            assert_eq!(uri.to_string(), s);
        }
    }

    #[test]
    fn rejects_malformed() {
        for s in [
            "kage://flow/",
            "kage://blob/abc",
            "http://x",
            "kage://flow/a/b",
            "kage://job/-1",
            "kage://hook/Bad",
            "kage://ws/x/",
            &format!("kage://blob/{}", "AB".repeat(32)),
        ] {
            assert!(s.parse::<KageUri>().is_err(), "{s}");
        }
    }
}
