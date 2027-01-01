//! Chrome DevTools Protocol (CDP) client, ShardX multi-profile anti-detect browser
//! manager, and the `Browser` tool for noruma.

pub mod cdp;
pub mod error;
pub mod motion;
pub mod profiles;
pub mod session;
pub mod snapshot;
pub mod tls;
pub mod tool;

pub use cdp::{CdpClient, CdpEvent, EventHook};
pub use error::{BrowserError, Result};
pub use motion::MotionClient;
pub use noruma_shardx as shardx;
pub use profiles::{NOISE_VECTORS, ProfileStore, ProfileSummary};
pub use session::{BrowserManager, BrowserOptions, TabRef, check_origin_policy};
pub use snapshot::{DEFAULT_SNAPSHOT_MAX_CHARS, Snapshot, build_snapshot};
pub use tls::{
    ResolvedTrustedCa, StringOrVec, TrustedCaConfig, spki_hash_from_x509_der, validate_spki_hash,
};
pub use tool::{BrowserIn, browser_tool};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
