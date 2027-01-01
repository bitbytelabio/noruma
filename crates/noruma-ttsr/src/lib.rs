//! Time-Traveling Stream Rules (TTSR) and 3-bucket rule pipeline for `noruma`.

pub mod bucket;
pub mod discovery;
pub mod error;
pub mod glob;
pub mod inspector;
pub mod manager;
pub mod parse;
pub mod rule;
pub mod template;

pub use bucket::{
    ActiveRules, BucketOptions, RuleBuckets, bucket_rules, render_always_apply, render_rulebook,
};
pub use discovery::{DiscoveryOptions, DiscoveryResult, DiscoverySources, discover, load_dir};
pub use error::{Result, TtsrError};
pub use inspector::{FileDigest, ToolInspection, inspect_tool_final, inspect_tool_partial};
pub use manager::{SkillResolver, TtsrManager};
pub use parse::{ParsedRule, parse, parse_detailed};
pub use rule::{
    ContextMode, InterruptMode, RepeatMode, Rule, RuleProviderKind, Settings, SourceMeta,
};
pub use template::{bounded_excerpt, render_rules};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
