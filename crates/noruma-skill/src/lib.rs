//! Skill discovery, YAML frontmatter parsing, registry, and Skill tool for noruma.

pub mod discovery;
pub mod error;
pub mod skill;

pub use discovery::{
    SkillDiscoveryOptions, SkillDiscoveryResult, SkillDiscoverySources, SkillProviderKind,
    SkillSourceMeta, default_managed_skills_dir, discover,
};
pub use error::{Result, SkillError};
pub use skill::{Invocation, OnInvoke, RediscoverFn, Registry, Skill, load_dir, parse};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
