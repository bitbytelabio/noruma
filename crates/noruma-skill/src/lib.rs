//! Skill discovery, YAML frontmatter parsing, registry, and Skill tool for noruma.

pub mod skill;

pub use skill::{OnInvoke, Registry, Skill, load_dir, parse};
