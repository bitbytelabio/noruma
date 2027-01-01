//! Tool permission evaluation pipeline for noruma.

pub mod dial;
mod gate;
pub mod pipeline;
pub mod rules;
mod shell_input;
mod shell_words;
mod web;

pub use pipeline::*;
pub use rules::ParsedRule;
pub use shell_input::{ShellInput, UnknownKey, key_to_bytes};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
