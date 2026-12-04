//! Port of `golang.org/x/net/html` v0.55.0: the HTML5 tokenizer and tree builder behind
//! `html.Parse` (default options, scripting enabled).
//!
//! Text stays bytes exactly as Go keeps it: node data, attribute keys and values hold the input's
//! bytes after Go's own transformations (NUL handling, CR/CRLF conversion, entity decoding, ASCII
//! lower-casing of names) and are never re-validated as UTF-8. The tree is an arena addressed by
//! [`NodeId`] with Go's five links per node; `<template>` children are ordinary children of the
//! template element, as in Go.
//!
//! Go's `Parse` recovers the parser's panics into its error (for example the 512 open elements
//! limit), so [`parse()`] returns [`ParseError`] with Go's error text in those cases.

mod atom;
mod consts;
mod doctype;
mod entity;
mod escape;
mod foreign;
mod node;
pub mod parse;
mod token;

pub use self::atom::Atom;
pub use self::node::{Attribute, Document, Node, NodeId, NodeType};
pub use self::parse::{ParseError, parse};
