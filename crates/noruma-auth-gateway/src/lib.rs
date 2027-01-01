//! Multi-account OAuth HTTP gateway translating Anthropic Messages, OpenAI Responses, and
//! OpenAI Chat Completions onto [`noruma_auth::Pool`] and [`noruma_llm`].

pub mod cli;
pub mod clients;
pub mod codec;
pub mod config;
pub mod error;
pub mod models;
pub mod server;
pub mod session;
pub mod token;

pub use clients::{ClientConfig, ClientScope, ClientTable, parse_clients_json};
pub use config::GatewayConfig;
pub use error::{ClassifiedError, GatewayError, Result};
pub use models::{ModelCatalog, ModelEntry, ModelListRow};
pub use server::{GatewayState, build_router};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
