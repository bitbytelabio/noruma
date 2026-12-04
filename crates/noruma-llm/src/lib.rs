//! Vendor-neutral LLM message model and Anthropic/OpenAI/Codex providers for noruma.

pub mod accumulate;
pub mod anthropic;
pub mod boundary;
pub mod context;
pub mod credentials;
pub mod openai;
pub mod openai_codex;
pub mod openai_responses;
pub mod provider;
pub mod ratelimit;
pub mod responses_common;
pub mod retry;
pub mod skillmsg;
pub mod sse;
pub mod ttsrmsg;
pub mod types;

pub use accumulate::Accumulator;
pub use boundary::{BLOCK_COMPACT_BOUNDARY, BoundaryMeta};
pub use context::{Ctx, Error, HttpStatusError};
pub use credentials::{
    CredentialResolver, KeyAttempt, ResolvedKey, is_anthropic_oauth_token, noruma_home,
};
pub use provider::{Completion, Config, ModelEntry, Provider, new_provider};
pub use ratelimit::{RateLimit, rate_limited};
pub use types::{
    BLOCK_IMAGE, CompletionRequest, ContentBlock, FORMAT_ANTHROPIC, FORMAT_OPENAI,
    FORMAT_OPENAI_CODEX, FORMAT_OPENAI_RESPONSES, JsonObject, Message, RawJson, StreamEvent,
    ToolChoice, ToolSchema, Usage,
};
