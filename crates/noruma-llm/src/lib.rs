//! Vendor-neutral LLM message model and Anthropic/OpenAI/Codex/Gemini providers for noruma.

pub mod accumulate;
pub mod anthropic;
pub mod boundary;
pub mod context;
pub mod credentials;
pub mod error;
pub mod failover;
pub mod gemini;
pub mod keypool;
pub mod openai;
pub mod openai_codex;
pub mod openai_responses;
pub mod provider;
pub mod ratelimit;
pub mod record;
mod rejected;
pub mod responses_common;
pub mod retry;
pub mod skillmsg;
pub mod sse;
pub mod thinking;
pub mod ttsrmsg;
pub mod types;

pub use accumulate::Accumulator;
pub use boundary::BoundaryMeta;
pub use context::Ctx;
pub use credentials::{
    CredentialResolver, KeyAttempt, ResolvedKey, is_anthropic_oauth_token, noruma_home,
};
pub use error::{CtxError, HttpStatusError, LlmError, Result, UrlError};
pub use keypool::StaticKeyPool;
pub use provider::{Completion, ModelEntry, Provider, ProviderConfig, RetryPolicy};
pub use ratelimit::RateLimit;
pub use thinking::{
    DisablePolicy, OpenAiChatDialect, ParseThinkingLevelError, ResolvedThinking, ThinkingBudgets,
    ThinkingControlMode, ThinkingLevel, ThinkingProfile, ThinkingTagSplitter,
};
pub use types::{
    CacheRetention, CompletionRequest, ContentBlock, JsonObject, MaxTokensField, Message,
    ProviderFormat, RawJson, Role, StreamEvent, ToolChoice, ToolSchema, Usage,
};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
