//! High-level agent session SDK entry point for noruma.

pub mod agentcore;
pub mod checkpoint;
pub mod coordinator;
pub mod error;
mod subagent;

pub use agentcore::{
    AutoLearnOptions, BuiltinCompactor, GoalModeFn, GoalOptions, McpOptions, McpServer,
    MemoryOptions, OnWarn, Options, PlanOptions, PromptStream, ReminderFn, Session,
    TranscriptRecorder, TtsrOptions, build_system_reminder, build_system_reminder_at,
    clean_resumed, run,
};
pub use checkpoint::{CheckpointOptions, CheckpointSummary, RewindReport};
pub use error::{AgentError, Result};
pub use noruma_llm::{CacheRetention, ModelEntry};
pub use noruma_plan::{
    GoalController, GoalDefaults, GoalSnapshot, GoalSpec, GoalStatus, GoalVerifier,
    VerificationOutcome, goal_verifier,
};
pub use noruma_subagent::{
    AgentDefinition, AgentDiscoveryOptions, IsolationOptions, SubagentOptions,
};
pub use noruma_tool::{LinuxBackend, NetworkPolicy, SandboxConfig, SandboxFallback, SandboxMode};
pub use noruma_transcript::{RewindMode, generate_session_id};
pub use subagent::{SubagentId, SubagentToolRequest, SubagentToolsFn, SubagentToolset};

// The examples of the README compile as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
